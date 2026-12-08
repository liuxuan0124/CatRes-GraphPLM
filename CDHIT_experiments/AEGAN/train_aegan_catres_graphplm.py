#!/usr/bin/env python3
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aegan_catres_graphplm_core import (
    AEGANPredictor,
    AEGANResidueDataset,
    default_dataset_root,
    evaluate_predictions,
    load_training_dataframe,
    log,
    make_sample_index,
    model_parameter_count,
    save_json,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="AEGAN paper-style local graph baseline adapted to CatRes-GraphPLM data.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--local-nodes", type=int, default=21)
    parser.add_argument("--adj-cutoff", type=float, default=8.0)
    parser.add_argument("--neg-per-pos", type=int, default=4)
    parser.add_argument("--positive-class-weight", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--early-stop-after", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--resume", default="", help="Optional checkpoint path to resume from.")
    return parser.parse_args()


def move_batch(batch, device):
    nodes, edges, adj, labels = batch
    return nodes.to(device), edges.to(device), adj.to(device), labels.to(device)


def train_epoch(model, loader, optimizer, criterion, device, epoch, log_interval):
    model.train()
    total_loss = 0.0
    total_items = 0
    start = time.time()
    for step, batch in enumerate(loader, start=1):
        nodes, edges, adj, labels = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(nodes.float(), edges.float(), adj.float())
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        batch_size = labels.numel()
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size
        if log_interval > 0 and (step == 1 or step % log_interval == 0 or step == len(loader)):
            log(
                "[train] epoch {} step {}/{} loss={:.6f} elapsed={:.1f}s".format(
                    epoch, step, len(loader), total_loss / max(total_items, 1), time.time() - start
                )
            )
    return total_loss / max(total_items, 1), time.time() - start


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_items = 0
    labels_all = []
    scores_all = []
    for batch in loader:
        nodes, edges, adj, labels = move_batch(batch, device)
        logits = model(nodes.float(), edges.float(), adj.float())
        loss = criterion(logits, labels)
        scores = torch.softmax(logits, dim=-1)[:, 1]
        total_loss += float(loss.item()) * labels.numel()
        total_items += labels.numel()
        labels_all.append(labels.detach().cpu().numpy())
        scores_all.append(scores.detach().cpu().numpy())
    labels_all = np.concatenate(labels_all).astype(np.int64)
    scores_all = np.concatenate(scores_all).astype(np.float64)
    result = evaluate_predictions(labels_all, scores_all, threshold=None)
    return total_loss / max(total_items, 1), result


def print_valid_metrics(epoch, train_loss, valid_loss, result):
    log("========== Evaluate Valid set ==========")
    log("Epoch: {} | Train Loss: {:.6f} Vali Loss: {:.7f}".format(epoch, train_loss, valid_loss))
    log("Valid binary acc:  {}".format(result["binary_acc"]))
    log("Valid precision:  {}".format(result["precision"]))
    log("Valid recall:  {}".format(result["recall"]))
    log("Valid f1:  {}".format(result["f1"]))
    log("Valid AUC:  {}".format(result["AUC"]))
    log("Valid AUPRC:  {}".format(result["AUPRC"]))
    log("Valid mcc:  {}".format(result["mcc"]))
    log("Threshold:  {}".format(result["threshold"]))


def main():
    args = parse_args()
    set_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    data_path = str(dataset_root / "training_data") + os.sep
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("========== AEGAN CatRes-GraphPLM-adapted baseline ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Device: {}".format(device))
    log("Split: SCREEN order split, first 90% train and last 10% validation; seed=0 does not shuffle proteins.")
    log("Checkpoint resume path: {}".format(args.resume if args.resume else "None"))
    log(
        "Feature set: PSSM(20) + Atchley(5) + atom(7) + seqfea(7); edge=distance one-hot(32) + sequence-offset/contact(3)."
    )

    dataframe = load_training_dataframe(dataset_root)
    split_index = int(len(dataframe) * (1.0 - args.valid_ratio))
    train_dataframe = dataframe.iloc[:split_index].reset_index(drop=True)
    valid_dataframe = dataframe.iloc[split_index:].reset_index(drop=True)
    overlap = sorted(set(train_dataframe["ID"].tolist()).intersection(set(valid_dataframe["ID"].tolist())))
    log("Train proteins: {}, valid proteins: {}".format(len(train_dataframe), len(valid_dataframe)))
    log("Sanity check train/valid overlap: {} proteins".format(len(overlap)))
    if overlap:
        raise ValueError("Train/valid split leakage: {} examples: {}".format(len(overlap), ", ".join(overlap[:20])))

    log("Building train residue graph index...")
    train_records, train_samples = make_sample_index(
        train_dataframe,
        data_path,
        train=True,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
        split_name="train",
    )
    log("Building valid residue graph index...")
    valid_records, valid_samples = make_sample_index(
        valid_dataframe,
        data_path,
        train=False,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
        split_name="valid",
    )
    log("Train samples: {}, valid residues: {}".format(len(train_samples), len(valid_samples)))

    train_dataset = AEGANResidueDataset(train_records, train_samples, data_path, local_nodes=args.local_nodes, adj_cutoff=args.adj_cutoff)
    valid_dataset = AEGANResidueDataset(valid_records, valid_samples, data_path, local_nodes=args.local_nodes, adj_cutoff=args.adj_cutoff)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = AEGANPredictor(
        edge_dim=35,
        node_dim=39,
        dropout=args.dropout,
        head=args.heads,
        alpha=args.alpha,
        layers=args.layers,
    ).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model_state"] if "model_state" in state else state)
        log("Loaded checkpoint: {}".format(args.resume))
    else:
        log("Loaded checkpoint: None")
    log("Trainable parameters: {}".format(model_parameter_count(model)))

    class_weight = torch.tensor([1.0, args.positive_class_weight], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    config = {
        "experiment": "AEGAN CatRes-GraphPLM-adapted baseline",
        "paper": "A Highly Sensitive Model Based on Graph Neural Networks for Enzyme Key Catalytic Residue Prediction",
        "dataset_root": str(dataset_root),
        "split_mode": "SCREEN order-based split: first 90% train, last 10% validation; no random split",
        "input_features": "processed PSSM(20) + Atchley(5) + CatSite atom(7) + CatSite seqfea(7)",
        "edge_features": "contact_map distance one-hot(32, 0.5A bins) + signed sequence offset + absolute sequence offset + contact indicator",
        "note": "Original AEGAN used PSI-BLAST PSSM, Atchley factors, PDB-derived atom model/torsion, and 3D unit vectors. This adaptation keeps the AEGAN local graph architecture and uses the already available CatRes-GraphPLM features for fair dataset/testing comparison.",
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "local_nodes": args.local_nodes,
        "adj_cutoff": args.adj_cutoff,
        "neg_per_pos": args.neg_per_pos,
        "positive_class_weight": args.positive_class_weight,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "heads": args.heads,
        "layers": args.layers,
        "node_dim": 39,
        "edge_dim": 35,
        "train_samples": len(train_samples),
        "valid_residues": len(valid_samples),
        "early_stop_after": args.early_stop_after,
        "patience": args.patience,
    }
    save_json(model_dir / "config.json", config)

    log("========== Epoch 0 validation sanity check ==========")
    valid_loss, valid_result = evaluate(model, valid_loader, criterion, device)
    print_valid_metrics(0, 0.0, valid_loss, valid_result)

    best_auprc = -1.0
    best_epoch = 0
    stale_epochs = 0
    best_path = model_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        log("")
        log("========== Train epoch {} ==========".format(epoch))
        train_loss, cost_time = train_epoch(model, train_loader, optimizer, criterion, device, epoch, args.log_interval)
        log("Epoch: {} cost time: {:.3f}, train_loss: {:.8f}, ce_loss: {:.8f}".format(epoch, cost_time, train_loss, train_loss))
        valid_loss, valid_result = evaluate(model, valid_loader, criterion, device)
        print_valid_metrics(epoch, train_loss, valid_loss, valid_result)

        if valid_result["AUPRC"] > best_auprc:
            best_auprc = valid_result["AUPRC"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "valid_metrics": valid_result,
                    "epoch": epoch,
                },
                best_path,
            )
            save_json(model_dir / "best_valid_metrics.json", {**valid_result, "epoch": epoch})
            log("Validation AUPRC improved to {:.6f}; saved {}".format(best_auprc, best_path.resolve()))
        else:
            stale_epochs += 1
            log("Validation AUPRC did not improve. stale_epochs={}".format(stale_epochs))

        if epoch < args.early_stop_after:
            log("EarlyStop counter {} out of {}; disabled before epoch {}".format(stale_epochs, args.patience, args.early_stop_after))
        elif stale_epochs >= args.patience:
            log("Early stopping at epoch {}. Best epoch: {}, best valid AUPRC: {:.6f}".format(epoch, best_epoch, best_auprc))
            break

    log("[MODEL] {}".format(best_path.resolve()))
    log("[DONE] Training finished. Best epoch: {}, best valid AUPRC: {:.6f}".format(best_epoch, best_auprc))


if __name__ == "__main__":
    main()
