#!/usr/bin/env python3
import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from catres_graphplm_core import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING,
    HIDDEN_DIM,
    LEARNING_RATE,
    MAP_CUTOFF,
    MAX_EPOCHS,
    NUM_GCN_LAYERS,
    WEIGHT_DECAY,
    DualPLMGatedGraphGCN,
    DualPLMGraphDataset,
    compute_pos_weight,
    count_residues,
    default_dataset_root,
    evaluate_predictions,
    infer_input_dim,
    load_training_dataframe,
    log,
    move_batch_to_device,
    save_json,
    set_random_seed,
)


def run_epoch(model, data_loader, criterion, optimizer, device, epoch, log_interval):
    model.train()
    total_loss = 0.0
    start_time = time.time()
    for step, data in enumerate(data_loader, start=1):
        sequence_names, _, labels, node_features, graphs = data
        labels, node_features, graphs = move_batch_to_device(labels, node_features, graphs, device)

        optimizer.zero_grad()
        logits = model(node_features, graphs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        if log_interval > 0 and (step == 1 or step % log_interval == 0 or step == len(data_loader)):
            log(
                "[epoch {:03d}] step {:04d}/{:04d} protein={} loss={:.6f} elapsed={:.1f}s".format(
                    epoch,
                    step,
                    len(data_loader),
                    sequence_names[0],
                    total_loss / step,
                    time.time() - start_time,
                )
            )
    avg_loss = total_loss / max(len(data_loader), 1)
    return avg_loss, avg_loss


def evaluate(model, data_loader, criterion, device, logit_shift):
    model.eval()
    total_loss = 0.0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for data in data_loader:
            _, _, labels, node_features, graphs = data
            labels, node_features, graphs = move_batch_to_device(labels, node_features, graphs, device)
            logits = model(node_features, graphs)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits - logit_shift)
            y_true.extend(labels.detach().cpu().numpy().astype(int).tolist())
            y_pred.extend(probs.detach().cpu().numpy().tolist())
            total_loss += float(loss.item())
    result = evaluate_predictions(y_true, y_pred)
    return total_loss / max(len(data_loader), 1), result


def parse_args():
    parser = argparse.ArgumentParser(description="CatRes-GraphPLM: ProtT5 + ESM2 dual PLM with local graph gated fusion.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--num-gcn-layers", type=int, default=NUM_GCN_LAYERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--map-cutoff", type=float, default=MAP_CUTOFF)
    parser.add_argument("--pos-weight-cap", type=float, default=30.0)
    parser.add_argument(
        "--save-after-epoch",
        type=int,
        default=50,
        help="save best model from epoch 1, but disable early stopping before this epoch",
    )
    parser.add_argument("--log-interval", type=int, default=0, help="optional per-protein progress interval; 0 keeps epoch-style logs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    data_path = str(dataset_root / "training_data") + os.sep
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    dataframe = load_training_dataframe(dataset_root)
    prot_num = len(dataframe)
    split_index = int(prot_num * (1.0 - args.valid_ratio))
    train_dataframe = dataframe.iloc[:split_index].reset_index(drop=True)
    valid_dataframe = dataframe.iloc[split_index:].reset_index(drop=True)
    train_ids = set(train_dataframe["ID"].tolist())
    valid_ids = set(valid_dataframe["ID"].tolist())
    overlap_ids = sorted(train_ids.intersection(valid_ids))
    input_dim = infer_input_dim(train_dataframe, data_path)
    pos_weight = compute_pos_weight(train_dataframe, cap=args.pos_weight_cap)
    train_pos, train_neg, train_total = count_residues(train_dataframe)
    valid_pos, valid_neg, valid_total = count_residues(valid_dataframe)

    config = {
        "experiment": "CatRes-GraphPLM seed{} cap{:g}; checkpoint selected by validation AUPRC".format(args.seed, args.pos_weight_cap),
        "dataset_root": str(dataset_root),
        "split_mode": "SCREEN order-based split: first 90% train, last 10% validation; seed does not affect the split",
        "input_features": "ProtT5 residue embedding + ESM2 raw residue embedding + atom feature + seqfea + contact_map 6A; no PSSM/HHM/SaProt/DSSP/SASA/B-factor/depth/density",
        "architecture": "PLM branch encodes ProtT5+ESM2 without graph convolution; local branch encodes atom+seqfea with contact-map GCN x3; sigmoid gate fuses h_local and h_plm.",
        "input_dim": input_dim,
        "hidden_dim": args.hidden_dim,
        "num_gcn_layers": args.num_gcn_layers,
        "dropout": args.dropout,
        "map_cutoff": args.map_cutoff,
        "loss": "BCEWithLogitsLoss with capped positive residue weight",
        "pos_weight_cap": args.pos_weight_cap,
        "pos_weight": pos_weight,
        "probability": "sigmoid(logit - log(pos_weight)) for validation and test",
        "checkpoint_selection": "best epoch selected by internal validation AUPRC",
        "external_test_usage": "external test sets are used only for final evaluation, not checkpoint/seed/hyperparameter selection",
        "threshold_protocol": "SCREEN-style oracle Best-F1 for threshold-dependent test metrics",
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "save_best_from_epoch": 1,
        "early_stopping_after_epoch": args.save_after_epoch,
        "train_proteins": int(len(train_dataframe)),
        "valid_proteins": int(len(valid_dataframe)),
        "train_residues": {"positive": train_pos, "negative": train_neg, "total": train_total},
        "valid_residues": {"positive": valid_pos, "negative": valid_neg, "total": valid_total},
    }
    save_json(model_dir / "config.json", config)

    log("========== CatRes-GraphPLM: ProtT5 + ESM2 dual PLM with local graph gated fusion ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Train proteins: {}, valid proteins: {}".format(len(train_dataframe), len(valid_dataframe)))
    log("Sanity check train/valid overlap: {} proteins".format(len(overlap_ids)))
    if overlap_ids:
        log("Overlap examples: {}".format(", ".join(overlap_ids[:20])))
        raise ValueError("Train/valid split leakage: {} overlapping protein IDs".format(len(overlap_ids)))
    log("Input dim inferred from data: {}".format(input_dim))
    log("Train residues: positive={}, negative={}, total={}".format(train_pos, train_neg, train_total))
    log("Positive weight cap: {:.6f}".format(args.pos_weight_cap))
    log("Weighted BCE pos_weight: {:.6f}".format(pos_weight))
    log("Validation probability: sigmoid(logit - log(pos_weight)); logit_shift={:.6f}".format(math.log(pos_weight)))
    log("Device: {}".format("cuda" if torch.cuda.is_available() else "cpu"))

    train_loader = DataLoader(
        dataset=DualPLMGraphDataset(train_dataframe, data_path, args.map_cutoff),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    valid_loader = DataLoader(
        dataset=DualPLMGraphDataset(valid_dataframe, data_path, args.map_cutoff),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualPLMGatedGraphGCN(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_gcn_layers=args.num_gcn_layers,
        dropout=args.dropout,
    ).to(device)
    existing_checkpoint = model_dir / "best_model.pt"
    log("Checkpoint loading: disabled; training starts from a new randomly initialized model.")
    log("Existing checkpoint at start: {} ({})".format(existing_checkpoint, "found but not loaded" if existing_checkpoint.exists() else "not found"))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    logit_shift = math.log(pos_weight)

    best_auprc = -1.0
    best_epoch = 0
    wait = 0
    history_path = results_dir / "train_history.tsv"
    with open(history_path, "w") as history:
        history.write("epoch\ttrain_loss\tvalid_loss\tprecision\trecall\tf1\tmcc\tAUC\tAUPRC\tthreshold\n")

    log("\n========== Epoch 0 Validation sanity check ==========")
    valid_loss, valid_result = evaluate(model, valid_loader, criterion, device, logit_shift)
    log("Epoch: 0 | Train Loss: NA Vali Loss: {:.7f} ".format(valid_loss))
    log("Valid binary acc:  {}".format(valid_result["binary_acc"]))
    log("Valid precision:  {}".format(valid_result["precision"]))
    log("Valid recall:  {}".format(valid_result["recall"]))
    log("Valid f1:  {}".format(valid_result["f1"]))
    log("Valid AUC:  {}".format(valid_result["AUC"]))
    log("Valid AUPRC:  {}".format(valid_result["AUPRC"]))
    log("Valid mcc:  {}".format(valid_result["mcc"]))
    log("Threshold:  {}".format(valid_result["threshold"]))
    log("Epoch 0 sanity check only; checkpoint is not saved from epoch 0.")
    with open(history_path, "a") as history:
        history.write(
            "0\tNA\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.2f}\n".format(
                valid_loss,
                valid_result["precision"],
                valid_result["recall"],
                valid_result["f1"],
                valid_result["mcc"],
                valid_result["AUC"],
                valid_result["AUPRC"],
                valid_result["threshold"],
            )
        )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        log("\n========== Train epoch {} ==========".format(epoch))
        train_loss, bce_loss = run_epoch(model, train_loader, criterion, optimizer, device, epoch, args.log_interval)
        valid_loss, valid_result = evaluate(model, valid_loader, criterion, device, logit_shift)
        epoch_time = time.time() - epoch_start

        log(
            "Epoch: {} cost time: {}, train_loss: {}, bce_loss: {}".format(
                epoch, epoch_time, train_loss, bce_loss
            )
        )
        log("========== Evaluate Valid set ==========")
        log("Epoch: {} | Train Loss: {:.7f} Vali Loss: {:.7f} ".format(epoch, train_loss, valid_loss))
        log("Valid binary acc:  {}".format(valid_result["binary_acc"]))
        log("Valid precision:  {}".format(valid_result["precision"]))
        log("Valid recall:  {}".format(valid_result["recall"]))
        log("Valid f1:  {}".format(valid_result["f1"]))
        log("Valid AUC:  {}".format(valid_result["AUC"]))
        log("Valid AUPRC:  {}".format(valid_result["AUPRC"]))
        log("Valid mcc:  {}".format(valid_result["mcc"]))

        with open(history_path, "a") as history:
            history.write(
                "{}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.2f}\n".format(
                    epoch,
                    train_loss,
                    valid_loss,
                    valid_result["precision"],
                    valid_result["recall"],
                    valid_result["f1"],
                    valid_result["mcc"],
                    valid_result["AUC"],
                    valid_result["AUPRC"],
                    valid_result["threshold"],
                )
            )

        if valid_result["AUPRC"] > best_auprc:
            best_auprc = valid_result["AUPRC"]
            best_epoch = epoch
            wait = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": config,
                "best_epoch": best_epoch,
                "best_valid_metrics": valid_result,
            }
            torch.save(checkpoint, model_dir / "best_model.pt")
            save_json(model_dir / "best_valid_metrics.json", {"epoch": best_epoch, **valid_result})
            log("Validation AUPRC improved to {:.6f}; saved {}".format(best_auprc, model_dir / "best_model.pt"))
        else:
            if epoch < args.save_after_epoch:
                log("Early stopping disabled before epoch {}; best model is still saved when valid AUPRC improves".format(args.save_after_epoch))
            else:
                wait += 1
                log("EarlyStopping counter: {} out of {}".format(wait, args.patience))
                if wait >= args.patience:
                    log("Early stopping at epoch {}. Best epoch: {}, best valid AUPRC: {:.6f}".format(epoch, best_epoch, best_auprc))
                    break

    log("\n[DONE] Training finished. Best epoch: {}, best valid AUPRC: {:.6f}".format(best_epoch, best_auprc))
    log("[MODEL] {}".format(model_dir / "best_model.pt"))
    log("[HISTORY] {}".format(history_path))


if __name__ == "__main__":
    main()
