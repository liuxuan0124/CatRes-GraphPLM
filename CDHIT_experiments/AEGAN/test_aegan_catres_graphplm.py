#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aegan_catres_graphplm_core import (
    AEGANPredictor,
    AEGANResidueDataset,
    TEST_DATASETS,
    default_dataset_root,
    evaluate_predictions,
    load_json,
    load_test_dataframe,
    log,
    make_sample_index,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Test AEGAN CatRes-GraphPLM-adapted baseline with per-dataset thresholds.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--dataset", choices=["all"] + TEST_DATASETS, default="all")
    parser.add_argument("--summary", default=str(Path(__file__).resolve().parent / "results" / "test_all_summary.tsv"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def move_batch(batch, device):
    nodes, edges, adj, labels = batch
    return nodes.to(device), edges.to(device), adj.to(device), labels.to(device)


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    labels_all = []
    scores_all = []
    for step, batch in enumerate(loader, start=1):
        nodes, edges, adj, labels = move_batch(batch, device)
        logits = model(nodes.float(), edges.float(), adj.float())
        scores = torch.softmax(logits, dim=-1)[:, 1]
        labels_all.append(labels.detach().cpu().numpy())
        scores_all.append(scores.detach().cpu().numpy())
        if step == 1 or step % 100 == 0 or step == len(loader):
            log("[test] step {}/{}".format(step, len(loader)))
    return np.concatenate(labels_all).astype(np.int64), np.concatenate(scores_all).astype(np.float64)


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    model_dir = Path(args.model_dir)
    config = load_json(model_dir / "config.json")
    checkpoint_path = model_dir / "best_model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AEGANPredictor(
        edge_dim=int(config.get("edge_dim", 35)),
        node_dim=int(config.get("node_dim", 39)),
        dropout=float(config.get("dropout", 0.3)),
        head=int(config.get("heads", 4)),
        alpha=float(config.get("alpha", 0.2)),
        layers=int(config.get("layers", 6)),
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)

    selected = TEST_DATASETS if args.dataset == "all" else [args.dataset]
    log("========== Test AEGAN CatRes-GraphPLM-adapted baseline ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Model path: {}".format(checkpoint_path.resolve()))
    log("Device: {}".format(device))
    log("Threshold policy: search each test set independently for max F1, same as SCREEN-style evaluation.")

    results = {}
    for dataset_name in selected:
        log("")
        log("========== Dataset: {} ==========".format(dataset_name))
        dataframe, data_path = load_test_dataframe(dataset_root, dataset_name)
        records, samples = make_sample_index(
            dataframe,
            data_path,
            train=False,
            neg_per_pos=int(config.get("neg_per_pos", 4)),
            seed=0,
            split_name=dataset_name,
        )
        dataset = AEGANResidueDataset(
            records,
            samples,
            data_path,
            local_nodes=int(config.get("local_nodes", 21)),
            adj_cutoff=float(config.get("adj_cutoff", 8.0)),
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        y_true, scores = predict_scores(model, loader, device)
        result = evaluate_predictions(y_true, scores, threshold=None)
        results[dataset_name] = result
        log("Test precision: {:.6f}".format(result["precision"]))
        log("Test recall: {:.6f}".format(result["recall"]))
        log("Test f1: {:.6f}".format(result["f1"]))
        log("Test mcc: {:.6f}".format(result["mcc"]))
        log("Test AUC: {:.6f}".format(result["AUC"]))
        log("Test AUPRC: {:.6f}".format(result["AUPRC"]))
        log("Threshold: {:.2f}".format(result["threshold"]))

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as handle:
        handle.write("dataset\tprecision\trecall\tf1\tmcc\tAUC\tAUPRC\tthreshold\n")
        for dataset_name in selected:
            result = results[dataset_name]
            handle.write(
                "{}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.2f}\n".format(
                    dataset_name,
                    result["precision"],
                    result["recall"],
                    result["f1"],
                    result["mcc"],
                    result["AUC"],
                    result["AUPRC"],
                    result["threshold"],
                )
            )
        if len(selected) > 1:
            means = {
                key: sum(results[name][key] for name in selected) / len(selected)
                for key in ["precision", "recall", "f1", "mcc", "AUC", "AUPRC"]
            }
            handle.write(
                "MEAN\t{precision:.8f}\t{recall:.8f}\t{f1:.8f}\t{mcc:.8f}\t{AUC:.8f}\t{AUPRC:.8f}\tNA\n".format(
                    **means
                )
            )

    if len(selected) > 1:
        log("")
        log("========== Summary ==========")
        log("dataset\tPrecision\tRecall\tF1\tMCC\tAUC\tAUPRC\tThreshold")
        for dataset_name in selected:
            result = results[dataset_name]
            log(
                "{}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.2f}".format(
                    dataset_name,
                    result["precision"],
                    result["recall"],
                    result["f1"],
                    result["mcc"],
                    result["AUC"],
                    result["AUPRC"],
                    result["threshold"],
                )
            )
        log(
            "MEAN\t{precision:.6f}\t{recall:.6f}\t{f1:.6f}\t{mcc:.6f}\t{AUC:.6f}\t{AUPRC:.6f}\tNA".format(
                **means
            )
        )
    log("[SUMMARY] {}".format(summary_path.resolve()))


if __name__ == "__main__":
    main()
