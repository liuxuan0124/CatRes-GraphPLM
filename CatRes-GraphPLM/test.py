#!/usr/bin/env python3
import argparse
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from catres_graphplm_core import (
    BATCH_SIZE,
    TEST_DATASETS,
    DualPLMGatedGraphGCN,
    DualPLMGraphDataset,
    default_dataset_root,
    evaluate_predictions,
    load_json,
    load_test_dataframe,
    log,
    move_batch_to_device,
)


def evaluate(model, data_loader, device, logit_shift):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for data in data_loader:
            _, _, labels, node_features, graphs = data
            labels, node_features, graphs = move_batch_to_device(labels, node_features, graphs, device)
            logits = model(node_features, graphs)
            probs = torch.sigmoid(logits - logit_shift)
            y_true.extend(labels.detach().cpu().numpy().astype(int).tolist())
            y_pred.extend(probs.detach().cpu().numpy().tolist())
    return evaluate_predictions(y_true, y_pred, threshold=None)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CatRes-GraphPLM with logit calibration: sigmoid(logits - log(pos_weight)).")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--dataset",
        choices=["all"] + TEST_DATASETS,
        default="all",
        help="Default is all. Reports threshold-dependent metrics under the SCREEN-style oracle Best-F1 protocol.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pos-weight", type=float, default=None, help="Override calibration pos_weight. Default reads config.json.")
    parser.add_argument("--summary", default=str(Path(__file__).resolve().parent / "results" / "test_all_summary.tsv"))
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    model_dir = Path(args.model_dir)
    model_path = Path(args.model_path) if args.model_path else model_dir / "best_model.pt"
    config = load_json(model_dir / "config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    pos_weight = float(args.pos_weight if args.pos_weight is not None else config.get("pos_weight", 30.0))
    if pos_weight <= 0:
        raise ValueError("pos_weight must be positive, got {}".format(pos_weight))
    logit_shift = math.log(pos_weight)
    model = DualPLMGatedGraphGCN(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_gcn_layers=int(config["num_gcn_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    selected = TEST_DATASETS if args.dataset == "all" else [args.dataset]
    log("========== Test CatRes-GraphPLM calibrated ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Model path: {}".format(model_path.resolve()))
    log("Probability: sigmoid(logits - log(pos_weight)); pos_weight={:.6f}, logit_shift={:.6f}".format(pos_weight, logit_shift))
    log("Threshold policy: SCREEN-style oracle Best-F1; each test set searches labels for max F1.")
    log("Threshold-dependent metrics are benchmark-comparison values, not deployment performance at a fixed threshold.")

    results = {}
    for dataset_name in selected:
        log("\n========== Dataset: {} ==========".format(dataset_name))
        dataframe, data_path = load_test_dataframe(dataset_root, dataset_name)
        loader = DataLoader(
            dataset=DualPLMGraphDataset(dataframe, data_path, float(config["map_cutoff"])),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        result = evaluate(model, loader, device, logit_shift)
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
            mean_precision = sum(results[name]["precision"] for name in selected) / len(selected)
            mean_recall = sum(results[name]["recall"] for name in selected) / len(selected)
            mean_f1 = sum(results[name]["f1"] for name in selected) / len(selected)
            mean_mcc = sum(results[name]["mcc"] for name in selected) / len(selected)
            mean_auc = sum(results[name]["AUC"] for name in selected) / len(selected)
            mean_auprc = sum(results[name]["AUPRC"] for name in selected) / len(selected)
            handle.write(
                "MEAN\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\tNA\n".format(
                    mean_precision, mean_recall, mean_f1, mean_mcc, mean_auc, mean_auprc
                )
            )

    if len(selected) > 1:
        log("\n========== Summary ==========")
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
            "MEAN\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\tNA".format(
                mean_precision, mean_recall, mean_f1, mean_mcc, mean_auc, mean_auprc
            )
        )
    log("[SUMMARY] {}".format(summary_path.resolve()))


if __name__ == "__main__":
    main()
