#!/usr/bin/env python3
import argparse
from pathlib import Path

from l1pred_core import (
    TEST_DATASETS,
    build_matrix,
    default_dataset_root,
    evaluate_predictions,
    load_json,
    load_pickle,
    load_test_dataframe,
    log,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Test L1pred-adapted baseline with SCREEN-style per-dataset thresholds.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--dataset", choices=["all"] + TEST_DATASETS, default="all")
    parser.add_argument("--summary", default=str(Path(__file__).resolve().parent / "results" / "test_all_summary.tsv"))
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    model_dir = Path(args.model_dir)
    config = load_json(model_dir / "config.json")
    model = load_pickle(model_dir / "l1pred_logreg.pkl")
    selected = TEST_DATASETS if args.dataset == "all" else [args.dataset]

    log("========== Test L1pred-adapted baseline ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Model path: {}".format((model_dir / "l1pred_logreg.pkl").resolve()))
    log("Threshold policy: search each test set independently for max F1, same as SCREEN-style evaluation.")

    results = {}
    for dataset_name in selected:
        log("")
        log("========== Dataset: {} ==========".format(dataset_name))
        dataframe, data_path = load_test_dataframe(dataset_root, dataset_name)
        x_test, y_test = build_matrix(
            dataframe,
            data_path,
            half_window=int(config.get("half_window", 6)),
            include_seqfea=bool(config.get("include_seqfea", True)),
            include_pssm166=bool(config.get("include_pssm166", True)),
            neg_per_pos=None,
            seed=0,
            split_name=dataset_name,
        )
        scores = model.predict_proba(x_test)[:, 1]
        result = evaluate_predictions(y_test, scores, threshold=None)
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
