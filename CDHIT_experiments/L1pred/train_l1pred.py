#!/usr/bin/env python3
import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np

from l1pred_core import (
    build_matrix,
    default_dataset_root,
    evaluate_predictions,
    load_training_dataframe,
    log,
    save_json,
    save_pickle,
)


def parse_args():
    parser = argparse.ArgumentParser(description="L1pred-adapted L1 logistic regression baseline on CatSite-GraphPLM data.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--half-window", type=int, default=6, help="L1pred paper default window-size=6 means 6 residues per side.")
    parser.add_argument("--neg-per-pos", type=int, default=6, help="Paper-style negative undersampling ratio.")
    parser.add_argument("--logreg-c", type=float, default=500.0, help="sklearn inverse regularization strength; approx 1 / paper lambda 0.002.")
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--progress-interval", type=int, default=60)
    parser.add_argument("--no-seqfea", action="store_true")
    parser.add_argument("--no-pssm166", action="store_true")
    return parser.parse_args()


def start_heartbeat(label, interval):
    stop_event = threading.Event()

    def run():
        start = time.time()
        while not stop_event.wait(interval):
            log("[{}] still running, elapsed={:.1f}s".format(label, time.time() - start))

    if interval <= 0:
        return stop_event
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return stop_event


def main():
    args = parse_args()
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        raise RuntimeError("L1pred baseline requires scikit-learn in the server environment.") from exc

    dataset_root = Path(args.dataset_root).resolve()
    data_path = str(dataset_root / "training_data") + os.sep
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log("========== L1pred-adapted baseline ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Feature set: RT + OP + ACH + JSD + VJSD + PSSM166={} + seqfea={}".format(not args.no_pssm166, not args.no_seqfea))
    log("Classifier: L1-regularized logistic regression, C={}, max_iter={}".format(args.logreg_c, args.max_iter))

    dataframe = load_training_dataframe(dataset_root)
    split_index = int(len(dataframe) * (1.0 - args.valid_ratio))
    train_dataframe = dataframe.iloc[:split_index].reset_index(drop=True)
    valid_dataframe = dataframe.iloc[split_index:].reset_index(drop=True)
    overlap = sorted(set(train_dataframe["ID"].tolist()).intersection(set(valid_dataframe["ID"].tolist())))
    log("Train proteins: {}, valid proteins: {}".format(len(train_dataframe), len(valid_dataframe)))
    log("Sanity check train/valid overlap: {} proteins".format(len(overlap)))
    if overlap:
        raise ValueError("Train/valid split leakage: {} examples: {}".format(len(overlap), ", ".join(overlap[:20])))

    start = time.time()
    x_train, y_train = build_matrix(
        train_dataframe,
        data_path,
        half_window=args.half_window,
        include_seqfea=not args.no_seqfea,
        include_pssm166=not args.no_pssm166,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
        split_name="train",
    )
    log("Train matrix: X={}, y_pos={}, y_neg={}, elapsed={:.1f}s".format(x_train.shape, int(y_train.sum()), int((y_train == 0).sum()), time.time() - start))

    x_valid, y_valid = build_matrix(
        valid_dataframe,
        data_path,
        half_window=args.half_window,
        include_seqfea=not args.no_seqfea,
        include_pssm166=not args.no_pssm166,
        neg_per_pos=None,
        seed=args.seed,
        split_name="valid",
    )
    log("Valid matrix: X={}, y_pos={}, y_neg={}".format(x_valid.shape, int(y_valid.sum()), int((y_valid == 0).sum())))

    config = {
        "experiment": "L1pred-adapted baseline",
        "paper": "L1pred: A Sequence-Based Prediction Tool for Catalytic Residues in Enzymes with the L1-logreg Classifier",
        "dataset_root": str(dataset_root),
        "split_mode": "SCREEN order-based split: first 90% train, last 10% validation; no random protein split",
        "input_features": "L1pred RT + OP + ACH + JSD + VJSD, optional original-script PSSM166, and CatSite seqfea as replacement for unavailable SS/ASA/Consurf predictors",
        "note": "Original L1pred used PSIPRED SS, RVP-net ASA, and Consurf web scores. This adaptation uses only CatSite-GraphPLM available features to keep comparison on the same dataset/features.",
        "classifier": "sklearn LogisticRegression(penalty='l1', solver='saga')",
        "half_window": args.half_window,
        "neg_per_pos": args.neg_per_pos,
        "logreg_c": args.logreg_c,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "include_seqfea": not args.no_seqfea,
        "include_pssm166": not args.no_pssm166,
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "feature_dim": int(x_train.shape[1]),
        "train_samples": int(len(y_train)),
        "valid_residues": int(len(y_valid)),
    }
    save_json(model_dir / "config.json", config)

    log("Training L1 logistic regression...")
    train_start = time.time()
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l1",
            solver="saga",
            C=args.logreg_c,
            max_iter=args.max_iter,
            tol=args.tol,
            random_state=args.seed,
            n_jobs=-1,
            verbose=1,
        ),
    )
    heartbeat = start_heartbeat("l1-logreg-fit", args.progress_interval)
    try:
        model.fit(x_train, y_train)
    finally:
        heartbeat.set()
    log("L1 logistic regression finished in {:.1f}s".format(time.time() - train_start))

    valid_scores = model.predict_proba(x_valid)[:, 1]
    valid_result = evaluate_predictions(y_valid, valid_scores, threshold=None)
    nonzero = int(np.count_nonzero(model.named_steps["logisticregression"].coef_))
    config["nonzero_coefficients"] = nonzero
    save_json(model_dir / "config.json", config)

    log("========== Evaluate Valid set ==========")
    log("Valid binary acc:  {}".format(valid_result["binary_acc"]))
    log("Valid precision:  {}".format(valid_result["precision"]))
    log("Valid recall:  {}".format(valid_result["recall"]))
    log("Valid f1:  {}".format(valid_result["f1"]))
    log("Valid AUC:  {}".format(valid_result["AUC"]))
    log("Valid AUPRC:  {}".format(valid_result["AUPRC"]))
    log("Valid mcc:  {}".format(valid_result["mcc"]))
    log("Threshold:  {}".format(valid_result["threshold"]))
    log("Non-zero coefficients: {}".format(nonzero))

    save_pickle(model_dir / "l1pred_logreg.pkl", model)
    save_json(model_dir / "best_valid_metrics.json", valid_result)
    log("[MODEL] {}".format((model_dir / "l1pred_logreg.pkl").resolve()))
    log("[DONE] Training finished.")


if __name__ == "__main__":
    main()
