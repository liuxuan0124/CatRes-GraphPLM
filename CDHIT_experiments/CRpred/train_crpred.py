#!/usr/bin/env python3
import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np

from crpred_core import (
    build_matrix,
    default_dataset_root,
    evaluate_predictions,
    load_training_dataframe,
    log,
    mine_crpair_motifs,
    save_json,
    save_pickle,
)


def parse_args():
    parser = argparse.ArgumentParser(description="CRpred-adapted baseline on CatSite-GraphPLM data.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "Model"))
    parser.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--neg-per-pos", type=int, default=6, help="CRpred-style negative undersampling ratio")
    parser.add_argument("--max-crpair", type=int, default=73)
    parser.add_argument("--min-crpair-count", type=int, default=2)
    parser.add_argument("--svm-c", type=float, default=1.5)
    parser.add_argument("--svm-gamma", type=float, default=0.03)
    parser.add_argument("--svm-cache", type=float, default=2000)
    parser.add_argument("--svm-progress-interval", type=int, default=60, help="seconds between SVM training heartbeat logs")
    parser.add_argument("--no-svm-verbose", action="store_true", help="Disable libsvm verbose optimization output")
    parser.add_argument("--no-seqfea", action="store_true", help="Disable local seqfea features")
    parser.add_argument("--no-probability", action="store_true", help="Use sigmoid(decision_function) instead of SVC probabilities")
    return parser.parse_args()


def predict_scores(model, x, use_probability):
    if use_probability:
        return model.predict_proba(x)[:, 1]
    decision = model.decision_function(x)
    decision = np.asarray(decision, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-decision))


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
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except Exception as exc:
        raise RuntimeError(
            "CRpred baseline requires scikit-learn in the server environment. "
            "Install scikit-learn or run in the same environment used by the main project."
        ) from exc

    dataset_root = Path(args.dataset_root).resolve()
    data_path = str(dataset_root / "training_data") + os.sep
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log("========== CRpred-adapted baseline ==========")
    log("Dataset root: {}".format(dataset_root))
    log("Feature set: ResType + PSSM(21-window) + entropy(PSSM, 21-window) + hydrophobicity + CRPair + seqfea={}".format(not args.no_seqfea))
    log(
        "SVM: RBF, C={}, gamma={}, probability={}, verbose={}, heartbeat={}s".format(
            args.svm_c,
            args.svm_gamma,
            not args.no_probability,
            not args.no_svm_verbose,
            args.svm_progress_interval,
        )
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

    log("Mining CRPair motifs from training split only...")
    motifs = mine_crpair_motifs(train_dataframe, max_motifs=args.max_crpair, min_count=args.min_crpair_count)
    log("CRPair motifs selected: {}".format(len(motifs)))

    start = time.time()
    x_train, y_train = build_matrix(
        train_dataframe,
        data_path,
        motifs,
        include_seqfea=not args.no_seqfea,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
        split_name="train",
    )
    log("Train matrix: X={}, y_pos={}, y_neg={}, elapsed={:.1f}s".format(x_train.shape, int(y_train.sum()), int((y_train == 0).sum()), time.time() - start))

    x_valid, y_valid = build_matrix(
        valid_dataframe,
        data_path,
        motifs,
        include_seqfea=not args.no_seqfea,
        neg_per_pos=None,
        seed=args.seed,
        split_name="valid",
    )
    log("Valid matrix: X={}, y_pos={}, y_neg={}".format(x_valid.shape, int(y_valid.sum()), int((y_valid == 0).sum())))

    config = {
        "experiment": "CRpred-adapted baseline",
        "paper": "Accurate sequence-based prediction of catalytic residues, Bioinformatics 2008",
        "dataset_root": str(dataset_root),
        "split_mode": "SCREEN order-based split: first 90% train, last 10% validation; seed does not affect split",
        "input_features": "ResType one-hot + processed PSSM 21-window + PSSM entropy 21-window + Eisenberg hydrophobicity windows + train-mined CRPair motifs + optional seqfea",
        "note": "Original CRpred used PSI-BLAST PSSM/WOP and CRPair motifs from ST-1109. This adaptation uses CatSite-GraphPLM processed PSSM and mines CRPair motifs from the training split only.",
        "model": "RBF SVM",
        "svm_c": args.svm_c,
        "svm_gamma": args.svm_gamma,
        "svm_probability": not args.no_probability,
        "svm_verbose": not args.no_svm_verbose,
        "svm_progress_interval": args.svm_progress_interval,
        "neg_per_pos": args.neg_per_pos,
        "include_seqfea": not args.no_seqfea,
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "feature_dim": int(x_train.shape[1]),
        "crpair_count": len(motifs),
        "train_samples": int(len(y_train)),
        "valid_residues": int(len(y_valid)),
    }
    save_json(model_dir / "config.json", config)
    save_json(model_dir / "crpair_motifs.json", motifs)

    log("Training RBF SVM...")
    if not args.no_probability:
        log("Note: probability=True runs an extra libsvm probability calibration step and can be slow.")
    log("SVM heartbeat will print every {} seconds until fitting is finished.".format(args.svm_progress_interval))
    train_start = time.time()
    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=args.svm_c,
            gamma=args.svm_gamma,
            kernel="rbf",
            probability=not args.no_probability,
            cache_size=args.svm_cache,
            random_state=args.seed,
            verbose=not args.no_svm_verbose,
        ),
    )
    heartbeat = start_heartbeat("svm-fit", args.svm_progress_interval)
    try:
        model.fit(x_train, y_train)
    finally:
        heartbeat.set()
    log("SVM training finished in {:.1f}s".format(time.time() - train_start))

    log("========== Evaluate Valid set ==========")
    valid_scores = predict_scores(model, x_valid, use_probability=not args.no_probability)
    valid_result = evaluate_predictions(y_valid, valid_scores, threshold=None)
    log("Valid binary acc:  {}".format(valid_result["binary_acc"]))
    log("Valid precision:  {}".format(valid_result["precision"]))
    log("Valid recall:  {}".format(valid_result["recall"]))
    log("Valid f1:  {}".format(valid_result["f1"]))
    log("Valid AUC:  {}".format(valid_result["AUC"]))
    log("Valid AUPRC:  {}".format(valid_result["AUPRC"]))
    log("Valid mcc:  {}".format(valid_result["mcc"]))
    log("Threshold:  {}".format(valid_result["threshold"]))

    save_pickle(model_dir / "crpred_svm.pkl", model)
    save_json(model_dir / "best_valid_metrics.json", valid_result)
    log("[MODEL] {}".format((model_dir / "crpred_svm.pkl").resolve()))
    log("[DONE] Training finished.")


if __name__ == "__main__":
    main()
