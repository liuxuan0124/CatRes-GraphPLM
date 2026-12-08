import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd


TEST_DATASETS = ["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ORDER)}
HYDRO = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}
RESIDUE_BACKGROUND = np.asarray(
    [0.078, 0.051, 0.041, 0.052, 0.024, 0.034, 0.059, 0.083, 0.025, 0.062,
     0.092, 0.056, 0.024, 0.044, 0.043, 0.059, 0.055, 0.014, 0.034, 0.072],
    dtype=np.float32,
)
OVERLAP_BACKGROUND = np.asarray([0.504, 0.132, 0.111, 0.243, 0.663, 0.226, 0.117, 0.507, 0.244, 0.043], dtype=np.float32)


def log(message):
    print(message, flush=True)


def exp_dir():
    return Path(__file__).resolve().parent


def project_root():
    return exp_dir().parents[1]


def default_dataset_root():
    return project_root() / "Dataset" / "CD-HIT_dataset"


def normalize_id(raw_id):
    value = str(raw_id).strip().replace(">", "").split()[0]
    if value.endswith(".npy"):
        value = value[:-4]
    if value.startswith("seq_"):
        value = value[4:]
    if "-" in value:
        pdb_id, chain = value.split("-", 1)
    elif "_" in value:
        pdb_id, chain = value.split("_", 1)
    elif len(value) >= 6:
        pdb_id, chain = value[:4], value[5:6]
    else:
        return value.lower()
    chain = chain[:1] if chain else "_"
    if chain in {"", "-", "_"}:
        chain = "_"
    return pdb_id.lower() + "-" + chain.upper()


def read_label_records(label_path):
    lines = Path(label_path).read_text().splitlines()
    records = {}
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if not line.startswith(">"):
            raise ValueError("Malformed label file at line {} in {}".format(index + 1, label_path))
        protein_id = normalize_id(line[1:])
        sequence = lines[index + 1].strip()
        label = [int(x) for x in lines[index + 2].strip()]
        records[protein_id] = {"ID": protein_id, "sequence": sequence, "label": label}
        index += 3
    return records


def id_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_id_withEC.txt"
    return dataset_dir / ("test-" + dataset_name + "_id.txt")


def label_file(dataset_dir, dataset_name):
    if dataset_name == "training_data":
        return dataset_dir / "training_label.txt"
    return dataset_dir / (dataset_name + "_enzyme_label.txt")


def load_dataframe(dataset_root, dataset_name):
    dataset_dir = Path(dataset_root) / dataset_name
    ids = [normalize_id(line) for line in id_file(dataset_dir, dataset_name).read_text().splitlines() if line.strip()]
    records = read_label_records(label_file(dataset_dir, dataset_name))
    rows = []
    missing = []
    for protein_id in ids:
        if protein_id not in records:
            missing.append(protein_id)
            continue
        rows.append(records[protein_id])
    if missing:
        raise KeyError("Missing labels for {}: {}".format(dataset_name, ", ".join(missing[:20])))
    return pd.DataFrame(rows), str(dataset_dir) + os.sep


def load_training_dataframe(dataset_root):
    return load_dataframe(dataset_root, "training_data")[0]


def load_test_dataframe(dataset_root, dataset_name):
    return load_dataframe(dataset_root, dataset_name)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_pickle(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_pssm(sequence_name, data_path):
    return np.load(Path(data_path) / "pssm" / "processed_pssm" / (sequence_name + ".npy")).astype(np.float32)


def load_seqfea(sequence_name, data_path):
    path = Path(data_path) / "seqfea" / (sequence_name + ".npy")
    if not path.exists():
        return None
    return np.load(path).astype(np.float32)


def residue_one_hot(sequence):
    arr = np.zeros((len(sequence), 20), dtype=np.float32)
    for idx, aa in enumerate(sequence):
        aa_idx = AA_TO_INDEX.get(aa.upper())
        if aa_idx is not None:
            arr[idx, aa_idx] = 1.0
    return arr


def overlapping_properties(sequence):
    groups = [
        set("NQSDECTKRHYW"),
        set("KHR"),
        set("DE"),
        set("KHRDE"),
        set("AGCTIVLKHFYWM"),
        set("IVL"),
        set("FYWH"),
        set("PNDTCAGSV"),
        set("ASGC"),
        set("P"),
    ]
    arr = np.zeros((len(sequence), len(groups)), dtype=np.float32)
    for idx, aa in enumerate(sequence.upper()):
        for group_idx, group in enumerate(groups):
            if aa in group:
                arr[idx, group_idx] = 1.0
    return arr


def window_matrix(values, half_window, fill=0.0):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    length, dim = values.shape
    padded = np.full((length + 2 * half_window, dim), fill, dtype=np.float32)
    padded[half_window : half_window + length] = values
    windows = [padded[start : start + 2 * half_window + 1].reshape(-1) for start in range(length)]
    return np.asarray(windows, dtype=np.float32)


def hydrophobicity_features(sequence):
    values = np.asarray([HYDRO.get(aa.upper(), 0.0) for aa in sequence], dtype=np.float32)
    features = []
    for window_size in range(3, 22, 2):
        half = window_size // 2
        padded = np.zeros(len(values) + 2 * half, dtype=np.float32)
        padded[half : half + len(values)] = values
        local = [float(padded[start : start + window_size].mean()) for start in range(len(values))]
        features.append(local)
    return np.asarray(features, dtype=np.float32).T


def pssm_to_wop(raw_pssm):
    pssm = 1.0 / (1.0 + np.exp(-np.asarray(raw_pssm, dtype=np.float32)))
    row_sum = pssm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return (pssm / row_sum).astype(np.float32)


def jsd_score(wop):
    wop = np.asarray(wop, dtype=np.float32)
    bg = RESIDUE_BACKGROUND[None, :]
    mix = 0.5 * wop + 0.5 * bg
    left = np.where(wop > 0, wop * np.log((wop + 1e-8) / (mix + 1e-8)), 0.0)
    right = bg * np.log((bg + 1e-8) / (mix + 1e-8))
    return (0.5 * (left.sum(axis=1) + right.sum(axis=1))).astype(np.float32)


def vjsd_score(wop):
    wop = np.asarray(wop, dtype=np.float32)
    jsd = jsd_score(wop)
    jsd_norm = normalize_vector(jsd)
    sums = np.zeros((len(wop), 10), dtype=np.float32)
    idx = [
        [2, 5, 15, 3, 6, 4, 16, 11, 1, 8, 18, 17],
        [11, 8, 1],
        [3, 6],
        [11, 8, 1, 3, 6],
        [0, 7, 4, 16, 9, 19, 10, 11, 8, 13, 18, 17, 12],
        [9, 19, 10],
        [13, 18, 17, 8],
        [14, 2, 3, 16, 4, 0, 7, 15, 19],
        [0, 15, 7, 4],
        [14],
    ]
    for col, indices in enumerate(idx):
        sums[:, col] = wop[:, indices].sum(axis=1)
    rvd = np.where(sums > 0, sums * np.log((sums + 1e-8) / (OVERLAP_BACKGROUND[None, :] + 1e-8)), 0.0).sum(axis=1)
    rvd_norm = normalize_vector(rvd)
    return np.sqrt(jsd_norm * jsd_norm + rvd_norm * rvd_norm).astype(np.float32)


def normalize_vector(values):
    values = np.asarray(values, dtype=np.float32)
    span = float(values.max() - values.min()) if len(values) else 0.0
    if span <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - values.min()) / span).astype(np.float32)


PSSM166_RES_OFFSETS = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     -10, -10, -10, -10, -7, -7, -7, -7, -7, -7, -7, -7, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6,
     -5, -5, -5, -5, -5, -5, -5, -5, -5, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,
     -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3,
     -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2,
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
     3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,
     5, 5, 6, 7, 7, 8, 8, 9],
    dtype=np.int64,
)
PSSM166_FEATURE_INDEX = np.asarray(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
     3, 10, 11, 13, 2, 3, 4, 6, 7, 14, 16, 17, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20,
     2, 3, 4, 6, 7, 9, 12, 15, 20, 2, 3, 4, 6, 7, 8, 9, 10, 12, 15, 17, 20,
     2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 20,
     1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 19, 20,
     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
     1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19,
     2, 4, 6, 7, 8, 9, 11, 12, 13, 16, 17, 19, 20,
     2, 4, 6, 7, 9, 12, 15, 1, 2, 4, 6, 7, 9, 12, 17, 4, 12, 4, 2, 12, 1, 10, 5],
    dtype=np.int64,
) - 1


def pssm166_features(wop):
    length = len(wop)
    out = np.zeros((length, len(PSSM166_RES_OFFSETS)), dtype=np.float32)
    for row in range(length):
        positions = row + PSSM166_RES_OFFSETS
        valid = (positions >= 0) & (positions < length)
        out[row, valid] = wop[positions[valid], PSSM166_FEATURE_INDEX[valid]]
    return out


def build_protein_features(sequence_name, sequence, labels, data_path, half_window=6, include_seqfea=True, include_pssm166=True):
    raw_pssm = load_pssm(sequence_name, data_path)
    seqfea = load_seqfea(sequence_name, data_path) if include_seqfea else None
    length = min(len(sequence), len(labels), len(raw_pssm))
    if seqfea is not None:
        length = min(length, len(seqfea))
    if length != len(sequence) or length != len(labels) or length != len(raw_pssm):
        log(
            "[WARN] length mismatch for {}: seq={}, label={}, pssm={}, using {}".format(
                sequence_name, len(sequence), len(labels), len(raw_pssm), length
            )
        )
    sequence = sequence[:length]
    labels = np.asarray(labels[:length], dtype=np.int64)
    raw_pssm = raw_pssm[:length, :20]
    wop = pssm_to_wop(raw_pssm)

    parts = [
        window_matrix(residue_one_hot(sequence), half_window=half_window),
        window_matrix(overlapping_properties(sequence), half_window=half_window),
        window_matrix(hydrophobicity_features(sequence), half_window=half_window),
        window_matrix(jsd_score(wop), half_window=half_window),
        window_matrix(vjsd_score(wop), half_window=half_window),
    ]
    if include_pssm166:
        parts.append(pssm166_features(wop))
    if seqfea is not None:
        parts.append(window_matrix(seqfea[:length], half_window=half_window))
    return np.concatenate(parts, axis=1).astype(np.float32), labels


def sample_training_indices(labels, neg_per_pos=6, seed=0):
    rng = random.Random(seed)
    positives = [idx for idx, value in enumerate(labels) if int(value) == 1]
    negatives = [idx for idx, value in enumerate(labels) if int(value) == 0]
    max_neg = min(len(negatives), len(positives) * neg_per_pos)
    sampled_neg = rng.sample(negatives, max_neg) if max_neg < len(negatives) else negatives
    return sorted(positives + sampled_neg)


def build_matrix(
    dataframe,
    data_path,
    half_window=6,
    include_seqfea=True,
    include_pssm166=True,
    neg_per_pos=None,
    seed=0,
    split_name="data",
):
    xs = []
    ys = []
    total_residues = 0
    selected_residues = 0
    start = time.time()
    for prot_idx, row in enumerate(dataframe.itertuples(index=False), start=1):
        x, y = build_protein_features(
            row.ID,
            row.sequence,
            row.label,
            data_path,
            half_window=half_window,
            include_seqfea=include_seqfea,
            include_pssm166=include_pssm166,
        )
        total_residues += len(y)
        if neg_per_pos is not None:
            keep = sample_training_indices(y, neg_per_pos=neg_per_pos, seed=seed + prot_idx)
            x = x[keep]
            y = y[keep]
        selected_residues += len(y)
        xs.append(x)
        ys.append(y)
        if prot_idx == 1 or prot_idx % 50 == 0 or prot_idx == len(dataframe):
            log(
                "[{}] proteins {}/{} total_residues={} selected_residues={} elapsed={:.1f}s".format(
                    split_name, prot_idx, len(dataframe), total_residues, selected_residues, time.time() - start
                )
            )
    return np.vstack(xs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def binary_metrics(y_true, scores, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {"binary_acc": acc, "precision": precision, "recall": recall, "f1": f1, "mcc": mcc}


def auc_score(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    unique_scores, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if len(unique_scores) < len(scores):
        rank_sums = np.bincount(inverse, weights=ranks)
        avg_ranks = rank_sums / counts
        ranks = avg_ranks[inverse]
    pos_rank_sum = ranks[y_true == 1].sum()
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def auprc_score(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pos = int((y_true == 1).sum())
    if pos == 0:
        return 0.0
    order = np.argsort(-scores)
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true == 1)
    fp = np.cumsum(sorted_true == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / pos
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    return float(np.trapz(precision, recall))


def evaluate_predictions(y_true, scores, threshold=None):
    if threshold is None:
        best = None
        for value in range(0, 101):
            candidate = value / 100.0
            metrics = binary_metrics(y_true, scores, candidate)
            if best is None or metrics["f1"] > best["f1"]:
                best = {**metrics, "threshold": candidate}
        result = best
    else:
        result = {**binary_metrics(y_true, scores, threshold), "threshold": float(threshold)}
    result["AUC"] = auc_score(y_true, scores)
    result["AUPRC"] = auprc_score(y_true, scores)
    return result
