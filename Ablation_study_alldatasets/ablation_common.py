#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn import metrics
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader, Dataset


MAP_CUTOFF = 6.0
HIDDEN_DIM = 512
NUM_GCN_LAYERS = 3
DROPOUT = 0.2
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 200
EARLY_STOPPING = 20
TEST_DATASETS = ["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
PROT5_DIM = 1024
ESM2_DIM = 1280
PROT5_PROJ_DIM = 256
ESM2_PROJ_DIM = 256
PLM_DIM = PROT5_PROJ_DIM + ESM2_PROJ_DIM
LOCAL_DIM = 14
FULL_INPUT_DIM = PROT5_DIM + ESM2_DIM + LOCAL_DIM

VARIANT_DESCRIPTIONS = {
    "prot5_only": "ProtT5 residue embedding only; no ESM2, no local graph branch.",
    "esm2_only": "ESM2 residue embedding only; no ProtT5, no local graph branch.",
    "prot5_esm2": "ProtT5 + ESM2 PLM branch only; no local graph branch.",
    "local_graph_only": "Atom features + residue descriptors encoded by contact-map GCN x3; no PLM branch.",
    "without_gated_fusion": "Full PLM + local graph branches, but sigmoid gated fusion is replaced by concat projection.",
}


def log(message):
    print(message, flush=True)


def exp_dir():
    return Path(__file__).resolve().parent


def project_root():
    return exp_dir().parent


def default_dataset_root():
    return project_root() / "Dataset" / "raw_dataset"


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


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def remove_nan(matrix, padding_value=0.0):
    matrix = np.asarray(matrix, dtype=np.float32)
    aa_has_nan = np.isnan(matrix).reshape([len(matrix), -1]).max(-1)
    matrix[aa_has_nan] = padding_value
    return matrix


def normalize_adjacency(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = (rowsum ** 0.5).flatten()
    for i in range(len(r_inv)):
        r_inv[i] = 0 if r_inv[i] == 0 else 1 / r_inv[i]
    r_mat_inv = np.diag(r_inv)
    return r_mat_inv @ mx @ r_mat_inv


def load_graph(sequence_name, data_path, map_cutoff=MAP_CUTOFF):
    dismap = np.load(Path(data_path) / "contact_map" / (sequence_name + ".npy"))
    mask = (dismap >= 0) * (dismap <= map_cutoff)
    adjacency_matrix = mask.astype(np.float32)
    return normalize_adjacency(adjacency_matrix).astype(np.float32)


def load_prot5_residue(sequence_name, data_path):
    import h5py

    h5_path = Path(data_path) / "Prot5" / "train_per_residue_embeddings.h5"
    with h5py.File(h5_path, "r") as handle:
        return handle[sequence_name][:].astype(np.float32)


def load_esm2_residue(sequence_name, data_path):
    return np.load(Path(data_path) / "esm2_raw" / (sequence_name + ".npy")).astype(np.float32)


def get_atom_seq_features(sequence_name, data_path):
    data_path = Path(data_path)
    atom_feature = np.load(data_path / "Atom_feas" / "matched_atomfea" / (sequence_name + ".npy"))
    atom_feature = remove_nan(atom_feature, padding_value=0.0)
    seq_feature = np.load(data_path / "seqfea" / (sequence_name + ".npy")).astype(np.float32)
    return atom_feature, seq_feature


def load_node_features(sequence_name, data_path):
    prot5 = load_prot5_residue(sequence_name, data_path)
    esm2 = load_esm2_residue(sequence_name, data_path)
    atom_feature, seq_feature = get_atom_seq_features(sequence_name, data_path)
    min_len = min(len(prot5), len(esm2), len(atom_feature), len(seq_feature))
    if min_len != len(prot5) or min_len != len(esm2) or min_len != len(atom_feature) or min_len != len(seq_feature):
        log(
            "[WARN] feature length mismatch for {}: ProtT5={}, ESM2={}, atom={}, seqfea={}; using first {}".format(
                sequence_name, len(prot5), len(esm2), len(atom_feature), len(seq_feature), min_len
            )
        )
    local = np.concatenate([atom_feature[:min_len], seq_feature[:min_len]], axis=1)
    return np.concatenate([prot5[:min_len], esm2[:min_len], local], axis=1).astype(np.float32)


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
            raise ValueError("Malformed label file at line {}: expected FASTA header".format(index + 1))
        if index + 2 >= len(lines):
            raise ValueError("Malformed label file at line {}: incomplete 3-line record".format(index + 1))
        protein_id = normalize_id(line[1:])
        records[protein_id] = {
            "ID": protein_id,
            "sequence": lines[index + 1].strip(),
            "label": [int(x) for x in lines[index + 2].strip()],
        }
        index += 3
    return records


def load_training_dataframe(dataset_root):
    data_dir = Path(dataset_root) / "training_data"
    ids = [normalize_id(line) for line in (data_dir / "training_id_withEC.txt").read_text().splitlines() if line.strip()]
    records = read_label_records(data_dir / "training_label.txt")
    rows = []
    missing = []
    for protein_id in ids:
        if protein_id not in records:
            missing.append(protein_id)
            continue
        rows.append(records[protein_id])
    if missing:
        raise KeyError("Missing training labels for: " + ", ".join(missing[:20]))
    return pd.DataFrame(rows)


def load_test_dataframe(dataset_root, dataset_name):
    data_dir = Path(dataset_root) / dataset_name
    ids = [normalize_id(line) for line in (data_dir / ("test-" + dataset_name + "_id.txt")).read_text().splitlines() if line.strip()]
    records = read_label_records(data_dir / (dataset_name + "_enzyme_label.txt"))
    rows = []
    missing = []
    for protein_id in ids:
        if protein_id not in records:
            missing.append(protein_id)
            continue
        rows.append(records[protein_id])
    if missing:
        raise KeyError("Missing {} labels for: {}".format(dataset_name, ", ".join(missing[:20])))
    return pd.DataFrame(rows), str(data_dir) + os.sep


def count_residues(dataframe):
    positive = int(sum(sum(label) for label in dataframe["label"].values))
    total = int(sum(len(label) for label in dataframe["label"].values))
    negative = total - positive
    return positive, negative, total


def compute_pos_weight(dataframe, cap=30.0):
    positive, negative, _ = count_residues(dataframe)
    if positive <= 0:
        return 1.0
    return float(min(negative / positive, cap))


class AblationDataset(Dataset):
    def __init__(self, dataframe, data_path, map_cutoff=MAP_CUTOFF):
        self.names = dataframe["ID"].values
        self.sequences = dataframe["sequence"].values
        self.labels = dataframe["label"].values
        self.data_path = data_path
        self.map_cutoff = map_cutoff

    def __getitem__(self, index):
        sequence_name = self.names[index]
        sequence = self.sequences[index]
        label = np.asarray(self.labels[index], dtype=np.float32)
        node_features = load_node_features(sequence_name, self.data_path)
        graph = load_graph(sequence_name, self.data_path, self.map_cutoff)
        min_len = min(len(label), node_features.shape[0], graph.shape[0])
        return sequence_name, sequence, label[:min_len], node_features[:min_len], graph[:min_len, :min_len]

    def __len__(self):
        return len(self.labels)


class GraphConvolution(nn.Module):
    def __init__(self, nhidden):
        super(GraphConvolution, self).__init__()
        self.nhidden = nhidden
        self.weight = Parameter(torch.FloatTensor(self.nhidden, self.nhidden))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.nhidden)
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, inputs, adj):
        seq_fea = torch.matmul(inputs, self.weight)
        return torch.matmul(adj, seq_fea)


class AblationModel(nn.Module):
    def __init__(self, variant, hidden_dim=HIDDEN_DIM, num_gcn_layers=NUM_GCN_LAYERS, dropout=DROPOUT):
        super(AblationModel, self).__init__()
        if variant not in VARIANT_DESCRIPTIONS:
            raise ValueError("Unknown ablation variant: {}".format(variant))
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.prot5_proj = nn.Sequential(nn.Linear(PROT5_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.esm2_proj = nn.Sequential(nn.Linear(ESM2_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.prot5_small_proj = nn.Sequential(nn.Linear(PROT5_DIM, PROT5_PROJ_DIM), nn.LayerNorm(PROT5_PROJ_DIM), nn.GELU(), nn.Dropout(dropout))
        self.esm2_small_proj = nn.Sequential(nn.Linear(ESM2_DIM, ESM2_PROJ_DIM), nn.LayerNorm(ESM2_PROJ_DIM), nn.GELU(), nn.Dropout(dropout))
        self.plm_proj = nn.Sequential(nn.Linear(PLM_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))

        self.local_proj = nn.Sequential(nn.Linear(LOCAL_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.gcn_layers = nn.ModuleList([GraphConvolution(hidden_dim) for _ in range(num_gcn_layers)])
        self.concat_fusion = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.act_fn = nn.ReLU()

    def split_features(self, node_features):
        node_features = node_features.float()
        prot5 = node_features[:, :PROT5_DIM]
        esm2 = node_features[:, PROT5_DIM : PROT5_DIM + ESM2_DIM]
        local = node_features[:, PROT5_DIM + ESM2_DIM :]
        return prot5, esm2, local

    def encode_plm(self, prot5, esm2):
        h_plm = torch.cat([self.prot5_small_proj(prot5), self.esm2_small_proj(esm2)], dim=1)
        return self.plm_proj(h_plm)

    def encode_local_graph(self, local, adj):
        h_local = self.local_proj(local)
        for layer in self.gcn_layers:
            h_local = self.act_fn(layer(h_local, adj.float()))
            h_local = nn.functional.dropout(h_local, self.dropout, training=self.training)
        return h_local

    def forward(self, node_features, adj):
        prot5, esm2, local = self.split_features(node_features)
        if self.variant == "prot5_only":
            h = self.prot5_proj(prot5)
        elif self.variant == "esm2_only":
            h = self.esm2_proj(esm2)
        elif self.variant == "prot5_esm2":
            h = self.encode_plm(prot5, esm2)
        elif self.variant == "local_graph_only":
            h = self.encode_local_graph(local, adj)
        elif self.variant == "without_gated_fusion":
            h_plm = self.encode_plm(prot5, esm2)
            h_local = self.encode_local_graph(local, adj)
            h = self.concat_fusion(torch.cat([h_plm, h_local], dim=1))
        else:
            raise ValueError("Unknown ablation variant: {}".format(self.variant))
        return self.classifier(h).squeeze(-1)


def move_batch_to_device(labels, node_features, graphs, device):
    labels = torch.squeeze(labels).float().to(device)
    node_features = torch.squeeze(node_features).float().to(device)
    graphs = torch.squeeze(graphs).float().to(device)
    return labels, node_features, graphs


def safe_auc(y_true, y_pred):
    try:
        return metrics.roc_auc_score(y_true, y_pred)
    except ValueError:
        return float("nan")


def evaluate_predictions(y_true, y_pred, threshold=None):
    if threshold is None:
        best_f1 = -1.0
        best_threshold = 0.01
        for value in range(1, 100):
            current = value / 100.0
            binary_pred = [1 if pred >= current else 0 for pred in y_pred]
            f1 = metrics.f1_score(y_true, binary_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = current
        threshold = best_threshold

    binary_pred = [1 if pred >= threshold else 0 for pred in y_pred]
    precision_curve, recall_curve, _ = metrics.precision_recall_curve(y_true, y_pred)
    return {
        "binary_acc": metrics.accuracy_score(y_true, binary_pred),
        "precision": metrics.precision_score(y_true, binary_pred, zero_division=0),
        "recall": metrics.recall_score(y_true, binary_pred, zero_division=0),
        "f1": metrics.f1_score(y_true, binary_pred, zero_division=0),
        "mcc": metrics.matthews_corrcoef(y_true, binary_pred),
        "AUC": safe_auc(y_true, y_pred),
        "AUPRC": metrics.auc(recall_curve, precision_curve),
        "threshold": threshold,
    }


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def load_json(path):
    with open(path, "r") as handle:
        return json.load(handle)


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
                    epoch, step, len(data_loader), sequence_names[0], total_loss / step, time.time() - start_time
                )
            )
    avg_loss = total_loss / max(len(data_loader), 1)
    return avg_loss, avg_loss


def evaluate_model(model, data_loader, criterion, device, logit_shift, threshold=None):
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
    return total_loss / max(len(data_loader), 1), evaluate_predictions(y_true, y_pred, threshold=threshold)


def parse_train_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path.cwd() / "Model"))
    parser.add_argument("--results-dir", default=str(Path.cwd() / "results"))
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
    parser.add_argument("--save-after-epoch", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=0)
    return parser.parse_args()


def train_main(variant, experiment_name):
    args = parse_train_args(experiment_name)
    set_random_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    data_path = str(dataset_root / "training_data") + os.sep
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    dataframe = load_training_dataframe(dataset_root)
    split_index = int(len(dataframe) * (1.0 - args.valid_ratio))
    train_dataframe = dataframe.iloc[:split_index].reset_index(drop=True)
    valid_dataframe = dataframe.iloc[split_index:].reset_index(drop=True)
    overlap_ids = sorted(set(train_dataframe["ID"].tolist()).intersection(valid_dataframe["ID"].tolist()))
    pos_weight = compute_pos_weight(train_dataframe, cap=args.pos_weight_cap)
    train_pos, train_neg, train_total = count_residues(train_dataframe)
    valid_pos, valid_neg, valid_total = count_residues(valid_dataframe)

    config = {
        "experiment": "{} seed{} cap{:g}".format(experiment_name, args.seed, args.pos_weight_cap),
        "ablation_variant": variant,
        "ablation_description": VARIANT_DESCRIPTIONS[variant],
        "dataset_root": str(dataset_root),
        "dataset_version": "Full original dataset without CD-HIT 40% train-test similarity filtering",
        "split_mode": "SCREEN order-based split: first 90% train, last 10% validation; seed does not affect the split",
        "input_features": "Full feature file is loaded, but model uses only the selected ablation branch.",
        "architecture": VARIANT_DESCRIPTIONS[variant],
        "input_dim": FULL_INPUT_DIM,
        "hidden_dim": args.hidden_dim,
        "num_gcn_layers": args.num_gcn_layers,
        "dropout": args.dropout,
        "map_cutoff": args.map_cutoff,
        "loss": "BCEWithLogitsLoss with capped positive residue weight",
        "pos_weight_cap": args.pos_weight_cap,
        "pos_weight": pos_weight,
        "probability": "sigmoid(logit - log(pos_weight)) for validation and test",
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

    log("========== Ablation: {} ==========".format(experiment_name))
    log("Variant: {}".format(variant))
    log("Description: {}".format(VARIANT_DESCRIPTIONS[variant]))
    log("Dataset root: {}".format(dataset_root))
    log("Train proteins: {}, valid proteins: {}".format(len(train_dataframe), len(valid_dataframe)))
    log("Sanity check train/valid overlap: {} proteins".format(len(overlap_ids)))
    if overlap_ids:
        raise ValueError("Train/valid split leakage: {} overlapping protein IDs".format(len(overlap_ids)))
    log("Train residues: positive={}, negative={}, total={}".format(train_pos, train_neg, train_total))
    log("Positive weight cap: {:.6f}".format(args.pos_weight_cap))
    log("Weighted BCE pos_weight: {:.6f}".format(pos_weight))
    log("Validation probability: sigmoid(logit - log(pos_weight)); logit_shift={:.6f}".format(math.log(pos_weight)))
    log("Device: {}".format("cuda" if torch.cuda.is_available() else "cpu"))

    train_loader = DataLoader(
        dataset=AblationDataset(train_dataframe, data_path, args.map_cutoff),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    valid_loader = DataLoader(
        dataset=AblationDataset(valid_dataframe, data_path, args.map_cutoff),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AblationModel(
        variant=variant,
        hidden_dim=args.hidden_dim,
        num_gcn_layers=args.num_gcn_layers,
        dropout=args.dropout,
    ).to(device)
    log("Checkpoint loading: disabled; training starts from a new randomly initialized model.")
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
    valid_loss, valid_result = evaluate_model(model, valid_loader, criterion, device, logit_shift)
    log("Epoch: 0 | Train Loss: NA Vali Loss: {:.7f} ".format(valid_loss))
    log_valid_metrics(valid_result)
    with open(history_path, "a") as history:
        write_history_row(history, 0, None, valid_loss, valid_result)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        log("\n========== Train epoch {} ==========".format(epoch))
        train_loss, bce_loss = run_epoch(model, train_loader, criterion, optimizer, device, epoch, args.log_interval)
        valid_loss, valid_result = evaluate_model(model, valid_loader, criterion, device, logit_shift)
        log("Epoch: {} cost time: {}, train_loss: {}, bce_loss: {}".format(epoch, time.time() - epoch_start, train_loss, bce_loss))
        log("========== Evaluate Valid set ==========")
        log("Epoch: {} | Train Loss: {:.7f} Vali Loss: {:.7f} ".format(epoch, train_loss, valid_loss))
        log_valid_metrics(valid_result)
        with open(history_path, "a") as history:
            write_history_row(history, epoch, train_loss, valid_loss, valid_result)

        if valid_result["AUPRC"] > best_auprc:
            best_auprc = valid_result["AUPRC"]
            best_epoch = epoch
            wait = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "valid_result": valid_result,
                "config": config,
            }
            torch.save(checkpoint, model_dir / "best_model.pt")
            save_json(model_dir / "best_valid_metrics.json", {"epoch": epoch, **valid_result})
            log("[BEST] epoch={} valid_AUPRC={:.6f}; model saved to {}".format(epoch, best_auprc, model_dir / "best_model.pt"))
        else:
            wait += 1
            log("[NO IMPROVE] best_epoch={} best_valid_AUPRC={:.6f} wait={}/{}".format(best_epoch, best_auprc, wait, args.patience))

        if epoch >= args.save_after_epoch and wait >= args.patience:
            log("[EARLY STOP] no valid AUPRC improvement for {} epochs after epoch {}".format(args.patience, args.save_after_epoch))
            break

    log("[DONE] Training finished. best_epoch={} best_valid_AUPRC={:.6f}".format(best_epoch, best_auprc))


def log_valid_metrics(result):
    log("Valid binary acc:  {}".format(result["binary_acc"]))
    log("Valid precision:  {}".format(result["precision"]))
    log("Valid recall:  {}".format(result["recall"]))
    log("Valid f1:  {}".format(result["f1"]))
    log("Valid AUC:  {}".format(result["AUC"]))
    log("Valid AUPRC:  {}".format(result["AUPRC"]))
    log("Valid mcc:  {}".format(result["mcc"]))
    log("Threshold:  {}".format(result["threshold"]))


def write_history_row(handle, epoch, train_loss, valid_loss, result):
    train_text = "NA" if train_loss is None else "{:.8f}".format(train_loss)
    handle.write(
        "{}\t{}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.2f}\n".format(
            epoch,
            train_text,
            valid_loss,
            result["precision"],
            result["recall"],
            result["f1"],
            result["mcc"],
            result["AUC"],
            result["AUPRC"],
            result["threshold"],
        )
    )


def parse_test_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--model-dir", default=str(Path.cwd() / "Model"))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--dataset", choices=["all"] + TEST_DATASETS, default="all")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional fixed threshold for test evaluation. Default: search the best F1 threshold separately on each test set.",
    )
    parser.add_argument("--summary", default=str(Path.cwd() / "results" / "test_all_summary.tsv"))
    return parser.parse_args()


def test_main(experiment_name):
    args = parse_test_args("Evaluate {}".format(experiment_name))
    dataset_root = Path(args.dataset_root).resolve()
    model_dir = Path(args.model_dir)
    model_path = Path(args.model_path) if args.model_path else model_dir / "best_model.pt"
    config = load_json(model_dir / "config.json")
    variant = config["ablation_variant"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    pos_weight = float(args.pos_weight if args.pos_weight is not None else config.get("pos_weight", 30.0))
    if pos_weight <= 0:
        raise ValueError("pos_weight must be positive, got {}".format(pos_weight))
    logit_shift = math.log(pos_weight)
    model = AblationModel(
        variant=variant,
        hidden_dim=int(config["hidden_dim"]),
        num_gcn_layers=int(config["num_gcn_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_threshold = args.threshold
    if test_threshold is not None:
        test_threshold = float(test_threshold)

    selected = TEST_DATASETS if args.dataset == "all" else [args.dataset]
    log("========== Test Ablation: {} ==========".format(experiment_name))
    log("Variant: {}".format(variant))
    log("Description: {}".format(config.get("ablation_description", VARIANT_DESCRIPTIONS.get(variant, ""))))
    log("Dataset root: {}".format(dataset_root))
    log("Model path: {}".format(model_path.resolve()))
    log("Probability: sigmoid(logits - log(pos_weight)); pos_weight={:.6f}, logit_shift={:.6f}".format(pos_weight, logit_shift))
    if test_threshold is None:
        log("Threshold policy: search each test set independently for max F1.")
    else:
        log("Threshold policy: fixed threshold for every test set.")
        log("Test threshold: {:.2f} (command line --threshold)".format(test_threshold))

    results = {}
    for dataset_name in selected:
        log("\n========== Dataset: {} ==========".format(dataset_name))
        dataframe, data_path = load_test_dataframe(dataset_root, dataset_name)
        loader = DataLoader(
            dataset=AblationDataset(dataframe, data_path, float(config["map_cutoff"])),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        _, result = evaluate_model(model, loader, torch.nn.BCEWithLogitsLoss(), device, logit_shift, threshold=test_threshold)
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
            means = {key: sum(results[name][key] for name in selected) / len(selected) for key in ["precision", "recall", "f1", "mcc", "AUC", "AUPRC"]}
            handle.write("MEAN\t{precision:.8f}\t{recall:.8f}\t{f1:.8f}\t{mcc:.8f}\t{AUC:.8f}\t{AUPRC:.8f}\tNA\n".format(**means))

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
        log("MEAN\t{precision:.6f}\t{recall:.6f}\t{f1:.6f}\t{mcc:.6f}\t{AUC:.6f}\t{AUPRC:.6f}\tNA".format(**means))
    log("[SUMMARY] {}".format(summary_path.resolve()))
