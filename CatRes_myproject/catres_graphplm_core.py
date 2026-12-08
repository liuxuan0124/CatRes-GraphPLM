import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn import metrics
from torch.nn.parameter import Parameter
from torch.utils.data import Dataset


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
    return np.concatenate(
        [prot5[:min_len], esm2[:min_len], atom_feature[:min_len], seq_feature[:min_len]],
        axis=1,
    ).astype(np.float32)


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
    ids = [
        normalize_id(line)
        for line in (data_dir / "training_id_withEC.txt").read_text().splitlines()
        if line.strip()
    ]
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
    ids = [
        normalize_id(line)
        for line in (data_dir / ("test-" + dataset_name + "_id.txt")).read_text().splitlines()
        if line.strip()
    ]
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


class DualPLMGraphDataset(Dataset):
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
        return (
            sequence_name,
            sequence,
            label[:min_len],
            node_features[:min_len],
            graph[:min_len, :min_len],
        )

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


class DualPLMGatedGraphGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, num_gcn_layers=NUM_GCN_LAYERS, dropout=DROPOUT):
        super(DualPLMGatedGraphGCN, self).__init__()
        self.prot5_dim = PROT5_DIM
        self.esm2_dim = ESM2_DIM
        self.local_dim = input_dim - self.prot5_dim - self.esm2_dim
        if self.local_dim <= 0:
            raise ValueError("input_dim must include ProtT5, ESM2, atom and seqfea dimensions")
        if self.local_dim != LOCAL_DIM:
            log("[WARN] expected local atom+seqfea dim {}, got {}".format(LOCAL_DIM, self.local_dim))

        self.prot5_proj = nn.Sequential(
            nn.Linear(self.prot5_dim, PROT5_PROJ_DIM),
            nn.LayerNorm(PROT5_PROJ_DIM),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.esm2_proj = nn.Sequential(
            nn.Linear(self.esm2_dim, ESM2_PROJ_DIM),
            nn.LayerNorm(ESM2_PROJ_DIM),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_proj = nn.Sequential(
            nn.Linear(self.local_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.plm_proj = nn.Sequential(
            nn.Linear(PLM_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gcn_layers = nn.ModuleList([GraphConvolution(hidden_dim) for _ in range(num_gcn_layers)])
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
        self.dropout = dropout

    def forward(self, node_features, adj):
        node_features = node_features.float()
        prot5 = node_features[:, :self.prot5_dim]
        esm2 = node_features[:, self.prot5_dim : self.prot5_dim + self.esm2_dim]
        local = node_features[:, self.prot5_dim + self.esm2_dim :]

        h_plm = torch.cat([self.prot5_proj(prot5), self.esm2_proj(esm2)], dim=1)
        h_plm = self.plm_proj(h_plm)

        h_local = self.local_proj(local)
        for layer in self.gcn_layers:
            h_local = self.act_fn(layer(h_local, adj.float()))
            h_local = nn.functional.dropout(h_local, self.dropout, training=self.training)

        gate = torch.sigmoid(self.gate_mlp(torch.cat([h_plm, h_local], dim=1)))
        h_fused = gate * h_local + (1.0 - gate) * h_plm
        return self.classifier(h_fused).squeeze(-1)


def infer_input_dim(dataframe, data_path):
    first_id = dataframe.iloc[0]["ID"]
    return int(load_node_features(first_id, data_path).shape[1])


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
        # SCREEN-style oracle Best-F1 protocol: test labels choose the threshold.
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
