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
import torch.nn.functional as F
from torch.utils.data import Dataset


TEST_DATASETS = ["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"]
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"

ATCHLEY = {
    "A": [-0.591, -1.302, -0.733, 1.570, -0.146],
    "C": [-1.343, 0.465, -0.862, -1.020, -0.255],
    "D": [1.050, 0.302, -3.656, -0.259, -3.242],
    "E": [1.357, -1.453, 1.477, 0.113, -0.837],
    "F": [-1.006, -0.590, 1.891, -0.397, 0.412],
    "G": [-0.384, 1.652, 1.330, 1.045, 2.064],
    "H": [0.336, -0.417, -1.673, -1.474, -0.078],
    "I": [-1.239, -0.547, 2.131, 0.393, 0.816],
    "K": [1.831, -0.561, 0.533, -0.277, 1.648],
    "L": [-1.019, -0.987, -1.505, 1.266, -0.912],
    "M": [-0.663, -1.524, 2.219, -1.005, 1.212],
    "N": [0.945, 0.828, 1.299, -0.169, 0.933],
    "P": [0.189, 2.081, -1.628, 0.421, -1.392],
    "Q": [0.931, -0.179, -3.005, -0.503, -1.853],
    "R": [1.538, -0.055, 1.502, 0.440, 2.897],
    "S": [-0.228, 1.399, -4.760, 0.670, -2.647],
    "T": [-0.032, 0.326, 2.213, 0.908, 1.313],
    "V": [-1.337, -0.279, -0.544, 1.242, -1.262],
    "W": [-0.595, 0.009, 0.672, -2.128, -0.184],
    "Y": [0.260, 0.830, 3.097, -0.838, 1.512],
}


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


def residue_atchley(sequence):
    arr = np.zeros((len(sequence), 5), dtype=np.float32)
    for idx, aa in enumerate(sequence):
        arr[idx] = np.asarray(ATCHLEY.get(aa.upper(), [0, 0, 0, 0, 0]), dtype=np.float32)
    return arr


def load_npy(path):
    arr = np.load(path).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class ProteinGraph:
    def __init__(self, protein_id, sequence, labels, data_path, local_nodes=21, adj_cutoff=8.0, dist_bin=0.5):
        self.protein_id = protein_id
        self.sequence = str(sequence)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.data_path = Path(data_path)
        self.local_nodes = int(local_nodes)
        self.adj_cutoff = float(adj_cutoff)
        self.dist_bin = float(dist_bin)

        pssm = load_npy(self.data_path / "pssm" / "processed_pssm" / (protein_id + ".npy"))
        atom = load_npy(self.data_path / "Atom_feas" / "matched_atomfea" / (protein_id + ".npy"))
        seqfea = load_npy(self.data_path / "seqfea" / (protein_id + ".npy"))
        dist = load_npy(self.data_path / "contact_map" / (protein_id + ".npy"))

        length = min(len(self.sequence), len(self.labels), len(pssm), len(atom), len(seqfea), len(dist), dist.shape[1])
        if length != len(self.sequence) or length != len(self.labels):
            log(
                "[WARN] length mismatch for {}: seq={}, label={}, pssm={}, atom={}, seqfea={}, dist={}, using {}".format(
                    protein_id, len(self.sequence), len(self.labels), len(pssm), len(atom), len(seqfea), dist.shape, length
                )
            )
        self.sequence = self.sequence[:length]
        self.labels = self.labels[:length]
        pssm = pssm[:length, :20]
        atom = atom[:length, :7]
        seqfea = seqfea[:length, :7]
        dist = dist[:length, :length]

        self.node_features = np.concatenate([pssm, residue_atchley(self.sequence), atom, seqfea], axis=1).astype(np.float32)
        self.dist = dist.astype(np.float32)
        self.neighbor_indices = self._precompute_neighbors()

    @property
    def node_dim(self):
        return int(self.node_features.shape[1])

    def _precompute_neighbors(self):
        n = len(self.labels)
        neighbors = np.full((n, self.local_nodes), -1, dtype=np.int64)
        for center in range(n):
            row = self.dist[center].copy()
            row[~np.isfinite(row)] = np.inf
            row[row < 0] = np.inf
            if center < len(row):
                row[center] = 0.0
            order = np.argsort(row)
            order = order[np.isfinite(row[order])][: self.local_nodes]
            neighbors[center, : len(order)] = order
        return neighbors

    def local_graph(self, center):
        idx = self.neighbor_indices[center]
        valid = idx >= 0
        nodes = np.zeros((self.local_nodes, self.node_dim), dtype=np.float32)
        nodes[valid] = self.node_features[idx[valid]]

        edge = np.zeros((self.local_nodes, self.local_nodes, 35), dtype=np.float32)
        adj = np.zeros((self.local_nodes, self.local_nodes), dtype=np.float32)
        if valid.any():
            valid_idx = idx[valid]
            local_dist = self.dist[np.ix_(valid_idx, valid_idx)].astype(np.float32)
            local_dist[~np.isfinite(local_dist)] = -1
            local_valid = local_dist >= 0
            bins = np.floor(local_dist / self.dist_bin).astype(np.int64)
            bins = np.clip(bins, 0, 31)
            seq_offset = valid_idx[None, :] - valid_idx[:, None]
            signed_offset = np.clip(seq_offset / 100.0, -1.0, 1.0).astype(np.float32)
            abs_offset = np.clip(np.abs(seq_offset) / 100.0, 0.0, 1.0).astype(np.float32)
            contact = ((local_dist <= self.adj_cutoff) & local_valid).astype(np.float32)
            vv = np.where(valid)[0]
            for a, row in enumerate(vv):
                for b, col in enumerate(vv):
                    if local_valid[a, b]:
                        edge[row, col, bins[a, b]] = 1.0
                        edge[row, col, 32] = signed_offset[a, b]
                        edge[row, col, 33] = abs_offset[a, b]
                        edge[row, col, 34] = contact[a, b]
                        adj[row, col] = contact[a, b]
        return nodes, edge.reshape(self.local_nodes * self.local_nodes, 35), adj


class ProteinCache:
    def __init__(self, records, data_path, local_nodes=21, adj_cutoff=8.0):
        self.records = records
        self.data_path = data_path
        self.local_nodes = local_nodes
        self.adj_cutoff = adj_cutoff
        self.cache = {}

    def get(self, protein_id):
        if protein_id not in self.cache:
            record = self.records[protein_id]
            self.cache[protein_id] = ProteinGraph(
                protein_id,
                record["sequence"],
                record["label"],
                self.data_path,
                local_nodes=self.local_nodes,
                adj_cutoff=self.adj_cutoff,
            )
        return self.cache[protein_id]


def sample_training_residues(labels, neg_per_pos=4, seed=0):
    labels = np.asarray(labels, dtype=np.int64)
    positives = np.where(labels == 1)[0].tolist()
    negatives = np.where(labels == 0)[0]
    if not positives:
        return []
    max_neg = min(len(negatives), len(positives) * int(neg_per_pos))
    if max_neg <= 0:
        return sorted(positives)
    rng = np.random.default_rng(seed)
    positions = np.arange(len(labels))
    weights = np.zeros(len(labels), dtype=np.float64)
    sigma = max(len(labels) / 20.0, 5.0)
    for pos in positives:
        weights += np.exp(-((positions - pos) ** 2) / (2.0 * sigma * sigma))
    neg_weights = weights[negatives]
    if float(neg_weights.sum()) <= 0:
        prob = None
    else:
        prob = neg_weights / neg_weights.sum()
    chosen_neg = rng.choice(negatives, size=max_neg, replace=False, p=prob).tolist()
    return sorted(positives + chosen_neg)


def make_records(dataframe):
    return {row.ID: {"sequence": row.sequence, "label": row.label} for row in dataframe.itertuples(index=False)}


def make_sample_index(dataframe, data_path, train=False, neg_per_pos=4, seed=0, split_name="data"):
    records = make_records(dataframe)
    samples = []
    total_residues = 0
    selected_residues = 0
    start = time.time()
    for prot_idx, row in enumerate(dataframe.itertuples(index=False), start=1):
        graph = ProteinGraph(row.ID, row.sequence, row.label, data_path)
        labels = graph.labels
        total_residues += len(labels)
        if train:
            keep = sample_training_residues(labels, neg_per_pos=neg_per_pos, seed=seed + prot_idx)
        else:
            keep = list(range(len(labels)))
        samples.extend((row.ID, idx, int(labels[idx])) for idx in keep)
        selected_residues += len(keep)
        if prot_idx == 1 or prot_idx % 50 == 0 or prot_idx == len(dataframe):
            log(
                "[{}] proteins {}/{} total_residues={} selected_residues={} elapsed={:.1f}s".format(
                    split_name, prot_idx, len(dataframe), total_residues, selected_residues, time.time() - start
                )
            )
    return records, samples


class AEGANResidueDataset(Dataset):
    def __init__(self, records, samples, data_path, local_nodes=21, adj_cutoff=8.0):
        self.records = records
        self.samples = samples
        self.cache = ProteinCache(records, data_path, local_nodes=local_nodes, adj_cutoff=adj_cutoff)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        protein_id, residue_idx, label = self.samples[index]
        graph = self.cache.get(protein_id)
        nodes, edge, adj = graph.local_graph(residue_idx)
        return (
            torch.from_numpy(nodes),
            torch.from_numpy(edge),
            torch.from_numpy(adj),
            torch.tensor(label, dtype=torch.long),
        )


class NodeInteraction(nn.Module):
    def __init__(self, edge_dim, dropout):
        super().__init__()
        self.w = nn.Linear(2 * edge_dim, 1)
        self.w_in = nn.Linear(edge_dim, edge_dim)
        self.edge_dim = edge_dim
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge):
        batch, edges, edge_dim = edge.shape
        nodes = int(math.sqrt(edges))
        edge = self.dropout(F.relu(self.w_in(edge)))
        reverse = edge.reshape(batch, nodes, nodes, edge_dim).transpose(1, 2).reshape(batch, edges, edge_dim)
        return torch.sigmoid(self.w(torch.cat([edge, reverse], dim=-1)))


class NodeGAT(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.out_features = out_features
        self.w = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        self.leakyrelu = nn.LeakyReLU(alpha)
        nn.init.xavier_uniform_(self.w.weight, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)

    def forward(self, nodes, gate):
        h = self.dropout(self.w(nodes))
        wh1 = torch.matmul(h, self.a[: self.out_features, :])
        wh2 = torch.matmul(h, self.a[self.out_features :, :])
        e = self.dropout(self.leakyrelu(wh1 + wh2.transpose(-1, -2)))
        attention = F.softmax(e * gate, dim=-1)
        h_prime = torch.matmul(attention, h)
        return self.dropout(self.leakyrelu(h_prime))


class NodeMultiheadGAT(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, head):
        super().__init__()
        self.heads = nn.ModuleList([NodeGAT(in_features, out_features, dropout, alpha) for _ in range(head)])
        self.out = nn.Linear(out_features * head, out_features)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes, adj, gate):
        batch, n_nodes, _ = nodes.shape
        g = gate.reshape(batch, n_nodes, n_nodes)
        edge_gate = (adj + g) * g
        output = torch.cat([head(nodes, edge_gate) for head in self.heads], dim=-1)
        return self.dropout(self.leakyrelu(self.out(output))), edge_gate


class EdgeTransformer(nn.Module):
    def __init__(self, edge_dim, dropout=0.5):
        super().__init__()
        self.edge_dim = edge_dim
        self.wg = nn.Linear(edge_dim, edge_dim)
        self.wq = nn.Linear(edge_dim, edge_dim)
        self.wk = nn.Linear(edge_dim, edge_dim)
        self.wv = nn.Linear(edge_dim, edge_dim)
        self.wb = nn.Linear(edge_dim, 1)
        self.wo = nn.Linear(edge_dim, edge_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, edges):
        feat_dim = edges.shape[-1]
        n_nodes = int(math.sqrt(edges.shape[1]))
        q = self.dropout(self.wq(edges).reshape(-1, n_nodes, n_nodes, feat_dim))
        k = self.dropout(self.wk(edges).reshape(-1, n_nodes, n_nodes, feat_dim))
        v = self.dropout(self.wv(edges).reshape(-1, n_nodes, n_nodes, feat_dim))
        b = self.dropout(self.wb(edges))
        g = self.dropout(torch.sigmoid(self.wg(edges)))
        alpha = (
            torch.matmul(q, k.transpose(-2, -1))
            + (
                torch.matmul(
                    q.reshape(-1, n_nodes, n_nodes * feat_dim)
                    .transpose(-2, -1)
                    .reshape(-1, n_nodes, feat_dim, n_nodes)
                    .transpose(-2, -1),
                    k.reshape(-1, n_nodes, n_nodes * feat_dim)
                    .transpose(-2, -1)
                    .reshape(-1, n_nodes, feat_dim, n_nodes),
                )
            )
            .reshape(-1, n_nodes, n_nodes * n_nodes)
            .transpose(-2, -1)
            .reshape(-1, n_nodes, n_nodes, n_nodes)
            .transpose(-2, -1)
        ) / math.sqrt(feat_dim) + (
            b.reshape(-1, n_nodes, 1, n_nodes)
            + b.reshape(-1, n_nodes, n_nodes).transpose(-2, -1).reshape(-1, n_nodes, 1, n_nodes)
        )
        alpha = self.dropout(F.softmax(alpha, dim=-1))
        out = g * (
            torch.matmul(alpha, v)
            + torch.matmul(
                alpha.reshape(-1, n_nodes, n_nodes * n_nodes)
                .transpose(-2, -1)
                .reshape(-1, n_nodes, n_nodes, n_nodes)
                .transpose(-2, -1),
                v.reshape(-1, n_nodes, n_nodes * feat_dim)
                .transpose(-2, -1)
                .reshape(-1, n_nodes, feat_dim, n_nodes)
                .transpose(-2, -1),
            )
        ).reshape(-1, n_nodes * n_nodes, feat_dim)
        return self.dropout(F.relu(self.wo(out)))


class EdgeUpdate(nn.Module):
    def __init__(self, node_dim, edge_dim, dropout):
        super().__init__()
        self.edge_dim = edge_dim
        self.dropout = nn.Dropout(dropout)
        self.q = nn.Linear(node_dim, edge_dim, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * edge_dim, 1)))
        nn.init.xavier_uniform_(self.q.weight, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)

    def forward(self, nodes, edges):
        q = self.q(nodes)
        return self.dropout(F.relu(self._nodes_edges_att(q, edges))) + edges

    def _nodes_edges_att(self, q, k):
        batch = k.shape[0]
        nodes = q.shape[1]
        w1 = torch.matmul(q, self.a[: self.edge_dim, :])
        w2 = torch.matmul(k, self.a[self.edge_dim :, :]).reshape(batch, nodes, nodes)
        w = torch.softmax(w1 + w2, dim=-1).reshape(batch, nodes, nodes, 1)
        v = q.reshape(batch, nodes, 1, self.edge_dim)
        return torch.mul(w, v).reshape(batch, nodes * nodes, self.edge_dim)


class NodeUpdate(nn.Module):
    def __init__(self, node_dim, edge_dim, dropout):
        super().__init__()
        self.node_dim = node_dim
        self.dropout = nn.Dropout(dropout)
        self.q = nn.Linear(edge_dim, node_dim, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * node_dim, 1)))
        nn.init.xavier_uniform_(self.q.weight, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)

    def forward(self, nodes, edges):
        q = self.dropout(self.q(edges))
        return self.dropout(F.relu(self._edges_nodes_att(q, nodes))) + nodes

    def _edges_nodes_att(self, q, k):
        batch = q.shape[0]
        nodes = k.shape[1]
        w1 = torch.matmul(k, self.a[: self.node_dim, :])
        w2 = torch.matmul(q, self.a[self.node_dim :, :]).reshape(batch, nodes, nodes).transpose(-1, -2)
        w = torch.softmax(w1 + w2, dim=-1).transpose(-1, -2).reshape(batch, nodes * nodes, 1)
        v = torch.mul(w, q)
        return v.reshape(batch, nodes, nodes, self.node_dim).sum(dim=1)


class FNN(nn.Module):
    def __init__(self, dim, dropout=0.5, ratio=4):
        super().__init__()
        self.input_layer = nn.Linear(dim, ratio * dim)
        self.hidden_layer = nn.Linear(ratio * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = F.relu(self.input_layer(self.layer_norm(x)))
        x = self.dropout(x)
        return self.dropout(F.relu(self.hidden_layer(x)))


class AEGANLayer(nn.Module):
    def __init__(self, edge_dim, node_dim, dropout, head, alpha):
        super().__init__()
        self.edge_fnn = FNN(edge_dim, dropout=dropout)
        self.node_fnn = FNN(node_dim, dropout=dropout)
        self.node_interaction = NodeInteraction(edge_dim, dropout)
        self.node_gat = NodeMultiheadGAT(node_dim, node_dim, dropout, alpha, head)
        self.edge_transformer = EdgeTransformer(edge_dim, dropout=dropout)
        self.node_update = NodeUpdate(node_dim, edge_dim, dropout)
        self.edge_update = EdgeUpdate(node_dim, edge_dim, dropout)
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.node_norm = nn.LayerNorm(node_dim)

    def forward(self, nodes, edges, adj):
        nodes = self.node_norm(nodes)
        edges = self.edge_norm(edges)
        gate = self.node_interaction(edges)
        nodes, adj = self.node_gat(nodes, adj, gate)
        edges = self.edge_fnn(self.edge_transformer(edges))
        nodes = self.node_fnn(nodes)
        return self.node_update(nodes, edges), self.edge_update(nodes, edges), adj


class AEGANPredictor(nn.Module):
    def __init__(self, edge_dim=35, node_dim=39, dropout=0.3, head=4, alpha=0.2, layers=6):
        super().__init__()
        self.layers = nn.ModuleList([AEGANLayer(edge_dim, node_dim, dropout, head, alpha) for _ in range(layers)])
        hidden = node_dim + edge_dim
        self.head = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, 2 * hidden),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, 2),
        )

    def forward(self, nodes, edges, adj):
        for layer in self.layers:
            node_delta, edge_delta, adj = layer(nodes, edges, adj)
            nodes = nodes + node_delta
            edges = edges + edge_delta
        pooled = torch.cat([nodes.mean(dim=1), edges.mean(dim=1)], dim=-1)
        return self.head(pooled)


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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_parameter_count(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
