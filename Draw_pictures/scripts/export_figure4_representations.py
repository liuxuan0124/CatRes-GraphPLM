#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DRAW_DIR.parent
DEFAULT_MODEL_CODE_DIR = PROJECT_ROOT / "CatRes-GraphPLM"
DEFAULT_MODEL_DIR = DEFAULT_MODEL_CODE_DIR / "runs" / "seed_1" / "pos_weight_cap_30" / "Model"
DEFAULT_RESULTS_DIR = DEFAULT_MODEL_CODE_DIR / "runs" / "seed_1" / "pos_weight_cap_30" / "results"
DEFAULT_OUTPUT_DIR = DRAW_DIR / "outputs" / "figure4" / "data"


def import_core(model_code_dir: Path):
    sys.path.insert(0, str(model_code_dir.resolve()))
    import catres_graphplm_core as core

    return core


def latest_summary_path(results_dir: Path) -> Path | None:
    candidates = sorted(results_dir.glob("test_all_summary*.tsv"))
    if not candidates:
        return None
    return candidates[-1]


def read_thresholds(summary_path: Path) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    with summary_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            dataset = row["dataset"]
            value = row.get("threshold", "")
            if dataset == "MEAN" or not value or value == "NA":
                continue
            thresholds[dataset] = float(value)
    return thresholds


def split_chain(protein_id: str) -> str:
    if "-" not in protein_id:
        return "_"
    chain = protein_id.split("-", 1)[1][:1]
    return chain if chain and chain != "_" else "_"


def forward_with_fused(model, node_features: torch.Tensor, adj: torch.Tensor):
    node_features = node_features.float()
    prot5 = node_features[:, : model.prot5_dim]
    esm2 = node_features[:, model.prot5_dim : model.prot5_dim + model.esm2_dim]
    local = node_features[:, model.prot5_dim + model.esm2_dim :]
    raw_plm = torch.cat([prot5, esm2], dim=1)

    h_plm = torch.cat([model.prot5_proj(prot5), model.esm2_proj(esm2)], dim=1)
    h_plm = model.plm_proj(h_plm)

    h_local = model.local_proj(local)
    for layer in model.gcn_layers:
        h_local = model.act_fn(layer(h_local, adj.float()))

    gate = torch.sigmoid(model.gate_mlp(torch.cat([h_plm, h_local], dim=1)))
    h_fused = gate * h_local + (1.0 - gate) * h_plm
    logits = model.classifier(h_fused).squeeze(-1)
    return logits, h_fused, raw_plm


def collect_dataset(core, model, dataset_root: Path, dataset_name: str, config: dict, thresholds: dict[str, float], device, logit_shift):
    dataframe, data_path = core.load_test_dataframe(dataset_root, dataset_name)
    loader = DataLoader(
        dataset=core.DualPLMGraphDataset(dataframe, data_path, float(config["map_cutoff"])),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    threshold = float(thresholds[dataset_name])

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Collect {dataset_name}", leave=False):
            sequence_names, _, labels, node_features, graphs = batch
            labels, node_features, graphs = core.move_batch_to_device(labels, node_features, graphs, device)
            logits, fused, raw_plm = forward_with_fused(model, node_features, graphs)
            probs = torch.sigmoid(logits - logit_shift)
            pred_labels = (probs >= threshold).long()

            protein_id = core.normalize_id(sequence_names[0])
            chain_id = split_chain(protein_id)
            labels_np = labels.detach().cpu().numpy().astype(np.int64)
            probs_np = probs.detach().cpu().numpy().astype(np.float32)
            preds_np = pred_labels.detach().cpu().numpy().astype(np.int64)
            fused_np = fused.detach().cpu().numpy().astype(np.float32)
            raw_plm_np = raw_plm.detach().cpu().numpy().astype(np.float32)

            for idx in range(labels_np.shape[0]):
                rows.append(
                    {
                        "embedding": fused_np[idx],
                        "raw_plm_embedding": raw_plm_np[idx],
                        "true_label": int(labels_np[idx]),
                        "pred_prob": float(probs_np[idx]),
                        "pred_label": int(preds_np[idx]),
                        "dataset_name": dataset_name,
                        "protein_id": protein_id,
                        "chain_id": chain_id,
                        "residue_id": idx + 1,
                    }
                )
    return rows


def count_outcomes(rows: list[dict]) -> dict[str, int]:
    return {
        "TP": sum(1 for row in rows if row["true_label"] == 1 and row["pred_label"] == 1),
        "FP": sum(1 for row in rows if row["true_label"] == 0 and row["pred_label"] == 1),
        "FN": sum(1 for row in rows if row["true_label"] == 1 and row["pred_label"] == 0),
        "TN": sum(1 for row in rows if row["true_label"] == 0 and row["pred_label"] == 0),
    }


def load_checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def save_npz(rows: list[dict], output_path: Path, metadata: dict):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=np.stack([row["embedding"] for row in rows], axis=0).astype(np.float32),
        raw_plm_embeddings=np.stack([row["raw_plm_embedding"] for row in rows], axis=0).astype(np.float32),
        true_labels=np.array([row["true_label"] for row in rows], dtype=np.int64),
        pred_probs=np.array([row["pred_prob"] for row in rows], dtype=np.float32),
        pred_labels=np.array([row["pred_label"] for row in rows], dtype=np.int64),
        dataset_names=np.array([row["dataset_name"] for row in rows], dtype=object),
        protein_ids=np.array([row["protein_id"] for row in rows], dtype=object),
        chain_ids=np.array([row["chain_id"] for row in rows], dtype=object),
        residue_ids=np.array([row["residue_id"] for row in rows], dtype=np.int64),
        metadata=json.dumps(metadata, indent=2, sort_keys=True),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Export gated-fusion residue representations for Figure 4A/B.")
    parser.add_argument("--dataset-root", default=str(PROJECT_ROOT / "Dataset" / "raw_dataset"))
    parser.add_argument("--model-code-dir", default=str(DEFAULT_MODEL_CODE_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--summary", default=None, help="Test summary TSV containing dataset-specific thresholds.")
    parser.add_argument("--datasets", nargs="+", default=["EF_fold", "EF_superfamily", "HA_superfamily", "NN", "PC"])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR / "figure4_fused_representation_raw.npz"))
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    model_code_dir = Path(args.model_code_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    model_path = Path(args.model_path).resolve() if args.model_path else model_dir / "best_model.pt"
    results_dir = model_dir.parent / "results"
    summary_path = Path(args.summary).resolve() if args.summary else latest_summary_path(results_dir)
    if summary_path is None or not summary_path.exists():
        raise FileNotFoundError(
            f"Test summary TSV not found in {results_dir}. Provide --summary with dataset-specific thresholds."
        )

    core = import_core(model_code_dir)
    config = core.load_json(model_dir / "config.json")
    thresholds = read_thresholds(summary_path)
    missing = [name for name in args.datasets if name not in thresholds]
    if missing:
        raise KeyError(f"Missing thresholds for datasets: {missing}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    model = core.DualPLMGatedGraphGCN(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_gcn_layers=int(config["num_gcn_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(load_checkpoint_state(checkpoint))
    model.eval()

    pos_weight = float(config.get("pos_weight", 1.0))
    logit_shift = math.log(pos_weight)
    all_rows = []
    for dataset_name in args.datasets:
        all_rows.extend(collect_dataset(core, model, dataset_root, dataset_name, config, thresholds, device, logit_shift))

    counts = count_outcomes(all_rows)
    metadata = {
        "feature_layer": "gated fusion output before residue-level classifier",
        "raw_plm_feature_layer": "concatenated raw ProtT5+ESM-2 embeddings, before any learned projection",
        "datasets": args.datasets,
        "thresholds": thresholds,
        "pos_weight": pos_weight,
        "probability": "sigmoid(logit - log(pos_weight))",
        "sampling": "none; this raw NPZ stores all residues, and TN sampling is done by draw_figure4_ab.py",
        "all_residue_counts": counts,
        "all_residues": len(all_rows),
        "model_path": str(model_path),
        "summary_path": str(summary_path),
    }
    output_path = Path(args.output).resolve()
    save_npz(all_rows, output_path, metadata)
    print(f"[DONE] {output_path}")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
