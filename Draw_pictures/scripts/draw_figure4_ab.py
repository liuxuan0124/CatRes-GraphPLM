#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_DRAW_DIR_FOR_CACHE = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_DRAW_DIR_FOR_CACHE / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_DRAW_DIR_FOR_CACHE / ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
DEFAULT_DATA = DRAW_DIR / "outputs" / "figure4" / "data" / "figure4_fused_representation_raw.npz"
DEFAULT_OUTPUT_DIR = DRAW_DIR / "outputs" / "figure4" / "final"

COLOR_NONCAT = "#D9D9D9"
COLOR_CAT = "#D95F02"
COLOR_TEXT = "#263238"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }
)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.09,
        1.055,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        color=COLOR_TEXT,
        clip_on=False,
    )


def clean_axis(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    ax.tick_params(colors=COLOR_TEXT, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B7C3")
    ax.spines["bottom"].set_color("#B0B7C3")


def compute_tsne(embeddings: np.ndarray, seed: int, perplexity: float):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    pca_dim = min(50, embeddings.shape[1], embeddings.shape[0] - 1)
    if pca_dim < 2:
        raise ValueError(f"Need at least 3 residues for PCA/t-SNE, got shape {embeddings.shape}")
    x_pca = PCA(n_components=pca_dim, random_state=seed).fit_transform(embeddings)
    actual_perplexity = min(perplexity, max(5.0, (embeddings.shape[0] - 1) / 3.0))
    coords = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        learning_rate="auto",
        init="pca",
        random_state=seed,
    ).fit_transform(x_pca)
    return coords.astype(np.float32), pca_dim, actual_perplexity


def sample_for_tsne(true_labels: np.ndarray, pred_labels: np.ndarray, tn_multiplier: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positives_idx = np.where(true_labels == 1)[0]
    predicted_positive_idx = np.where(pred_labels == 1)[0]
    tn_idx = np.where((true_labels == 0) & (pred_labels == 0))[0]

    important_idx = np.union1d(positives_idx, predicted_positive_idx).astype(np.int64)
    if important_idx.size == 0:
        important_idx = np.where(true_labels == 1)[0]
    if important_idx.size == 0:
        raise ValueError("No catalytic/important residues found for Figure 4A/B sampling.")

    max_tn = min(tn_idx.size, max(1, int(tn_multiplier) * int(important_idx.size)))
    sampled_tn_idx = (
        rng.choice(tn_idx, size=max_tn, replace=False).astype(np.int64)
        if max_tn > 0
        else np.array([], dtype=np.int64)
    )
    selected_idx = np.concatenate([important_idx.astype(np.int64), sampled_tn_idx])
    rng.shuffle(selected_idx)
    return selected_idx


def plot_panel_a(ax, coords, true_labels, label: str = "A"):
    noncat = true_labels == 0
    cat = true_labels == 1
    ax.scatter(
        coords[noncat, 0],
        coords[noncat, 1],
        s=6,
        c=COLOR_NONCAT,
        alpha=0.16,
        linewidths=0,
        label="Non-catalytic",
        rasterized=True,
    )
    ax.scatter(
        coords[cat, 0],
        coords[cat, 1],
        s=13,
        c=COLOR_CAT,
        alpha=0.90,
        linewidths=0.25,
        edgecolors="white",
        label="Catalytic",
        rasterized=True,
    )
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    add_panel_label(ax, label)
    clean_axis(ax)


def apply_shared_limits(axes, coords) -> None:
    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    x_pad = max((x_max - x_min) * 0.04, 1e-6)
    y_pad = max((y_max - y_min) * 0.04, 1e-6)
    for ax in axes:
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)


def parse_args():
    parser = argparse.ArgumentParser(description="Draw Figure 4A/B t-SNE panels from fused residue representations.")
    parser.add_argument("--input", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--tn-multiplier", type=int, default=4, help="Sample at most K x (TP+FP+FN) TN residues.")
    parser.add_argument("--reuse-coords", action="store_true", help="Reuse saved t-SNE coordinates if available.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(input_path, allow_pickle=True)

    raw_embeddings = data["embeddings"].astype(np.float32)
    raw_true_labels = data["true_labels"].astype(int)
    raw_pred_labels = data["pred_labels"].astype(int)
    raw_pred_probs = data["pred_probs"].astype(np.float32)
    has_raw_plm = "raw_plm_embeddings" in data.files
    raw_plm_embeddings = data["raw_plm_embeddings"].astype(np.float32) if has_raw_plm else None
    metadata = json.loads(data["metadata"].item()) if "metadata" in data.files else {}

    coords_path = output_dir.parent / "data" / "figure4_tsne_coordinates.npz"
    if args.reuse_coords and coords_path.exists():
        coords_data = np.load(coords_path, allow_pickle=True)
        coords = coords_data["coords"].astype(np.float32)
        selected_idx = coords_data["selected_idx"].astype(np.int64)
        pca_dim = int(coords_data["pca_dim"])
        actual_perplexity = float(coords_data["perplexity"])
        has_raw_coords = "raw_coords" in coords_data.files
        raw_coords = coords_data["raw_coords"].astype(np.float32) if has_raw_coords else None
    else:
        selected_idx = sample_for_tsne(raw_true_labels, raw_pred_labels, args.tn_multiplier, args.seed)
        embeddings = raw_embeddings[selected_idx]
        coords, pca_dim, actual_perplexity = compute_tsne(embeddings, args.seed, args.perplexity)
        raw_coords = None
        if has_raw_plm:
            raw_plm_selected = raw_plm_embeddings[selected_idx]
            raw_coords, _, _ = compute_tsne(raw_plm_selected, args.seed, args.perplexity)

    true_labels = raw_true_labels[selected_idx]
    pred_labels = raw_pred_labels[selected_idx]
    pred_probs = raw_pred_probs[selected_idx]
    coords_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(
        coords=coords,
        selected_idx=selected_idx,
        true_labels=true_labels,
        pred_labels=pred_labels,
        pred_probs=pred_probs,
        pca_dim=pca_dim,
        perplexity=actual_perplexity,
        seed=args.seed,
        tn_multiplier=args.tn_multiplier,
    )
    if raw_coords is not None:
        save_kwargs["raw_coords"] = raw_coords
    np.savez_compressed(coords_path, **save_kwargs)

    if raw_coords is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.35), constrained_layout=True)
        fig.patch.set_facecolor("white")
        plot_panel_a(axes[0], raw_coords, true_labels, label="A")
        plot_panel_a(axes[1], coords, true_labels, label="B")
        apply_shared_limits(axes[0:1], raw_coords)
        apply_shared_limits(axes[1:2], coords)
    else:
        fig, axes = plt.subplots(1, 1, figsize=(6.0, 4.35), constrained_layout=True)
        fig.patch.set_facecolor("white")
        plot_panel_a(axes, coords, true_labels, label="A")
        apply_shared_limits([axes], coords)

    pdf_path = output_dir / "Figure4_AB_tsne.pdf"
    png_path = output_dir / "Figure4_AB_tsne.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "input": str(input_path),
        "pdf": str(pdf_path),
        "png": str(png_path),
        "coords": str(coords_path),
        "pca_dim": pca_dim,
        "perplexity": actual_perplexity,
        "tn_multiplier": args.tn_multiplier,
        "raw_residues": int(len(raw_true_labels)),
        "selected_residues": int(len(true_labels)),
        "selected_idx_path": str(coords_path),
        "counts": {
            "catalytic": int(np.sum(true_labels == 1)),
            "non_catalytic": int(np.sum(true_labels == 0)),
            "predicted_positive": int(np.sum(pred_labels == 1)),
            "true_negative_sampled": int(np.sum((true_labels == 0) & (pred_labels == 0))),
        },
        "panel_a": "raw ProtT5+ESM-2 embedding colored by true catalytic-residue label (before training)",
        "panel_b": "fused representation colored by true catalytic-residue label (after training)",
        "representation_metadata": metadata,
    }
    summary_path = output_dir.parent / "data" / "figure4_ab_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[DONE] {pdf_path}")
    print(f"[DONE] {png_path}")
    print(f"[DONE] {coords_path}")
    print(f"[DONE] {summary_path}")


if __name__ == "__main__":
    main()
