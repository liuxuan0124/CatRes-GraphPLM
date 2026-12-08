#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

_SCRIPT_DIR_FOR_CACHE = Path(__file__).resolve().parent.parent
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(_SCRIPT_DIR_FOR_CACHE / ".mplconfig"),
)
os.environ.setdefault("XDG_CACHE_HOME", str(_SCRIPT_DIR_FOR_CACHE / ".cache"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

from make_figure3_pymol import (
    label_to_pdb_map,
    locate_pdb,
    normalize_id,
    parse_pdb_residues,
    read_label_record,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DRAW_DIR.parent
OUTPUT_ROOT = DRAW_DIR / "outputs"
FIGURE3_DIR = OUTPUT_ROOT / "figure3"
FIGURE3_FINAL_DIR = FIGURE3_DIR / "final"
FIGURE3_PANEL_DIR = FIGURE3_DIR / "panels"
FIGURE3_DATA_DIR = FIGURE3_DIR / "data"
DATASET_ROOT = PROJECT_ROOT / "Dataset" / "raw_dataset"

COLOR_TN = "#D9D9D9"
COLOR_TP = "#F28E2B"
COLOR_FP = "#B07AA1"
COLOR_FN = "#4E79A7"
COLOR_TRUE = "#59A14F"
COLOR_TEXT = "#263238"
COLOR_MUTED = "#7B8794"
COLOR_GRID = "#E8EBEF"
COLOR_BACKBONE = "#D5E4E4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }
)

ZOOM_HINTS = {
    "case1": {
        "center": (0.39, 0.55),
        "size": (0.20, 0.18),
        "text": (0.57, 0.73),
    },
    "case2": {
        "center": (0.48, 0.52),
        "size": (0.22, 0.20),
        "text": (0.64, 0.72),
    },
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def panel_image(case: dict[str, str], view: str) -> Path:
    return FIGURE3_PANEL_DIR / f"figure3_{case['case_id']}_{case['dataset']}_{case['protein_id']}_{view}.png"


def classify_color(row: dict[str, str]) -> str:
    true_label = int(row["true_label"])
    pred_label = int(row["pred_label"])
    if true_label == 1 and pred_label == 1:
        return COLOR_TP
    if true_label == 0 and pred_label == 1:
        return COLOR_FP
    if true_label == 1 and pred_label == 0:
        return COLOR_FN
    return COLOR_TN


def add_panel_label(ax, label: str, dark: bool = False) -> None:
    ax.text(
        -0.055,
        1.035,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        color=COLOR_TEXT,
        clip_on=False,
    )


def add_zoom_hint(ax, case: dict[str, str]) -> None:
    hint = ZOOM_HINTS.get(case["case_id"])
    if hint is None:
        return
    center_x, center_y = hint["center"]
    width, height = hint["size"]
    text_x, text_y = hint["text"]
    ellipse = Ellipse(
        (center_x, center_y),
        width=width,
        height=height,
        transform=ax.transAxes,
        facecolor="none",
        edgecolor="#B45309",
        linewidth=1.6,
        linestyle=(0, (4, 3)),
        alpha=0.75,
        zorder=8,
    )
    ax.add_patch(ellipse)
    ax.annotate(
        "zoom-in",
        xy=(center_x + width * 0.30, center_y + height * 0.12),
        xytext=(text_x, text_y),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#7C2D12",
        arrowprops={
            "arrowstyle": "->",
            "color": "#7C2D12",
            "lw": 1.1,
            "shrinkA": 2,
            "shrinkB": 2,
            "connectionstyle": "arc3,rad=0.10",
        },
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.78,
        },
        zorder=9,
    )


def add_structure_panel(ax, case: dict[str, str], view: str, label: str, title: str) -> None:
    path = panel_image(case, view)
    if not path.exists():
        raise FileNotFoundError(path)
    image = plt.imread(path)
    ax.imshow(image)
    ax.axis("off")
    if view == "overall":
        add_zoom_hint(ax, case)
    add_panel_label(ax, label, dark=True)
    ax.text(
        0.02,
        0.982,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_TEXT,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )
    ax.text(
        0.02,
        0.035,
        f"{case['dataset'].replace('_', '-')} | {case['protein_id']}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=COLOR_MUTED,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )


def plot_probability(ax, case: dict[str, str], rows: list[dict[str, str]], show_xlabel: bool, case_label: str) -> None:
    case_id = normalize_id(case["protein_id"])
    data = [row for row in rows if row["dataset"] == case["dataset"] and normalize_id(row["protein_id"]) == case_id]
    if not data:
        raise ValueError(f"No prediction rows found for {case['dataset']} {case['protein_id']}")
    data.sort(key=lambda row: int(row["sequence_index"]))

    x = np.arange(len(data))
    probs = np.array([float(row["prob"]) for row in data])
    colors = [classify_color(row) for row in data]
    threshold = float(case["threshold"])
    true_idx = np.array([i for i, row in enumerate(data) if int(row["true_label"]) == 1])

    ax.bar(x, probs, width=1.0, color=colors, edgecolor="none")
    if len(true_idx):
        ax.scatter(
            true_idx,
            np.full(len(true_idx), 1.045),
            marker="v",
            s=30,
            color=COLOR_TRUE,
            edgecolor="white",
            linewidth=0.45,
            zorder=5,
        )
    ax.axhline(threshold, color="#666666", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.text(
        0.99,
        threshold + 0.025,
        f"threshold={threshold:.2f}",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#666666",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Probability", fontsize=9.0)
    ax.text(
        0.015,
        0.94,
        f"{case_label}: {case['protein_id']} ({case['dataset'].replace('_', '-')})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=COLOR_TEXT,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.74},
    )
    tick_count = min(5, len(data))
    tick_pos = np.linspace(0, len(data) - 1, tick_count, dtype=int)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([data[i]["sequence_index"] for i in tick_pos], fontsize=8)
    ax.set_xlabel("Residue index" if show_xlabel else "", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8, colors=COLOR_TEXT)
    ax.tick_params(axis="x", colors=COLOR_TEXT)
    ax.grid(axis="y", linestyle="-", linewidth=0.8, alpha=1.0, color=COLOR_GRID)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B7C3")
    ax.spines["bottom"].set_color("#B0B7C3")


def add_probability_panel(fig, spec, cases: list[dict[str, str]], prediction_rows: list[dict[str, str]]) -> None:
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, hspace=0.36)
    ax1 = fig.add_subplot(sub[0, 0])
    ax2 = fig.add_subplot(sub[1, 0], sharey=ax1)
    add_panel_label(ax1, "E")
    plot_probability(ax1, cases[0], prediction_rows, show_xlabel=False, case_label="Case 1")
    plot_probability(ax2, cases[1], prediction_rows, show_xlabel=True, case_label="Case 2")
    ax1.text(
        0.09,
        1.105,
        "Residue-level prediction probabilities",
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_TEXT,
        clip_on=False,
    )
    handles = [
        Patch(facecolor=COLOR_TP, label="TP"),
        Patch(facecolor=COLOR_FP, label="FP"),
        Patch(facecolor=COLOR_FN, label="FN"),
        Patch(facecolor=COLOR_TN, label="TN"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor=COLOR_TRUE, markeredgecolor="white", label="True catalytic", markersize=6),
    ]
    ax2.legend(
        handles=handles,
        frameon=False,
        ncol=5,
        fontsize=7.1,
        loc="upper center",
        bbox_to_anchor=(0.52, -0.30),
        handletextpad=0.35,
        columnspacing=0.72,
        borderaxespad=0,
    )


def squared_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def compute_distance_table(
    prediction_rows: list[dict[str, str]],
    max_fp_proteins: int = 60,
    max_bg_per_protein: int = 80,
    seed: int = 42,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in prediction_rows:
        grouped[(row["dataset"], normalize_id(row["protein_id"]))].append(row)

    # Background negatives must be drawn from the exact same sampled protein set
    # that contributes false positives. This avoids mixing in unrelated proteins
    # with different sizes, folds, or residue-count distributions.
    fp_groups = [
        key
        for key, rows in grouped.items()
        if any(int(row["true_label"]) == 0 and int(row["pred_label"]) == 1 for row in rows)
    ]
    fp_groups = sorted(fp_groups)

    rng = np.random.default_rng(seed)
    if len(fp_groups) > max_fp_proteins:
        sampled_indices = rng.choice(len(fp_groups), size=max_fp_proteins, replace=False)
        fp_groups = [fp_groups[int(index)] for index in sorted(sampled_indices)]

    records: list[dict[str, object]] = []
    for (dataset, protein_id) in fp_groups:
        rows = grouped[(dataset, protein_id)]
        try:
            pdb_path = locate_pdb(DATASET_ROOT, dataset, protein_id)
            label_sequence, _ = read_label_record(DATASET_ROOT, dataset, protein_id)
            pdb_sequence, pdb_residues = parse_pdb_residues(pdb_path)
        except Exception:
            continue

        seq_to_pdb = label_to_pdb_map(label_sequence, pdb_sequence)
        true_coords = []
        for row in rows:
            if int(row["true_label"]) != 1:
                continue
            seq_index = int(row["sequence_index"]) - 1
            pdb_index = seq_to_pdb.get(seq_index)
            if pdb_index is not None and pdb_index < len(pdb_residues) and pdb_residues[pdb_index].ca is not None:
                true_coords.append(pdb_residues[pdb_index].ca)
        if not true_coords:
            continue

        fp_rows = [row for row in rows if int(row["true_label"]) == 0 and int(row["pred_label"]) == 1]
        bg_rows = [row for row in rows if int(row["true_label"]) == 0 and int(row["pred_label"]) == 0]
        if len(bg_rows) > max_bg_per_protein:
            sampled_indices = rng.choice(len(bg_rows), size=max_bg_per_protein, replace=False)
            bg_rows = [bg_rows[int(index)] for index in sampled_indices]

        for row in fp_rows + bg_rows:
            true_label = int(row["true_label"])
            pred_label = int(row["pred_label"])
            if true_label == 0 and pred_label == 1:
                group = "False positives"
            elif true_label == 0 and pred_label == 0:
                group = "Background negatives"
            elif true_label == 1 and pred_label == 1:
                group = "True positives"
            else:
                group = "False negatives"
            if group not in {"False positives", "Background negatives"}:
                continue
            seq_index = int(row["sequence_index"]) - 1
            pdb_index = seq_to_pdb.get(seq_index)
            if pdb_index is None or pdb_index >= len(pdb_residues):
                continue
            ca = pdb_residues[pdb_index].ca
            if ca is None:
                continue
            min_dist = min(squared_distance(ca, true_ca) for true_ca in true_coords) ** 0.5
            records.append(
                {
                    "dataset": dataset,
                    "protein_id": protein_id,
                    "sequence_index": int(row["sequence_index"]),
                    "group": group,
                    "distance": min_dist,
                    "sampling_scope": "same sampled FP-containing proteins",
                    "max_fp_proteins": max_fp_proteins,
                }
            )
    return records


def save_distance_table(records: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "protein_id",
                "sequence_index",
                "group",
                "distance",
                "sampling_scope",
                "max_fp_proteins",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "dataset": row["dataset"],
                    "protein_id": row["protein_id"],
                    "sequence_index": row["sequence_index"],
                    "group": row["group"],
                    "distance": f"{float(row['distance']):.6f}",
                    "sampling_scope": row["sampling_scope"],
                    "max_fp_proteins": row.get("max_fp_proteins", ""),
                }
            )


def load_distance_table(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    if not path.exists():
        return records
    for row in read_tsv(path):
        if row.get("sampling_scope") != "same sampled FP-containing proteins":
            return []
        if row.get("max_fp_proteins") not in {"60", 60}:
            return []
        records.append(
            {
                "dataset": row["dataset"],
                "protein_id": row["protein_id"],
                "sequence_index": int(row["sequence_index"]),
                "group": row["group"],
                "distance": float(row["distance"]),
                "sampling_scope": row["sampling_scope"],
                "max_fp_proteins": 60,
            }
        )
    return records


def add_distance_panel(ax, distance_records: list[dict[str, object]]) -> None:
    add_panel_label(ax, "F")
    fp = np.array([float(row["distance"]) for row in distance_records if row["group"] == "False positives"])
    bg = np.array([float(row["distance"]) for row in distance_records if row["group"] == "Background negatives"])
    if len(fp) == 0 or len(bg) == 0:
        raise ValueError("Distance panel requires both false positives and background negatives.")
    rng = np.random.default_rng(42)
    bg_plot = bg
    if len(bg_plot) > 800:
        bg_plot = rng.choice(bg_plot, size=800, replace=False)

    values = [fp, bg]
    box = ax.boxplot(
        values,
        positions=[1, 2],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.5},
        boxprops={"linewidth": 1.0, "color": "#B0B7C3"},
        whiskerprops={"linewidth": 1.0, "color": "#B0B7C3"},
        capprops={"linewidth": 1.0, "color": "#B0B7C3"},
    )
    for patch, color in zip(box["boxes"], [COLOR_FP, "#9E9E9E"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.36)

    jitter_fp = rng.normal(1, 0.045, size=len(fp))
    jitter_bg = rng.normal(2, 0.045, size=len(bg_plot))
    ax.scatter(jitter_fp, fp, s=9, color=COLOR_FP, alpha=0.62, edgecolor="white", linewidth=0.15, zorder=3)
    ax.scatter(jitter_bg, bg_plot, s=7, color="#777777", alpha=0.28, edgecolor="white", linewidth=0.10, zorder=2)

    ymax = max(np.nanmax(fp) if len(fp) else 0, np.nanmax(bg_plot) if len(bg_plot) else 0)
    ax.set_ylim(0, max(12, ymax * 1.10))
    if len(fp):
        fp_median = float(np.median(fp))
        ax.text(1, fp_median + ax.get_ylim()[1] * 0.035, f"median {fp_median:.1f} Å", ha="center", fontsize=8.0, color=COLOR_FP)
    if len(bg):
        bg_median = float(np.median(bg))
        ax.text(2, bg_median + ax.get_ylim()[1] * 0.035, f"median {bg_median:.1f} Å", ha="center", fontsize=8.0, color="#666666")

    ax.set_title("Spatial proximity analysis", fontsize=10.2, fontweight="bold", color=COLOR_TEXT, pad=8)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["False\npositives", "Background\nnegatives"], fontsize=8.5)
    ax.set_ylabel("Distance to nearest catalytic residue (Å)", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8, colors=COLOR_TEXT)
    ax.tick_params(axis="x", colors=COLOR_TEXT)
    ax.grid(axis="y", linestyle="-", linewidth=0.8, alpha=1.0, color=COLOR_GRID)
    ax.set_axisbelow(True)
    ax.text(
        0.03,
        0.92,
        "Background sampled from the same 60 FP-containing proteins",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color=COLOR_MUTED,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B7C3")
    ax.spines["bottom"].set_color("#B0B7C3")


def add_global_legend(fig) -> None:
    handles = [
        Patch(facecolor=COLOR_BACKBONE, label="Protein backbone"),
        Patch(facecolor=COLOR_TP, label="TP: correctly predicted catalytic residue"),
        Patch(facecolor=COLOR_FP, label="FP: false positive residue"),
        Patch(facecolor=COLOR_FN, label="FN: missed catalytic residue"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.030),
        handletextpad=0.45,
        columnspacing=1.4,
    )


def main() -> None:
    FIGURE3_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE3_PANEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DRAW_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)

    cases = read_tsv(FIGURE3_DATA_DIR / "figure3_selected_cases.tsv")
    prediction_rows = read_tsv(FIGURE3_DATA_DIR / "figure3_per_residue_predictions.tsv")
    if len(cases) < 2:
        raise RuntimeError("figure3_selected_cases.tsv must contain at least two cases")

    distance_table_path = FIGURE3_DATA_DIR / "figure3_distance_to_catalytic_residue.tsv"
    distance_records = load_distance_table(distance_table_path)
    if not distance_records:
        distance_records = compute_distance_table(prediction_rows, max_fp_proteins=60)
        save_distance_table(distance_records, distance_table_path)

    fig = plt.figure(figsize=(13.8, 9.0), dpi=180, facecolor="white")
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.13, 1.13, 1.34], height_ratios=[1.0, 1.0], wspace=0.10, hspace=0.24)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    add_structure_panel(ax_a, cases[0], "overall", "A", "Case 1: overall structure")
    add_structure_panel(ax_b, cases[0], "zoom", "B", "Case 1: active-site zoom-in")
    add_structure_panel(ax_c, cases[1], "overall", "C", "Case 2: overall structure")
    add_structure_panel(ax_d, cases[1], "zoom", "D", "Case 2: active-site zoom-in")
    add_probability_panel(fig, gs[0, 2], cases[:2], prediction_rows)
    add_distance_panel(ax_f, distance_records)
    add_global_legend(fig)

    fig.subplots_adjust(left=0.026, right=0.985, top=0.970, bottom=0.125)
    fig.savefig(FIGURE3_FINAL_DIR / "Figure3_final_structural_interpretation.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURE3_FINAL_DIR / "Figure3_final_structural_interpretation.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[DONE] {FIGURE3_FINAL_DIR / 'Figure3_final_structural_interpretation.pdf'}")
    print(f"[DONE] {FIGURE3_FINAL_DIR / 'Figure3_final_structural_interpretation.png'}")
    print(f"[DONE] {distance_table_path}")


if __name__ == "__main__":
    main()
