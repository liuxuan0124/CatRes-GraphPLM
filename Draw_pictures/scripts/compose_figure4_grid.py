#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

_DRAW_DIR_FOR_CACHE = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_DRAW_DIR_FOR_CACHE / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_DRAW_DIR_FOR_CACHE / ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
DEFAULT_COORDS = DRAW_DIR / "outputs" / "figure4" / "data" / "figure4_tsne_coordinates.npz"
DEFAULT_RENDERED = DRAW_DIR / "outputs" / "figure4" / "data" / "figure4_cd_rendered_panels.tsv"
DEFAULT_OUTPUT_DIR = DRAW_DIR / "outputs" / "figure4" / "final"

COLOR_NONCAT = "#D9D9D9"
COLOR_CAT = "#D95F02"
COLOR_TEXT = "#263238"
ROW_WIDTH_RATIOS = [0.22, 0.28, 0.22, 0.28]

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


def add_panel_label(ax, label: str, fontsize: float = 15) -> None:
    ax.text(
        -0.06,
        1.06,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=COLOR_TEXT,
        clip_on=False,
    )


def clean_axis(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    ax.tick_params(colors=COLOR_TEXT, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B7C3")
    ax.spines["bottom"].set_color("#B0B7C3")


def plot_tsne_panel(ax, coords, true_labels, label: str) -> None:
    noncat = true_labels == 0
    cat = true_labels == 1
    ax.scatter(coords[noncat, 0], coords[noncat, 1], s=6, c=COLOR_NONCAT, alpha=0.16, linewidths=0, rasterized=True)
    ax.scatter(coords[cat, 0], coords[cat, 1], s=13, c=COLOR_CAT, alpha=0.90, linewidths=0.25, edgecolors="white", rasterized=True)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    add_panel_label(ax, label)
    clean_axis(ax)
    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    x_pad = max((x_max - x_min) * 0.04, 1e-6)
    y_pad = max((y_max - y_min) * 0.04, 1e-6)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def panel_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["panel"], row["view"]): row for row in rows}


def load_cropped_image(image_path: Path, pad_fraction: float = 0.10) -> np.ndarray:
    image = mpimg.imread(image_path)
    if image.ndim != 3:
        return image
    if image.shape[2] == 4:
        mask = image[:, :, 3] > 0.01
    else:
        mask = np.any(image[:, :, :3] < 0.98, axis=2)
    rows = np.where(np.any(mask, axis=1))[0]
    cols = np.where(np.any(mask, axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return image
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    pad_y = int((y1 - y0) * pad_fraction)
    pad_x = int((x1 - x0) * pad_fraction)
    y0 = max(0, y0 - pad_y)
    y1 = min(image.shape[0], y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(image.shape[1], x1 + pad_x)
    return image[y0:y1, x0:x1]


def show_structural_image(ax, image_path: Path) -> None:
    ax.imshow(load_cropped_image(image_path))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_case_info(ax, row: dict[str, str]) -> None:
    protein_id = row["protein_id"]
    if "-" in protein_id:
        pdb_id, chain = protein_id.split("-", 1)
    else:
        pdb_id, chain = protein_id[:4], protein_id[5:6] if len(protein_id) > 5 else "_"
    pdb_id = pdb_id.upper()
    chain = " " + chain if chain and chain != "_" else ""
    ax.text(
        0.02,
        0.035,
        f"{pdb_id}: Chain{chain}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COLOR_TEXT,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose the full Figure 4 (A/B t-SNE + C/D structural panels) in one aligned grid."
    )
    parser.add_argument("--coords", default=str(DEFAULT_COORDS))
    parser.add_argument("--rendered-tsv", default=str(DEFAULT_RENDERED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coords_path = Path(args.coords).resolve()
    rendered_path = Path(args.rendered_tsv).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    coords_data = np.load(coords_path, allow_pickle=True)
    coords = coords_data["coords"].astype(np.float32)
    true_labels = coords_data["true_labels"].astype(int)
    if "raw_coords" not in coords_data.files:
        raise KeyError(f"'raw_coords' not found in {coords_path}. Re-run draw_figure4_ab.py first.")
    raw_coords = coords_data["raw_coords"].astype(np.float32)

    rows = read_tsv(rendered_path)
    mapped = panel_map(rows)
    required = [("C", "overall"), ("C", "zoom"), ("D", "overall"), ("D", "zoom")]
    missing = [item for item in required if item not in mapped]
    if missing:
        raise KeyError(f"Missing rendered panels in {rendered_path}: {missing}")

    fig = plt.figure(figsize=(12.6, 8.7))
    gs = fig.add_gridspec(2, 4, width_ratios=ROW_WIDTH_RATIOS, height_ratios=[1.0, 0.82], hspace=0.34, wspace=0.28)

    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    plot_tsne_panel(ax_a, raw_coords, true_labels, "A")
    plot_tsne_panel(ax_b, coords, true_labels, "B")

    struct_axes = {
        ("C", "overall"): fig.add_subplot(gs[1, 0]),
        ("C", "zoom"): fig.add_subplot(gs[1, 1]),
        ("D", "overall"): fig.add_subplot(gs[1, 2]),
        ("D", "zoom"): fig.add_subplot(gs[1, 3]),
    }
    for key, ax in struct_axes.items():
        show_structural_image(ax, Path(mapped[key]["image_path"]))
    add_panel_label(struct_axes[("C", "overall")], "C")
    add_panel_label(struct_axes[("D", "overall")], "D")
    add_case_info(struct_axes[("C", "overall")], mapped[("C", "overall")])
    add_case_info(struct_axes[("D", "overall")], mapped[("D", "overall")])

    pdf_path = output_dir / "Figure4_ABCD_combined.pdf"
    png_path = output_dir / "Figure4_ABCD_combined.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] {pdf_path}")
    print(f"[DONE] {png_path}")


if __name__ == "__main__":
    main()
