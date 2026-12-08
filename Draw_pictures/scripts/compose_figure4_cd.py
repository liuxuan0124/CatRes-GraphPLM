#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

_DRAW_DIR_FOR_CACHE = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_DRAW_DIR_FOR_CACHE / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_DRAW_DIR_FOR_CACHE / ".cache"))

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
DEFAULT_RENDERED = DRAW_DIR / "outputs" / "figure4" / "data" / "figure4_cd_rendered_panels.tsv"
DEFAULT_OUTPUT_DIR = DRAW_DIR / "outputs" / "figure4" / "final"
COLOR_TEXT = "#263238"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def panel_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    mapped = {}
    for row in rows:
        mapped[(row["panel"], row["view"])] = row
    return mapped


def add_panel_label(ax, label: str) -> None:
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_TEXT,
        clip_on=False,
    )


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


def show_image(ax, image_path: Path) -> None:
    ax.imshow(load_cropped_image(image_path))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose Figure 4C/D structural panels from PyMOL-rendered images.")
    parser.add_argument("--rendered-tsv", default=str(DEFAULT_RENDERED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rendered_path = Path(args.rendered_tsv).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_tsv(rendered_path)
    mapped = panel_map(rows)
    required = [("C", "overall"), ("C", "zoom"), ("D", "overall"), ("D", "zoom")]
    missing = [item for item in required if item not in mapped]
    if missing:
        raise KeyError(f"Missing rendered panels in {rendered_path}: {missing}")

    fig = plt.figure(figsize=(12.2, 3.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.22, 0.28, 0.22, 0.28], wspace=0.02)

    axes = {
        ("C", "overall"): fig.add_subplot(gs[0, 0]),
        ("C", "zoom"): fig.add_subplot(gs[0, 1]),
        ("D", "overall"): fig.add_subplot(gs[0, 2]),
        ("D", "zoom"): fig.add_subplot(gs[0, 3]),
    }

    for key, ax in axes.items():
        show_image(ax, Path(mapped[key]["image_path"]))

    add_panel_label(axes[("C", "overall")], "C")
    add_panel_label(axes[("D", "overall")], "D")
    add_case_info(axes[("C", "overall")], mapped[("C", "overall")])
    add_case_info(axes[("D", "overall")], mapped[("D", "overall")])

    pdf_path = output_dir / "Figure4_CD_structural_interpretation.pdf"
    png_path = output_dir / "Figure4_CD_structural_interpretation.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] {pdf_path}")
    print(f"[DONE] {png_path}")


if __name__ == "__main__":
    main()
