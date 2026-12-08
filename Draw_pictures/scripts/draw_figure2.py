import os
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = Path(tempfile.gettempdir()) / "catres_graphplm_draw_pictures"
MPLCONFIG_DIR = CACHE_ROOT / "mplconfig"
XDG_CACHE_DIR = CACHE_ROOT / "xdg_cache"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


# =========================
# Global style
# =========================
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


# =========================
# Color palette
# =========================
BLUE = "#4C78A8"
BLUE_DARK = "#2F5D8C"
CORAL = "#C75B39"
CORAL_DARK = "#B3472E"
SAND = "#E7BC70"
GRAY = "#7B8794"
GRAY_LIGHT = "#D7DCE2"
GRID = "#E8EBEF"
TEXT = "#263238"
BASELINE = "#9FBAD6"

METHOD_COLORS = {
    "Previous methods": BASELINE,
    "CRpred": "#8E9AAF",
    "CRHunter": BASELINE,
    "PREvaIL": BASELINE,
    "L1pred": "#9DC3E6",
    "AEGAN": "#B7D99C",
    "SCREEN": BLUE,
    "CatRes-GraphPLM": CORAL,
}

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "catres_heatmap",
    ["#F7FAFC", "#E1EEF8", "#B8D6EB", "#79ADD2", "#3F7EAE", "#1F4E79"],
)


# =========================
# Data
# =========================
datasets = ["EF-superfamily", "EF-fold", "HA-superfamily", "NN", "PC"]
screen_f1 = np.array([61.5, 64.5, 72.0, 73.8, 74.1])
catres_f1 = np.array([73.2, 73.9, 70.1, 74.5, 75.1])

original_methods = [
    "Previous methods",
    "CRpred",
    "CRHunter",
    "PREvaIL",
    "AEGAN",
    "SCREEN",
    "CatRes-GraphPLM",
]
original_mean_f1 = np.array([21.6, 24.1, 32.0, 26.3, 43.7, 69.2, 73.4])

cdhit_methods = ["CRpred", "L1pred", "AEGAN", "SCREEN", "CatRes-GraphPLM"]
cdhit_mean_f1 = np.array([14.03, 27.18, 20.21, 45.04, 49.12])
cdhit_mean_auprc = np.array([18.00, 16.73, 16.64, 37.71, 42.75])

f1_matrix = np.array(
    [
        [15.25, 13.65, 10.59, 13.86, 16.82],
        [26.79, 25.60, 24.86, 27.86, 30.77],
        [22.57, 22.02, 16.35, 19.45, 20.69],
        [44.92, 44.58, 41.00, 46.78, 47.91],
        [48.49, 46.99, 45.35, 51.15, 53.62],
    ]
)


def clean_axis(ax, grid_axis="x"):
    ax.set_facecolor("white")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B7C3")
    ax.spines["bottom"].set_color("#B0B7C3")
    ax.tick_params(colors=TEXT)


def add_panel_label(ax, label):
    ax.text(
        -0.08,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        color=TEXT,
        va="bottom",
        ha="left",
    )


def annotate_horizontal_bars(ax, bars, offset=0.8, color=TEXT, highlight_last=False, fmt="{:.2f}"):
    for idx, bar in enumerate(bars):
        value = bar.get_width()
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(value),
            va="center",
            ha="left",
            fontsize=8.2,
            color=color,
            fontweight="bold" if highlight_last and idx == len(bars) - 1 else "normal",
        )


def main():
    output_dir = Path(__file__).resolve().parent.parent / "outputs" / "figure2"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.5, 11.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.04, 1.0], height_ratios=[1.0, 1.04])
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.12, hspace=0.10, wspace=0.08)
    # =========================
    # Panel A: dumbbell plot
    # =========================
    ax_a = fig.add_subplot(gs[0, 0])
    y = np.arange(len(datasets))

    for idx, dataset in enumerate(datasets):
        ax_a.plot(
            [screen_f1[idx], catres_f1[idx]],
            [y[idx], y[idx]],
            color=GRAY_LIGHT,
            linewidth=2.8,
            solid_capstyle="round",
            zorder=1,
        )

    ax_a.scatter(screen_f1, y, s=92, color=BLUE, edgecolor="white", linewidth=1.2, label="SCREEN", zorder=3)
    ax_a.scatter(catres_f1, y, s=92, color=CORAL, edgecolor="white", linewidth=1.2, label="CatRes-GraphPLM", zorder=4)

    for idx in range(len(datasets)):
        delta = catres_f1[idx] - screen_f1[idx]
        if abs(delta) < 2.5:
            ax_a.text(screen_f1[idx], y[idx] - 0.22, f"{screen_f1[idx]:.1f}", ha="center", va="top", color=BLUE_DARK, fontsize=8.3)
            ax_a.text(catres_f1[idx], y[idx] + 0.22, f"{catres_f1[idx]:.1f}", ha="center", va="bottom", color=CORAL_DARK, fontsize=8.3)
            ax_a.text((screen_f1[idx] + catres_f1[idx]) / 2, y[idx] + 0.38, f"{delta:+.1f}", ha="center", va="bottom", color=GRAY, fontsize=8)
        else:
            ax_a.text(screen_f1[idx] - 0.55, y[idx] - 0.18, f"{screen_f1[idx]:.1f}", ha="right", va="center", color=BLUE_DARK, fontsize=8.3)
            ax_a.text(catres_f1[idx] + 0.55, y[idx] + 0.18, f"{catres_f1[idx]:.1f}", ha="left", va="center", color=CORAL_DARK, fontsize=8.3)
            ax_a.text((screen_f1[idx] + catres_f1[idx]) / 2, y[idx] + 0.24, f"{delta:+.1f}", ha="center", va="bottom", color=GRAY, fontsize=8)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(datasets)
    ax_a.invert_yaxis()
    ax_a.set_ylim(len(datasets) - 0.35, -0.45)
    ax_a.set_xlim(58, 79)
    ax_a.set_xlabel("F1 score (%)")
    ax_a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.52, -0.13), ncol=2, handletextpad=0.4)
    clean_axis(ax_a, "x")
    add_panel_label(ax_a, "A")

    # =========================
    # Panel B: original benchmark mean F1
    # =========================
    ax_b = fig.add_subplot(gs[0, 1])
    y_original = np.arange(len(original_methods))
    original_colors = [METHOD_COLORS[method] for method in original_methods]
    bars_b = ax_b.barh(
        y_original,
        original_mean_f1,
        height=0.58,
        color=original_colors,
        edgecolor="white",
        linewidth=0.9,
    )

    annotate_horizontal_bars(ax_b, bars_b, color=TEXT, highlight_last=True, fmt="{:.1f}")
    ax_b.set_yticks(y_original)
    ax_b.set_yticklabels(["Previous\nmethods", "CRpred", "CRHunter", "PREvaIL", "AEGAN", "SCREEN", "CatRes-\nGraphPLM"])
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.get_yticklabels()[-1].set_color(CORAL_DARK)
    ax_b.get_yticklabels()[-2].set_color(BLUE_DARK)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 82)
    ax_b.set_xlabel("Mean F1 (%)")
    clean_axis(ax_b, "x")
    add_panel_label(ax_b, "B")

    # =========================
    # Panel C: CD-HIT 40% mean F1 and AUPRC
    # =========================
    ax_c = fig.add_subplot(gs[1, 0])
    y_methods = np.arange(len(cdhit_methods))
    h = 0.34

    bars_c1 = ax_c.barh(y_methods - h / 2, cdhit_mean_f1, height=h, color=BLUE, edgecolor="white", linewidth=0.8, label="Mean F1")
    bars_c2 = ax_c.barh(y_methods + h / 2, cdhit_mean_auprc, height=h, color=SAND, edgecolor="white", linewidth=0.8, label="Mean AUPRC")
    bars_c1[-1].set_color(BLUE_DARK)
    bars_c2[-1].set_color(CORAL)

    annotate_horizontal_bars(ax_c, bars_c1, color=BLUE_DARK, highlight_last=True)
    annotate_horizontal_bars(ax_c, bars_c2, color=CORAL_DARK, highlight_last=True)
    ax_c.set_yticks(y_methods)
    ax_c.set_yticklabels(cdhit_methods)
    ax_c.get_yticklabels()[-1].set_fontweight("bold")
    ax_c.get_yticklabels()[-1].set_color(CORAL_DARK)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 58)
    ax_c.set_xlabel("Score (%)")
    ax_c.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.13),
        ncol=2,
        handletextpad=0.4,
        columnspacing=1.4,
        borderaxespad=0,
    )
    clean_axis(ax_c, "x")
    add_panel_label(ax_c, "C")

    # =========================
    # Panel D: CD-HIT 40% dataset-wise heatmap
    # =========================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("white")
    im = ax_d.imshow(f1_matrix, cmap=HEATMAP_CMAP, aspect="auto", vmin=10, vmax=55)

    ax_d.set_xticks(np.arange(len(datasets)))
    ax_d.set_xticklabels(["EF-super\nfamily", "EF-fold", "HA-super\nfamily", "NN", "PC"], rotation=0)
    ax_d.set_yticks(np.arange(len(cdhit_methods)))
    ax_d.set_yticklabels(cdhit_methods)
    ax_d.get_yticklabels()[-1].set_fontweight("bold")
    ax_d.get_yticklabels()[-1].set_color(TEXT)

    for i in range(f1_matrix.shape[0]):
        for j in range(f1_matrix.shape[1]):
            value = f1_matrix[i, j]
            color = "white" if value >= 38 else TEXT
            ax_d.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.8, color=color)

    ax_d.set_xticks(np.arange(-0.5, len(datasets), 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(cdhit_methods), 1), minor=True)
    ax_d.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax_d.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_d, shrink=0.76, pad=0.02)
    cbar.set_label("F1 (%)", color=TEXT)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT)
    add_panel_label(ax_d, "D")

    pdf_path = output_dir / "Figure2_combined.pdf"
    png_path = output_dir / "Figure2_combined.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
