import os
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DRAW_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DRAW_DIR.parent
CACHE_ROOT = Path(tempfile.gettempdir()) / "catres_graphplm_draw_pictures"
MPLCONFIG_DIR = CACHE_ROOT / "mplconfig"
XDG_CACHE_DIR = CACHE_ROOT / "xdg_cache"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# 1. File paths
#    Automatically use the latest aggregate result files.
# ============================================================
def latest_file(pattern):
    matches = sorted(PROJECT_ROOT.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched: {PROJECT_ROOT / pattern}")
    return matches[-1]


MAIN_SUMMARY = latest_file("CatRes-GraphPLM/results/seed_aggregate_summary_*.tsv")
MAIN_MEANSTD = latest_file("CatRes-GraphPLM/results/seed_aggregate_mean_std_*.tsv")

ABL_SUMMARY = latest_file("Ablation_study_alldatasets/results/ablation_multiseed_summary_*.tsv")
ABL_MEANSTD = latest_file("Ablation_study_alldatasets/results/ablation_multiseed_mean_std_*.tsv")

OUTPUT_DIR = DRAW_DIR / "outputs" / "figure3" / "final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FIG_PNG = OUTPUT_DIR / "Figure3_nature_style.png"
OUTPUT_FIG_PDF = OUTPUT_DIR / "Figure3_nature_style.pdf"
OUTPUT_TABLE_A = OUTPUT_DIR / "Figure3_nature_style_panelA.tsv"
OUTPUT_TABLE_B = OUTPUT_DIR / "Figure3_nature_style_panelB.tsv"

# ============================================================
# 2. Global style
# ============================================================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 9.2
plt.rcParams["legend.fontsize"] = 8.5
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Nature / Bioinformatics-like palette
COLOR_TEXT = "#222222"
COLOR_GRID = "#E8E8E8"
COLOR_AXIS = "#B8B8B8"

COLOR_F1 = "#547AA5"       # muted blue
COLOR_AUPRC = "#C97C3D"    # muted orange-brown
COLOR_FULL_BG = "#EAF1F8"  # subtle highlight background
COLOR_FULL_TEXT = "#2F5D8C"

# heatmap palette
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "bioinfo_orange",
    ["#FBF7F2", "#F1D2AC", "#E2A96F", "#CA7D3C", "#8F4E1A"]
)

# ============================================================
# 3. Naming
# ============================================================
variant_display = {
    "CatRes-GraphPLM": "CatRes-GraphPLM",
    "without_gated_fusion": "PLM + GCN concat",
    "prot5_esm2": "PLM-only",
    "esm2_only": "ESM-2-only",
    "prot5_only": "ProtT5-only",
    "local_graph_only": "GCN-only",
}

variant_order = [
    "CatRes-GraphPLM",
    "without_gated_fusion",
    "prot5_esm2",
    "esm2_only",
    "prot5_only",
    "local_graph_only",
]

dataset_order = [
    "EF_superfamily",
    "EF_fold",
    "HA_superfamily",
    "NN",
    "PC",
]

dataset_display = {
    "EF_superfamily": "EF-superfamily",
    "EF_fold": "EF-fold",
    "HA_superfamily": "HA-superfamily",
    "NN": "NN",
    "PC": "PC",
}

# 是否在 B 图中保留 Graph-only model
# 推荐 False，更美观
KEEP_GRAPH_ONLY_IN_HEATMAP = False

# ============================================================
# 4. Read data
# ============================================================
main_summary = pd.read_csv(MAIN_SUMMARY, sep="\t")
main_meanstd = pd.read_csv(MAIN_MEANSTD, sep="\t")

abl_summary = pd.read_csv(ABL_SUMMARY, sep="\t")
abl_meanstd = pd.read_csv(ABL_MEANSTD, sep="\t")

main_summary["variant"] = "CatRes-GraphPLM"
main_meanstd["variant"] = "CatRes-GraphPLM"

summary_all = pd.concat([abl_summary, main_summary], ignore_index=True, sort=False)
meanstd_all = pd.concat([abl_meanstd, main_meanstd], ignore_index=True, sort=False)

# ============================================================
# 5. Convert to percentage
# ============================================================
metric_cols = ["precision", "recall", "f1", "mcc", "AUC", "AUPRC"]

for col in metric_cols:
    if col in summary_all.columns:
        summary_all[col] = summary_all[col] * 100

for col in meanstd_all.columns:
    if col.endswith("_mean") or col.endswith("_std"):
        meanstd_all[col] = meanstd_all[col] * 100

# ============================================================
# 6. Prepare panel A data
# ============================================================
panelA = meanstd_all[meanstd_all["dataset"] == "MEAN"].copy()
panelA["variant"] = pd.Categorical(panelA["variant"], categories=variant_order, ordered=True)
panelA = panelA.sort_values("variant")
panelA["variant_display"] = panelA["variant"].map(variant_display)

panelA_out = panelA[[
    "variant", "f1_mean", "f1_std", "AUPRC_mean", "AUPRC_std"
]].copy()
panelA_out["variant"] = panelA_out["variant"].map(variant_display)
panelA_out.to_csv(OUTPUT_TABLE_A, sep="\t", index=False)

# ============================================================
# 7. Prepare panel B data
# ============================================================
dataset_level = meanstd_all[meanstd_all["dataset"].isin(dataset_order)].copy()

full_auprc = dataset_level[
    dataset_level["variant"] == "CatRes-GraphPLM"
][["dataset", "AUPRC_mean"]].rename(columns={"AUPRC_mean": "full_AUPRC_mean"})

heatmap_df = dataset_level.merge(full_auprc, on="dataset", how="left")
heatmap_df["AUPRC_drop"] = heatmap_df["full_AUPRC_mean"] - heatmap_df["AUPRC_mean"]
heatmap_df = heatmap_df[heatmap_df["variant"] != "CatRes-GraphPLM"].copy()

if not KEEP_GRAPH_ONLY_IN_HEATMAP:
    heatmap_df = heatmap_df[heatmap_df["variant"] != "local_graph_only"].copy()

heatmap_order = [
    "without_gated_fusion",
    "prot5_esm2",
    "esm2_only",
    "prot5_only",
]
if KEEP_GRAPH_ONLY_IN_HEATMAP:
    heatmap_order.append("local_graph_only")

heatmap_df["variant"] = pd.Categorical(heatmap_df["variant"], categories=heatmap_order, ordered=True)
heatmap_df["dataset"] = pd.Categorical(heatmap_df["dataset"], categories=dataset_order, ordered=True)
heatmap_df = heatmap_df.sort_values(["variant", "dataset"])

heatmap_matrix = heatmap_df.pivot_table(
    index="variant",
    columns="dataset",
    values="AUPRC_drop",
    aggfunc="mean",
    observed=False,
).loc[heatmap_order, dataset_order]

heatmap_out = heatmap_matrix.copy()
heatmap_out.index = [variant_display[v] for v in heatmap_out.index]
heatmap_out.columns = [dataset_display[d] for d in heatmap_out.columns]
heatmap_out.to_csv(OUTPUT_TABLE_B, sep="\t")

# ============================================================
# 8. Helper functions
# ============================================================
def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_AXIS)
    ax.spines["bottom"].set_color(COLOR_AXIS)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(color=COLOR_AXIS, labelcolor=COLOR_TEXT)
    ax.set_facecolor("white")

def add_panel_label(fig, ax, label, x_pad=0.080, y_pad=0.030):
    bbox = ax.get_position()
    fig.text(
        bbox.x0 - x_pad,
        bbox.y1 + y_pad,
        label,
        fontsize=14,
        fontweight="bold",
        color=COLOR_TEXT,
        ha="left",
        va="bottom",
    )

# ============================================================
# 9. Create figure
#    注意：这里不加总标题
# ============================================================
fig = plt.figure(figsize=(14.4, 5.2))
gs = fig.add_gridspec(
    1, 2,
    width_ratios=[1.05, 1.0],
    wspace=0.34
)

# ------------------------------------------------------------
# Panel A
# ------------------------------------------------------------
axA = fig.add_subplot(gs[0, 0])
style_axes(axA)

y = np.arange(len(panelA))
offset = 0.12

f1_mean = panelA["f1_mean"].values
f1_std = panelA["f1_std"].values
auprc_mean = panelA["AUPRC_mean"].values
auprc_std = panelA["AUPRC_std"].values
labels = panelA["variant_display"].tolist()

# highlight full model row
axA.axhspan(-0.45, 0.45, color=COLOR_FULL_BG, zorder=-3)

# faint baseline lines
for i in y:
    axA.hlines(i, xmin=0, xmax=82, color="#F1F1F1", linewidth=1.0, zorder=0)

# AUPRC layer
auprc_handle = axA.errorbar(
    auprc_mean,
    y - offset,
    xerr=auprc_std,
    fmt="o",
    color=COLOR_AUPRC,
    ecolor=COLOR_AUPRC,
    markersize=5.8,
    elinewidth=1.4,
    capsize=2.8,
    markeredgewidth=0,
    label="Mean AUPRC",
    zorder=3
)

# F1 layer
f1_handle = axA.errorbar(
    f1_mean,
    y + offset,
    xerr=f1_std,
    fmt="o",
    color=COLOR_F1,
    ecolor=COLOR_F1,
    markersize=5.6,
    elinewidth=1.4,
    capsize=2.8,
    markeredgewidth=0,
    label="Mean oracle Best-F1",
    zorder=3
)

# numeric annotations
for i in range(len(y)):
    color_label_auprc = COLOR_FULL_TEXT if i == 0 else COLOR_AUPRC
    color_label_f1 = COLOR_FULL_TEXT if i == 0 else COLOR_F1

    axA.text(
        auprc_mean[i] + auprc_std[i] + 0.7,
        y[i] - offset,
        f"{auprc_mean[i]:.1f}",
        va="center", ha="left",
        fontsize=8,
        color=color_label_auprc
    )
    axA.text(
        f1_mean[i] + f1_std[i] + 0.7,
        y[i] + offset,
        f"{f1_mean[i]:.1f}",
        va="center", ha="left",
        fontsize=8,
        color=color_label_f1
    )

# y tick labels
axA.set_yticks(y)
axA.set_yticklabels(labels)

# emphasize full model text
yticklabels = axA.get_yticklabels()
if len(yticklabels) > 0:
    yticklabels[0].set_fontweight("bold")
    yticklabels[0].set_color(COLOR_FULL_TEXT)

axA.invert_yaxis()
axA.set_xlim(0, 83)
axA.set_xlabel("Score (%)")

axA.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.35, color=COLOR_GRID)
axA.set_axisbelow(True)

# Keep the metric identifiers directly under Panel A.
axA.legend(
    [auprc_handle, f1_handle],
    ["Mean AUPRC", "Mean oracle Best-F1"],
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.54, -0.12),
    ncol=2,
    handletextpad=0.6,
    columnspacing=1.4,
    borderaxespad=0.0,
)

# ------------------------------------------------------------
# Panel B
# ------------------------------------------------------------
axB = fig.add_subplot(gs[0, 1])
axB.set_facecolor("white")

mat = heatmap_matrix.values
im = axB.imshow(
    mat,
    cmap=HEATMAP_CMAP,
    aspect="auto",
    interpolation="nearest"
)

# ticks
axB.set_xticks(np.arange(len(dataset_order)))
axB.set_xticklabels(
    [dataset_display[d] for d in dataset_order],
    rotation=20, ha="right"
)

axB.set_yticks(np.arange(len(heatmap_order)))
axB.set_yticklabels([variant_display[v] for v in heatmap_order])

# emphasize top row if needed
# no bold here; keep clean

# value annotations
vmin = np.nanmin(mat)
vmax = np.nanmax(mat)
mid = (vmin + vmax) / 2

for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_color = "white" if val > mid else COLOR_TEXT
        axB.text(
            j, i, f"{val:.1f}",
            ha="center", va="center",
            fontsize=8.2,
            color=txt_color
        )

# white cell borders
axB.set_xticks(np.arange(-0.5, len(dataset_order), 1), minor=True)
axB.set_yticks(np.arange(-0.5, len(heatmap_order), 1), minor=True)
axB.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
axB.tick_params(which="minor", bottom=False, left=False)
axB.tick_params(length=0, colors=COLOR_TEXT)

for spine in axB.spines.values():
    spine.set_visible(False)

# colorbar
cbar = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.04)
cbar.outline.set_visible(False)
cbar.ax.tick_params(labelsize=8, colors=COLOR_TEXT)
cbar.set_label("ΔAUPRC (percentage points)", fontsize=9, color=COLOR_TEXT)

# ============================================================
# 10. Final layout
#    不加总标题，只保存图
# ============================================================
fig.subplots_adjust(left=0.12, right=0.95, top=0.88, bottom=0.24, wspace=0.34)
add_panel_label(fig, axA, "A", x_pad=0.035, y_pad=0.030)
add_panel_label(fig, axB, "B", x_pad=0.035, y_pad=0.030)
plt.savefig(OUTPUT_FIG_PNG, dpi=600, bbox_inches="tight", facecolor="white")
plt.savefig(OUTPUT_FIG_PDF, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Saved:")
print(" -", OUTPUT_FIG_PNG)
print(" -", OUTPUT_FIG_PDF)
print(" -", OUTPUT_TABLE_A)
print(" -", OUTPUT_TABLE_B)
