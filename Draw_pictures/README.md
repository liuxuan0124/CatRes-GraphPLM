# CatRes-GraphPLM Figures

This directory contains the scripts and outputs used to generate paper figures.

## Directory layout

```text
Draw_pictures/
├── README.md
├── scripts/
│   ├── draw_figure2.py
│   ├── make_figure3_pymol.py
│   ├── compose_figure3.py
│   ├── export_figure4_representations.py
│   ├── draw_figure4_ab.py
│   ├── run_figure3_pymol.sh
│   ├── run_figure3_server_two_step.sh
│   ├── run_figure4_ab.sh
│   └── setup_pymol_server.sh
└── outputs/
    ├── figure2/
    │   ├── Figure2_combined.pdf
    │   └── Figure2_combined.png
    ├── figure3/
    │   ├── final/
    │   ├── panels/
    │   ├── data/
    │   └── pml/
    ├── figure4/
    │   ├── final/
    │   └── data/
    └── logs/
```

## Figure 2

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Draw_pictures
python3 scripts/draw_figure2.py
```

Outputs:

```text
outputs/figure2/Figure2_combined.pdf
outputs/figure2/Figure2_combined.png
```

## Figure 3

Prepare the PyMOL environment once:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Draw_pictures
bash scripts/setup_pymol_server.sh
```

Run the complete Figure 3 workflow:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Draw_pictures
TRAIN_PYTHON=/home/liuxuan/miniconda3/envs/MPBind-ESM2/bin/python \
nohup bash scripts/run_figure3_server_two_step.sh > outputs/logs/figure3_server.nohup.log 2>&1 &
tail -f outputs/logs/figure3_server.nohup.log
```

Outputs:

```text
outputs/figure3/final/Figure3_final_structural_interpretation.pdf
outputs/figure3/final/Figure3_final_structural_interpretation.png
outputs/figure3/panels/
outputs/figure3/data/
outputs/figure3/pml/
```

To reuse existing prediction TSV files and rerender only PyMOL panels:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Draw_pictures
PYTHON_CMD="conda run -n catres_pymol python" \
PYMOL_BIN="conda run -n catres_pymol pymol" \
bash scripts/run_figure3_pymol.sh \
  --no-export \
  --prediction-tsv outputs/figure3/data/figure3_per_residue_predictions.tsv \
  --cases-tsv outputs/figure3/data/figure3_selected_cases.tsv
```

Then compose the final A-F figure:

```bash
conda run -n catres_pymol python scripts/compose_figure3.py
```

## Figure 4A/B

Figure 4A/B visualizes residue-level gated-fusion representations using one
shared t-SNE coordinate system:

- Figure 4A: true catalytic versus non-catalytic labels.
- Figure 4B: all selected residues are shown as a light-gray background, and
  residues with predicted probability >= 0.20 are overlaid on the same t-SNE
  coordinates with a probability colorbar.
- `figure4_fused_representation_raw.npz` stores all exported residues. The
  plotting script keeps all annotated positives and predicted positives, then
  samples TN residues before PCA/t-SNE so non-catalytic residues do not
  overwhelm the panels.

Run on the server:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Draw_pictures
PYTHON_CMD=/home/liuxuan/miniconda3/envs/MPBind-ESM2/bin/python \
TN_MULTIPLIER=4 \
nohup bash scripts/run_figure4_ab.sh > outputs/logs/figure4_ab.nohup.log 2>&1 &
tail -f outputs/logs/figure4_ab.nohup.log
```

Outputs:

```text
outputs/figure4/data/figure4_fused_representation_raw.npz
outputs/figure4/data/figure4_tsne_coordinates.npz
outputs/figure4/data/figure4_ab_summary.json
outputs/figure4/final/Figure4_AB_tsne.pdf
outputs/figure4/final/Figure4_AB_tsne.png
```

## Figure 4C/D

Figure 4C/D uses PyMOL to visualize two representative structural cases:

- Figure 4C: `1O7J: Chain A`, a successful EF-fold case.
- Figure 4D: `1B93: Chain A`, an explanatory PC case with one false-positive
  residue near the active-site region.
- Each panel contains an overall structure and a tighter active-site zoom-in view.
  Protein backbones are teal, correctly predicted catalytic residues are
  orange, the false-positive residue is purple, and surrounding pocket residues
  are green.

Run locally with the macOS PyMOL app:

```bash
cd /Users/liuxuan/Learning/project/CatRes-GraphPLM/Draw_pictures
PYTHON_CMD=/opt/anaconda3/bin/python \
PYMOL_BIN=/Applications/PyMOL.app/Contents/MacOS/PyMOL \
bash scripts/run_figure4_cd_pymol.sh
```

Outputs:

```text
outputs/figure4/data/figure4_cd_selected_cases.tsv
outputs/figure4/data/figure4_cd_rendered_panels.tsv
outputs/figure4/pml/
outputs/figure4/panels/
outputs/figure4/panels/Figure4C_overall.png
outputs/figure4/panels/Figure4C_zoom.png
outputs/figure4/panels/Figure4D_overall.png
outputs/figure4/panels/Figure4D_zoom.png
outputs/figure4/final/Figure4_CD_structural_interpretation.pdf
outputs/figure4/final/Figure4_CD_structural_interpretation.png
outputs/figure4/final/Figure4_ABCD_combined.pdf
outputs/figure4/final/Figure4_ABCD_combined.png
```
