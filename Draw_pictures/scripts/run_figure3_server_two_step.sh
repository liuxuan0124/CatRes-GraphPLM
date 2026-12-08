#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRAW_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TRAIN_PYTHON="${TRAIN_PYTHON:-python3}"
PYMOL_ENV="${PYMOL_ENV:-catres_pymol}"

cd "${DRAW_DIR}"

echo "========== Step 1: export per-residue predictions =========="
PYTHON_CMD="${TRAIN_PYTHON}" bash "${SCRIPT_DIR}/run_figure3_pymol.sh" --no-render

echo "========== Step 2: render PyMOL panels =========="
PYTHON_CMD="conda run -n ${PYMOL_ENV} python" \
PYMOL_BIN="conda run -n ${PYMOL_ENV} pymol" \
bash "${SCRIPT_DIR}/run_figure3_pymol.sh" \
  --no-export \
  --prediction-tsv outputs/figure3/data/figure3_per_residue_predictions.tsv \
  --cases-tsv outputs/figure3/data/figure3_selected_cases.tsv

echo "========== Step 3: compose Figure 3 =========="
conda run -n "${PYMOL_ENV}" python "${SCRIPT_DIR}/compose_figure3.py"

echo "[DONE] Figure 3 outputs are in ${DRAW_DIR}/outputs/figure3"
