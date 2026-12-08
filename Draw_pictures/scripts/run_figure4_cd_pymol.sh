#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRAW_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DRAW_DIR}/.." && pwd)"

PYTHON_CMD="${PYTHON_CMD:-${PYTHON_BIN:-python3}}"
PYMOL_BIN="${PYMOL_BIN:-pymol}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
PREDICTION_TSV="${PREDICTION_TSV:-${DRAW_DIR}/outputs/figure3/data/figure3_per_residue_predictions.tsv}"
CASE_METRICS_TSV="${CASE_METRICS_TSV:-${DRAW_DIR}/outputs/figure3/data/figure3_case_metrics.tsv}"
CASES_TSV="${CASES_TSV:-${DRAW_DIR}/outputs/figure4/data/figure4_cd_selected_cases.tsv}"
OUTPUT_DIR="${OUTPUT_DIR:-${DRAW_DIR}/outputs/figure4}"

mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/panels" "${OUTPUT_DIR}/pml" "${OUTPUT_DIR}/final" "${DRAW_DIR}/outputs/logs"

read -r -a PYTHON_CMD_ARRAY <<< "${PYTHON_CMD}"

echo "========== Figure 4C/D: render PyMOL structural panels =========="
"${PYTHON_CMD_ARRAY[@]}" "${SCRIPT_DIR}/make_figure4_cd_pymol.py" \
  --dataset-root "${DATASET_ROOT}" \
  --prediction-tsv "${PREDICTION_TSV}" \
  --case-metrics-tsv "${CASE_METRICS_TSV}" \
  --cases-tsv "${CASES_TSV}" \
  --output-dir "${OUTPUT_DIR}" \
  --pymol-bin "${PYMOL_BIN}" \
  --refresh-cases

echo "========== Figure 4C/D: compose final C/D panel =========="
"${PYTHON_CMD_ARRAY[@]}" "${SCRIPT_DIR}/compose_figure4_cd.py" \
  --rendered-tsv "${OUTPUT_DIR}/data/figure4_cd_rendered_panels.tsv" \
  --output-dir "${OUTPUT_DIR}/final"

echo "[DONE] Figure 4C/D outputs are in ${OUTPUT_DIR}"
