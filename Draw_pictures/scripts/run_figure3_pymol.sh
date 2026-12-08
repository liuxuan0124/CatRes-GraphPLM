#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRAW_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DRAW_DIR}/.." && pwd)"

PYTHON_CMD="${PYTHON_CMD:-${PYTHON_BIN:-python3}}"
PYMOL_BIN="${PYMOL_BIN:-pymol}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
MODEL_CODE_DIR="${MODEL_CODE_DIR:-${PROJECT_ROOT}/CatRes-GraphPLM}"
MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/CatRes-GraphPLM/runs/seed_1/pos_weight_cap_30/Model}"
OUTPUT_DIR="${OUTPUT_DIR:-${DRAW_DIR}/outputs/figure3}"

read -r -a PYTHON_CMD_ARRAY <<< "${PYTHON_CMD}"

"${PYTHON_CMD_ARRAY[@]}" "${SCRIPT_DIR}/make_figure3_pymol.py" \
  --dataset-root "${DATASET_ROOT}" \
  --model-code-dir "${MODEL_CODE_DIR}" \
  --model-dir "${MODEL_DIR}" \
  --pymol-bin "${PYMOL_BIN}" \
  --datasets EF_fold PC \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
