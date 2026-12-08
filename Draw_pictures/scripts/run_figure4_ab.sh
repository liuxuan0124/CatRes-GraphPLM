#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRAW_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DRAW_DIR}/.." && pwd)"

PYTHON_CMD="${PYTHON_CMD:-${PYTHON_BIN:-python3}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
MODEL_CODE_DIR="${MODEL_CODE_DIR:-${PROJECT_ROOT}/CatRes-GraphPLM}"
MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/CatRes-GraphPLM/runs/seed_1/pos_weight_cap_30/Model}"
SUMMARY="${SUMMARY:-}"
FIGURE4_DATA="${FIGURE4_DATA:-${DRAW_DIR}/outputs/figure4/data/figure4_fused_representation_raw.npz}"
FIGURE4_FINAL_DIR="${FIGURE4_FINAL_DIR:-${DRAW_DIR}/outputs/figure4/final}"
TN_MULTIPLIER="${TN_MULTIPLIER:-4}"
SEED="${SEED:-42}"

mkdir -p "${DRAW_DIR}/outputs/figure4/data" "${FIGURE4_FINAL_DIR}" "${DRAW_DIR}/outputs/logs"

read -r -a PYTHON_CMD_ARRAY <<< "${PYTHON_CMD}"
SUMMARY_ARGS=()
if [[ -n "${SUMMARY}" ]]; then
  SUMMARY_ARGS=(--summary "${SUMMARY}")
fi

echo "========== Figure 4A/B: export gated-fusion representations =========="
"${PYTHON_CMD_ARRAY[@]}" "${SCRIPT_DIR}/export_figure4_representations.py" \
  --dataset-root "${DATASET_ROOT}" \
  --model-code-dir "${MODEL_CODE_DIR}" \
  --model-dir "${MODEL_DIR}" \
  "${SUMMARY_ARGS[@]}" \
  --output "${FIGURE4_DATA}"

echo "========== Figure 4A/B: draw shared-coordinate t-SNE panels =========="
"${PYTHON_CMD_ARRAY[@]}" "${SCRIPT_DIR}/draw_figure4_ab.py" \
  --input "${FIGURE4_DATA}" \
  --output-dir "${FIGURE4_FINAL_DIR}" \
  --tn-multiplier "${TN_MULTIPLIER}" \
  --seed "${SEED}"

echo "[DONE] Figure 4A/B outputs are in ${DRAW_DIR}/outputs/figure4"
