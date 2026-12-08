#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VARIANT="$(basename "${SCRIPT_DIR}")"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-0}"
POS_WEIGHT_CAP="${POS_WEIGHT_CAP:-30}"
EPOCHS="${EPOCHS:-200}"
PATIENCE="${PATIENCE:-20}"
SAVE_AFTER_EPOCH="${SAVE_AFTER_EPOCH:-50}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_INTERVAL="${LOG_INTERVAL:-0}"
MODE="${1:-all}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

cap_slug="${POS_WEIGHT_CAP//./p}"
if [[ "${LEGACY_LAYOUT:-0}" == "1" ]]; then
  RUN_ROOT="${SCRIPT_DIR}"
else
  RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/runs/seed_${SEED}/pos_weight_cap_${cap_slug}}"
fi

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/Model" "${RUN_ROOT}/results"

echo "[ABLATION] ${VARIANT}"
echo "[SCRIPT_DIR] ${SCRIPT_DIR}"
echo "[RUN_ROOT] ${RUN_ROOT}"
echo "[PROJECT_ROOT] ${PROJECT_ROOT}"
echo "[DATASET_ROOT] ${DATASET_ROOT}"
echo "[PYTHON_BIN] ${PYTHON_BIN}"
echo "[SEED] ${SEED}"
echo "[POS_WEIGHT_CAP] ${POS_WEIGHT_CAP}"
echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"

if [[ "${MODE}" == "train" || "${MODE}" == "all" ]]; then
  TRAIN_LOG="${RUN_ROOT}/logs/train_${RUN_ID}.log"
  echo "[TRAIN_LOG] ${TRAIN_LOG}"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/train.py" \
    --dataset-root "${DATASET_ROOT}" \
    --model-dir "${RUN_ROOT}/Model" \
    --results-dir "${RUN_ROOT}/results" \
    --seed "${SEED}" \
    --pos-weight-cap "${POS_WEIGHT_CAP}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --save-after-epoch "${SAVE_AFTER_EPOCH}" \
    --num-workers "${NUM_WORKERS}" \
    --log-interval "${LOG_INTERVAL}" 2>&1 | tee "${TRAIN_LOG}"
fi

if [[ "${MODE}" == "test" || "${MODE}" == "all" ]]; then
  TEST_LOG="${RUN_ROOT}/logs/test_${RUN_ID}.log"
  SUMMARY="${RUN_ROOT}/results/test_all_summary_${RUN_ID}.tsv"
  MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/Model/best_model.pt}"
  echo "[TEST_LOG] ${TEST_LOG}"
  echo "[SUMMARY] ${SUMMARY}"
  echo "[MODEL_PATH] ${MODEL_PATH}"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/test.py" \
    --dataset-root "${DATASET_ROOT}" \
    --model-dir "${RUN_ROOT}/Model" \
    --model-path "${MODEL_PATH}" \
    --summary "${SUMMARY}" \
    --num-workers "${NUM_WORKERS}" 2>&1 | tee "${TEST_LOG}"
fi
