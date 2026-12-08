#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SCREEN_DIR="${SCREEN_DIR:-${SCRIPT_DIR}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EPOCHS="${EPOCHS:-500}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PATIENCE="${PATIENCE:-7}"
ECFEA_DIR="${ECFEA_DIR:-${SCREEN_DIR}/updated_enzfeas}"
MODE="${1:-all}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(dirname "${SCREEN_DIR}"):${PYTHONPATH:-}"

cd "$(dirname "${SCREEN_DIR}")"
mkdir -p "${SCREEN_DIR}/logs" "${SCREEN_DIR}/Model" "${ECFEA_DIR}"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
TRAIN_LOG="${SCREEN_DIR}/logs/train_${RUN_ID}.log"
TEST_LOG="${SCREEN_DIR}/logs/test_${RUN_ID}.log"
SUMMARY_LOG="${SCREEN_DIR}/logs/summary_${RUN_ID}.log"
TEST_SUMMARY="${SCREEN_DIR}/logs/test_summary_${RUN_ID}.tsv"
RUN_MARK="${SCREEN_DIR}/logs/run_${RUN_ID}.start"
LAST_MODEL="${SCREEN_DIR}/Model/SCREEN_EC_contrastive_last.pkl"
BEST_MODEL="${SCREEN_DIR}/Model/SCREEN_EC_contrastive.pkl"

: > "${RUN_MARK}"

print_config() {
  {
    echo "[RUN_ID] ${RUN_ID}"
    echo "[SCREEN_DIR] ${SCREEN_DIR}"
    echo "[PROJECT_ROOT] ${PROJECT_ROOT}"
    echo "[DATA_ROOT] ${DATA_ROOT}"
    echo "[PYTHON_BIN] ${PYTHON_BIN}"
    echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"
    echo "[EPOCHS] ${EPOCHS}"
    echo "[NUM_WORKERS] ${NUM_WORKERS}"
    echo "[PATIENCE] ${PATIENCE}"
    echo "[ECFEA_DIR] ${ECFEA_DIR}"
    echo "[MODE] ${MODE}"
  } | tee "${SUMMARY_LOG}"
}

run_train() {
  echo "Training log: ${TRAIN_LOG}"
  "${PYTHON_BIN}" -u SCREEN/train_SCREEN.py \
    --data-root "${DATA_ROOT}" \
    --model-dir "${SCREEN_DIR}/Model" \
    --ecfea-dir "${ECFEA_DIR}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --num-workers "${NUM_WORKERS}" 2>&1 | tee "${TRAIN_LOG}"
}

run_test() {
  local prefer_current="${1:-0}"
  local model_path="${MODEL_PATH:-}"

  if [[ -z "${model_path}" && "${prefer_current}" == "1" && -f "${BEST_MODEL}" && "${BEST_MODEL}" -nt "${RUN_MARK}" ]]; then
    model_path="${BEST_MODEL}"
  fi
  if [[ -z "${model_path}" && "${prefer_current}" == "1" && -f "${LAST_MODEL}" ]]; then
    model_path="${LAST_MODEL}"
  fi
  if [[ -z "${model_path}" && -f "${BEST_MODEL}" ]]; then
    model_path="${BEST_MODEL}"
  fi
  if [[ -z "${model_path}" && -f "${LAST_MODEL}" ]]; then
    model_path="${LAST_MODEL}"
  fi
  if [[ -z "${model_path}" ]]; then
    model_path="${SCREEN_DIR}/Model/EC_contrastive.pkl"
  fi

  echo "Testing log: ${TEST_LOG}"
  echo "Using model: ${model_path}" | tee "${TEST_LOG}"
  "${PYTHON_BIN}" -u SCREEN/test_SCREEN.py \
    --data-root "${DATA_ROOT}" \
    --dataset all \
    --model-path "${model_path}" \
    --summary-path "${TEST_SUMMARY}" \
    --num-workers "${NUM_WORKERS}" 2>&1 | tee -a "${TEST_LOG}"
  echo "Test summary: ${TEST_SUMMARY}" | tee -a "${TEST_LOG}" "${SUMMARY_LOG}"
}

print_config

case "${MODE}" in
  train)
    run_train
    ;;
  test)
    run_test
    ;;
  all)
    run_train
    run_test 1
    ;;
  *)
    echo "Usage: $0 [train|test|all]"
    exit 1
    ;;
esac
