#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${1:-all}"

SEED="${SEED:-0}"
VALID_RATIO="${VALID_RATIO:-0.1}"
NEG_PER_POS="${NEG_PER_POS:-6}"
SVM_C="${SVM_C:-1.5}"
SVM_GAMMA="${SVM_GAMMA:-0.03}"
SVM_CACHE="${SVM_CACHE:-2000}"
SVM_PROGRESS_INTERVAL="${SVM_PROGRESS_INTERVAL:-60}"

export PYTHONUNBUFFERED=1

cd "${EXP_DIR}"
mkdir -p logs Model results

RUN_ID="$(date +%Y%m%d_%H%M%S)"
TRAIN_LOG="logs/train_${RUN_ID}.log"
TEST_LOG="logs/test_${RUN_ID}.log"
SUMMARY="results/test_all_summary_${RUN_ID}.tsv"

print_config() {
  echo "[RUN_ID] ${RUN_ID}"
  echo "[PROJECT_DIR] ${PROJECT_DIR}"
  echo "[EXP_DIR] ${EXP_DIR}"
  echo "[DATASET_ROOT] ${DATASET_ROOT}"
  echo "[PYTHON_BIN] ${PYTHON_BIN}"
  echo "[SEED] ${SEED}"
  echo "[VALID_RATIO] ${VALID_RATIO}"
  echo "[NEG_PER_POS] ${NEG_PER_POS}"
  echo "[SVM_C] ${SVM_C}"
  echo "[SVM_GAMMA] ${SVM_GAMMA}"
  echo "[SVM_CACHE] ${SVM_CACHE}"
  echo "[SVM_PROGRESS_INTERVAL] ${SVM_PROGRESS_INTERVAL}"
}

run_train() {
  {
    echo "[START TRAIN] $(date)"
    print_config
    "${PYTHON_BIN}" -u train_crpred.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${EXP_DIR}/Model" \
      --results-dir "${EXP_DIR}/results" \
      --valid-ratio "${VALID_RATIO}" \
      --seed "${SEED}" \
      --neg-per-pos "${NEG_PER_POS}" \
      --svm-c "${SVM_C}" \
      --svm-gamma "${SVM_GAMMA}" \
      --svm-cache "${SVM_CACHE}" \
      --svm-progress-interval "${SVM_PROGRESS_INTERVAL}"
    echo "[TRAIN DONE] $(date)"
  } 2>&1 | tee "${TRAIN_LOG}"
}

run_test() {
  {
    echo "[START TEST] $(date)"
    print_config
    "${PYTHON_BIN}" -u test_crpred.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${EXP_DIR}/Model" \
      --dataset all \
      --summary "${EXP_DIR}/${SUMMARY}"
    echo "[TEST DONE] $(date)"
    echo "[SUMMARY] ${EXP_DIR}/${SUMMARY}"
  } 2>&1 | tee "${TEST_LOG}"
}

case "${MODE}" in
  train)
    run_train
    ;;
  test)
    run_test
    ;;
  all)
    run_train
    run_test
    ;;
  *)
    echo "Usage: $0 [all|train|test]"
    exit 1
    ;;
esac

echo "[DONE] $(date)"
