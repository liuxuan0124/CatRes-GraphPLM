#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODE="${1:-all}"

SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-200}"
NUM_WORKERS="${NUM_WORKERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-128}"

export CUDA_VISIBLE_DEVICES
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
  echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"
  echo "[SEED] ${SEED}"
  echo "[EPOCHS] ${EPOCHS}"
  echo "[NUM_WORKERS] ${NUM_WORKERS}"
}

run_train() {
  {
    echo "[START TRAIN] $(date)"
    print_config
    "${PYTHON_BIN}" -u train_aegan_catres_graphplm.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${EXP_DIR}/Model" \
      --results-dir "${EXP_DIR}/results" \
      --valid-ratio 0.1 \
      --seed "${SEED}" \
      --epochs "${EPOCHS}" \
      --batch-size "${BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
      --layers 24 \
      --heads 4 \
      --learning-rate 0.001 \
      --weight-decay 0.0001 \
      --dropout 0.3 \
      --neg-per-pos 4 \
      --positive-class-weight 5.0 \
      --early-stop-after 50 \
      --patience 20 \
      --log-interval 100
    echo "[TRAIN DONE] $(date)"
  } 2>&1 | tee "${TRAIN_LOG}"
}

run_test() {
  {
    echo "[START TEST] $(date)"
    print_config
    "${PYTHON_BIN}" -u test_aegan_catres_graphplm.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${EXP_DIR}/Model" \
      --dataset all \
      --batch-size "${TEST_BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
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
