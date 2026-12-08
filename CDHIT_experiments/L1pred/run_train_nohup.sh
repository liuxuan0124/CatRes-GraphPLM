#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${SEED:-0}"

cd "$EXP_DIR"
mkdir -p logs Model results

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/train_test_${STAMP}.log"
PID_FILE="logs/train_test_${STAMP}.pid"

nohup bash -lc "
set -euo pipefail
cd '$EXP_DIR'
echo '[START]' \$(date)
echo '[PROJECT_DIR]' '$PROJECT_DIR'
echo '[EXP_DIR]' '$EXP_DIR'
echo '[DATASET_ROOT]' '$DATASET_ROOT'
echo '[PYTHON]' '$PYTHON_BIN'
echo '[SEED]' '$SEED'

PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u train_l1pred.py \
  --dataset-root '$DATASET_ROOT' \
  --model-dir '$EXP_DIR/Model' \
  --results-dir '$EXP_DIR/results' \
  --valid-ratio 0.1 \
  --seed '$SEED' \
  --half-window 6 \
  --neg-per-pos 6 \
  --logreg-c 500.0 \
  --max-iter 3000 \
  --progress-interval 60

echo '[TRAIN_DONE]' \$(date)

PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u test_l1pred.py \
  --dataset-root '$DATASET_ROOT' \
  --model-dir '$EXP_DIR/Model' \
  --dataset all \
  --summary '$EXP_DIR/results/test_all_summary_${STAMP}.tsv'

echo '[DONE]' \$(date)
" > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Started L1pred-adapted training/testing with nohup."
echo "PID: $(cat "$PID_FILE")"
echo "Log: $EXP_DIR/$LOG_FILE"
echo "Follow progress:"
echo "tail -f $EXP_DIR/$LOG_FILE"
