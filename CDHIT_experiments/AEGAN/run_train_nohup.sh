#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EPOCHS="${EPOCHS:-200}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-0}"

cd "$EXP_DIR"
mkdir -p logs Model results

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/train_test_${STAMP}.log"
PID_FILE="logs/train_test_${STAMP}.pid"

export CUDA_VISIBLE_DEVICES

nohup bash -lc "
set -euo pipefail
cd '$EXP_DIR'
echo '[START]' \$(date)
echo '[PROJECT_DIR]' '$PROJECT_DIR'
echo '[EXP_DIR]' '$EXP_DIR'
echo '[DATASET_ROOT]' '$DATASET_ROOT'
echo '[PYTHON]' '$PYTHON_BIN'
echo '[CUDA_VISIBLE_DEVICES]' '$CUDA_VISIBLE_DEVICES'
echo '[SEED]' '$SEED'
echo '[EPOCHS]' '$EPOCHS'
echo '[NUM_WORKERS]' '$NUM_WORKERS'

PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u train_aegan_catres_graphplm.py \
  --dataset-root '$DATASET_ROOT' \
  --model-dir '$EXP_DIR/Model' \
  --results-dir '$EXP_DIR/results' \
  --valid-ratio 0.1 \
  --seed '$SEED' \
  --epochs '$EPOCHS' \
  --batch-size 64 \
  --num-workers '$NUM_WORKERS' \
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

echo '[TRAIN_DONE]' \$(date)

PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u test_aegan_catres_graphplm.py \
  --dataset-root '$DATASET_ROOT' \
  --model-dir '$EXP_DIR/Model' \
  --dataset all \
  --batch-size 128 \
  --num-workers '$NUM_WORKERS' \
  --summary '$EXP_DIR/results/test_all_summary_${STAMP}.tsv'

echo '[DONE]' \$(date)
" > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Started AEGAN CatRes-GraphPLM-adapted training/testing with nohup."
echo "PID: $(cat "$PID_FILE")"
echo "Log: $EXP_DIR/$LOG_FILE"
echo "Follow progress:"
echo "tail -f $EXP_DIR/$LOG_FILE"
