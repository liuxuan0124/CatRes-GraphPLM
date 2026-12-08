#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_WORKERS="${NUM_WORKERS:-0}"

export CUDA_VISIBLE_DEVICES

cd "$EXP_DIR"
mkdir -p logs results

STAMP="$(date +%Y%m%d_%H%M%S)"
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u test_aegan_catres_graphplm.py \
  --dataset-root "$DATASET_ROOT" \
  --model-dir "$EXP_DIR/Model" \
  --dataset all \
  --batch-size 128 \
  --num-workers "$NUM_WORKERS" \
  --summary "$EXP_DIR/results/test_all_summary_${STAMP}.tsv" \
  | tee "logs/test_all_${STAMP}.log"
