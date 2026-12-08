#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_DIR}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${EXP_DIR}"
mkdir -p logs results

STAMP="$(date +%Y%m%d_%H%M%S)"
PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -u test_crpred.py \
  --dataset-root "${DATASET_ROOT}" \
  --model-dir "${EXP_DIR}/Model" \
  --dataset all \
  --summary "${EXP_DIR}/results/test_all_summary_${STAMP}.tsv" \
  | tee "logs/test_all_${STAMP}.log"
