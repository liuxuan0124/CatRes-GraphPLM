#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

RAW_DATASET="${RAW_DATASET:-${PROJECT_ROOT}/Dataset/raw_dataset}"
OUT_DATASET="${OUT_DATASET:-${PROJECT_ROOT}/Dataset/CD-HIT_dataset}"
CD_HIT_BIN="${CD_HIT_BIN:-cd-hit-2d}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
THREADS="${THREADS:-8}"
MEMORY="${MEMORY:-0}"

cd "${PROJECT_ROOT}"

"${PYTHON_BIN}" -u Data_processed/make_cd_hit_dataset.py \
  --raw-dataset "${RAW_DATASET}" \
  --out-dataset "${OUT_DATASET}" \
  --cd-hit-bin "${CD_HIT_BIN}" \
  --identity 0.4 \
  --word-size 2 \
  --threads "${THREADS}" \
  --memory "${MEMORY}" \
  --overwrite
