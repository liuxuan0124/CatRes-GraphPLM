#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
export DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CAPS="${CAPS:-30}"
export SEEDS="${SEEDS:-0 2 3}"
export POS_WEIGHT_CAP="${POS_WEIGHT_CAP:-30}"
export EPOCHS="${EPOCHS:-200}"
export PATIENCE="${PATIENCE:-20}"
export SAVE_AFTER_EPOCH="${SAVE_AFTER_EPOCH:-50}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
export LOG_INTERVAL="${LOG_INTERVAL:-0}"

cd "${EXP_DIR}"

echo "[RUN REMAINING SEEDS] $(date)"
echo "[EXP_DIR] ${EXP_DIR}"
echo "[DATASET_ROOT] ${DATASET_ROOT}"
echo "[PYTHON_BIN] ${PYTHON_BIN}"
echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"
echo "[SEEDS] ${SEEDS}"
echo "[CAPS] ${CAPS}"

if [[ "${FORCE:-0}" != "1" ]]; then
  for seed in ${SEEDS}; do
    for cap in ${CAPS}; do
      cap_slug="${cap//./p}"
      model_path="${EXP_DIR}/runs/seed_${seed}/pos_weight_cap_${cap_slug}/Model/best_model.pt"
      if [[ -f "${model_path}" ]]; then
        echo "[ERROR] Existing checkpoint found: ${model_path}"
        echo "[ERROR] Refusing to overwrite. Set FORCE=1 only if you intentionally want to rerun it."
        exit 1
      fi
    done
  done
fi

bash "${SCRIPT_DIR}/run_benchmark.sh" multiseed

echo "[AGGREGATE SEEDS 0 1 2 3] $(date)"
"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_robustness_runs.py" \
  --runs-dir "${EXP_DIR}/runs" \
  --seeds 0 1 2 3 \
  --caps 30 \
  --out-dir "${EXP_DIR}/results"

echo "[DONE REMAINING SEEDS] $(date)"
