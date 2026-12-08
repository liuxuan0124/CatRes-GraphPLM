#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/raw_dataset}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export POS_WEIGHT_CAP="${POS_WEIGHT_CAP:-30}"
export EPOCHS="${EPOCHS:-200}"
export PATIENCE="${PATIENCE:-20}"
export SAVE_AFTER_EPOCH="${SAVE_AFTER_EPOCH:-50}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
export LOG_INTERVAL="${LOG_INTERVAL:-0}"

VARIANTS="${VARIANTS:-prot5_only esm2_only prot5_esm2 local_graph_only without_gated_fusion}"
SEEDS="${SEEDS:-0 1 2 3}"
MODE="${1:-all}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${SCRIPT_DIR}/logs" "${SCRIPT_DIR}/results"

echo "[START MULTISEED ABLATIONS] $(date)"
echo "[SCRIPT_DIR] ${SCRIPT_DIR}"
echo "[PROJECT_ROOT] ${PROJECT_ROOT}"
echo "[DATASET_ROOT] ${DATASET_ROOT}"
echo "[PYTHON_BIN] ${PYTHON_BIN}"
echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"
echo "[VARIANTS] ${VARIANTS}"
echo "[SEEDS] ${SEEDS}"
echo "[POS_WEIGHT_CAP] ${POS_WEIGHT_CAP}"
echo "[MODE] ${MODE}"
echo "[RUN_ID] ${RUN_ID}"

cap_slug="${POS_WEIGHT_CAP//./p}"

for variant in ${VARIANTS}; do
  variant_dir="${SCRIPT_DIR}/${variant}"
  if [[ ! -d "${variant_dir}" ]]; then
    echo "[ERROR] Missing variant directory: ${variant_dir}"
    exit 1
  fi
  for seed in ${SEEDS}; do
    run_root="${variant_dir}/runs/seed_${seed}/pos_weight_cap_${cap_slug}"
    model_path="${run_root}/Model/best_model.pt"

    if [[ "${MODE}" != "test" && "${FORCE:-0}" != "1" && -f "${model_path}" ]]; then
      if [[ "${SKIP_EXISTING:-1}" == "1" ]]; then
        echo "[SKIP] ${variant} seed=${seed} cap=${POS_WEIGHT_CAP}; existing checkpoint: ${model_path}"
        continue
      fi
      echo "[ERROR] Existing checkpoint found: ${model_path}"
      echo "[ERROR] Set SKIP_EXISTING=1 to skip or FORCE=1 to rerun."
      exit 1
    fi

    echo
    echo "========== ${variant} seed=${seed} cap=${POS_WEIGHT_CAP} mode=${MODE} $(date) =========="
    (
      cd "${variant_dir}"
      SEED="${seed}" RUN_ID="${RUN_ID}_seed${seed}" bash run_ablation.sh "${MODE}"
    )
    echo "========== DONE ${variant} seed=${seed} $(date) =========="
  done
done

echo "[AGGREGATE] $(date)"
"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_multiseed_ablations.py" \
  --root "${SCRIPT_DIR}" \
  --variants ${VARIANTS} \
  --seeds ${SEEDS} \
  --caps "${POS_WEIGHT_CAP}" \
  --out-dir "${SCRIPT_DIR}/results" \
  --run-id "${RUN_ID}"

echo "[DONE MULTISEED ABLATIONS] $(date)"
