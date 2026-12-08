#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/Dataset/CD-HIT_dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODE="${1:-all}"
CAPS="${CAPS:-30}"
SEEDS="${SEEDS:-0 1 2 3 4}"
POS_WEIGHT_CAP="${POS_WEIGHT_CAP:-30}"
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-200}"
PATIENCE="${PATIENCE:-20}"
SAVE_AFTER_EPOCH="${SAVE_AFTER_EPOCH:-50}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_INTERVAL="${LOG_INTERVAL:-0}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1

cd "${EXP_DIR}"
mkdir -p logs results runs_cdhit

RUN_ID="$(date +%Y%m%d_%H%M%S)"
MULTISEED_LOG="logs/multiseed_${RUN_ID}.log"
MULTISEED_SUMMARY="results/multiseed_summary_${RUN_ID}.tsv"
MULTISEED_AGGREGATE="results/multiseed_aggregate_${RUN_ID}.tsv"

cap_slug() {
  local cap="$1"
  echo "${cap//./p}"
}

run_root_for() {
  local seed="$1"
  local cap="$2"
  local slug
  slug="$(cap_slug "${cap}")"
  echo "runs_cdhit/seed_${seed}/pos_weight_cap_${slug}"
}

run_train_one() {
  local seed="$1"
  local cap="$2"
  local run_root
  run_root="$(run_root_for "${seed}" "${cap}")"
  local train_log="${run_root}/logs/train_${RUN_ID}.log"

  mkdir -p "${run_root}/logs" "${run_root}/Model" "${run_root}/results"
  {
    echo "[START TRAIN] $(date)"
    echo "[EXP_DIR] ${EXP_DIR}"
    echo "[RUN_ROOT] ${EXP_DIR}/${run_root}"
    echo "[DATASET_ROOT] ${DATASET_ROOT}"
    echo "[PYTHON] ${PYTHON_BIN}"
    echo "[CUDA_VISIBLE_DEVICES] ${CUDA_VISIBLE_DEVICES}"
    echo "[SEED] ${seed}"
    echo "[POS_WEIGHT_CAP] ${cap}"
    "${PYTHON_BIN}" -u train.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${run_root}/Model" \
      --results-dir "${run_root}/results" \
      --epochs "${EPOCHS}" \
      --patience "${PATIENCE}" \
      --save-after-epoch "${SAVE_AFTER_EPOCH}" \
      --num-workers "${NUM_WORKERS}" \
      --seed "${seed}" \
      --pos-weight-cap "${cap}" \
      --log-interval "${LOG_INTERVAL}"
    echo "[TRAIN DONE] $(date)"
  } 2>&1 | tee "${train_log}"
}

run_test_one() {
  local seed="$1"
  local cap="$2"
  local run_root
  run_root="$(run_root_for "${seed}" "${cap}")"
  local model_path="${MODEL_PATH:-${run_root}/Model/best_model.pt}"
  local test_log="${run_root}/logs/test_${RUN_ID}.log"
  local summary="${run_root}/results/test_all_summary_${RUN_ID}.tsv"

  mkdir -p "${run_root}/logs" "${run_root}/results"
  {
    echo "[START TEST] $(date)"
    echo "[EXP_DIR] ${EXP_DIR}"
    echo "[RUN_ROOT] ${EXP_DIR}/${run_root}"
    echo "[DATASET_ROOT] ${DATASET_ROOT}"
    echo "[MODEL_PATH] ${model_path}"
    echo "[SEED] ${seed}"
    echo "[POS_WEIGHT_CAP] ${cap}"
    "${PYTHON_BIN}" -u test.py \
      --dataset-root "${DATASET_ROOT}" \
      --model-dir "${run_root}/Model" \
      --model-path "${model_path}" \
      --dataset all \
      --num-workers "${NUM_WORKERS}" \
      --summary "${summary}"
    echo "[TEST DONE] $(date)"
  } 2>&1 | tee "${test_log}"
}

append_summary_one() {
  local seed="$1"
  local cap="$2"
  local run_root
  run_root="$(run_root_for "${seed}" "${cap}")"
  local summary="${run_root}/results/test_all_summary_${RUN_ID}.tsv"

  if [[ ! -f "${summary}" ]]; then
    echo "[WARN] Missing summary for seed ${seed}, cap ${cap}: ${summary}" | tee -a "${MULTISEED_LOG}"
    return
  fi

  awk -v seed="${seed}" -v cap="${cap}" 'BEGIN{FS=OFS="\t"} NR>1 {print seed, cap, $0}' "${summary}" >> "${MULTISEED_SUMMARY}"
}

write_aggregate() {
  "${PYTHON_BIN}" - <<PY
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

summary = Path("${MULTISEED_SUMMARY}")
aggregate = Path("${MULTISEED_AGGREGATE}")
metrics = ["precision", "recall", "f1", "mcc", "AUC", "AUPRC"]
groups = defaultdict(list)

with summary.open() as handle:
    reader = csv.DictReader(handle, delimiter="\\t")
    for row in reader:
        key = (row["pos_weight_cap"], row["dataset"])
        groups[key].append(row)

with aggregate.open("w") as handle:
    writer = csv.writer(handle, delimiter="\\t")
    header = ["pos_weight_cap", "dataset", "n"]
    for metric in metrics:
        header.extend([metric + "_mean", metric + "_std"])
    writer.writerow(header)

    def dataset_order(item):
        cap, dataset = item
        order = {"EF_fold": 0, "EF_superfamily": 1, "HA_superfamily": 2, "NN": 3, "PC": 4, "MEAN": 5}
        return (float(cap), order.get(dataset, 99), dataset)

    for key in sorted(groups, key=dataset_order):
        cap, dataset = key
        rows = groups[key]
        out = [cap, dataset, len(rows)]
        for metric in metrics:
            values = [float(row[metric]) for row in rows if row[metric] != "NA"]
            out.append("{:.8f}".format(mean(values)))
            out.append("{:.8f}".format(stdev(values) if len(values) > 1 else 0.0))
        writer.writerow(out)
PY
}

run_all_one() {
  local seed="$1"
  local cap="$2"
  run_train_one "${seed}" "${cap}"
  run_test_one "${seed}" "${cap}"
}

run_multiseed() {
  {
    echo "[START MULTISEED] $(date)"
    echo "[EXP_DIR] ${EXP_DIR}"
    echo "[DATASET_ROOT] ${DATASET_ROOT}"
    echo "[CAPS] ${CAPS}"
    echo "[SEEDS] ${SEEDS}"
    echo -e "seed\tpos_weight_cap\tdataset\tprecision\trecall\tf1\tmcc\tAUC\tAUPRC\tthreshold" > "${MULTISEED_SUMMARY}"
  } 2>&1 | tee "${MULTISEED_LOG}"

  for seed in ${SEEDS}; do
    for cap in ${CAPS}; do
      {
        echo
        echo "========== SEED=${seed} POS_WEIGHT_CAP=${cap} =========="
      } 2>&1 | tee -a "${MULTISEED_LOG}"
      run_all_one "${seed}" "${cap}" 2>&1 | tee -a "${MULTISEED_LOG}"
      append_summary_one "${seed}" "${cap}"
      write_aggregate
    done
  done

  {
    echo "[MULTISEED DONE] $(date)"
    echo "[MULTISEED SUMMARY] ${EXP_DIR}/${MULTISEED_SUMMARY}"
    echo "[MULTISEED AGGREGATE] ${EXP_DIR}/${MULTISEED_AGGREGATE}"
  } 2>&1 | tee -a "${MULTISEED_LOG}"
}

case "${MODE}" in
  train)
    run_train_one "${SEED}" "${POS_WEIGHT_CAP}"
    ;;
  test)
    run_test_one "${SEED}" "${POS_WEIGHT_CAP}"
    ;;
  all)
    run_all_one "${SEED}" "${POS_WEIGHT_CAP}"
    ;;
  multiseed)
    run_multiseed
    ;;
  *)
    echo "Usage: $0 [multiseed|all|train|test]"
    exit 1
    ;;
esac

echo "[DONE] $(date)"
