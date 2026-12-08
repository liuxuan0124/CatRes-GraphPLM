#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-catres_pymol}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda was not found. Please load miniconda/anaconda first."
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[SKIP] conda environment ${ENV_NAME} already exists."
else
  conda create -y -n "${ENV_NAME}" -c conda-forge python=3.10 pymol-open-source matplotlib pillow numpy
fi

echo "[DONE] PyMOL render environment is ready: ${ENV_NAME}"
echo "Test with:"
echo "  conda run -n ${ENV_NAME} pymol -cq -h"
