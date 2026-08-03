#!/bin/bash
# ============================================================
# ReactBC-Same: paper arch + bond-change, paper training config
# Purpose: isolate bond-change contribution (fair comparison)
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"
cd "${CODE_DIR}"

export WANDB_MODE="offline"

echo "=== ReactBC-Same Training ==="
echo "  10.8M params | 196ch/6L/bc32 | bz=14 | max_num=2800 | fp32 | 3000 epochs"
PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}" python3 -u reactot/trainer/train_rpsb_bc_same.py
echo "=== Done ==="
