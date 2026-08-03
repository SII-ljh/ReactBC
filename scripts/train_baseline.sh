#!/bin/bash
# ============================================================
# Vanilla React-OT Baseline Training (NO bond-change)
# Target: H200 (8-GPU or single-GPU)
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"

cd "${CODE_DIR}"

export WANDB_MODE="offline"

NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
echo "=== Detected ${NUM_GPUS} GPU(s) ==="

echo "=== Starting Vanilla React-OT Baseline Training ==="
echo "Code:  ${CODE_DIR}"
echo "Key diff: use_bond_change=False (no bond-change features)"

PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}" python3 -u reactot/trainer/train_rpsb_baseline.py

echo "=== Baseline Training finished ==="
