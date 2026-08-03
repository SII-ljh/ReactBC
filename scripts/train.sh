#!/bin/bash
# ============================================================
# Bond-Change-Aware React-OT Training Script
# Target: H200 (8-GPU or single-GPU)
# ============================================================
set -euo pipefail

# ---------- Paths ----------
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

# ---------- Conda ----------
source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"

# ---------- Working directory ----------
cd "${CODE_DIR}"

# ---------- WandB ----------
export WANDB_MODE="offline"

# ---------- GPU Config ----------
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
echo "=== Detected ${NUM_GPUS} GPU(s) ==="

# ---------- Launch ----------
echo "=== Starting Bond-Change React-OT training ==="
echo "Code:  ${CODE_DIR}"
echo "WandB: ${WANDB_MODE}"

PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}" python3 -u reactot/trainer/train_rpsb_ts1x.py

echo "=== Training finished ==="
