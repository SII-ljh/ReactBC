#!/bin/bash
# ============================================================
# ReactBC canonical training (bz=64, max_num=24000, bf16, 200 ep)
# Honors env vars:
#   SEED (default 42), USE_BC_EDGE (0/1, default 1),
#   USE_BC_ATTN (0/1, default 1), BC_VARIANT (string, default "full")
#   CUDA_VISIBLE_DEVICES — pass to restrict GPUs
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"
cd "${CODE_DIR}"

export WANDB_MODE="offline"
export SEED="${SEED:-42}"
export USE_BC_EDGE="${USE_BC_EDGE:-1}"
export USE_BC_ATTN="${USE_BC_ATTN:-1}"
export BC_VARIANT="${BC_VARIANT:-full}"
export BZ="${BZ:-64}"
export ACCUM="${ACCUM:-1}"
export MAX_NUM="${MAX_NUM:-24000}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "=== ReactBC Canonical Training ==="
echo "  SEED=${SEED}  USE_BC_EDGE=${USE_BC_EDGE}  USE_BC_ATTN=${USE_BC_ATTN}  BC_VARIANT=${BC_VARIANT}"
echo "  BZ=${BZ} ACCUM=${ACCUM} MAX_NUM=${MAX_NUM}"
echo "  PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader || true

PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}" python3 -u reactot/trainer/train_rpsb_bc_canonical.py
echo "=== Done ==="
