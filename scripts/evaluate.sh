#!/bin/bash
# ============================================================
# Bond-Change React-OT Evaluation Script
# Usage: bash evaluate.sh <checkpoint_path>
# ============================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash evaluate.sh <checkpoint_path>"
    echo ""
    echo "Checkpoints are saved at:"
    echo "  checkpoint/RPSB-FT-Schedule/{run_name}/sb-*.ckpt"
    echo ""
    echo "To list available checkpoints:"
    echo "  find checkpoint -name '*.ckpt' | sort"
    exit 1
fi

CKPT_PATH="$1"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"
cd "${CODE_DIR}"

export WANDB_MODE="offline"

echo "=== Evaluating checkpoint: ${CKPT_PATH} ==="
python3 -u reactot/evaluate/evaluate_bc.py "${CKPT_PATH}"
echo "=== Evaluation finished ==="
