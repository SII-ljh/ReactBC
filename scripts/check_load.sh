#!/bin/bash
# Step-0 equivalence self-check.
# Usage: PRETRAIN_CKPT=<path> bash check_load.sh
set -e

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"

export PRETRAIN_CKPT="${PRETRAIN_CKPT:-checkpoint/RPSB-FT-Schedule/leftnet-baseline-vanilla-7687136c28ed/sb-epoch=199-step=14205.ckpt}"

echo "Checking pretrained-load equivalence with ckpt: $PRETRAIN_CKPT"
python scripts/check_pretrain_load.py --ckpt "$PRETRAIN_CKPT"
