#!/bin/bash
# Evaluate a single ReactBC ckpt with 4-GPU sharded ODE eval.
# After all 4 shards finish, merge them into <out_dir>/rmsds_merged.npy +
# summary_merged.json.
#
# Usage:
#   bash eval_ckpt_4gpu.sh <ckpt_path> <label> [nfe=100] [bz=72] [gpus="4,5,6,7"]
#
# Example (matches canonical seed=42 ReactBC protocol):
#   bash eval_ckpt_4gpu.sh \
#       checkpoint/RPSB-FT-Schedule/leftnet-bc-full-s43-XXXX/sb-epoch=199-step=NNNNN.ckpt \
#       seed43
#
# Output ends up at:
#   eval_output/<label>/{shard{0..3}/, rmsds_merged.npy, summary_merged.json}
set -euo pipefail

CKPT="${1:?ckpt path required}"
LABEL="${2:?label required}"
NFE="${3:-100}"
BZ="${4:-72}"
GPUS="${5:-4,5,6,7}"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"

source "$CONDA_BASE/bin/activate" "${CONDA_ENV_NAME:-reactot}"
cd "$CODE_DIR"
export WANDB_MODE=offline
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}"

EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-$CODE_DIR/eval_output}"
OUT_DIR="$EVAL_OUTPUT_ROOT/$LABEL"
mkdir -p "$OUT_DIR"

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NUM_SHARDS=${#GPU_ARR[@]}

echo "=== Eval: $CKPT ==="
echo "  label=$LABEL nfe=$NFE bz=$BZ gpus=$GPUS num_shards=$NUM_SHARDS"
echo "  out_dir=$OUT_DIR"

PIDS=()
for i in "${!GPU_ARR[@]}"; do
    gpu="${GPU_ARR[$i]}"
    log="$OUT_DIR/shard${i}.log"
    echo "  launching shard $i on gpu $gpu -> $log"
    setsid env CUDA_VISIBLE_DEVICES="$gpu" SHARD_IDX="$i" NUM_SHARDS="$NUM_SHARDS" \
        nohup python3 -u "$PROJECT_ROOT/scripts/eval_shard_ode.py" \
            "$CKPT" "$OUT_DIR" --nfe "$NFE" --bz "$BZ" --seed 42 \
            --data-dir "${DATA_DIR:-data/transition1x}" \
            > "$log" 2>&1 < /dev/null &
    PIDS+=($!)
done

echo "  PIDs: ${PIDS[*]}"
echo "  Waiting for all shards..."
for pid in "${PIDS[@]}"; do
    wait "$pid" || echo "  WARN shard pid $pid exited non-zero"
done

echo "=== All shards done. Merging ==="
python3 - <<PYEOF
import json
from pathlib import Path
import numpy as np

out = Path("$OUT_DIR")
all_pairs = []
for sd in sorted(out.glob("shard*")):
    if not sd.is_dir():
        continue
    rs = np.load(sd / "rmsds.npy")
    bi = np.load(sd / "batch_indices.npy")
    for b_idx, r in zip(bi, np.array_split(rs, len(bi))):
        all_pairs.append((int(b_idx), r))
all_pairs.sort(key=lambda x: x[0])
rmsds = np.concatenate([r for _, r in all_pairs])
np.save(out / "rmsds_merged.npy", rmsds)

finite = rmsds[np.isfinite(rmsds)]
summary = {
    "label": "$LABEL",
    "ckpt": "$CKPT",
    "nfe": $NFE, "bz": $BZ, "seed": 42,
    "n": int(rmsds.size),
    "n_finite": int(finite.size),
    "mean": float(finite.mean()),
    "median": float(np.median(finite)),
    "std": float(finite.std()),
    "lt_0.05": float((finite < 0.05).mean()),
    "lt_0.10": float((finite < 0.10).mean()),
    "lt_0.20": float((finite < 0.20).mean()),
    "lt_0.30": float((finite < 0.30).mean()),
}
with open(out / "summary_merged.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
PYEOF
echo "=== Done ==="
