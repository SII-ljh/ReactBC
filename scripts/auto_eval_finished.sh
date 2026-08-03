#!/bin/bash
# Watch all 4 training dirs; when a 199-step ckpt appears (full training done),
# trigger eval_ckpt_4gpu.sh against it. Once all 4 trained ckpts have been
# evaluated, summarize.
#
# Run as:  nohup bash auto_eval_finished.sh > logs_repro/auto_eval.log 2>&1 &
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_BASE="$PROJECT_ROOT/checkpoint/RPSB-FT-Schedule"
EVAL_SCRIPT="$PROJECT_ROOT/scripts/eval_ckpt_4gpu.sh"
export EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-$PROJECT_ROOT/eval_output}"

# Map variant -> output label
declare -A LABELS=(
    ["bc-full-s43"]="seed43"
    ["bc-full-s44"]="seed44"
    ["bc-edgeonly-s42"]="edgeonly"
    ["bc-attnonly-s42"]="attnonly"
)
declare -A DONE
done_count=0
total=${#LABELS[@]}

echo "[auto_eval] waiting for 4 trainings (ckpt at epoch=199) to finish..."

while [ "$done_count" -lt "$total" ]; do
    for variant in "${!LABELS[@]}"; do
        if [ -n "${DONE[$variant]:-}" ]; then continue; fi
        # Look for any directory matching this variant with a 199-step ckpt
        for d in "$CKPT_BASE"/leftnet-"$variant"-*; do
            [ -d "$d" ] || continue
            final="$(ls -1 "$d"/sb-epoch=199-*.ckpt 2>/dev/null | head -1 || true)"
            if [ -n "$final" ]; then
                label="${LABELS[$variant]}"
                echo "[auto_eval] $variant finished at $final, evaluating as $label"
                bash "$EVAL_SCRIPT" "$final" "$label" 100 72 "4,5,6,7" \
                    > "$PROJECT_ROOT/logs_repro/parallel4/eval_${label}.log" 2>&1 \
                    || echo "[auto_eval] WARN: eval of $label exited non-zero"
                DONE[$variant]=1
                done_count=$((done_count + 1))
                break
            fi
        done
    done
    [ "$done_count" -ge "$total" ] && break
    sleep 300  # poll every 5 min
done

echo "[auto_eval] all 4 evals done. Summarizing..."
python3 - <<'PYEOF'
import json
import os
from pathlib import Path

out_root = Path(os.environ["EVAL_OUTPUT_ROOT"])
labels = ["seed43", "seed44", "edgeonly", "attnonly"]
print(f"\n{'Label':<14} {'Mean':>8} {'Median':>8} {'<0.05':>7} {'<0.10':>7} {'<0.20':>7}")
print("-" * 64)
for lab in labels:
    f = out_root / lab / "summary_merged.json"
    if not f.exists():
        print(f"{lab:<14}  <missing>")
        continue
    s = json.load(open(f))
    print(f"{lab:<14} "
          f"{s['mean']:>8.4f} "
          f"{s['median']:>8.4f} "
          f"{s.get('lt_0.05', 0):>7.3f} "
          f"{s.get('lt_0.10', 0):>7.3f} "
          f"{s.get('lt_0.20', 0):>7.3f}")
PYEOF
echo "[auto_eval] done."
