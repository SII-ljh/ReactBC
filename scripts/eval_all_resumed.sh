#!/bin/bash
# eval_all_resumed.sh
# ============================================================
# 一键评估 4 个 ReactBC 续训 ckpt + 打印汇总对比表。
#
# 用法：
#   bash eval_all_resumed.sh                # GPUs 0,1,2,3
#   bash eval_all_resumed.sh 0,1,2,3        # 显式
#   bash eval_all_resumed.sh 4,5,6,7        # 旧机器
#
# 流程：
#   1. 自动找每个 variant 的 epoch=199 ckpt
#   2. 顺序对每个 ckpt 跑 4 卡 sharded ODE eval（每个 ~3 min）
#   3. 打印最终对比表：
#      - vanilla (原 seed=42)
#      - ReactBC original (原 seed=42)
#      - ReactBC seed=43 (新)
#      - ReactBC seed=44 (新)
#      - ReactBC EdgeOnly (新)
#      - ReactBC AttnOnly (新)
#   4. 打印多 seed Mean ± Std
#
# 总耗时：约 12-15 分钟（4 × 3 min sharded eval）
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_BASE="$PROJECT_ROOT/checkpoint/RPSB-FT-Schedule"
EVAL_SH="$PROJECT_ROOT/scripts/eval_ckpt_4gpu.sh"
export EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-$PROJECT_ROOT/eval_output}"

GPUS="${1:-0,1,2,3}"

# variant_pattern : output_label
SPECS=(
    "bc-full-s43:seed43"
    "bc-full-s44:seed44"
    "bc-edgeonly-s42:edgeonly"
    "bc-attnonly-s42:attnonly"
)

# 找指定 variant 的 epoch=199 ckpt（可能有多个 run dir，取第一个匹配）
find_final_ckpt() {
    local pat="$1"
    for d in "$CKPT_BASE"/leftnet-"$pat"-*; do
        [ -d "$d" ] || continue
        for f in "$d"/sb-epoch=199-*.ckpt; do
            [ -f "$f" ] || continue
            echo "$f"
            return 0
        done
    done
    return 1
}

echo "=========================================================="
echo "  Evaluate 4 resumed ckpts (epoch=199)"
echo "  GPUs = $GPUS"
echo "=========================================================="
echo

# 预检：4 个 ckpt 都要在
declare -A CKPT_FOR
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat label <<< "$spec"
    ckpt="$(find_final_ckpt "$pat" || true)"
    if [ -z "$ckpt" ]; then
        echo "ERROR: 找不到 $pat 的 epoch=199 ckpt" >&2
        echo "       预期路径: $CKPT_BASE/leftnet-${pat}-<uuid>/sb-epoch=199-*.ckpt" >&2
        exit 2
    fi
    CKPT_FOR[$spec]="$ckpt"
    printf "  %-10s  %s\n" "$label" "$(basename "$(dirname "$ckpt")")/$(basename "$ckpt")"
done
echo

# 顺序评估每个 ckpt（每个使用全部 4 卡 sharded，~3 min）
TOTAL_START=$(date +%s)
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat label <<< "$spec"
    ckpt="${CKPT_FOR[$spec]}"
    echo "=========================================================="
    echo "  [$(date +%H:%M:%S)] Evaluating $label  (GPUs $GPUS)"
    echo "=========================================================="
    bash "$EVAL_SH" "$ckpt" "$label" 100 72 "$GPUS"
    echo
done

TOTAL_END=$(date +%s)
TOTAL_MIN=$(( (TOTAL_END - TOTAL_START) / 60 ))
echo "=========================================================="
echo "  4 个评估完成 (耗时 ${TOTAL_MIN} min)"
echo "=========================================================="
echo

# 最终对比表
python3 - <<'PYEOF'
import json
import os
from pathlib import Path
import numpy as np

eo = Path(os.environ["EVAL_OUTPUT_ROOT"])

def load(p):
    if not p.exists():
        return None
    return json.load(open(p))

def fmt_pct(s, key_a, key_b=None):
    """支持 'lt_0.10' 和 'lt_0.1' 两种 key"""
    v = s.get(key_a)
    if v is None and key_b:
        v = s.get(key_b)
    if v is None:
        return "  -    "
    return f"{v*100:6.2f}%"

rows = [
    ("vanilla baseline",            eo/"Repro_vanilla"/"summary.json"),
    ("ReactBC seed=42 (original)",  eo/"ReactBC_Original_8gpu"/"summary_merged.json"),
    ("ReactBC seed=43 (new)",       eo/"seed43"/"summary_merged.json"),
    ("ReactBC seed=44 (new)",       eo/"seed44"/"summary_merged.json"),
    ("ReactBC EdgeOnly (s42)",      eo/"edgeonly"/"summary_merged.json"),
    ("ReactBC AttnOnly (s42)",      eo/"attnonly"/"summary_merged.json"),
]

print(f"{'Model':<30} {'Mean':>8} {'Median':>8} {'<0.05':>8} {'<0.10':>8} {'<0.20':>8} {'<0.30':>8}")
print("-" * 84)
for name, p in rows:
    s = load(p)
    if s is None:
        print(f"{name:<30}  <missing: {p}>")
        continue
    mean = s['mean']
    med = s.get('median', float('nan'))
    print(f"{name:<30} {mean:>8.4f} {med:>8.4f} "
          f"{fmt_pct(s, 'lt_0.05')} "
          f"{fmt_pct(s, 'lt_0.10', 'lt_0.1')} "
          f"{fmt_pct(s, 'lt_0.20', 'lt_0.2')} "
          f"{fmt_pct(s, 'lt_0.30', 'lt_0.3')}")

# Multi-seed stats: ReactBC full at seeds 42, 43, 44
print()
seed_means = []
seed_labels = []
for lab, p in [
    ("s42", eo/"ReactBC_Original_8gpu"/"summary_merged.json"),
    ("s43", eo/"seed43"/"summary_merged.json"),
    ("s44", eo/"seed44"/"summary_merged.json"),
]:
    s = load(p)
    if s is not None:
        seed_means.append(s['mean'])
        seed_labels.append(lab)

if len(seed_means) >= 2:
    arr = np.array(seed_means)
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    print(f"Multi-seed ReactBC full ({', '.join(seed_labels)}):")
    print(f"  individual means : {[f'{m:.4f}' for m in seed_means]}")
    print(f"  Mean ± Std       : {arr.mean():.4f} ± {std:.4f}")
    print(f"  Range            : [{arr.min():.4f}, {arr.max():.4f}]")

    vanilla = load(eo/"Repro_vanilla"/"summary.json")
    if vanilla:
        delta_pct = (vanilla['mean'] - arr.mean()) / vanilla['mean'] * 100
        print(f"  vs vanilla 0.1800: Δ = -{delta_pct:.1f}%  (multi-seed mean)")

# Ablation summary
print()
ablation = {}
for lab, p in [
    ("vanilla",  eo/"Repro_vanilla"/"summary.json"),
    ("EdgeOnly", eo/"edgeonly"/"summary_merged.json"),
    ("AttnOnly", eo/"attnonly"/"summary_merged.json"),
    ("Full",     eo/"ReactBC_Original_8gpu"/"summary_merged.json"),
]:
    s = load(p)
    if s is not None:
        ablation[lab] = s['mean']

if len(ablation) >= 3:
    print("Architecture ablation (Mean RMSD, lower = better):")
    for lab in ["vanilla", "EdgeOnly", "AttnOnly", "Full"]:
        if lab in ablation:
            v = ablation[lab]
            if "vanilla" in ablation:
                d = ablation["vanilla"] - v
                sign = "+" if d > 0 else ""
                print(f"  {lab:<10} {v:.4f}  (Δ vs vanilla = {sign}{d:.4f})")
            else:
                print(f"  {lab:<10} {v:.4f}")
PYEOF

echo
echo "完整 summary JSON 在 eval_output/{seed43,seed44,edgeonly,attnonly}/summary_merged.json"
