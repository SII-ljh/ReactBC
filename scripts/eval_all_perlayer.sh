#!/bin/bash
# eval_all_perlayer.sh
# ============================================================
# 一键评估 4 个 ReactBC per-layer attention 消融实验 ckpt（ep=199），
# 并打印 canonical vs per-layer 的对比表。
#
# 用法：
#   bash eval_all_perlayer.sh                # GPUs 0,1,2,3
#   bash eval_all_perlayer.sh 0,1,2,3
#   bash eval_all_perlayer.sh 4,5,6,7
#
# 流程：
#   1. 自动找每个 perlayer variant 的 ep=199 ckpt
#   2. 顺序对每个 ckpt 跑 4 卡 sharded ODE eval (NFE=100, bz=72, seed=42)
#      —— 这是 canonical eval 协议，可直接和 canonical 数字对比
#   3. 打印对比表：
#      vanilla / canonical Full×3seed / canonical EdgeOnly / canonical AttnOnly
#      vs per-layer Full×2seed / per-layer EdgeOnly / per-layer AttnOnly
#   4. 重点：AttnOnly 是否回到 ≤ vanilla（0.180）？
#
# 总耗时：约 40 min (4 × ~10 min sharded eval)
# 输出：eval_output/perlayer_{seed43,seed44,edgeonly,attnonly}/summary_merged.json
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_BASE="$PROJECT_ROOT/checkpoint/RPSB-FT-Schedule"
EVAL_SH="$PROJECT_ROOT/scripts/eval_ckpt_4gpu.sh"
export EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-$PROJECT_ROOT/eval_output}"

GPUS="${1:-0,1,2,3}"

# variant_pattern : output_label
SPECS=(
    "bc-full-perlayer-s43:perlayer_seed43"
    "bc-full-perlayer-s44:perlayer_seed44"
    "bc-edgeonly-perlayer-s42:perlayer_edgeonly"
    "bc-attnonly-perlayer-s42:perlayer_attnonly"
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
echo "  Evaluate 4 per-layer ckpts (epoch=199)"
echo "  GPUs = $GPUS    protocol: NFE=100, bz=72, seed=42"
echo "=========================================================="
echo

# 预检：4 个 ckpt 都要在
declare -A CKPT_FOR
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat label <<< "$spec"
    ckpt="$(find_final_ckpt "$pat" || true)"
    if [ -z "$ckpt" ]; then
        echo "ERROR: 找不到 $pat 的 epoch=199 ckpt" >&2
        echo "       预期: $CKPT_BASE/leftnet-${pat}-<uuid>/sb-epoch=199-*.ckpt" >&2
        exit 2
    fi
    CKPT_FOR[$spec]="$ckpt"
    printf "  %-22s  %s\n" "$label" "$(basename "$(dirname "$ckpt")")/$(basename "$ckpt")"
done
echo

# 顺序评估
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
echo "  4 个 per-layer 评估完成 (耗时 ${TOTAL_MIN} min)"
echo "=========================================================="
echo

# 最终对比表：canonical baselines + per-layer 新结果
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
    v = s.get(key_a)
    if v is None and key_b:
        v = s.get(key_b)
    if v is None:
        return "  -    "
    return f"{v*100:6.2f}%"

rows = [
    # canonical baselines（已存在的结果）
    ("[BL]  vanilla (no BC)",                eo/"Repro_vanilla"/"summary.json"),
    ("[CA]  Full canonical s42",             eo/"ReactBC_Original_8gpu"/"summary_merged.json"),
    ("[CA]  Full canonical s43",             eo/"seed43"/"summary_merged.json"),
    ("[CA]  Full canonical s44",             eo/"seed44"/"summary_merged.json"),
    ("[CA]  EdgeOnly canonical",             eo/"edgeonly"/"summary_merged.json"),
    ("[CA]  AttnOnly canonical",             eo/"attnonly"/"summary_merged.json"),
    # 新的 per-layer 结果
    ("[PL]  Full per-layer s43",             eo/"perlayer_seed43"/"summary_merged.json"),
    ("[PL]  Full per-layer s44",             eo/"perlayer_seed44"/"summary_merged.json"),
    ("[PL]  EdgeOnly per-layer",             eo/"perlayer_edgeonly"/"summary_merged.json"),
    ("[PL]  AttnOnly per-layer",             eo/"perlayer_attnonly"/"summary_merged.json"),
]

print(f"{'Model':<36} {'Mean':>8} {'Median':>8} {'<0.05':>8} {'<0.10':>8} {'<0.20':>8} {'<0.30':>8}")
print("-" * 90)
for name, p in rows:
    s = load(p)
    if s is None:
        print(f"{name:<36}  <missing: {p.name}>")
        continue
    mean = s['mean']
    med = s.get('median', float('nan'))
    print(f"{name:<36} {mean:>8.4f} {med:>8.4f} "
          f"{fmt_pct(s, 'lt_0.05')} "
          f"{fmt_pct(s, 'lt_0.10', 'lt_0.1')} "
          f"{fmt_pct(s, 'lt_0.20', 'lt_0.2')} "
          f"{fmt_pct(s, 'lt_0.30', 'lt_0.3')}")

print()
print("==========================================================")
print("  关键对比：per-layer vs canonical 同 variant")
print("==========================================================")
def diff_row(label, canonical_path, perlayer_path):
    c = load(canonical_path)
    p = load(perlayer_path)
    if c is None or p is None:
        return
    delta = p['mean'] - c['mean']
    sign = "+" if delta > 0 else ""
    pct = (delta / c['mean']) * 100
    arrow = "↓ better" if delta < 0 else "↑ worse"
    print(f"  {label:<22}  canonical {c['mean']:.4f}  ->  per-layer {p['mean']:.4f}   "
          f"Δ={sign}{delta:+.4f} ({sign}{pct:+.1f}%)   {arrow}")

diff_row("Full s43",  eo/"seed43"/"summary_merged.json",   eo/"perlayer_seed43"/"summary_merged.json")
diff_row("Full s44",  eo/"seed44"/"summary_merged.json",   eo/"perlayer_seed44"/"summary_merged.json")
diff_row("EdgeOnly",  eo/"edgeonly"/"summary_merged.json", eo/"perlayer_edgeonly"/"summary_merged.json")
diff_row("AttnOnly",  eo/"attnonly"/"summary_merged.json", eo/"perlayer_attnonly"/"summary_merged.json")

print()
print("==========================================================")
print("  关键问题：per-layer AttnOnly 是否回到 ≤ vanilla (0.180)？")
print("==========================================================")
vanilla = load(eo/"Repro_vanilla"/"summary.json")
attn_c = load(eo/"attnonly"/"summary_merged.json")
attn_p = load(eo/"perlayer_attnonly"/"summary_merged.json")
if vanilla and attn_p:
    v = vanilla['mean']
    print(f"  vanilla (no BC)         : {v:.4f}")
    if attn_c is not None:
        print(f"  AttnOnly canonical      : {attn_c['mean']:.4f}  ({'比 vanilla 差' if attn_c['mean']>v else '比 vanilla 好'})")
    print(f"  AttnOnly per-layer (新) : {attn_p['mean']:.4f}  "
          f"({'✓ 修好了，比 vanilla 好' if attn_p['mean']<v else '✗ 仍比 vanilla 差，需进一步调整'})")
    delta_vs_vanilla = attn_p['mean'] - v
    print(f"    Δ vs vanilla = {delta_vs_vanilla:+.4f} ({delta_vs_vanilla/v*100:+.1f}%)")

print()
print("==========================================================")
print("  Multi-seed: per-layer Full")
print("==========================================================")
seed_means = []
for p in [eo/"perlayer_seed43"/"summary_merged.json",
          eo/"perlayer_seed44"/"summary_merged.json"]:
    s = load(p)
    if s is not None:
        seed_means.append(s['mean'])
if len(seed_means) >= 2:
    arr = np.array(seed_means)
    std = arr.std(ddof=1)
    print(f"  individual means : {[f'{m:.4f}' for m in seed_means]}")
    print(f"  Mean ± Std       : {arr.mean():.4f} ± {std:.4f}")
    # Compare to canonical full multi-seed
    canon_means = []
    for p in [eo/"ReactBC_Original_8gpu"/"summary_merged.json",
              eo/"seed43"/"summary_merged.json",
              eo/"seed44"/"summary_merged.json"]:
        s = load(p)
        if s is not None:
            canon_means.append(s['mean'])
    if len(canon_means) >= 2:
        ca = np.array(canon_means)
        print(f"  canonical Full mean: {ca.mean():.4f} ± {ca.std(ddof=1):.4f}  ({len(canon_means)} seeds)")
        delta = arr.mean() - ca.mean()
        sign = "↓ better" if delta < 0 else "↑ worse"
        print(f"  Δ per-layer - canonical = {delta:+.4f}   {sign}")
PYEOF

echo
echo "完整 summary JSON 在 eval_output/perlayer_{seed43,seed44,edgeonly,attnonly}/summary_merged.json"
