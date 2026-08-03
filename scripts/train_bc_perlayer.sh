#!/bin/bash
# train_bc_perlayer.sh
# ============================================================
# 训练 4 个 ReactBC 实验（per-layer attention bias 消融），
# 自动检测并续训：
#   - 每次启动前对每个 variant 查 checkpoint/RPSB-FT-Schedule/
#     leftnet-bc-<tag>-s<seed>-*/sb-epoch=*.ckpt 里 epoch 最大的
#   - 找到 → 设 RESUME_CKPT，trainer 沿用原 run dir 继续训
#   - 没找到 → 从头训（新建 run dir）
#
# 设计目标：脚本幂等。第一次 `bash train_bc_perlayer.sh` 是从头训；
# 被任何中断打断后再跑同一条命令，自动从最近的 ckpt 续上。
#
# 用法：
#   bash train_bc_perlayer.sh                  # GPUs 0,1,2,3 (默认)
#   bash train_bc_perlayer.sh 4,5,6,7
#
# 行为：
#   - 4 个 single-GPU job 并行启动（每卡一个 variant）
#   - 每 60 秒打印一次 (epoch / loss / GPU 显存) 表格
#   - Ctrl-C 杀掉所有 4 个 job 并退出
#   - 4 个 job 都跑完后自动总结并退出
#
# 后台跑法（强烈推荐，断 SSH 不影响）：
#   tmux new -s rb_pl 'bash train_bc_perlayer.sh'   # Ctrl-B D 脱离
#   nohup bash train_bc_perlayer.sh > perlayer_overall.log 2>&1 &
#
# 输出位置：
#   $PROJECT_ROOT/logs_repro/perlayer/{full_s43,full_s44,edgeonly,attnonly}.log
#   ckpt: checkpoint/RPSB-FT-Schedule/leftnet-bc-{variant}-perlayer-s{seed}-<uuid>/
#
# config 关键参数：
#   BZ=128 ACCUM=1 (ebs=128)  MAX_NUM=24000  epochs=200
# ============================================================
set -uo pipefail   # 注意：去掉 -e，避免轮询块里 grep 无匹配时全脚本崩

# === 新机器路径不同的话改这一行 ===
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

CKPT_BASE="$PROJECT_ROOT/checkpoint/RPSB-FT-Schedule"
LOG_DIR="$PROJECT_ROOT/logs_repro/perlayer"
TRAIN_SH="$PROJECT_ROOT/scripts/train_bc_canonical.sh"

GPUS="${1:-0,1,2,3}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
if [ "${#GPU_ARR[@]}" -ne 4 ]; then
    echo "ERROR: 需要 4 个 GPU id，实际给了 ${#GPU_ARR[@]} 个 ($GPUS)" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"

# 格式: "seed:bc_variant_tag:use_bc_edge:use_bc_attn:log-name"
# bc_variant_tag 拼成 run name: leftnet-bc-<tag>-s<seed>-<uuid>
SPECS=(
    "43:full-perlayer:1:1:full_s43"
    "44:full-perlayer:1:1:full_s44"
    "42:edgeonly-perlayer:1:0:edgeonly"
    "42:attnonly-perlayer:0:1:attnonly"
)

# 在指定 (bcv, seed) 的所有 run dir 里找 epoch 最大的 ckpt
# 用法：find_latest_ckpt <bcv> <seed>
find_latest_ckpt() {
    local bcv="$1" seed="$2"
    local pat="bc-${bcv}-s${seed}"
    local best="" best_ep=-1
    for d in "$CKPT_BASE"/leftnet-"$pat"-*; do
        [ -d "$d" ] || continue
        for f in "$d"/sb-epoch=*.ckpt; do
            [ -f "$f" ] || continue
            local ep
            ep="$(basename "$f" | sed -E 's/sb-epoch=0*([0-9]+)-.*/\1/')"
            [ -z "$ep" ] && continue
            if [ "$ep" -gt "$best_ep" ]; then
                best="$f"; best_ep="$ep"
            fi
        done
    done
    echo "$best"
}

echo "=========================================================="
echo "  Train ReactBC per-layer × 4   GPUs=$GPUS"
echo "  config: BZ=128 ACCUM=1 (ebs=128)  MAX_NUM=24000  epochs=200"
echo "  自动续训：检测最新 ckpt，存在则 resume，否则从头"
echo "=========================================================="
echo

# 预检：扫描每个 variant 的最新 ckpt，打印 resume/fresh
declare -A CKPT_FOR
for spec in "${SPECS[@]}"; do
    IFS=':' read -r seed bcv use_edge use_attn lname <<< "$spec"
    ckpt="$(find_latest_ckpt "$bcv" "$seed")"
    CKPT_FOR[$spec]="$ckpt"
    if [ -n "$ckpt" ]; then
        ep="$(basename "$ckpt" | sed -E 's/sb-epoch=0*([0-9]+)-.*/\1/')"
        rundir="$(basename "$(dirname "$ckpt")")"
        printf "  %-10s  seed=%-2s  RESUME ep=%-3s  %s\n" "$lname" "$seed" "$ep" "$rundir"
    else
        printf "  %-10s  seed=%-2s  FRESH         (无 ckpt，从头训)\n" "$lname" "$seed"
    fi
done
echo

# 确认 train 脚本存在
if [ ! -f "$TRAIN_SH" ]; then
    echo "ERROR: 找不到 train 脚本: $TRAIN_SH" >&2
    exit 2
fi

# Ctrl-C / TERM 时杀掉所有子进程
PIDS=()
cleanup() {
    echo
    echo ">>> 接收到中断，杀掉所有训练进程..."
    for pid in "${PIDS[@]:-}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
    pkill -P $$ 2>/dev/null || true
    sleep 2
    echo ">>> 已退出。"
    exit 130
}
trap cleanup INT TERM

# 启动 4 个并行训练
i=0
for spec in "${SPECS[@]}"; do
    IFS=':' read -r seed bcv use_edge use_attn lname <<< "$spec"
    gpu="${GPU_ARR[$i]}"
    log="$LOG_DIR/${lname}.log"
    ckpt="${CKPT_FOR[$spec]}"

    # 续训日志另存为 .log.resumeN，避免冲掉历史
    if [ -n "$ckpt" ] && [ -f "$log" ]; then
        n=1
        while [ -f "${log}.resume${n}" ]; do n=$((n + 1)); done
        mv "$log" "${log}.resume${n}"
    fi

    if [ -n "$ckpt" ]; then
        echo "  续训 $lname  on GPU $gpu  from $(basename "$ckpt")  ->  $log"
    else
        echo "  从头 $lname  on GPU $gpu  ->  $log"
    fi

    CUDA_VISIBLE_DEVICES="$gpu" \
        SEED="$seed" BC_VARIANT="$bcv" \
        USE_BC_EDGE="$use_edge" USE_BC_ATTN="$use_attn" \
        BZ=128 ACCUM=1 MAX_NUM=24000 \
        RESUME_CKPT="$ckpt" \
        bash "$TRAIN_SH" > "$log" 2>&1 &
    PIDS+=($!)
    i=$((i + 1))
    sleep 2
done

echo
echo "已启动 4 个 job (PIDs: ${PIDS[*]})"
echo "按 Ctrl-C 停止所有训练。下面每 60s 打印一次状态："
echo

START=$(date +%s)
ITER=0
while :; do
    sleep 60
    ITER=$((ITER + 1))

    alive=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then alive=$((alive + 1)); fi
    done

    NOW=$(date +%s)
    ELAPSED_MIN=$(( (NOW - START) / 60 ))
    echo "──────────────────────────────────────────────────────────"
    echo "  $(date +%H:%M:%S)   elapsed ${ELAPSED_MIN}min   alive ${alive}/4"
    echo "──────────────────────────────────────────────────────────"

    printf "  %-10s  %-14s  %s\n" "job" "epoch" "loss"
    for spec in "${SPECS[@]}"; do
        IFS=':' read -r seed bcv use_edge use_attn lname <<< "$spec"
        log="$LOG_DIR/${lname}.log"
        # 全部 grep 都 || true，防止无匹配触发非零退出
        line="$(tail -c 6000 "$log" 2>/dev/null | tr '\r' '\n' | grep -oE 'Epoch [0-9]+:[^\"]*loss=[0-9.]+' | tail -1 || true)"
        ep="$(echo "$line" | grep -oE 'Epoch [0-9]+' | head -1 || true)"
        loss="$(echo "$line" | grep -oE 'loss=[0-9.]+' | head -1 || true)"
        printf "  %-10s  %-14s  %s\n" "$lname" "${ep:-?}" "${loss:-?}"
    done

    echo "  GPU memory / util:"
    for gpu in "${GPU_ARR[@]}"; do
        line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu" 2>/dev/null || true)"
        echo "    gpu$line"
    done
    echo

    if [ "$alive" -eq 0 ]; then
        break
    fi
done

echo "=========================================================="
echo "  4 个训练全部结束"
echo "=========================================================="
echo
echo "最新 ckpt（按 variant 找最大 epoch 的）："
for spec in "${SPECS[@]}"; do
    IFS=':' read -r seed bcv use_edge use_attn lname <<< "$spec"
    ckpt="$(find_latest_ckpt "$bcv" "$seed")"
    if [ -n "$ckpt" ]; then
        ep="$(basename "$ckpt" | sed -E 's/sb-epoch=0*([0-9]+)-.*/\1/')"
        printf "  %-10s  ep=%-3s  %s\n" "$lname" "$ep" "$ckpt"
    else
        printf "  %-10s  (未找到 ckpt)\n" "$lname"
    fi
done
echo
echo "接下来：对每个 ep=199 的 ckpt 跑 eval：bash eval_ckpt_4gpu.sh <ckpt> <label>"
echo "如果某个 variant 已经 ep=199，再跑本脚本它会立刻跳出（max_epochs 已达）。"
