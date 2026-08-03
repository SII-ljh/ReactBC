#!/bin/bash
# resume_bc_canonical.sh
# ============================================================
# 续训 4 个 ReactBC 实验（前台运行，每分钟打印一次进度）。
#
# 用法：
#   bash resume_bc_canonical.sh                  # GPUs 0,1,2,3 (默认)
#   bash resume_bc_canonical.sh 0,1,2,3          # 显式
#   bash resume_bc_canonical.sh 4,5,6,7          # 在旧机器上
#
# 行为：
#   - 启动后立刻列出所有 4 个 variant 续训自哪个 epoch
#   - 4 个 single-GPU job 并行启动（每卡一个 variant）
#   - 每 60 秒打印一次 (epoch / loss / GPU 显存) 表格
#   - Ctrl-C 杀掉所有 4 个 job 并退出
#   - 4 个 job 都跑完后自动总结并退出
#
# 如果需要断开 SSH 后继续跑，请用 tmux 或 nohup 包裹：
#   tmux new -s rb 'bash resume_bc_canonical.sh'      # Ctrl-B D 脱离
#   nohup bash resume_bc_canonical.sh > resume_overall.log 2>&1 &
#   tail -f resume_overall.log
#
# 输出位置：
#   $PROJECT_ROOT/logs_repro/resume/{full_s43,full_s44,edgeonly,attnonly}.log
#   ckpt 继续落回原 run 目录（自动检测，无需配置）。
# ============================================================
set -euo pipefail

# === 新机器路径不同的话改这一行 ===
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

CKPT_BASE="$PROJECT_ROOT/checkpoint/RPSB-FT-Schedule"
LOG_DIR="$PROJECT_ROOT/logs_repro/resume"
TRAIN_SH="$PROJECT_ROOT/scripts/train_bc_canonical.sh"

GPUS="${1:-0,1,2,3}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
if [ "${#GPU_ARR[@]}" -ne 4 ]; then
    echo "ERROR: 需要 4 个 GPU id，实际给了 ${#GPU_ARR[@]} 个 ($GPUS)" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"

# 格式: "variant-pattern:seed:bc_variant_tag:use_bc_edge:use_bc_attn:log-name"
SPECS=(
    "bc-full-s43:43:full:1:1:full_s43"
    "bc-full-s44:44:full:1:1:full_s44"
    "bc-edgeonly-s42:42:edgeonly:1:0:edgeonly"
    "bc-attnonly-s42:42:attnonly:0:1:attnonly"
)

# 在指定 variant 的所有 run 目录里找 epoch 最大的 ckpt
find_latest_ckpt() {
    local pat="$1"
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
echo "  Resume ReactBC × 4   GPUs=$GPUS"
echo "=========================================================="
echo

# 预检：确保 4 个 ckpt 都在
declare -A CKPT_FOR
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat seed bcv use_edge use_attn lname <<< "$spec"
    ckpt="$(find_latest_ckpt "$pat")"
    if [ -z "$ckpt" ]; then
        echo "ERROR: 找不到 variant '$pat' 的 ckpt" >&2
        echo "       预期目录：$CKPT_BASE/leftnet-${pat}-<uuid>/sb-epoch=NNN-step=*.ckpt" >&2
        exit 2
    fi
    CKPT_FOR[$spec]="$ckpt"
    ep="$(basename "$ckpt" | sed -E 's/sb-epoch=0*([0-9]+)-.*/\1/')"
    printf "  %-10s  resume from epoch=%-3s  %s\n" "$lname" "$ep" "$(basename "$(dirname "$ckpt")")"
done
echo

# Ctrl-C / 退出时杀掉所有子进程
PIDS=()
cleanup() {
    echo
    echo ">>> 接收到中断，杀掉所有训练进程..."
    for pid in "${PIDS[@]:-}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
    pkill -P $$ 2>/dev/null || true
    # 等子进程清理完
    sleep 2
    echo ">>> 已退出。"
    exit 130
}
trap cleanup INT TERM

# 启动 4 个并行训练（前台脚本的后台子进程）
i=0
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat seed bcv use_edge use_attn lname <<< "$spec"
    gpu="${GPU_ARR[$i]}"
    ckpt="${CKPT_FOR[$spec]}"
    log="$LOG_DIR/${lname}.log"
    echo "  启动 $lname  on GPU $gpu  ->  $log"
    CUDA_VISIBLE_DEVICES="$gpu" \
        SEED="$seed" BC_VARIANT="$bcv" \
        USE_BC_EDGE="$use_edge" USE_BC_ATTN="$use_attn" \
        BZ=256 ACCUM=2 MAX_NUM=40000 \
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

    # 检查存活的 job
    alive=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then alive=$((alive + 1)); fi
    done

    NOW=$(date +%s)
    ELAPSED_MIN=$(( (NOW - START) / 60 ))
    echo "──────────────────────────────────────────────────────────"
    echo "  $(date +%H:%M:%S)   elapsed ${ELAPSED_MIN}min   alive ${alive}/4"
    echo "──────────────────────────────────────────────────────────"

    # 每个 job 的最新 epoch / loss
    printf "  %-10s  %-14s  %s\n" "job" "epoch" "loss"
    for spec in "${SPECS[@]}"; do
        IFS=':' read -r pat seed bcv use_edge use_attn lname <<< "$spec"
        log="$LOG_DIR/${lname}.log"
        # 抓最近的进度行
        line="$(tail -c 6000 "$log" 2>/dev/null | tr '\r' '\n' | grep -oE 'Epoch [0-9]+:[^"]*loss=[0-9.]+' | tail -1 || true)"
        ep="$(echo "$line" | grep -oE 'Epoch [0-9]+' | head -1)"
        loss="$(echo "$line" | grep -oE 'loss=[0-9.]+' | head -1)"
        printf "  %-10s  %-14s  %s\n" "$lname" "${ep:-?}" "${loss:-?}"
    done

    # GPU 状态（仅指定的 4 卡）
    echo "  GPU memory / util:"
    for gpu in "${GPU_ARR[@]}"; do
        line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu" 2>/dev/null)"
        echo "    gpu$line"
    done
    echo

    # 全部结束就退出
    if [ "$alive" -eq 0 ]; then
        break
    fi
done

echo "=========================================================="
echo "  4 个训练全部结束"
echo "=========================================================="
echo
echo "最新 ckpt："
for spec in "${SPECS[@]}"; do
    IFS=':' read -r pat seed bcv use_edge use_attn lname <<< "$spec"
    ckpt="$(find_latest_ckpt "$pat")"
    ep="$(basename "$ckpt" | sed -E 's/sb-epoch=0*([0-9]+)-.*/\1/')"
    printf "  %-10s  ep=%-3s  %s\n" "$lname" "$ep" "$ckpt"
done
echo
echo "接下来：对每个 ep=199 的 ckpt 跑 eval：bash eval_ckpt_4gpu.sh <ckpt> <label>"
