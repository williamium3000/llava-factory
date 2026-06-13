#!/bin/bash
# Wait for a given PID to exit, then run a queue of ablation run-scripts sequentially.
# Each run-script occupies all 8 GPUs, so they must run one at a time.
#
# Usage: _chain_after.sh <wait_pid> <script1.sh> [script2.sh ...]
#
# Intended to be launched detached:
#   nohup bash scripts/train/ablation/_chain_after.sh 100082 \
#       scripts/train/ablation/qwen3_count_samp_fullabl.sh \
#       scripts/train/ablation/qwen3_full_ablated.sh \
#       > logs/chain_<ts>.log 2>&1 &
cd /mnt/bn/tns-algo-video-public-my2/yijiangli/project/llava-factory || exit 1

WAIT_PID="$1"; shift
if [ -n "$WAIT_PID" ]; then
    echo "[chain] $(date) waiting for PID $WAIT_PID to finish..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
    echo "[chain] $(date) PID $WAIT_PID gone."
    sleep 15   # grace for the previous job to release GPUs
fi

for s in "$@"; do
    if [ ! -f "$s" ]; then
        echo "[chain] $(date) SKIP missing script: $s"
        continue
    fi
    name=$(basename "$s" .sh)
    TS=$(date +%Y%m%d_%H%M%S)
    LOG="logs/${name}_${TS}.log"
    echo "$LOG" > logs/.latest_train_log
    echo "[chain] $(date) >>> launching $s  (log: $LOG)"
    bash "$s" > "$LOG" 2>&1
    rc=$?
    echo "[chain] $(date) <<< finished $s  (exit $rc)"
done
echo "[chain] $(date) all queued jobs done."
