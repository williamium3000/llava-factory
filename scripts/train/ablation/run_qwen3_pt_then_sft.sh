#!/bin/bash
# New plan: finish ALL qwen3 pretrains first, THEN run ALL qwen3 finetunes.
#
# Conditions: count_ablated, count_samp_fullabl, full_ablated
#   - count_ablated      pretrain: already done (saved)
#   - count_samp_fullabl pretrain: running now -> wait for it (PID arg)
#   - full_ablated       pretrain: run in phase 1
# Then phase 2 runs all three finetunes sequentially.
#
# Usage: run_qwen3_pt_then_sft.sh <wait_pid_of_running_count_samp_fullabl_pretrain>
cd /mnt/bn/tns-algo-video-public-my2/yijiangli/project/llava-factory || exit 1

WAIT_PID="${1:-}"

LLM=Qwen/Qwen3-8B
CONV=qwen2_instruct
VT=openai/clip-vit-large-patch14-336
CN=mlp2x_gelu
PT_IMG=data/llava/pretrain/LLaVA-CC3M-Pretrain-595K
FT_IMG=data/llava/sft
ML=2048
PTDIR=data/llava/mydata/ans/llava_pretrain
FTDIR=data/llava/mydata/ans/llava_finetune

run_pt(){ # <version> <pretrain_json>
    local v=$1 j=$2 ts log
    ts=$(date +%Y%m%d_%H%M%S); log=logs/qwen3_${v}_pretrain_${ts}.log
    echo "$log" > logs/.latest_train_log
    echo "[plan] $(date) >>> PRETRAIN $v  (log: $log)"
    bash scripts/train/pretrain.sh "$PTDIR/$j" "$PT_IMG" "$LLM" "$VT" "" "$CN" "$v" common "$ML" > "$log" 2>&1
    echo "[plan] $(date) <<< PRETRAIN $v done (exit $?)"
}
run_ft(){ # <version> <finetune_json>
    local v=$1 j=$2 ts log
    ts=$(date +%Y%m%d_%H%M%S); log=logs/qwen3_${v}_finetune_${ts}.log
    echo "$log" > logs/.latest_train_log
    echo "[plan] $(date) >>> FINETUNE $v  (log: $log)"
    bash scripts/train/finetune.sh "$FTDIR/$j" "$FT_IMG" "$LLM" "$VT" "" "$CN" "$CONV" "$v" common "$ML" > "$log" 2>&1
    echo "[plan] $(date) <<< FINETUNE $v done (exit $?)"
}

# ---- Phase 0: wait for the already-running count_samp_fullabl pretrain ----
if [ -n "$WAIT_PID" ]; then
    echo "[plan] $(date) waiting for running pretrain PID $WAIT_PID ..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
    echo "[plan] $(date) running pretrain finished."
    sleep 20
fi

# ---- Phase 1: remaining pretrains ----
run_pt full_ablated chat_full_ablated.json
sleep 20

# ---- Phase 2: all finetunes (every pretrain is now complete) ----
run_ft count_ablated      mix665k_count_ablated.json
sleep 20
run_ft count_samp_fullabl mix665k_count_samp_fullabl.json
sleep 20
run_ft full_ablated       mix665k_full_ablated.json

echo "[plan] $(date) ALL DONE"
