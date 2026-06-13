#!/bin/bash
# All qwen3 pretrains first, then all qwen3 finetunes.
# SKIPS any stage already completed (possibly by another concurrently-running job):
#   a stage is "done" when its output dir has trainer_state.json AND a saved
#   language_model/ (written only at final save, not for mid-run checkpoints).
#
# Usage: run_qwen3_pt_then_sft_v2.sh [<wait_pid_of_running_pretrain>]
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
PREFIX=work_dirs/llava-Qwen3-8B-clip-vit-large-patch14-336

is_done(){ # <output_dir>  -> 0 if a completed run exists
    # root-level trainer_state.json is written ONLY at final save (clean completion),
    # for BOTH pretrain (saves language_model/ + connector/) and finetune (saves
    # model-*.safetensors at root). Mid-run state lives in checkpoint-N/ subdirs only.
    [ -f "$1/trainer_state.json" ]
}

run_pt(){ # <version> <pretrain_json>
    local v=$1 j=$2 out="${PREFIX}-${v}-pretrain-cc15m" ts log
    if is_done "$out"; then
        echo "[plan] $(date) SKIP pretrain $v (already done: $out)"; return 0
    fi
    ts=$(date +%Y%m%d_%H%M%S); log=logs/qwen3_${v}_pretrain_${ts}.log
    echo "$log" > logs/.latest_train_log
    echo "[plan] $(date) >>> PRETRAIN $v  (log: $log)"
    bash scripts/train/pretrain.sh "$PTDIR/$j" "$PT_IMG" "$LLM" "$VT" "" "$CN" "$v" common "$ML" > "$log" 2>&1
    echo "[plan] $(date) <<< PRETRAIN $v done (exit $?)"
}
run_ft(){ # <version> <finetune_json>
    local v=$1 j=$2 out="${PREFIX}-${v}-cc15m-pt-finetune-llava_v1_5_mix665k" ts log
    if is_done "$out"; then
        echo "[plan] $(date) SKIP finetune $v (already done: $out)"; return 0
    fi
    ts=$(date +%Y%m%d_%H%M%S); log=logs/qwen3_${v}_finetune_${ts}.log
    echo "$log" > logs/.latest_train_log
    echo "[plan] $(date) >>> FINETUNE $v  (log: $log)"
    bash scripts/train/finetune.sh "$FTDIR/$j" "$FT_IMG" "$LLM" "$VT" "" "$CN" "$CONV" "$v" common "$ML" > "$log" 2>&1
    echo "[plan] $(date) <<< FINETUNE $v done (exit $?)"
}

# ---- wait for a currently-running pretrain (orphaned from the old orchestrator) ----
if [ -n "$WAIT_PID" ]; then
    echo "[plan] $(date) waiting for running pretrain PID $WAIT_PID ..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
    echo "[plan] $(date) running pretrain finished."
    sleep 20
fi

# ---- Phase 1: pretrains (each skipped if already complete) ----
run_pt full_ablated chat_full_ablated.json
sleep 20

# ---- Phase 2: finetunes (each skipped if already complete) ----
run_ft count_ablated      mix665k_count_ablated.json
sleep 20
run_ft count_samp_fullabl mix665k_count_samp_fullabl.json
sleep 20
run_ft full_ablated       mix665k_full_ablated.json

echo "[plan] $(date) ALL DONE"
