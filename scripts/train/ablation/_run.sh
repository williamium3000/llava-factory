#!/bin/bash
# Shared engine for the ANS / counting ablation runs.
# A thin per-(model, condition) wrapper sets the env vars below and calls this.
#
# Required env vars (set by the wrapper):
#   LLM_VERSION    e.g. Qwen/Qwen3-8B  | lmsys/vicuna-7b-v1.5
#   CONV_VERSION   chat template       e.g. qwen2_instruct | llama
#   VERSION        experiment tag, also distinguishes output dirs
#                  e.g. full | full_ablated | count_ablated
#   PT_DATA        pretrain (stage-1) annotation json
#   FT_DATA        finetune (stage-2) annotation json
#
# Optional env vars (override defaults):
#   PT_IMAGE FT_IMAGE VT_VERSION VT_VERSION2 CN_VERSION TRAIN_RECIPE
#   MODEL_MAX_LENGTH CUDA_VISIBLE_DEVICES
#
# Runs pretrain -> finetune sequentially; aborts if pretrain fails.
set -euo pipefail

: "${LLM_VERSION:?set LLM_VERSION}"
: "${CONV_VERSION:?set CONV_VERSION}"
: "${VERSION:?set VERSION}"
: "${PT_DATA:?set PT_DATA}"
: "${FT_DATA:?set FT_DATA}"

# ---- shared config (same across all conditions) ----
PT_IMAGE="${PT_IMAGE:-data/llava/pretrain/LLaVA-CC3M-Pretrain-595K}"   # GCC_train_*.jpg (flat)
FT_IMAGE="${FT_IMAGE:-data/llava/sft}"                                  # coco/ vg/ gqa/ ocr_vqa/ textvqa/
VT_VERSION="${VT_VERSION:-openai/clip-vit-large-patch14-336}"
VT_VERSION2="${VT_VERSION2:-}"
CN_VERSION="${CN_VERSION:-mlp2x_gelu}"
TRAIN_RECIPE="${TRAIN_RECIPE:-common}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# ---- output dirs (must match pretrain.sh / finetune.sh naming) ----
LLM_VARIANT="${LLM_VERSION#*/}"
VT_VARIANT="${VT_VERSION#*/}"
PT_OUT="work_dirs/llava-${LLM_VARIANT}-${VT_VARIANT}-${VERSION}-pretrain-cc15m"
FT_OUT="work_dirs/llava-${LLM_VARIANT}-${VT_VARIANT}-${VERSION}-cc15m-pt-finetune-llava_v1_5_mix665k"

# A stage is "done" when its output dir has a root-level trainer_state.json
# (written only at final save; mid-run state lives in checkpoint-N/ subdirs).
# Lets many concurrent jobs skip stages another job already finished.
is_done(){ [ -f "$1/trainer_state.json" ]; }

# ---- sanity checks ----
for f in "$PT_DATA" "$FT_DATA"; do
    [ -f "$f" ] || { echo "[ERROR] annotation not found: $f" >&2; exit 1; }
done
[ -d "$PT_IMAGE" ] || { echo "[ERROR] pretrain image dir not found: $PT_IMAGE" >&2; exit 1; }
[ -d "$FT_IMAGE" ] || { echo "[ERROR] finetune image dir not found: $FT_IMAGE" >&2; exit 1; }

echo "=================================================================="
echo " ABLATION RUN"
echo "   model        : $LLM_VERSION"
echo "   conv_version : $CONV_VERSION"
echo "   version tag  : $VERSION"
echo "   pretrain data: $PT_DATA"
echo "   finetune data: $FT_DATA"
echo "   pt images    : $PT_IMAGE"
echo "   ft images    : $FT_IMAGE"
echo "   GPUs         : $CUDA_VISIBLE_DEVICES"
echo "=================================================================="

# ---- stage 1: pretrain (align connector; LLM + vision frozen) ----
if is_done "$PT_OUT"; then
    echo "[run] SKIP pretrain (already done): $PT_OUT"
else
    bash scripts/train/pretrain.sh \
        "$PT_DATA" "$PT_IMAGE" "$LLM_VERSION" "$VT_VERSION" "$VT_VERSION2" \
        "$CN_VERSION" "$VERSION" "$TRAIN_RECIPE" "$MODEL_MAX_LENGTH"
    # grace so stage-1 deepspeed fully releases ports/GPU before stage-2 launches
    sleep 20
fi

# ---- stage 2: finetune (full LLM + connector; vision frozen) ----
if is_done "$FT_OUT"; then
    echo "[run] SKIP finetune (already done): $FT_OUT"
else
    bash scripts/train/finetune.sh \
        "$FT_DATA" "$FT_IMAGE" "$LLM_VERSION" "$VT_VERSION" "$VT_VERSION2" \
        "$CN_VERSION" "$CONV_VERSION" "$VERSION" "$TRAIN_RECIPE" "$MODEL_MAX_LENGTH"
fi
