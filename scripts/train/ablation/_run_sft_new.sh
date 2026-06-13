#!/bin/bash
# SFT-only engine for the NEW (turn-level) finetune data.
# Reuses the already-trained pretrain of the SAME version, writes to a DISTINCT
# output dir (suffix mix665k_new) so it never collides with the old-data SFT.
#
# Required env (set by wrapper):
#   LLM_VERSION CONV_VERSION VERSION FT_DATA
# Optional: VT_VERSION CN_VERSION FT_IMAGE TRAIN_RECIPE MODEL_MAX_LENGTH CUDA_VISIBLE_DEVICES
set -euo pipefail

: "${LLM_VERSION:?set LLM_VERSION}"
: "${CONV_VERSION:?set CONV_VERSION}"
: "${VERSION:?set VERSION}"
: "${FT_DATA:?set FT_DATA}"

VT_VERSION="${VT_VERSION:-openai/clip-vit-large-patch14-336}"
CN_VERSION="${CN_VERSION:-mlp2x_gelu}"
FT_IMAGE="${FT_IMAGE:-data/llava/sft}"
TRAIN_RECIPE="${TRAIN_RECIPE:-common}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-2048}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

LLM_VARIANT="${LLM_VERSION#*/}"
VT_VARIANT="${VT_VERSION#*/}"
PRETRAIN_DIR="work_dirs/llava-${LLM_VARIANT}-${VT_VARIANT}-${VERSION}-pretrain-cc15m"
export OUTPUT_DIR="work_dirs/llava-${LLM_VARIANT}-${VT_VARIANT}-${VERSION}-cc15m-pt-finetune-mix665k_new"
export PRETRAINED_MODEL_PATH="./${PRETRAIN_DIR}"
export RUN_NAME="tiny-llava-${LLM_VARIANT}-${VT_VARIANT}-${VERSION}-finetune-new"

# ---- sanity ----
[ -f "$FT_DATA" ] || { echo "[ERROR] finetune data not found: $FT_DATA" >&2; exit 1; }
[ -d "$FT_IMAGE" ] || { echo "[ERROR] finetune image dir not found: $FT_IMAGE" >&2; exit 1; }
if [ ! -f "$PRETRAIN_DIR/trainer_state.json" ]; then
    echo "[ERROR] corresponding pretrain not complete: $PRETRAIN_DIR" >&2; exit 1
fi

# ---- skip if this SFT is already done (possibly by another job) ----
if [ -f "$OUTPUT_DIR/trainer_state.json" ]; then
    echo "[run-sft-new] SKIP (already done): $OUTPUT_DIR"; exit 0
fi

echo "=================================================================="
echo " NEW-DATA SFT"
echo "   model        : $LLM_VERSION"
echo "   version      : $VERSION"
echo "   finetune data: $FT_DATA"
echo "   pretrain     : $PRETRAIN_DIR"
echo "   output_dir   : $OUTPUT_DIR"
echo "=================================================================="

bash scripts/train/finetune.sh \
    "$FT_DATA" "$FT_IMAGE" "$LLM_VERSION" "$VT_VERSION" "" \
    "$CN_VERSION" "$CONV_VERSION" "$VERSION" "$TRAIN_RECIPE" "$MODEL_MAX_LENGTH"
