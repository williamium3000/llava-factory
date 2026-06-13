#!/bin/bash
# Re-run ONLY the finetune (stage-2) for qwen3 count_ablated.
# Its pretrain already completed & saved to
#   work_dirs/llava-Qwen3-8B-clip-vit-large-patch14-336-count_ablated-pretrain-cc15m
# (the original finetune was skipped due to a master-port EADDRINUSE, now fixed).
set -e
LLM_VERSION=Qwen/Qwen3-8B
CONV_VERSION=qwen2_instruct
VERSION=count_ablated
VT_VERSION=openai/clip-vit-large-patch14-336
FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_count_ablated.json
FT_IMAGE=data/llava/sft
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

bash scripts/train/finetune.sh \
    "$FT_DATA" "$FT_IMAGE" "$LLM_VERSION" "$VT_VERSION" "" \
    mlp2x_gelu "$CONV_VERSION" "$VERSION" common 2048
