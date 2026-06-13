#!/bin/bash
# Qwen3-8B  |  FULL_ABLATED (CONDITION_NONE: drops both ANS + exact-count language)
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=full_ablated
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_full_ablated.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_full_ablated.json
bash scripts/train/ablation/_run.sh
