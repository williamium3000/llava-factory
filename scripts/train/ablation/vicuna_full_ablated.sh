#!/bin/bash
# Vicuna-7B-v1.5  |  FULL_ABLATED (CONDITION_NONE: drops both ANS + exact-count language)
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=full_ablated
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_full_ablated.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_full_ablated.json
bash scripts/train/ablation/_run.sh
