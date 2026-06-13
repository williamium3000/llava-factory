#!/bin/bash
# Qwen3-8B  |  COUNT_ABLATED (CONDITION_NOEXACT: drops exact-number language)
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=count_ablated
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_count_ablated.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_count_ablated.json
bash scripts/train/ablation/_run.sh
