#!/bin/bash
# Vicuna-7B-v1.5  |  COUNT_ABLATED (CONDITION_NOEXACT: drops exact-number language)
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=count_ablated
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_count_ablated.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_count_ablated.json
bash scripts/train/ablation/_run.sh
