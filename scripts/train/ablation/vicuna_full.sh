#!/bin/bash
# Vicuna-7B-v1.5  |  FULL (baseline, unablated)
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=full
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/llava_v1_5_mix665k_shuffled_full.json
bash scripts/train/ablation/_run.sh
