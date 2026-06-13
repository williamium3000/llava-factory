#!/bin/bash
# Qwen3-8B  |  FULL (baseline, unablated)
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=full
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/llava_v1_5_mix665k_shuffled_full.json
bash scripts/train/ablation/_run.sh
