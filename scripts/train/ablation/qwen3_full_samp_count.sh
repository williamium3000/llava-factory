#!/bin/bash
# Qwen3-8B  |  FULL down-sampled to COUNT_ABLATED's N (data-quantity control)
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=full_samp_count
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_samp_count.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_samp_count.json
bash scripts/train/ablation/_run.sh
