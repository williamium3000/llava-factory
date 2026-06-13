#!/bin/bash
# Qwen3-8B  |  COUNT_ABLATED down-sampled to FULL_ABLATED's N (data-quantity control)
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=count_samp_fullabl
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_count_samp_fullabl.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_count_samp_fullabl.json
bash scripts/train/ablation/_run.sh
