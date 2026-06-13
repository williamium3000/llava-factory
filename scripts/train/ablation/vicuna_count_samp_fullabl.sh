#!/bin/bash
# Vicuna-7B-v1.5  |  COUNT_ABLATED down-sampled to FULL_ABLATED's N (data-quantity control)
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=count_samp_fullabl
export PT_DATA=data/llava/mydata/ans/llava_pretrain/chat_count_samp_fullabl.json
export FT_DATA=data/llava/mydata/ans/llava_finetune/mix665k_count_samp_fullabl.json
bash scripts/train/ablation/_run.sh
