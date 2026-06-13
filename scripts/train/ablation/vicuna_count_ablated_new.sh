#!/bin/bash
# vicuna | count_ablated | SFT on NEW (turn-level) finetune data; reuse existing count_ablated pretrain
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=count_ablated
export FT_DATA=data/llava/mydata/ans/llava_finetune_new/mix665k_count_ablated.json
bash scripts/train/ablation/_run_sft_new.sh
