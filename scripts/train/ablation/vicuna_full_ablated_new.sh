#!/bin/bash
# vicuna | full_ablated | SFT on NEW (turn-level) finetune data; reuse existing full_ablated pretrain
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=full_ablated
export FT_DATA=data/llava/mydata/ans/llava_finetune_new/mix665k_full_ablated.json
bash scripts/train/ablation/_run_sft_new.sh
