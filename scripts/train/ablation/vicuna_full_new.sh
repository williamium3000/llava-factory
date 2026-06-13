#!/bin/bash
# vicuna | full | SFT on NEW (turn-level) finetune data; reuse existing full pretrain
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=full
export FT_DATA=data/llava/mydata/ans/llava_finetune_new/llava_v1_5_mix665k_shuffled_full.json
bash scripts/train/ablation/_run_sft_new.sh
