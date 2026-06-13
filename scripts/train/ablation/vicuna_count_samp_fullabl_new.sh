#!/bin/bash
# vicuna | count_samp_fullabl | SFT on NEW (turn-level) finetune data; reuse existing count_samp_fullabl pretrain
export LLM_VERSION=lmsys/vicuna-7b-v1.5
export CONV_VERSION=llama
export VERSION=count_samp_fullabl
export FT_DATA=data/llava/mydata/ans/llava_finetune_new/mix665k_count_samp_fullabl.json
bash scripts/train/ablation/_run_sft_new.sh
