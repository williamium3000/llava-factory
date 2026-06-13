#!/bin/bash
# qwen3 | full_samp_count | SFT on NEW (turn-level) finetune data; reuse existing full_samp_count pretrain
export LLM_VERSION=Qwen/Qwen3-8B
export CONV_VERSION=qwen2_instruct
export VERSION=full_samp_count
export FT_DATA=data/llava/mydata/ans/llava_finetune_new/mix665k_samp_count.json
bash scripts/train/ablation/_run_sft_new.sh
