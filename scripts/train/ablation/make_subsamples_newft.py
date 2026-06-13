#!/usr/bin/env python3
"""Data-quantity-matched subsamples for the NEW (turn-level) finetune ablation.

Mirrors make_subsamples.py but for data/llava/mydata/ans/llava_finetune_new and
the finetune stage only. Reproducible (seed=42), random.sample (no replacement).

Produced (each a drop-in finetune json):
  mix665k_samp_count.json        : FULL          -> COUNT_ABLATED's N
  mix665k_samp_fullabl.json      : FULL          -> FULL_ABLATED's N
  mix665k_count_samp_fullabl.json: COUNT_ABLATED -> FULL_ABLATED's N
Target N read from reference files at runtime (source of truth).
"""
import json
import os
import random

SEED = 42
FT_DIR = "data/llava/mydata/ans/llava_finetune_new"
FULL = "llava_v1_5_mix665k_shuffled_full.json"
COUNT = "mix665k_count_ablated.json"
FULLABL = "mix665k_full_ablated.json"


def load(p):
    with open(p) as f:
        return json.load(f)


def subsample(src, n, out, rng):
    data = load(os.path.join(FT_DIR, src))
    assert n <= len(data), f"N={n} > {len(data)} for {src}"
    sub = rng.sample(data, n)
    with open(os.path.join(FT_DIR, out), "w") as f:
        json.dump(sub, f)
    print(f"  {src:42s} {len(data):>7} -> {n:>7}  => {out}")


def main():
    rng = random.Random(SEED)
    n_count = len(load(os.path.join(FT_DIR, COUNT)))
    n_fullabl = len(load(os.path.join(FT_DIR, FULLABL)))
    print(f"target N | count={n_count} fullabl={n_fullabl}\n")

    print("[full_samp_count]")
    subsample(FULL, n_count, "mix665k_samp_count.json", rng)
    print("[full_samp_fullabl]")
    subsample(FULL, n_fullabl, "mix665k_samp_fullabl.json", rng)
    print("[count_samp_fullabl]")
    subsample(COUNT, n_fullabl, "mix665k_count_samp_fullabl.json", rng)
    print("done.")


if __name__ == "__main__":
    main()
