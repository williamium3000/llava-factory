#!/usr/bin/env python3
"""Make data-quantity-matched subsamples for the ANS / counting ablation.

We dissociate behavioral effects from data-quantity effects by down-sampling the
larger conditions to the row count of the smaller condition they are compared
against. All draws are reproducible (fixed seed) and use random.sample (no
replacement). Sampling is applied identically to both training stages
(pretrain `chat*` and finetune `mix665k*`).

Produced conditions (each = one pretrain json + one finetune json):
  full_samp_count    : FULL          down-sampled to COUNT_ABLATED's N
  full_samp_fullabl  : FULL          down-sampled to FULL_ABLATED's N
  count_samp_fullabl : COUNT_ABLATED down-sampled to FULL_ABLATED's N

Target N values are read at runtime from the reference files (source of truth),
not hard-coded, so they stay correct if the ablation files are regenerated.
"""
import json
import os
import random

SEED = 42
PT_DIR = "data/llava/mydata/ans/llava_pretrain"
FT_DIR = "data/llava/mydata/ans/llava_finetune"

# reference files whose row counts define the target sizes
PT = dict(
    full="chat.json",
    count="chat_count_ablated.json",
    fullabl="chat_full_ablated.json",
)
FT = dict(
    full="llava_v1_5_mix665k_shuffled_full.json",
    count="mix665k_count_ablated.json",
    fullabl="mix665k_full_ablated.json",
)


def load(path):
    with open(path) as f:
        return json.load(f)


def count(path):
    return len(load(path))


def subsample(src_path, n, out_path, rng):
    data = load(src_path)
    assert n <= len(data), f"target N={n} > source rows={len(data)} for {src_path}"
    sub = rng.sample(data, n)
    with open(out_path, "w") as f:
        json.dump(sub, f)
    print(f"  {os.path.basename(src_path):42s} {len(data):>7} -> {n:>7}  "
          f"=> {os.path.basename(out_path)}")
    return len(sub)


def main():
    rng = random.Random(SEED)

    # --- resolve target sizes from reference files ---
    n_count_pt = count(os.path.join(PT_DIR, PT["count"]))
    n_fullabl_pt = count(os.path.join(PT_DIR, PT["fullabl"]))
    n_count_ft = count(os.path.join(FT_DIR, FT["count"]))
    n_fullabl_ft = count(os.path.join(FT_DIR, FT["fullabl"]))
    print(f"target sizes | pretrain: count={n_count_pt} fullabl={n_fullabl_pt} "
          f"| finetune: count={n_count_ft} fullabl={n_fullabl_ft}\n")

    # condition -> (pretrain src, pretrain N, pretrain out),
    #              (finetune src, finetune N, finetune out)
    jobs = {
        "full_samp_count": dict(
            pt=(PT["full"], n_count_pt, "chat_samp_count.json"),
            ft=(FT["full"], n_count_ft, "mix665k_samp_count.json"),
        ),
        "full_samp_fullabl": dict(
            pt=(PT["full"], n_fullabl_pt, "chat_samp_fullabl.json"),
            ft=(FT["full"], n_fullabl_ft, "mix665k_samp_fullabl.json"),
        ),
        "count_samp_fullabl": dict(
            pt=(PT["count"], n_fullabl_pt, "chat_count_samp_fullabl.json"),
            ft=(FT["count"], n_fullabl_ft, "mix665k_count_samp_fullabl.json"),
        ),
    }

    for cond, spec in jobs.items():
        print(f"[{cond}]")
        s, n, o = spec["pt"]
        subsample(os.path.join(PT_DIR, s), n, os.path.join(PT_DIR, o), rng)
        s, n, o = spec["ft"]
        subsample(os.path.join(FT_DIR, s), n, os.path.join(FT_DIR, o), rng)
        print()

    print("done.")


if __name__ == "__main__":
    main()
