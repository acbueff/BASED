#!/usr/bin/env python3
"""Aggregate 3-seed paired eval results into mean ± std summary.

Reads paper_results_paired_clean_vs_lora_r4.json (seed 42),
      paper_results_paired_clean_vs_lora_r4_s137.json,
      paper_results_paired_clean_vs_lora_r4_s2024.json

Outputs paper_results_3seed_aggregate.json with per-condition mean, std, per-seed values.

Usage:
    python scripts/aggregate_3seed_results.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 137, 2024]
RANK = 4

CONDITIONS = [
    "baseline_retention", "clean_both", "clean_fact_only",
    "lora_both", "lora_fact_only",
]

NIAH_KEYS = ["overall", "niah_4k", "niah_8k", "niah_16k"]
PPL_KEYS = ["mean_loss", "perplexity"]


def load_seed_results():
    results = {}
    for seed in SEEDS:
        tag = f"_s{seed}" if seed != 42 else ""
        path = ROOT / f"paper_results_paired_clean_vs_lora_r{RANK}{tag}.json"
        if not path.exists():
            print(f"WARNING: Missing {path}")
            continue
        with open(path) as f:
            results[seed] = json.load(f)
        print(f"Loaded seed {seed}: {path.name}")
    return results


def aggregate():
    seed_results = load_seed_results()
    if len(seed_results) < 2:
        print(f"Only {len(seed_results)} seed files found — need at least 2 for aggregation")
        sys.exit(1)

    available_seeds = sorted(seed_results.keys())
    print(f"\nAggregating over seeds: {available_seeds}")

    agg = {}

    for cond in CONDITIONS:
        cond_agg = {"seeds": {}, "niah": {}, "ppl": {}}

        for seed in available_seeds:
            r = seed_results[seed].get(cond, {})
            cond_agg["seeds"][str(seed)] = {
                "niah": r.get("niah", {}),
                "ppl": r.get("ppl", {}),
            }

        for key in NIAH_KEYS:
            vals = [seed_results[s][cond]["niah"][key]
                    for s in available_seeds
                    if cond in seed_results[s] and key in seed_results[s][cond].get("niah", {})]
            if vals:
                cond_agg["niah"][key] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "values": vals,
                }

        for key in PPL_KEYS:
            vals = [seed_results[s][cond]["ppl"][key]
                    for s in available_seeds
                    if cond in seed_results[s] and key in seed_results[s][cond].get("ppl", {})]
            if vals:
                cond_agg["ppl"][key] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "values": vals,
                }

        agg[cond] = cond_agg

    for base_cond in ["raw_full_context", "raw_truncation"]:
        vals = {}
        for key in PPL_KEYS:
            v = [seed_results[s][base_cond]["ppl"][key]
                 for s in available_seeds
                 if base_cond in seed_results[s] and key in seed_results[s][base_cond].get("ppl", {})]
            if v:
                vals[key] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0, "values": v}
        agg[base_cond] = {"ppl": vals}

    agg["_meta"] = {
        "seeds": available_seeds,
        "rank": RANK,
        "n_seeds": len(available_seeds),
        "source_files": [f"paper_results_paired_clean_vs_lora_r{RANK}{'_s' + str(s) if s != 42 else ''}.json" for s in available_seeds],
    }

    print(f"\n{'='*80}")
    print(f"3-SEED AGGREGATE (seeds={available_seeds})")
    print(f"{'='*80}")
    print(f"{'Condition':<25} {'NIAH mean':>10} {'±std':>8}  {'PPL-L mean':>10} {'±std':>8}")
    print("-" * 70)
    for cond in CONDITIONS:
        n = agg[cond]["niah"].get("overall", {})
        p = agg[cond]["ppl"].get("mean_loss", {})
        print(f"{cond:<25} {n.get('mean', 0):>10.4f} {n.get('std', 0):>8.4f}  "
              f"{p.get('mean', 0):>10.4f} {p.get('std', 0):>8.4f}")

    out_path = ROOT / "paper_results_3seed_aggregate.json"
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    aggregate()
