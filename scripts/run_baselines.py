"""
Run baseline evaluations (no HASTE training needed).

Usage:
    python scripts/run_baselines.py [--context_lengths 4096 8192 16384]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE
from evaluation.baseline_runner import run_all_baselines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context_lengths", nargs="+", type=int,
                        default=[4096, 8192, 16384])
    parser.add_argument("--num_examples", type=int, default=10)
    parser.add_argument("--output", type=str, default="baseline_results.json")
    args = parser.parse_args()

    print(f"=== Baseline Evaluation ===")
    print(f"Model: {BASE_MODEL_ID}")
    print(f"Context lengths: {args.context_lengths}")
    print(f"Examples per length: {args.num_examples}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE,
        dtype=torch.bfloat16, trust_remote_code=True,
    ).to("cuda").eval()

    start = time.time()
    results = run_all_baselines(
        model, tokenizer, args.context_lengths, args.num_examples)
    elapsed = time.time() - start

    print(f"\n=== Results ({elapsed:.0f}s) ===")
    for name, metrics in results.items():
        print(f"\n--- {name} ---")
        for k, v in sorted(metrics.items()):
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
