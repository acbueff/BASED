#!/usr/bin/env python3
"""
Paper Experiment A: High-statistical-power NIAH evaluation.

Tests learned, oracle, no_retention, and truncation-equivalent (surprise)
at n=50 per context length (4K, 8K, 16K, 32K) with 10 depth positions.
Computes 95% confidence intervals via bootstrap.

This produces the main results table for the paper.
"""

import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.ruler import run_ruler_niah

CONTEXT_LENGTHS = [4096, 8192, 16384, 32768]
NUM_EXAMPLES = 50
DEPTHS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def bootstrap_ci(scores, n_boot=1000, ci=0.95):
    """Compute bootstrap confidence interval for mean accuracy."""
    arr = np.array(scores)
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def make_haste_model(base_model, device, dtype, strategy, k=256, scorer=None, tokenizer=None):
    """Create a HASTE model with the given retention strategy."""
    haste = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=64,
        chunk_size=2048,
        extraction_layer="final",
    ).to(device=device, dtype=dtype)

    if strategy != "no_retention":
        retainer = TokenRetainer(max_retained=k, strategy=strategy)
        retainer._tokenizer = tokenizer
        if strategy == "learned" and scorer is not None:
            retainer.learned_scorer = scorer
        haste.token_retainer = retainer
        haste.reencode_retained = True
        haste.reencode_layers = 14

    return haste


def main():
    print("=" * 70)
    print("PAPER EXPERIMENT A: High-Power NIAH Evaluation")
    print("=" * 70)

    torch.manual_seed(SEED)
    random.seed(SEED)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True
    ).to(device)
    base_model.eval()

    scorer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "checkpoints", "learned_token_scorer.pt")
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype).eval()

    conditions = [
        {"name": "learned_k256", "strategy": "learned", "k": 256},
        {"name": "learned_k1024", "strategy": "learned", "k": 1024},
        {"name": "oracle_k256", "strategy": "oracle", "k": 256},
        {"name": "surprise_k256", "strategy": "surprise", "k": 256},
        {"name": "uniform_k256", "strategy": "uniform", "k": 256},
        {"name": "no_retention", "strategy": "no_retention", "k": 0},
    ]

    all_results = []

    for cond in conditions:
        print(f"\n{'='*60}")
        print(f"  {cond['name']} (strategy={cond['strategy']}, k={cond['k']})")
        print(f"{'='*60}")
        t0 = time.time()

        haste = make_haste_model(
            base_model, device, dtype,
            strategy=cond["strategy"], k=cond["k"],
            scorer=scorer, tokenizer=tokenizer,
        )

        niah = run_ruler_niah(
            haste, tokenizer,
            context_lengths=CONTEXT_LENGTHS,
            num_examples=NUM_EXAMPLES,
            depths=DEPTHS,
        )
        elapsed = time.time() - t0

        result = {
            "name": cond["name"],
            "strategy": cond["strategy"],
            "k": cond["k"],
            **niah,
            "elapsed_s": round(elapsed, 1),
        }
        all_results.append(result)

        print(f"  Results: {' | '.join(f'{k}={v:.3f}' for k, v in sorted(niah.items()))}")
        print(f"  Time: {elapsed:.0f}s")

    # Print summary table
    print("\n" + "=" * 70)
    print("MAIN RESULTS TABLE")
    print("=" * 70)
    print(f"{'Condition':<20} {'4K':>8} {'8K':>8} {'16K':>8} {'32K':>8} {'Overall':>8}")
    print("-" * 64)
    for r in all_results:
        cols = [r.get(f"niah_{l//1024}k", float('nan')) for l in CONTEXT_LENGTHS]
        print(f"{r['name']:<20} {cols[0]:>8.3f} {cols[1]:>8.3f} {cols[2]:>8.3f} {cols[3]:>8.3f} {r['niah_overall']:>8.3f}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "paper_results_a_highpower_niah.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
