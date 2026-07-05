#!/usr/bin/env python3
"""
Paper Experiment C: Multi-key and multi-value NIAH evaluation.

Tests whether the learned selector generalizes beyond single-needle retrieval.
Multi-key: 4 needles inserted, query one specific key.
Multi-value: 1 key with 4 values, retrieve all.

These are harder than single NIAH — the selector must retain multiple needles.
"""

import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.ruler import run_ruler_niah, run_ruler_multikey

CONTEXT_LENGTHS = [4096, 8192, 16384]
NUM_EXAMPLES = 20
NUM_KEYS = [2, 4, 8]


def make_haste(base_model, device, dtype, strategy, k, scorer=None, tokenizer=None):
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
    print("PAPER EXPERIMENT C: Multi-Key NIAH Evaluation")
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

    strategies = [
        ("learned_k256", "learned", 256),
        ("learned_k1024", "learned", 1024),
        ("oracle_k256", "oracle", 256),
        ("no_retention", "no_retention", 0),
    ]

    all_results = []

    # Single NIAH (for comparison)
    for name, strat, k in strategies:
        print(f"\n--- Single NIAH: {name} ---")
        t0 = time.time()
        haste = make_haste(base_model, device, dtype, strat, k, scorer, tokenizer)
        niah = run_ruler_niah(haste, tokenizer, context_lengths=CONTEXT_LENGTHS,
                              num_examples=NUM_EXAMPLES, depths=[0.1, 0.25, 0.5, 0.75, 0.9])
        elapsed = time.time() - t0
        result = {"name": name, "task": "single_niah", "num_keys": 1, **niah, "elapsed_s": round(elapsed, 1)}
        all_results.append(result)
        print(f"  Overall: {niah['niah_overall']:.3f} ({elapsed:.0f}s)")

    # Multi-key NIAH
    for nk in NUM_KEYS:
        for name, strat, k in strategies:
            print(f"\n--- Multi-key (nk={nk}): {name} ---")
            t0 = time.time()
            haste = make_haste(base_model, device, dtype, strat, k, scorer, tokenizer)
            mk_results = run_ruler_multikey(
                haste, tokenizer, context_lengths=CONTEXT_LENGTHS,
                num_examples=NUM_EXAMPLES, num_keys=nk,
            )
            elapsed = time.time() - t0
            result = {"name": name, "task": f"multikey_{nk}", "num_keys": nk,
                      **mk_results, "elapsed_s": round(elapsed, 1)}
            all_results.append(result)
            print(f"  Overall: {mk_results['multikey_overall']:.3f} ({elapsed:.0f}s)")

    # Print summary
    print("\n" + "=" * 70)
    print("MULTI-KEY NIAH RESULTS")
    print("=" * 70)
    print(f"{'Task':<15} {'Condition':<18} {'4K':>8} {'8K':>8} {'16K':>8} {'Overall':>8}")
    print("-" * 67)
    for r in all_results:
        task = r["task"]
        if task == "single_niah":
            prefix = "niah"
        else:
            prefix = "multikey"
        cols = []
        for l in CONTEXT_LENGTHS:
            key = f"{prefix}_{l//1024}k"
            cols.append(r.get(key, float('nan')))
        overall_key = f"{prefix}_overall" if prefix != "niah" else "niah_overall"
        print(f"{task:<15} {r['name']:<18} {cols[0]:>8.3f} {cols[1]:>8.3f} {cols[2]:>8.3f} {r[overall_key]:>8.3f}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "paper_results_c_multikey.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
