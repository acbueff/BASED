#!/usr/bin/env python3
"""
Phase 11: Full-Context Re-encoding Diagnostic

Tests the hypothesis that re-encoding retained tokens with full prefix context
(all tokens together) fixes the invisible-retention-buffer problem.

Compares 6 conditions:
  1. no_retention          — soft state only, no retained tokens
  2. isolated_reenc_surp   — current pipeline: select by surprise, re-encode k=256 in isolation
  3. isolated_reenc_oracle — current pipeline: oracle selection, re-encode in isolation
  4. full_ctx_reenc_surp   — NEW: select by surprise, re-encode ALL prefix together
  5. full_ctx_reenc_oracle — NEW: oracle selection, re-encode ALL prefix together
  6. full_ctx_reenc_random — NEW: random selection, re-encode ALL prefix together

Expected: conditions 4-6 should approach standalone results (0.417-1.000),
while conditions 2-3 should match overnight results (~0.350).
"""

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer
from evaluation.ruler import run_ruler_niah


def build_haste_model(tokenizer, strategy="surprise", k=256, reencode=True,
                      reencode_full_context=False, reencode_layers=14):
    """Build a HASTE model with the specified retention configuration."""
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    torch.manual_seed(SEED)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to("cuda")
    base_model.eval()

    haste_model = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=64,
        chunk_size=2048,
        extraction_layer="final",
    ).to(device="cuda", dtype=dtype)

    if strategy is not None:
        retainer = TokenRetainer(max_retained=k, strategy=strategy)
        retainer._tokenizer = tokenizer
        haste_model.token_retainer = retainer
    else:
        haste_model.token_retainer = None

    haste_model.reencode_retained = reencode
    haste_model.reencode_layers = reencode_layers
    haste_model.reencode_full_context = reencode_full_context

    return haste_model


EXPERIMENTS = [
    {
        "name": "no_retention",
        "desc": "Soft state only, no retained tokens",
        "strategy": None,
        "reencode": False,
        "full_context": False,
    },
    {
        "name": "isolated_reenc_surprise",
        "desc": "Surprise selector, re-encode k=256 in isolation (current pipeline)",
        "strategy": "surprise",
        "reencode": True,
        "full_context": False,
    },
    {
        "name": "isolated_reenc_oracle",
        "desc": "Oracle selector, re-encode k=256 in isolation",
        "strategy": "oracle",
        "reencode": True,
        "full_context": False,
    },
    {
        "name": "full_ctx_reenc_surprise",
        "desc": "Surprise selector, re-encode ALL prefix tokens together (NEW)",
        "strategy": "surprise",
        "reencode": True,
        "full_context": True,
    },
    {
        "name": "full_ctx_reenc_oracle",
        "desc": "Oracle selector, re-encode ALL prefix tokens together (NEW)",
        "strategy": "oracle",
        "reencode": True,
        "full_context": True,
    },
    {
        "name": "full_ctx_reenc_random",
        "desc": "Random selector, re-encode ALL prefix tokens together (NEW)",
        "strategy": "random",
        "reencode": True,
        "full_context": True,
    },
]


def main():
    print("=" * 70)
    print("PHASE 11: Full-Context Re-encoding Diagnostic")
    print("=" * 70)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []
    context_lengths = [4096, 8192, 16384]

    for exp in EXPERIMENTS:
        print(f"\n{'─' * 60}")
        print(f"  Experiment: {exp['name']}")
        print(f"  {exp['desc']}")
        print(f"{'─' * 60}")

        t0 = time.time()
        model = build_haste_model(
            tokenizer,
            strategy=exp["strategy"],
            reencode=exp["reencode"],
            reencode_full_context=exp["full_context"],
        )

        niah = run_ruler_niah(
            model, tokenizer,
            context_lengths=context_lengths,
            num_examples=20,
            depths=[0.1, 0.25, 0.5, 0.75, 0.9],
        )
        elapsed = time.time() - t0

        result = {
            "name": exp["name"],
            "desc": exp["desc"],
            "strategy": exp["strategy"],
            "reencode": exp["reencode"],
            "full_context": exp["full_context"],
            **niah,
            "elapsed_s": round(elapsed, 1),
        }
        results.append(result)

        print(f"\n  RESULT: niah_overall={niah['niah_overall']:.3f}")
        for k_name in sorted(niah.keys()):
            if k_name.startswith("niah_") and k_name != "niah_overall":
                print(f"    {k_name}: {niah[k_name]:.3f}")
        print(f"  Time: {elapsed:.0f}s")

        # Free GPU memory between experiments
        del model
        torch.cuda.empty_cache()

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Experiment':<30} {'4K':>6} {'8K':>6} {'16K':>6} {'Overall':>8}")
    print("─" * 60)
    for r in results:
        print(f"{r['name']:<30} {r.get('niah_4k', 0):.3f}  {r.get('niah_8k', 0):.3f}  "
              f"{r.get('niah_16k', 0):.3f}  {r.get('niah_overall', 0):.3f}")

    # Save results
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "full_context_reenc_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
