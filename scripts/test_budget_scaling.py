#!/usr/bin/env python3
"""
Phase 12b: Budget scaling with trained learned selector.

Tests k=128, 256, 512, 1024 retained tokens with the trained MLP selector
to understand how buffer size affects NIAH retrieval performance.

Also tests oracle at same budgets for comparison.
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
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.ruler import run_ruler_niah

BUDGETS = [64, 128, 256, 512, 1024]
STRATEGIES = ["learned", "oracle"]
CONTEXT_LENGTHS = [4096, 8192, 16384]
NUM_EXAMPLES = 20
DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]


def main():
    print("=" * 70)
    print("PHASE 12b: Budget Scaling with Learned Selector")
    print("=" * 70)

    torch.manual_seed(SEED)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    # Load trained scorer
    scorer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "checkpoints", "learned_token_scorer.pt")
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype)
    scorer.eval()

    results = []

    for strategy in STRATEGIES:
        for k in BUDGETS:
            print(f"\n--- {strategy} / k={k} ---")
            t0 = time.time()

            haste_model = HASTEModel(
                base_model=base_model,
                encoder_type="mean_pool",
                accumulator_type="neural_memory",
                injector_type="prepend_hybrid",
                position_scheme="inherited_rope",
                num_state_tokens=64,
                chunk_size=2048,
                extraction_layer="final",
            ).to(device=device, dtype=dtype)

            retainer = TokenRetainer(max_retained=k, strategy=strategy)
            retainer._tokenizer = tokenizer
            if strategy == "learned":
                retainer.learned_scorer = scorer
            haste_model.token_retainer = retainer
            haste_model.reencode_retained = True
            haste_model.reencode_layers = 14

            niah = run_ruler_niah(
                haste_model, tokenizer,
                context_lengths=CONTEXT_LENGTHS,
                num_examples=NUM_EXAMPLES,
                depths=DEPTHS,
            )
            elapsed = time.time() - t0

            result = {
                "strategy": strategy,
                "k": k,
                "niah_4k": niah["niah_4k"],
                "niah_8k": niah["niah_8k"],
                "niah_16k": niah["niah_16k"],
                "niah_overall": niah["niah_overall"],
                "elapsed_s": round(elapsed, 1),
            }
            results.append(result)
            print(f"  4K={niah['niah_4k']:.3f}  8K={niah['niah_8k']:.3f}  "
                  f"16K={niah['niah_16k']:.3f}  overall={niah['niah_overall']:.3f}  "
                  f"({elapsed:.0f}s)")

    # Print summary table
    print("\n" + "=" * 70)
    print("BUDGET SCALING RESULTS")
    print("=" * 70)
    print(f"{'Strategy':<12} {'k':>6} {'4K':>8} {'8K':>8} {'16K':>8} {'Overall':>8}")
    print("-" * 58)
    for r in results:
        print(f"{r['strategy']:<12} {r['k']:>6} {r['niah_4k']:>8.3f} "
              f"{r['niah_8k']:>8.3f} {r['niah_16k']:>8.3f} {r['niah_overall']:>8.3f}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "budget_scaling_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
