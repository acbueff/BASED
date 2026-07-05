#!/usr/bin/env python3
"""
Phase 11b: Selector Sweep — Find a selector that approaches oracle (0.933).

Phase 11 proved the selector is the bottleneck (oracle=0.933, surprise=0.333).
This script tests all available selectors with isolated re-encoding (which
performs identically to full-context re-encoding for oracle).

Key hypothesis: NER selector should capture NIAH needles ("The special code
is XXXX") since they contain 4-digit numbers — exactly what the NER regex
detects. Passage_anomaly should detect the needle as a topical outlier in
PG19 text.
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


def build_haste_model(tokenizer, strategy="surprise", k=256):
    """Build a HASTE model with retention enabled."""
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

    retainer = TokenRetainer(max_retained=k, strategy=strategy)
    retainer._tokenizer = tokenizer
    haste_model.token_retainer = retainer

    haste_model.reencode_retained = True
    haste_model.reencode_layers = 14
    haste_model.reencode_full_context = False

    return haste_model


SELECTORS = [
    ("oracle", "Oracle — knows needle positions (upper bound)"),
    ("ner", "NER regex — captures numbers, names, codes"),
    ("ner_plus_surprise", "NER + surprise hybrid"),
    ("passage_anomaly", "Passage anomaly — local coherence deviation"),
    ("surprise", "Surprise — NTP loss (baseline)"),
    ("random", "Random — no signal (control)"),
    ("uniform", "Uniform — every n-th token (control)"),
]


def main():
    print("=" * 70)
    print("PHASE 11b: Selector Sweep")
    print("Goal: Find a selector approaching oracle (0.933)")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []
    context_lengths = [4096, 8192, 16384]

    for strategy, desc in SELECTORS:
        print(f"\n{'─' * 60}")
        print(f"  Selector: {strategy}")
        print(f"  {desc}")
        print(f"{'─' * 60}")

        t0 = time.time()
        model = build_haste_model(tokenizer, strategy=strategy)

        niah = run_ruler_niah(
            model, tokenizer,
            context_lengths=context_lengths,
            num_examples=20,
            depths=[0.1, 0.25, 0.5, 0.75, 0.9],
        )
        elapsed = time.time() - t0

        result = {
            "name": strategy,
            "desc": desc,
            **niah,
            "elapsed_s": round(elapsed, 1),
        }
        results.append(result)

        print(f"\n  RESULT: niah_overall={niah['niah_overall']:.3f}")
        for k_name in sorted(niah.keys()):
            if k_name.startswith("niah_") and k_name != "niah_overall":
                print(f"    {k_name}: {niah[k_name]:.3f}")
        print(f"  Time: {elapsed:.0f}s")

        del model
        torch.cuda.empty_cache()

    # Summary table
    print("\n" + "=" * 70)
    print("SELECTOR SWEEP SUMMARY")
    print("=" * 70)
    print(f"{'Selector':<25} {'4K':>6} {'8K':>6} {'16K':>6} {'Overall':>8}")
    print("─" * 55)
    for r in sorted(results, key=lambda x: x.get('niah_overall', 0), reverse=True):
        print(f"{r['name']:<25} {r.get('niah_4k', 0):.3f}  {r.get('niah_8k', 0):.3f}  "
              f"{r.get('niah_16k', 0):.3f}  {r.get('niah_overall', 0):.3f}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "selector_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
