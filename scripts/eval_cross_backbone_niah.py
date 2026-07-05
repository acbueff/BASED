#!/usr/bin/env python3
"""Cross-backbone NIAH smoke test.

Tests whether the long-context compression phenomenon (full >> truncation)
generalizes across model architectures. Runs full-context and truncation
baselines on Llama-3.2-1B and Gemma-2-2B alongside Qwen2.5-1.5B.

Usage:
    python scripts/eval_cross_backbone_niah.py [--n-per 10]

Outputs:
    paper_results_cross_backbone_niah.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, eval_teacher_forcing,
    build_result_summary,
)

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16

MODELS = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    "gemma-2-2b": "google/gemma-2-2b",
}

CONTEXT_LENGTHS = [4096, 8192, 16384]
NEEDLE_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", type=str, default=",".join(MODELS.keys()))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_names = args.models.split(",")
    all_results = {}

    for model_key in model_names:
        model_id = MODELS[model_key]
        print(f"\n{'=' * 60}")
        print(f"Model: {model_key} ({model_id})")
        print(f"{'=' * 60}")

        print("  Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        print("  Loading PG19 docs...")
        docs = load_pg19_docs(tokenizer, num_docs=50, min_token_len=8192)
        print(f"    Loaded {len(docs)} documents")

        n_total = len(CONTEXT_LENGTHS) * len(NEEDLE_DEPTHS) * args.n_per
        print(f"  Generating {n_total} NIAH trials...")
        trials = generate_niah_trials(
            docs, tokenizer, seed=args.seed, n_per=args.n_per,
            context_lengths=CONTEXT_LENGTHS, depths=NEEDLE_DEPTHS,
        )

        print("  Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model.eval()

        model_results = {}

        # Full context
        print("  Running full context...")
        t0 = time.time()
        full_scores = []
        for trial in trials:
            em = eval_teacher_forcing(model, trial, DEVICE)
            full_scores.append(em)
        elapsed = time.time() - t0
        print(f"    EM: {np.mean(full_scores):.3f} ({elapsed:.1f}s)")
        model_results["full_context"] = build_result_summary(trials, full_scores)

        # Truncation (last 2048 tokens)
        print("  Running truncation (last 2048)...")
        t0 = time.time()
        trunc_scores = []
        for trial in trials:
            trunc_trial = dict(trial)
            if len(trunc_trial["full_ids"]) > 2048:
                trunc_trial["full_ids"] = trunc_trial["full_ids"][-2048:]
            em = eval_teacher_forcing(model, trunc_trial, DEVICE)
            trunc_scores.append(em)
        elapsed = time.time() - t0
        print(f"    EM: {np.mean(trunc_scores):.3f} ({elapsed:.1f}s)")
        model_results["truncation"] = build_result_summary(trials, trunc_scores)

        # Context compression gap
        gap = model_results["full_context"]["overall"] - model_results["truncation"]["overall"]
        print(f"  Context gap (full - trunc): {gap:.3f}")

        model_results["_info"] = {
            "model_id": model_id,
            "n_per": args.n_per,
            "seed": args.seed,
        }
        all_results[model_key] = model_results

        del model
        torch.cuda.empty_cache()

    # Summary table
    print("\n" + "=" * 80)
    print("CROSS-BACKBONE NIAH SUMMARY")
    print("=" * 80)
    print(f"{'Model':<20} {'Full 4K':<10} {'Full 8K':<10} {'Full 16K':<10} "
          f"{'Full AVG':<10} {'Trunc AVG':<10} {'Gap':<10}")
    print("-" * 80)
    for mk in model_names:
        r = all_results[mk]
        fc = r["full_context"]
        tr = r["truncation"]
        gap = fc["overall"] - tr["overall"]
        print(f"{mk:<20} {fc['niah_4k']:<10.3f} {fc['niah_8k']:<10.3f} "
              f"{fc['niah_16k']:<10.3f} {fc['overall']:<10.3f} "
              f"{tr['overall']:<10.3f} {gap:<10.3f}")

    all_results["_meta"] = {
        "n_per": args.n_per,
        "seed": args.seed,
        "context_lengths": CONTEXT_LENGTHS,
        "needle_depths": NEEDLE_DEPTHS,
        "models": {k: MODELS[k] for k in model_names},
        "trial_generator": "evaluation.niah_trials",
    }

    out_path = HASTE_ROOT / "paper_results_cross_backbone_niah.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
