#!/usr/bin/env python3
"""
Paper Experiment D: Perplexity and context recovery evaluation.

Measures whether HASTE's retention buffer helps NTP performance,
not just retrieval. Compares:
  - Truncation baseline (last C tokens only)
  - HASTE no retention (soft state only)
  - HASTE learned selector (k=256)
  - HASTE learned selector (k=1024)
  - Full context oracle (up to 32K)

Uses PG19 validation sequences at 8K, 16K, 32K.
"""

import json
import math
import os
import random
import sys
import time

import torch
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.perplexity import compute_perplexity, _compute_haste_perplexity

SEQUENCE_LENGTHS = [8192, 16384, 32768]
NUM_SEQUENCES = 20


def load_pg19_sequences(tokenizer, lengths, num_per_length):
    """Load PG19 validation sequences at specified lengths."""
    ds = load_dataset(PG19_DATASET_ID, split="validation", streaming=True)
    all_ids = []
    for example in ds:
        ids = tokenizer.encode(example["text"], add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= max(lengths) * num_per_length * 2:
            break

    sequences = {}
    for length in lengths:
        seqs = []
        for i in range(num_per_length):
            start = random.randint(0, max(0, len(all_ids) - length - 100))
            seq = all_ids[start:start + length]
            if len(seq) == length:
                seqs.append(torch.tensor(seq, dtype=torch.long).unsqueeze(0))
        sequences[length] = seqs
    return sequences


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
    print("PAPER EXPERIMENT D: Perplexity & Context Recovery")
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

    print("\n[1/2] Loading PG19 validation sequences...")
    t0 = time.time()
    sequences = load_pg19_sequences(tokenizer, SEQUENCE_LENGTHS, NUM_SEQUENCES)
    for length, seqs in sequences.items():
        print(f"  {length//1024}K: {len(seqs)} sequences")
    print(f"  Time: {time.time()-t0:.1f}s")

    conditions = [
        ("truncation", None, 0),
        ("no_retention", "no_retention", 0),
        ("learned_k256", "learned", 256),
        ("learned_k1024", "learned", 1024),
        ("full_context", None, -1),  # special: full context oracle
    ]

    all_results = []

    print("\n[2/2] Computing perplexities...")
    for cond_name, strategy, k in conditions:
        print(f"\n--- {cond_name} ---")

        for seq_len in SEQUENCE_LENGTHS:
            seqs = sequences[seq_len]
            ppls = []
            t0 = time.time()

            for seq in seqs:
                seq = seq.to(device)

                if cond_name == "truncation":
                    trunc = seq[:, -2048:]
                    ppl = compute_perplexity(base_model, trunc)
                elif cond_name == "full_context":
                    max_len = min(seq.shape[1], 32768)
                    full = seq[:, -max_len:]
                    ppl = compute_perplexity(base_model, full)
                else:
                    haste = make_haste(base_model, device, dtype, strategy, k, scorer, tokenizer)
                    ppl = _compute_haste_perplexity(haste, seq, last_chunk_size=2048)

                ppls.append(ppl)

            mean_ppl = sum(ppls) / len(ppls)
            std_ppl = (sum((p - mean_ppl) ** 2 for p in ppls) / len(ppls)) ** 0.5
            elapsed = time.time() - t0

            result = {
                "condition": cond_name,
                "seq_length": seq_len,
                "mean_ppl": round(mean_ppl, 2),
                "std_ppl": round(std_ppl, 2),
                "n": len(ppls),
                "elapsed_s": round(elapsed, 1),
            }
            all_results.append(result)
            print(f"  {seq_len//1024}K: PPL={mean_ppl:.2f} ± {std_ppl:.2f} ({elapsed:.0f}s)")

    # Compute context recovery for HASTE conditions
    print("\n" + "=" * 70)
    print("CONTEXT RECOVERY")
    print("=" * 70)

    trunc_ppls = {r["seq_length"]: r["mean_ppl"] for r in all_results if r["condition"] == "truncation"}
    full_ppls = {r["seq_length"]: r["mean_ppl"] for r in all_results if r["condition"] == "full_context"}

    for r in all_results:
        if r["condition"] in ("truncation", "full_context"):
            continue
        sl = r["seq_length"]
        denom = trunc_ppls[sl] - full_ppls[sl]
        if denom > 1e-6:
            recovery = max(0, min(1, (trunc_ppls[sl] - r["mean_ppl"]) / denom))
        else:
            recovery = 0.0
        r["context_recovery"] = round(recovery, 4)
        print(f"  {r['condition']:>18} @ {sl//1024}K: recovery={recovery:.3f}")

    # Summary table
    print("\n" + "=" * 70)
    print("PERPLEXITY RESULTS")
    print("=" * 70)
    print(f"{'Condition':<20} {'8K PPL':>10} {'16K PPL':>10} {'32K PPL':>10}")
    print("-" * 52)
    for cond_name, _, _ in conditions:
        cols = []
        for sl in SEQUENCE_LENGTHS:
            r = next((x for x in all_results if x["condition"] == cond_name and x["seq_length"] == sl), None)
            cols.append(f"{r['mean_ppl']:.2f}" if r else "N/A")
        print(f"{cond_name:<20} {cols[0]:>10} {cols[1]:>10} {cols[2]:>10}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "paper_results_d_perplexity.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
