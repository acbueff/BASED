#!/usr/bin/env python3
"""
P0 Fixes: Clean NIAH evaluation addressing review findings.

Fixes applied:
  1. Template contamination: retrains selector on CLEAN_TEMPLATES only
     (excludes all RULER-matching patterns)
  2. Missing baselines: adds truncation and full-context conditions
  3. Soft-state ablation: adds retention-only condition (m=1, no trained state)
  4. Randomized haystacks: samples from different PG19 documents per trial
  5. Per-trial logging + bootstrap CIs
  6. Exact-match generation sanity check on a subset

Conditions evaluated:
  - learned_k256_clean   : clean selector, k=256
  - learned_k1024_clean  : clean selector, k=1024
  - retention_only_k256  : clean selector, k=256, m=1 (no meaningful soft state)
  - oracle_k256          : knows needle position
  - surprise_k256        : NTP-loss scoring
  - uniform_k256         : every n-th token
  - no_retention         : soft state only (m=64, untrained), no buffer
  - truncation           : raw base model, last 2048 tokens
  - full_context         : raw base model, full sequence
"""

import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from training.train_selector import (
    CLEAN_TEMPLATES, NeedleDetectionDataset, extract_all_hidden_states,
    train_selector,
)

# ============================================================
# Config
# ============================================================

CONTEXT_LENGTHS = [4096, 8192, 16384, 32768]
NUM_EXAMPLES = 50
DEPTHS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHUNK_SIZE = 2048
EXACTMATCH_SUBSET = 10  # trials per length for generation-based sanity check


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    boot_means = np.array([
        np.mean(np.random.choice(arr, len(arr), replace=True))
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boot_means, (1 - ci) / 2 * 100))
    hi = float(np.percentile(boot_means, (1 + ci) / 2 * 100))
    return lo, hi


# ============================================================
# Randomized haystack builder
# ============================================================

_haystack_cache = None

def _load_haystack_docs(num_docs=20, min_len=50000):
    global _haystack_cache
    if _haystack_cache is not None:
        return _haystack_cache
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    docs = []
    for example in ds:
        if len(example["text"]) > min_len:
            docs.append(example["text"])
            if len(docs) >= num_docs:
                break
    _haystack_cache = docs
    return docs


def build_randomized_haystack(tokenizer, target_len, rng):
    """Build a haystack by sampling from a random PG19 document."""
    docs = _load_haystack_docs()
    doc = rng.choice(docs)
    all_ids = tokenizer.encode(doc, add_special_tokens=False)
    if len(all_ids) <= target_len:
        return all_ids[:target_len]
    max_start = len(all_ids) - target_len
    start = rng.randint(0, max_start)
    return all_ids[start:start + target_len]


# ============================================================
# NIAH evaluation — HASTE conditions
# ============================================================

@torch.no_grad()
def evaluate_niah_haste(model, tokenizer, context_lengths, num_examples,
                        depths, device, rng):
    """Evaluate NIAH with a HASTE model. Returns per-trial results."""
    trials = []
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    for ctx_len in context_lengths:
        for depth in depths:
            n_per_depth = max(1, num_examples // len(depths))
            for trial_idx in range(n_per_depth):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)

                haystack_ids = build_randomized_haystack(tokenizer, ctx_len, rng)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids
                needle_pos = (insert_pos, insert_pos + len(needle_ids))

                sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                pred_logits = _haste_forward(model, sequence, device, needle_pos, has_retainer)

                predicted = pred_logits.argmax(dim=-1).item()
                expected = tokenizer.encode(secret, add_special_tokens=False)[0]
                correct = int(predicted == expected)

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "trial": trial_idx,
                    "correct": correct,
                    "secret": secret,
                    "predicted_token": predicted,
                    "expected_token": expected,
                })

    return trials


def _haste_forward(model, sequence, device, needle_positions, has_retainer):
    """Run HASTE chunked forward, return logits at final position."""
    chunk_size = model.chunk_size
    seq_len = sequence.shape[1]
    state = model.init_state(batch_size=1, device=device)

    retained_ids = None
    retained_positions = None
    retained_scores = None

    if seq_len <= chunk_size:
        num_prefix_chunks = 0
    else:
        prefix_len = seq_len - chunk_size
        num_prefix_chunks = prefix_len // chunk_size

    for c_idx in range(num_prefix_chunks):
        chunk = sequence[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c_idx,
            retained_ids=retained_ids, retained_positions=retained_positions,
        )
        if has_retainer:
            needs_hidden = model.token_retainer.strategy in (
                "learned", "recon_error", "state_dissim", "span_recon",
                "leverage", "passage_anomaly",
            )
            chunk_hidden = model._extract_hidden_states(chunk) if needs_hidden else None
            new_ids, new_pos, new_sc = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c_idx * chunk_size,
                logits=logits, loss_mask=loss_mask,
                hidden_states=chunk_hidden, state=state,
                needle_positions=needle_positions,
            )
            retained_ids, retained_positions, retained_scores = model.token_retainer.merge_buffer(
                retained_ids, retained_positions, retained_scores,
                new_ids, new_pos, new_sc,
            )

    last_start = num_prefix_chunks * chunk_size
    last_chunk = sequence[:, last_start:]
    actual_len = last_chunk.shape[1]
    if actual_len < chunk_size:
        pad_len = chunk_size - actual_len
        last_chunk = torch.cat([
            last_chunk,
            torch.zeros(1, pad_len, dtype=torch.long, device=sequence.device),
        ], dim=1)

    logits, state, loss_mask = model.forward_chunk(
        last_chunk, state, chunk_idx=num_prefix_chunks,
        retained_ids=retained_ids, retained_positions=retained_positions,
    )

    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    if actual_len < chunk_size:
        target_pos = chunk_positions[actual_len - 1] if actual_len - 1 < len(chunk_positions) else chunk_positions[-1]
    else:
        target_pos = chunk_positions[-1]
    return logits[0, target_pos, :]


# ============================================================
# NIAH evaluation — raw base model (truncation / full_context)
# ============================================================

@torch.no_grad()
def evaluate_niah_raw(base_model, tokenizer, context_lengths, num_examples,
                      depths, device, rng, mode="truncation"):
    """Evaluate NIAH with raw base model (no HASTE). Returns per-trial results."""
    trials = []
    for ctx_len in context_lengths:
        for depth in depths:
            n_per_depth = max(1, num_examples // len(depths))
            for trial_idx in range(n_per_depth):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)

                haystack_ids = build_randomized_haystack(tokenizer, ctx_len, rng)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids

                if mode == "truncation":
                    # Last chunk_size tokens only (may not include needle)
                    eval_ids = full_ids[-CHUNK_SIZE:]
                else:
                    # Full sequence (up to 32K native window)
                    eval_ids = full_ids[-32768:] if len(full_ids) > 32768 else full_ids

                input_tensor = torch.tensor(eval_ids, dtype=torch.long, device=device).unsqueeze(0)
                outputs = base_model(input_ids=input_tensor)
                pred_logits = outputs.logits[0, -1, :]

                predicted = pred_logits.argmax(dim=-1).item()
                expected = tokenizer.encode(secret, add_special_tokens=False)[0]
                correct = int(predicted == expected)

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "trial": trial_idx,
                    "correct": correct,
                    "secret": secret,
                    "predicted_token": predicted,
                    "expected_token": expected,
                })

    return trials


# ============================================================
# Exact-match generation sanity check
# ============================================================

@torch.no_grad()
def exactmatch_sanity_check(base_model, tokenizer, device, rng,
                            n_per_length=10, max_new_tokens=10):
    """Generate full answer (not just first token) on a small subset.
    Compare first-token scoring vs exact-match scoring."""
    results = []
    for ctx_len in [4096, 8192]:
        for _ in range(n_per_length):
            secret = f"{rng.randint(1000, 9999)}"
            needle = f"The special code is {secret}."
            needle_ids = tokenizer.encode(needle, add_special_tokens=False)
            probe = "The special code is "
            probe_ids = tokenizer.encode(probe, add_special_tokens=False)

            haystack_ids = build_randomized_haystack(tokenizer, ctx_len, rng)
            depth = rng.uniform(0.1, 0.9)
            insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
            insert_pos = max(1, insert_pos)
            full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
            full_ids = full_ids[:ctx_len] + probe_ids

            input_tensor = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

            # First-token scoring
            outputs = base_model(input_ids=input_tensor)
            first_tok_pred = outputs.logits[0, -1, :].argmax(dim=-1).item()
            first_tok_expected = tokenizer.encode(secret, add_special_tokens=False)[0]
            first_tok_correct = int(first_tok_pred == first_tok_expected)

            # Generation-based exact match
            generated = base_model.generate(
                input_tensor, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=1.0,
            )
            gen_ids = generated[0, input_tensor.shape[1]:].tolist()
            gen_text = tokenizer.decode(gen_ids).strip()
            exact_match = int(gen_text.startswith(secret))

            results.append({
                "ctx_len": ctx_len,
                "depth": round(depth, 2),
                "secret": secret,
                "first_token_correct": first_tok_correct,
                "exact_match": exact_match,
                "generated_text": gen_text[:50],
            })

    return results


# ============================================================
# Model factories
# ============================================================

def make_haste_model(base_model, device, dtype, strategy, k=256,
                     scorer=None, tokenizer=None, num_state_tokens=64):
    haste = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=num_state_tokens,
        chunk_size=CHUNK_SIZE,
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


# ============================================================
# Aggregation helpers
# ============================================================

def aggregate_trials(trials):
    """Aggregate per-trial results into per-length and overall accuracy with CIs."""
    from collections import defaultdict
    by_length = defaultdict(list)
    all_scores = []
    for t in trials:
        by_length[t["ctx_len"]].append(t["correct"])
        all_scores.append(t["correct"])

    result = {}
    for ctx_len, scores in sorted(by_length.items()):
        key = f"niah_{ctx_len // 1024}k"
        result[key] = round(np.mean(scores), 4)
        lo, hi = bootstrap_ci(scores)
        result[f"{key}_ci"] = [round(lo, 4), round(hi, 4)]
        result[f"{key}_n"] = len(scores)

    result["niah_overall"] = round(np.mean(all_scores), 4)
    lo, hi = bootstrap_ci(all_scores)
    result["niah_overall_ci"] = [round(lo, 4), round(hi, 4)]
    result["niah_overall_n"] = len(all_scores)

    return result


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("P0 FIXES: Clean NIAH Evaluation")
    print("=" * 70)
    print(f"  Templates: CLEAN_TEMPLATES ({len(CLEAN_TEMPLATES)} templates, no RULER overlap)")
    print(f"  Lengths: {CONTEXT_LENGTHS}")
    print(f"  Depths: {DEPTHS}")
    print(f"  Examples per length: {NUM_EXAMPLES}")
    print(f"  Total trials per condition: {NUM_EXAMPLES * len(CONTEXT_LENGTHS)}")

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED + 7)  # separate RNG for haystack sampling

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ==================================================================
    # Phase 1: Retrain selector with CLEAN templates
    # ==================================================================
    print("\n" + "=" * 70)
    print("PHASE 1: Retrain selector (clean templates only)")
    print("=" * 70)

    print(f"\n  Training templates ({len(CLEAN_TEMPLATES)}):")
    for t in CLEAN_TEMPLATES:
        print(f"    - {t}")

    t0 = time.time()
    import random as py_random
    py_random.seed(SEED)
    dataset = NeedleDetectionDataset(
        tokenizer, num_examples=2000, chunk_size=CHUNK_SIZE,
        needle_prob=0.8, max_needles_per_chunk=3,
        templates=CLEAN_TEMPLATES,
    )
    n_with_needles = sum(1 for ex in dataset.examples if ex["labels"].sum() > 0)
    n_needle_tokens = sum(ex["labels"].sum().item() for ex in dataset.examples)
    print(f"\n  Generated {len(dataset)} chunks, {n_with_needles} with needles, "
          f"{n_needle_tokens:.0f} needle tokens ({n_needle_tokens / (len(dataset) * CHUNK_SIZE) * 100:.1f}%)")
    print(f"  Data generation: {time.time() - t0:.1f}s")

    print("\n  Loading base model for hidden state extraction...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    extraction_layer = base_model.config.num_hidden_layers
    hidden_states, labels = extract_all_hidden_states(
        base_model, dataset, extraction_layer, batch_size=8, device=device,
    )
    print(f"  Hidden states: {hidden_states.shape}, extraction layer: {extraction_layer}")
    print(f"  Extraction time: {time.time() - t0:.1f}s")

    del base_model
    torch.cuda.empty_cache()

    print("\n  Training MLP selector...")
    t0 = time.time()
    hidden_dim = hidden_states.shape[-1]
    scorer, best_f1 = train_selector(
        hidden_states, labels, hidden_dim,
        num_epochs=30, lr=1e-3, pos_weight=50.0, device=device,
    )
    print(f"  Best val F1: {best_f1:.4f}")
    print(f"  Training time: {time.time() - t0:.1f}s")

    save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    clean_scorer_path = os.path.join(save_dir, "learned_token_scorer_clean.pt")
    torch.save(scorer.state_dict(), clean_scorer_path)
    print(f"  Saved to {clean_scorer_path}")

    del hidden_states, labels
    torch.cuda.empty_cache()

    # ==================================================================
    # Phase 2: Evaluate all conditions
    # ==================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Evaluate all conditions")
    print("=" * 70)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(clean_scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype).eval()

    conditions = [
        # HASTE conditions
        {"name": "learned_k256_clean", "type": "haste", "strategy": "learned", "k": 256, "m": 64},
        {"name": "learned_k1024_clean", "type": "haste", "strategy": "learned", "k": 1024, "m": 64},
        {"name": "retention_only_k256", "type": "haste", "strategy": "learned", "k": 256, "m": 1},
        {"name": "oracle_k256", "type": "haste", "strategy": "oracle", "k": 256, "m": 64},
        {"name": "surprise_k256", "type": "haste", "strategy": "surprise", "k": 256, "m": 64},
        {"name": "uniform_k256", "type": "haste", "strategy": "uniform", "k": 256, "m": 64},
        {"name": "no_retention", "type": "haste", "strategy": "no_retention", "k": 0, "m": 64},
        # Raw base model conditions
        {"name": "truncation", "type": "raw", "mode": "truncation"},
        {"name": "full_context", "type": "raw", "mode": "full_context"},
    ]

    all_results = {}
    all_trials = {}

    for cond in conditions:
        name = cond["name"]
        print(f"\n  {'='*55}")
        print(f"  Condition: {name}")
        print(f"  {'='*55}")
        t0 = time.time()

        # Use a fresh RNG seeded deterministically per condition
        # so each condition sees the same haystack sequence
        eval_rng = random.Random(SEED + 42)

        if cond["type"] == "haste":
            model = make_haste_model(
                base_model, device, dtype,
                strategy=cond["strategy"], k=cond["k"],
                scorer=scorer, tokenizer=tokenizer,
                num_state_tokens=cond["m"],
            )
            trials = evaluate_niah_haste(
                model, tokenizer, CONTEXT_LENGTHS, NUM_EXAMPLES,
                DEPTHS, device, eval_rng,
            )
            del model
            torch.cuda.empty_cache()
        else:
            trials = evaluate_niah_raw(
                base_model, tokenizer, CONTEXT_LENGTHS, NUM_EXAMPLES,
                DEPTHS, device, eval_rng, mode=cond["mode"],
            )

        elapsed = time.time() - t0
        agg = aggregate_trials(trials)

        all_results[name] = {**agg, "elapsed_s": round(elapsed, 1)}
        all_trials[name] = trials

        print(f"    Overall: {agg['niah_overall']:.3f} "
              f"CI=[{agg['niah_overall_ci'][0]:.3f}, {agg['niah_overall_ci'][1]:.3f}]")
        for ctx_len in CONTEXT_LENGTHS:
            key = f"niah_{ctx_len // 1024}k"
            print(f"    {ctx_len//1024}K: {agg[key]:.3f} "
                  f"CI=[{agg[f'{key}_ci'][0]:.3f}, {agg[f'{key}_ci'][1]:.3f}]")
        print(f"    Time: {elapsed:.0f}s")

    # ==================================================================
    # Phase 3: Exact-match generation sanity check
    # ==================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: Exact-match generation sanity check (full_context baseline)")
    print("=" * 70)

    em_rng = random.Random(SEED + 99)
    em_results = exactmatch_sanity_check(
        base_model, tokenizer, device, em_rng,
        n_per_length=EXACTMATCH_SUBSET,
    )
    first_tok_acc = np.mean([r["first_token_correct"] for r in em_results])
    exact_match_acc = np.mean([r["exact_match"] for r in em_results])
    print(f"  First-token accuracy: {first_tok_acc:.3f}")
    print(f"  Exact-match accuracy: {exact_match_acc:.3f}")
    print(f"  Agreement: {np.mean([r['first_token_correct'] == r['exact_match'] for r in em_results]):.3f}")

    if abs(first_tok_acc - exact_match_acc) > 0.15:
        print(f"  WARNING: >15% gap between first-token and exact-match scoring!")
    else:
        print(f"  OK: first-token and exact-match scoring are consistent.")

    # ==================================================================
    # Phase 4: Summary and save
    # ==================================================================
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    header = f"{'Condition':<25} {'4K':>8} {'8K':>8} {'16K':>8} {'32K':>8} {'Overall':>8}  {'95% CI':>16}"
    print(header)
    print("-" * len(header))
    for name, agg in all_results.items():
        cols = [agg.get(f"niah_{l//1024}k", float('nan')) for l in CONTEXT_LENGTHS]
        ci = agg["niah_overall_ci"]
        print(f"{name:<25} {cols[0]:>8.3f} {cols[1]:>8.3f} {cols[2]:>8.3f} {cols[3]:>8.3f} "
              f"{agg['niah_overall']:>8.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]")

    # Save everything
    out_dir = os.path.dirname(os.path.dirname(__file__))

    results_path = os.path.join(out_dir, "paper_results_p0_clean.json")
    with open(results_path, "w") as f:
        json.dump({
            "config": {
                "context_lengths": CONTEXT_LENGTHS,
                "num_examples_per_length": NUM_EXAMPLES,
                "depths": DEPTHS,
                "clean_templates": CLEAN_TEMPLATES,
                "seed": SEED,
                "clean_scorer_f1": best_f1,
            },
            "results": all_results,
            "exactmatch_sanity": {
                "first_token_accuracy": round(first_tok_acc, 4),
                "exact_match_accuracy": round(exact_match_acc, 4),
                "details": em_results,
            },
        }, f, indent=2)
    print(f"\nAggregated results saved to {results_path}")

    trials_path = os.path.join(out_dir, "paper_trials_p0_clean.json")
    with open(trials_path, "w") as f:
        json.dump(all_trials, f, indent=2)
    print(f"Per-trial results saved to {trials_path}")

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
