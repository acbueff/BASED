#!/usr/bin/env python3
"""
Exact-match NIAH evaluation using teacher-forced scoring.

Instead of checking only the first generated token, this evaluates whether
the model would correctly produce ALL tokens of the secret code.

Method: append the full answer to the sequence, run a single forward pass,
check if argmax at each answer position matches the expected token. This
works identically for both HASTE (chunked) and raw base model conditions.

Metrics reported per trial:
  - first_token_correct: legacy metric (first digit only)
  - all_tokens_correct:  strict exact match (all 4 digits)
  - n_correct_tokens:    how many of 4 digits are correct (for partial credit)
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
from datasets import load_dataset

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer

# ============================================================
# Config
# ============================================================

CONTEXT_LENGTHS = [4096, 8192, 16384, 32768]
NUM_EXAMPLES = 20
DEPTHS = [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95]
CHUNK_SIZE = 2048


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(np.percentile(means, (1 + ci) / 2 * 100))


# ============================================================
# Randomized haystack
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


def build_haystack(tokenizer, target_len, rng):
    docs = _load_haystack_docs()
    doc = rng.choice(docs)
    all_ids = tokenizer.encode(doc, add_special_tokens=False)
    if len(all_ids) <= target_len:
        return all_ids[:target_len]
    start = rng.randint(0, len(all_ids) - target_len)
    return all_ids[start:start + target_len]


# ============================================================
# Teacher-forced NIAH evaluation — HASTE
# ============================================================

@torch.no_grad()
def evaluate_exactmatch_haste(model, tokenizer, context_lengths, num_examples,
                               depths, device, rng):
    trials = []
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    for ctx_len in context_lengths:
        for depth in depths:
            n_per = max(1, num_examples // len(depths))
            for trial_idx in range(n_per):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)
                answer_ids = tokenizer.encode(secret, add_special_tokens=False)

                haystack_ids = build_haystack(tokenizer, ctx_len, rng)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                # Include answer tokens for teacher-forced evaluation
                full_ids = full_ids[:ctx_len] + probe_ids + answer_ids
                needle_pos = (insert_pos, insert_pos + len(needle_ids))

                sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

                # Run HASTE chunked forward
                logits = _haste_forward_full(model, sequence, device, needle_pos, has_retainer)

                # Check each answer token position
                # The answer tokens are at the end: positions [-len(answer_ids):]
                # Logits at position i predict token at position i+1
                # So logits at position -(len(answer_ids)+1) predict the first answer token
                n_ans = len(answer_ids)
                first_token_pred = logits[-n_ans - 1, :].argmax(dim=-1).item()
                first_token_correct = int(first_token_pred == answer_ids[0])

                n_correct = 0
                per_token = []
                for j in range(n_ans):
                    # logits[p] predicts token at p+1; answer[j] is at -(n_ans-j)
                    pred = logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()
                    correct = int(pred == answer_ids[j])
                    n_correct += correct
                    per_token.append({"expected": answer_ids[j], "predicted": pred, "correct": correct})

                all_correct = int(n_correct == n_ans)

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "trial": trial_idx,
                    "secret": secret,
                    "first_token_correct": first_token_correct,
                    "all_tokens_correct": all_correct,
                    "n_correct_tokens": n_correct,
                    "n_answer_tokens": n_ans,
                    "per_token": per_token,
                })

    return trials


def _haste_forward_full(model, sequence, device, needle_positions, has_retainer):
    """Run HASTE chunked forward, return full logits tensor for the last chunk."""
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

    # Last chunk: no padding — forward_chunk handles variable lengths
    last_start = num_prefix_chunks * chunk_size
    last_chunk = sequence[:, last_start:]
    actual_len = last_chunk.shape[1]

    logits, state, loss_mask = model.forward_chunk(
        last_chunk, state, chunk_idx=num_prefix_chunks,
        retained_ids=retained_ids, retained_positions=retained_positions,
    )

    # Extract chunk-position logits (loss_mask=True marks chunk positions)
    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    real_logits = logits[0, chunk_positions[:actual_len], :]
    return real_logits


# ============================================================
# Teacher-forced NIAH evaluation — raw base model
# ============================================================

@torch.no_grad()
def evaluate_exactmatch_raw(base_model, tokenizer, context_lengths, num_examples,
                             depths, device, rng, mode="truncation"):
    trials = []
    for ctx_len in context_lengths:
        for depth in depths:
            n_per = max(1, num_examples // len(depths))
            for trial_idx in range(n_per):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)
                answer_ids = tokenizer.encode(secret, add_special_tokens=False)

                haystack_ids = build_haystack(tokenizer, ctx_len, rng)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids + answer_ids

                if mode == "truncation":
                    eval_ids = full_ids[-CHUNK_SIZE:]
                else:
                    eval_ids = full_ids[-32768:] if len(full_ids) > 32768 else full_ids

                input_tensor = torch.tensor(eval_ids, dtype=torch.long, device=device).unsqueeze(0)
                outputs = base_model(input_ids=input_tensor)
                logits = outputs.logits[0]  # (seq_len, vocab)

                n_ans = len(answer_ids)
                first_token_pred = logits[-n_ans - 1, :].argmax(dim=-1).item()
                first_token_correct = int(first_token_pred == answer_ids[0])

                n_correct = 0
                per_token = []
                for j in range(n_ans):
                    pred = logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()
                    correct = int(pred == answer_ids[j])
                    n_correct += correct
                    per_token.append({"expected": answer_ids[j], "predicted": pred, "correct": correct})

                all_correct = int(n_correct == n_ans)

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "trial": trial_idx,
                    "secret": secret,
                    "first_token_correct": first_token_correct,
                    "all_tokens_correct": all_correct,
                    "n_correct_tokens": n_correct,
                    "n_answer_tokens": n_ans,
                    "per_token": per_token,
                })

    return trials


# ============================================================
# Model factory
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
# Aggregation
# ============================================================

def aggregate(trials, metric="all_tokens_correct"):
    from collections import defaultdict
    by_length = defaultdict(list)
    all_scores = []
    for t in trials:
        by_length[t["ctx_len"]].append(t[metric])
        all_scores.append(t[metric])

    result = {}
    for ctx_len, scores in sorted(by_length.items()):
        key = f"niah_{ctx_len // 1024}k"
        result[key] = round(np.mean(scores), 4)
        lo, hi = bootstrap_ci(scores)
        result[f"{key}_ci"] = [round(lo, 4), round(hi, 4)]

    result["niah_overall"] = round(np.mean(all_scores), 4)
    lo, hi = bootstrap_ci(all_scores)
    result["niah_overall_ci"] = [round(lo, 4), round(hi, 4)]
    result["n"] = len(all_scores)
    return result


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("EXACT-MATCH NIAH EVALUATION")
    print("=" * 70)
    print(f"  Scoring: teacher-forced all-token exact match")
    print(f"  Lengths: {CONTEXT_LENGTHS}")
    print(f"  Depths: {DEPTHS}")
    print(f"  Examples per length: {NUM_EXAMPLES}")

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    # Load clean selector
    scorer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "checkpoints", "learned_token_scorer_clean.pt")
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype).eval()

    conditions = [
        {"name": "full_context", "type": "raw", "mode": "full_context"},
        {"name": "truncation", "type": "raw", "mode": "truncation"},
        {"name": "oracle_k256", "type": "haste", "strategy": "oracle", "k": 256, "m": 64},
        {"name": "learned_k256_clean", "type": "haste", "strategy": "learned", "k": 256, "m": 64},
        {"name": "learned_k1024_clean", "type": "haste", "strategy": "learned", "k": 1024, "m": 64},
        {"name": "retention_only_k256", "type": "haste", "strategy": "learned", "k": 256, "m": 1},
    ]

    all_results = {}
    all_trials = {}

    for cond in conditions:
        name = cond["name"]
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        t0 = time.time()

        eval_rng = random.Random(SEED + 42)

        if cond["type"] == "haste":
            model = make_haste_model(
                base_model, device, dtype,
                strategy=cond["strategy"], k=cond["k"],
                scorer=scorer, tokenizer=tokenizer,
                num_state_tokens=cond["m"],
            )
            trials = evaluate_exactmatch_haste(
                model, tokenizer, CONTEXT_LENGTHS, NUM_EXAMPLES,
                DEPTHS, device, eval_rng,
            )
            del model
            torch.cuda.empty_cache()
        else:
            trials = evaluate_exactmatch_raw(
                base_model, tokenizer, CONTEXT_LENGTHS, NUM_EXAMPLES,
                DEPTHS, device, eval_rng, mode=cond["mode"],
            )

        elapsed = time.time() - t0

        # Aggregate with both metrics
        agg_exact = aggregate(trials, "all_tokens_correct")
        agg_first = aggregate(trials, "first_token_correct")
        avg_correct = np.mean([t["n_correct_tokens"] / t["n_answer_tokens"] for t in trials])

        all_results[name] = {
            "exact_match": agg_exact,
            "first_token": agg_first,
            "avg_token_accuracy": round(avg_correct, 4),
            "elapsed_s": round(elapsed, 1),
        }
        all_trials[name] = trials

        print(f"  Exact-match:  {agg_exact['niah_overall']:.3f} CI={agg_exact['niah_overall_ci']}")
        print(f"  First-token:  {agg_first['niah_overall']:.3f} CI={agg_first['niah_overall_ci']}")
        print(f"  Avg tok acc:  {avg_correct:.3f}")
        for ctx_len in CONTEXT_LENGTHS:
            k = f"niah_{ctx_len//1024}k"
            print(f"    {ctx_len//1024}K: exact={agg_exact[k]:.3f} first={agg_first[k]:.3f}")
        print(f"  Time: {elapsed:.0f}s")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: EXACT MATCH vs FIRST TOKEN")
    print("=" * 70)
    header = f"{'Condition':<25} {'Exact':>7} {'First':>7} {'AvgTok':>7}  {'Exact 95% CI':>16}"
    print(header)
    print("-" * 70)
    for name, r in all_results.items():
        em = r["exact_match"]
        ft = r["first_token"]
        print(f"{name:<25} {em['niah_overall']:>7.3f} {ft['niah_overall']:>7.3f} "
              f"{r['avg_token_accuracy']:>7.3f}  [{em['niah_overall_ci'][0]:.3f}, {em['niah_overall_ci'][1]:.3f}]")

    # Save
    out_dir = os.path.dirname(os.path.dirname(__file__))
    results_path = os.path.join(out_dir, "paper_results_exactmatch.json")
    with open(results_path, "w") as f:
        json.dump({"results": all_results}, f, indent=2)
    print(f"\nResults saved to {results_path}")

    trials_path = os.path.join(out_dir, "paper_trials_exactmatch.json")
    with open(trials_path, "w") as f:
        json.dump(all_trials, f, indent=2)
    print(f"Per-trial results saved to {trials_path}")

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
