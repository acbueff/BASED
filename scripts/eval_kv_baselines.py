#!/usr/bin/env python3
"""
Faithful SnapKV and H2O KV-cache compression baselines.

These operate on the base model's native KV cache — no HASTE encoder,
accumulator, type embeddings, or re-encoding. Sequences are processed
chunk-by-chunk (matching HASTE's streaming protocol), with KV cache
pruned to a budget between chunks.

Evaluates on the same paired NIAH trials and PPL sequences as
eval_paired_clean_vs_lora.py (same seeds, same trial generation).

Usage:
    python scripts/eval_kv_baselines.py [--budgets 256,320]
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, generate_ppl_sequences,
    bootstrap_ci, build_result_summary,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048
NUM_CHUNKS = 4
NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))




# ── KV cache compression ──

def prune_kv_cache(cache, keep_indices):
    new_cache = DynamicCache()
    for layer_idx in range(len(cache.layers)):
        layer = cache.layers[layer_idx]
        new_cache.update(
            layer.keys[:, :, keep_indices, :].contiguous(),
            layer.values[:, :, keep_indices, :].contiguous(),
            layer_idx=layer_idx,
        )
    return new_cache


class KVCompressor:
    def reset(self):
        pass

    def compress(self, cache, attentions, budget, chunk_size):
        raise NotImplementedError


class SnapKVCompressor(KVCompressor):
    """SnapKV: score past positions by attention from an observation window,
    keep the top-k most-attended positions plus a recent window."""

    def __init__(self, observation_window=128, scoring_layers=2):
        self.obs_window = observation_window
        self.scoring_layers = scoring_layers

    def compress(self, cache, attentions, budget, chunk_size):
        """Returns (pruned_cache, keep_indices) or (cache, None) if no pruning."""
        cache_len = cache.get_seq_length()
        if cache_len <= budget:
            return cache, None

        device = attentions[0].device
        window = min(self.obs_window, chunk_size)
        n_protect = window
        n_select = budget - n_protect

        if n_select <= 0:
            keep = torch.arange(cache_len - window, cache_len, device=device)
            return prune_kv_cache(cache, keep), keep

        scores = torch.zeros(cache_len, device=device)
        for attn in attentions[-self.scoring_layers:]:
            obs = attn[0, :, -window:, :]  # (heads, window, kv_len)
            scores += obs.mean(dim=0).mean(dim=0)
        scores /= self.scoring_layers

        protect_start = cache_len - n_protect
        candidate_scores = scores[:protect_start]

        if len(candidate_scores) <= n_select:
            return cache, None

        _, top_k = candidate_scores.topk(n_select)
        top_k_sorted, _ = top_k.sort()
        protected = torch.arange(protect_start, cache_len, device=device)
        keep = torch.cat([top_k_sorted, protected])

        return prune_kv_cache(cache, keep), keep


class H2OCompressor(KVCompressor):
    """H2O (Heavy Hitter Oracle): cumulative attention scoring across chunks.
    Positions that accumulate the most attention mass are kept."""

    def __init__(self, recent_window=128):
        self.recent_window = recent_window
        self.cumulative = None

    def reset(self):
        self.cumulative = None

    def compress(self, cache, attentions, budget, chunk_size):
        """Returns (pruned_cache, keep_indices) or (cache, None) if no pruning."""
        cache_len = cache.get_seq_length()
        device = attentions[0].device

        if self.cumulative is None:
            self.cumulative = torch.zeros(cache_len, device=device)
        else:
            old_len = len(self.cumulative)
            if cache_len > old_len:
                self.cumulative = torch.cat([
                    self.cumulative,
                    torch.zeros(cache_len - old_len, device=device),
                ])

        for attn in attentions:
            per_pos = attn[0].sum(dim=0).sum(dim=0)  # (kv_len,)
            self.cumulative[:per_pos.shape[0]] += per_pos

        if cache_len <= budget:
            return cache, None

        window = min(self.recent_window, chunk_size)
        n_protect = window
        n_select = budget - n_protect

        if n_select <= 0:
            keep = torch.arange(cache_len - window, cache_len, device=device)
            self.cumulative = self.cumulative[keep]
            return prune_kv_cache(cache, keep), keep

        protect_start = cache_len - n_protect
        candidate_scores = self.cumulative[:protect_start]

        if len(candidate_scores) <= n_select:
            return cache, None

        _, top_k = candidate_scores.topk(n_select)
        top_k_sorted, _ = top_k.sort()
        protected = torch.arange(protect_start, cache_len, device=device)
        keep = torch.cat([top_k_sorted, protected])

        self.cumulative = self.cumulative[keep]
        return prune_kv_cache(cache, keep), keep


# ── Evaluation functions ──

@torch.no_grad()
def eval_niah_kv_compressed(model, trial, compressor, budget, device):
    """Returns (exact_match, needle_diagnostics)."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    needle_start, needle_end = trial["needle_pos"]
    needle_positions = set(range(needle_start, needle_end))

    seq = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = seq.shape[1]

    num_full = seq_len // CHUNK_SIZE
    remainder = seq_len % CHUNK_SIZE
    n_prefix = num_full if remainder > 0 else num_full - 1

    past_kv = None
    actual_pos = 0
    compressor.reset()

    position_map = torch.tensor([], dtype=torch.long, device=device)

    for c in range(n_prefix):
        chunk = seq[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        pos_ids = torch.arange(
            actual_pos, actual_pos + CHUNK_SIZE, device=device).unsqueeze(0)

        outputs = model(
            input_ids=chunk,
            position_ids=pos_ids,
            past_key_values=past_kv,
            use_cache=True,
            output_attentions=True,
        )

        past_kv = outputs.past_key_values
        new_positions = torch.arange(actual_pos, actual_pos + CHUNK_SIZE, device=device)
        position_map = torch.cat([position_map, new_positions])
        actual_pos += CHUNK_SIZE

        past_kv, keep_idx = compressor.compress(
            past_kv, outputs.attentions, budget, CHUNK_SIZE)
        if keep_idx is not None:
            position_map = position_map[keep_idx]

    surviving = set(position_map.cpu().tolist())
    retained_needle = needle_positions & surviving
    diag = {
        "any_needle_retained": len(retained_needle) > 0,
        "full_needle_retained": needle_positions <= surviving,
        "needle_retention_frac": len(retained_needle) / len(needle_positions),
        "needle_tokens_total": len(needle_positions),
        "needle_tokens_retained": len(retained_needle),
        "cache_size_final": len(surviving),
    }

    last_start = n_prefix * CHUNK_SIZE
    last_chunk = seq[:, last_start:]
    last_len = last_chunk.shape[1]
    pos_ids = torch.arange(
        actual_pos, actual_pos + last_len, device=device).unsqueeze(0)

    outputs = model(
        input_ids=last_chunk,
        position_ids=pos_ids,
        past_key_values=past_kv,
        use_cache=False,
        output_attentions=False,
    )

    logits = outputs.logits[0]
    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1, :].argmax(dim=-1).item() == answer_ids[j]
    )
    return int(n_correct == n_ans), diag


@torch.no_grad()
def eval_ppl_kv_compressed(model, seq_ids, compressor, budget, device):
    total_tokens = CHUNK_SIZE * (NUM_CHUNKS + 1)
    seq = seq_ids[:total_tokens]

    past_kv = None
    actual_pos = 0
    compressor.reset()

    for c in range(NUM_CHUNKS):
        chunk_ids = seq[c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        chunk = torch.tensor(chunk_ids, dtype=torch.long, device=device).unsqueeze(0)
        pos_ids = torch.arange(
            actual_pos, actual_pos + CHUNK_SIZE, device=device).unsqueeze(0)

        outputs = model(
            input_ids=chunk,
            position_ids=pos_ids,
            past_key_values=past_kv,
            use_cache=True,
            output_attentions=True,
        )

        past_kv = outputs.past_key_values
        actual_pos += CHUNK_SIZE

        past_kv, _ = compressor.compress(
            past_kv, outputs.attentions, budget, CHUNK_SIZE)

    eval_ids = seq[NUM_CHUNKS * CHUNK_SIZE:(NUM_CHUNKS + 1) * CHUNK_SIZE]
    eval_chunk = torch.tensor(eval_ids, dtype=torch.long, device=device).unsqueeze(0)
    pos_ids = torch.arange(
        actual_pos, actual_pos + CHUNK_SIZE, device=device).unsqueeze(0)

    outputs = model(
        input_ids=eval_chunk,
        position_ids=pos_ids,
        past_key_values=past_kv,
        use_cache=False,
        output_attentions=False,
    )

    logits = outputs.logits[0]
    shift_logits = logits[:-1].float()
    shift_targets = eval_chunk[0, 1:]

    loss = F.cross_entropy(shift_logits, shift_targets, reduction="mean")
    return loss.item()


@torch.no_grad()
def eval_niah_raw(model, trial, device, truncate=False):
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]

    if truncate:
        ids = full_ids[-CHUNK_SIZE:]
    else:
        ids = full_ids
        if len(ids) > 32768:
            return None

    seq = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(input_ids=seq)
    logits = outputs.logits[0]

    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1, :].argmax(dim=-1).item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


@torch.no_grad()
def eval_ppl_raw(model, seq_ids, device, truncate=False):
    total_tokens = CHUNK_SIZE * (NUM_CHUNKS + 1)
    seq = seq_ids[:total_tokens]

    if truncate:
        input_ids = seq[-CHUNK_SIZE:]
    else:
        input_ids = seq
        if len(input_ids) > 32768:
            input_ids = input_ids[-32768:]

    input_t = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(input_ids=input_t)
    logits = outputs.logits[0]

    eval_start = max(0, len(input_ids) - CHUNK_SIZE)
    eval_logits = logits[eval_start:-1].float()
    eval_targets = input_t[0, eval_start + 1:]

    loss = F.cross_entropy(eval_logits, eval_targets, reduction="mean")
    return loss.item()


# ── Main ──

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", type=str, default="256,320",
                        help="Comma-separated KV budgets")
    parser.add_argument("--niah-trials", type=int, default=5,
                        help="Trials per (context_len, depth) cell")
    parser.add_argument("--ppl-seqs", type=int, default=50)
    args = parser.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading PG19 documents...")
    docs = load_pg19_docs(tokenizer, num_docs=50, min_token_len=CHUNK_SIZE * NUM_CHUNKS)
    logger.info(f"Loaded {len(docs)} documents")

    niah_trials = generate_niah_trials(
        docs, tokenizer, seed=SEED, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    logger.info(f"Generated {len(niah_trials)} NIAH trials")

    ppl_seqs = generate_ppl_sequences(
        docs, seed=SEED + 99, n_seqs=args.ppl_seqs,
        total_tokens=CHUNK_SIZE * (NUM_CHUNKS + 1),
    )
    logger.info(f"Generated {len(ppl_seqs)} PPL sequences")

    logger.info("Loading base model (eager attention for output_attentions support)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    base_model.eval()

    results = {}

    # ── Raw baselines (full-context and truncation) ──
    logger.info("\n" + "=" * 60)
    logger.info("Computing raw baselines (full-context and truncation)...")

    t0 = time.time()
    full_niah = [eval_niah_raw(base_model, t, device, truncate=False) for t in niah_trials]
    full_niah = [s for s in full_niah if s is not None]
    full_ppl = [eval_ppl_raw(base_model, seq, device, truncate=False) for seq in ppl_seqs]
    elapsed = time.time() - t0

    by_len = defaultdict(list)
    for trial, score in zip(niah_trials, full_niah):
        by_len[trial["ctx_len"]].append(score)

    results["raw_full_context"] = {
        "niah": {
            "overall": round(np.mean(full_niah), 4),
            "ci": list(bootstrap_ci(full_niah)),
            "n": len(full_niah),
            "per_trial": full_niah,
            **{f"niah_{cl // 1024}k": round(np.mean(sc), 4)
               for cl, sc in sorted(by_len.items())},
        },
        "ppl": {
            "mean_loss": round(np.mean(full_ppl), 4),
            "std": round(np.std(full_ppl), 4),
            "perplexity": round(np.exp(np.mean(full_ppl)), 2),
            "n": len(full_ppl),
            "per_seq": [round(l, 6) for l in full_ppl],
        },
    }
    logger.info(f"  Full-context: NIAH={np.mean(full_niah):.3f}, "
                f"PPL loss={np.mean(full_ppl):.4f} ({elapsed:.0f}s)")

    t0 = time.time()
    trunc_niah = [eval_niah_raw(base_model, t, device, truncate=True) for t in niah_trials]
    trunc_ppl = [eval_ppl_raw(base_model, seq, device, truncate=True) for seq in ppl_seqs]
    elapsed = time.time() - t0

    by_len = defaultdict(list)
    for trial, score in zip(niah_trials, trunc_niah):
        by_len[trial["ctx_len"]].append(score)

    results["raw_truncation"] = {
        "niah": {
            "overall": round(np.mean(trunc_niah), 4),
            "ci": list(bootstrap_ci(trunc_niah)),
            "n": len(trunc_niah),
            "per_trial": trunc_niah,
            **{f"niah_{cl // 1024}k": round(np.mean(sc), 4)
               for cl, sc in sorted(by_len.items())},
        },
        "ppl": {
            "mean_loss": round(np.mean(trunc_ppl), 4),
            "std": round(np.std(trunc_ppl), 4),
            "perplexity": round(np.exp(np.mean(trunc_ppl)), 2),
            "n": len(trunc_ppl),
            "per_seq": [round(l, 6) for l in trunc_ppl],
        },
    }
    logger.info(f"  Truncation:   NIAH={np.mean(trunc_niah):.3f}, "
                f"PPL loss={np.mean(trunc_ppl):.4f} ({elapsed:.0f}s)")

    # ── KV compression baselines ──
    compressor_classes = {
        "snapkv": lambda: SnapKVCompressor(observation_window=128, scoring_layers=2),
        "h2o": lambda: H2OCompressor(recent_window=128),
    }

    for method_name, make_compressor in compressor_classes.items():
        for budget in budgets:
            condition = f"{method_name}_k{budget}"
            logger.info(f"\n{'=' * 60}")
            logger.info(f"Evaluating {condition}...")

            compressor = make_compressor()

            # NIAH
            t0 = time.time()
            niah_scores = []
            niah_diagnostics = []
            for i, trial in enumerate(niah_trials):
                score, diag = eval_niah_kv_compressed(
                    base_model, trial, compressor, budget, device)
                niah_scores.append(score)
                niah_diagnostics.append(diag)
                if (i + 1) % 25 == 0:
                    logger.info(f"  NIAH {i + 1}/{len(niah_trials)}: "
                                f"running EM={np.mean(niah_scores):.3f}")
            niah_time = time.time() - t0

            by_len = defaultdict(list)
            for trial, score in zip(niah_trials, niah_scores):
                by_len[trial["ctx_len"]].append(score)

            needle_diag_agg = {
                "any_needle_retained_frac": round(
                    np.mean([d["any_needle_retained"] for d in niah_diagnostics]), 4),
                "full_needle_retained_frac": round(
                    np.mean([d["full_needle_retained"] for d in niah_diagnostics]), 4),
                "mean_needle_retention_frac": round(
                    np.mean([d["needle_retention_frac"] for d in niah_diagnostics]), 4),
                "mean_needle_tokens_retained": round(
                    np.mean([d["needle_tokens_retained"] for d in niah_diagnostics]), 1),
                "mean_cache_size_final": round(
                    np.mean([d["cache_size_final"] for d in niah_diagnostics]), 1),
                "per_trial": niah_diagnostics,
            }

            niah_result = {
                "overall": round(np.mean(niah_scores), 4),
                "ci": list(bootstrap_ci(niah_scores)),
                "n": len(niah_scores),
                "per_trial": niah_scores,
                "needle_diagnostics": needle_diag_agg,
                **{f"niah_{cl // 1024}k": round(np.mean(sc), 4)
                   for cl, sc in sorted(by_len.items())},
            }

            logger.info(f"  NIAH: overall={niah_result['overall']:.3f} "
                        f"4k={niah_result.get('niah_4k', 0):.3f} "
                        f"8k={niah_result.get('niah_8k', 0):.3f} "
                        f"16k={niah_result.get('niah_16k', 0):.3f} "
                        f"({niah_time:.0f}s)")
            logger.info(f"  Needle retention: "
                        f"any={needle_diag_agg['any_needle_retained_frac']:.3f} "
                        f"full={needle_diag_agg['full_needle_retained_frac']:.3f} "
                        f"mean_frac={needle_diag_agg['mean_needle_retention_frac']:.3f}")

            # PPL
            t0 = time.time()
            ppl_losses = []
            for seq in ppl_seqs:
                loss = eval_ppl_kv_compressed(
                    base_model, seq, compressor, budget, device)
                ppl_losses.append(loss)
            ppl_time = time.time() - t0

            ppl_result = {
                "mean_loss": round(np.mean(ppl_losses), 4),
                "std": round(np.std(ppl_losses), 4),
                "ci": list(bootstrap_ci(ppl_losses)),
                "n": len(ppl_losses),
                "perplexity": round(np.exp(np.mean(ppl_losses)), 2),
                "per_seq": [round(l, 6) for l in ppl_losses],
            }

            logger.info(f"  PPL: loss={ppl_result['mean_loss']:.4f} "
                        f"ppl={ppl_result['perplexity']:.2f} ({ppl_time:.0f}s)")

            results[condition] = {"niah": niah_result, "ppl": ppl_result}

    # ── Summary ──
    logger.info(f"\n{'=' * 80}")
    logger.info("KV BASELINE RESULTS")
    logger.info(f"{'=' * 80}")
    logger.info(f"{'Condition':<25} {'NIAH':>6} {'4K':>6} {'8K':>6} {'16K':>6}  "
                f"{'PPL-Loss':>8} {'PPL':>8}")
    logger.info("-" * 75)

    for name in ["raw_full_context", "raw_truncation"] + [
        f"{m}_k{b}" for m in ["snapkv", "h2o"] for b in budgets
    ]:
        if name not in results:
            continue
        r = results[name]
        n = r.get("niah", {})
        p = r["ppl"]
        niah_str = f"{n['overall']:>6.3f}" if n else f"{'—':>6}"
        k4 = f"{n.get('niah_4k', 0):>6.3f}" if n else f"{'':>6}"
        k8 = f"{n.get('niah_8k', 0):>6.3f}" if n else f"{'':>6}"
        k16 = f"{n.get('niah_16k', 0):>6.3f}" if n else f"{'':>6}"
        logger.info(f"{name:<25} {niah_str} {k4} {k8} {k16}  "
                    f"{p['mean_loss']:>8.4f} {p['perplexity']:>8.2f}")

    logger.info(f"\n{'=' * 80}")
    logger.info("NEEDLE RETENTION DIAGNOSTICS")
    logger.info(f"{'=' * 80}")
    logger.info(f"{'Condition':<25} {'Any':>8} {'Full':>8} {'MeanFrac':>10} "
                f"{'MeanToks':>10} {'CacheSize':>10}")
    logger.info("-" * 75)
    for name in [f"{m}_k{b}" for m in ["snapkv", "h2o"] for b in budgets]:
        if name not in results:
            continue
        nd = results[name]["niah"].get("needle_diagnostics", {})
        if not nd:
            continue
        logger.info(f"{name:<25} "
                    f"{nd['any_needle_retained_frac']:>8.3f} "
                    f"{nd['full_needle_retained_frac']:>8.3f} "
                    f"{nd['mean_needle_retention_frac']:>10.3f} "
                    f"{nd['mean_needle_tokens_retained']:>10.1f} "
                    f"{nd['mean_cache_size_final']:>10.1f}")

    import datetime
    results["_meta"] = {
        "trial_generator": "evaluation.niah_trials",
        "seed": SEED,
        "budgets": budgets,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    out_path = os.path.join(ROOT, "paper_results_kv_baselines.json")
    existing = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        logger.info(f"Merging into existing {out_path} ({len(existing)} keys)")
    existing.update(results)
    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)
    logger.info(f"\nResults saved to {out_path} ({len(existing)} keys total)")


if __name__ == "__main__":
    main()
