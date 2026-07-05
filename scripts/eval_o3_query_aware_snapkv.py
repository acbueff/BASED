#!/usr/bin/env python3
"""
O3 / W4 — query-aware SnapKV control (offline upper bound).

Bounds the headline KV-cache SnapKV claim by asking: is SnapKV's needle-eviction
failure (F11) an artifact of *query-blind* evaluation? We compare, on the SAME
paired NIAH trials and the SAME budgets:

  QB  query_blind_snapkv        : the shipped baseline (scores from the trailing
                                  128 tokens of each prefix chunk; probe never seen).
  QA  query_aware_offline_snapkv: SnapKV's favorable, published-style upper bound —
                                  a single offline pass scores historical KV by the
                                  attention FROM the probe span (the question, with
                                  the gold answer EXCLUDED), keeps top-k historical
                                  (+ recent window), then reads the answer.
  HASTE lora_both               : the canonical learned selector, same trials.

Design ratified `per REV_2026-06-23_07_o3-query-aware-snapkv__methods__r2` (ship).
Pre-registered (BEFORE any number): primary budgets k in {256,320}; endpoints
  Δ_QA−QB = EM_QA − EM_QB, Δ_HASTE−QA = EM_HASTE − EM_QA, full-needle-retention
  difference, gap-closure = (EM_QA−EM_QB)/(EM_HASTE−EM_QB); paired bootstrap 95% CIs
  + Holm-corrected McNemar across the primary budgets; materiality μ=0.05 EM / 5pp
  retention; δ=0.05. HEADLINE-ROBUST iff upper-CI(Δ_QA−QB) < μ AND lower-CI(Δ_HASTE−QA)
  > δ. Single seed 42 (matches the seed-42 comparator artifacts) -> a seed-42 bound.

Budget convention (stamped in _meta): k counts retained HISTORICAL positions only;
the probe/observation suffix is NOT charged to k, identical for QB and QA.

Usage (ml env, force IPv4 handled in niah_trials.load_pg19_docs):
    python scripts/eval_o3_query_aware_snapkv.py --niah-trials 10 --budgets 256,320 \
        --out paper_results_o3_query_aware_snapkv.json
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)   # sibling script imports
sys.path.insert(0, _ROOT)   # repo-root modules (constants, evaluation, models)

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from evaluation.niah_trials import (  # noqa: E402
    load_pg19_docs, generate_niah_trials, bootstrap_ci,
    PG19_EVAL_SPLIT, PG19_TRAIN_SPLIT,
)
# Reuse the shipped query-blind SnapKV machinery verbatim (the QB arm IS the baseline).
from eval_kv_baselines import (  # noqa: E402
    SnapKVCompressor, eval_niah_kv_compressed, prune_kv_cache,
    CHUNK_SIZE, NIAH_CONTEXT_LENGTHS, NIAH_DEPTHS,
)
# Reuse the canonical HASTE eval (lora_both) verbatim.
from eval_haste_eager import load_base_model, build_haste, eval_niah_trial  # noqa: E402

from transformers.cache_utils import DynamicCache  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

OBS_RECENT_WINDOW = 128   # matches SnapKVCompressor(observation_window=128)
SCORING_LAYERS = 2        # matches SnapKVCompressor(scoring_layers=2)


@torch.no_grad()
def eval_niah_qa_offline_snapkv(model, trial, budget, device,
                                scoring_layers=SCORING_LAYERS,
                                recent_window=OBS_RECENT_WINDOW):
    """Query-aware OFFLINE SnapKV upper bound on one NIAH trial.

    Differs from the query-blind baseline ONLY in the scoring source: historical
    KV positions are scored by attention FROM the probe span (gold answer excluded),
    in a single offline pass. Budget/recent-window/readout are identical to QB.
    Returns (exact_match, needle_diagnostics).
    """
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    probe_ids = trial["probe_ids"]
    needle_start, needle_end = trial["needle_pos"]
    needle_positions = set(range(needle_start, needle_end))

    n_ans = len(answer_ids)
    n_probe = len(probe_ids)
    H = len(full_ids) - n_ans - n_probe          # historical region = [0, H)
    assert H > 0, "trial too short for probe/answer overhead"
    # Sanity: the probe span sits immediately before the answer, gold excluded below.

    hist_ids = torch.tensor(full_ids[:H], dtype=torch.long, device=device).unsqueeze(0)
    probe_t = torch.tensor(full_ids[H:H + n_probe], dtype=torch.long, device=device).unsqueeze(0)

    # 1) Build historical KV over [0, H) chunk-by-chunk (no attentions; no compression yet).
    past_kv = DynamicCache()
    pos = 0
    for c in range(0, H, CHUNK_SIZE):
        chunk = hist_ids[:, c:c + CHUNK_SIZE]
        clen = chunk.shape[1]
        pos_ids = torch.arange(pos, pos + clen, device=device).unsqueeze(0)
        out = model(input_ids=chunk, position_ids=pos_ids,
                    past_key_values=past_kv, use_cache=True, output_attentions=False)
        past_kv = out.past_key_values
        pos += clen

    # 2) Preview pass: forward the PROBE span (the query; gold answer NOT included),
    #    capture attention FROM probe rows over the historical keys [0, H).
    probe_pos_ids = torch.arange(H, H + n_probe, device=device).unsqueeze(0)
    out = model(input_ids=probe_t, position_ids=probe_pos_ids,
                past_key_values=past_kv, use_cache=True, output_attentions=True)
    attentions = out.attentions  # tuple[layer] -> (1, heads, n_probe, H+n_probe)

    scores = torch.zeros(H, device=device)
    for attn in attentions[-scoring_layers:]:
        obs = attn[0, :, :, :H]            # (heads, n_probe, H) — query-aware: rows ARE the probe
        scores += obs.mean(dim=0).mean(dim=0)
    scores /= scoring_layers

    # 3) Select keep = top-(budget - recent_window) historical by score + recent_window
    #    most-recent historical positions. k counts HISTORICAL positions only (convention).
    if budget >= H:
        keep = torch.arange(H, device=device)
    else:
        n_recent = min(recent_window, H)
        n_select = max(0, budget - n_recent)
        recent = torch.arange(H - n_recent, H, device=device)
        cand_scores = scores[:H - n_recent]
        if n_select > 0 and cand_scores.numel() > 0:
            n_select = min(n_select, cand_scores.numel())
            top = cand_scores.topk(n_select).indices
            keep = torch.cat([top, recent]).sort().values
        else:
            keep = recent

    # 4) Prune to kept historical positions (this drops the preview's probe KV, since
    #    all keep indices are < H), then read the answer with the SAME readout as QB.
    pruned = prune_kv_cache(past_kv, keep)
    surviving = set(keep.cpu().tolist())
    retained_needle = needle_positions & surviving
    diag = {
        "any_needle_retained": len(retained_needle) > 0,
        "full_needle_retained": needle_positions <= surviving,
        "needle_retention_frac": len(retained_needle) / max(1, len(needle_positions)),
        "needle_tokens_total": len(needle_positions),
        "needle_tokens_retained": len(retained_needle),
        "cache_size_final": len(surviving),
    }

    # Readout: feed [probe + answer], positions continue from H (original rope positions).
    read_ids = torch.tensor(full_ids[H:H + n_probe + n_ans],
                            dtype=torch.long, device=device).unsqueeze(0)
    read_pos = torch.arange(H, H + n_probe + n_ans, device=device).unsqueeze(0)
    out = model(input_ids=read_ids, position_ids=read_pos,
                past_key_values=pruned, use_cache=False, output_attentions=False)
    logits = out.logits[0]
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1, :].argmax(dim=-1).item() == answer_ids[j]
    )
    return int(n_correct == n_ans), diag


def _rec(em, diag, trial):
    """Per-trial record (DEC9): every persisted aggregate is derivable from these."""
    r = {"em": int(em), "ctx_len": int(trial["ctx_len"]), "depth": float(trial["depth"])}
    if diag is not None:
        r.update({
            "full_needle_retained": bool(diag["full_needle_retained"]),
            "any_needle_retained": bool(diag["any_needle_retained"]),
            "needle_retention_frac": round(float(diag["needle_retention_frac"]), 4),
            "needle_tokens_retained": int(diag["needle_tokens_retained"]),
            "needle_tokens_total": int(diag["needle_tokens_total"]),
            "cache_size_final": int(diag["cache_size_final"]),
        })
    return r


def _arm_from_records(records):
    """Build an arm summary with EVERY aggregate derived from per-trial records."""
    em = [r["em"] for r in records]
    by = defaultdict(list)
    for r in records:
        by[r["ctx_len"]].append(r["em"])
    out = {
        "overall": round(float(np.mean(em)), 4),
        "ci": list(bootstrap_ci(em)), "n": len(em),
        "per_trial": em,
        "by_ctx_len": {str(cl): round(float(np.mean(v)), 4) for cl, v in sorted(by.items())},
        "per_trial_records": records,
    }
    if records and "full_needle_retained" in records[0]:
        out["full_needle_retention"] = round(
            float(np.mean([1.0 if r["full_needle_retained"] else 0.0 for r in records])), 4)
        out["any_needle_retention"] = round(
            float(np.mean([1.0 if r["any_needle_retained"] else 0.0 for r in records])), 4)
        out["per_trial_full_retained"] = [bool(r["full_needle_retained"]) for r in records]
    return out


def mcnemar_exact_p(a, b):
    """Exact two-sided McNemar (binomial) on discordant pairs a (QA win) / b (QB win)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvals_named):
    """Holm-Bonferroni. Input list[(name, p)] -> dict name -> p_adj."""
    m = len(pvals_named)
    order = sorted(pvals_named, key=lambda x: x[1])
    adj, prev = {}, 0.0
    for rank, (name, p) in enumerate(order):
        v = min(1.0, (m - rank) * p)
        v = max(v, prev)        # enforce monotonicity
        adj[name] = v
        prev = v
    return adj


def paired_diff_ci(arr_a, arr_b, n_boot=2000):
    """Bootstrap 95% CI of mean(arr_a - arr_b) over paired trials."""
    diffs = [a - b for a, b in zip(arr_a, arr_b)]
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot)
    return float(np.mean(diffs)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niah-trials", type=int, default=10, help="trials per (ctx,depth) cell")
    ap.add_argument("--budgets", type=str, default="256,320", help="primary budgets, comma-sep")
    ap.add_argument("--rank", type=int, default=4, help="HASTE LoRA rank (canonical=4)")
    ap.add_argument("--out", type=str, default="paper_results_o3_query_aware_snapkv.json")
    ap.add_argument("--force", action="store_true", help="overwrite existing --out")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    out_path = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"refusing to clobber {out_path} (use --force)")

    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading tokenizer + PG19 docs...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    docs = load_pg19_docs(tok, num_docs=50, min_token_len=CHUNK_SIZE * 4,
                          split=PG19_EVAL_SPLIT)

    # ONE paired trial set (seed=SEED=42) used by QB, QA, and HASTE -> exact pairing.
    trials = generate_niah_trials(
        docs, tok, seed=SEED, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    n = len(trials)
    logger.info(f"Generated {n} paired NIAH trials (seed={SEED})")

    results = {"_arms": {}, "attention_impl": "eager"}

    # ---- SnapKV arms (QB + QA) on the base model ----
    base = load_base_model(device, dtype)
    for budget in budgets:
        logger.info(f"\n=== budget k={budget}: query-blind (QB) ===")
        qb_recs = []
        t0 = time.time()
        for t in trials:
            em, d = eval_niah_kv_compressed(base, t, SnapKVCompressor(), budget, device)
            qb_recs.append(_rec(em, d, t))
        qb_arm = _arm_from_records(qb_recs)
        logger.info(f"  QB k={budget}: EM={qb_arm['overall']:.4f} "
                    f"full-ret={qb_arm['full_needle_retention']:.3f} ({time.time()-t0:.0f}s)")

        logger.info(f"=== budget k={budget}: query-aware-offline (QA) ===")
        qa_recs = []
        t0 = time.time()
        for t in trials:
            em, d = eval_niah_qa_offline_snapkv(base, t, budget, device)
            qa_recs.append(_rec(em, d, t))
        qa_arm = _arm_from_records(qa_recs)
        logger.info(f"  QA k={budget}: EM={qa_arm['overall']:.4f} "
                    f"full-ret={qa_arm['full_needle_retention']:.3f} ({time.time()-t0:.0f}s)")

        results["_arms"][f"k{budget}"] = {
            "query_blind_snapkv": qb_arm,
            "query_aware_offline_snapkv": qa_arm,
        }
    del base
    torch.cuda.empty_cache()

    # ---- HASTE arm (canonical lora_both) on the SAME trials ----
    logger.info("\n=== HASTE lora_both (same trials) ===")
    base = load_base_model(device, dtype)
    lora_ckpt = os.path.join(_ROOT, "checkpoints", f"two_lane_lora_r{args.rank}.pt")
    haste = build_haste(base, device, dtype, tok, ckpt_path=lora_ckpt,
                        lora_rank=args.rank, use_two_lane=True)
    t0 = time.time()
    haste_recs = [_rec(eval_niah_trial(haste, t, device), None, t) for t in trials]
    haste_arm = _arm_from_records(haste_recs)
    logger.info(f"  HASTE EM={haste_arm['overall']:.4f} ({time.time()-t0:.0f}s)")
    results["_arms"]["haste_lora_both"] = haste_arm
    del haste, base
    torch.cuda.empty_cache()

    # ---- Pre-registered decision statistics ----
    MU, DELTA = 0.05, 0.05
    stats = {"materiality_mu": MU, "delta": DELTA, "primary_budgets": budgets, "per_budget": {}}
    mcnemar_named = []
    for budget in budgets:
        arm = results["_arms"][f"k{budget}"]
        qa = arm["query_aware_offline_snapkv"]["per_trial"]
        qb = arm["query_blind_snapkv"]["per_trial"]
        ha = results["_arms"]["haste_lora_both"]["per_trial"]
        d_qa_qb, lo1, hi1 = paired_diff_ci(qa, qb)
        d_h_qa, lo2, hi2 = paired_diff_ci(ha, qa)
        # QA-vs-QB discordants (does query-awareness rescue SnapKV?)
        qa_win = sum(1 for x, y in zip(qa, qb) if x == 1 and y == 0)
        qb_win = sum(1 for x, y in zip(qa, qb) if x == 0 and y == 1)
        p_qa_qb = mcnemar_exact_p(qa_win, qb_win)
        # HASTE-vs-QA discordants (does HASTE beat even the favorable QA upper bound?)
        h_win = sum(1 for x, y in zip(ha, qa) if x == 1 and y == 0)
        qa_win2 = sum(1 for x, y in zip(ha, qa) if x == 0 and y == 1)
        p_h_qa = mcnemar_exact_p(h_win, qa_win2)
        mcnemar_named.append((f"qa_vs_qb_k{budget}", p_qa_qb))
        mcnemar_named.append((f"haste_vs_qa_k{budget}", p_h_qa))
        qa_ret = arm["query_aware_offline_snapkv"]["full_needle_retention"]
        qb_ret = arm["query_blind_snapkv"]["full_needle_retention"]
        denom = (np.mean(ha) - np.mean(qb))
        gap_closure = float((np.mean(qa) - np.mean(qb)) / denom) if abs(denom) > 1e-9 else None
        stats["per_budget"][f"k{budget}"] = {
            "EM_QB": round(float(np.mean(qb)), 4), "EM_QA": round(float(np.mean(qa)), 4),
            "EM_HASTE": round(float(np.mean(ha)), 4),
            "delta_QA_minus_QB": {"mean": round(d_qa_qb, 4), "ci95": [round(lo1, 4), round(hi1, 4)]},
            "delta_HASTE_minus_QA": {"mean": round(d_h_qa, 4), "ci95": [round(lo2, 4), round(hi2, 4)]},
            "full_retention_QB": qb_ret, "full_retention_QA": qa_ret,
            "full_retention_diff_QA_minus_QB": round(qa_ret - qb_ret, 4),
            "gap_closure_fraction": (round(gap_closure, 4) if gap_closure is not None else None),
            "mcnemar_QA_vs_QB": {"discordant": {"QA_win": qa_win, "QB_win": qb_win},
                                  "p_raw": round(p_qa_qb, 6)},
            "mcnemar_HASTE_vs_QA": {"discordant": {"HASTE_win": h_win, "QA_win": qa_win2},
                                     "p_raw": round(p_h_qa, 6)},
        }
    # Holm across ALL paired McNemar tests (QA-vs-QB and HASTE-vs-QA at every budget).
    holm_adj = holm(mcnemar_named)
    for name, padj in holm_adj.items():
        if name.startswith("qa_vs_qb_"):
            stats["per_budget"][name[len("qa_vs_qb_"):]]["mcnemar_QA_vs_QB"]["p_holm"] = round(padj, 6)
        elif name.startswith("haste_vs_qa_"):
            stats["per_budget"][name[len("haste_vs_qa_"):]]["mcnemar_HASTE_vs_QA"]["p_holm"] = round(padj, 6)

    # Verdict per pre-registered rule (evaluated per primary budget; ROBUST iff all hold).
    robust = True
    for budget in budgets:
        s = stats["per_budget"][f"k{budget}"]
        cond_qa = (s["delta_QA_minus_QB"]["ci95"][1] < MU) and \
                  (s["full_retention_diff_QA_minus_QB"] < 0.05)
        cond_haste = s["delta_HASTE_minus_QA"]["ci95"][0] > DELTA
        s["headline_robust_at_budget"] = bool(cond_qa and cond_haste)
        robust = robust and cond_qa and cond_haste
    stats["verdict"] = "HEADLINE-ROBUST" if robust else "HEADLINE-QUALIFIED-OR-MIXED"
    results["_stats"] = stats

    results["_meta"] = {
        "open_question": "O3", "weakness": "W4",
        "design_ratified_by": "REV_2026-06-23_07_o3-query-aware-snapkv__methods__r2",
        "arms": ["query_blind_snapkv", "query_aware_offline_snapkv", "haste_lora_both"],
        "query_aware": True,
        "query_aware_arm_is_offline_upper_bound": True,
        "obs_window": "probe_span (question tokens; gold answer EXCLUDED)",
        "budget_convention": "k = retained HISTORICAL positions only; probe/obs suffix not charged to k",
        "scoring_layers": SCORING_LAYERS, "recent_window": OBS_RECENT_WINDOW,
        "backend": "eager", "attn_implementation": "eager",
        "trial_generator": "evaluation.niah_trials", "seed": SEED,
        "pg19_eval_split": PG19_EVAL_SPLIT,
        "split_hygiene": (f"eval on PG19 '{PG19_EVAL_SPLIT}'; HASTE trained on "
                          f"'{PG19_TRAIN_SPLIT}' (F17 leak-free)"),
        "seed_note": "single seed 42 -> a seed-42 bound on seed-42 comparator artifacts",
        "niah_trials_per_cell": args.niah_trials, "n_trials": n,
        "context_lengths": NIAH_CONTEXT_LENGTHS, "depths": NIAH_DEPTHS,
        "budgets": budgets, "haste_rank": args.rank,
        "decision_rule": "ROBUST iff upper-CI(Δ_QA−QB)<μ AND Δfull-ret<5pp AND lower-CI(Δ_HASTE−QA)>δ; μ=δ=0.05",
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nVERDICT: {stats['verdict']}")
    logger.info(f"Saved {out_path}")


if __name__ == "__main__":
    main()
