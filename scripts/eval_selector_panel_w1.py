#!/usr/bin/env python3
"""
W1 / O1 pre-registered selector-swap panel.

Resolves O1 (does the architecture matter, or just the supervision?): holds the HASTE pipeline
fixed (k=256, re-encode through 14 layers, two_lane_lora_r4 checkpoint) and swaps ONLY
`TokenRetainer.strategy`, so any spread is attributable to selection, not architecture.

Pre-registered design ratified in REV_2026-06-21_01_o1-supervision-ablation__methods__r3 (`ship`):
  - supervised:               learned
  - upper bound:              oracle
  - serious label-free        ner, passage_anomaly, span_recon, leverage   <- the W1 comparators
    (the McNemar test family):                                                (learned must beat EACH)
  - NTP diagnostic:           surprise            (excluded from the test family; weak by F1)
  - existing heuristics:      recent, random, uniform, attn_snapkv, attn_h2o (diagnostic continuity)
  - 3 trial-sampling seeds:   42, 137, 2024       (single LoRA-r4 checkpoint — only ONE r4 ckpt exists;
                              the seeds vary NIAH/PPL trial sampling, giving paired-test robustness, W8)

This script ONLY produces data: per-trial EM arrays (for paired McNemar), needle-retention
diagnostics, EM | full-needle-retention, PPL, and a full-context NIAH reference per trial (the
>full-context circularity flag). The statistics (Holm McNemar, permutation, delta-rule) live in
scripts/analyze_w1_panel.py so the test is reproducible from the artifact alone.

Usage:
    python scripts/eval_selector_panel_w1.py                 # full: seeds 42,137,2024; n_per=10 (150/seed)
    python scripts/eval_selector_panel_w1.py --smoke         # 1 seed, n_per=1, subset of selectors
    python scripts/eval_selector_panel_w1.py --seeds 42 --niah-per 2 --selectors learned,ner,oracle
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION
from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, generate_ppl_sequences,
    eval_teacher_forcing, bootstrap_ci,
)
# Reuse the validated pipeline from the original selector-swap producer rather than reimplement it.
from scripts.eval_selector_swap import (
    CHUNK_SIZE, NUM_CHUNKS, NIAH_CONTEXT_LENGTHS, NIAH_DEPTHS,
    load_base_model, build_haste, eval_niah_with_diagnostics, eval_ppl_haste,
    eval_ppl_raw, eval_ppl_trunc, compute_chunked_attn_scores,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# Selector conditions. `attn_method` != None routes through the external-scores diagnostic pass;
# everything else routes through TokenRetainer.score_and_select (internal scoring).
# `family` tags the role in the W1 test (see analyze_w1_panel.py): 'supervised', 'oracle',
# 'serious_labelfree' (the McNemar family), or 'diagnostic' (excluded from the family).
ALL_CONDITIONS = [
    {"name": "learned",         "strategy": "learned",          "attn_method": None,     "family": "supervised"},
    {"name": "oracle",          "strategy": "oracle",           "attn_method": None,     "family": "oracle"},
    {"name": "ner",             "strategy": "ner",              "attn_method": None,     "family": "serious_labelfree"},
    {"name": "passage_anomaly", "strategy": "passage_anomaly",  "attn_method": None,     "family": "serious_labelfree"},
    {"name": "span_recon",      "strategy": "span_recon",       "attn_method": None,     "family": "serious_labelfree"},
    {"name": "leverage",        "strategy": "leverage",         "attn_method": None,     "family": "serious_labelfree"},
    {"name": "surprise",        "strategy": "surprise",         "attn_method": None,     "family": "diagnostic"},
    {"name": "recent",          "strategy": "recent",           "attn_method": None,     "family": "diagnostic"},
    {"name": "random",          "strategy": "random",           "attn_method": None,     "family": "diagnostic"},
    {"name": "uniform",         "strategy": "uniform",          "attn_method": None,     "family": "diagnostic"},
    {"name": "attn_snapkv",     "strategy": "external_scores",  "attn_method": "snapkv", "family": "diagnostic"},
    {"name": "attn_h2o",        "strategy": "external_scores",  "attn_method": "h2o",    "family": "diagnostic"},
]

# ── O11: generic-supervision control (residual W1). Ratified `ship` per
# REV_2026-06-24_09_o11-generic-supervision-control__methods__r2 (REQ_…_09; rebuttal REBUT_…__methods).
# These arms reuse strategy="learned" — so hidden-state extraction + top-k=256 selection are the SAME
# code path and only the loaded WEIGHTS differ — but carry an explicit `scorer_ckpt` so build_haste loads
# the GENERIC scorer, not clean.pt (fail-closed hash assert in eval_selector_swap.build_haste, REQ §3(iv)).
# OPT-IN via --o11 and ALWAYS appended after the 12 F21 arms, so the ratified F21 panel/verdict stays
# byte-unchanged (REQ §5). s42 = primary headline; s137/s2024 = training-seed robustness annex (REQ §6).
O11_GENERIC_CONDITIONS = [
    {"name": "learned_generic",       "strategy": "learned", "attn_method": None, "family": "supervised_generic", "scorer_ckpt": "learned_token_scorer_generic.pt"},
    {"name": "learned_generic_s137",  "strategy": "learned", "attn_method": None, "family": "supervised_generic", "scorer_ckpt": "learned_token_scorer_generic_s137.pt"},
    {"name": "learned_generic_s2024", "strategy": "learned", "attn_method": None, "family": "supervised_generic", "scorer_ckpt": "learned_token_scorer_generic_s2024.pt"},
]

DEFAULT_SEEDS = [42, 137, 2024]

# Leak-free split convention (F17): LoRA trained on PG19 `train`, selector on `validation`, eval on
# `test` — three disjoint splits. `test` matches the canonical F5/RULER eval scripts. Made explicit
# here (rather than relying on the niah_trials default) for provenance, per code-review REQ 2026-06-22_01.
EVAL_SPLIT = "test"


def recency_scores_for_trial(trial, device):
    """Per-chunk recency scores (higher position = higher score), matching eval_selector_swap."""
    prefix_end = max(0, (len(trial["full_ids"]) - CHUNK_SIZE) // CHUNK_SIZE) * CHUNK_SIZE
    out = []
    for c in range(prefix_end // CHUNK_SIZE):
        out.append(torch.arange(c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE,
                                dtype=torch.float, device=device).unsqueeze(0))
    return out


def recency_scores_for_ppl(seq, device):
    n_chunks = len(seq) // CHUNK_SIZE
    out = []
    for c in range(n_chunks - 1):
        out.append(torch.arange(c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE,
                                dtype=torch.float, device=device).unsqueeze(0))
    return out


def run_seed(seed, conditions, n_per, ppl_seqs_n, docs, tokenizer, lora_ckpt, lora_rank, device, dtype):
    """Run every condition for one trial-sampling seed. Returns the per-seed result dict."""
    logger.info(f"\n########## SEED {seed} ##########")
    torch.manual_seed(seed)          # reproducibility for the `random` selector (torch.rand_like)
    niah_trials = generate_niah_trials(
        docs, tokenizer, seed=seed, n_per=n_per,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    ppl_seqs = generate_ppl_sequences(
        docs, seed=seed + 99, n_seqs=ppl_seqs_n,
        total_tokens=CHUNK_SIZE * (NUM_CHUNKS + 1),
    )
    logger.info(f"  {len(niah_trials)} NIAH trials, {len(ppl_seqs)} PPL seqs")
    trial_ctx = [t["ctx_len"] for t in niah_trials]

    # ---- Full-context NIAH reference (base model, teacher-forced) — the >full-context flag ----
    logger.info("  Full-context NIAH reference (SDPA base)...")
    base_sdpa = load_base_model(device, dtype, eager=False)
    full_ctx_em = [eval_teacher_forcing(base_sdpa, t, device) for t in niah_trials]
    raw_full_losses = [eval_ppl_raw(base_sdpa, s, device) for s in ppl_seqs]
    raw_trunc_losses = [eval_ppl_trunc(base_sdpa, s, device) for s in ppl_seqs]
    del base_sdpa; torch.cuda.empty_cache()

    # ---- Precompute attention scores only if an attn-based condition is present ----
    need_attn = {c["attn_method"] for c in conditions if c["attn_method"]}
    niah_attn = {m: [] for m in need_attn}
    ppl_attn = {m: [] for m in need_attn}
    if need_attn:
        logger.info(f"  Precomputing attention scores (eager): {sorted(need_attn)}")
        base_eager = load_base_model(device, dtype, eager=True)
        for m in need_attn:
            for t in niah_trials:
                pe = max(0, (len(t["full_ids"]) - CHUNK_SIZE) // CHUNK_SIZE) * CHUNK_SIZE
                pre = t["full_ids"][:pe]
                niah_attn[m].append(compute_chunked_attn_scores(base_eager, pre, device, method=m) if pre else [])
            for s in ppl_seqs:
                nch = len(s) // CHUNK_SIZE
                pre = s[:(nch - 1) * CHUNK_SIZE]
                ppl_attn[m].append(compute_chunked_attn_scores(base_eager, pre, device, method=m) if pre else [])
        del base_eager; torch.cuda.empty_cache()

    seed_result = {
        "_trial_ctx_len": trial_ctx,
        "_full_context_niah_em": full_ctx_em,
        "raw_full_context": {"ppl": {"mean_loss": round(float(np.mean(raw_full_losses)), 4),
                                     "perplexity": round(float(np.exp(np.mean(raw_full_losses))), 2)}},
        "raw_truncation": {"ppl": {"mean_loss": round(float(np.mean(raw_trunc_losses)), 4),
                                   "perplexity": round(float(np.exp(np.mean(raw_trunc_losses))), 2)}},
    }

    for cond in conditions:
        name, strategy, attn_method = cond["name"], cond["strategy"], cond["attn_method"]
        logger.info(f"  --- selector: {name} ---")
        base_model = load_base_model(device, dtype)              # fresh base per condition (PEFT hygiene, DEC9)
        build_strategy = "random" if strategy in ("external_scores", "recent") else strategy
        model = build_haste(base_model, device, dtype, tokenizer,
                            ckpt_path=lora_ckpt, lora_rank=lora_rank, strategy=build_strategy,
                            scorer_ckpt=cond.get("scorer_ckpt"))  # None for F21 arms → clean.pt (REQ §3(iv))
        if strategy in ("external_scores", "recent"):
            model.token_retainer.strategy = strategy

        # NIAH (per-trial)
        em_arr, full_ret_arr, any_ret_arr, frac_arr = [], [], [], []
        for i, t in enumerate(niah_trials):
            if attn_method:                     attn = niah_attn[attn_method][i]
            elif strategy == "recent":          attn = recency_scores_for_trial(t, device)
            else:                               attn = None
            em, diag = eval_niah_with_diagnostics(model, t, device, attn)
            em_arr.append(int(em))
            full_ret_arr.append(bool(diag["full_needle_retained"]))
            any_ret_arr.append(bool(diag["any_needle_retained"]))
            frac_arr.append(float(diag["needle_retention_frac"]))

        # PPL (per-trial)
        ppl_arr = []
        for i, s in enumerate(ppl_seqs):
            if attn_method:                     attn = ppl_attn[attn_method][i]
            elif strategy == "recent":          attn = recency_scores_for_ppl(s, device)
            else:                               attn = None
            ppl_arr.append(eval_ppl_haste(model, s, device, attn))

        em_np = np.array(em_arr); fr_np = np.array(full_ret_arr)
        by_len = defaultdict(list)
        for cl, e in zip(trial_ctx, em_arr):
            by_len[cl].append(e)
        n_full = int(fr_np.sum())
        em_given_full = float(em_np[fr_np].mean()) if n_full > 0 else None

        seed_result[name] = {
            "family": cond["family"],
            "per_trial_em": em_arr,                     # 0/1 — the paired-McNemar input
            "per_trial_full_retained": [int(x) for x in full_ret_arr],
            "per_trial_ppl_loss": [round(float(x), 5) for x in ppl_arr],
            "niah": {
                "overall": round(float(em_np.mean()), 4),
                "ci": [round(x, 4) for x in bootstrap_ci(em_arr)],
                "n": len(em_arr),
                **{f"niah_{cl // 1024}k": round(float(np.mean(v)), 4) for cl, v in sorted(by_len.items())},
            },
            "needle_diagnostics": {
                "any_retained_pct": round(float(np.mean(any_ret_arr)) * 100, 1),
                "full_retained_pct": round(float(np.mean(full_ret_arr)) * 100, 1),
                "mean_retention_frac": round(float(np.mean(frac_arr)), 4),
            },
            "em_given_full_retention": (round(em_given_full, 4) if em_given_full is not None else None),
            "n_full_retained": n_full,
            "ppl": {
                "mean_loss": round(float(np.mean(ppl_arr)), 4),
                "perplexity": round(float(np.exp(np.mean(ppl_arr))), 2),
                "n": len(ppl_arr),
            },
        }
        # O11 only: persist per-trial needle-token recall for the §3(vi) overlap gate. Omitted on a default
        # F21 run so the ratified F21 panel artifact keeps its exact pre-O11 schema (REV_…_10 r2 MAJOR).
        if any(c.get("scorer_ckpt") for c in conditions):
            seed_result[name]["per_trial_retention_frac"] = [round(float(x), 5) for x in frac_arr]
        logger.info(f"      EM={em_np.mean():.3f}  full_ret={n_full}/{len(fr_np)}  "
                    f"EM|full={em_given_full}  ppl={np.exp(np.mean(ppl_arr)):.2f}")
        del model, base_model; torch.cuda.empty_cache()

    return seed_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--niah-per", type=int, default=10, help="trials per (ctx_len, depth) cell; 10 -> 150/seed")
    ap.add_argument("--ppl-seqs", type=int, default=50)
    ap.add_argument("--lora-rank", type=int, default=4)
    ap.add_argument("--selectors", type=str, default="", help="comma list to subset; default all 12")
    ap.add_argument("--num-docs", type=int, default=50)
    ap.add_argument("--out", type=str, default="paper_results_w1_selector_panel.json")
    ap.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    ap.add_argument("--smoke", action="store_true", help="1 seed, n_per=1, subset (learned,ner,leverage,oracle,surprise)")
    ap.add_argument("--o11", action="store_true",
                    help="append the O11 generic-supervision arms (REQ_2026-06-24_09); routes to "
                         "paper_results_o11_selector_panel.json so the ratified F21 artifact is untouched")
    args = ap.parse_args()

    if args.smoke:
        seeds = [42]; args.niah_per = 1; args.ppl_seqs = 4
        sel = (["learned", "learned_generic", "oracle"] if args.o11
               else ["learned", "ner", "leverage", "oracle", "surprise"])
        if args.out == "paper_results_w1_selector_panel.json":
            args.out = ("paper_results_o11_selector_panel_SMOKE.json" if args.o11
                        else "paper_results_w1_selector_panel_SMOKE.json")   # never clobber the full-run artifact
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        sel = [s for s in args.selectors.split(",") if s.strip()] or None

    # O11 arms are OPT-IN and appended AFTER the 12 F21 arms (REQ §5). Default run = pure F21, byte-identical.
    pool = list(ALL_CONDITIONS) + (O11_GENERIC_CONDITIONS if args.o11 else [])
    conditions = pool if not sel else [c for c in pool if c["name"] in sel]
    if not conditions:
        raise SystemExit(f"no conditions matched --selectors={args.selectors}")
    has_generic = any(c.get("scorer_ckpt") for c in conditions)
    if args.o11 and not has_generic:
        raise SystemExit("--o11 set but no generic arm in the selection (--selectors excluded them)")
    # Route O11 runs to their own file — keyed on actual generic-arm presence (consistent with the _meta
    # gate below), so the ratified F21 artifact is never clobbered (REQ §5).
    if has_generic and args.out == "paper_results_w1_selector_panel.json":
        args.out = "paper_results_o11_selector_panel.json"
    # Append-invariance guard (REQ §5): every generic arm must come strictly AFTER all 12 F21 arms, so the
    # F21 rows' global-RNG consumption (random/oracle/recent) is unperturbed and reproduces bit-identically.
    f21_names = {c["name"] for c in ALL_CONDITIONS}
    f21_pos = [i for i, c in enumerate(conditions) if c["name"] in f21_names]
    gen_pos = [i for i, c in enumerate(conditions) if c["name"] not in f21_names]
    if gen_pos and f21_pos and min(gen_pos) < max(f21_pos):
        raise SystemExit("O11 append-invariance violated: generic arms must be appended AFTER all F21 arms")

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    out_path = os.path.join(ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")
    docs = load_pg19_docs(tokenizer, num_docs=args.num_docs, split=EVAL_SPLIT)
    lora_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_lora_r{args.lora_rank}.pt")
    if not os.path.exists(lora_ckpt):
        raise SystemExit(f"missing LoRA checkpoint: {lora_ckpt}")

    t_start = time.time()
    by_seed = {}
    for seed in seeds:
        by_seed[str(seed)] = run_seed(seed, conditions, args.niah_per, args.ppl_seqs,
                                      docs, tokenizer, lora_ckpt, args.lora_rank, device, dtype)

    def _sha(name):
        p = os.path.join(ROOT, "checkpoints", name)
        if not os.path.exists(p):
            return None
        import hashlib
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    o11_arms = [c["name"] for c in conditions if c.get("scorer_ckpt")]
    # Keep a default (F21) run's cli_args byte-identical to the pre-O11 artifact: drop the new --o11 flag
    # from the persisted meta unless it was actually used (so hash-pinning of the ratified F21 JSON holds).
    _cli = vars(args).copy()
    if not args.o11:
        _cli.pop("o11", None)
    out = {
        "by_seed": by_seed,
        "_meta": {
            "experiment": ("O11 generic-supervision control (extends the W1 selector-swap panel)" if o11_arms
                           else "W1 selector-swap panel (O1 resolution)"),
            "ratified_by": ("REV_2026-06-24_09_o11-generic-supervision-control__methods__r2" if o11_arms
                            else "REV_2026-06-21_01_o1-supervision-ablation__methods__r3"),
            "backend_haste": "sdpa", "backend_attn_scoring": "eager",
            "lora_checkpoint": f"two_lane_lora_r{args.lora_rank}.pt (single checkpoint; seeds vary trial sampling)",
            "pg19_eval_split": EVAL_SPLIT,
            "split_hygiene": "lora=train, selector=validation, eval=test (3 disjoint splits; leak-free per F17)",
            "cli_args": _cli,
            "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown",
            "k_retained": 256, "reencode_layers": 14,
            "trial_seeds": seeds, "niah_per_cell": args.niah_per,
            "niah_total_per_seed": args.niah_per * len(NIAH_CONTEXT_LENGTHS) * len(NIAH_DEPTHS),
            "ppl_seqs_per_seed": args.ppl_seqs,
            "context_lengths": NIAH_CONTEXT_LENGTHS, "depths": NIAH_DEPTHS,
            "selectors": [c["name"] for c in conditions],
            "trial_generator": "evaluation.niah_trials",
            "base_model": BASE_MODEL_ID, "precision": PRECISION,
            "elapsed_sec": round(time.time() - t_start, 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "Data only. Statistics (Holm McNemar, permutation, delta-rule) in scripts/analyze_w1_panel.py.",
        },
    }
    # O11-only provenance — added ONLY when generic arms are present, so a default (F21) run's _meta is
    # byte-identical to before (the experiment/ratified_by ternaries already revert for the default run).
    if o11_arms:
        out["_meta"]["o11_generic_arms"] = o11_arms
        out["_meta"]["scorer_ckpts"] = {c["name"]: {"path": c["scorer_ckpt"], "sha256": _sha(c["scorer_ckpt"])}
                                        for c in conditions if c.get("scorer_ckpt")}
        out["_meta"]["clean_scorer_sha256"] = _sha("learned_token_scorer_clean.pt")
        out["_meta"]["o11_stats_script"] = "scripts/analyze_o11_panel.py (NOT analyze_w1_panel.py)"
    out_path = os.path.join(ROOT, args.out)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"\nSaved {out_path}  ({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()
