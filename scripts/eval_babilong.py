#!/usr/bin/env python3
"""BABILong evaluation for HASTE — PAPER-GRADE writer (<=32K), dual-background by construction.

BABILong (Kuratov et al., 2024) embeds bAbI reasoning tasks (Weston et al., 2015 — 1..N
supporting-fact chains, i.e. "hops") in long background text. The published BABILong ships a
*single* PG19 background, but DEC12 / O10(b) require the comparison to run on PG19 **and** a
predeclared non-PG19 background, **symmetric across all methods** — so a HASTE-only gain that
vanishes off-PG19 is reportable as contamination, not a win.

This writer therefore builds BABILong-style examples *by construction* with a swappable
background (evaluation/long_context_common.py: `pg19` vs `non_pg19`), which is the only way to
satisfy the dual-background control symmetrically. The dual-background stamp is MANDATORY and the
writer **FAILS CLOSED** if either background is missing (fix #4 / REV_2026-06-22_06 MAJOR):
`background` (pg19/non_pg19), corpus id/split, doc ids / selection keys, and the selection seed
are required `_meta` AND per-trial fields.

Scope (DEC12): **<=32K only**. 64K/128K/256K and BABILong-1M are out of scale at 1.5B.

Reuses the RULER condition evaluators (full/truncation/HASTE/SnapKV/BM25/SBERT/LLMLingua) and the
W1 writer, so the artifact matches the ratified contract with per-example hop/task scores.

Usage:
    python scripts/eval_babilong.py --out paper_results_babilong.json
    python scripts/eval_babilong.py --tasks qa1,qa2 --lengths 4096,16384,32768
    python scripts/eval_babilong.py --smoke --offline      # tiny, no network, both backgrounds
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.paper_artifact import (
    git_commit, now_iso, resolve_out_path, write_artifact, rederive_check,
)
from evaluation.long_context_common import (
    BACKGROUNDS, load_background_docs, slice_background, insert_sentences,
)
from scripts.eval_ruler_official import (
    DEVICE, DTYPE, BASE_MODEL_ID, CHUNK_SIZE,
    HASTE_K_RETAINED, HASTE_STATE_TOKENS, HASTE_REENCODE_LAYERS,
    SNAPKV_BUDGET, SNAPKV_WINDOW, RETRIEVAL_TOP_K, RETRIEVAL_CHUNK_SIZE, LLMLINGUA_TARGET_TOKEN,
    run_truncation, run_full_context, run_bm25, run_sbert, run_snapkv, run_llmlingua, run_haste,
    load_haste,
)

HASTE_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_BACKGROUNDS = ("pg19", "non_pg19")     # both mandatory — fail closed if either missing
DEFAULT_TASKS = "qa1,qa2"
DEFAULT_LENGTHS = [4096, 16384, 32768]          # <=32K only (DEC12)
DEFAULT_CONDITIONS = "truncation,full,haste"
DEFAULT_SEEDS = [42, 137, 2024]
MAX_GEN = 16
BASE_CONDS = ("truncation", "full", "bm25", "sbert", "snapkv")

NAMES = ["Mary", "John", "Sandra", "Daniel", "Bill", "Fred"]
PLACES = ["kitchen", "garden", "office", "bathroom", "hallway", "bedroom"]
OBJECTS = ["apple", "football", "milk", "book", "key", "box"]
HOPS = {"qa1": 1, "qa2": 2}


# ── bAbI task construction (guaranteed-solvable, deterministic per seed) ──

def _make_qa1(rng):
    """Single supporting fact (1 hop): the queried person's location."""
    target = NAMES[int(rng.integers(len(NAMES)))]
    answer = PLACES[int(rng.integers(len(PLACES)))]
    facts = []
    n_distract = int(rng.integers(3, 7))
    for _ in range(n_distract):
        nm = NAMES[int(rng.integers(len(NAMES)))]
        pl = PLACES[int(rng.integers(len(PLACES)))]
        if nm == target:
            continue
        facts.append(f"{nm} moved to the {pl}.")
    facts.append(f"{target} moved to the {answer}.")   # only fact about target
    question = f"Where is {target}?"
    return facts, question, answer, "qa1"


def _make_qa2(rng):
    """Two supporting facts (2 hops): where the object is, via who holds it."""
    target_obj = OBJECTS[int(rng.integers(len(OBJECTS)))]
    holder = NAMES[int(rng.integers(len(NAMES)))]
    answer = PLACES[int(rng.integers(len(PLACES)))]
    facts = []
    n_distract = int(rng.integers(3, 7))
    for _ in range(n_distract):
        nm = NAMES[int(rng.integers(len(NAMES)))]
        pl = PLACES[int(rng.integers(len(PLACES)))]
        if nm == holder:
            continue
        facts.append(f"{nm} moved to the {pl}.")
    facts.append(f"{holder} moved to the {answer}.")        # supporting fact 1
    facts.append(f"{holder} picked up the {target_obj}.")   # supporting fact 2
    question = f"Where is the {target_obj}?"
    return facts, question, answer, "qa2"


TASK_BUILDERS = {"qa1": _make_qa1, "qa2": _make_qa2}


# Stable per-background seed offset (NOT hash() — string hashing is randomized per process).
# Used ONLY for the background-slice RNG, never for the bAbI payload (see build_payloads).
BG_SEED_OFFSET = {"pg19": 0, "non_pg19": 100000}


def build_payloads(tasks, lengths, n_per, seed):
    """Generate the bAbI payloads ONCE, background-independently (REV_2026-06-23_01 F4).

    The same (facts, question, answer) is later inserted into BOTH backgrounds, so a PG19-vs-non-PG19
    difference is attributable to the background alone, not to different facts. `payload_id` pairs the
    two background instances of one payload for the paired contamination test.
    """
    rng = np.random.default_rng(seed)            # background-INDEPENDENT
    payloads = []
    pid = 0
    for task in tasks:
        builder = TASK_BUILDERS[task]
        for ctx_len in lengths:
            for _ in range(n_per):
                facts, question, answer, tname = builder(rng)
                payloads.append({
                    "payload_id": pid, "task": tname, "hops": HOPS[tname],
                    "ctx_len": ctx_len, "facts": facts, "question": question, "answer": answer,
                })
                pid += 1
    return payloads


def build_trials_for_background(payloads, background, bg_docs, tokenizer, seed):
    """Insert each (identical) payload into a slice of ONE background. Only the slice/positions vary."""
    rng = np.random.default_rng(seed + BG_SEED_OFFSET[background])
    trials = []
    for pl in payloads:
        base, doc_id, start = slice_background(bg_docs, pl["ctx_len"], rng)
        fact_id_lists = [tokenizer.encode(" " + f + " ", add_special_tokens=False)
                         for f in pl["facts"]]
        combined, positions = insert_sentences(base, fact_id_lists, rng)
        combined = combined[:pl["ctx_len"]]
        q_ids = tokenizer.encode("\nQuestion: " + pl["question"] + "\nAnswer:",
                                 add_special_tokens=False)
        trials.append({
            "full_ids": list(combined) + list(q_ids),
            "query_ids": list(q_ids),
            "ctx_len": pl["ctx_len"], "task": pl["task"], "hops": pl["hops"],
            "answers": [pl["answer"]], "background": background,
            "payload_id": pl["payload_id"], "doc_id": doc_id,
            "selection": {"payload_id": pl["payload_id"], "doc_start": start,
                          "insert_positions": positions, "facts": pl["facts"],
                          "question": pl["question"]},
        })
    return trials


def babi_score(prediction, answers):
    p = prediction.lower()
    return 1.0 if any(str(a).lower() in p for a in answers) else 0.0


def make_records(trials, evaluator_out, condition, seed, bg_meta):
    records = []
    for t, eo in zip(trials, evaluator_out):
        pred = eo["prediction"]
        bg = t["background"]
        rec = {
            "trial_index": t["trial_index"],
            "task": t["task"],
            "condition": condition,
            "ctx_len": t["ctx_len"],
            "hops": t["hops"],
            "background": bg,                       # top-level for grouping
            "payload_id": t["payload_id"],         # pairs pg19 vs non_pg19 for the paired test
            "gold": t["answers"],
            "prediction": pred,
            "score": babi_score(pred, t["answers"]),
            "metric": "babi_qa_em",
            "corpus": {                            # mandatory dual-background stamp (fix #4)
                "dataset_id": bg_meta[bg]["dataset_id"],
                "config": t["task"],
                "split": bg_meta[bg]["split"],
                "background": bg,
                "doc_id": t["doc_id"],
                "selection_key": t["selection"],
                "selection_seed": seed,
                "source": bg_meta[bg]["source"],
            },
            "seed": seed,
            "n_input_tokens": eo.get("n_input_tokens"),
        }
        if "input_capped" in eo:
            rec["input_capped"] = eo["input_capped"]
        records.append(rec)
    return records


def _run_condition(cond, model, tokenizer, trials, max_input_tokens):
    if cond == "truncation":
        return run_truncation(model, tokenizer, trials, MAX_GEN)
    if cond == "full":
        return run_full_context(model, tokenizer, trials, MAX_GEN, max_input_tokens)
    if cond == "bm25":
        return run_bm25(model, tokenizer, trials, MAX_GEN)
    if cond == "sbert":
        return run_sbert(model, tokenizer, trials, MAX_GEN)
    if cond == "snapkv":
        return run_snapkv(model, tokenizer, trials, MAX_GEN, max_input_tokens=max_input_tokens)
    raise ValueError(cond)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=str, default=DEFAULT_TASKS, help=f"subset of {sorted(HOPS)}")
    p.add_argument("--lengths", type=str, default=",".join(map(str, DEFAULT_LENGTHS)),
                   help="context lengths, <=32768 only (DEC12)")
    p.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    p.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--n-per", type=int, default=10, help="trials per (task, length, background)")
    p.add_argument("--non-pg19-dataset", type=str, default=None,
                   help="override the predeclared non-PG19 background dataset id")
    p.add_argument("--max-input-tokens", type=int, default=0,
                   help="cap full-context/SnapKV inputs (0 = no cap)")
    p.add_argument("--offline", action="store_true",
                   help="offline synthetic backgrounds (both pg19+non_pg19); smoke only")
    p.add_argument("--out", type=str, default="paper_results_babilong.json")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="tiny: 1 seed, n_per=1, qa1+qa2, 4K, truncation,full,haste")
    args = p.parse_args()

    if args.smoke:
        args.seeds = "42"; args.n_per = 1; args.lengths = "4096"; args.tasks = "qa1,qa2"
        if args.conditions == DEFAULT_CONDITIONS:
            args.conditions = "truncation,full,haste"
        if args.out == "paper_results_babilong.json":
            args.out = "paper_results_babilong_SMOKE.json"

    if args.non_pg19_dataset:
        BACKGROUNDS["non_pg19"]["dataset_id"] = args.non_pg19_dataset

    tasks = [t for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in TASK_BUILDERS]
    if bad:
        raise SystemExit(f"unknown task(s) {bad}; available {sorted(TASK_BUILDERS)}")
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    too_long = [x for x in lengths if x > 32768]
    if too_long:
        raise SystemExit(f"lengths {too_long} exceed the 32K ceiling (DEC12) — not in scope")
    conditions = [c for c in args.conditions.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_path = resolve_out_path(args.out, args.force)

    print(f"BABILong paper-grade  tasks={tasks}  lengths={lengths}")
    print(f"  backgrounds={list(REQUIRED_BACKGROUNDS)} (BOTH mandatory)  conditions={conditions}")
    print(f"  seeds={seeds}  offline={args.offline}")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    # ── Load BOTH backgrounds; fail closed if either is missing or empty (fix #4) ──
    bg_docs, bg_meta = {}, {}
    for bg in REQUIRED_BACKGROUNDS:
        spec = BACKGROUNDS[bg]
        docs = load_background_docs(bg, tokenizer, num_docs=6,
                                    min_token_len=max(lengths) + 512,
                                    offline=args.offline, seed=seeds[0])
        if not docs:
            raise SystemExit(f"FAIL-CLOSED: background '{bg}' produced 0 docs — "
                             f"dual-background control (DEC12/O10b) cannot be satisfied")
        bg_docs[bg] = docs
        bg_meta[bg] = {"dataset_id": ("offline_synthetic" if args.offline else spec["dataset_id"]),
                       "split": spec["split"],
                       "source": ("offline_synthetic" if args.offline else spec["dataset_id"]),
                       "n_docs": len(docs)}
        print(f"  background {bg}: {len(docs)} docs from {bg_meta[bg]['dataset_id']}")

    # Build the bAbI payloads ONCE per seed (background-independent), then insert the IDENTICAL
    # payload into both backgrounds — so PG19-vs-non-PG19 differs only by background (F4).
    trials_by_seed = {}
    for s in seeds:
        payloads = build_payloads(tasks, lengths, args.n_per, s)
        seed_trials = []
        for bg in REQUIRED_BACKGROUNDS:
            seed_trials.extend(build_trials_for_background(payloads, bg, bg_docs[bg], tokenizer, s))
        for idx, t in enumerate(seed_trials):
            t["trial_index"] = idx
        trials_by_seed[s] = seed_trials
        present = sorted({t["background"] for t in seed_trials})
        if set(present) != set(REQUIRED_BACKGROUNDS):
            raise SystemExit(f"FAIL-CLOSED: seed {s} backgrounds {present} != "
                             f"{list(REQUIRED_BACKGROUNDS)}")
        # Every payload must appear under BOTH backgrounds (the paired contamination test needs it).
        pids_per_bg = {bg: {t["payload_id"] for t in seed_trials if t["background"] == bg}
                       for bg in REQUIRED_BACKGROUNDS}
        if pids_per_bg["pg19"] != pids_per_bg["non_pg19"]:
            raise SystemExit("FAIL-CLOSED: payload ids are not paired across backgrounds")
        print(f"  seed {s}: {len(seed_trials)} trials, {len(payloads)} paired payloads "
              f"over backgrounds {present}")

    per_trial = []
    backends = {}
    t_start = time.time()

    base_conds = [c for c in conditions if c in BASE_CONDS]
    if base_conds:
        print("\nLoading base model (sdpa)...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model.eval()
        for c in base_conds:
            backends[c] = "sdpa"
        for s in seeds:
            trials = trials_by_seed[s]
            for cond in base_conds:
                print(f"  seed {s} / {cond} ({len(trials)} trials)...")
                eo = _run_condition(cond, model, tokenizer, trials, args.max_input_tokens)
                per_trial.extend(make_records(trials, eo, cond, s, bg_meta))
        del model; torch.cuda.empty_cache()

    if "llmlingua" in conditions:
        print("\nLoading LLMLingua...")
        from llmlingua import PromptCompressor
        compressor = PromptCompressor(model_name=BASE_MODEL_ID, device_map="cuda")
        model_ll = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model_ll.eval()
        backends["llmlingua"] = "sdpa"
        for s in seeds:
            eo = run_llmlingua(compressor, model_ll, tokenizer, trials_by_seed[s], MAX_GEN)
            per_trial.extend(make_records(trials_by_seed[s], eo, "llmlingua", s, bg_meta))
        del model_ll, compressor; torch.cuda.empty_cache()

    if "haste" in conditions or "haste_gist_off" in conditions:
        print("\nLoading HASTE LoRA r4 (sdpa)...")
        haste_base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        haste_base.eval()
        haste_model = load_haste(haste_base, DEVICE, tokenizer)
        # gist-on = canonical (memory dropout None); gist-off = "fact_only_remove" (gist lane physically
        # removed) — the O10(c) control toggle (per REV_2026-06-24_03). Same checkpoint, no retrain.
        for cond, dropout in (("haste", None), ("haste_gist_off", "fact_only_remove")):
            if cond not in conditions:
                continue
            backends[cond] = "sdpa"
            haste_model.set_memory_dropout(dropout)
            for s in seeds:
                eo = run_haste(haste_model, tokenizer, trials_by_seed[s], MAX_GEN)
                per_trial.extend(make_records(trials_by_seed[s], eo, cond, s, bg_meta))
        haste_model.set_memory_dropout(None)
        del haste_model, haste_base; torch.cuda.empty_cache()

    # ── Fail-closed: every condition must carry BOTH backgrounds before we write ──
    by_cond_bg = {}
    for r in per_trial:
        by_cond_bg.setdefault(r["condition"], set()).add(r["background"])
    for cond, bgs in by_cond_bg.items():
        if set(bgs) != set(REQUIRED_BACKGROUNDS):
            raise SystemExit(f"FAIL-CLOSED: condition '{cond}' has backgrounds {sorted(bgs)} != "
                             f"{list(REQUIRED_BACKGROUNDS)}; contamination control invalid")

    meta = {
        "experiment": "BABILong (<=32K) HASTE paper-grade; dual-background by construction",
        "git_commit": git_commit(), "timestamp": now_iso(),
        "base_model": BASE_MODEL_ID, "precision": "bfloat16",
        "backends": backends, "seeds": seeds,
        "trial_generator": "scripts/eval_babilong.py:build_trials "
                           "(bAbI qa1/qa2 by construction; swappable background)",
        "corpus": {
            "benchmark": "babilong",
            "backgrounds": {bg: bg_meta[bg] for bg in REQUIRED_BACKGROUNDS},
            "background_labels": list(REQUIRED_BACKGROUNDS),
            "selection_seed": seeds,
            "tasks": tasks, "lengths": lengths,
            "task_source": "builtin_babi_templates (Weston et al. 2015 structure)",
        },
        "dual_background": {"required": list(REQUIRED_BACKGROUNDS), "fail_closed": True,
                            "rationale": "DEC12/O10b: HASTE-only gain that vanishes off-PG19 "
                                         "is contamination, not a win"},
        "budgets": {
            "haste_k_retained": HASTE_K_RETAINED, "haste_state_tokens": HASTE_STATE_TOKENS,
            "haste_reencode_layers": HASTE_REENCODE_LAYERS,
            "snapkv_budget": SNAPKV_BUDGET, "snapkv_window": SNAPKV_WINDOW,
            "bm25_top_k": RETRIEVAL_TOP_K, "sbert_top_k": RETRIEVAL_TOP_K,
            "sbert_model": "all-MiniLM-L6-v2", "llmlingua_target_token": LLMLINGUA_TARGET_TOKEN,
            "max_gen": MAX_GEN, "max_input_tokens": args.max_input_tokens or None,
        },
        "checkpoints": {
            "haste_lora": str(HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"),
            "learned_scorer": str(HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt"),
        } if ("haste" in conditions or "haste_gist_off" in conditions) else {"none": "no learned checkpoint in this condition set"},
        "cli_args": vars(args),
        "metric": "babi_qa_em (per-example; hops/task recorded per trial)",
        "note": "<=32K only (DEC12). Aggregates derived from per_trial; per-background means in "
                "results[...]['by_background']. offline=True is synthetic (smoke), not real corpora.",
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    payload = write_artifact(
        out_path, per_trial, meta,
        group_keys=("background", "hops", "ctx_len"),
        trial_extra_required=("background", "hops"),
        meta_extra_required=("dual_background",),
    )
    ok, problems = rederive_check(payload, group_keys=("background", "hops", "ctx_len"))
    print(f"\nSaved {out_path}\nper_trial records: {len(per_trial)}  "
          f"re-derivation: {'OK' if ok else 'FAILED ' + str(problems)}")
    for key in sorted(payload["results"]):
        r = payload["results"][key]
        print(f"  {key:<22} mean={r['mean']:.3f}  n={r['n']}  by_bg={r.get('by_background')}")


if __name__ == "__main__":
    main()
