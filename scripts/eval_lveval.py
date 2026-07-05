#!/usr/bin/env python3
"""LV-Eval evaluation for HASTE — PAPER-GRADE writer (16K + 32K tiers only).

LV-Eval (Yuan et al., 2024) is a long-context QA benchmark whose distinguishing features are
(1) inserted *confusing facts* (distractors) and (2) a keyword-recall (KPR) answer metric that
only credits a prediction when the gold answer keyword(s) are actually recalled — defeating
loose phrase-matching / lucky-substring scoring.

Scope (DEC12 / O4): **16K and 32K tiers ONLY**. 64K/128K/256K are out of scale at Qwen2.5-1.5B
(base-model incoherence) — do not add them.

This writer reuses the RULER condition evaluators (scripts/eval_ruler_official.py) so
full-context / truncation / HASTE / SnapKV / BM25 / SBERT / LLMLingua rows are produced by the
SAME code path, and the W1 writer (evaluation/paper_artifact.py) so the artifact shape matches the
ratified contract: aligned `per_trial` records across all methods/seeds + a DEC9-complete `_meta`,
with **KPR recorded per example** and all aggregates derived from the saved array.

Usage:
    # PAPER-GRADE (real run; the mandatory-condition guard enforces the full baseline set):
    python scripts/eval_lveval.py --tiers 16k,32k --n-per-tier 100 --seeds 42 \
        --conditions no_context,truncation,full,haste,snapkv,bm25,sbert,llmlingua \
        --out paper_results_lveval.json
    # dev/lean (guarded): add --allow-partial to run a reduced condition set
    python scripts/eval_lveval.py --tiers 16k --conditions full,truncation,haste --allow-partial
    python scripts/eval_lveval.py --smoke --offline       # tiny, no network, no real download
"""

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.paper_artifact import (
    git_commit, now_iso, resolve_out_path, write_artifact, rederive_check,
)
from evaluation.long_context_common import force_ipv4, load_background_docs, insert_sentences
from evaluation.deid_capacity import kpr_rename
from scripts.eval_ruler_official import (
    DEVICE, DTYPE, BASE_MODEL_ID, CHUNK_SIZE,
    HASTE_K_RETAINED, HASTE_STATE_TOKENS, HASTE_REENCODE_LAYERS,
    SNAPKV_BUDGET, SNAPKV_WINDOW, RETRIEVAL_TOP_K, RETRIEVAL_CHUNK_SIZE, LLMLINGUA_TARGET_TOKEN,
    run_truncation, run_full_context, run_bm25, run_sbert, run_snapkv, run_llmlingua, run_haste,
    load_haste,
)

HASTE_ROOT = Path(__file__).resolve().parent.parent
LVEVAL_DATASET_ID = "Infinigence/LVEval"
# A representative anti-shortcut LV-Eval subset: single-fact recall with confusing distractors.
DEFAULT_LVEVAL_DATASETS = ["factrecall_en"]
TIER_TOKENS = {"16k": 16384, "32k": 32768}      # the ONLY supported tiers
DEFAULT_TIERS = "16k,32k"
DEFAULT_CONDITIONS = "truncation,full,haste"
DEFAULT_SEEDS = [42, 137, 2024]
MAX_GEN = 32
BASE_CONDS = ("no_context", "truncation", "full", "bm25", "sbert", "snapkv")
SUPPORTED_CONDITIONS = BASE_CONDS + ("llmlingua", "haste", "haste_gist_off")


# ── E0/A8 (DEC20 / RT-8) LV-Eval-KPR de-id capacity control ──
_DEID_NAME_POOL = ["Zephyrine", "Quandrel", "Vossberg", "Marnicot", "Haldren", "Tarkovian",
                   "Ospreth", "Wyndell", "Calthorne", "Brenmar", "Pashka", "Ardenval"]


def _synthetic_replacement(gold, idx):
    """A synthetic replacement token for the gold answer entity, GUARANTEED != gold. A numeric code -> a
    different same-length number; else a name from a disjoint pool (idx-indexed)."""
    g = str(gold).strip()
    if g.isdigit():
        repl = str((int(g) + 31 + idx) % (10 ** len(g))).zfill(len(g))
        return repl if repl != g else g[::-1]
    return _DEID_NAME_POOL[idx % len(_DEID_NAME_POOL)] + str(idx)


def deid_lveval_example(context, answers, answer_keywords, idx):
    """KPR-rename the gold answer entity -> a synthetic replacement in the context, answers, AND
    answer_keywords (RT-8; evaluation/deid_capacity.kpr_rename, word-bounded). A head that MEMORIZED the
    eval answer collapses; one that READS the (renamed) fact holds. Returns (context, answers, keywords, ok);
    ok=False (fail-closed) if the renamed answer did not survive into the context (a broken de-id -> the cell
    is marked non-diagnostic, D6-3)."""
    gold = str(answers[0]) if answers else ""
    if not gold:
        return context, answers, answer_keywords, False
    repl = _synthetic_replacement(gold, idx)
    nctx, nans, nkw = kpr_rename(context, answers, answer_keywords, gold, repl)
    ok = (repl in nctx) and bool(nans) and (repl in " ".join(map(str, nans)))
    return nctx, nans, nkw, ok


# ── Native LV-Eval KPR metric (per example) ──

def kpr_score(prediction, answer_keywords):
    """Keyword-Precision-Recall: fraction of gold answer keywords recalled in the prediction.

    LV-Eval's metric gates credit on keyword recall so loose phrase overlap cannot score. We
    record this per example (not a corpus-level number) so paired tests run on the array.
    """
    if not answer_keywords:
        return 0.0
    p = prediction.lower()
    hits = sum(1 for kw in answer_keywords if str(kw).strip().lower() in p)
    return hits / len(answer_keywords)


# ── Trial construction ──
# A trial mirrors the RULER trial shape the reused evaluators expect: full_ids + query_ids.

def _make_trial(context_ids, question_ids, ctx_len, tier, answers, answer_keywords,
                dataset, doc_id, selection):
    return {
        "full_ids": list(context_ids) + list(question_ids),
        "query_ids": list(question_ids),
        "ctx_len": ctx_len, "tier": tier,
        "answers": answers, "answer_keywords": answer_keywords,
        "dataset": dataset, "doc_id": doc_id, "selection": selection,
    }


def load_real_lveval(tokenizer, datasets, tiers, n_per_tier, seed):
    """Load real LV-Eval examples. FAILS CLOSED on schema drift (REV_2026-06-23_01 F5).

    Each example must supply a non-empty context, question, answers, and answer_keywords; a missing
    or empty required field aborts the run rather than silently persisting a malformed scored trial.
    The exact field names observed per config are recorded so `_meta` can stamp the schema.
    """
    trials = []
    observed = {}
    with force_ipv4():
        from datasets import load_dataset
        for name in datasets:
            for tier in tiers:
                cfg = f"{name}_{tier}"
                ds = load_dataset(LVEVAL_DATASET_ID, cfg, split="test")
                ctx_field = next((k for k in ("context", "input_context") if k in ds.column_names), None)
                q_field = next((k for k in ("input", "question") if k in ds.column_names), None)
                ans_field = next((k for k in ("answers", "answer") if k in ds.column_names), None)
                # KPR is a keyword-recall metric — the native keyword field is MANDATORY for real
                # LV-Eval. We never fall back to answer strings while labeling the metric `kpr`
                # (REV_2026-06-23_01__r2 F1); the answer fallback exists only in the offline fixture,
                # which builds answer_keywords explicitly and is stamped source=offline_synthetic.
                kw_field = next((k for k in ("answer_keywords", "gold_ans") if k in ds.column_names), None)
                if not (ctx_field and q_field and ans_field and kw_field):
                    raise SystemExit(f"FAIL-CLOSED: LV-Eval config {cfg} lacks an expected field "
                                     f"(need context/question/answers AND a native keyword field for "
                                     f"KPR; have {ds.column_names})")
                observed[cfg] = {"context": ctx_field, "question": q_field,
                                 "answers": ans_field, "answer_keywords": kw_field}
                for i, ex in enumerate(ds):
                    if i >= n_per_tier:
                        break
                    context = ex.get(ctx_field) or ""
                    question = ex.get(q_field) or ""
                    answers = ex.get(ans_field) or []
                    if isinstance(answers, str):
                        answers = [answers]
                    kw = ex.get(kw_field) or []         # native keyword field; no answer fallback
                    if isinstance(kw, str):
                        kw = [kw]
                    if not (context.strip() and question.strip() and answers and kw):
                        raise SystemExit(f"FAIL-CLOSED: LV-Eval {cfg} row {i} has an empty "
                                         f"context/question/answers/answer_keywords field")
                    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
                    q_ids = tokenizer.encode("\n" + question + "\nAnswer:", add_special_tokens=False)
                    trials.append(_make_trial(
                        ctx_ids, q_ids, len(ctx_ids) + len(q_ids), tier, answers, kw,
                        name, f"{cfg}#{i}", {"config": cfg, "row": i}))
    return trials, observed


def load_lveval_factrecall_zip(tokenizer, datasets, tiers, n_per_tier, deid=False):
    """Load real LV-Eval *factrecall_en* from the published archive (datasets 4.x dropped scripts).

    `load_dataset("Infinigence/LVEval", cfg)` fails ("Dataset scripts are no longer supported, but
    found LVEval.py"), so we fetch the published `factrecall_en.zip` and read its per-tier jsonl
    directly (16k/32k only — DEC12). The `context` field already contains LV-Eval's inserted
    confusing-fact distractors (its anti-shortcut design).

    KPR keyword for **factrecall**: LV-Eval factrecall is single-fact recall whose native KPR keyword
    IS the gold answer entity, so `answer_keywords = answers` here is the *native* factrecall metric —
    NOT the forbidden loose answer-fallback (the no-fallback rule targeted the mixup-QA configs where
    answers are phrases). Stamped `kpr_keyword_source=factrecall_answer_entity` so it is auditable.
    Selection is deterministic (first n_per_tier rows); LV-Eval examples are fixed, so this loader is
    seed-independent (seeds do not generate LV-Eval trials — see the design REV).
    """
    from huggingface_hub import hf_hub_download
    trials, observed = [], {}
    with force_ipv4():
        zpath = hf_hub_download("Infinigence/LVEval", "factrecall_en.zip", repo_type="dataset")
    zf = zipfile.ZipFile(zpath)
    for name in datasets:
        if name != "factrecall_en":
            raise SystemExit(f"zip loader supports only factrecall_en, not {name!r}")
        for tier in tiers:
            member = f"{name}/{name}_{tier}.jsonl"
            if member not in zf.namelist():
                raise SystemExit(f"FAIL-CLOSED: {member} not in {zpath} (have {zf.namelist()[:6]})")
            observed[f"{name}_{tier}"] = {
                "context": "context", "question": "input", "answers": "answers",
                "answer_keywords": "answers (factrecall answer-entity = native KPR keyword)",
                "source_file": member}
            with zf.open(member) as fh:
                for i, raw in enumerate(fh):
                    if i >= n_per_tier:
                        break
                    ex = json.loads(raw)
                    context = ex.get("context") or ""
                    question = ex.get("input") or ""
                    answers = ex.get("answers") or []
                    if isinstance(answers, str):
                        try:
                            import ast
                            parsed = ast.literal_eval(answers)
                            answers = parsed if isinstance(parsed, list) else [answers]
                        except Exception:
                            answers = [answers]
                    answers = [str(a) for a in answers if str(a).strip()]
                    kw = list(answers)   # factrecall: KPR keyword == answer entity (native)
                    if not (context.strip() and question.strip() and answers and kw):
                        raise SystemExit(f"FAIL-CLOSED: factrecall {tier} row {i} empty field")
                    deid_ok = True
                    if deid:                          # RT-8: KPR-rename the gold entity in context+answers+kw
                        context, answers, kw, deid_ok = deid_lveval_example(context, answers, kw, i)
                    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
                    q_ids = tokenizer.encode("\n" + question + "\nAnswer:", add_special_tokens=False)
                    trials.append(_make_trial(
                        ctx_ids, q_ids, len(ctx_ids) + len(q_ids), tier, answers, kw,
                        name, f"{name}_{tier}#{i}",
                        {"config": f"{name}_{tier}", "row": i, "source": "lveval_zip_factrecall",
                         "kpr_keyword_source": "factrecall_answer_entity",
                         "deid": bool(deid), "deid_ok": bool(deid_ok)}))
    # fail-closed on empty / warn on short tier (REV_2026-06-24_02 code MINOR)
    from collections import Counter
    got = Counter(t["tier"] for t in trials)
    for tier in tiers:
        if got.get(tier, 0) == 0:
            raise SystemExit(f"FAIL-CLOSED: 0 factrecall rows loaded for tier {tier}")
        if got[tier] < n_per_tier:
            print(f"  [warn] factrecall {tier}: only {got[tier]} rows available (< requested {n_per_tier})")
    return trials, observed


def load_lveval_general_zip(tokenizer, configs, tiers, n_per_tier, deid=False):
    """Load ANY REAL LV-Eval config from its published zip (a FULLER within-construction battery than factrecall
    alone — e.g. hotpotwikiqa_mixup = real 2-hop QA, multifieldqa_en_mixup, loogle_*). Fields: context / input /
    answers / gold_ans (the LV-Eval native KPR keyword; falls back to answers). All configs carry LV-Eval's
    inserted confusing-fact distractors. deid=True KPR-renames the gold answer entity (RT-8). Fails closed on
    schema drift / empty fields. Returns (trials, observed_schema)."""
    from huggingface_hub import hf_hub_download
    from collections import Counter
    trials, observed = [], {}
    for name in configs:
        with force_ipv4():
            zpath = hf_hub_download("Infinigence/LVEval", f"{name}.zip", repo_type="dataset")
        zf = zipfile.ZipFile(zpath)
        for tier in tiers:
            member = f"{name}/{name}_{tier}.jsonl"
            if member not in zf.namelist():
                raise SystemExit(f"FAIL-CLOSED: {member} not in {zpath} (have {zf.namelist()[:6]})")
            observed[f"{name}_{tier}"] = {"context": "context", "question": "input", "answers": "answers",
                                          "answer_keywords": "gold_ans (LV-Eval native) or answers"}
            with zf.open(member) as fh:
                for i, raw in enumerate(fh):
                    if i >= n_per_tier:
                        break
                    ex = json.loads(raw)
                    context = (ex.get("context") or "").strip()
                    question = (ex.get("input") or "").strip()
                    answers = ex.get("answers") or []
                    if isinstance(answers, str):
                        answers = [answers]
                    answers = [str(a) for a in answers if str(a).strip()]
                    kw = ex.get("gold_ans") or answers          # LV-Eval native KPR keyword; else the answer entity
                    if isinstance(kw, str):
                        kw = [kw]
                    kw = [str(k) for k in kw if str(k).strip()] or answers
                    if not (context and question and answers and kw):
                        raise SystemExit(f"FAIL-CLOSED: {name} {tier} row {i} empty context/input/answers/gold_ans")
                    deid_ok = True
                    if deid:
                        context, answers, kw, deid_ok = deid_lveval_example(context, answers, kw, i)
                    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
                    q_ids = tokenizer.encode("\n" + question + "\nAnswer:", add_special_tokens=False)
                    trials.append(_make_trial(
                        ctx_ids, q_ids, len(ctx_ids) + len(q_ids), tier, answers, kw, name, f"{name}_{tier}#{i}",
                        {"config": f"{name}_{tier}", "row": i, "source": "lveval_zip",
                         "kpr_keyword_source": "gold_ans_or_answers", "deid": bool(deid), "deid_ok": bool(deid_ok)}))
        got = Counter(t["tier"] for t in trials if t["dataset"] == name)
        for tier in tiers:
            if got.get(tier, 0) == 0:
                raise SystemExit(f"FAIL-CLOSED: 0 {name} rows loaded for tier {tier}")
    return trials, observed


def build_offline_lveval(tokenizer, tiers, n_per_tier, seed, deid=False):
    """Offline LV-Eval-style fixture: a fact + a confusing distractor in background.

    Exercises the KPR metric + the full writer path with zero network (smoke only). Stamped
    source=offline_synthetic so it is never mistaken for the real benchmark. deid=True KPR-renames the gold
    access code (RT-8 capacity-control plumbing).
    """
    bg = load_background_docs("pg19", tokenizer, num_docs=4,
                              min_token_len=max(TIER_TOKENS.values()) + 256,
                              offline=True, seed=seed)
    rng = np.random.default_rng(seed)
    entities = ["Acme Corp", "Zephyr Ltd", "Orion Group", "Vega Inc", "Nimbus LLC"]
    trials = []
    for tier in tiers:
        target = TIER_TOKENS[tier]
        for j in range(n_per_tier):
            ent = entities[int(rng.integers(len(entities)))]
            distractor_ent = entities[int(rng.integers(len(entities)))]
            value = str(rng.integers(100000, 999999))
            distractor_value = str(rng.integers(100000, 999999))
            fact = f" The secret access code of {ent} is {value}. "
            distractor = f" The secret access code of {distractor_ent} is {distractor_value}. "
            deid_ok = True
            if deid:                                  # RT-8: rename the gold code in the FACT + answer/keyword
                fact, _ans, _kw, deid_ok = deid_lveval_example(fact, [value], [value], j)
                value = _ans[0]
            d = int(rng.integers(len(bg)))
            base = bg[d]["ids"][:target]
            f_ids = tokenizer.encode(fact, add_special_tokens=False)
            dst_ids = tokenizer.encode(distractor, add_special_tokens=False)
            ctx_ids, positions = insert_sentences(base, [dst_ids, f_ids], rng)
            ctx_ids = ctx_ids[:target]
            question = f"\nWhat is the secret access code of {ent}?\nAnswer:"
            q_ids = tokenizer.encode(question, add_special_tokens=False)
            trials.append(_make_trial(
                ctx_ids, q_ids, len(ctx_ids) + len(q_ids), tier, [value], [value],
                "factrecall_offline", bg[d]["doc_id"],
                {"insert_positions": positions, "source": "offline_synthetic",
                 "deid": bool(deid), "deid_ok": bool(deid_ok)}))
    return trials


def make_records(trials, evaluator_out, condition, seed, source):
    records = []
    for t, eo in zip(trials, evaluator_out):
        pred = eo["prediction"]
        rec = {
            "trial_index": t["trial_index"],
            "task": t["dataset"],
            "condition": condition,
            "ctx_len": t["ctx_len"], "tier": t["tier"],
            "gold": t["answers"], "answer_keywords": t["answer_keywords"],
            "prediction": pred,
            "score": kpr_score(pred, t["answer_keywords"]),
            "metric": "kpr",
            "corpus": {"dataset_id": LVEVAL_DATASET_ID, "split": "test",
                       "background": t["dataset"], "doc_id": t["doc_id"],
                       "selection_key": t["selection"], "source": source},
            "seed": seed,
            "n_input_tokens": eo.get("n_input_tokens"),
        }
        if "input_capped" in eo:
            rec["input_capped"] = eo["input_capped"]
        sel = t.get("selection") or {}
        if sel.get("deid"):                           # RT-8: surface the de-id validity (assembler ANDs per cell)
            rec["deid"] = True
            rec["deid_valid"] = bool(sel.get("deid_ok", True))
        records.append(rec)
    return records


@torch.no_grad()
def run_no_context(model, tokenizer, trials, max_gen):
    """Question-only SHORTCUT CONTROL (per REV_2026-06-24_02 methods): feed ONLY the query, no context.
    High KPR here means the answer is recoverable from the question/prior alone — a confound for
    factrecall's constant gold entity — so HASTE/full/retrieval must beat this baseline to claim genuine
    fact selection under distractors. Mirrors the other runners' output shape."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = []
    for t in trials:
        q = torch.tensor([t["query_ids"]], device=DEVICE)
        gen = model.generate(q, max_new_tokens=max_gen, do_sample=False, pad_token_id=pad)
        text = tokenizer.decode(gen[0, q.shape[1]:], skip_special_tokens=True)
        out.append({"prediction": text, "n_input_tokens": int(q.shape[1])})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", type=str, default=",".join(DEFAULT_LVEVAL_DATASETS))
    p.add_argument("--tiers", type=str, default=DEFAULT_TIERS, help="subset of 16k,32k ONLY")
    p.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    p.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--n-per-tier", type=int, default=20)
    p.add_argument("--max-input-tokens", type=int, default=0,
                   help="cap full-context/SnapKV inputs (0 = no cap)")
    p.add_argument("--offline", action="store_true",
                   help="use the offline LV-Eval-style fixture (no network); smoke only")
    p.add_argument("--out", type=str, default="paper_results_lveval.json")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-partial", action="store_true",
                   help="dev only: skip the paper-grade mandatory-condition guard")
    p.add_argument("--smoke", action="store_true",
                   help="tiny: 1 seed, n_per_tier=1, 16k only, truncation,full,haste")
    p.add_argument("--scorer-ckpt", type=str, default=None,
                   help="M3a (H2): override the haste-arm learned scorer (e.g. "
                        "learned_token_scorer_downstream_s137.pt = generic-headline); default = needle clean.pt. "
                        "Sets eval_ruler_official.HASTE_SCORER_CKPT (same O11 byte-identical guard applies).")
    p.add_argument("--deid", action="store_true",
                   help="E0/A8 (DEC20 / RT-8): the KPR de-id CAPACITY control — KPR-rename the gold answer "
                        "entity in context+answers+keywords (deid_capacity.kpr_rename); a memorized-entity "
                        "head collapses, a context-reading head holds. Records per-trial deid_valid.")
    p.add_argument("--configs", type=str, default=None,
                   help="FULLER real LV-Eval: comma configs via the general zip loader (e.g. "
                        "hotpotwikiqa_mixup,multifieldqa_en_mixup,loogle_SD_mixup). Default (unset) = factrecall_en.")
    args = p.parse_args()

    # M3a (H2): thread the scorer override into the reused RULER haste evaluator (run_haste reads the
    # eval_ruler_official module-global at call time).
    import scripts.eval_ruler_official as _ero
    _ero.HASTE_SCORER_CKPT = args.scorer_ckpt

    if args.smoke:
        args.seeds = "42"; args.n_per_tier = 1; args.tiers = "16k"
        if args.conditions == DEFAULT_CONDITIONS:
            args.conditions = "truncation,full,haste"
        if args.out == "paper_results_lveval.json":
            args.out = "paper_results_lveval_SMOKE.json"

    tiers = [t for t in args.tiers.split(",") if t.strip()]
    bad = [t for t in tiers if t not in TIER_TOKENS]
    if bad:
        raise SystemExit(f"unsupported tier(s) {bad}; only {sorted(TIER_TOKENS)} are in scope (DEC12)")
    datasets = [d for d in args.datasets.split(",") if d.strip()]
    conditions = [c for c in args.conditions.split(",") if c.strip()]
    bad_conds = [c for c in conditions if c not in SUPPORTED_CONDITIONS]
    if bad_conds:
        raise SystemExit(f"unsupported condition(s) {bad_conds}; supported: {sorted(SUPPORTED_CONDITIONS)}")
    # Paper-grade guard (per REV_2026-06-24_02 code MAJOR): a real, non-smoke run must include the full
    # mandatory condition set so baselines cannot be silently omitted via the lean default. Override only
    # with --allow-partial (dev).
    MANDATORY_CONDITIONS = ("no_context", "truncation", "full", "haste", "snapkv", "bm25", "sbert", "llmlingua")
    if not args.offline and not args.smoke and not args.allow_partial:
        missing = [c for c in MANDATORY_CONDITIONS if c not in conditions]
        if missing:
            raise SystemExit(f"paper-grade LV-Eval requires conditions {list(MANDATORY_CONDITIONS)}; "
                             f"missing {missing}. Pass them explicitly, or --allow-partial for a dev run.")
    requested_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    seeds = list(requested_seeds)
    # LV-Eval is a FIXED benchmark; the loader is seed-independent, so >1 seed would triple-count
    # identical rows (fake power). Collapse the real path to ONE canonical pass (per REV_2026-06-24_02
    # BLOCKER, methods+code). The offline fixture IS seed-generated, so it keeps all seeds.
    seeds_collapsed = False
    if not args.offline and len(seeds) > 1:
        print(f"  [single-pass] real LV-Eval is fixed/seed-independent — collapsing seeds {seeds} -> "
              f"[{seeds[0]}] (true N = n_per_tier, not n_per_tier x seeds)")
        seeds = [seeds[0]]
        seeds_collapsed = True
    out_path = resolve_out_path(args.out, args.force)

    print(f"LV-Eval paper-grade  tiers={tiers}  datasets={datasets}")
    print(f"  conditions={conditions}  seeds={seeds}  offline={args.offline}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    source = "offline_synthetic" if args.offline else LVEVAL_DATASET_ID
    trials_by_seed = {}
    observed_schema = {}
    for s in seeds:
        if args.offline:
            tr = build_offline_lveval(tokenizer, tiers, args.n_per_tier, s, deid=args.deid)
        elif args.configs:
            # FULLER real LV-Eval: the general zip loader over the requested configs (real multi-hop /
            # multifield / loogle). Seed-independent (fixed benchmark), single deterministic pass.
            cfgs = [c for c in args.configs.split(",") if c.strip()]
            tr, observed_schema = load_lveval_general_zip(tokenizer, cfgs, tiers, args.n_per_tier, deid=args.deid)
        else:
            # LV-Eval factrecall is a FIXED benchmark loaded from the published zip (datasets 4.x
            # dropped script loading). The loader is seed-independent (deterministic first-N rows);
            # run a single deterministic pass — seeds do not generate LV-Eval trials (see design REV).
            tr, observed_schema = load_lveval_factrecall_zip(tokenizer, datasets, tiers, args.n_per_tier,
                                                             deid=args.deid)
        for idx, t in enumerate(tr):
            t["trial_index"] = idx
        trials_by_seed[s] = tr
        print(f"  seed {s}: {len(tr)} trials")

    from transformers import AutoModelForCausalLM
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
                if cond == "no_context":
                    eo = run_no_context(model, tokenizer, trials, MAX_GEN)
                elif cond == "truncation":
                    eo = run_truncation(model, tokenizer, trials, MAX_GEN)
                elif cond == "full":
                    eo = run_full_context(model, tokenizer, trials, MAX_GEN, args.max_input_tokens)
                elif cond == "bm25":
                    eo = run_bm25(model, tokenizer, trials, MAX_GEN)
                elif cond == "sbert":
                    eo = run_sbert(model, tokenizer, trials, MAX_GEN)
                elif cond == "snapkv":
                    eo = run_snapkv(model, tokenizer, trials, MAX_GEN,
                                    max_input_tokens=args.max_input_tokens)
                per_trial.extend(make_records(trials, eo, cond, s, source))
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
            trials = trials_by_seed[s]
            eo = run_llmlingua(compressor, model_ll, tokenizer, trials, MAX_GEN)
            per_trial.extend(make_records(trials, eo, "llmlingua", s, source))
        del model_ll, compressor; torch.cuda.empty_cache()

    if "haste" in conditions or "haste_gist_off" in conditions:
        print("\nLoading HASTE LoRA r4 (sdpa)...")
        haste_base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        haste_base.eval()
        haste_model = load_haste(haste_base, DEVICE, tokenizer)
        # gist-on=None (canonical); gist-off="fact_only_remove" (gist lane removed) — O10(c) control toggle.
        for cond, dropout in (("haste", None), ("haste_gist_off", "fact_only_remove")):
            if cond not in conditions:
                continue
            backends[cond] = "sdpa"
            haste_model.set_memory_dropout(dropout)
            for s in seeds:
                trials = trials_by_seed[s]
                eo = run_haste(haste_model, tokenizer, trials, MAX_GEN)
                per_trial.extend(make_records(trials, eo, cond, s, source))
        haste_model.set_memory_dropout(None)
        del haste_model, haste_base; torch.cuda.empty_cache()

    meta = {
        "experiment": "LV-Eval (16K+32K) HASTE paper-grade; native KPR per example",
        "git_commit": git_commit(), "timestamp": now_iso(),
        "base_model": BASE_MODEL_ID, "precision": "bfloat16",
        "backends": backends, "seeds": seeds,
        "trial_generator": ("scripts/eval_lveval.py:build_offline_lveval" if args.offline
                            else "scripts/eval_lveval.py:load_lveval_factrecall_zip"),
        "kpr_keyword_source": ("offline_synthetic" if args.offline
                               else "factrecall_answer_entity (LV-Eval native; not loose answer-fallback)"),
        "lveval_seed_note": ("LV-Eval examples are fixed (loaded from factrecall_en.zip); the loader is "
                             "seed-independent, so a single deterministic pass is run — 'seeds' do not "
                             "create cross-seed variance for this fixed benchmark."),
        "corpus": {"dataset_id": LVEVAL_DATASET_ID, "split": "test",
                   "datasets": datasets, "tiers": tiers, "source": source,
                   "tier_tokens": {t: TIER_TOKENS[t] for t in tiers},
                   "observed_schema": observed_schema or "n/a (offline fixture)"},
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
        "metric": "kpr (keyword recall per example; LV-Eval native)",
        "h2o_status": "excluded_not_wired_long_context_harness (snapkv covers query-blind KV family; consistent with F23/BABILong; future)",
        "icae_status": "incomplete_pending_O2",
        "seeds_collapsed_to_single_pass": seeds_collapsed,
        "requested_seeds": requested_seeds,
        "effective_seeds": seeds,
        "shortcut_control": ("no_context" in conditions),
        "note": "16K/32K tiers only (DEC12). Aggregates derived from per_trial. "
                "offline=True is a synthetic fixture for smoke, not the real benchmark.",
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    payload = write_artifact(out_path, per_trial, meta, group_keys=("tier",))
    ok, problems = rederive_check(payload, group_keys=("tier",))
    print(f"\nSaved {out_path}\nper_trial records: {len(per_trial)}  "
          f"re-derivation: {'OK' if ok else 'FAILED ' + str(problems)}")
    for key in sorted(payload["results"]):
        r = payload["results"][key]
        print(f"  {key:<28} KPR={r['mean']:.3f}  n={r['n']}")


if __name__ == "__main__":
    main()
