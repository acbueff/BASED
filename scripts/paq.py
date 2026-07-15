#!/usr/bin/env python
"""paq — PAQ ("Prefill-once, Ask-many") v2: MULTI-QUERY query-conditioned PAGE SELECTION, framed by REVERSIBILITY.

Spec: research/design_notes/paq_build_spec_2026-07-14.md (Lane C reframe) + TWO rounds of cross-family review
(codex code-faithfulness + Sol methodology, 2026-07-14): the pre-freeze REVISE and the post-gate RESULT review.
v2 = the ISOLATION belief gate (below): the v1 best-of-family gate PASSED but was NOT believable — a good single
commitment (gold_frequency_static 0.392) nearly matched per-query paq (0.438), so reversibility was never isolated.

ESTIMAND (v1, honest — do NOT overclaim): this harness coarse-scores each doc (~3500 tok), SELECTS a subset of
PAGES, RE-RENDERS them at full res, and reads. That is **query-conditioned PAGE SELECTION at matched PAGE
budget** — NOT token-level KV decode from a retained cache. The claim is: "in the multi-query regime,
per-query page RE-SELECTION beats COMMIT-ONCE page eviction at matched page budget." Token-matched masked-KV
decode over a retained cache is the v2 generalization (state it; don't claim it here).

THE AXIS = REVERSIBILITY (not query-awareness — that fixes the FastV/LOOK-M strawman landmine). Every family
member runs its CANONICAL algorithm but is deployed STALE: it COMMITS to ONE page subset per doc and reuses it
for all k queries; it cannot reverse that commitment. PAQ RE-SELECTS per query. Neutralises milestone-12
(single-query qattn tie -> a different method class re-applied per query). Finding-1 safe (full-context = reference row, not a competitor),
Finding-2 safe (no training in v1). Benchmarks are multi-query (MMLongBench-Doc ~6.97 q/doc, LongDocURL ~3.6).

ARMS (per query, at page budget b):
  paq          [OURS, THE METHOD]  per-query page re-select via in-place qattn (question-last, mean-agg), top-b.
  attn_max     [reported]  a 2nd training-free selector: per-page MAX of the same qattn (sharper agg).
  paq_stale    [ISOLATION]  paq's OWN scorer committed ONCE (min-max-normalised MEAN over first M=min(3,k)
                            queries' paq vectors), reused. SAME scorer as paq -> LB95(paq - paq_stale) isolates
                            REVERSIBILITY and nothing else.
  gold_frequency_static  [ISOLATION, gold-informed static]  the top-k pages by GOLD-frequency across the doc's queries,
                            one fixed subset reused. A STRONG gold-informed static (uses gold; NOT accuracy-optimal, NOT a ceiling,
                            not deployable). If paq can't beat this, reversibility buys nothing over a fixed subset.
  snapkv_stale [reported]  SnapKV obs-window, committed from a normalised MEAN over the first M queries, reused.
  h2o/fastv/lookm/kvzip [reported, DEMOTED]  canonical evictors, committed once — but <= random gold-recall
                            (strawman-attackable), so they are NOT the honest comparators. fastv = context-only
                            proxy; lookm -> H2O on image-only pages; kvzip = recv_max proxy (Kim 2505.23416).
  random,trunc [reported]  fixed subset, committed once.
  snapkv_fresh [REFERENCE]  SnapKV re-run per query (query-aware reference; beating it is NOT required — weak port).
  full, oracle [REFERENCE]  reference rows / gold-evidence (oracle is NOT a strict ceiling — paq beat it on ~13 q).

OOM-SAFE CAPTURE (smoke-GREEN on Qwen3-VL): H2O/FastV/KVzip via PER-LAYER FORWARD HOOKS during a CHUNKED prefill
with output_attentions=FALSE — under eager attention each layer materialises its (1,H,q,k) weights inside the
module; the hook reduces (fp32-accum column-sum / running-max / layer-2 last-row) and DISCARDS, holding ONE
layer at a time. NEVER output_attentions=True on the full context (all-layers -> ~77GB text OOM / vision cuDNN
crash). A capture guard hard-fails if no hook sees weights. paq/attn_max/snapkv use the short question-preview.

BELIEF GATE (orchestrator FREEZES before GPU) — ISOLATION of the reversibility mechanism (reviewers' demand;
the old best-of-family gate false-passed because snapkv_stale is a weak static selector):
  PRIMARY: pooled over the two vision cells, complete-cases, DOC-CLUSTER paired bootstrap (equal cell weighting;
  LB95 := lower end of a two-sided 95% CI [2.5th pct]), in ACCURACY. Reversibility is ISOLATED iff BOTH
      LB95(paq - paq_stale) > 0   AND   LB95(paq - gold_frequency_static) > 0.
  REVERSIBILITY_ISOLATED -> fund the >=500 confirmatory (headline: per-query re-selection > commit-once at
  matched page budget, mechanism-isolated). REVERSIBILITY_NOT_ISOLATED (either includes 0) -> a good single
  commitment matches per-query re-selection -> only the thin/known 'qattn > SnapKV' survives -> DO NOT fund.
  Power floors (enforced): both vision cells + >=50 complete queries & >=15 docs per cell (else INSUFFICIENT).
  SECONDARY (reported, not belief): best-of-family endpoint + paq-vs-honest-comparators (paq_stale/gold_frequency_static/
  snapkv_stale/snapkv_fresh) + all-query AND answerable(oracle>0) subset.
  Strata are EXPLORATORY (document-level split; NOT gate criteria): commitment_pressure (=distinct_gold /
  (0.05*n_pages)), gold_dispersion — reversibility is HYPOTHESISED largest under high commitment pressure.

CELLS: longdocurl + mmlongdoc (multi-query docQA, vision, 64K page-routing) = the PAQ regime. counting (MM-NIAH
counting-text, single-query, 8-128K) = text-path OOM-safe smoke + rescope-fallback (dispersed needles).

Usage: `--selftest` (CPU) | `--pin [--min-docs N] [--min-q N]` (CPU, builds research/paq_pinned_subset.json) |
       `--smoke [--cell ...]` | `--run [--cell longdocurl|mmlongdoc|counting|vision|all] [--gate-only]` |
       `--score FILE`.  (--smoke/--run are GPU paths — the orchestrator runs them.)
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import c1_selector as C1
import qselect_kv as Q         # reuse the PURE helpers (maxpool1d, select_budget, lookm_from_h2o, ...)
import mmlb_scoring

DOCQA_DIR = "data/mmlongbench/mmlb_data/documentQA"
CELL_FILES = {"longdocurl": "longdocurl_K64.jsonl", "mmlongdoc": "mmlongdoc_K64.jsonl"}
CELL_IMG_PREFIX = {"longdocurl": "longdocurl", "mmlongdoc": "mmlongbench-doc"}
PIN = "research/paq_pinned_subset.json"            # FROZEN v2 SCREEN pin (chmod 444, committed ca66292) — default
CONFIRM_PIN = "research/paq_confirm_pin.json"      # the >=500-query CONFIRMATORY pin (separate; screen stays frozen)
SCREEN_PIN_SHA256 = "b194ed84d7d5cfcd0c3b8c69b969187191a6de1d30cd2ba116fcc4be5433a0e1"   # immutability check
OUT = "research/paq_results.jsonl"
VERDICT = "research/paq_verdict.json"

BUDGETS = [0.025, 0.05, 0.10]
GATE_R = 0.05
FASTV_LAYER = 2
SNAPKV_POOL = 13
PREFILL_CHUNK = 512
MAX_UNION_PAGES = 110              # union own-doc pages fitting ~64K at read res
MIN_DOCS = 30                      # pin floor per cell (doc-cluster bootstrap needs docs, not just queries)
MIN_Q = 100                        # pin floor per cell (query-instances)
STALE_M = 3                        # stale arms commit from an aggregate over the first M=min(M,k) queries

# reversibility taxonomy (the heart of PAQ) — enforced in select_arm + proven in the selftest.
# THE BELIEF GATE (v2, reviewer-demanded ISOLATION): reversibility is real ONLY if PAQ (re-select per query)
# beats its OWN scorer committed once (paq_stale) AND the GOLD-INFORMED static (gold_frequency_static).
# paq_stale isolates the mechanism (SAME scorer, only reversibility differs); gold_frequency_static is a strong gold-informed static of
# any commit-once strategy. snapkv_stale's weakness was a weak-static-selector artifact, not the cost of committing.
STALE_ARMS = ("paq_stale", "gold_frequency_static", "snapkv_stale", "h2o", "fastv", "lookm", "kvzip", "random", "trunc")
RESELECT_ARMS = ("paq", "attn_max", "snapkv_fresh")                                  # re-select per query
ISOLATION_COMPARATORS = ("paq_stale", "gold_frequency_static")     # BOTH must be beaten (LB95>0) to believe the mechanism
HONEST_COMPARATORS = ("paq_stale", "gold_frequency_static", "snapkv_stale", "snapkv_fresh")    # the fair comparators
# DEPLOYABLE query-conditioned RETRIEVAL comparators (the AAAI #1-threat experiment). Produced by the GPU merge
# script scripts/paq_retrieval_arms.py and REPORTED here if present; they are NOT in ALL_ARMS/the gate, so the
# frozen belief-gate math and re-scoring of the retrieval-free confirmatory are unchanged.
RETRIEVAL_ARMS = ("retrieval_fresh", "retrieval_stale", "clip_fresh")
QUERY_AGNOSTIC_FAMILY = ("h2o", "fastv", "lookm", "kvzip", "random", "trunc")        # SECONDARY (<= random recall)
BEAT_FAMILY = ("snapkv_stale",) + QUERY_AGNOSTIC_FAMILY   # secondary best-of-family endpoint (reported, not belief)
ALL_ARMS = (*STALE_ARMS, *RESELECT_ARMS)
# --gate-only = ALL arms but only at b=5% and skipping the full-context read (the isolation gate needs paq,
# paq_stale, gold_frequency_static, and oracle; the secondary endpoints need the rest).
GATE_ARMS = ALL_ARMS


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE — reversibility selection dispatch, diversity strata, endpoint (CPU-selftestable, no torch)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def select_arm(arm: str, budget: float, tokens: List[int],
               stale_scores: Dict[str, List[float]], perq_scores: Dict[str, List[float]]) -> List[int]:
    """THE reversibility mechanism. STALE arms select from the DOC-LEVEL committed scores (identical for every
    query of the doc); RESELECT arms select from THIS query's scores. Both at matched token budget b."""
    if arm in STALE_ARMS:
        return Q.select_budget(stale_scores[arm], tokens, budget)
    if arm in RESELECT_ARMS:
        return Q.select_budget(perq_scores[arm], tokens, budget)
    raise KeyError(f"unknown arm {arm}")


def gold_jaccard_dist(gold_sets: List[set]) -> float:
    """Mean pairwise (1 - Jaccard) over the doc's per-query gold-page sets. High => queries hit DIFFERENT pages
    => a single eviction cannot serve them => PAQ's reversibility should help most (pre-registered mechanism)."""
    if len(gold_sets) < 2:
        return 0.0
    tot, n = 0.0, 0
    for i in range(len(gold_sets)):
        for j in range(i + 1, len(gold_sets)):
            a, b = gold_sets[i], gold_sets[j]
            u = len(a | b)
            jac = (len(a & b) / u) if u else 1.0
            tot += 1.0 - jac; n += 1
    return tot / n


def doc_diversity(queries: List[Dict], n_pages: int, gate_r: float = GATE_R) -> Dict:
    """EXPLORATORY doc-level query-diversity metrics (NOT gate criteria; embedding spread added at GPU-time if
    desired). commitment_pressure = distinct_gold_pages / (gate_r * n_pages) = how many times over the b-budget
    capacity the doc's queries need — >1 means NO single committed subset can cover all queries (the regime
    where PAQ's reversibility must help). gold_dispersion is the PRIMARY axis (more variance than the near-
    saturated gold_jaccard_dist on docQA)."""
    gold_sets = [set(q["gold_page_indices"]) for q in queries]
    distinct = len(set().union(*gold_sets)) if gold_sets else 0
    cap = max(1e-9, gate_r * n_pages)
    return {"gold_dispersion": (distinct / n_pages) if n_pages else 0.0,
            "gold_jaccard_dist": round(gold_jaccard_dist(gold_sets), 4),
            "n_distinct_gold_pages": distinct,
            "commitment_pressure": round(distinct / cap, 3)}


def cluster_lb95(rows: List[Dict], key_a: str, key_b: str, n_boot: int = 10000, seed: int = 0) -> Dict:
    """Doc-CLUSTER paired bootstrap with EQUAL CELL weighting. rows: dicts with 'cell','doc_name' and 0/1 acc at
    key_a,key_b. Resamples DOCUMENTS (not queries) with replacement within each cell — a doc's queries move
    together because they share the doc AND the one committed stale subset, so query-level bootstrap is
    anti-conservative pseudoreplication (Sol #5). Statistic = UNWEIGHTED mean over cells of each cell's mean
    per-query diff. LB95 := 2.5th percentile = lower end of a TWO-sided 95% CI (equivalently a one-sided 97.5% bound), NOT 'one-sided 95%'; UB95 := 97.5th percentile."""
    import random as _r
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["cell"]][r["doc_name"]].append(r[key_a] - r[key_b])
    cells = sorted(by)

    def cell_mean(cd, docs):
        vals = [d for doc in docs for d in cd[doc]]
        return (sum(vals) / len(vals)) if vals else 0.0

    point = sum(cell_mean(by[c], list(by[c])) for c in cells) / len(cells) if cells else 0.0
    rng = _r.Random(seed); dist = []
    for _ in range(n_boot):
        cm = []
        for c in cells:
            docs = list(by[c])
            samp = [docs[rng.randrange(len(docs))] for _ in docs]     # resample DOCS with replacement
            cm.append(cell_mean(by[c], samp))
        dist.append(sum(cm) / len(cm))
    dist.sort()
    return {"delta": point, "lb95": dist[int(0.025 * n_boot)], "ub95": dist[int(0.975 * n_boot)],
            "n_docs": sum(len(by[c]) for c in cells), "n_q": len(rows)}


def endpoint_cluster(rows: List[Dict], method_key: str, family: Sequence[str] = BEAT_FAMILY,
                     extra_refs=("snapkv_fresh", "oracle", "paq", "attn_max")) -> Optional[Dict]:
    """BEST-OF-FAMILY endpoint via doc-cluster bootstrap: gate PASS = min_f LB95(method - f) > 0 over EVERY
    faithful stale family member f (incl kvzip) — beating the mean-best alone is NOT enough (Sol #1). rows are
    COMPLETE-CASES (every compared arm scored)."""
    if not rows:
        return None
    acc = lambda k: sum(r[k] for r in rows) / len(rows)
    fam = [f for f in family if f in rows[0]]
    lbs = {f: cluster_lb95(rows, method_key, f) for f in fam}
    accs = {f: acc(f) for f in fam}
    best = max(fam, key=lambda f: accs[f]) if fam else None
    out = {"method": method_key, "method_acc": acc(method_key), "family_accs": accs, "best_family": best,
           "vs_best_family": lbs.get(best), "per_family_lb95": {f: lbs[f]["lb95"] for f in fam},
           "min_lb95_over_family": min((lbs[f]["lb95"] for f in fam), default=None),
           "beat_ALL_family_lb95": all(lbs[f]["lb95"] > 0 for f in fam) if fam else False}
    for ref in extra_refs:
        if ref != method_key and rows and ref in rows[0]:
            out[f"vs_{ref}"] = cluster_lb95(rows, method_key, ref); out[f"{ref}_acc"] = acc(ref)
    return out


def isolation_verdict(rows: List[Dict]) -> Optional[Dict]:
    """THE BELIEF GATE (reviewer-demanded). Reversibility is ISOLATED iff PAQ (re-select per query) beats BOTH
    (a) paq_stale — its OWN scorer committed once (same scorer -> the delta IS reversibility) AND (b) gold_frequency_static
    — a strong GOLD-INFORMED static commitment (uses gold; not accuracy-optimal, not a ceiling). Both LB95>0 in ACCURACY,
    doc-clustered, pooled over cells. If EITHER includes 0 -> REVERSIBILITY_NOT_ISOLATED (the only surviving
    claim is the thin/known 'our qattn selector > SnapKV'; do NOT fund the confirmatory)."""
    if not rows or "paq" not in rows[0]:
        return None
    vs_stale = cluster_lb95(rows, "paq", "paq_stale")
    vs_static = cluster_lb95(rows, "paq", "gold_frequency_static")
    isolated = (vs_stale["lb95"] > 0) and (vs_static["lb95"] > 0)
    acc = lambda k: sum(r[k] for r in rows) / len(rows)
    return {"paq_acc": acc("paq"), "paq_stale_acc": acc("paq_stale"), "gold_frequency_static_acc": acc("gold_frequency_static"),
            "LB95_paq_minus_paq_stale": vs_stale, "LB95_paq_minus_gold_frequency_static": vs_static,
            "ISOLATED": isolated,
            "verdict": "REVERSIBILITY_ISOLATED" if isolated else "REVERSIBILITY_NOT_ISOLATED"}


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE — pin builder (union-of-own-doc-pages doc context)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _pageno(fn: str) -> Optional[int]:
    m = re.search(r"_page(\d+)\.jpg$", fn)
    return int(m.group(1)) if m else None


def _docof(fn: str) -> Optional[str]:
    return fn.split("/")[1] if "/" in fn else None


def build_pin(min_docs: int = MIN_DOCS, min_q: int = MIN_Q, max_pages: int = MAX_UNION_PAGES, seed: int = 0,
              out_path: str = PIN):
    """Build+write a pin at out_path. Group each cell's raw K64 records BY doc_name; the doc context = the UNION
    of that doc's own-doc page images across all its queries (guarantees every query's gold is present; drops
    cross-doc 64K padding). Keep docs with >=3 gold-bearing queries and union <= max_pages (~64K). Sample docs
    (seed-frozen ARRIVAL ORDER) until BOTH floors are met: >= min_docs docs (the doc-cluster bootstrap needs
    docs, not just queries) AND >= min_q query-instances per cell; if a cell has fewer eligible docs, take ALL.
    SAME seed + eligibility as the screen pin -> the confirmatory (larger floors) is a SUPERSET (same prefix)."""
    if os.path.exists(out_path) and not os.access(out_path, os.W_OK):
        raise PermissionError(f"{out_path} is read-only (frozen) — refusing to clobber. Build to a new path "
                              f"(e.g. --pin {CONFIRM_PIN}) or chmod +w first.")
    manifest = {"screen": "PAQ-multiquery-docqa", "seed": seed, "regime": "prefill-once-ask-many-PAGE-ROUTING",
                "estimand": "query-conditioned PAGE selection @ matched PAGE budget (NOT token-level KV decode)",
                "doc_context": "union of own-doc page images across the doc's K64 queries",
                "floors": {"min_docs_per_cell": min_docs, "min_queries_per_cell": min_q},
                "max_union_pages": max_pages, "stale_M": STALE_M,
                "cells": {}, "source_sha256": {}}
    docs_out = []
    for cell, fn in CELL_FILES.items():
        path = os.path.join(DOCQA_DIR, fn)
        manifest["source_sha256"][fn] = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        by = collections.defaultdict(list)
        for line in open(path):
            r = json.loads(line)
            by[r["doc_name"]].append(r)
        # eligible docs: >=3 gold-bearing queries, union own-doc pages <= max_pages
        eligible = []
        for dn, rs in by.items():
            rs = [r for r in rs if (r.get("ans_page_list") or [])]
            if len(rs) < 3:
                continue
            own = {}
            for r in rs:
                for p in r["page_list"]:
                    if _docof(p) == dn:
                        own[_pageno(p)] = p            # page number -> image path (dedup)
            pages = [own[k] for k in sorted(own)]      # doc pages in page-number order
            if not pages or len(pages) > max_pages:
                continue
            num2idx = {_pageno(p): i for i, p in enumerate(pages)}
            queries = []
            for r in rs:
                gi = sorted(num2idx[a] for a in (r["ans_page_list"] or []) if a in num2idx)
                if not gi:
                    continue
                queries.append({"id": r["id"], "question": r["question"], "answer": r["answer"],
                                "answer_format": r.get("answer_format"), "gold_page_indices": gi,
                                "answer_sources": r.get("answer_sources"), "answer_len": len(str(r["answer"]))})
            if len(queries) < 3:
                continue
            eligible.append({"cell": cell, "doc_name": dn, "n_pages": len(pages),
                             "page_images": pages, "target_tokens": 65536, "queries": queries})
        rng = random.Random(seed)
        rng.shuffle(eligible)
        chosen, nq = [], 0
        for d in eligible:                                 # stop only once BOTH floors are met
            chosen.append(d); nq += len(d["queries"])
            if len(chosen) >= min_docs and nq >= min_q:
                break
        for d in chosen:
            d["diversity"] = doc_diversity(d["queries"], d["n_pages"])
        docs_out.extend(chosen)
        nqs = sum(len(d["queries"]) for d in chosen)
        manifest["cells"][cell] = {"n_docs": len(chosen), "n_queries": nqs,
                                   "mean_pages": round(sum(d["n_pages"] for d in chosen) / max(1, len(chosen)), 1),
                                   "eligible_docs": len(eligible),
                                   "floors_met": len(chosen) >= min_docs and nqs >= min_q}
    manifest["pin_name"] = os.path.basename(out_path)
    obj = {"manifest": manifest, "docs": docs_out}
    json.dump(obj, open(out_path, "w"), indent=1)
    manifest["pin_sha256"] = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    json.dump(obj, open(out_path, "w"), indent=1)       # rewrite with self-hash for the orchestrator to freeze
    print(json.dumps(manifest, indent=2))
    print(f"[written] {out_path}  (NOT frozen — orchestrator chmod-444 + records sha256)")
    return obj


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (pure) — incl. the STALE-commit-once vs PAQ-reselect reversibility proof (no model)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    # diversity + commitment-pressure metrics
    assert doc_diversity([{"gold_page_indices": [0]}, {"gold_page_indices": [5]}], 10)["gold_jaccard_dist"] == 1.0
    assert doc_diversity([{"gold_page_indices": [0, 1]}, {"gold_page_indices": [0, 1]}], 10)["gold_jaccard_dist"] == 0.0
    dd = doc_diversity([{"gold_page_indices": [0]}, {"gold_page_indices": [1]}, {"gold_page_indices": [0]}], 40,
                       gate_r=0.05)
    assert dd["n_distinct_gold_pages"] == 2 and dd["gold_dispersion"] == 0.05
    assert dd["commitment_pressure"] == round(2 / (0.05 * 40), 3) == 1.0   # 2 distinct golds == b=5% capacity(2)

    # ── stale aggregates: MIN-MAX-normalise each query vector, then MEAN over first M (Sol #4) ──
    assert minmax([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5] and minmax([5.0, 5.0]) == [0.0, 0.0]
    # q1 favours page0, q2 favours page1 (different magnitudes); normalised mean must NOT be dominated by q2
    sp = stale_paq([[10.0, 0.0, 0.0], [0.0, 1.0, 0.0]], m=3)
    assert sp == [0.5, 0.5, 0.0], sp        # each query contributes [1,0,0]/[0,1,0] after min-max -> mean
    assert stale_paq([[9.0, 1.0, 0.0]]) == minmax([9.0, 1.0, 0.0])          # k=1 -> just the normalised vector
    # gold_frequency = per-page count across the doc's queries
    assert gold_frequency([{"gold_page_indices": [1]}, {"gold_page_indices": [1, 2]}], 4) == [0.0, 2.0, 1.0, 0.0]

    # ── REVERSIBILITY PROOF: stale arms commit ONCE (same keepset every query); reselect arms differ. ──
    n = 8; tokens = [1] * n; budget = 0.25
    stale = {a: [0.0] * n for a in STALE_ARMS}
    for a in STALE_ARMS:
        stale[a][1] = 1.0; stale[a][2] = 0.9
    def pv(gold):
        return {k: [9 if i == gold else 0 for i in range(n)] for k in ("paq", "attn_max", "snapkv_fresh")}
    perq = {0: pv(0), 1: pv(5), 2: pv(7)}
    for a in STALE_ARMS:
        ks = [select_arm(a, budget, tokens, stale, perq[qi]) for qi in perq]
        assert all(k == ks[0] for k in ks), f"STALE arm {a} must NOT change across queries"
    for a in RESELECT_ARMS:
        ks = [select_arm(a, budget, tokens, stale, perq[qi]) for qi in perq]
        assert ks[0] != ks[1] != ks[2] and 0 in ks[0], f"RESELECT arm {a} MUST re-select per query"

    # ── doc-cluster bootstrap (Sol #5): resamples DOCS; a lone strong doc cannot masquerade as many queries ──
    rows_cluster = ([{"cell": "c1", "doc_name": "A", "m": 1, "f": 0} for _ in range(3)] +
                    [{"cell": "c1", "doc_name": "B", "m": 0, "f": 0} for _ in range(3)])
    cl = cluster_lb95(rows_cluster, "m", "f", n_boot=2000)
    assert cl["n_docs"] == 2 and cl["lb95"] <= 0.0, cl        # 2 clusters -> wide CI, not significant

    # ── THE BELIEF GATE = ISOLATION. paq must beat BOTH paq_stale AND gold_frequency_static in ACCURACY. ──
    def isorows(paq, paq_stale, gold_frequency_static, ndocs=8):
        return [{"cell": c, "doc_name": f"{c}{d}", "paq": paq, "paq_stale": paq_stale, "gold_frequency_static": gold_frequency_static}
                for c in ("c1", "c2") for d in range(ndocs)]
    # (a) paq beats both -> ISOLATED
    iv = isolation_verdict(isorows(1, 0, 0))
    assert iv["ISOLATED"] and iv["verdict"] == "REVERSIBILITY_ISOLATED"
    # (b) paq_stale TIES paq (its own scorer committed once is as good) -> NOT isolated (coordinator's case)
    iv2 = isolation_verdict(isorows(1, 1, 0))
    assert not iv2["ISOLATED"] and iv2["verdict"] == "REVERSIBILITY_NOT_ISOLATED", iv2
    assert iv2["LB95_paq_minus_paq_stale"]["lb95"] <= 0
    # (c) gold_frequency_static (gold-informed static) matches paq even though paq beats paq_stale -> still NOT isolated
    iv3 = isolation_verdict(isorows(1, 0, 1))
    assert not iv3["ISOLATED"] and iv3["LB95_paq_minus_gold_frequency_static"]["lb95"] <= 0

    # ── SECONDARY best-of-family endpoint still works with paq as method (kvzip counterexample) ──
    def mkrows(accs):
        return [{"cell": "c1", "doc_name": f"d{d}", **accs} for d in range(4) for _ in range(3)]
    ce = mkrows({"paq": 1, "snapkv_stale": 0, "h2o": 0, "fastv": 0, "lookm": 0, "kvzip": 1, "random": 0, "trunc": 0})
    assert not endpoint_cluster(ce, "paq")["beat_ALL_family_lb95"] and endpoint_cluster(ce, "paq")["best_family"] == "kvzip"

    # ── PIN IMMUTABILITY: the frozen SCREEN pin must be byte-identical (the isolation result stays reproducible);
    #    the CONFIRM pin (if built) must meet its floors (>=80 docs & >=250 q / cell). Both guarded by existence. ──
    if os.path.exists(PIN):
        assert hashlib.sha256(open(PIN, "rb").read()).hexdigest() == SCREEN_PIN_SHA256, \
            "FROZEN SCREEN PIN CHANGED — the isolation result is no longer reproducible; restore it from git"
        sm = json.load(open(PIN))["manifest"]["cells"]
        assert all(v["n_docs"] == 30 for v in sm.values()), sm
    if os.path.exists(CONFIRM_PIN):
        cm = json.load(open(CONFIRM_PIN))["manifest"]["cells"]
        for c, v in cm.items():
            assert v["n_docs"] >= 80 and v["n_queries"] >= 250, (c, v)   # confirmatory floors
    print("paq selftest: OK (minmax/stale_paq/gold_freq, REVERSIBILITY, doc-cluster bootstrap, ISOLATION belief "
          "gate incl paq_stale-ties-paq -> NOT_ISOLATED, secondary best-of-family, pin immutability + floors)")
    hook_faithfulness_check()


def hook_faithfulness_check():
    """FAITHFULNESS on a tiny CPU model via the ACTUAL hook path: verify (1) the per-layer forward-hook capture
    works with output_attentions=FALSE (the OOM-safe fix), (2) the query-agnostic family (h2o/fastv/kvzip) is
    INVARIANT to the question and the STALE snapkv commits from the first-M queries, (3) ours/attn_max/snapkv_fresh
    change with the question. Tiny random-init GPT2 (eager), no download."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=256, n_positions=512, n_embd=128, n_layer=4, n_head=8, attn_implementation="eager")
    model = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        for blk in model.transformer.h:
            blk.attn.c_attn.weight.mul_(6.0)
    enc = lambda s: ([min(255, ord(c)) for c in s][:400] or [32])
    be = HookedBackend(model, enc, device="cpu", prefill_chunk=16)

    chunks = ["the penguin counted three keys in the drawer", "a distractor about weather",
              "the fox found two coins by the river", "unrelated filler sentence here"]
    ids, spans = be.spans(chunks)
    ag = be.self_scores(ids)                                   # query-AGNOSTIC (chunked prefill + hooks)
    q1 = be.query_scores(ids, enc("\n\nQuestion: how many keys"))
    q2 = be.query_scores(ids, enc("\n\nQuestion: where are the coins"))

    def perchunk(tok_scores, agg="max"):
        return Q.chunk_agg(tok_scores, spans, agg)

    inv = {}
    for k in ("recv_sum", "recv_max", "l2"):                   # h2o / kvzip / fastv signals
        inv[k] = perchunk(ag[k])
    # invariance is structural: ag never saw a question. Recompute to confirm determinism (hook has no state leak)
    ag2 = be.self_scores(ids)
    for k in ("recv_sum", "recv_max", "l2"):
        d = max(abs(x - y) for x, y in zip(ag[k], ag2[k]))
        assert d == 0.0, f"query-agnostic {k} not deterministic across calls (hook state leak): {d}"
    ours1, ours2 = perchunk(q1["qtok"]), perchunk(q2["qtok"])
    assert any(abs(a - b) > 1e-6 for a, b in zip(ours1, ours2)), "ours (qattn) must change with the question"
    print("paq HOOK-FAITHFULNESS: OK  (per-layer hooks capture with output_attentions=False; agnostic signals "
          "deterministic & query-free; qattn query-dependent)")
    print(f"    h2o(recv_sum) per-chunk = {Q._r(inv['recv_sum'])}   (INVARIANT to question by construction)")
    print(f"    kvzip(recv_max)         = {Q._r(inv['recv_max'])}")
    print(f"    fastv(layer2 last-row)  = {Q._r(inv['l2'])}")
    print(f"    ours qattn  q1={Q._r(ours1)}  q2={Q._r(ours2)}   (CHANGES with question)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU — OOM-safe per-layer forward-hook attention capture (text + vision)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def _find_decoder_attn(model):
    """Language-decoder self-attention submodules in layer order (exclude the vision encoder). Matches Qwen3-VL
    (`...language_model.layers.<i>.self_attn`) and the tiny CPU GPT2 (`transformer.h.<i>.attn`)."""
    pat = re.compile(r"(?:layers|h)\.(\d+)\.(?:self_attn|attn)$")
    mods = []
    for name, mod in model.named_modules():
        m = pat.search(name)
        if m and "visual" not in name and "vision" not in name:
            mods.append((int(m.group(1)), name, mod))
    mods.sort(key=lambda t: t[0])
    return [(n, mod) for _, n, mod in mods]


class HookedBackend:
    """OOM-safe attention scorer over a generic eager causal LM. Per-layer forward hooks reduce each layer's
    (1,H,q,k) attention to running per-KV-position statistics and DISCARD it (peak = ONE layer's attention).
    Never uses output_attentions=True on the full context (the bug the coordinator caught)."""

    def __init__(self, model, encode: Callable[[str], List[int]], device="cuda",
                 prefill_chunk: int = PREFILL_CHUNK, fastv_layer: int = FASTV_LAYER):
        import torch
        self.torch = torch
        self.model = model; self.encode = encode; self.device = device
        self.prefill_chunk = prefill_chunk; self.fastv_layer = fastv_layer
        self.mods = _find_decoder_attn(model)
        self.n_layers = len(self.mods)
        assert self.n_layers > 0, "no decoder attention modules found — check the model structure"
        # capture state (set by self_scores / query_scores before each forward)
        self._mode = None; self._final = False; self._n_ctx = 0; self._captured = 0
        self.recv_sum = None; self.recv_max = None; self.l2 = None
        self.q_tok = None; self.q_last = None
        self._handles = [mod.register_forward_hook(self._mk(i)) for i, (_, mod) in enumerate(self.mods)]

    def _mk(self, layer_idx):
        torch = self.torch
        def hook(module, inp, out):
            a = None
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(o) and o.dim() == 4:      # (B, H, q, k) attention weights
                    a = o; break
            if a is None:
                return
            self._captured += 1
            a0 = a[0]                                         # (H, q, k) — kept in model dtype (bf16 on GPU)
            k = a0.shape[-1]
            f32 = self.torch.float32
            # fp32-ACCUMULATOR reductions (dtype= arg) avoid a full fp32 copy of a0 (~8GB/layer @128K) — the
            # big (H,q,k) tensor is never upcast; only the small (k,) result is materialised, then discarded.
            if self._mode == "self":
                self.recv_sum[:k] += a0.sum(dim=(0, 1), dtype=f32).cpu()          # H2O: accumulated received
                self.recv_max[:k] = torch.maximum(self.recv_max[:k], a0.amax(dim=(0, 1)).float().cpu())  # KVzip
                if layer_idx == min(self.fastv_layer, self.n_layers - 1) and self._final:
                    self.l2[:k] = a0[:, -1, :].mean(dim=0, dtype=f32).cpu()       # FastV: last-token->ctx @L2
            elif self._mode == "query":
                nc = self._n_ctx
                self.q_tok[:nc] += a0.mean(dim=(0, 1), dtype=f32)[:nc].cpu()      # ours: mean heads+question rows
                self.q_last[:nc] += a0[:, -1, :nc].mean(dim=0, dtype=f32).cpu()   # last-row (reported envelope alt)
        return hook

    def close(self):
        for h in self._handles:
            h.remove()

    def _check_captured(self):
        """Loud failure if NO hook saw a 4D attention tensor (the module returned attn_weights=None under
        output_attentions=False). This is the #1 smoke risk: if it fires, force weights via a different route
        (monkeypatch the eager attention fn to stash column-sums) rather than silently scoring zeros."""
        if self._captured == 0:
            raise RuntimeError(
                "OOM-safe hook captured NO attention weights — this model's eager attention module does not "
                "RETURN attn_weights when output_attentions=False. Fix: monkeypatch the eager attention function "
                "to expose weights, or thread output_attentions per-layer. Do NOT proceed (scores would be 0).")

    def spans(self, chunk_texts):
        ids, spans = [], []
        for t in chunk_texts:
            cid = self.encode(t) or self.encode(" ")
            spans.append((len(ids), len(ids) + len(cid))); ids.extend(cid)
        return ids, spans

    def self_scores(self, ids, past=None, n_ctx=None):
        """QUERY-AGNOSTIC per-KV-position stats via chunked prefill (output_attentions=False) + hooks. Returns
        recv_sum (H2O), recv_max (KVzip), l2 (FastV) and the retained KV cache (for the per-query passes)."""
        torch = self.torch
        n = n_ctx or len(ids)
        self.recv_sum = torch.zeros(n); self.recv_max = torch.zeros(n); self.l2 = torch.zeros(n)
        self._mode = "self"; self._final = False; self._captured = 0
        with torch.no_grad():
            for c in range(0, len(ids), self.prefill_chunk):
                x = torch.tensor([ids[c:c + self.prefill_chunk]], device=self.device)
                self._final = (c + x.shape[1] >= len(ids))
                out = self.model(input_ids=x, past_key_values=past, use_cache=True, output_attentions=False)
                past = out.past_key_values
        self._mode = None; self._check_captured()
        return {"recv_sum": self.recv_sum.tolist(), "recv_max": self.recv_max.tolist(),
                "l2": self.l2.tolist(), "past": past}

    def query_scores(self, ids, q_ids, past=None, n_ctx=None):
        """QUERY-AWARE per-KV-position qattn. If `past` (retained doc KV) is given, only the question is
        forwarded (PAQ re-use); else the context is prefilled first. Hooks accumulate the question-row attention
        over the context (output_attentions never True). Returns per-context-token qattn."""
        torch = self.torch
        n = n_ctx or len(ids)
        if past is None:
            with torch.no_grad():
                for c in range(0, len(ids), self.prefill_chunk):
                    x = torch.tensor([ids[c:c + self.prefill_chunk]], device=self.device)
                    past = self.model(input_ids=x, past_key_values=past, use_cache=True,
                                      output_attentions=False).past_key_values
        self.q_tok = torch.zeros(n); self.q_last = torch.zeros(n)
        self._mode = "query"; self._n_ctx = n; self._captured = 0
        with torch.no_grad():
            q = torch.tensor([q_ids], device=self.device)
            self.model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=False)
        self._mode = None; self._check_captured()
        return {"qtok": (self.q_tok / self.n_layers).tolist(), "qlast": (self.q_last / self.n_layers).tolist()}


def _load_model_eager():
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    return model, proc


# ── per-unit score construction (shared) ──
def _family_from_signals(recv_sum, recv_max, l2, spans_or_runs, is_text, vision):
    """Build the QUERY-AGNOSTIC stale family per-unit scores from the self-attn signals. Agg is per-page MEAN
    (vision, c1-validated) / per-chunk MAX (text, niah-validated) — held constant across arms."""
    agg = "mean" if vision else "max"
    if vision:
        h2o = C1.per_page_scores(recv_sum, spans_or_runs, agg)
        kvzip = C1.per_page_scores(recv_max, spans_or_runs, agg)
        fastv = C1.per_page_scores(l2, spans_or_runs, agg)
    else:
        h2o = Q.chunk_agg(recv_sum, spans_or_runs, agg)
        kvzip = Q.chunk_agg(recv_max, spans_or_runs, agg)
        fastv = Q.chunk_agg(l2, spans_or_runs, agg)
    lookm = Q.lookm_from_h2o(h2o, is_text)              # H2O ranking + text-prior; all-image -> == h2o
    return {"h2o": h2o, "fastv": fastv, "lookm": lookm, "kvzip": kvzip}


def _query_units(qtok, spans_or_runs, vision):
    """Per-unit scores from ONE query's qattn (head/layer/token-averaged POST-SOFTMAX attention). paq = mean-agg
    (deployable); attn_max = max-agg (sharpest per-unit attention — NOT a class ceiling; paq can beat it, so it
    is only a second training-free selector, not an oracle); snapkv = maxpool(kernel13) then agg (SnapKV pooling
    over the observation window = the appended question). paq is THE method; attn_max is reported only."""
    if vision:
        paq = C1.per_page_scores(qtok, spans_or_runs, "mean")
        attn_max = C1.per_page_scores(qtok, spans_or_runs, "max")
        snap = C1.per_page_scores(Q.maxpool1d(qtok, SNAPKV_POOL), spans_or_runs, "mean")
    else:
        paq = Q.chunk_agg(qtok, spans_or_runs, "max")
        attn_max = Q.chunk_agg(qtok, spans_or_runs, "max")
        snap = Q.chunk_agg(Q.maxpool1d(qtok, SNAPKV_POOL), spans_or_runs, "max")
    return {"paq": paq, "attn_max": attn_max, "snapkv": snap}


def minmax(v: List[float]) -> List[float]:
    """Min-max normalise a per-page score vector to [0,1] (flat vector -> zeros). Used so that when we aggregate
    several queries' score vectors, no single query's magnitude dominates the committed ranking."""
    lo, hi = min(v), max(v)
    if hi - lo < 1e-12:
        return [0.0] * len(v)
    return [(x - lo) / (hi - lo) for x in v]


def stale_snapkv(perq_snap: List[List[float]], m: int = STALE_M) -> List[float]:
    """Strongest-honest STALE SnapKV: commit ONE subset from an aggregate (element-wise MEAN of MIN-MAX-normalised
    vectors) over the FIRST m=min(m,k) queries' SnapKV page-scores (frozen arrival order), NOT q0 alone. Reused."""
    take = [minmax(s) for s in perq_snap[:max(1, min(m, len(perq_snap)))]]
    n = len(take[0])
    return [sum(s[i] for s in take) / len(take) for i in range(n)]


def stale_paq(perq_paq: List[List[float]], m: int = STALE_M) -> List[float]:
    """paq_stale (THE isolation ablation): PAQ's OWN mean-agg qattn scorer committed ONCE = the element-wise MEAN
    of the MIN-MAX-normalised first m=min(m,k) queries' paq page-score vectors (normalise BEFORE averaging so no
    single query dominates), reused for all k. Same scorer as `paq` — the ONLY difference from `paq` is that it
    commits once vs re-selects per query, so LB95(paq - paq_stale) > 0 isolates REVERSIBILITY (nothing else)."""
    take = [minmax(s) for s in perq_paq[:max(1, min(m, len(perq_paq)))]]
    n = len(take[0])
    return [sum(s[i] for s in take) / len(take) for i in range(n)]


def gold_frequency(queries: List[Dict], n_pages: int) -> List[float]:
    """gold_frequency_static score = per-page GOLD-frequency across the doc's queries (# queries whose gold set includes
    the page). select_budget on this = the top-k pages by gold-frequency = a STRONG GOLD-INFORMED static
    commitment (uses gold, so it is NOT deployable and NOT accuracy-optimal — a strong gold-informed reference,
    not a ceiling). If per-query paq cannot beat even this, reversibility buys little over a strong fixed subset."""
    freq = [0.0] * n_pages
    for q in queries:
        for g in q["gold_page_indices"]:
            if 0 <= g < n_pages:
                freq[g] += 1.0
    return freq


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU CONTEST — prefill-once, per-query re-select, matched-budget read (two-phase, memory-safe)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _coarse_content(proc, model, page_paths, page_tokens=128, target_total=3500):
    from PIL import Image
    n = len(page_paths); pt = max(32, min(page_tokens, target_total // max(1, n)))
    content = []
    for i, p in enumerate(page_paths):
        im = Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB")
        side = int((pt * 4) ** 0.5) * 28; w, h = im.size; sc = side / max(w, h)
        if sc < 1.0:
            im = im.resize((max(28, int(w * sc)), max(28, int(h * sc))), Image.LANCZOS)
        content += [{"type": "text", "text": f"Document page {i}: "}, {"type": "image", "image": im},
                    {"type": "text", "text": "\n"}]
    enc = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                   add_generation_prompt=False, return_dict=True, return_tensors="pt")
    return enc.to(model.device)


def _score_docs_vision(cell, docs, be, model, proc, budgets=BUDGETS, arms=ALL_ARMS):
    """PHASE A (vision): per doc -> coarse prefill ONCE (self-attn hooks) -> stale family; retain KV; per query
    -> qattn (re-use KV) -> paq/exact/snapkv_fresh. Returns keepsets per (doc,query,arm,budget) — no reads yet."""
    import torch
    img_tok = model.config.image_token_id
    sel = []
    for d in docs:
        pages = d["page_images"]; n = len(pages); ptoks = [1] * n
        try:
            enc = _coarse_content(proc, model, pages)
            ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok)
            assert len(runs) == n, f"runs {len(runs)} != pages {n}"
            n_ctx = len(ids)
            # self-attn (query-agnostic) via hooks over the coarse image context; retain KV
            be._mode = "self"; be._final = True; be._captured = 0
            be.recv_sum = torch.zeros(n_ctx); be.recv_max = torch.zeros(n_ctx); be.l2 = torch.zeros(n_ctx)
            with torch.no_grad():
                o = model(**enc, use_cache=True, output_attentions=False)   # hooks fire per layer, one at a time
            be._mode = None; be._check_captured(); past = o.past_key_values; del o
            recv_sum, recv_max, l2 = be.recv_sum.tolist(), be.recv_max.tolist(), be.l2.tolist()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [A] {cell}/{d['doc_name'][:24]} score-OOM skip", flush=True); continue
        stale_fam = _family_from_signals(recv_sum, recv_max, l2, runs, [False] * n, vision=True)
        # per-query qattn re-using the retained doc KV
        perq = {}
        for qi, qq in enumerate(d["queries"]):
            q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
            qs = be.query_scores(ids=None, q_ids=q_ids, past=past, n_ctx=n_ctx)
            perq[qi] = _query_units(qs["qtok"], runs, vision=True)
        rng = random.Random(0)
        stale = dict(stale_fam)
        stale["snapkv_stale"] = stale_snapkv([perq[qi]["snapkv"] for qi in range(len(d["queries"]))])  # first-M agg
        stale["paq_stale"] = stale_paq([perq[qi]["paq"] for qi in range(len(d["queries"]))])   # OWN scorer, once
        stale["gold_frequency_static"] = gold_frequency(d["queries"], n)                            # strong gold-informed static
        stale["random"] = [rng.random() for _ in range(n)]
        stale["trunc"] = [-i for i in range(n)]
        for qi, qq in enumerate(d["queries"]):
            pq = {"paq": perq[qi]["paq"], "attn_max": perq[qi]["attn_max"], "snapkv_fresh": perq[qi]["snapkv"]}
            keeps = {b: {a: select_arm(a, b, ptoks, stale, pq) for a in arms} for b in budgets}
            sel.append({"cell": cell, "doc_name": d["doc_name"], "n_pages": n, "vision": True,
                        "target_tokens": d["target_tokens"], "diversity": d["diversity"], "page_images": pages,
                        "qi": qi, "query": qq, "keeps": keeps, "ptoks": ptoks})
        print(f"  [A] {cell}/{d['doc_name'][:22]:22s} pages={n} q={len(d['queries'])} scored", flush=True)
    return sel


def _read_and_score_vision(sel, reader, read_full=True):
    """PHASE B (vision): render kept pages per (query,arm,budget), read, docqa-score. full/oracle read once/query
    (full skipped under --gate-only: the expensive all-pages read is not needed for the best-of-family gate)."""
    import torch
    out_f = open(OUT, "a")
    for s in sel:
        qq = s["query"]
        item = {"task": "docqa", "orig_id": s["doc_name"], "doc_name": s["doc_name"],
                "question": qq["question"], "answer": qq["answer"], "answer_format": qq["answer_format"],
                "gold": {"gold_page_indices": qq["gold_page_indices"]},
                "context_spec": {"page_images": s["page_images"], "n_pages": s["n_pages"]}}

        def read(keep):
            txt, im, q, sysp = K.render_context(item, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, im, q, sysp, s["target_tokens"])["output"], item)

        rec = {"cell": s["cell"], "doc_name": s["doc_name"], "qi": s["qi"], "vision": True,
               "n_pages": s["n_pages"], "answer_len": qq["answer_len"], "diversity": s["diversity"],
               "gold": qq["gold_page_indices"], "single": {}, "by_b": {}}
        try:
            if read_full:
                rec["single"]["full"] = read(list(range(s["n_pages"])))
            rec["single"]["oracle"] = read(qq["gold_page_indices"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [B] {s['doc_name'][:20]} read-OOM skip", flush=True); continue
        for b in s["keeps"]:
            row = {"acc": {}, "realized_tokens": {}, "gold_recall": {}}
            for a, keep in s["keeps"][b].items():
                try:
                    row["acc"][a] = read(keep)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); row["acc"][a] = None
                row["realized_tokens"][a] = Q.realized_tokens(keep, s["ptoks"])
                row["gold_recall"][a] = Q.needle_cov(keep, qq["gold_page_indices"])
            rec["by_b"][f"{b}"] = row
        out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        g = rec["by_b"][f"{GATE_R}"]["acc"]
        print(f"  [B] {s['cell'][:4]}/{s['doc_name'][:16]:16s} q{s['qi']} b={GATE_R} attn_max={g.get('attn_max')} "
              f"paq={g.get('paq')} snap_stale={g.get('snapkv_stale')} h2o={g.get('h2o')} "
              f"kvzip={g.get('kvzip')} full={rec['single'].get('full')} ora={rec['single']['oracle']}", flush=True)
    out_f.close()




def contest_counting(be, reader, smoke=0, budgets=BUDGETS, arms=ALL_ARMS, read_full=True):
    """TEXT single-query cell (OOM-safe hook smoke at 8-128K + rescope fallback). prefill-once (chunked, hooks)
    -> stale family; one query -> paq/attn_max/snapkv. stale==reselect trivially (1 query -> M=1)."""
    import torch
    pin = json.load(open(N.PIN)); items = pin["items"]
    if smoke:
        by = {}
        for it in items:
            by.setdefault(it["length_bucket"], []).append(it)
        items = sum(([by[L][i] for i in range(min(smoke, len(by[L])))] for L in N.FILES), [])
    out_f = open(OUT, "a")
    for it in items:
        raw = N._load_raw(it["length_bucket"], it["orig_id"]); ctxs = raw["ctxs"]
        il = raw.get("image_list", []); ii = 0
        for c in ctxs:
            if c.get("type") == "image":
                c["image"] = il[ii] if ii < len(il) else None; ii += 1
        texts = [c["text"] for c in ctxs]; ctoks = [max(1, int(c.get("len", 1))) for c in ctxs]
        is_text = [c.get("type") != "image" for c in ctxs]
        needle = [i for i, c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in raw["positive_ctxs"])]
        ids, spans = be.spans(texts)
        try:
            ag = be.self_scores(ids)
            qs = be.query_scores(ids, be.encode("\n\nQuestion: " + it["question"]), past=ag["past"], n_ctx=len(ids))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} score-OOM skip", flush=True); continue
        stale = _family_from_signals(ag["recv_sum"], ag["recv_max"], ag["l2"], spans, is_text, vision=False)
        qu = _query_units(qs["qtok"], spans, vision=False)
        rng = random.Random(0)
        stale["snapkv_stale"] = stale_snapkv([qu["snapkv"]])   # 1 query -> M=1 (stale==fresh trivially here)
        stale["paq_stale"] = stale_paq([qu["paq"]])            # 1 query -> == paq ranking (no reversibility)
        stale["gold_frequency_static"] = gold_frequency([{"gold_page_indices": needle}], len(ctxs))
        stale["random"] = [rng.random() for _ in ctxs]
        stale["trunc"] = [-i for i in range(len(ctxs))]
        pq = {"paq": qu["paq"], "attn_max": qu["attn_max"], "snapkv_fresh": qu["snapkv"]}
        rec = {"cell": "counting", "doc_name": it["uid"], "qi": 0, "vision": False,
               "length_bucket": it["length_bucket"], "answer_len": len(str(it["answer"])),
               "diversity": {"gold_jaccard_dist": 0.0, "gold_dispersion": 0.0, "commitment_pressure": 0.0},
               "gold": needle, "single": {}, "by_b": {}}

        def read(keep):
            txt, im, q, sysp = N.render(ctxs, keep or [0], it["question"])
            return mmlb_scoring.score_count(reader(txt, im, q, sysp, it["target_tokens"])["output"], it["answer"])
        try:
            if read_full:
                rec["single"]["full"] = read(list(range(len(ctxs))))
            rec["single"]["oracle"] = read(needle or [0])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} read-OOM skip", flush=True); continue
        for b in budgets:
            row = {"acc": {}, "realized_tokens": {}, "gold_recall": {}}
            for a in arms:
                keep = select_arm(a, b, ctoks, stale, pq)
                try:
                    row["acc"][a] = read(keep)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); row["acc"][a] = None
                row["realized_tokens"][a] = Q.realized_tokens(keep, ctoks)
                row["gold_recall"][a] = Q.needle_cov(keep, needle)
            rec["by_b"][f"{b}"] = row
        out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        g = rec["by_b"][f"{GATE_R}"]["acc"]
        print(f"  [ct] {it['uid'][:24]:24s} b={GATE_R} attn_max={g.get('attn_max')} snap_stale={g.get('snapkv_stale')} "
              f"h2o={g.get('h2o')} kvzip={g.get('kvzip')} full={rec['single'].get('full')} ora={rec['single']['oracle']}",
              flush=True)
    out_f.close()


def run(args):
    """GPU entry (orchestrator runs this; NOT called during CPU-prep). Serializes on .haste_gpu.lock."""
    made = False
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"paq {os.getpid()} {time.time()}\n"); made = True
    else:
        print("[warn] .haste_gpu.lock present — another GPU job? proceeding (single-owner assumed).")
    try:
        open(OUT, "w").close()
        import torch
        cell = args.cell
        pin_path = getattr(args, "pin", PIN)               # --pin PATH (default = frozen SCREEN pin)
        vision_cells = [c for c in ("longdocurl", "mmlongdoc") if cell in (c, "vision", "all")]
        do_counting = cell in ("counting", "all")
        # --gate-only: cheapest decisive kill (method arms + FULL stale family @ b=5%; skip the full-context read)
        budgets = [GATE_R] if args.gate_only else BUDGETS
        arms = GATE_ARMS if args.gate_only else ALL_ARMS
        read_full = not args.gate_only
        print(f"[paq] pin = {pin_path}", flush=True)
        # PHASE A — vision scoring/selection (eager scorer + hooks). Loaded only if a vision cell is requested.
        sel = []
        if vision_cells:
            model, proc = _load_model_eager()
            be = HookedBackend(model, lambda s: proc.tokenizer.encode(s, add_special_tokens=False),
                               device=model.device)
            pin = json.load(open(pin_path))
            for vc in vision_cells:
                docs = [d for d in pin["docs"] if d["cell"] == vc]
                if args.smoke:
                    docs = docs[:args.smoke]
                sel += _score_docs_vision(vc, docs, be, model, proc, budgets=budgets, arms=arms)
            be.close(); del model; torch.cuda.empty_cache()
        # PHASE B — reading (sdpa reader)
        reader, _ = K.load_reader()
        if sel:
            _read_and_score_vision(sel, reader, read_full=read_full)
        if do_counting:
            model2, proc2 = _load_model_eager()
            be2 = HookedBackend(model2, lambda s: proc2.tokenizer.encode(s, add_special_tokens=False),
                                device=model2.device)
            # counting needs BOTH scorer(eager) and reader(sdpa) — reader already loaded; run inline
            contest_counting(be2, reader, smoke=args.smoke, budgets=budgets, arms=arms, read_full=read_full)
            be2.close(); del model2; torch.cuda.empty_cache()
        score_and_route(pin_path=pin_path)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SCORING / VERDICT — kill-gate + strata by query-diversity + answer length
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _complete_rows(rows, b, need):
    """PAIRED COMPLETE-CASES (Sol #7): keep only queries where EVERY arm in `need` scored (non-None) at budget b,
    plus oracle. Prevents OOM-skip list-misalignment. (attn_best DROPPED — it peeked at the gold task score and
    is undeployable; PAQ `paq` is THE method.)"""
    out = []
    for r in rows:
        br = r["by_b"].get(f"{b}")
        if not br:
            continue
        acc = br["acc"]
        if any(acc.get(a) is None for a in need) or r["single"].get("oracle") is None:
            continue
        row = {"cell": r["cell"], "doc_name": r["doc_name"],
               "diversity": r.get("diversity", {}), "answer_len": r.get("answer_len", 0),
               "oracle": r["single"]["oracle"]}
        if r["single"].get("full") is not None:
            row["full"] = r["single"]["full"]
        for a in need:
            row[a] = acc[a]
        for a in RETRIEVAL_ARMS:                 # OPTIONAL deployable-retrieval comparators (carried if present)
            if acc.get(a) is not None:
                row[a] = acc[a]
        out.append(row)
    return out


def score_and_route(path: str = OUT, pin_path: str = PIN) -> Dict:
    import statistics as st
    rows = [json.loads(l) for l in open(path)]
    cells = sorted(set(r["cell"] for r in rows))
    vision_cells = [c for c in cells if c != "counting"]
    GATE_CMP = list(ALL_ARMS)                               # every arm must be complete for the paired comparison
    summary = {"n_rows": len(rows), "pin": pin_path, "budgets": BUDGETS, "gate_b": GATE_R,
               "method": "paq (per-query re-selection); attn_best DROPPED (peeked at gold task score)",
               "estimand": "query-conditioned PAGE selection @ matched PAGE budget (page-routing)", "cells": {}}

    def per_b_report(crows):
        rep = {}
        for b in BUDGETS:
            acc = collections.defaultdict(list)
            for r in crows:
                br = r["by_b"].get(f"{b}")
                if not br:
                    continue
                for a, v in br["acc"].items():
                    if v is not None:
                        acc[a].append(v)
                for ref in ("full", "oracle"):
                    if r["single"].get(ref) is not None:
                        acc[ref].append(r["single"][ref])
            if acc:
                rep[f"{b}"] = {a: round(st.mean(v), 4) for a, v in acc.items() if v}
        return rep

    for cell in cells:
        crows = [r for r in rows if r["cell"] == cell]
        comp = _complete_rows(crows, GATE_R, GATE_CMP)
        # EXPLORATORY strata (NOT gate criteria) — split UNIQUE DOCS by metric (doc-level), include their queries
        strata = {}

        def doc_split(keyfn, lo_name, hi_name):
            docvals = {}
            for r in comp:
                docvals.setdefault(r["doc_name"], keyfn(r))
            if len(docvals) < 6:
                return
            vals = sorted(docvals.values()); lo, hi = vals[len(vals) // 3], vals[2 * len(vals) // 3]
            for name, pred in ((lo_name, lambda v: v <= lo), (hi_name, lambda v: v >= hi)):
                docs = {d for d, v in docvals.items() if pred(v)}
                sub = [r for r in comp if r["doc_name"] in docs]
                if len({r["doc_name"] for r in sub}) >= 2 and len(sub) >= 6:
                    strata[name] = {"n_q": len(sub), "n_docs": len({r["doc_name"] for r in sub}),
                                    "isolation": isolation_verdict(sub)}

        doc_split(lambda r: r["diversity"].get("commitment_pressure", 0.0), "low_pressure", "high_pressure")
        doc_split(lambda r: r["diversity"].get("gold_dispersion", 0.0), "low_dispersion", "high_dispersion")
        summary["cells"][cell] = {
            "n_queries": len(crows), "n_complete_at_gate": len(comp),
            "n_docs": len({r["doc_name"] for r in crows}), "per_b_means": per_b_report(crows),
            "isolation": isolation_verdict(comp),
            "endpoint_family_SECONDARY": endpoint_cluster(comp, "paq") if comp else None,
            "strata_EXPLORATORY": strata}

    # ── PRIMARY BELIEF GATE: pooled over vision cells, complete-cases, doc-cluster bootstrap ──
    pooled = _complete_rows([r for r in rows if r["cell"] in vision_cells], GATE_R, GATE_CMP)
    per_cell_n = {c: sum(1 for r in pooled if r["cell"] == c) for c in vision_cells}
    per_cell_docs = {c: len({r["doc_name"] for r in pooled if r["cell"] == c}) for c in vision_cells}
    floors_ok = (len(vision_cells) >= 2 and all(per_cell_n.get(c, 0) >= 50 for c in vision_cells)
                 and all(per_cell_docs.get(c, 0) >= 15 for c in vision_cells))
    iso_all = isolation_verdict(pooled)
    answerable = [r for r in pooled if r["oracle"] >= 1.0]     # pre-declared answerable subset (oracle got it)
    iso_ans = isolation_verdict(answerable)
    n_paq_beats_oracle = sum(1 for r in pooled if r["paq"] > r["oracle"])   # oracle is NOT a strict ceiling
    # SECONDARY (reported, not the belief gate): best-of-family + fresh safeguard + honest comparators
    fam_ep = endpoint_cluster(pooled, "paq") if pooled else None
    fresh = cluster_lb95(pooled, "paq", "snapkv_fresh") if pooled else None
    honest = {c: cluster_lb95(pooled, "paq", c) for c in HONEST_COMPARATORS if pooled and c in pooled[0]}
    # DEPLOYABLE RETRIEVAL comparison (AAAI #1 threat): PAQ vs each retrieval arm on rows where that arm scored
    # (paired doc-cluster). Present only after scripts/paq_retrieval_arms.py has merged them; empty otherwise.
    retrieval = {}
    for c in RETRIEVAL_ARMS:
        sub = [r for r in pooled if c in r]
        if len(sub) >= 50 and len({r["doc_name"] for r in sub}) >= 15:
            retrieval[c] = {"paq_minus_" + c: cluster_lb95(sub, "paq", c),
                            "n_q": len(sub), "n_docs": len({r["doc_name"] for r in sub}),
                            "paq_acc": sum(r["paq"] for r in sub) / len(sub),
                            f"{c}_acc": sum(r[c] for r in sub) / len(sub)}

    if not floors_ok:
        verdict, route = "INSUFFICIENT_POWER", ("both vision cells + >=50 complete queries & >=15 docs/cell "
                                                "required; expand the pin / investigate OOM skips before gating")
    elif iso_all and iso_all["ISOLATED"]:
        verdict, route = "REVERSIBILITY_ISOLATED", (
            "PAQ (per-query re-selection) beats BOTH its OWN commit-once scorer (paq_stale) AND the "
            "gold-informed static (gold_frequency_static), LB95>0 doc-clustered -> reversibility IS the mechanism -> fund "
            "the >=500 confirmatory (headline: per-query re-selection > commit-once at matched page budget).")
    else:
        verdict, route = "REVERSIBILITY_NOT_ISOLATED", (
            "a GOOD single commitment (paq_stale and/or gold_frequency_static) matches per-query re-selection (LB95 includes "
            "0) -> reversibility is NOT isolated -> the only surviving claim is the thin/known 'our qattn selector "
            "> SnapKV' -> DO NOT fund the confirmatory; recede / rescope per the ladder.")

    summary["belief_gate"] = {
        "metric": "ISOLATION: reversibility real iff LB95(paq - paq_stale) > 0 AND LB95(paq - gold_frequency_static) > 0, "
                  "ACCURACY, doc-cluster bootstrap (equal cell weighting), pooled over vision cells @ b=5%; "
                  "LB95 := 2.5th pct = lower end of a two-sided 95% CI (one-sided 97.5% bound)",
        "isolation_all_queries": iso_all, "isolation_answerable_subset": iso_ans,
        "n_answerable": len(answerable), "n_paq_beats_oracle": n_paq_beats_oracle,
        "n_complete_by_cell": per_cell_n, "n_docs_by_cell": per_cell_docs, "floors_ok": floors_ok,
        "note": "BELIEF GATE (v2). paq is THE method. gold_frequency_static uses gold -> a strong GOLD-INFORMED static "
                "(NOT accuracy-optimal, NOT a ceiling, not deployable). oracle is NOT a strict ceiling. "
                "answerable subset = queries where oracle==1 (reported for robustness)."}
    summary["secondary"] = {
        "note": "REPORTED, not the belief gate. h2o/fastv/lookm/kvzip are <= random gold-recall (strawman-"
                "attackable) -> the honest comparators are paq_stale/gold_frequency_static/snapkv_stale/snapkv_fresh; "
                "beating snapkv_fresh is NOT required (weak port).",
        "endpoint_best_of_family": fam_ep,
        "paq_vs_honest_comparators": {c: honest[c] for c in honest},
        "paq_vs_DEPLOYABLE_RETRIEVAL": retrieval or "not yet merged (run scripts/paq_retrieval_arms.py)",
        "fresh_safeguard_lb95(paq-snapkv_fresh)": fresh}
    summary["verdict"] = verdict
    summary["route"] = route
    json.dump(summary, open(VERDICT, "w"), indent=2)
    print(json.dumps({"verdict": verdict, "route": route, "belief_gate": summary["belief_gate"]}, indent=2))
    print(f"[written] {VERDICT}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-pin", action="store_true", dest="build_pin",
                    help="build a pin at --pin PATH (writes; refuses to clobber a read-only frozen pin)")
    ap.add_argument("--pin", default=PIN, help="pin PATH to build/run against (default = the frozen SCREEN pin)")
    ap.add_argument("--min-docs", type=int, default=MIN_DOCS, dest="min_docs")
    ap.add_argument("--min-q", type=int, default=MIN_Q, dest="min_q")
    ap.add_argument("--smoke", type=int, default=0, help="GPU smoke: this many docs/items per cell")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cell", default="all", choices=["longdocurl", "mmlongdoc", "vision", "counting", "all"])
    ap.add_argument("--gate-only", action="store_true", dest="gate_only",
                    help="cheapest valid kill: all arms but only b=5%% and skip the full-context read")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.build_pin:
        build_pin(args.min_docs, args.min_q, out_path=args.pin); return
    if args.score:
        score_and_route(args.score, pin_path=args.pin); return
    if args.smoke or args.run:
        run(args); return
    ap.error("pass --selftest | --build-pin --pin PATH | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
