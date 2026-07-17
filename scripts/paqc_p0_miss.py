#!/usr/bin/env python
"""paqc_p0_miss — P0 miss-anatomy probe harness (longdocurl recall-vs-conversion + gate C-STRUCT / C-ITER).

FROZEN PROTOCOL v2/v2.1: research/design_notes/paqc_P0_miss_anatomy_protocol_2026-07-17.md (folds the Sol
off-meter review). This file is ADDITIVE: it imports the FROZEN primitives from scripts/paqc_spike.py
(config_hash 8900dffe scoring path untouched) and follows the fresh-process-segment / resume-skip pattern of
scripts/paqc_seg.py. The caller (orchestrator) owns .haste_gpu.lock and git; this script NEVER touches the lock,
NEVER commits, and NEVER reads the sealed pin research/paqb_fresh_pin.json.

Doc sets (longdocurl, from research/paqc_topup_results.jsonl; SCORES ARE FRACTIONAL, binarize only where noted):
  MISS docs (27, census) hold the 48 (round(oracle)=1 & round(paqkv@5%)=0) misses; 217 queries total.
  CONTROL docs (15, kill-screen) = the FROZEN v2.1 IDs, reproduced by random.Random(0).sample(sorted(53 no-miss
    doc_names), 15). 4106696 & 4145761 hold zero currently-correct queries -> no GPU work but stay in the set.
Binarization (misses/rescue/damage counts only): round at 0.5 (>=0.5 -> 1) — the unique rule that reproduces the
frozen 48 misses over exactly the 27 listed docs, 53 no-miss docs, 234 currently-correct over 463 queries.

DECODE SET (v2, one prefill/doc):
  * MISS docs: ALL queries (misses + currently-correct + baseline-wrong), per protocol §Arms.
  * CONTROL docs: currently-correct queries ONLY (collateral proxy) — the reading forced by the frozen "no GPU
    work" note for the two zero-currently-correct control docs. Flagged to the orchestrator.

Arms per decoded query (baseline = the CACHED V0 diffuse @5% paqkv FRACTIONAL score from the topup row; NOT
re-decoded as the baseline). Selection derivation is byte-identical to the frozen screen paqkv arm
(preview_tok_scores(scorer='v0') -> block_scores_from_tokens(stripe) -> select_blocks@R):
  V0-REPLAY (all decoded q): byte-identical V0@5% re-decode (same mask) -> measures decode nondeterminism /
    rerun-flip rate; a rescue must EXCEED this replay flip baseline (winner's-curse guard). Its decoded text is
    reused as the C-ITER draft (deterministic greedy => identical text => one decode serves both).
  C-STRUCT (all decoded q): post-process the V0@5% block set. FROZEN spec:
    - denominator: page share = (selected visual tokens on page) / (total selected visual tokens).
    - promotion: any page with share >= TAU (=0.20) -> unmask the WHOLE page; descending-share order.
    - halo: +-1 SAME-PAGE stripe-neighbor of each selected block (page-aligned stripe; within-page completion),
      best-block-score first.
    - header: top HEADER_ROWS (=2) merged-grid rows of every page holding >=1 selection, best-page first;
      grid-mismatch pages (rows*cols != run length, same guard as tile_blocks) are skipped and counted. The
      protocol's "tile row-band top" reduces to the page-top band because the frozen baseline is the STRIPE set
      (no tile selections exist), so this is implemented as the page-header reading.
    - operation order: promotion, then halo, then header.
    - overflow/truncation: NONE — the <=7.5% realized cap is DROPPED (v2 Sol #5: V0 already reaches 7.83% on
      34/463 rows, so the cap is impossible). Realized fraction is reported honestly per row; the matched-budget
      control (below) makes the budget increase fair; budget-25 is the upper anchor.
  MATCHED-BUDGET-V0 (all decoded q): plain top-score V0 stripe blocks expanded to C-STRUCT's REALIZED visual
    token count for THAT query (same total budget, NO structural completion) -> isolates structure from budget.
    Report Delta(STRUCT) - Delta(matched-budget-V0) as the structure-specific effect.
  C-ITER (all decoded q): re-preview with query = question + ITER_DELIM + draft; re-select@5%; RE-DECODE WITH THE
    ORIGINAL QUESTION, only the mask changed (Sol #5). Log selection Jaccard(V0,iter) + gold-page movement.
    FROZEN: ITER_DELIM = ' '; draft max_new = GEN_MAX_NEW (128).
  BUDGET-25 anchor (misses only): V0 @25% decode — upper anchor on residual selection headroom.
  RECALL taxonomy (misses only, ~free): rich taxonomy (below), NO auto conversion-bound labelling.

Estimator (Sol #1 — STRATIFIED, FRACTIONAL). Per sampled doc d: S_d(X) = sum over d's DECODED queries of
  (score_X(q) - cached_paqkv(q)) using FRACTIONAL scores; undecoded queries contribute 0 (conservative). Full-set
  (463-q) estimate: Delta_hat(X) = [ sum_{d in MISS(27)} S_d(X) + (53/n_ctrl) * sum_{d in CTRL} S_d(X) ] / 463.
  CI = STRATIFIED doc-bootstrap: resample docs with replacement WITHIN each stratum (MISS 27->27; CTRL 15->15,
  the two zero-work docs included with S_d=0), recompute Delta_hat with the 53/n_ctrl scaling each draw, take
  2.5/97.5 pct. NOT vanilla cluster_lb95 fed pooled rows.

Decision (Sol #2, #4) — this harness runs the 15-control KILL-SCREEN only and emits PER-ARM PROCEED / STOP:
  X PROCEEDS to the graduation re-run iff (a) a real rescue signal on the 48 misses ABOVE the V0-replay flip
  baseline WITH causal mechanism evidence consistent with X (recall taxonomy / matched-budget), AND (b) rough
  Delta_hat(X) >= +0.02 (trigger, NOT graduation). No arm proceeds -> STOP the longdocurl selection-side
  extension (NO C-ROUTE fallback as a mandate win). GRADUATION (separate, orchestrator-run; NOT here): decode X
  on all 463 q (CTRL expanded to all 53 no-miss docs), require full-set fractional Delta_hat >= +0.03 AND
  stratified 95% CI lower bound > 0 AND mechanism criterion. This harness never emits a final GO.

Miss-conditioned rescue rates are UPPER BOUNDS (winner's curse / transfer optimism); no number is believed until
the graduation re-run. Stated in the verdict.

Usage:  --selftest (CPU, no GPU)  |  --plan (CPU: doc sets + decode counts)  |
        --run [--max-docs N] (GPU; resume-safe, skips complete docs; N bounds a fresh-process segment)  |
        --clean (drop rows of incomplete docs so they re-run fully)  |  --verdict (CPU).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paqc_spike as C
import c1_selector as C1
import mmlb_scoring

OUT = "research/paqc_p0_results.jsonl"
VERDICT_OUT = "research/paqc_p0_verdict.json"
TAU = 0.20                     # frozen promotion trigger: page share of selected visual budget
HEADER_ROWS = 2                # frozen: top merged-grid rows unmasked per selected page
ITER_DELIM = " "               # frozen C-ITER draft delimiter (question + DELIM + draft)
R25 = 0.25                     # budget-25% anchor (misses only)
PROCEED_BAR = 0.02             # frozen rough-Delta_hat PROCEED trigger (kill-screen); graduation bar = +0.03 (elsewhere)
N_POP_Q = 463                  # full longdocurl DEV set (verified)
N_POP_MISS = 48                # frozen miss count (verified)
N_POP_CORRECT = 234            # frozen currently-correct count over the 463 (verified)
N_POP_NOMISS_DOCS = 53         # frozen no-miss doc count (80 - 27)
N_CTRL = 15                    # frozen kill-screen control docs
MISS27 = ["4173940", "4063909", "4081036", "4190947", "4061601", "4160263", "4114758", "4151215", "4138347",
          "4027862", "4197991", "4055352", "4057714", "4143372", "4146508", "4034235", "4188879", "4022936",
          "4077046", "4170122", "4040209", "4039789", "4093172", "4156327", "4016274", "4140425", "4066338"]
CTRL15 = ["4090028", "4181043", "4091930", "4023221", "4060991", "4111897", "4106696", "4091457", "4064830",
          "4098399", "4086173", "4145761", "4055861", "4179257", "4033721"]                # frozen v2.1 IDs


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE (CPU-selftestable): binarize, doc selection, recall taxonomy, C-STRUCT / matched-budget, ITER
# ════════════════════════════════════════════════════════════════════════════════════════════════

def binz(v) -> int:
    """Binarize accuracy at 0.5 (>=0.5 -> 1). The unique rule reproducing the frozen 48/27/234."""
    return 1 if (v is not None and v >= 0.5) else 0


def _load_topup(path=None) -> Dict[Tuple[str, int], Dict]:
    dedup = {}
    for l in open(path or C.TOPUP_OUT):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("cell") == "longdocurl":
            dedup[(r["doc"], r["qi"])] = r                   # keep last (resume-safe)
    return dedup


def probe_plan(topup_path=None) -> Dict:
    """Frozen doc/query sets + decode-count plan. Hard-asserts every protocol fact.
    Decode set: MISS docs -> ALL queries; CONTROL docs -> currently-correct only."""
    rows = _load_topup(topup_path)
    docs = {k[0] for k in rows}
    assert len(rows) == N_POP_Q and len(docs) == 80, (len(rows), len(docs))
    miss_keys = sorted(k for k, r in rows.items()
                       if binz(r.get("oracle")) == 1 and binz(r.get("paqkv_0.05")) == 0)
    miss_docs = sorted({k[0] for k in miss_keys})
    assert len(miss_keys) == N_POP_MISS, f"expected 48 misses, got {len(miss_keys)}"
    assert set(miss_docs) == set(MISS27), f"miss docs != protocol 27: {sorted(set(miss_docs) ^ set(MISS27))}"
    no_miss = sorted(docs - set(miss_docs))
    assert len(no_miss) == N_POP_NOMISS_DOCS, len(no_miss)
    controls = random.Random(0).sample(no_miss, N_CTRL)      # reproduces the frozen v2.1 IDs
    assert sorted(controls) == sorted(CTRL15), f"control sample != frozen CTRL15: {sorted(controls)}"
    n_correct_pop = sum(1 for r in rows.values() if binz(r.get("paqkv_0.05")) == 1)
    assert n_correct_pop == N_POP_CORRECT, n_correct_pop
    miss_key_set = set(miss_keys)
    ctrl_set = set(controls)

    def _kind(dn, qi):
        if (dn, qi) in miss_key_set:
            return "miss"
        return "correct" if binz(rows[(dn, qi)].get("paqkv_0.05")) == 1 else "bothwrong"

    by_doc = collections.defaultdict(list)
    for (dn, qi) in rows:
        by_doc[dn].append(qi)
    expected = collections.defaultdict(list)                 # doc -> [(qi, kind)] in the DECODE set
    for dn in miss_docs:                                     # MISS docs: ALL queries
        for qi in sorted(by_doc[dn]):
            expected[dn].append((qi, _kind(dn, qi)))
    for dn in sorted(controls):                              # CONTROL docs: currently-correct only
        for qi in sorted(by_doc[dn]):
            if binz(rows[(dn, qi)].get("paqkv_0.05")) == 1:
                expected[dn].append((qi, "correct"))
    doc_order = list(miss_docs) + sorted(controls)
    kind = {(dn, qi): kd for dn, lst in expected.items() for (qi, kd) in lst}
    n_miss = sum(1 for kd in kind.values() if kd == "miss")
    n_corr_miss = sum(1 for (dn, _), kd in kind.items() if kd == "correct" and dn in set(miss_docs))
    n_both_miss = sum(1 for (dn, _), kd in kind.items() if kd == "bothwrong" and dn in set(miss_docs))
    n_corr_ctrl = sum(1 for (dn, _), kd in kind.items() if kd == "correct" and dn in ctrl_set)
    n_dec_q = len(kind)
    n_docs_work = sum(1 for dn in doc_order if expected.get(dn))
    plan = {"miss_keys": miss_keys, "miss_docs": miss_docs, "control_docs": sorted(controls),
            "kind": dict(kind), "expected": dict(expected), "doc_order": doc_order, "topup_rows": rows,
            "counts": {"n_miss": n_miss, "n_correct_missdocs": n_corr_miss, "n_bothwrong_missdocs": n_both_miss,
                       "n_correct_controldocs": n_corr_ctrl, "n_decoded_queries": n_dec_q,
                       "n_docs": len(doc_order), "n_docs_with_gpu_work": n_docs_work, "n_prefills": n_docs_work,
                       # miss q: replay + struct + matched-budget + iter + budget-25 = 5; others = 4
                       "n_decodes": n_miss * 5 + (n_dec_q - n_miss) * 4,
                       "n_previews": n_dec_q * 2}}            # base V0 + ITER re-preview per query
    return plan


def hit_pages(sel: Sequence[int], blocks: List[Dict]) -> set:
    """Set of pages with >=1 selected block."""
    return {blocks[i]["page"] for i in set(sel)}


def gold_page_block_recall(sel: Sequence[int], blocks: List[Dict], gold_pages: Sequence[int]):
    """Legacy scalar: (#selected blocks on gold pages)/(#blocks on gold pages). None if no blocks on gold pages."""
    gset = set(gold_pages)
    n_gold_blocks = sum(1 for b in blocks if b["page"] in gset)
    if n_gold_blocks == 0:
        return None, 0, 0
    n_sel_gold = sum(1 for i in set(sel) if blocks[i]["page"] in gset)
    return n_sel_gold / n_gold_blocks, n_sel_gold, n_gold_blocks


def recall_taxonomy(sel: Sequence[int], blocks: List[Dict], gold_pages: Sequence[int]) -> Dict:
    """Rich recall taxonomy (protocol Sol #3), over PAGES PRESENT in the block partition:
    (i) fraction of gold pages HIT (>=1 selected block); (ii) per-gold-page block coverage incl. the MINIMUM;
    (iii) token-weighted gold-page coverage; (iv) selected-budget precision on gold pages (token-based).
    Descriptive only — NO conversion-bound labelling here (the verdict adjudicates via causal rescue)."""
    sel_set = set(sel)
    per = {}
    for pg in gold_pages:
        pgb = [b for b in blocks if b["page"] == pg]
        nb = len(pgb)
        tb = sum(b["ntok"] for b in pgb)
        sb = sum(1 for i in sel_set if blocks[i]["page"] == pg)
        stk = sum(blocks[i]["ntok"] for i in sel_set if blocks[i]["page"] == pg)
        per[pg] = {"n_blocks": nb, "n_sel_blocks": sb, "block_cov": (sb / nb) if nb else None,
                   "n_toks": tb, "n_sel_toks": stk, "tok_cov": (stk / tb) if tb else None, "hit": sb > 0}
    present = [pg for pg in gold_pages if per[pg]["n_blocks"] > 0]
    n_hit = sum(1 for pg in present if per[pg]["hit"])
    tot_gold_tok = sum(per[pg]["n_toks"] for pg in present)
    sel_gold_tok = sum(per[pg]["n_sel_toks"] for pg in present)
    tot_sel_tok = sum(blocks[i]["ntok"] for i in sel_set)
    return {
        "frac_gold_pages_hit": (n_hit / len(present)) if present else None,
        "n_gold_pages_present": len(present), "n_gold_pages_hit": n_hit,
        "min_gold_page_block_cov": min((per[pg]["block_cov"] for pg in present), default=None),
        "tokweighted_gold_cov": (sel_gold_tok / tot_gold_tok) if tot_gold_tok else None,
        "gold_precision_of_selected": (sel_gold_tok / tot_sel_tok) if tot_sel_tok else None,
        "hit_pages": sorted(pg for pg in present if per[pg]["hit"]),
        "per_gold_page": {str(pg): per[pg] for pg in gold_pages},
    }


def sel_page_map(sel: Sequence[int], blocks: List[Dict]) -> List[List[int]]:
    """Selected block->page set as [[page, n_blocks, n_toks], ...] (the RECALL log)."""
    agg = collections.defaultdict(lambda: [0, 0])
    for i in set(sel):
        agg[blocks[i]["page"]][0] += 1
        agg[blocks[i]["page"]][1] += blocks[i]["ntok"]
    return [[p, a[0], a[1]] for p, a in sorted(agg.items())]


def iter_query(question: str, draft: str) -> str:
    """C-ITER depth-2 preview query (frozen: question + ITER_DELIM + draft)."""
    return (question + ITER_DELIM + draft).strip() if draft else question.strip()


def struct_expand(sel: Sequence[int], blocks: List[Dict], runs: List[Tuple[int, int]],
                  grid_dims: List[Tuple[int, int]], bscores: List[float], ctx_end: int,
                  cap: float = 1.0, tau: float = TAU, header_rows: int = HEADER_ROWS):
    """C-STRUCT expansion of the V0@5% stripe set. Returns (sorted visual positions, log). Pure. The frozen v2
    run uses cap=1.0 (NO effective cap — the <=7.5% cap is DROPPED). The greedy try_add guard is retained
    (default 1.0 = inert) so the realized-fraction accounting stays unit-testable and a cap could be reinstated
    without a rewrite. Stages in protocol order (promotion, halo, header), best-first within stage."""
    vis_tot = sum(b["ntok"] for b in blocks)
    scaffold = ctx_end - vis_tot
    sel_set = set(sel)
    cur = set()
    for i in sel_set:
        cur.update(blocks[i]["positions"])
    log = {"base_n_blocks": len(sel_set), "base_frac": round((len(cur) + scaffold) / ctx_end, 4),
           "promoted_pages": [], "promo_blocked_pages": [], "halo_candidates": 0, "halo_added": 0,
           "halo_new_toks": 0, "header_pages": [], "header_blocked_pages": [], "header_grid_mismatch": 0,
           "cap_hit": False, "tau": tau, "cap": cap}

    def try_add(new_pos: set) -> bool:
        add = new_pos - cur
        if not add:
            return True                                       # zero-cost (already covered)
        if (len(cur) + len(add) + scaffold) / ctx_end <= cap + 1e-12:
            cur.update(add)
            return True
        log["cap_hit"] = True
        return False

    # (1) promotion — pages holding >= tau of the selected visual budget, descending share
    sel_toks = sum(blocks[i]["ntok"] for i in sel_set) or 1
    share = collections.defaultdict(int)
    for i in sel_set:
        share[blocks[i]["page"]] += blocks[i]["ntok"]
    for pg, stok in sorted(share.items(), key=lambda kv: (-kv[1] / sel_toks, kv[0])):
        if stok / sel_toks < tau:
            continue
        s, e = runs[pg]
        (log["promoted_pages"] if try_add(set(range(s, e))) else log["promo_blocked_pages"]).append(pg)
    # (2) halo — +-1 SAME-PAGE stripe neighbors of each selected block, best block-score first
    halo = sorted({j for i in sel_set for j in (i - 1, i + 1)
                   if 0 <= j < len(blocks) and blocks[j]["page"] == blocks[i]["page"] and j not in sel_set},
                  key=lambda j: (-bscores[j], j))
    log["halo_candidates"] = len(halo)
    for j in halo:
        before = len(cur)
        if try_add(set(blocks[j]["positions"])):
            log["halo_added"] += 1
            log["halo_new_toks"] += len(cur) - before
    # (3) header — top header_rows merged-grid rows of every page holding a selection, best page first
    pg_best = collections.defaultdict(lambda: float("-inf"))
    for i in sel_set:
        pg_best[blocks[i]["page"]] = max(pg_best[blocks[i]["page"]], bscores[i])
    for pg in sorted(pg_best, key=lambda p: (-pg_best[p], p)):
        s, e = runs[pg]
        rows_, cols = grid_dims[pg]
        if rows_ * cols != (e - s):                           # grid mismatch guard (same as tile_blocks)
            log["header_grid_mismatch"] += 1
            continue
        hdr = {s + r * cols + c for r in range(min(header_rows, rows_)) for c in range(cols)}
        (log["header_pages"] if try_add(hdr) else log["header_blocked_pages"]).append(pg)
    log["realized_frac"] = round((len(cur) + scaffold) / ctx_end, 4)
    log["n_vis_pos"] = len(cur)
    return sorted(cur), log


def matched_budget_sel(bscores: List[float], blocks: List[Dict], target_vis_toks: int) -> List[int]:
    """Plain top-score V0 stripe blocks accumulated until cumulative visual tokens >= target (C-STRUCT's realized
    visual token count). No structural completion — the budget-matched control for C-STRUCT."""
    order = sorted(range(len(blocks)), key=lambda i: (-bscores[i], i))
    keep, tot = [], 0
    for i in order:
        keep.append(i)
        tot += blocks[i]["ntok"]
        if tot >= target_vis_toks:
            break
    return sorted(keep)


def allowed_from_positions(ctx_end: int, runs: List[Tuple[int, int]], positions: Sequence[int]) -> List[bool]:
    """Boolean allow-vector over [0,ctx_end): scaffold always-keep OR explicitly unmasked visual positions."""
    allowed = C.always_keep_ctx(ctx_end, runs)
    for j in positions:
        allowed[j] = True
    return allowed


def realized_frac_blocks(sel: Sequence[int], blocks: List[Dict], ctx_end: int) -> float:
    """Screen-identical realized-fraction accounting for a block-index selection."""
    vis_tot = sum(b["ntok"] for b in blocks)
    vis_sel = sum(blocks[i]["ntok"] for i in set(sel))
    return round((vis_sel + (ctx_end - vis_tot)) / ctx_end, 4)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# STRATIFIED FRACTIONAL ESTIMATOR (Sol #1) — pure, CPU-testable
# ════════════════════════════════════════════════════════════════════════════════════════════════

def stratified_delta(miss_S: Dict[str, float], ctrl_S: Dict[str, float],
                     n_pop_ctrl: int = N_POP_NOMISS_DOCS, n_pop_q: int = N_POP_Q) -> float:
    """Delta_hat = [ sum_MISS S_d + (n_pop_ctrl/n_ctrl)*sum_CTRL S_d ] / n_pop_q  (fractional S_d)."""
    scale = n_pop_ctrl / len(ctrl_S) if ctrl_S else 0.0
    return (sum(miss_S.values()) + scale * sum(ctrl_S.values())) / n_pop_q


def stratified_ci(miss_S: Dict[str, float], ctrl_S: Dict[str, float], n_boot: int = 10000, seed: int = 0,
                  n_pop_ctrl: int = N_POP_NOMISS_DOCS, n_pop_q: int = N_POP_Q) -> Dict:
    """Stratified doc-bootstrap: resample docs WITH replacement WITHIN each stratum (MISS m->m; CTRL c->c),
    recompute Delta_hat with the n_pop_ctrl/n_ctrl scaling each draw; return point + 2.5/97.5 pct."""
    md = list(miss_S)
    cd = list(ctrl_S)
    point = stratified_delta(miss_S, ctrl_S, n_pop_ctrl, n_pop_q)
    scale = n_pop_ctrl / len(cd) if cd else 0.0
    rng = random.Random(seed)
    dist = []
    for _ in range(n_boot):
        sm = sum(miss_S[md[rng.randrange(len(md))]] for _ in md) if md else 0.0
        sc = sum(ctrl_S[cd[rng.randrange(len(cd))]] for _ in cd) if cd else 0.0
        dist.append((sm + scale * sc) / n_pop_q)
    dist.sort()
    return {"delta": point, "lb95": dist[int(0.025 * n_boot)], "ub95": dist[int(0.975 * n_boot)],
            "n_miss_docs": len(md), "n_ctrl_docs": len(cd), "ctrl_scale": round(scale, 4)}


# ════════════════════════════════════════════════════════════════════════════════════════════════
# resume / completeness (paqc_seg pattern)
# ════════════════════════════════════════════════════════════════════════════════════════════════

REQ_KEYS = {"miss": ("replay_acc", "struct_acc", "mbv0_acc", "iter_acc", "b25_acc"),
            "correct": ("replay_acc", "struct_acc", "mbv0_acc", "iter_acc"),
            "bothwrong": ("replay_acc", "struct_acc", "mbv0_acc", "iter_acc")}


def _done_rows(path=OUT) -> Dict[Tuple[str, int], Dict]:
    dedup = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
            except Exception:
                continue
            dedup[(r["doc"], r["qi"])] = r                   # keep last
    return dedup


def _row_complete(r: Dict, kd: str) -> bool:
    if r.get("skip"):
        return True                                          # recorded skip counts as decided (visible)
    return all(r.get(k) is not None for k in REQ_KEYS[kd])


def _doc_complete(done: Dict, dn: str, exp: List[Tuple[int, str]]) -> bool:
    return all(((dn, qi) in done) and _row_complete(done[(dn, qi)], kd) for qi, kd in exp)


def clean_incomplete():
    if not os.path.exists(OUT):
        print(f"[clean] {OUT} absent — nothing to clean")
        return
    plan = probe_plan()
    done = _done_rows()
    complete = {dn for dn in plan["doc_order"] if _doc_complete(done, dn, plan["expected"].get(dn, []))}
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    kept = [r for r in rows if r["doc"] in complete]
    dropped = collections.Counter(r["doc"] for r in rows if r["doc"] not in complete)
    with open(OUT, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"[clean] kept {len(complete)} complete docs ({len(kept)} rows); dropped {sum(dropped.values())} rows "
          f"from {len(dropped)} incomplete docs {sorted(dropped)[:8]}", flush=True)


def print_plan():
    plan = probe_plan()
    cn = plan["counts"]
    print(json.dumps({"counts": cn, "miss_docs": plan["miss_docs"], "control_docs": plan["control_docs"]}, indent=1))
    done = _done_rows()
    comp = [dn for dn in plan["doc_order"] if _doc_complete(done, dn, plan["expected"].get(dn, []))]
    print(f"[plan] {len(comp)}/{cn['n_docs']} docs complete in {OUT}; decode plan: {cn['n_miss']}*5 + "
          f"{cn['n_decoded_queries'] - cn['n_miss']}*4 = {cn['n_decodes']} decodes, {cn['n_previews']} previews, "
          f"{cn['n_prefills']} prefills")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU probe run (resume-safe; caller owns .haste_gpu.lock; fresh-process segments via --max-docs)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def run_probe(max_docs=None, max_new=C.GEN_MAX_NEW):
    import torch
    plan = probe_plan()
    pin = json.load(open(C.CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    universe = {d["doc_name"]: d for d in by["longdocurl"][:C.BAR_CELL_DOCS["longdocurl"]]}
    missing = [dn for dn in plan["doc_order"] if plan["expected"].get(dn) and dn not in universe]
    assert not missing, f"probe docs absent from pin longdocurl[:80]: {missing}"
    cached = C._cached_baselines()
    done = _done_rows()
    model, proc = C.load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = C.eos_ids(model)
    out_f = open(OUT, "a")
    torch.cuda.reset_peak_memory_stats()
    peak_gib = 0.0
    n_processed = 0
    for dn in plan["doc_order"]:
        exp = plan["expected"].get(dn, [])
        if not exp:
            continue
        if _doc_complete(done, dn, exp):
            print(f"  [p0] skip done {dn} ({len(exp)} q)", flush=True)
            continue
        if max_docs is not None and n_processed >= max_docs:
            print(f"[p0] --max-docs {max_docs} reached — exiting for a fresh process", flush=True)
            break
        n_processed += 1
        doc = universe[dn]
        t0 = time.time()
        torch.cuda.empty_cache()
        item0 = C._item_for_query(doc, doc["queries"][0])
        inp0, _ = C.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
        ids0 = inp0["input_ids"][0].tolist()
        runs = C1.image_token_runs(ids0, img_tok)
        ctx_end = runs[-1][1]
        stripe = C.stripe_blocks(runs, C.BLOCK)
        gdims = C.grid_dims_from_inputs(inp0)
        fp0 = C.full_positions(model, inp0, img_tok)
        try:
            past = C.prefill_context(model, inp0, fp0, ctx_end)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [p0] PREFILL-OOM {dn} -> skip doc (RECORDED)", flush=True)
            for qi, kd in exp:
                if (dn, qi) in done and _row_complete(done[(dn, qi)], kd):
                    continue
                out_f.write(json.dumps({"cell": "longdocurl", "doc": dn, "qi": qi, "kind": kd,
                                        "ctx_end": ctx_end, "skip": "prefill-oom"}) + "\n")
            out_f.flush()
            continue
        for qi, kd in exp:
            if (dn, qi) in done and _row_complete(done[(dn, qi)], kd):
                continue
            q = doc["queries"][qi]
            item = C._item_for_query(doc, q)
            inputs, _ = C.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
            assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
            fp = C.full_positions(model, inputs, img_tok)
            inputs.pop("pixel_values", None)
            cb = cached.get(("longdocurl", dn, qi), {})
            rec = {"cell": "longdocurl", "doc": dn, "qi": qi, "qid": q["id"], "kind": kd,
                   "n_pages": doc["n_pages"], "ctx_end": ctx_end, "gold": q["gold_page_indices"],
                   "full": cb.get("full"), "oracle": cb.get("oracle"), "rf": cb.get("retrieval_fresh"),
                   "cached_paqkv": plan["topup_rows"][(dn, qi)].get("paqkv_0.05")}
            try:
                # baseline V0@5% selection (byte-identical derivation to the frozen screen paqkv arm)
                ts = C.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                bscores = C.block_scores_from_tokens(ts, stripe)
                sel5 = C.select_blocks(bscores, stripe, C.R)
                rec["n_blocks"] = len(stripe)
                rec["n_sel5"] = len(sel5)
                rec["realized_frac_5"] = realized_frac_blocks(sel5, stripe, ctx_end)
                rec["sel_pages"] = sel_page_map(sel5, stripe)
                base_hits = hit_pages(sel5, stripe)
                if kd == "miss":
                    rec["recall"] = recall_taxonomy(sel5, stripe, q["gold_page_indices"])
                    rec["sel_blocks"] = sorted(sel5)

                def dec(allowed):
                    return C.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset,
                                               max_new)["text"]

                # V0-REPLAY (same mask; its text is also the C-ITER draft)
                draft = dec(C.allowed_from_blocks(ctx_end, runs, stripe, sel5))
                rec["replay_acc"] = mmlb_scoring.score_item("docqa", draft, item)
                # C-STRUCT (no cap in the frozen run)
                pos, slog = struct_expand(sel5, stripe, runs, gdims, bscores, ctx_end)
                rec["struct_acc"] = mmlb_scoring.score_item("docqa", dec(allowed_from_positions(ctx_end, runs, pos)), item)
                rec["struct_log"] = slog
                rec["struct_realized_frac"] = slog["realized_frac"]
                # MATCHED-BUDGET-V0 (STRUCT's realized visual token count, plain top-score blocks)
                mb_sel = matched_budget_sel(bscores, stripe, len(pos))
                rec["mbv0_acc"] = mmlb_scoring.score_item("docqa", dec(C.allowed_from_blocks(ctx_end, runs, stripe, mb_sel)), item)
                rec["mbv0_realized_frac"] = realized_frac_blocks(mb_sel, stripe, ctx_end)
                rec["mbv0_n_sel"] = len(mb_sel)
                # C-ITER (re-preview with draft; RE-DECODE WITH ORIGINAL QUESTION, only the mask changed)
                ts2 = C.preview_tok_scores(model, proc, past, ctx_end, fp, iter_query(q["question"], draft),
                                           scorer="v0")
                sel2 = C.select_blocks(C.block_scores_from_tokens(ts2, stripe), stripe, C.R)
                rec["iter_acc"] = mmlb_scoring.score_item("docqa", dec(C.allowed_from_blocks(ctx_end, runs, stripe, sel2)), item)
                rec["iter_n_sel"] = len(sel2)
                rec["iter_jaccard_base"] = round(len(set(sel2) & set(sel5)) / max(1, len(set(sel2) | set(sel5))), 3)
                iter_hits = hit_pages(sel2, stripe)
                if kd == "miss":
                    gset = set(q["gold_page_indices"])
                    rec["iter_newly_hit_gold_pages"] = sorted((iter_hits - base_hits) & gset)
                    rec["iter_recall"] = recall_taxonomy(sel2, stripe, q["gold_page_indices"])
                    # budget-25 anchor (misses only)
                    sel25 = C.select_blocks(bscores, stripe, R25)
                    b25_hits = hit_pages(sel25, stripe)
                    rec["b25_acc"] = mmlb_scoring.score_item("docqa", dec(C.allowed_from_blocks(ctx_end, runs, stripe, sel25)), item)
                    rec["b25_realized_frac"] = realized_frac_blocks(sel25, stripe, ctx_end)
                    rec["b25_newly_hit_gold_pages"] = sorted((b25_hits - base_hits) & gset)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [p0] QUERY-OOM {dn} q{qi} -> skip (RECORDED)", flush=True)
                rec["skip"] = "query-oom"
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            print(f"  [p0] {dn} q{qi} {kd:9s} paqkv={rec.get('cached_paqkv')} replay={rec.get('replay_acc')} "
                  f"struct={rec.get('struct_acc')} mbv0={rec.get('mbv0_acc')} iter={rec.get('iter_acc')} "
                  f"b25={rec.get('b25_acc')} rl_frac={rec.get('struct_realized_frac')}", flush=True)
        peak_gib = max(peak_gib, torch.cuda.max_memory_allocated() / 2**30)
        del past
        torch.cuda.empty_cache()
        print(f"  [p0] {dn} done nq={len(exp)} ctx={ctx_end} peak={peak_gib:.1f}GiB {time.time() - t0:.0f}s",
              flush=True)
    out_f.close()
    del model
    torch.cuda.empty_cache()
    print(f"[p0] segment done ({n_processed} docs this process; peak {peak_gib:.1f} GiB)", flush=True)
    return peak_gib


# ════════════════════════════════════════════════════════════════════════════════════════════════
# verdict (CPU)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _S_by_doc(plan, rows, acc_key, docs) -> Dict[str, float]:
    """S_d(X) = sum over d's DECODED queries of (score_X - cached_paqkv). Undecoded -> 0 (conservative).
    docs is the full stratum doc list (docs with no decoded rows keep S_d=0, so the zero-work controls enter
    the bootstrap with 0)."""
    S = {d: 0.0 for d in docs}
    for (dn, qi), r in rows.items():
        if dn not in S:
            continue
        x = r.get(acc_key)
        if x is None:
            continue
        base = plan["topup_rows"][(dn, qi)].get("paqkv_0.05") or 0.0
        S[dn] += (x - base)
    return S


def _arm_delta(plan, rows, acc_key):
    """Stratified fractional Delta_hat + stratified doc-bootstrap CI for one arm."""
    miss_S = _S_by_doc(plan, rows, acc_key, plan["miss_docs"])
    ctrl_S = _S_by_doc(plan, rows, acc_key, plan["control_docs"])
    ci = stratified_ci(miss_S, ctrl_S)
    return {"delta_hat": round(ci["delta"], 4),
            "CI95": {"lb": round(ci["lb95"], 4), "ub": round(ci["ub95"], 4)},
            "n_miss_docs": ci["n_miss_docs"], "n_ctrl_docs": ci["n_ctrl_docs"], "ctrl_scale": ci["ctrl_scale"],
            "sum_miss_S": round(sum(miss_S.values()), 4), "sum_ctrl_S": round(sum(ctrl_S.values()), 4)}


def verdict():
    plan = probe_plan()
    rows = _done_rows()
    # ── V0-replay flip baseline on the 48 misses (winner's-curse guard) ──
    miss_rows = {k: rows[k] for k in plan["miss_keys"] if k in rows}
    dec_miss = {k: r for k, r in miss_rows.items() if r.get("replay_acc") is not None}
    replay_flip_correct = sorted(k for k, r in dec_miss.items() if binz(r["replay_acc"]) == 1)
    # general nondeterminism flip rate over ALL decoded queries (binz(replay) != binz(cached paqkv))
    all_dec = {k: r for k, r in rows.items() if r.get("replay_acc") is not None}
    replay_flip_any = sum(1 for k, r in all_dec.items()
                          if binz(r["replay_acc"]) != binz(plan["topup_rows"][k].get("paqkv_0.05")))

    def _rescued(acc_key):
        return sorted(k for k, r in dec_miss.items()
                      if r.get(acc_key) is not None and binz(r[acc_key]) == 1)

    st_res, it_res, b25_res = _rescued("struct_acc"), _rescued("iter_acc"), _rescued("b25_acc")
    mb_res = _rescued("mbv0_acc")
    # ── stratified fractional deltas ──
    d_struct = _arm_delta(plan, rows, "struct_acc")
    d_iter = _arm_delta(plan, rows, "iter_acc")
    d_mbv0 = _arm_delta(plan, rows, "mbv0_acc")
    d_replay = _arm_delta(plan, rows, "replay_acc")          # sanity: hovers near 0 (nondeterminism)
    structure_specific = round(d_struct["delta_hat"] - d_mbv0["delta_hat"], 4)
    # ── rich recall taxonomy over the 48 misses ──
    miss_tab = []
    tab_by_key = {}
    for k in plan["miss_keys"]:
        r = rows.get(k, {})
        tax = r.get("recall") or {}
        m = {"doc": k[0], "qi": k[1],
             "n_gold_pages": len(r.get("gold") or plan["topup_rows"][k].get("gold") or []),
             "frac_gold_pages_hit": tax.get("frac_gold_pages_hit"),
             "min_gold_page_block_cov": tax.get("min_gold_page_block_cov"),
             "tokweighted_gold_cov": tax.get("tokweighted_gold_cov"),
             "gold_precision_of_selected": tax.get("gold_precision_of_selected"),
             "iter_newly_hit_gold_pages": r.get("iter_newly_hit_gold_pages"),
             "b25_newly_hit_gold_pages": r.get("b25_newly_hit_gold_pages"),
             "cached_paqkv": plan["topup_rows"][k].get("paqkv_0.05"),
             "replay": r.get("replay_acc"), "struct": r.get("struct_acc"), "mbv0": r.get("mbv0_acc"),
             "iter": r.get("iter_acc"), "b25": r.get("b25_acc"), "skip": r.get("skip")}
        miss_tab.append(m)
        tab_by_key[k] = m
    hit = [m for m in miss_tab if m["frac_gold_pages_hit"] is not None]

    def _dist(key):
        vs = sorted(m[key] for m in hit if m[key] is not None)
        return {"n": len(vs), "min": vs[0] if vs else None, "median": vs[len(vs) // 2] if vs else None,
                "mean": round(sum(vs) / len(vs), 4) if vs else None, "max": vs[-1] if vs else None}

    recall_dist = {"frac_gold_pages_hit": _dist("frac_gold_pages_hit"),
                   "min_gold_page_block_cov": _dist("min_gold_page_block_cov"),
                   "tokweighted_gold_cov": _dist("tokweighted_gold_cov"),
                   "gold_precision_of_selected": _dist("gold_precision_of_selected"),
                   "n_misses_zero_gold_pages_hit": sum(1 for m in hit if m["frac_gold_pages_hit"] == 0.0),
                   "n_misses_full_gold_pages_hit": sum(1 for m in hit if m["frac_gold_pages_hit"] == 1.0)}
    # ── CAUSAL mechanism criteria (operationalized; raw tables above allow re-adjudication) ──
    #   STRUCT: rescue after SAME-PAGE completion -> rescued miss had a partially-selected gold page.
    #   ITER:   rescue after NEWLY selecting a missed gold page (or multi-gold-page).
    st_conv = sum(1 for k in st_res if (tab_by_key[k]["frac_gold_pages_hit"] or 0) > 0)
    it_new = sum(1 for k in it_res
                 if tab_by_key[k]["iter_newly_hit_gold_pages"] or tab_by_key[k]["n_gold_pages"] >= 2)
    rescue_above_replay = {"C-STRUCT": len(st_res) > len(replay_flip_correct),
                           "C-ITER": len(it_res) > len(replay_flip_correct)}
    mech = {"C-STRUCT": bool(st_res) and st_conv >= (len(st_res) + 1) // 2 and structure_specific > 0,
            "C-ITER": bool(it_res) and it_new >= (len(it_res) + 1) // 2}
    mech_detail = {"C-STRUCT": {"n_rescued": len(st_res), "n_rescued_page_partially_hit": st_conv,
                                "structure_specific_delta": structure_specific,
                                "rule": ">=1 rescue-above-replay AND >=50% STRUCT-rescued misses had a "
                                        "partially-selected gold page (same-page completion) AND "
                                        "Delta(STRUCT)-Delta(matched-budget-V0) > 0"},
                   "C-ITER": {"n_rescued": len(it_res), "n_rescued_newgold_or_multigold": it_new,
                              "rule": ">=1 rescue-above-replay AND >=50% ITER-rescued misses newly hit a gold "
                                      "page or are multi-gold-page"}}
    # ── PROCEED / STOP per arm (kill-screen; NOT graduation) ──
    calls = {}
    for arm, dh in (("C-STRUCT", d_struct), ("C-ITER", d_iter)):
        proceed = rescue_above_replay[arm] and mech[arm] and dh["delta_hat"] >= PROCEED_BAR
        calls[arm] = "PROCEED" if proceed else "STOP"
    overall = ("STOP_LONGDOCURL_EXTENSION" if all(v == "STOP" for v in calls.values())
               else "PROCEED:" + ",".join(a for a, v in calls.items() if v == "PROCEED"))
    out = {
        "protocol": "research/design_notes/paqc_P0_miss_anatomy_protocol_2026-07-17.md (FROZEN v2/v2.1)",
        "stage": "15-control KILL-SCREEN (rough, wide-CI). Emits PER-ARM PROCEED/STOP, NOT a final GO. "
                 "Graduation is a separate orchestrator re-run over all 463 q (CTRL -> all 53 no-miss docs), "
                 "bar = full-set fractional Delta_hat >= +0.03 AND stratified 95% CI lb > 0 AND mechanism.",
        "config": {"binarize": "acc >= 0.5 -> 1 (unique rule reproducing the frozen 48/27/234; counts only)",
                   "scores": "FRACTIONAL (mmlb_scoring floats) for the estimator; baseline = cached V0@5% paqkv",
                   "estimator": "Delta_hat = [sum_MISS S_d + (53/n_ctrl)*sum_CTRL S_d]/463; S_d = sum decoded "
                                "(score_X - cached_paqkv); undecoded -> 0. CI = STRATIFIED doc-bootstrap "
                                "(MISS 27->27, CTRL 15->15 incl. 2 zero-work docs, rescale each draw).",
                   "tau": TAU, "header_rows": HEADER_ROWS, "iter_delim": repr(ITER_DELIM), "r25": R25,
                   "cap": "DROPPED (v2 Sol #5); realized fraction reported honestly + matched-budget control",
                   "proceed_bar": PROCEED_BAR, "block": C.BLOCK, "max_new": C.GEN_MAX_NEW},
        "doc_sets": {"miss_docs_27": plan["miss_docs"], "control_docs_15": plan["control_docs"],
                     "control_sampling": "random.Random(0).sample(sorted(53 no-miss longdocurl DEV docs), 15) "
                                         "(reproduces the frozen v2.1 IDs)",
                     "decode_set": "MISS docs: ALL queries; CONTROL docs: currently-correct only (forced by the "
                                   "frozen zero-GPU-work note for 4106696 & 4145761)"},
        "coverage": {"n_rows": len(rows),
                     "n_docs_complete": sum(1 for dn in plan["doc_order"]
                                            if _doc_complete(rows, dn, plan["expected"].get(dn, []))),
                     "n_docs_with_gpu_work": plan["counts"]["n_docs_with_gpu_work"],
                     "n_skip_rows": sum(1 for r in rows.values() if r.get("skip"))},
        "replay_flip_baseline": {"n_misses_decoded": len(dec_miss),
                                 "n_replay_flip_to_correct_on_misses": len(replay_flip_correct),
                                 "replay_flip_to_correct_misses": [list(k) for k in replay_flip_correct],
                                 "n_replay_flip_any_over_all_decoded": replay_flip_any,
                                 "replay_delta_hat_should_be_near_0": d_replay["delta_hat"]},
        "arms": {
            "C-STRUCT": {"delta": d_struct, "n_rescued_on_misses": len(st_res),
                         "rescued": [list(k) for k in st_res]},
            "C-ITER": {"delta": d_iter, "n_rescued_on_misses": len(it_res), "rescued": [list(k) for k in it_res]},
            "MATCHED-BUDGET-V0": {"delta": d_mbv0, "n_rescued_on_misses": len(mb_res)},
            "structure_specific_effect": {"value": structure_specific,
                                          "definition": "Delta_hat(C-STRUCT) - Delta_hat(matched-budget-V0)"},
            "BUDGET-25-anchor": {"n_rescued_on_misses": len(b25_res),
                                 "rescue_of_48": round(len(b25_res) / N_POP_MISS, 4)},
        },
        "recall_taxonomy": {"distribution_over_misses": recall_dist, "per_miss": miss_tab,
                            "note": "descriptive; recall-vs-conversion adjudicated by CAUSAL rescue evidence "
                                    "(mechanism_consistency), not by coverage thresholds"},
        "mechanism_consistency": {"rescue_above_replay": rescue_above_replay, "consistent": mech,
                                  "detail": mech_detail,
                                  "note": "operationalized by the implementer (protocol left it qualitative); "
                                          "raw per-miss tables above allow re-adjudication"},
        "decision_table": {"bar": f"PROCEED iff rescue-above-replay AND mechanism-consistent AND rough "
                                  f"Delta_hat >= +{PROCEED_BAR}; else STOP. No arm proceeds -> STOP the "
                                  f"longdocurl selection-side extension (no C-ROUTE fallback).",
                           "calls": calls, "overall": overall},
        "CAVEAT_miss_conditioning": "Miss-conditioned rescue rates are UPPER BOUNDS (winner's curse / transfer "
                                    "optimism). The 15-control Delta_hat is ROUGH with a wide CI. No number is "
                                    "believed until the full-463-q graduation re-run.",
        "sealed_UNTOUCHED": "research/paqb_fresh_pin.json not read/used",
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=1)
    show = {"calls": calls, "overall": overall,
            "delta_hat": {"C-STRUCT": d_struct["delta_hat"], "C-ITER": d_iter["delta_hat"],
                          "MATCHED-BUDGET-V0": d_mbv0["delta_hat"], "structure_specific": structure_specific,
                          "replay(~0)": d_replay["delta_hat"]},
            "CI95": {"C-STRUCT": d_struct["CI95"], "C-ITER": d_iter["CI95"]},
            "rescue_on_48": {"C-STRUCT": len(st_res), "C-ITER": len(it_res), "BUDGET-25": len(b25_res),
                             "V0-REPLAY_flip": len(replay_flip_correct)},
            "rescue_above_replay": rescue_above_replay, "mechanism_consistent": mech,
            "recall_frac_gold_pages_hit": recall_dist["frac_gold_pages_hit"]}
    print(json.dumps(show, indent=1))
    print(f"[verdict] wrote {VERDICT_OUT}")
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (CPU, no GPU)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    # ── binarization ──
    assert binz(1.0) == 1 and binz(0.5) == 1 and binz(0.4999) == 0 and binz(0.0) == 0 and binz(None) == 0
    # ── toy geometry (mirrors paqc_spike selftest): page0 = 68 vis toks (blocks 64,4), page1 = 28 ──
    runs = [(2, 70), (72, 100)]
    grid = [(4, 17), (4, 7)]
    ctx_end = 100
    blocks = C.stripe_blocks(runs, C.BLOCK)                   # ntoks [64, 4, 28]; pages [0, 0, 1]
    assert [b["ntok"] for b in blocks] == [64, 4, 28]
    scaffold = ctx_end - sum(b["ntok"] for b in blocks)       # = 4
    # ── legacy recall scalar ──
    assert gold_page_block_recall([2], blocks, [1]) == (1.0, 1, 1)
    assert gold_page_block_recall([0], blocks, [0]) == (0.5, 1, 2)
    assert gold_page_block_recall([0], blocks, [5])[0] is None
    # ── hit_pages ──
    assert hit_pages([0, 2], blocks) == {0, 1} and hit_pages([1], blocks) == {0}
    # ── rich recall taxonomy ──
    tx = recall_taxonomy([0], blocks, [0])                    # block0 on page0 (2 blocks, 68 toks)
    assert tx["frac_gold_pages_hit"] == 1.0 and tx["n_gold_pages_hit"] == 1
    assert tx["min_gold_page_block_cov"] == 0.5               # 1 of 2 page0 blocks
    assert abs(tx["tokweighted_gold_cov"] - 64 / 68) < 1e-9
    assert tx["gold_precision_of_selected"] == 1.0            # all selected toks on gold
    tx = recall_taxonomy([0, 2], blocks, [0])                 # block2 (page1) off-gold
    assert abs(tx["gold_precision_of_selected"] - 64 / 92) < 1e-9 and tx["frac_gold_pages_hit"] == 1.0
    tx = recall_taxonomy([0], blocks, [0, 1])                 # page1 (gold) not hit
    assert tx["frac_gold_pages_hit"] == 0.5 and tx["min_gold_page_block_cov"] == 0.0
    assert abs(tx["tokweighted_gold_cov"] - 64 / 96) < 1e-9
    assert recall_taxonomy([], blocks, [0])["frac_gold_pages_hit"] == 0.0
    assert sel_page_map([0, 2], blocks) == [[0, 1, 64], [1, 1, 28]]
    # ── ITER query string (frozen delim) ──
    assert iter_query("What year?", "The year is 2019.") == "What year? The year is 2019."
    assert iter_query("What year?", "") == "What year?"
    # ── C-STRUCT: no-cap (frozen run) — block1 alone: page0 share 4/4=1.0 -> promote page0 + header + halo ──
    bs = [0.1, 0.9, 0.5]
    pos, log = struct_expand([1], blocks, runs, grid, bs, ctx_end)                       # default cap=1.0
    assert not log["cap_hit"] and log["promoted_pages"] == [0] and set(range(2, 70)) <= set(pos)
    assert log["realized_frac"] == round((68 + scaffold) / ctx_end, 4)
    # promotion respects tau (share denominator = selected visual tokens)
    pos, log = struct_expand([0, 2], blocks, runs, grid, bs, ctx_end, tau=0.35, header_rows=0)
    assert log["promoted_pages"] == [0] and 71 not in pos     # page0 share 64/92=.70 >= .35; page1 .30 < .35
    # halo = same-page +-1 only (no cross-page)
    pos, log = struct_expand([1], blocks, runs, grid, bs, ctx_end, tau=0.99, header_rows=0)
    assert log["halo_candidates"] == 1 and log["halo_added"] == 1 and 72 not in pos
    pos, log = struct_expand([2], blocks, runs, grid, bs, ctx_end, tau=0.99, header_rows=0)
    assert log["halo_candidates"] == 0                        # block1 (page0) not a same-page neighbor of block2
    # header = top rows of selected pages; grid-mismatch skipped+counted
    pos, log = struct_expand([1], blocks, runs, grid, bs, ctx_end, tau=0.99, header_rows=2)
    assert log["header_pages"] == [0] and {2 + r * 17 + c for r in range(2) for c in range(17)} <= set(pos)
    pos, log = struct_expand([2], blocks, runs, [(4, 17), (3, 3)], bs, ctx_end, tau=0.99, header_rows=2)
    assert log["header_grid_mismatch"] == 1 and log["header_pages"] == []
    # ── retained cap guard (inert in the frozen run): accounting correct, blocked adds logged ──
    pos, log = struct_expand([1], blocks, runs, grid, bs, ctx_end, cap=0.40, tau=0.20, header_rows=2)
    assert log["cap_hit"] and log["realized_frac"] <= 0.40 and pos == blocks[1]["positions"]
    assert log["promo_blocked_pages"] == [0] and log["halo_added"] == 0 and log["header_blocked_pages"] == [0]
    # ── matched-budget-V0: top-score blocks to a target visual-token count ──
    assert matched_budget_sel(bs, blocks, 1) == [1]           # top score is block1 (0.9), 4 toks >= 1
    assert matched_budget_sel(bs, blocks, 5) == [1, 2]        # block1(4) then block2(0.5, 28) -> 32 >= 5
    assert matched_budget_sel(bs, blocks, 100) == [0, 1, 2]   # target beyond total -> all blocks
    assert realized_frac_blocks([1], blocks, ctx_end) == round((4 + scaffold) / ctx_end, 4)
    al = allowed_from_positions(ctx_end, runs, blocks[1]["positions"])
    assert al[0] and al[70] and al[66] and not al[2] and not al[72]
    # ── stratified estimator: point identity + deterministic bootstrap ──
    miss_S = {"m1": 0.5, "m2": -0.25}
    ctrl_S = {"c1": 0.3, "c2": 0.0}
    dpt = stratified_delta(miss_S, ctrl_S)
    assert abs(dpt - ((0.5 - 0.25) + (53 / 2) * (0.3 + 0.0)) / 463) < 1e-12
    ci = stratified_ci(miss_S, ctrl_S, n_boot=2000, seed=0)
    assert abs(ci["delta"] - dpt) < 1e-12 and ci["lb95"] <= ci["delta"] <= ci["ub95"]
    assert ci["ctrl_scale"] == round(53 / 2, 4) and ci["n_miss_docs"] == 2 and ci["ub95"] > ci["lb95"]
    ci2 = stratified_ci(miss_S, ctrl_S, n_boot=2000, seed=0)
    assert ci["lb95"] == ci2["lb95"] and ci["ub95"] == ci2["ub95"]          # deterministic
    # ── _arm_delta on synthetic rows (fractional S_d over decoded queries; undecoded -> 0) ──
    plan_s = {"miss_docs": ["dA", "dB"], "control_docs": ["dC", "dD"],
              "miss_keys": [("dA", 0), ("dB", 0)],
              "topup_rows": {("dA", 0): {"paqkv_0.05": 0.0}, ("dB", 0): {"paqkv_0.05": 0.0},
                             ("dC", 0): {"paqkv_0.05": 1.0}, ("dD", 0): {"paqkv_0.05": 1.0}}}
    rows_s = {("dA", 0): {"x": 1.0}, ("dB", 0): {"x": 0.0},                  # miss dA rescued fully
              ("dC", 0): {"x": 0.5}, ("dD", 0): {"x": 1.0}}                  # dC damaged by 0.5, dD unchanged
    ad = _arm_delta(plan_s, rows_s, "x")
    exp_delta = ((1.0 + 0.0) + (53 / 2) * ((0.5 - 1.0) + (1.0 - 1.0))) / 463
    assert abs(ad["delta_hat"] - round(exp_delta, 4)) < 1e-9
    assert ad["sum_miss_S"] == 1.0 and ad["sum_ctrl_S"] == -0.5
    # ── REAL-DATA integrity (CPU-only file reads): frozen doc-set facts + v2 decode counts ──
    if os.path.exists(C.TOPUP_OUT):
        plan = probe_plan()                                   # hard-asserts 463/80/48/27-list/53/234/CTRL15
        assert plan["control_docs"] == sorted(CTRL15)
        assert plan["counts"] == {"n_miss": 48, "n_correct_missdocs": 105, "n_bothwrong_missdocs": 64,
                                  "n_correct_controldocs": 39, "n_decoded_queries": 256, "n_docs": 42,
                                  "n_docs_with_gpu_work": 40, "n_prefills": 40,
                                  "n_decodes": 1072, "n_previews": 512}, plan["counts"]
        # the two zero-currently-correct controls carry no decode work but stay in the recorded set
        assert [dn for dn in plan["control_docs"] if not plan["expected"].get(dn)] == ["4106696", "4145761"]
        if os.path.exists(C.CONFIRM_PIN):
            pin = json.load(open(C.CONFIRM_PIN))
            names = {d["doc_name"] for d in pin["docs"] if d["cell"] == "longdocurl"}
            missing = [dn for dn in plan["doc_order"] if plan["expected"].get(dn) and dn not in names]
            assert not missing, f"probe docs missing from pin: {missing}"
        print("paqc_p0_miss selftest: real-data checks OK (48 misses / 27 protocol docs / 53 no-miss / 234 "
              "correct / CTRL15 pinned / 256 decoded q / 1072 decodes / 40 GPU docs / all in pin)")
    print("paqc_p0_miss selftest: OK (binarize@0.5, rich recall taxonomy, ITER query+delim, STRUCT no-cap "
          "full expansion, promotion tau, same-page halo, header rows + grid-mismatch skip, retained cap guard, "
          "matched-budget-V0 top-score-to-target, realized-frac accounting, STRATIFIED fractional estimator "
          "point-identity + deterministic bootstrap + _arm_delta)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--max-docs", type=int, default=None, dest="max_docs",
                    help="process at most N incomplete docs then exit (fresh-process segmentation)")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.plan:
        print_plan()
    elif a.clean:
        clean_incomplete()
    elif a.verdict:
        verdict()
    elif a.run:
        run_probe(max_docs=a.max_docs)
    else:
        ap.error("pass --selftest | --plan | --run [--max-docs N] | --clean | --verdict")


if __name__ == "__main__":
    main()
