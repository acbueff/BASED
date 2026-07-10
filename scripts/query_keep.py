"""query_keep — D2 QUERY-KEEP: retrieval-head-guided query-conditioned audio retention policy (CPU).

Implements deep doc §3-D2 (gated by the shared G1 head-existence gate — mm_census AQ-3 must PASS
on Qwen2.5-Omni before any GPU dispatch of this policy):
  - retention_policy: score audio spans with the model's top-p% retrieval heads conditioned on
    the question (mean of span_scores_per_head over top_head_ids), keep query-relevant spans at
    full resolution + a time-uniform Frame floor (coverage guarantee: every time bin retains at
    least the per-bin floor tokens — transient events survive), SnapKV-style neighbor
    preservation within kept spans, exact budget accounting (kept <= budget always).
  - Eval-harness arms: arm_frame_uniform (time-aligned, query-blind), arm_snapkv_like
    (pooled-attention top-k, query-agnostic), arm_random, arm_query_keep (=retention_policy).
  - pareto_table: accuracy-vs-compression table at 60%/90% with the D2 bar quantity
    query_keep - max(Frame, SnapKV)  (bar: >= +2.0 F1 on the speech-sensitive group, DRAFT).
  - Wrong-query control: retention_overlap / gold_retention / d2_validity_check — the D2 validity
    requirement that the win COLLAPSE under a shuffled question (natively decisive per the doc;
    a query-invariant retention win is the F36/O13 content-salience artifact).

INTERFACE (consumes mm_census output FORMAT without importing mm_census):
  top_head_ids = a prefix of mm_census.retrieval_head_fraction()["sorted_heads"] — a list[int] of
  head indices sorted by descending null-calibrated retrieval score. span_scores_per_head is a
  plain [n_heads, n_spans] array of per-head attention mass on each audio span under the question.

Source docs: deep doc research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md
§3-D2 (mechanism, panel, bars, G1 gate); cache doc §2.4 (calibration) + §4.6-P4 (the D2/M8
recallable-vs-evicted collision check shares this substrate).
ACTION_QUEUE: D2 (QUERY-KEEP), gated by AQ-3/G1.

STATUS:
  COMPLETE            — retention_policy, arm_frame_uniform, arm_snapkv_like, arm_random,
                        arm_query_keep, pareto_table, retention_overlap, gold_retention,
                        d2_validity_check (CPU, selftested).
  TODO-AT-DISPATCH    — run_audiomarathon_kvpress_eval: real AudioMarathon wiring via kvpress
                        (task groups + published eviction-sweep baselines named in the stub;
                        raises NotImplementedError). Gate order: G1 PASS -> freeze bars -> GPU.

Deviations from doc math (documented):
  - The Frame floor is parameterized as a FRACTION OF THE BUDGET (frame_floor_frac) spread
    time-uniformly over bins, not an absolute token count — this keeps the coverage guarantee
    well-defined at every compression level; the doc leaves the floor size unspecified.
  - Partial span keeps take a contiguous prefix of the span window and are skipped below
    2 tokens, so kept spans are never isolated singletons (the SnapKV-neighbor intent).

Selftest (CPU, deterministic):
  cd /home/andbu/Documents/autoresearch/BASED/scripts && \
  /home/andbu/miniconda3/envs/ml/bin/python query_keep.py --selftest
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mm_common import get_rng, run_selftests

D2_BAR_DELTA_F1_DRAFT = 2.0        # QUERY-KEEP - max(Frame, SnapKV) >= +2.0 F1 (speech group) [DRAFT]
COLLAPSE_FRAC_DRAFT = 0.5          # wrong-query must erase >= 50% of the gain over Frame      [DRAFT]
FRAME_LEVEL_TOL_DRAFT = 0.15       # wrong-query gold retention within this of the Frame level [DRAFT]
MIN_PARTIAL_KEEP = 2               # never keep an isolated single token from a truncated span


# -------------------------------------------------------------------------------- retention policy
def _bin_slices(n_tokens: int, n_bins: int) -> List[np.ndarray]:
    return [np.asarray(b, dtype=int) for b in np.array_split(np.arange(n_tokens), n_bins)]


def _evenly_spaced(idx: np.ndarray, k: int) -> np.ndarray:
    """k evenly spaced picks from an index array (k <= len(idx) -> unique by monotone rounding)."""
    if k <= 0:
        return np.empty(0, dtype=int)
    if k >= len(idx):
        return idx.copy()
    return idx[np.unique(np.round(np.linspace(0, len(idx) - 1, k)).astype(int))]


def retention_policy(
    span_scores_per_head: np.ndarray,
    top_head_ids: Sequence[int],
    spans: Sequence[Tuple[int, int]],
    n_tokens: int,
    budget_tokens: int,
    frame_floor_frac: float = 0.25,
    n_time_bins: int = 20,
    neighbor_window: int = 1,
) -> Dict:
    """QUERY-KEEP retention: Frame floor + top-retrieval-head span keeps + neighbor preservation.

    span_scores_per_head: [n_heads, n_spans] per-head attention mass on each audio span under the
    matched question. top_head_ids: prefix of the mm_census sorted-head list (see header).
    spans: token ranges [start, end). Exact accounting: kept tokens <= budget_tokens ALWAYS.
    Floor: per_bin_floor = (frame_floor_frac * budget) // n_time_bins tokens per bin, evenly
    spaced within the bin (coverage guarantee). Span keeps: spans in descending top-head score
    order, each expanded by neighbor_window tokens each side (SnapKV-style), deduped against
    already-kept tokens; a final partial keep takes a contiguous prefix (>= MIN_PARTIAL_KEEP).
    Returns {"kept_mask", "kept_ids", "accounting"} — accounting has per-bin counts, the floor
    size, spans kept full/partial, and unspent budget.
    """
    s = np.asarray(span_scores_per_head, dtype=np.float64)
    heads = [int(h) for h in top_head_ids]
    assert s.ndim == 2 and heads, "need [n_heads, n_spans] scores and a non-empty head list"
    assert len(spans) == s.shape[1]
    assert 0 < budget_tokens <= n_tokens
    span_score = s[heads].mean(axis=0)  # [n_spans]
    kept = np.zeros(n_tokens, dtype=bool)
    bins = _bin_slices(n_tokens, n_time_bins)
    per_bin_floor = int(min(int(frame_floor_frac * budget_tokens) // n_time_bins,
                            budget_tokens // n_time_bins, min(len(b) for b in bins)))
    per_bin_floor = max(per_bin_floor, 0)
    for b in bins:
        kept[_evenly_spaced(b, per_bin_floor)] = True
    floor_ids = np.flatnonzero(kept)
    n_floor = int(kept.sum())
    remaining = budget_tokens - n_floor
    order = np.argsort(-span_score, kind="stable")
    kept_full: List[int] = []
    kept_partial: List[int] = []
    for sp in order:
        if remaining < MIN_PARTIAL_KEEP:
            break
        lo, hi = spans[int(sp)]
        lo, hi = max(0, lo - neighbor_window), min(n_tokens, hi + neighbor_window)
        cand = np.arange(lo, hi)[~kept[lo:hi]]
        if len(cand) == 0:
            continue
        if len(cand) <= remaining:
            kept[cand] = True
            remaining -= len(cand)
            kept_full.append(int(sp))
        else:
            kept[cand[:remaining]] = True  # contiguous prefix of the window
            kept_partial.append(int(sp))
            remaining = 0
            break
    kept_ids = np.flatnonzero(kept)
    assert len(kept_ids) <= budget_tokens, "budget accounting violated"
    return {
        "kept_mask": kept,
        "kept_ids": kept_ids,
        "accounting": {
            "budget_tokens": budget_tokens,
            "n_kept": int(len(kept_ids)),
            "n_floor": n_floor,
            "floor_ids": floor_ids,
            "n_span_kept": int(len(kept_ids)) - n_floor,
            "per_bin_floor": per_bin_floor,
            "per_bin_counts": [int(kept[b].sum()) for b in bins],
            "spans_kept_full": kept_full,
            "spans_kept_partial": kept_partial,
            "unspent": int(remaining),
            "neighbor_window": neighbor_window,
        },
    }


def arm_query_keep(*args, **kwargs) -> Dict:
    """Alias: the QUERY-KEEP arm of the eval harness IS retention_policy."""
    return retention_policy(*args, **kwargs)


# -------------------------------------------------------------------------------- baseline arms
def arm_frame_uniform(n_tokens: int, budget_tokens: int) -> np.ndarray:
    """Frame: time-aligned, query-blind uniform temporal downsampling to exactly the budget."""
    idx = np.unique(np.round(np.linspace(0, n_tokens - 1, budget_tokens)).astype(int))
    if len(idx) < budget_tokens:  # top up deterministically on rounding collisions
        extra = np.setdiff1d(np.arange(n_tokens), idx)[: budget_tokens - len(idx)]
        idx = np.sort(np.concatenate([idx, extra]))
    return idx


def arm_snapkv_like(
    token_scores: np.ndarray, budget_tokens: int, neighbor_window: int = 1
) -> np.ndarray:
    """SnapKV-like: query-AGNOSTIC pooled-attention top-k (pooling = the neighbor clustering).
    token_scores: [T] aggregated attention mass WITHOUT question conditioning (the arm's point:
    attention-based but query-blind at prefill, temporally destructive)."""
    t = np.asarray(token_scores, dtype=np.float64)
    w = 2 * neighbor_window + 1
    pooled = np.convolve(t, np.ones(w) / w, mode="same")
    return np.sort(np.argsort(-pooled, kind="stable")[:budget_tokens])


def arm_random(n_tokens: int, budget_tokens: int, seed: int = 0) -> np.ndarray:
    return np.sort(get_rng(seed).choice(n_tokens, size=budget_tokens, replace=False))


# ------------------------------------------------------------------------------------ pareto table
def pareto_table(
    results: Dict[str, Dict[float, float]],
    compressions: Sequence[float] = (60.0, 90.0),
    baselines: Sequence[str] = ("frame_uniform", "snapkv_like"),
    method: str = "query_keep",
) -> Dict:
    """Accuracy-vs-compression table + the D2 bar quantity per compression level.

    results: {arm: {compression_pct: accuracy}}. Emits per compression: every arm's accuracy,
    delta = method - max(baselines), and whether delta clears D2_BAR_DELTA_F1_DRAFT (+2.0 pts,
    DRAFT — the frozen bar also demands >= 0 on EVERY task family + CI > 0 at matched latency)."""
    rows = {}
    for c in compressions:
        accs = {arm: float(results[arm][c]) for arm in results if c in results[arm]}
        best_base = max(accs[b] for b in baselines if b in accs)
        delta = accs[method] - best_base
        rows[float(c)] = {
            "acc": accs,
            "best_baseline": best_base,
            "delta_method_minus_best_baseline": delta,
            "clears_plus2_DRAFT": bool(delta >= D2_BAR_DELTA_F1_DRAFT / 100.0),
        }
    return {"rows": rows, "bar_DRAFT": f"{method} - max{tuple(baselines)} >= +{D2_BAR_DELTA_F1_DRAFT} pts"}


# ------------------------------------------------------------------------------ wrong-query control
def retention_overlap(kept_a: np.ndarray, kept_b: np.ndarray) -> float:
    """Jaccard overlap of two kept-token id sets."""
    a, b = set(np.asarray(kept_a).tolist()), set(np.asarray(kept_b).tolist())
    u = len(a | b)
    return (len(a & b) / u) if u else 1.0


def gold_retention(kept_ids: np.ndarray, gold_mask: np.ndarray) -> float:
    """Fraction of gold tokens retained."""
    g = np.asarray(gold_mask, dtype=bool)
    kept = np.zeros(len(g), dtype=bool)
    kept[np.asarray(kept_ids, dtype=int)] = True
    return float((kept & g).sum() / max(g.sum(), 1))


def d2_validity_check(
    gold_ret_matched: float,
    gold_ret_wrongq: float,
    gold_ret_frame: float,
    collapse_frac: float = COLLAPSE_FRAC_DRAFT,
    frame_tol: float = FRAME_LEVEL_TOL_DRAFT,
) -> Dict:
    """The D2 validity requirement: the retention win must COLLAPSE under a shuffled question.

    PASS iff (a) there is a gain to collapse (matched > frame), (b) the wrong-query drop erases
    >= collapse_frac of that gain, and (c) wrong-query gold retention sits ~at the query-blind
    Frame level (|wrongq - frame| <= frame_tol). A query-invariant win (no collapse) is the
    F36/O13 content-salience artifact — report and stop, per the doc's 'natively decisive' note."""
    gain = gold_ret_matched - gold_ret_frame
    drop = gold_ret_matched - gold_ret_wrongq
    ok_gain = gain > 0
    ok_drop = drop >= collapse_frac * gain if ok_gain else False
    ok_level = abs(gold_ret_wrongq - gold_ret_frame) <= frame_tol
    verdict = ok_gain and ok_drop and ok_level
    return {
        "pass": bool(verdict),
        "gain_over_frame": gain,
        "wrongq_drop": drop,
        "wrongq_minus_frame": gold_ret_wrongq - gold_ret_frame,
        "thresholds_DRAFT": {"collapse_frac": collapse_frac, "frame_tol": frame_tol},
        "verdict": "GENUINELY_QUERY_CONDITIONED" if verdict else "CONTENT_SALIENCE_ARTIFACT_OR_NO_GAIN",
    }


# ----------------------------------------------------------------- TODO-AT-DISPATCH real wiring
def run_audiomarathon_kvpress_eval(*args, **kwargs) -> Dict:
    """TODO-AT-DISPATCH — real AudioMarathon eviction-sweep evaluation. GPU-gated; D2 may only
    dispatch after the shared G1 gate (mm_census.g1_head_existence_gate, AQ-3) PASSES on
    Qwen2.5-Omni-3B and the DRAFT bars here are frozen (git + chmod 444 + sha256).

    Wiring (deep doc §3-D2.4/.5): substrate = AudioMarathon (fully hosted), incl. its own
    pruning/eviction panel. Task groups: the speech-sensitive group where 3B is weak — SER (~25),
    ER (~40), SAR (~29) — plus the SED / SLUE span tasks (G1 substrate) and RACE long-doc QA
    (3.46 questions/audio; the multi-query cell shared with M8-P4). Published eviction-sweep
    baselines to run at matched budget via kvpress: Frame, FastV, DART, Random, SnapKV, TOVA,
    KNorm, StreamingLLM, plus full-context skyline and reimplemented-AudioKV (concurrent, code
    unreleased — cite). Sweep 60% and 90% compression; report the full Pareto (a win only in the
    90% collapse regime fails the hard rule and is reported as such); wrong-query arm mandatory.
    Lazy-import transformers/kvpress INSIDE this function."""
    raise NotImplementedError(
        "GPU-gated D2 wiring — G1 (AQ-3) must PASS first; see docstring for the dispatch plan."
    )


# ------------------------------------------------------------------------------- test constructions
def _mk_spans(n_spans: int, span_len: int) -> List[Tuple[int, int]]:
    return [(i * span_len, (i + 1) * span_len) for i in range(n_spans)]


def _head_scores(n_heads: int, n_spans: int, hot: Sequence[int], top: Sequence[int],
                 seed: int, hot_val: float = 1.0) -> np.ndarray:
    rng = get_rng(seed)
    s = 0.01 * rng.random((n_heads, n_spans))
    for h in top:
        s[h, list(hot)] += hot_val
    return s


# --------------------------------------------------------------------------------------- selftests
def _t_budget_exact() -> None:
    T, n_bins = 1000, 20
    spans = _mk_spans(50, 20)
    for seed in range(3):
        scores = _head_scores(8, 50, hot=list(range(0, 50, 5)), top=[0, 1], seed=seed)
        for budget in (400, 100):  # 60% and 90% compression
            r = retention_policy(scores, [0, 1], spans, T, budget,
                                 frame_floor_frac=0.25, n_time_bins=n_bins, neighbor_window=1)
            acc = r["accounting"]
            assert acc["n_kept"] <= budget
            assert acc["per_bin_floor"] >= 1
            assert all(c >= acc["per_bin_floor"] for c in acc["per_bin_counts"]), acc
    # baseline arms also budget-exact
    assert len(arm_frame_uniform(1000, 400)) == 400
    assert len(arm_random(1000, 100, seed=0)) == 100
    assert len(arm_snapkv_like(get_rng(1).random(1000), 400)) == 400


def _t_keeps_gold() -> None:
    T, budget = 1000, 400  # 60% compression
    grid = arm_frame_uniform(T, budget)
    non_grid = np.setdiff1d(np.arange(T), grid)
    gold_on = grid[40:280:4]              # 60 gold tokens ON the frame grid
    gold_off = non_grid[100:140]          # 40 gold tokens OFF the grid
    gold_toks = np.sort(np.concatenate([gold_on, gold_off]))
    decoy_toks = non_grid[300:400]
    spans = [(int(t), int(t) + 1) for t in gold_toks] + [(int(t), int(t) + 1) for t in decoy_toks]
    n_gold_spans = len(gold_toks)
    scores = _head_scores(8, len(spans), hot=list(range(n_gold_spans)), top=[0, 1, 2], seed=0)
    gold_mask = np.zeros(T, dtype=bool)
    gold_mask[gold_toks] = True
    r = retention_policy(scores, [0, 1, 2], spans, T, budget,
                         frame_floor_frac=0.25, n_time_bins=20, neighbor_window=1)
    qk = gold_retention(r["kept_ids"], gold_mask)
    fr = gold_retention(grid, gold_mask)
    rd = gold_retention(arm_random(T, budget, seed=0), gold_mask)
    assert qk >= 0.80, qk
    assert abs(fr - 0.60) < 1e-9, fr      # constructed exactly: 60/100 gold on the grid
    assert 0.25 <= rd <= 0.55, rd         # hypergeometric around 0.40 at seed 0
    assert qk > fr > rd


def _t_neighbor_preservation() -> None:
    T, n_bins, w = 600, 12, 2
    spans = [(40 * i + 10, 40 * i + 18) for i in range(10)]  # 10 spans of 8 tokens, spaced out
    scores = _head_scores(4, 10, hot=list(range(10)), top=[0], seed=2)
    scores[0] += np.linspace(1.0, 0.0, 10) * 0.5  # strictly ordered span priorities
    for budget in (200, 100):  # 100 forces a partial keep on the last span
        r = retention_policy(scores, [0], spans, T, budget,
                             frame_floor_frac=0.2, n_time_bins=n_bins, neighbor_window=w)
        acc = r["accounting"]
        # The neighbor-preservation invariant: runs of KEPT tokens are contiguous blocks;
        # a run may be a singleton ONLY if it is purely a Frame-floor token (floor tokens are
        # deliberately sparse coverage points). Any run containing a span-kept token must be
        # >= MIN_PARTIAL_KEEP long. Floor positions come from the policy itself (floor_ids) —
        # reconstructing them and subtracting would split contiguous runs at interior floor
        # tokens and manufacture phantom singletons.
        floor = np.zeros(T, dtype=bool)
        floor[acc["floor_ids"]] = True
        kept_ids = np.flatnonzero(r["kept_mask"])
        runs = np.split(kept_ids, np.flatnonzero(np.diff(kept_ids) > 1) + 1)
        span_run_lens = [len(x) for x in runs if len(x) and not floor[x].all()]
        assert span_run_lens and min(span_run_lens) >= MIN_PARTIAL_KEEP, span_run_lens
        if budget == 100:
            assert acc["spans_kept_partial"], acc  # the partial-keep path was exercised
        assert acc["n_kept"] <= budget


def _t_wrong_query_collapses() -> None:
    T, budget, n_spans, span_len = 1000, 400, 50, 20
    spans = _mk_spans(n_spans, span_len)
    gold_spans = list(range(2, 50, 5))  # 10 gold spans spread over time
    gold_mask = np.zeros(T, dtype=bool)
    for g in gold_spans:
        gold_mask[spans[g][0]:spans[g][1]] = True
    top = [0, 1, 2]
    matched = _head_scores(8, n_spans, hot=gold_spans, top=top, seed=3)
    perm = get_rng(0).permutation(n_spans)
    shuffled = matched[:, perm]  # scores under a shuffled question: high mass on decoy spans
    kw = dict(spans=spans, n_tokens=T, budget_tokens=budget,
              frame_floor_frac=0.5, n_time_bins=20, neighbor_window=0)
    r_m = retention_policy(matched, top, **kw)
    r_w = retention_policy(shuffled, top, **kw)
    frame_ids = arm_frame_uniform(T, budget)
    g_m = gold_retention(r_m["kept_ids"], gold_mask)
    g_w = gold_retention(r_w["kept_ids"], gold_mask)
    g_f = gold_retention(frame_ids, gold_mask)
    assert g_m >= 0.95, g_m
    assert abs(g_w - g_f) <= FRAME_LEVEL_TOL_DRAFT, (g_w, g_f)
    assert retention_overlap(r_m["kept_ids"], r_w["kept_ids"]) < 0.9
    v = d2_validity_check(g_m, g_w, g_f)
    assert v["pass"] and v["verdict"] == "GENUINELY_QUERY_CONDITIONED", v


def _t_pareto_helper() -> None:
    results = {
        "query_keep": {60.0: 0.70, 90.0: 0.50},
        "frame_uniform": {60.0: 0.65, 90.0: 0.48},
        "snapkv_like": {60.0: 0.66, 90.0: 0.45},
        "random": {60.0: 0.50, 90.0: 0.30},
    }
    t = pareto_table(results)
    r60, r90 = t["rows"][60.0], t["rows"][90.0]
    assert abs(r60["delta_method_minus_best_baseline"] - 0.04) < 1e-12
    assert r60["best_baseline"] == 0.66 and r60["clears_plus2_DRAFT"]
    assert abs(r90["delta_method_minus_best_baseline"] - 0.02) < 1e-12
    assert r90["clears_plus2_DRAFT"]  # exactly +2.0 pts clears (>=)
    assert r90["acc"]["random"] == 0.30


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftests(
            [
                ("k1_budget_exact", _t_budget_exact),
                ("k2_keeps_gold", _t_keeps_gold),
                ("k3_neighbor_preservation", _t_neighbor_preservation),
                ("k4_wrong_query_collapses", _t_wrong_query_collapses),
                ("k5_pareto_helper", _t_pareto_helper),
            ],
            "query_keep",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
