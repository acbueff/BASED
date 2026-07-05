#!/usr/bin/env python3
"""D0 — the post-[DEC18] cheap diagnostic battery ([O18]; design note research_directions_post_dec18.md).

INFERENCE-ONLY (no training). On the frozen scorers + the 4 D1 cells {s_niah@16K, s_niah@32K, mv_niah@16K,
mv_niah@32K}, measures whether the [F33] wall (`value-in-top-256 = P(needle ∈ retained 256) = 0` at length)
moves under budget-MECHANISM perturbations of the EXISTING per-token scores:

  D0(a) FLOORED PER-SEGMENT reallocation — `value-in-segment` = P(needle value span ⊆ top-f WITHIN its own
        segment) for G∈{16,32,64} segments, floor f=256//G. Question: is the wall the GLOBAL POOL (floors
        lift it ⇒ MECHANISM axis live, fund S1/C7/S9) or the SCORE (needle sub-floor even LOCALLY ⇒ SCORE
        wall, MECHANISM can't help ⇒ [DEC18] sharpens)?
  D0(b) BUDGET K-SWEEP — `value-in-top-K` for K∈{256,512,1024}. Question: is the collapse a budget-SIZE
        problem (recovers as K grows ⇒ [O9]/size lever) or allocation (stays 0)?

Scorer arms: needle clean.pt (CEILING — the supervised best case), generic downstream_s137 (the A2 H*-valid
SCORE axis, [F31]), surprise + tie (label-free, [F32]/[F33]). The CEILING tells us the ceiling; the
H*-valid/label-free arms are the live question. Selection only decides for needles in a PREFIX chunk (the
final chunk is read verbatim) — final-chunk needles are excluded from the selection metrics (recorded).

`--self-test` runs the pure mechanism functions on synthetic data (CPU, no model). The GPU driver writes
paper_results_d0_probe.json + prints the per-cell branch verdict. D0(c) per-layer re-score + D0(d)
retrieval-head firing are heavier arms, run separately.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("LC_ALL", "C")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

CHUNK = 2048
D1_CELLS = [("s_niah", 16384), ("s_niah", 32768), ("mv_niah", 16384), ("mv_niah", 32768)]
SEGMENTS = (16, 32, 64)
BUDGETS = (256, 512, 1024)
BASE_BUDGET = 256


def _utc():
    """Wall-clock stamp for the result _meta (audit; panel code-MINOR — distinguish re-runs over the same path)."""
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def per_layer_chance(span_len, prefix_len, k=BASE_BUDGET):
    """Exact null for the D0(c) event `ALL span_len value tokens ∈ top-k` under a position-permutation (the
    score is independent of position): P = C(prefix_len-span_len, k-span_len)/C(prefix_len, k) = prod_{j<span_len}
    (k-j)/(prefix_len-j). For span_len=1 this is k/prefix_len (≈1.78% @16K, k=256). Panel MINOR: the prior
    '~3.4% per-layer chance' was ASSERTED — this derives it. The any_layer UNION over L layers is bounded above
    by L·P (Bonferroni); we report the per-layer null and the union bound, NOT a single union point estimate."""
    from math import comb
    if span_len <= 0 or span_len > k or k > prefix_len:
        return 0.0
    return comb(prefix_len - span_len, k - span_len) / comb(prefix_len, k)


# ── Pure mechanism functions (CPU-testable; no torch/model) ───────────────────────────────────────

def _topk_positions(positions, scores, k):
    """The k highest-scoring positions (stable: ties broken by higher score then lower position)."""
    k = min(k, len(positions))
    order = sorted(range(len(positions)), key=lambda i: (-scores[i], positions[i]))
    return {positions[i] for i in order[:k]}


def value_in_topk(needle_positions, positions, scores, k):
    """1.0 iff ALL needle value-span positions are in the global top-k by score, else 0.0."""
    if not needle_positions:
        return 0.0
    return 1.0 if set(needle_positions) <= _topk_positions(positions, scores, k) else 0.0


def value_in_segment(needle_positions, positions, scores, ctx_len, G, budget=BASE_BUDGET):
    """D0(a): partition [0, ctx_len) into G contiguous segments; the needle's segment is the one containing
    needle_positions[0]; reserve floor f = max(1, budget//G) slots filled by the top-f scores WITHIN that
    segment. Return 1.0 iff ALL needle positions are in that segment's top-f (the needle competes LOCALLY)."""
    if not needle_positions:
        return 0.0
    seg_size = ctx_len / G
    needle_seg = int(needle_positions[0] // seg_size)
    seg_idx = [i for i, p in enumerate(positions) if int(p // seg_size) == needle_seg]
    if not seg_idx:
        return 0.0
    f = max(1, budget // G)
    seg_pos = [positions[i] for i in seg_idx]
    seg_sc = [scores[i] for i in seg_idx]
    topf = _topk_positions(seg_pos, seg_sc, f)
    return 1.0 if set(needle_positions) <= topf else 0.0


def per_layer_value_in_topk(needle_positions, per_layer_pos, per_layer_scores, k=BASE_BUDGET):
    """D0(c): given per-LAYER (positions, scores) for a query-conditioned similarity, return
    {layer L: value_in_topk^L}, plus 'any_layer' (1.0 iff the needle enters the top-k at ANY layer) and
    the 'best_layer'. Tests whether `value-in-top-256=0` is a one-shot/final-layer artifact (lifts under
    per-layer query conditioning ⇒ S10/M5) or selection-per-se (0 at every layer)."""
    out = {}
    any_hit, best = 0.0, None
    for L, (pos, sc) in enumerate(zip(per_layer_pos, per_layer_scores)):
        v = value_in_topk(needle_positions, pos, sc, k)
        out[L] = v
        if v > 0 and best is None:
            best = L
        any_hit = max(any_hit, v)
    return out, any_hit, best


def _null_floor_for_cell(cellkey, span_len=1, budget=BASE_BUDGET):
    """The per-layer position-permutation null for `value-in-top-budget` on this cell (T1-4a). prefix_len is
    parsed from the cell key (`task@CTX`); span_len defaults to 1 (the LOOSEST/largest per-layer null). This is
    the helper `_d0c_verdict` must call — the prior code gated `ci_lo > 0` and NEVER called `per_layer_chance`
    (at T=2048 the hypergeometric null ≈12.5%, so a null-level 13% rate spuriously passed)."""
    prefix = int(cellkey.split("@")[-1]) if "@" in cellkey else max(budget, 1)
    return per_layer_chance(span_len, prefix, budget)


def _d0c_verdict(cells, budget=BASE_BUDGET):
    """GATED D0(c) verdict (panel fix wf_151247e9: the prior un-gated 'any cell → fund S10' over-fired on a
    single cell) WITH the T1-4a null-floor fix: a cell is 'robust' iff `any_layer_ci_lo > per_layer_chance`
    (NOT `> 0`). A 'one-shot artifact' claim REQUIRES ≥2 D1 cells with a robust per-layer lift; a final-layer
    lift on any cell promotes the SCORE axis; otherwise it is a LOCALIZED FLICKER (a lead, NOT a verdict). Pure
    (CPU) — used live AND by --reverdict to scrub stored JSONs. (The full M5 Step-0 gate — per-T + the
    position-permutation p-value + the positive control — is `_m5_step0_verdict`.)"""
    robust = [ck for ck, c in cells.items()
              if (c.get("any_layer_ci_lo", 0) or 0) > _null_floor_for_cell(ck, budget=budget)]
    fin = [ck for ck, c in cells.items() if (c.get("value_in_top256_final_layer", 0) or 0) > 0]
    if fin:
        return ("QUERY-AWARENESS LIVE at the final layer: label-free ⟨h_q,h_i⟩ ranks the needle into top-256 at the "
                f"M3b/A1 extraction layer on {fin} → the query-aware SCORE feature is well-founded (proceed to M3b/A1).")
    if len(robust) >= 2:
        return (f"ONE-SHOT/PER-LAYER lift on ≥2 D1 cells ({robust}) → investigate S10/[M5] (per-layer read); "
                "M3b/A1 may need multi-layer features. (Confirm vs a position-permutation null first.)")
    if robust:
        return (f"MOSTLY NULL + a LOCALIZED FLICKER ({robust} only; lead, NOT a verdict): per-layer query-similarity "
                "ranks the needle in on a SINGLE cell, collapsing elsewhere → [DEC18] largely HOLDS; the trained M3b/A1 "
                "head (not this intrinsic dot) is the live lever. The flicker is a fragile lead (confirm vs a "
                "position-permutation null + a holdout seed before any S10/L27 follow-up).")
    return ("NO query-conditioned lift at ANY layer/cell: a per-layer label-free ⟨h_q,h_i⟩ cannot rank the needle into "
            "top-256 → [DEC18] SHARPENS (selection-at-length needs supervision even with per-layer query conditioning); "
            "M3b/A1's RAW ⟨h_q,h_i⟩ feature is a cautionary prior (the TRAINED head could still learn it).")


def _reverdict(path):
    """CPU re-scoring of a STORED D0 result JSON (panel wf_151247e9: code MAJOR + methods MINORs) — apply the
    GATED _d0c_verdict, add the per-layer position-permutation null (lead with the best-layer RATE, demote the
    any_layer union), and flag the ill-defined mv value_in_segment, all WITHOUT a GPU re-run (the per-cell
    aggregates suffice). The prior verdict is preserved under _meta.verdict_superseded for the audit trail."""
    with open(path) as f:
        d = json.load(f)
    meta = d.setdefault("_meta", {})
    cells = d.get("cells", {})
    notes = []
    is_d0c = meta.get("probe") == "c" or any(
        isinstance(v, dict) and "value_in_top256_any_layer" in v for v in cells.values())
    if is_d0c:
        old = d.get("verdict", "")
        new = _d0c_verdict(cells)
        if new != old:
            meta["verdict_superseded"] = old
        d["verdict"] = new
        nulls = {}
        for ck, c in cells.items():
            if not isinstance(c, dict):
                continue
            prefix = int(ck.split("@")[-1]) if "@" in ck else BASE_BUDGET
            p1 = per_layer_chance(1, prefix, BASE_BUDGET)            # loosest (1-token) per-layer null
            hist, nsel = c.get("best_layer_hist", {}), (c.get("n_selectable", 0) or 0)
            bL = max(hist, key=lambda L: hist[L]) if hist else None
            rate = (hist[bL] / nsel) if (bL is not None and nsel) else 0.0
            nulls[ck] = {"per_layer_null_1tok": round(p1, 5), "best_layer": (int(bL) if bL is not None else None),
                         "best_layer_rate": round(rate, 4), "ratio_vs_null": (round(rate / p1, 2) if p1 else None),
                         "note": "LEAD with best_layer_rate vs per_layer_null_1tok (multi-token spans → smaller null); "
                                 "any_layer is a MAX over ~L layers, null-bounded by L*per_layer_null → uninformative."}
        meta["per_layer_permutation_null"] = nulls
        notes.append("D0(c) verdict re-gated (>=2 D1 cells required for a 'fund S10' claim); per-layer position null added.")

    def _flag_mv(cellkey, agg):
        if isinstance(agg, dict) and "mv" in cellkey and isinstance(agg.get("value_in_segment"), dict):
            agg["_value_in_segment_ill_defined"] = True
            return 1
        return 0
    flagged = 0
    for k, v in cells.items():
        if isinstance(v, dict) and "@" in k:                # d0c-style: k is a cell key
            flagged += _flag_mv(k, v)
        elif isinstance(v, dict):                           # d0(a/b)-style: k is an arm, v is {cellkey: agg}
            for ck, agg in v.items():
                flagged += _flag_mv(ck, agg)
    if flagged:
        notes.append(f"mv value_in_segment flagged ill-defined on {flagged} cell(s); the K-sweep is the clean signal.")
    meta["reverdict_utc"] = _utc()
    meta["reverdict_notes"] = sorted(set(notes))
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    print(json.dumps({"path": path, "verdict": d.get("verdict"), "notes": meta["reverdict_notes"]}, indent=2))


def _cluster_bootstrap_lo(values, B=2000, seed=0):
    """One-sided 5th-percentile lower bound of the mean over trials (cluster=trial). (mean, lo)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.array([arr[rng.integers(0, arr.size, arr.size)].mean() for _ in range(B)])
    return float(arr.mean()), float(np.percentile(means, 5.0))


# ── M5 Step-0 large-T gate (T1-3/T1-4): per-T sweep + position-permutation p-value + positive control ──

def _per_trial_null_rate(span_len, prefix_len, per_layer_topT_sets, R=500, rng=None):
    """Per-trial position-permutation null for the any-layer `value-in-top-T` event: P(a RANDOM same-length span
    ⊆ top-T at SOME layer). The needle occupies the SAME positions at every layer, so a single random start is
    checked against every layer's precomputed top-T position set (mirrors the live `any_layer` aggregation). The
    score is position-independent (the permutation null). Pure (CPU)."""
    if span_len <= 0 or span_len > prefix_len:
        return 0.0
    rng = rng or np.random.default_rng(0)
    max_start = prefix_len - span_len
    hits = 0
    for _ in range(R):
        s = int(rng.integers(0, max_start + 1))
        span = set(range(s, s + span_len))
        if any(span <= ts for ts in per_layer_topT_sets):
            hits += 1
    return hits / R


def _position_permutation_pvalue(observed_hits, null_rates, B=2000, seed=0):
    """Per-cell position-permutation p-value for the any-layer `value-in-top-T` statistic (T1-4b). `observed_hits`
    = per-trial {0,1} (needle span ⊆ top-T at any layer); `null_rates` = the per-trial `_per_trial_null_rate`.
    Returns p = P(null cell mean ≥ observed cell mean) under per-trial Bernoulli(null_rate) resampling (the +1/+1
    add-one keeps p ∈ (0,1]). Pure (CPU)."""
    obs = np.asarray(observed_hits, dtype=float)
    q = np.asarray(null_rates, dtype=float)
    if obs.size == 0:
        return 1.0
    observed_mean = float(obs.mean())
    rng = np.random.default_rng(seed)
    draws = (rng.random((B, q.size)) < q[None, :]).mean(axis=1)
    return float((np.sum(draws >= observed_mean) + 1) / (B + 1))


def _cell_robust(c, alpha=0.05, trivial_floor=0.5):
    """A cell is ROBUST iff it is at a NON-TRIVIAL tier (`null_floor < trivial_floor` — excludes full-tier, where
    the floor → 1 and re-entry is vacuous) AND `ci_lo > null_floor` (T1-4a) AND `perm_p < alpha` (T1-4b). **None-
    safe:** a `null_floor` of exactly 0.0 is a LEGITIMATE value (multi-token needle spans make `per_layer_chance`
    underflow to ~0; the empirical `perm_p` is then the binding gate) — an `or`-truthiness shortcut would wrongly
    coerce 0.0 to 1.0 and silently mark every such cell trivial (the bug the GPU smoke caught). Pure (CPU)."""
    nf = c.get("null_floor"); nf = 1.0 if nf is None else float(nf)
    cl = c.get("ci_lo"); cl = 0.0 if cl is None else float(cl)
    pp = c.get("perm_p"); pp = 1.0 if pp is None else float(pp)
    return nf < trivial_floor and cl > nf and pp < alpha


def _m5_step0_verdict(tier_cells, positive_control_passed, alpha=0.05, trivial_floor=0.5):
    """The M5 Step-0 gate verdict (T1-3/T1-4). `tier_cells` = {T: {cellkey: {ci_lo, null_floor, perm_p, ...}}}.
    A cell is ROBUST per `_cell_robust` (non-trivial T ∧ ci_lo > null_floor ∧ perm_p < alpha). The trained M5 read
    is LICENSED-AS-A-PRIOR iff some non-trivial T has ≥ 2 robust cells AND the short-context positive control
    passed (so a long-context null is informative, not a broken probe). **Per T1-3 this is a PRIOR + cost-
    sequencer, NOT a kill**: a null SHARPENS the F34/F35 pessimistic prior and raises the bar for the HUMAN's
    go/no-go; it does NOT pre-register-forbid the trained build. Pure (CPU)."""
    robust_by_T = {}
    for T, cells in tier_cells.items():
        robust_by_T[T] = sorted([ck for ck, c in cells.items() if _cell_robust(c, alpha, trivial_floor)])
    fund_T = sorted([T for T, rob in robust_by_T.items() if len(rob) >= 2])
    licensed = bool(fund_T) and bool(positive_control_passed)
    if licensed:
        msg = (f"INTRINSIC per-layer read RE-ENTERS the needle above the position-permutation null on ≥2 D1 cells "
               f"at T={fund_T} (positive control PASSED) → the trained per-layer M5 read is LICENSED-AS-A-PRIOR by "
               f"the design (T1-3: NOT a kill — the trained Q_ℓ/K_ℓ could exceed the raw dot). The ~1–2 GPU-day "
               f"build + GPU spend is the HUMAN's call.")
    elif fund_T and not positive_control_passed:
        msg = (f"≥2 cells show a raw-dot lift at T={fund_T} BUT the short-context positive control FAILED → the "
               f"probe cannot rank even a REACHABLE needle, so the long-context signal is UNINFORMATIVE (do not "
               f"license on this; debug the probe before any go/no-go).")
    else:
        msg = ("NULL intrinsic per-layer read at every non-trivial T (no ≥2-cell re-entry above the per-layer "
               "permutation null) → SHARPENS the F34/F35 pessimistic prior (the READ axis likely closes; the "
               "intrinsic-read null is itself a localization finding). Per T1-3 this is NOT a pre-registered kill "
               "of the TRAINED read; the GPU go/no-go is the HUMAN's call.")
    return {"licensed_prior": licensed, "fund_T": fund_T,
            "robust_by_T": {str(k): v for k, v in robust_by_T.items()},
            "positive_control_passed": bool(positive_control_passed), "alpha": alpha,
            "trivial_floor": trivial_floor, "verdict": msg}


def _self_test():
    # 10 positions 0..9; score = position (so higher position = higher score). needle at pos 2.
    pos = list(range(10)); sc = [float(p) for p in pos]
    # global top-3 = {7,8,9}; needle 2 NOT in it.
    assert value_in_topk([2], pos, sc, 3) == 0.0
    # needle at 8 IS in global top-3.
    assert value_in_topk([8], pos, sc, 3) == 1.0
    # value_in_segment: ctx_len=10, G=2 → segments [0,5),[5,10); needle 2 in seg0; f=256//2=128 (huge) →
    # the whole segment fits → needle 2 in top-f of its segment → 1.0 (floor lifts a globally-losing needle).
    assert value_in_segment([2], pos, sc, ctx_len=10, G=2, budget=256) == 1.0
    # tight floor: budget=2, G=2 → f=1 per segment; seg0={0..4} top-1 by score = pos4; needle 2 NOT top-1 → 0.
    assert value_in_segment([2], pos, sc, ctx_len=10, G=2, budget=2) == 0.0
    # multi-token needle span must be FULLY inside.
    assert value_in_segment([3, 4], pos, sc, ctx_len=10, G=2, budget=8) == 1.0  # f=4, seg0 top-4={1,2,3,4} ⊇{3,4}
    assert value_in_topk([1, 9], pos, sc, 3) == 0.0  # 1 not in global top-3
    # D0(c) per-layer: 3 layers; needle pos 2. Layer0 ranks 2 low, Layer1 ranks 2 top, Layer2 low.
    pl_pos = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]
    pl_sc = [[9, 8, 0, 7], [0, 1, 9, 2], [5, 6, 1, 7]]
    out, any_hit, best = per_layer_value_in_topk([2], pl_pos, pl_sc, k=2)
    assert out == {0: 0.0, 1: 1.0, 2: 0.0} and any_hit == 1.0 and best == 1, (out, any_hit, best)
    out2, any2, _ = per_layer_value_in_topk([2], [[0, 1, 2, 3]] * 2, [[9, 8, 0, 7], [9, 8, 0, 7]], k=2)
    assert any2 == 0.0, "needle low at every layer ⇒ any_layer=0"
    # _d0c_verdict GATE (panel wf_151247e9): one flicker cell must NOT trigger 'fund S10'; ≥2 robust cells does.
    one = {"s_niah@16384": {"value_in_top256_any_layer": 0.188, "any_layer_ci_lo": 0.104, "value_in_top256_final_layer": 0.0},
           "s_niah@32768": {"value_in_top256_any_layer": 0.0, "any_layer_ci_lo": 0.0, "value_in_top256_final_layer": 0.0}}
    assert "LOCALIZED FLICKER" in _d0c_verdict(one), "single-cell flicker must be a lead, not a verdict"
    two = {k: {"value_in_top256_any_layer": 0.2, "any_layer_ci_lo": 0.1, "value_in_top256_final_layer": 0.0}
           for k in ("s_niah@16384", "s_niah@32768")}
    assert "≥2" in _d0c_verdict(two), "two robust cells should license the S10 lead"
    fin = {"s_niah@16384": {"value_in_top256_any_layer": 0.3, "any_layer_ci_lo": 0.2, "value_in_top256_final_layer": 0.1}}
    assert "final layer" in _d0c_verdict(fin), "a final-layer lift promotes the SCORE axis"
    null = {k: {"value_in_top256_any_layer": 0.0, "any_layer_ci_lo": 0.0, "value_in_top256_final_layer": 0.0} for k in two}
    assert "SHARPENS" in _d0c_verdict(null), "all-null sharpens DEC18"
    # per_layer_chance: 1-token null = k/prefix; multi-token strictly smaller; degenerate guards.
    assert abs(per_layer_chance(1, 16384, 256) - 256 / 16384) < 1e-9
    assert per_layer_chance(2, 16384, 256) < per_layer_chance(1, 16384, 256)
    assert per_layer_chance(0, 16384, 256) == 0.0 and per_layer_chance(300, 16384, 256) == 0.0
    # T1-4a null-floor fix: a ci_lo > 0 but BELOW per_layer_chance must NOT count as robust (the old bug).
    assert abs(_null_floor_for_cell("s_niah@16384") - 256 / 16384) < 1e-9
    below = {k: {"value_in_top256_any_layer": 0.005, "any_layer_ci_lo": 0.005, "value_in_top256_final_layer": 0.0}
             for k in ("s_niah@16384", "s_niah@32768")}        # 0.005 < per_layer_chance @256 on BOTH cells
    assert "SHARPENS" in _d0c_verdict(below), "ci_lo below per_layer_chance must NOT be robust (T1-4a)"
    # _per_trial_null_rate: positions 0..3, top-2 = {2,3}, span_len 1 → P(random pos ∈ {2,3}) = 0.5.
    assert 0.4 < _per_trial_null_rate(1, 4, [{2, 3}], R=4000, rng=np.random.default_rng(0)) < 0.6
    assert _per_trial_null_rate(1, 4, [{0, 1, 2, 3}], R=50) == 1.0   # full top set → always in
    assert _per_trial_null_rate(1, 4, [set()], R=50) == 0.0          # empty top set → never in
    assert _per_trial_null_rate(2, 1, [{0}], R=10) == 0.0            # span_len > prefix_len guard
    # _position_permutation_pvalue: observed≫null → tiny p; observed≤null → p≈1.
    assert _position_permutation_pvalue([1, 1, 1, 1], [0.0, 0.0, 0.0, 0.0]) < 0.01
    assert _position_permutation_pvalue([0, 0], [0.5, 0.5]) == 1.0
    assert _position_permutation_pvalue([1, 1], [1.0, 1.0]) == 1.0
    # _m5_step0_verdict: licensed (≥2 robust + control) / control-fail (uninformative) / trivial-floor / null.
    rc = {"ci_lo": 0.3, "null_floor": 0.125, "perm_p": 0.001}
    tc = {"1024": {"s_niah@16384": dict(rc), "s_niah@32768": dict(rc)}}
    vL = _m5_step0_verdict(tc, positive_control_passed=True)
    assert vL["licensed_prior"] and "LICENSED-AS-A-PRIOR" in vL["verdict"], vL
    vU = _m5_step0_verdict(tc, positive_control_passed=False)
    assert (not vU["licensed_prior"]) and "UNINFORMATIVE" in vU["verdict"], vU
    tc_full = {"full": {k: {"ci_lo": 0.99, "null_floor": 1.0, "perm_p": 0.0}
                        for k in ("s_niah@16384", "s_niah@32768")}}       # full-tier floor→1: never robust
    vF = _m5_step0_verdict(tc_full, positive_control_passed=True)
    assert (not vF["licensed_prior"]) and "SHARPENS" in vF["verdict"], vF
    tc_n = {"1024": {"s_niah@16384": {"ci_lo": 0.1, "null_floor": 0.125, "perm_p": 0.001},   # ci_lo < floor
                     "s_niah@32768": {"ci_lo": 0.3, "null_floor": 0.125, "perm_p": 0.2}}}     # p not significant
    vN = _m5_step0_verdict(tc_n, positive_control_passed=True)
    assert (not vN["licensed_prior"]) and "SHARPENS" in vN["verdict"], vN
    # REGRESSION (GPU smoke caught it): a LEGITIMATE null_floor=0.0 (multi-token span → per_layer_chance underflow)
    # must NOT be coerced to 1.0/trivial by an `or`-truthiness shortcut. ci_lo>0 ∧ perm_p<alpha ⇒ robust.
    assert _cell_robust({"ci_lo": 0.25, "null_floor": 0.0, "perm_p": 0.001})
    assert not _cell_robust({"ci_lo": 0.0, "null_floor": 0.0, "perm_p": 0.001})   # ci_lo must EXCEED the floor
    assert not _cell_robust({"ci_lo": 0.9, "null_floor": 1.0, "perm_p": 0.0})      # full-tier (1.0) excluded
    tc_z = {"1024": {k: {"ci_lo": 0.25, "null_floor": 0.0, "perm_p": 0.001} for k in ("s_niah@16384", "s_niah@32768")}}
    vZ = _m5_step0_verdict(tc_z, positive_control_passed=True)
    assert vZ["licensed_prior"] and vZ["fund_T"] == ["1024"], vZ
    # aggregation glue (no GPU): _agg_tier / _tier_block / _positive_control_passed.
    ag = _agg_tier({"any_hit": [1, 1, 0, 1], "final_hit": [1, 0, 0, 1], "null_rate": [0.1] * 4,
                    "span_len": [1] * 4, "prefix_len": [2048] * 4, "T_eff": [256] * 4})
    assert ag["n_selectable"] == 4 and ag["null_floor"] == round(256 / 2048, 5) and 0.0 <= ag["ci_lo"] <= 1.0
    by_T = _tier_block({"s_niah@4096": {"256": {"any_hit": [1, 0], "final_hit": [1, 0], "null_rate": [0.1, 0.1],
                                                "span_len": [1, 1], "prefix_len": [2048, 2048], "T_eff": [256, 256]}}})
    assert "256" in by_T and "s_niah@4096" in by_T["256"]
    # positive control: a REACHABLE short cell (high any_hit, small T on a short prefix) passes; an all-miss fails.
    _pc = lambda hits, nr: _tier_block({"s_niah@4096": {"256": {"any_hit": hits, "final_hit": hits, "null_rate": nr,
                          "span_len": [1] * len(hits), "prefix_len": [2048] * len(hits), "T_eff": [256] * len(hits)}}})
    assert _positive_control_passed(_pc([1] * 8, [0.05] * 8))
    assert not _positive_control_passed(_pc([0] * 8, [0.5] * 8))
    print("PASS: D0 mechanism self-test (topk + segment + per-layer + _d0c_verdict gate + per_layer_chance + "
          "M5 Step-0: null-floor fix + permutation null/p + _m5_step0_verdict + tier-agg glue)")


# ── GPU driver ────────────────────────────────────────────────────────────────────────────────────

def _collect_prefix_scores(haste, base_model, seq_tensor, num_prefix, arm, tie_w=128):
    """Per-prefix-token (abs_position, score) for one trial under a scorer `arm`:
      needle/generic → the learned scorer on extracted hidden states; surprise/tie → base_forward_*."""
    import torch
    from models.retention import base_forward_surprise, base_forward_tie
    positions, scores = [], []
    for c in range(num_prefix):
        chunk = seq_tensor[:, c * CHUNK:(c + 1) * CHUNK]
        with torch.no_grad():
            if arm in ("needle", "generic"):
                ch = haste._extract_hidden_states(chunk)
                sc = haste.token_retainer.compute_learned_scores(ch, h_q=None)[0]   # (C,) query-blind
            elif arm == "surprise":
                sc = base_forward_surprise(base_model, chunk)[0]
            elif arm == "tie":
                sc = base_forward_tie(base_model, chunk, tie_w)[0]
            else:
                raise ValueError(arm)
        sc = sc.detach().float().cpu().numpy()
        base = c * CHUNK
        positions.extend(int(base + i) for i in range(chunk.shape[1]))
        scores.extend(float(x) for x in sc)
    return positions, scores


def _collect_per_layer_query_scores(base_model, seq_tensor, num_prefix, query_ids, device):
    """D0(c): per-LAYER query-conditioned similarity `s_i^L = ⟨h_q^L, h_i^L⟩` over the prefix (a LABEL-FREE,
    query-conditioned signal — no needle labels). `h_q^L` = mean-pooled per-layer hidden state of the query
    tokens; `h_i^L` = per-layer hidden state of each prefix token (per-chunk forward = HASTE's regime, no
    cross-chunk state, FROZEN base). Returns (per_layer_positions, per_layer_scores) indexed by layer
    (0=embedding .. num_layers)."""
    import torch
    q = torch.tensor([list(query_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        hq = base_model(input_ids=q, output_hidden_states=True).hidden_states   # tuple (L+1) of (1,Q,D)
    h_q = [h[0].float().mean(0) for h in hq]                                     # (L+1) of (D,)
    nL = len(h_q)
    per_pos = [[] for _ in range(nL)]
    per_sc = [[] for _ in range(nL)]
    for c in range(num_prefix):
        chunk = seq_tensor[:, c * CHUNK:(c + 1) * CHUNK]
        with torch.no_grad():
            hs = base_model(input_ids=chunk, output_hidden_states=True).hidden_states
        base = c * CHUNK
        idx = [int(base + i) for i in range(chunk.shape[1])]
        for L in range(nL):
            s = (hs[L][0].float() @ h_q[L]).cpu().numpy()                       # (C,)
            per_pos[L].extend(idx)
            per_sc[L].extend(float(x) for x in s)
    return per_pos, per_sc


def _process_cell_trials(base, trials, tier_spec, null_R, seed_for_null):
    """Run the per-layer query probe (`_collect_per_layer_query_scores`) over a list of trials for ONE cell;
    return per-T aggregates. `tier_spec` = list of T tokens (ints, or the literal 'full' → prefix_end per trial).
    For each resolved T: `any_hit` (needle span ⊆ top-T at ANY layer), `final_hit` (⊆ top-T at the last layer),
    and the per-trial position-permutation `null_rate`. The full-tier (T ≥ prefix_end) is short-circuited
    (any_hit=null_rate=1 — re-entry is vacuous). Returns (per_T_lists, n_selectable, n_final_chunk_excluded,
    best_layers_256)."""
    import torch
    import scripts.eval_ruler_official as E
    per_T = {}
    n_sel = 0; n_fc = 0; best256 = []
    rng = np.random.default_rng(seed_for_null)
    for tr in trials:
        spans = (tr.get("selection") or {}).get("answer_value_spans") or []
        if not spans:
            continue
        seq = torch.tensor(tr["full_ids"], dtype=torch.long, device=E.DEVICE).unsqueeze(0)
        seq_len = seq.shape[1]; num_prefix = max(0, (seq_len - CHUNK) // CHUNK); prefix_end = num_prefix * CHUNK
        all_pos = [p for sp in spans for p in range(int(sp[0]), int(sp[1]))]
        if not all_pos or min(all_pos) >= prefix_end:
            n_fc += 1; continue                                          # needle read verbatim in the final chunk
        npos = [p for p in all_pos if p < prefix_end]
        ppos, psc = _collect_per_layer_query_scores(base, seq, num_prefix, tr["query_ids"], E.DEVICE)
        nL = len(ppos); nset = set(npos); span_len = len(npos)
        n_sel += 1
        for tok_T in tier_spec:
            is_full = (tok_T == "full")
            Teff = prefix_end if is_full else min(int(tok_T), prefix_end)
            label = "full" if is_full else str(int(tok_T))
            d = per_T.setdefault(label, {"any_hit": [], "final_hit": [], "null_rate": [],
                                         "span_len": [], "prefix_len": [], "T_eff": []})
            if Teff >= prefix_end:
                any_hit, final_hit, null_rate, best = 1.0, 1.0, 1.0, 0
            else:
                topsets = [_topk_positions(ppos[L], psc[L], Teff) for L in range(nL)]
                best = next((L for L in range(nL) if nset <= topsets[L]), None)
                any_hit = 1.0 if best is not None else 0.0
                final_hit = 1.0 if nset <= topsets[nL - 1] else 0.0
                null_rate = _per_trial_null_rate(span_len, prefix_end, topsets, R=null_R, rng=rng)
            d["any_hit"].append(any_hit); d["final_hit"].append(final_hit); d["null_rate"].append(null_rate)
            d["span_len"].append(span_len); d["prefix_len"].append(prefix_end); d["T_eff"].append(Teff)
            if label == "256" and best is not None:
                best256.append(best)
    return per_T, n_sel, n_fc, best256


def _agg_tier(d):
    """Aggregate one cell's per-T lists into the M5 Step-0 cell record (mean any_layer, cluster-bootstrap ci_lo,
    the analytic per-layer null floor `per_layer_chance` averaged over trials, the empirical permutation p)."""
    any_hit = d["any_hit"]
    agg = {"n_selectable": len(any_hit)}
    if any_hit:
        mean, lo = _cluster_bootstrap_lo(any_hit)
        floors = [per_layer_chance(sl, pl, te) for sl, pl, te in zip(d["span_len"], d["prefix_len"], d["T_eff"])]
        agg.update({
            "value_in_topX_any_layer": round(float(mean), 4),
            "ci_lo": round(float(lo), 4),
            "value_in_topX_final_layer": round(float(np.mean(d["final_hit"])), 4),
            "null_floor": round(float(np.mean(floors)), 5),
            "null_rate_mean": round(float(np.mean(d["null_rate"])), 4),
            "perm_p": round(_position_permutation_pvalue(any_hit, d["null_rate"]), 4),
            "span_len_mean": round(float(np.mean(d["span_len"])), 2),
            "prefix_len": int(np.median(d["prefix_len"])),
        })
    return agg


def _positive_control_passed(pc_tier_cells, alpha=0.05, trivial_floor=0.5):
    """The short-context positive control passes iff ≥1 short cell is ROBUST at a non-trivial T (the probe CAN
    rank a REACHABLE needle above the permutation null) — else a long-context null is uninformative (T1-4b)."""
    for cells in pc_tier_cells.values():                                 # cells: {cellkey: agg} at one T
        for c in cells.values():
            if _cell_robust(c, alpha, trivial_floor):
                return True
    return False


def _tier_block(per_cell_T):
    """Reshape {cellkey: {T_label: per_T_lists}} → {T_label: {cellkey: agg}} (the verdict's view)."""
    by_T = {}
    for ck, T_lists in per_cell_T.items():
        for T_label, d in T_lists.items():
            by_T.setdefault(T_label, {})[ck] = _agg_tier(d)
    return by_T


def run_probe_c(args):
    """D0(c): is `value-in-top-T = 0` a one-shot/final-layer artifact (lifts under per-layer query conditioning
    ⇒ S10/M5 live) or selection-per-se (0 at every layer ⇒ DEC18 sharpens)? With `--tier-budgets` this becomes
    the **M5 Step-0 large-T gate** (T1-3/T1-4): sweep T ∈ {256,1024,2048,full}, gate `ci_lo > per_layer_chance`
    PER CELL at the gating T + a per-cell position-permutation p-value, with the ≥2-cell rule firing ONLY after
    the short-context positive control passes. Step-0 is a PRIOR + cost-sequencer, NOT a kill (T1-3)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import scripts.eval_ruler_official as E
    from constants import BASE_MODEL_ID
    seeds = [int(s) for s in args.seeds.split(",")]
    m5_mode = bool(args.tier_budgets)
    tier_spec = ([t.strip() for t in args.tier_budgets.split(",") if t.strip()] if m5_mode else ["256"])
    tier_spec = [("full" if t == "full" else int(t)) for t in tier_spec]
    tasks = sorted({t for t, _ in D1_CELLS}); ctxs = sorted({c for _, c in D1_CELLS})
    pc_ctx = int(args.positive_control_ctx)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    docs = E.load_pg19_docs(tok, num_docs=args.num_docs, min_token_len=max(ctxs) + 512)
    trials_by_seed = {s: E.generate_all_trials(tasks, ctxs, args.max_examples, docs, tok, s) for s in seeds}
    pc_trials_by_seed = ({s: E.generate_all_trials(tasks, [pc_ctx], args.max_examples, docs, tok, s) for s in seeds}
                         if m5_mode else {})
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=E.DTYPE, attn_implementation="sdpa").to(E.DEVICE).eval()

    def _collect(cells_spec, trials_by_s, spec=tier_spec):
        """Aggregate per cell across seeds → ({cellkey: {T_label: per_T_lists}}, {cellkey: n_fc}, {cellkey: hist}).
        `spec` is the per-T sweep (defaults to the gating `tier_spec`; the positive control overrides it so it
        always has a non-trivial reachability tier — MINOR red-team fold)."""
        per_cell_T, n_fc, best_hist = {}, {}, {}
        for t, c in cells_spec:
            ck = f"{t}@{c}"; merged = {}; fc = 0; b256 = []
            for s in seeds:
                trials = [x for x in trials_by_s[s][t] if x["ctx_len"] == c]
                pT, _ns, nfc, bb = _process_cell_trials(base, trials, spec, args.null_R, s)
                fc += nfc; b256 += bb
                for T_label, d in pT.items():
                    md = merged.setdefault(T_label, {k: [] for k in d})
                    for k, v in d.items():
                        md[k].extend(v)
            per_cell_T[ck] = merged; n_fc[ck] = fc
            best_hist[ck] = {int(L): b256.count(L) for L in sorted(set(b256))}
        return per_cell_T, n_fc, best_hist

    per_cell_T, n_fc, best_hist = _collect(D1_CELLS, trials_by_seed)
    tier_cells = _tier_block(per_cell_T)

    # legacy T=256 `cells` block (keeps _d0c_verdict / _reverdict working in both modes)
    cells_out = {}
    for ck, T_lists in per_cell_T.items():
        a256 = _agg_tier(T_lists.get("256", {"any_hit": [], "final_hit": [], "null_rate": [],
                                             "span_len": [], "prefix_len": [], "T_eff": []}))
        agg = {"n_selectable": a256.get("n_selectable", 0), "n_final_chunk_excluded": n_fc[ck]}
        if a256.get("n_selectable"):
            agg["value_in_top256_any_layer"] = a256["value_in_topX_any_layer"]
            agg["value_in_top256_final_layer"] = a256["value_in_topX_final_layer"]
            agg["any_layer_ci_lo"] = a256["ci_lo"]
            agg["best_layer_hist"] = best_hist[ck]
        cells_out[ck] = agg

    meta = {"experiment": "D0(c) per-layer query-conditioned similarity probe", "probe": "c",
            "m5_step0": m5_mode, "cells": [f"{t}@{c}" for t, c in D1_CELLS], "seeds": seeds, "budget": BASE_BUDGET,
            "signal": "label-free s_i^L = <h_q^L, h_i^L> (mean-pooled query, frozen base, per chunk)",
            "utc": _utc(), "verdict_is_gated": "_d0c_verdict: a 'fund S10' claim needs >=2 D1 cells",
            "git_commit": os.popen("git -C %s rev-parse --short HEAD" % ROOT).read().strip()}
    out = {"_meta": meta, "cells": cells_out, "verdict": _d0c_verdict(cells_out)}

    if m5_mode:
        # The positive control needs ≥1 NON-trivial reachability tier for its short prefix (a long-ctx null is
        # uninformative if the probe can't even rank a reachable needle, T1-4b). The gating `tier_spec` may have
        # none small enough (e.g. T≥prefix/2 at pc_ctx → null_floor≥0.5 → all trivial), which would make the
        # LICENSE path silently unreachable; so always include BASE_BUDGET plus any sub-prefix gating Ts. (fold)
        pc_prefix = (max(0, (pc_ctx - CHUNK) // CHUNK)) * CHUNK
        pc_spec = sorted({BASE_BUDGET} | {t for t in tier_spec if isinstance(t, int) and t < pc_prefix})
        pc_nontrivial = [t for t in pc_spec if pc_prefix and per_layer_chance(1, pc_prefix, t) < 0.5]
        pc_cell_T, _pc_fc, _pc_hist = _collect([(t, pc_ctx) for t in tasks], pc_trials_by_seed, spec=pc_spec)
        pc_tier = _tier_block(pc_cell_T)
        pc_pass = _positive_control_passed(pc_tier)
        if not pc_nontrivial:
            print(f"WARNING: positive-control ctx={pc_ctx} (prefix {pc_prefix}) has NO non-trivial tier in "
                  f"{pc_spec} — the control can never pass, the LICENSE path is unreachable. Raise --positive-"
                  f"control-ctx so prefix/2 > a swept tier.")
        step0 = _m5_step0_verdict(tier_cells, pc_pass)
        meta.update({"tier_budgets": tier_spec, "positive_control_ctx": pc_ctx, "positive_control_spec": pc_spec,
                     "positive_control_nontrivial_tiers": pc_nontrivial, "null_R": args.null_R,
                     "frozen_meta": "m5_step0_frozen_meta.json (pre-register BEFORE the GPU run)",
                     "step0_is_prior_not_kill": "T1-3: a null SHARPENS the prior + informs the HUMAN go/no-go; "
                                                "it does NOT pre-register-forbid the trained build."})
        out.update({"tier_budgets": tier_cells, "positive_control": {"ctx": pc_ctx, "passed": pc_pass,
                    "spec": pc_spec, "nontrivial_tiers": pc_nontrivial, "cells": pc_tier},
                    "m5_step0_verdict": step0, "verdict": step0["verdict"]})

    outp = os.path.join(ROOT, args.out)
    if args.no_clobber and os.path.exists(outp):
        sys.exit(f"--no-clobber: refusing to overwrite existing {args.out} (DEC9/F19). Move it or pick a new --out.")
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"verdict": out["verdict"]}, indent=2)); print(f"wrote {args.out}")


def run_gpu(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import scripts.eval_ruler_official as E
    from models.retention import LearnedTokenScorer
    from constants import BASE_MODEL_ID

    seeds = [int(s) for s in args.seeds.split(",")]
    tasks = sorted({t for t, _ in D1_CELLS}); ctxs = sorted({c for _, c in D1_CELLS})
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    docs = E.load_pg19_docs(tok, num_docs=args.num_docs, min_token_len=max(ctxs) + 512)
    trials_by_seed = {s: E.generate_all_trials(tasks, ctxs, args.max_examples, docs, tok, s) for s in seeds}

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=E.DTYPE, attn_implementation="sdpa").to(E.DEVICE).eval()
    haste = E.load_haste(base, E.DEVICE, tok)

    ckpts = {"needle": "learned_token_scorer_clean.pt", "generic": "learned_token_scorer_downstream_s137.pt"}
    arms = [a for a in args.arms.split(",") if a]
    out = {"_meta": {"experiment": "D0 diagnostic battery (a: floored-segment, b: K-sweep)",
                     "cells": [f"{t}@{c}" for t, c in D1_CELLS], "segments": list(SEGMENTS),
                     "budgets": list(BUDGETS), "seeds": seeds, "arms": arms, "utc": _utc(),
                     "git_commit": os.popen("git -C %s rev-parse --short HEAD" % ROOT).read().strip()},
           "cells": {}}

    for arm in arms:
        if arm in ckpts:
            sc = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
            sc.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", ckpts[arm]), map_location="cpu", weights_only=True))
            haste.token_retainer.learned_scorer = sc.to(device=E.DEVICE, dtype=E.DTYPE).eval()
        per_cell = {f"{t}@{c}": {"vtop256": [], "vseg": {G: [] for G in SEGMENTS},
                                 "vtopK": {K: [] for K in BUDGETS}, "n": 0, "n_final_chunk": 0}
                    for t, c in D1_CELLS}
        for s in seeds:
            for t, c in D1_CELLS:
                trials = [tr for tr in trials_by_seed[s][t] if tr["ctx_len"] == c]
                cell = per_cell[f"{t}@{c}"]
                for tr in trials:
                    spans = (tr.get("selection") or {}).get("answer_value_spans") or []
                    if not spans:
                        continue
                    seq = torch.tensor(tr["full_ids"], dtype=torch.long, device=E.DEVICE).unsqueeze(0)
                    seq_len = seq.shape[1]; num_prefix = max(0, (seq_len - CHUNK) // CHUNK)
                    prefix_end = num_prefix * CHUNK
                    # needle positions (union of all value spans, abs) restricted to the prefix (selectable).
                    npos = [p for sp in spans for p in range(int(sp[0]), int(sp[1]))]
                    cell["n"] += 1
                    if not npos or min(npos) >= prefix_end:
                        cell["n_final_chunk"] += 1           # read verbatim, not a selection question
                        continue
                    npos = [p for p in npos if p < prefix_end]
                    positions, scores = _collect_prefix_scores(haste, base, seq, num_prefix, arm, args.tie_window)
                    cell["vtop256"].append(value_in_topk(npos, positions, scores, BASE_BUDGET))
                    for G in SEGMENTS:
                        cell["vseg"][G].append(value_in_segment(npos, positions, scores, prefix_end, G))
                    for K in BUDGETS:
                        cell["vtopK"][K].append(value_in_topk(npos, positions, scores, K))
        # aggregate
        cells_out = {}
        for ck, d in per_cell.items():
            sel_n = len(d["vtop256"])
            agg = {"n_trials": d["n"], "n_final_chunk_excluded": d["n_final_chunk"], "n_selectable": sel_n}
            if sel_n:
                agg["value_in_top256"] = round(float(np.mean(d["vtop256"])), 4)
                agg["value_in_segment"] = {str(G): round(float(np.mean(d["vseg"][G])), 4) for G in SEGMENTS}
                agg["value_in_topK"] = {str(K): round(float(np.mean(d["vtopK"][K])), 4) for K in BUDGETS}
                # one-sided lower CIs (cluster=trial) for the headline numbers
                agg["value_in_top256_ci_lo"] = round(_cluster_bootstrap_lo(d["vtop256"])[1], 4)
                agg["value_in_segment_G64_ci_lo"] = round(_cluster_bootstrap_lo(d["vseg"][64])[1], 4)
            cells_out[ck] = agg
        out["cells"][arm] = cells_out

    # branch verdict (driven by the label-free/generic arms — the live question; needle is the CEILING)
    live = next((a for a in ("generic", "tie", "surprise") if a in out["cells"]), None)
    verdict = "INCONCLUSIVE (no label-free/generic arm run)"
    if live:
        lc = out["cells"][live]
        any_seg = any((c.get("value_in_segment", {}).get("64", 0) or 0) > 0 for c in lc.values())
        any_K = any((c.get("value_in_topK", {}).get("1024", 0) or 0) > 0 for c in lc.values())
        any_top256 = any((c.get("value_in_top256", 0) or 0) > 0 for c in lc.values())
        if any_seg:
            verdict = (f"MECHANISM axis LIVE: floored per-segment reallocation lifts value-in-segment off 0 on "
                       f"the {live} arm → the wall is the GLOBAL POOL, not the score → fund S1/C7/S9.")
        elif any_K and not any_top256:
            verdict = (f"BUDGET-SIZE lever ({live}): value-in-top-K recovers as K grows → an [O9]/size axis, not "
                       f"a single-needle escape.")
        else:
            verdict = (f"SCORE WALL (the {live} arm): the needle is sub-floor EVEN LOCALLY (value-in-segment=0 at "
                       f"G=64) and K-invariant → MECHANISM floors cannot help → [DEC18] SHARPENS to 'selection-at-"
                       f"length needs supervision even under per-segment floors + larger budgets'. Run D0(c)/(d) next.")
    out["verdict"] = verdict
    outp = os.path.join(ROOT, args.out)
    if args.no_clobber and os.path.exists(outp):
        sys.exit(f"--no-clobber: refusing to overwrite existing {args.out} (DEC9/F19). Move it or pick a new --out.")
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"verdict": verdict}, indent=2))
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description="D0 diagnostic battery (a: floored-segment, b: K-sweep)")
    ap.add_argument("--self-test", action="store_true", help="CPU mechanism self-test (no model)")
    ap.add_argument("--probe", default="ab", choices=["ab", "c"],
                    help="'ab' = D0(a) floored-segment + D0(b) K-sweep (default); 'c' = D0(c) per-layer "
                         "query-conditioned similarity (one-shot-artifact vs selection-per-se).")
    ap.add_argument("--arms", default="needle,generic,surprise,tie")
    ap.add_argument("--seeds", default="42,137,2024")
    ap.add_argument("--max-examples", type=int, default=20)
    ap.add_argument("--num-docs", type=int, default=30)
    ap.add_argument("--tie-window", type=int, default=128)
    ap.add_argument("--tier-budgets", default=None, metavar="T[,T...]",
                    help="M5 Step-0 mode (implies --probe c): sweep the per-layer read tier T, e.g. "
                         "'256,1024,2048,full' ('full' = the full prefix). Activates the per-T gate "
                         "(ci_lo > per_layer_chance + a permutation p-value), the short-context positive control, "
                         "and `_m5_step0_verdict`. Default --out → paper_results_m5_step0_gate.json.")
    ap.add_argument("--positive-control-ctx", type=int, default=4096,
                    help="M5 Step-0: the short context for the positive control (needle reachable; needs ≥2 chunks "
                         "for a prefix). The control must rank a REACHABLE needle above null or a long-ctx null is "
                         "uninformative (T1-4b).")
    ap.add_argument("--null-R", type=int, default=500, help="M5 Step-0: random spans per trial for the per-trial "
                                                            "position-permutation null rate.")
    ap.add_argument("--no-clobber", action="store_true", help="Refuse to overwrite an existing --out (DEC9/F19).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reverdict", default=None, metavar="PATH",
                    help="CPU-only: re-gate the verdict + add the per-layer null + flag mv value_in_segment on a "
                         "STORED result JSON (no GPU re-run). Preserves the old verdict under verdict_superseded.")
    args = ap.parse_args()
    if args.reverdict:
        _reverdict(args.reverdict); return
    if args.self_test:
        _self_test(); return
    if args.tier_budgets:
        args.probe = "c"                                                # the M5 Step-0 gate is a probe-c extension
    if args.out is None:                                                # resolve the default by mode (distinct M5 out)
        args.out = "paper_results_m5_step0_gate.json" if args.tier_budgets else "paper_results_d0_probe.json"
    if args.probe == "c":
        run_probe_c(args)
    else:
        run_gpu(args)


if __name__ == "__main__":
    main()
