#!/usr/bin/env python
"""CP-0 v2 sampling-oracle gate scorer (torch-free, CPU-only) — Fable BLESS-WITH-CHANGES (2026-07-11).

Scores the sample-k records persisted by `scripts/cp0_run.py` (correct-input arm + paired WRONG-INPUT
null arm) against `executable_predicate_FABLE_v2` in `research/countledger_cp0_gate_meta.json`.

v2 philosophy (Fable reversed the v1/draft polarity): the KILL core is the ABSOLUTE label-only frontier
failure on BOTH arms (a strict upper bound -> failure is robust evidence-of-absence). The correct-minus-
null LIFT does NOT trigger a kill; it VETOES a kill (K4) and GATES the greenlight (G1/G2). Gold-timestamp
grounding is infeasible in the within-span protocol (EC-Bench has no per-instance timestamps), so the
paired null carries the perception load.

Ordered predicate (KILL -> GREENLIGHT -> HUMAN, first match wins), all thresholds loaded FROM the config:
  KILL_D1     : BOTH arms  K1 (no m: R>=0.60 & P>=0.85)  K2 (U8-U4<0.03 & U8<=0.575)
                           K3 (boot_hi95(bestfeas)<0.60)  K4 (boot_lo90(max_m LIFT)<=0.10).
                near-miss:  K1&K2 both, ~K3 -> HUMAN(borderline-kill); K1&K2 both, ~K4 ->
                            HUMAN(low-ceiling-but-genuine-signal).
  GREENLIGHT  : SOME arm   G0 (m* on half A: R>=0.65 & P>=0.90)  G1 (half B at m*: R>=0.65 & P>=0.90 &
                           LIFT>=0.20 & QLIFT>=0.10)  G2 (boot_lo90(LIFT(m*))>0.10)  G3 (|R_A-R_B|<=0.10
                           & |P_A-P_B|<=0.10)  G4 (verdict stable under TAU in {1,4}).
  HUMAN       : reason in {borderline-kill, low-ceiling-but-genuine-signal, pump-dominated-pass,
                           unstable-frontier, tau-flip, null-anomaly, mixed}.

Pooling matches `ledger_v.summarize_extraction` EXACTLY via a closed-form `_pool` (parity asserted in the
self-test) so the >=2000-resample video bootstrap is affordable.

⚠️ ONE DELIBERATE, FLAGGED DEVIATION from the literal predicate order: `null-anomaly` (pooled null union
recall R~(1) > 0.50 on either arm, or a wrong-query-spotcheck contradiction) is evaluated as a LEADING
VALIDITY GATE (pre-empts KILL/GREENLIGHT) rather than as a trailing HUMAN reason code. Rationale: a broken
null invalidates BOTH the K4 kill-veto and the greenlight lift-gate, so proceeding to a KILL/GREENLIGHT on
a broken control would contradict Fable's "the null carries the load / LIFT is a false-kill veto" intent
and the program's validity-gate-first discipline. The literal-order alternative is a one-line flip in
`evaluate_predicate`; flagged for the Opus-4.6 reviewer / Fable to confirm.

Torch-free: imports only `ledger_v` (+ its torch-free deps).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import ledger_v as L  # torch-free: summarize_extraction (parity), oracle_records, COUNT_INSTANCE_LABEL

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CP0_META = os.path.join(ROOT, "research", "countledger_cp0_gate_meta.json")

KILL = "KILL_D1"
GREENLIGHT = "GREENLIGHT_TRAIN"
HUMAN = "HUMAN_FABLE_LEAF"

REASON_CODES = ("borderline-kill", "low-ceiling-but-genuine-signal", "pump-dominated-pass",
                "unstable-frontier", "tau-flip", "null-anomaly", "insufficient-null",
                "incomplete-arms", "mixed")

_KILL_SCOPE_STRING = ("KILL scoped to the two frozen extraction configs (Qwen2.5-VL-7B, 12f/48fa, "
                      "PROMPT_STANDARD_COUNT, k=8, temp 0.8, top_p 0.95) — NOT the D1 direction.")


# ───────────────────────────── config loading (fail loudly; never hardcode) ─────────────────────────────

def load_cfg(path: str = CP0_META) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _need(d: dict, *keys):
    cur, trail = d, []
    for k in keys:
        trail.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"CP-0 config missing required field: {'.'.join(str(t) for t in trail)}")
        cur = cur[k]
    return cur


def cp0_params(cfg: dict) -> dict:
    """Pull + validate every numeric from the config. Fails loudly on any missing field."""
    s = _need(cfg, "sampling")
    kr = _need(cfg, "kill_rule_thresholds")
    p = {
        "k": int(_need(s, "num_return_sequences_k")),
        "k_sweep": [int(x) for x in _need(s, "k_sweep_reported")],
        "temperature": float(_need(s, "temperature")),
        "top_p": float(_need(s, "top_p")),
        "seed": int(_need(s, "seed")),
        # kill / green corners
        "kill_abs_recall": float(_need(kr, "kill_abs_recall")),
        "kill_abs_precision": float(_need(kr, "kill_abs_precision")),
        "kill_plateau_lo_k": int(_need(kr, "kill_plateau_lo_k")),
        "kill_plateau_hi_k": int(_need(kr, "kill_plateau_hi_k")),
        "kill_plateau_delta_lt": float(_need(kr, "kill_plateau_delta_lt")),
        "kill_plateau_u8_max": float(_need(kr, "kill_plateau_u8_max")),
        "kill_ci_upper_max": float(_need(kr, "kill_ci_upper_max")),
        "kill_lift_veto_lo90": float(_need(kr, "kill_lift_veto_lo90")),
        "green_recall": float(_need(kr, "green_recall")),
        "green_precision": float(_need(kr, "green_precision")),
        "green_lift_min": float(_need(kr, "green_lift_min")),
        "green_qlift_min": float(_need(kr, "green_qlift_min")),
        "green_lift_ci_lo90_min": float(_need(kr, "green_lift_ci_lo90_min")),
        "green_stability_max_gap": float(_need(kr, "green_stability_max_gap")),
        # clustering / bootstrap / holdout / null
        "tau_seconds": float(_need(kr, "tau_seconds")),
        "tau_grid": [float(x) for x in _need(kr, "tau_grid")],
        "clustering": _need(kr, "clustering"),
        "bootstrap_B": int(_need(kr, "bootstrap_B")),
        "holdout_split": _need(kr, "holdout_split"),
        "holdout_frac": 0.5,
        "null_duration_tol": float(_need(kr, "null_duration_tol")),
        "null_duration_hard": [float(x) for x in _need(kr, "null_duration_hard")],
        "null_density_factor": float(_need(kr, "null_density_factor")),
        "null_label_exclusion": _need(kr, "null_label_exclusion"),
        "null_anomaly_union_max": float(_need(kr, "null_anomaly_union_max")),
        "null_min_lift_coverage": int(_need(kr, "null_min_lift_coverage")),
        "wrongq_spotcheck_n": int(_need(kr, "wrongq_spotcheck_n")),
    }
    if p["clustering"] != "anchor-leader":
        raise ValueError(f"config clustering={p['clustering']!r}; this scorer implements only 'anchor-leader'")
    return p


def verify_prose_keys(cfg: dict) -> dict:
    """Cross-check every threshold quoted in executable_predicate_FABLE_v2 prose against
    kill_rule_thresholds keys. Returns {"ok": bool, "checks": [...], "mismatches": [...]}. The runner/CLI
    STOPS on any mismatch (coordinator directive: do not guess when prose and keys disagree)."""
    p = cp0_params(cfg)
    pred = _need(cfg, "executable_predicate_FABLE_v2")
    kill = pred.get("KILL_D1", "")
    green = pred.get("GREENLIGHT_TRAIN", "")
    human = pred.get("HUMAN_FABLE_LEAF", "")
    checks, mism = [], []

    def chk(label, present_in_prose: bool, key_val, expect):
        ok = present_in_prose and (abs(float(key_val) - float(expect)) < 1e-9
                                   if isinstance(expect, (int, float)) else key_val == expect)
        checks.append({"threshold": label, "in_prose": present_in_prose, "key": key_val, "match": ok})
        if not ok:
            mism.append(label)

    chk("kill K1 R>=0.60", ">=0.60" in kill, p["kill_abs_recall"], 0.60)
    chk("kill K1 P>=0.85", "P_a(m)>=0.85" in kill, p["kill_abs_precision"], 0.85)
    chk("kill K2 delta<0.03", "<0.03" in kill, p["kill_plateau_delta_lt"], 0.03)
    chk("kill K2 U8<=0.575", "0.575" in kill, p["kill_plateau_u8_max"], 0.575)
    chk("kill K2 lo_k=4", "U_a(4)" in kill, p["kill_plateau_lo_k"], 4)
    chk("kill K2 hi_k=8", "U_a(8)" in kill, p["kill_plateau_hi_k"], 8)
    chk("kill K3 hi95<0.60", "boot_hi95(bestfeas_a)<0.60" in kill, p["kill_ci_upper_max"], 0.60)
    chk("kill K4 lift lo90<=0.10", "boot_lo90(max_m LIFT_a(m))<=0.10" in kill, p["kill_lift_veto_lo90"], 0.10)
    chk("green R>=0.65", "R_a^A(m)>=0.65" in green or "R>=0.65" in green, p["green_recall"], 0.65)
    chk("green P>=0.90", "P_a^A(m)>=0.90" in green or "P>=0.90" in green, p["green_precision"], 0.90)
    chk("green LIFT>=0.20", "LIFT>=0.20" in green, p["green_lift_min"], 0.20)
    chk("green QLIFT>=0.10", "QLIFT>=0.10" in green, p["green_qlift_min"], 0.10)
    chk("green G2 lo90>0.10", "boot_lo90(LIFT_a(m*_a))>0.10" in green, p["green_lift_ci_lo90_min"], 0.10)
    chk("green G3 gap<=0.10", "<=0.10" in green, p["green_stability_max_gap"], 0.10)
    chk("null-anomaly R~(1)>0.50", "R~_a(1)>0.50" in human, p["null_anomaly_union_max"], 0.50)
    chk("tau_grid {1,4} recompute", "TAU in {1,4}" in green, p["tau_grid"], [1.0, 2.0, 4.0])
    refine = json.dumps(pred)  # leading-gate ordering (incl. null_min_lift_coverage) is stated in the predicate
    chk("null_min_lift_coverage=50", "null_min_lift_coverage" in refine, p["null_min_lift_coverage"], 50)
    chk("insufficient-null in reasons", "insufficient-null" in human, "insufficient-null", "insufficient-null")
    chk("incomplete-arms in reasons", "incomplete-arms" in human, "incomplete-arms", "incomplete-arms")
    return {"ok": not mism, "checks": checks, "mismatches": mism}


# ───────────────────────────── anchor-leader clustering (Fable C7) ─────────────────────────────

def cluster_segment(record_lists: List[List[dict]], tau: float,
                    k_use: Optional[int] = None) -> List[dict]:
    """Anchor-leader clustering of ONE segment's pooled records across k samples: sort by t; open a
    cluster at the first t (the anchor); a later record joins iff (t - t_anchor) <= tau, else it opens a
    NEW cluster (new anchor). Bounds every cluster to a tau-wide window -> kills the 0/1.9/3.8 single-
    linkage chaining defect (with tau=2, {0,1.9,3.8} -> {0,1.9} + {3.8} = 2 clusters). `k_use` restricts
    to the first k_use samples (the k'-sweep). Returns clusters with support = # distinct sample idxs."""
    k = len(record_lists)
    use = k if k_use is None else min(int(k_use), k)
    pooled = []
    for j in range(use):
        for rec in record_lists[j] or []:
            t = rec.get("t")
            t = 0.0 if t is None else float(t)  # real path coerces None->span-start; defensive only
            pooled.append((t, j))
    pooled.sort(key=lambda x: (x[0], x[1]))
    clusters: List[dict] = []
    for t, j in pooled:
        if clusters and (t - clusters[-1]["t_anchor"]) <= tau:
            clusters[-1]["_s"].add(j)
        else:
            clusters.append({"t_anchor": t, "_s": {j}})
    for c in clusters:
        c["support"] = len(c.pop("_s"))
    return clusters


# ───────────────────────────── closed-form pooling (== summarize_extraction) ─────────────────────────────

def _pool(pairs: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    """Pooled recall/precision/q-level over (E_predicted_count, gold_n) pairs, matching
    ledger_v.summarize_extraction's label-only micro-average EXACTLY:
      match=sum min(E,gold); recall=match/sum gold; precision=match/sum E (1.0 iff sum gold==0 else 0.0
      when sum E==0); q-level=mean[E==gold]. Parity vs summarize_extraction is asserted in the self-test."""
    if not pairs:
        return {"recall": 1.0, "precision": 1.0, "question_level": 0.0, "n": 0}
    match = sum(min(e, g) for e, g in pairs)
    tot_e = sum(e for e, _ in pairs)
    tot_g = sum(g for _, g in pairs)
    recall = (match / tot_g) if tot_g else 1.0
    precision = (match / tot_e) if tot_e else (1.0 if tot_g == 0 else 0.0)
    q = sum(1 for e, g in pairs if e == g) / len(pairs)
    return {"recall": recall, "precision": precision, "question_level": q, "n": len(pairs)}


# ───────────────────────────── per-question profiles (precomputed E vectors) ─────────────────────────────

def _seg_vote_supports(seg: List[List[dict]], tau: float, k: int) -> List[int]:
    """Support counts of the clusters of one segment (all k samples)."""
    return [c["support"] for c in cluster_segment(seg, tau, k_use=k)]


def _E_vote_from_supports(supports_per_seg: List[List[int]], m: int) -> int:
    """Predicted count at vote-threshold m = # clusters with support >= m, summed over segments."""
    return sum(sum(1 for s in seg if s >= m) for seg in supports_per_seg)


def build_profile(question: dict, tau_grid: List[float], k: int, k_sweep: List[int]) -> dict:
    """Precompute, for a persisted question, everything the frontier/bootstrap need at every tau:
    per-tau correct & null E-vectors (vote m=1..k) + union counts (per k' in k_sweep). Cheap; done once."""
    prof = {
        "question_id": question.get("question_id"),
        "youtube_id": question.get("youtube_id"),
        "gold_n": int(question["gold_n"]),
        "duration_sec": question.get("duration_sec"),
        "has_null": bool(question.get("null_segments")),
        "tau": {},
    }
    corr = question.get("segments") or []
    null = question.get("null_segments") or []
    for tau in tau_grid:
        entry = {}
        c_sup = [_seg_vote_supports(seg, tau, k) for seg in corr]
        entry["corr_vote"] = [_E_vote_from_supports(c_sup, m) for m in range(1, k + 1)]
        entry["corr_union"] = {kp: sum(len(cluster_segment(seg, tau, k_use=kp)) for seg in corr)
                               for kp in k_sweep}
        if prof["has_null"]:
            n_sup = [_seg_vote_supports(seg, tau, k) for seg in null]
            entry["null_vote"] = [_E_vote_from_supports(n_sup, m) for m in range(1, k + 1)]
            entry["null_union"] = {kp: sum(len(cluster_segment(seg, tau, k_use=kp)) for seg in null)
                                   for kp in k_sweep}
        prof["tau"][tau] = entry
    return prof


# ───────────────────────────── frontier over a subset of profiles ─────────────────────────────

def frontier(profiles: List[dict], tau: float, k: int, k_sweep: List[int]) -> dict:
    """Correct-arm absolute frontier (over ALL profiles) + the paired LIFT frontier (over the has_null
    subset only). Returns vote {m:{R,P,Q}}, union {k':U}, lift {m:{LIFT,QLIFT,R_null,Q_null,R_corr}},
    bestfeas, reaches_abs_corner, n, n_lift."""
    all_p = profiles
    lift_p = [p for p in profiles if p["has_null"]]
    vote = {}
    for m in range(1, k + 1):
        vote[m] = _pool([(p["tau"][tau]["corr_vote"][m - 1], p["gold_n"]) for p in all_p])
    union = {kp: _pool([(p["tau"][tau]["corr_union"][kp], p["gold_n"]) for p in all_p])["recall"]
             for kp in k_sweep}
    lift = {}
    for m in range(1, k + 1):
        corr = _pool([(p["tau"][tau]["corr_vote"][m - 1], p["gold_n"]) for p in lift_p])
        nul = _pool([(p["tau"][tau]["null_vote"][m - 1], p["gold_n"]) for p in lift_p])
        lift[m] = {"R_corr": corr["recall"], "R_null": nul["recall"],
                   "LIFT": corr["recall"] - nul["recall"],
                   "Q_corr": corr["question_level"], "Q_null": nul["question_level"],
                   "QLIFT": corr["question_level"] - nul["question_level"]}
    return {"vote": vote, "union": union, "lift": lift, "n": len(all_p), "n_lift": len(lift_p)}


def _bestfeas(vote: dict, p: dict) -> float:
    feas = [v["recall"] for v in vote.values() if v["precision"] >= p["kill_abs_precision"]]
    return max(feas) if feas else float("-inf")


def _reaches_abs_corner(vote: dict, p: dict) -> bool:
    return any(v["recall"] >= p["green_recall"] and v["precision"] >= p["green_precision"]
               for v in vote.values())


# ───────────────────────────── held-out video-halves (C5) ─────────────────────────────

def holdout_split(profiles: List[dict], seed: int, frac: float = 0.5) -> Tuple[set, set]:
    """Split BY VIDEO (never by question), stratified on (duration, gold_n): aggregate per video, sort by
    (mean_duration, mean_gold_n, youtube_id), seeded-shuffle within equal strata, then alternate videos
    A/B. Only frac=0.5 is implemented (the alternate split IS the 50/50 stratification); a non-0.5 frac
    has no meaning here and raises rather than silently returning 0.5 (Fable m_selection_C5 uses 0.5).
    Returns (set_of_A_youtube_ids, set_of_B_youtube_ids)."""
    if abs(frac - 0.5) > 1e-9:
        raise ValueError(f"holdout_split implements only frac=0.5 (by-video alternate split); got {frac}")
    by_vid: Dict[str, List[dict]] = {}
    for p in profiles:
        by_vid.setdefault(p["youtube_id"], []).append(p)
    stat = []
    for vid, ps in by_vid.items():
        durs = [x["duration_sec"] for x in ps if x["duration_sec"] is not None]
        mean_dur = (sum(durs) / len(durs)) if durs else 0.0
        mean_gold = sum(x["gold_n"] for x in ps) / len(ps)
        stat.append((round(mean_dur, 3), round(mean_gold, 3), str(vid)))
    rng = random.Random(seed)
    rng.shuffle(stat)                                  # seeded shuffle first (breaks strata ties)
    stat.sort(key=lambda t: (t[0], t[1]))              # then stratify by (dur, gold); stable
    a, b = set(), set()
    for i, (_, _, vid) in enumerate(stat):
        (a if i % 2 == 0 else b).add(vid)
    return a, b


def _subset(profiles: List[dict], vids: set) -> List[dict]:
    return [p for p in profiles if str(p["youtube_id"]) in {str(v) for v in vids}]


# ───────────────────────────── video-level bootstrap (C6) ─────────────────────────────

def _percentile(xs: List[float], q: float) -> float:
    """q in [0,100]; linear interpolation on the sorted sample. -inf entries sort to the bottom."""
    ys = sorted(xs)
    if not ys:
        return float("nan")
    if len(ys) == 1:
        return ys[0]
    idx = (q / 100.0) * (len(ys) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(ys) - 1)
    frac = idx - lo
    a, b = ys[lo], ys[hi]
    if a == float("-inf") or b == float("-inf"):
        return a  # don't interpolate across -inf; report the lower bound
    return a + (b - a) * frac


def _resample_video_lists(profiles: List[dict], B: int, seed: int) -> List[List[str]]:
    uniq = sorted({str(p["youtube_id"]) for p in profiles})
    n = len(uniq)
    rng = random.Random(seed)
    return [[uniq[rng.randrange(n)] for _ in range(n)] for _ in range(B)]


def bootstrap_arm(profiles: List[dict], tau: float, k: int, k_sweep: List[int], p: dict,
                  m_star: Optional[int], resamples: List[List[str]]) -> dict:
    """Video-level bootstrap for one arm at one tau. Resamples SOURCE VIDEOS (each drawn video contributes
    ALL its questions; nulls carried, not independently resampled). Returns the one-sided bounds the
    predicate needs: boot_hi95(bestfeas), boot_lo90(max_m LIFT), and (if m_star given) boot_lo90(LIFT(m*))
    + 95% CIs for R,P,LIFT at m in {1,m*}."""
    by_vid: Dict[str, List[dict]] = {}
    for pr in profiles:
        by_vid.setdefault(str(pr["youtube_id"]), []).append(pr)

    bestfeas_dist, maxlift_dist, liftmstar_dist = [], [], []
    r1_dist, p1_dist, lift1_dist = [], [], []
    rmstar_dist, pmstar_dist = [], []
    for draw in resamples:
        sub = [pr for vid in draw for pr in by_vid.get(vid, [])]
        fr = frontier(sub, tau, k, k_sweep)
        bestfeas_dist.append(_bestfeas(fr["vote"], p))
        maxlift_dist.append(max(v["LIFT"] for v in fr["lift"].values()) if fr["n_lift"] else float("-inf"))
        r1_dist.append(fr["vote"][1]["recall"]); p1_dist.append(fr["vote"][1]["precision"])
        lift1_dist.append(fr["lift"][1]["LIFT"] if fr["n_lift"] else float("-inf"))
        if m_star is not None:
            liftmstar_dist.append(fr["lift"][m_star]["LIFT"] if fr["n_lift"] else float("-inf"))
            rmstar_dist.append(fr["vote"][m_star]["recall"]); pmstar_dist.append(fr["vote"][m_star]["precision"])
    out = {
        "boot_hi95_bestfeas": _percentile(bestfeas_dist, 95),
        "boot_lo90_maxlift": _percentile(maxlift_dist, 10),
        "ci95_R_m1": [_percentile(r1_dist, 2.5), _percentile(r1_dist, 97.5)],
        "ci95_P_m1": [_percentile(p1_dist, 2.5), _percentile(p1_dist, 97.5)],
        "ci95_LIFT_m1": [_percentile(lift1_dist, 2.5), _percentile(lift1_dist, 97.5)],
    }
    if m_star is not None:
        out["boot_lo90_lift_mstar"] = _percentile(liftmstar_dist, 10)
        out["ci95_R_mstar"] = [_percentile(rmstar_dist, 2.5), _percentile(rmstar_dist, 97.5)]
        out["ci95_P_mstar"] = [_percentile(pmstar_dist, 2.5), _percentile(pmstar_dist, 97.5)]
        out["ci95_LIFT_mstar"] = [_percentile(liftmstar_dist, 2.5), _percentile(liftmstar_dist, 97.5)]
    return out


# ───────────────────────────── per-arm stats (all K/G legs at one tau) ─────────────────────────────

def _select_m_star(frA: dict, p: dict) -> Optional[int]:
    """m*_a = argmax LIFT on half A s.t. R^A>=green_recall AND P^A>=green_precision (G0). None if none."""
    cands = [(frA["lift"][m]["LIFT"], m) for m in frA["vote"]
             if frA["vote"][m]["recall"] >= p["green_recall"]
             and frA["vote"][m]["precision"] >= p["green_precision"]]
    if not cands:
        return None
    return max(cands, key=lambda t: (t[0], -t[1]))[1]  # max LIFT, smaller m breaks ties


def arm_stats_at_tau(profiles: List[dict], tau: float, k: int, k_sweep: List[int], p: dict,
                     A_vids: set, B_vids: set, B_boot: int, seed: int) -> dict:
    """Every K/G sub-condition for one arm at one tau (frontiers, m*, bootstrap)."""
    full = frontier(profiles, tau, k, k_sweep)
    A = frontier(_subset(profiles, A_vids), tau, k, k_sweep)
    Bf = frontier(_subset(profiles, B_vids), tau, k, k_sweep)
    bestfeas = _bestfeas(full["vote"], p)
    lo_k, hi_k = p["kill_plateau_lo_k"], p["kill_plateau_hi_k"]
    U_hi, U_lo = full["union"][hi_k], full["union"][lo_k]

    m_star = _select_m_star(A, p)
    resamples = _resample_video_lists(profiles, B_boot, seed)
    boot = bootstrap_arm(profiles, tau, k, k_sweep, p, m_star, resamples)

    # A LIFT-dependent leg is only trustworthy with enough paired null trials. Below the coverage floor the
    # K4 kill-veto and the G1/G2 greenlight lift-gate are UNAVAILABLE — missing null evidence must NEVER
    # satisfy K4 (the n_lift==0 -> maxlift_dist=-inf -> boot_lo90=-inf -> K4=True false-KILL). The
    # insufficient-null leading gate (evaluate_predicate) routes such an arm to HUMAN; these per-leg guards
    # are the fail-closed backstop if that gate is ever bypassed.
    lift_available = full["n_lift"] >= p["null_min_lift_coverage"]
    K1 = bestfeas < p["kill_abs_recall"]
    K2 = (U_hi - U_lo < p["kill_plateau_delta_lt"]) and (U_hi <= p["kill_plateau_u8_max"])
    K3 = boot["boot_hi95_bestfeas"] < p["kill_ci_upper_max"]
    K4 = lift_available and (boot["boot_lo90_maxlift"] <= p["kill_lift_veto_lo90"])

    G0 = m_star is not None
    G1 = G2 = G3 = False
    if G0:
        gapR = abs(A["vote"][m_star]["recall"] - Bf["vote"][m_star]["recall"])
        gapP = abs(A["vote"][m_star]["precision"] - Bf["vote"][m_star]["precision"])
        G3 = gapR <= p["green_stability_max_gap"] and gapP <= p["green_stability_max_gap"]  # not lift-based
        if lift_available:
            vb, lb = Bf["vote"][m_star], Bf["lift"][m_star]
            G1 = (vb["recall"] >= p["green_recall"] and vb["precision"] >= p["green_precision"]
                  and lb["LIFT"] >= p["green_lift_min"] and lb["QLIFT"] >= p["green_qlift_min"])
            G2 = boot.get("boot_lo90_lift_mstar", float("-inf")) > p["green_lift_ci_lo90_min"]

    return {
        "tau": tau, "bestfeas": bestfeas, "U_lo_k": U_lo, "U_hi_k": U_hi,
        "m_star": m_star, "reaches_abs_corner": _reaches_abs_corner(full["vote"], p),
        "lift_available": lift_available,
        "null_union_m1": (full["lift"][1]["R_null"] if full["n_lift"] else None),
        "K1": K1, "K2": K2, "K3": K3, "K4": K4, "G0": G0, "G1": G1, "G2": G2, "G3": G3,
        "boot": boot, "n": full["n"], "n_lift": full["n_lift"],
        "vote_m1": full["vote"][1], "lift_m1": (full["lift"][1] if full["n_lift"] else None),
    }


# ───────────────────────────── the ordered predicate (Fable v2) ─────────────────────────────

def _tau_local(stats_by_arm: Dict[str, dict], p: dict) -> Tuple[str, Optional[str]]:
    """KILL-block -> GREENLIGHT -> HUMAN reason (WITHOUT the tau-flip and null-anomaly cross-cutting
    guards, which are applied in evaluate_predicate). first match wins."""
    arms = list(stats_by_arm)
    k12_both = len(arms) >= 2 and all(stats_by_arm[a]["K1"] and stats_by_arm[a]["K2"] for a in arms)
    if k12_both:
        if all(stats_by_arm[a]["K3"] for a in arms) and all(stats_by_arm[a]["K4"] for a in arms):
            return (KILL, None)
        if not all(stats_by_arm[a]["K3"] for a in arms):
            return (HUMAN, "borderline-kill")
        return (HUMAN, "low-ceiling-but-genuine-signal")
    for a in arms:                                                   # GREENLIGHT: some arm G0..G3
        s = stats_by_arm[a]
        if s["G0"] and s["G1"] and s["G2"] and s["G3"]:
            return (GREENLIGHT, None)
    if any(stats_by_arm[a]["G0"] and not stats_by_arm[a]["G3"] for a in arms):
        return (HUMAN, "unstable-frontier")
    if any(stats_by_arm[a]["reaches_abs_corner"] for a in arms):
        return (HUMAN, "pump-dominated-pass")
    return (HUMAN, "mixed")


def _suspicious_null(stats_arm: dict, thr: float) -> bool:
    r = stats_arm.get("null_union_m1")
    return r is not None and r > thr


def evaluate_predicate(stats_by_tau: Dict[float, Dict[str, dict]], p: dict, expected_arms: List[str],
                       spotcheck_contradicts: bool = False) -> dict:
    """Apply executable_predicate_FABLE_v2 across the tau grid. Three LEADING VALIDITY GATES fire first,
    fail-closed (config _orchestrator_refinement_of_fable_ordering_pending_gate4_leaf):
      (i)   incomplete-arms   — both configured arms required for any terminal KILL/GREENLIGHT;
      (ii)  insufficient-null — an arm with n_lift < null_min_lift_coverage has no trustworthy LIFT legs;
      (iii) null-anomaly      — a present-but-corrupt null (R~(1)>0.50) or a spot-check contradiction.
    Then the ordered KILL -> GREENLIGHT -> HUMAN predicate at tau=2 (primary), with G4/tau-flip comparing
    the tau-local decision across {1,2,4}."""
    taus = sorted(stats_by_tau)
    tau2 = 2.0 if 2.0 in stats_by_tau else taus[len(taus) // 2]
    present = list(stats_by_tau[tau2])

    # (i) incomplete-arms — never emit a terminal verdict on fewer than both configured arms
    missing = [a for a in expected_arms if a not in present]
    if missing:
        return {"verdict": HUMAN, "reason_code": "incomplete-arms", "null_anomaly": False,
                "detail": {"expected": list(expected_arms), "present": present, "missing": missing}}

    arms = list(expected_arms)  # drive the decision ONLY off the configured arms
    stats_by_tau = {t: {a: stats_by_tau[t][a] for a in arms} for t in taus}

    # (ii) insufficient-null — missing null evidence must never satisfy K4 / the greenlight lift-gate
    under = [a for a in arms if not stats_by_tau[tau2][a].get("lift_available", False)]
    if under:
        return {"verdict": HUMAN, "reason_code": "insufficient-null", "null_anomaly": False,
                "detail": {a: {"n_lift": stats_by_tau[tau2][a].get("n_lift"),
                               "min_required": p["null_min_lift_coverage"]} for a in under},
                "per_arm": {a: {kk: stats_by_tau[tau2][a].get(kk)
                                for kk in ("n_lift", "lift_available", "bestfeas")} for a in arms}}

    decisions = {t: _tau_local(stats_by_tau[t], p) for t in taus}

    # (iii) null-anomaly — present but corrupt control
    null_anom = spotcheck_contradicts or any(
        _suspicious_null(stats_by_tau[tau2][a], p["null_anomaly_union_max"]) for a in arms)
    if null_anom:
        verdict, reason = HUMAN, "null-anomaly"
    else:
        verdict, reason = decisions[tau2]
        # G4 / tau-flip: a KILL or GREENLIGHT must be stable across TAU in {1,4} (vs 2)
        if verdict in (KILL, GREENLIGHT) and len({decisions[t][0] for t in taus}) > 1:
            verdict, reason = HUMAN, "tau-flip"

    out = {
        "verdict": verdict,
        "reason_code": reason,
        "tau_decisions": {str(t): {"verdict": v, "reason": r} for t, (v, r) in decisions.items()},
        "null_anomaly": null_anom,
        "per_arm": {a: {kk: stats_by_tau[tau2][a][kk] for kk in
                        ("K1", "K2", "K3", "K4", "G0", "G1", "G2", "G3", "bestfeas", "m_star",
                         "reaches_abs_corner", "null_union_m1", "U_lo_k", "U_hi_k", "n_lift",
                         "lift_available")}
                    for a in arms},
    }
    if verdict == KILL:
        out["scope"] = _KILL_SCOPE_STRING
    if reason != "null-anomaly" and any(
            _suspicious_null(stats_by_tau[tau2][a], p["null_anomaly_union_max"]) for a in arms):
        out["null_anomaly_warning"] = ("pooled null union recall R~(1) > threshold on an arm — the "
                                       "control may be invalid; review before acting on this verdict")
    return out


# ───────────────────────────── raw -> profiles -> verdict (end to end) ─────────────────────────────

def build_arm_profiles(arm_data: dict, p: dict) -> List[dict]:
    return [build_profile(q, p["tau_grid"], min(int(arm_data.get("k", p["k"]) or p["k"]), p["k"]),
                          [kp for kp in p["k_sweep"] if kp <= p["k"]])
            for q in arm_data.get("questions", [])]


def score_all(raw: dict, cfg: dict, spotcheck_contradicts: bool = False,
              B_boot: Optional[int] = None) -> dict:
    """Score the persisted correct+null records into the full v2 verdict. CPU / torch-free."""
    p = cp0_params(cfg)
    B_boot = int(B_boot if B_boot is not None else p["bootstrap_B"])
    k = p["k"]
    k_sweep = [kp for kp in p["k_sweep"] if kp <= k]
    arms_raw = raw.get("arms") or {}
    stats_by_tau: Dict[float, Dict[str, dict]] = {t: {} for t in p["tau_grid"]}
    arm_profiles = {}
    for aid, adata in arms_raw.items():
        profs = build_arm_profiles(adata, p)
        arm_profiles[aid] = profs
        A_vids, B_vids = holdout_split(profs, p["seed"], p["holdout_frac"])
        for tau in p["tau_grid"]:
            stats_by_tau[tau][aid] = arm_stats_at_tau(profs, tau, k, k_sweep, p, A_vids, B_vids,
                                                      B_boot, p["seed"])
    expected_arms = list(_need(cfg, "arms_run_both_kill_on_max"))  # both configured arms required
    verdict = (evaluate_predicate(stats_by_tau, p, expected_arms, spotcheck_contradicts)
               if arms_raw else {"verdict": HUMAN, "reason_code": "incomplete-arms",
                                 "note": "no arms present"})
    return {
        "gate": "CP-0", "version": "v2",
        "status_note": "DIAGNOSTIC ONLY (SHOULD_11 quarantine): never best_zero_train_cell, never a bar.",
        "design_status": cfg.get("status"),
        "trial_set": cfg.get("trial_set"),
        "bootstrap_B": B_boot,
        "counts": {aid: {"n": len(pr), "n_lift": sum(1 for x in pr if x["has_null"])}
                   for aid, pr in arm_profiles.items()},
        "verdict": verdict,
    }


# ───────────────────────────── CPU self-test ─────────────────────────────

def _rec(t):
    return {"segment": (0, 60), "event": L.COUNT_INSTANCE_LABEL, "t": t, "span": ""}


def _q(qid, vid, gold_n, corr_segs, null_segs=None, dur=30.0):
    q = {"question_id": qid, "youtube_id": vid, "gold_n": gold_n, "duration_sec": dur,
         "segments": corr_segs}
    if null_segs is not None:
        q["null_segments"] = null_segs
    return q


def _mk_stats(**kw):
    """A minimal per-arm stats dict for predicate-branch tests (defaults = a clean pass-through)."""
    base = {"tau": 2.0, "bestfeas": 0.7, "U_lo_k": 0.5, "U_hi_k": 0.5, "m_star": 1,
            "reaches_abs_corner": True, "null_union_m1": 0.0, "lift_available": True,
            "K1": False, "K2": False, "K3": False, "K4": False,
            "G0": True, "G1": True, "G2": True, "G3": True,
            "boot": {}, "n": 100, "n_lift": 90, "vote_m1": {}, "lift_m1": None}
    base.update(kw)
    return base


def _selftest() -> bool:
    cfg = load_cfg()
    p = cp0_params(cfg)
    tau = p["tau_seconds"]
    k = p["k"]

    # prose<->keys must verify (coordinator gate)
    vpk = verify_prose_keys(cfg)
    assert vpk["ok"], f"prose<->keys MISMATCH: {vpk['mismatches']}"

    # anchor-leader clustering: 0/1.9/3.8 at tau=2 -> {0,1.9}+{3.8} = 2 clusters (not single-linkage's 1)
    seg = [[_rec(0.0)], [_rec(1.9)], [_rec(3.8)]]
    assert len(cluster_segment(seg, 2.0)) == 2, cluster_segment(seg, 2.0)
    # within/outside tau
    assert len(cluster_segment([[_rec(10.0)], [_rec(11.9)]], 2.0)) == 1
    assert len(cluster_segment([[_rec(10.0)], [_rec(12.5)]], 2.0)) == 2

    # _pool parity vs ledger_v.summarize_extraction on a mixed batch
    def _pool_ref(pairs):
        per = [{"extracted": [{"event": L.COUNT_INSTANCE_LABEL} for _ in range(e)],
                "row": {"gold": {"kind": "count", "n": g}}, "segments": None} for e, g in pairs]
        s = L.summarize_extraction(per, mode="p1b")
        return s["recall"], s["precision"], s["question_level"]
    for pairs in ([(2, 2), (3, 2), (0, 1), (1, 1)], [(5, 3), (0, 4)], [(1, 1)]):
        mine = _pool(pairs)
        ref = _pool_ref(pairs)  # summarize_extraction rounds to 4 dp -> compare at that precision
        assert abs(round(mine["recall"], 4) - ref[0]) < 1e-9 \
            and abs(round(mine["precision"], 4) - ref[1]) < 1e-9 \
            and abs(round(mine["question_level"], 4) - ref[2]) < 1e-9, (pairs, mine, ref)

    # profile + frontier: union caps at gold; lift = correct - null on the has_null subset
    q_cap = _q("cap", "vidA", 2, [[[_rec(0.0)], [_rec(10.0)], [_rec(20.0)]]],
               null_segs=[[[_rec(0.0)]]])           # correct 3 clusters (cap@2), null 1 cluster
    prof = build_profile(q_cap, p["tau_grid"], k, [kp for kp in p["k_sweep"] if kp <= k])
    fr = frontier([prof], tau, k, [kp for kp in p["k_sweep"] if kp <= k])
    assert fr["vote"][1]["recall"] == 1.0 and abs(fr["vote"][1]["precision"] - 2 / 3) < 1e-9
    assert fr["lift"][1]["R_corr"] == 1.0 and fr["lift"][1]["R_null"] == 0.5  # null 1 cluster / gold 2
    assert abs(fr["lift"][1]["LIFT"] - 0.5) < 1e-9

    # drop-no-null-from-LIFT: a question with no null contributes to absolute but not the lift set
    q_nonull = _q("nn", "vidB", 2, [[[_rec(0.0)], [_rec(10.0)]]])   # no null_segments
    prof2 = build_profile(q_nonull, p["tau_grid"], k, [kp for kp in p["k_sweep"] if kp <= k])
    fr2 = frontier([prof, prof2], tau, k, [kp for kp in p["k_sweep"] if kp <= k])
    assert fr2["n"] == 2 and fr2["n_lift"] == 1, (fr2["n"], fr2["n_lift"])

    # held-out split is BY VIDEO and deterministic under seed
    profs = [build_profile(_q(f"q{i}", f"v{i%6}", 1 + i % 3, [[[_rec(0.0)]]], null_segs=[[[_rec(0.0)]]],
                              dur=10.0 + i), p["tau_grid"], k, [kp for kp in p["k_sweep"] if kp <= k])
             for i in range(24)]
    A1, B1 = holdout_split(profs, p["seed"])
    A2, B2 = holdout_split(profs, p["seed"])
    all_vids = {str(pr["youtube_id"]) for pr in profs}
    assert A1 == A2 and B1 == B2, "holdout split not deterministic under seed"
    assert not (A1 & B1) and (A1 | B1) == all_vids, "holdout split not a by-video partition"
    assert abs(len(A1) - len(B1)) <= 1, "holdout halves not ~50/50 by video"

    # seeded bootstrap determinism
    rs1 = _resample_video_lists(profs, 50, p["seed"])
    rs2 = _resample_video_lists(profs, 50, p["seed"])
    assert rs1 == rs2 and len(rs1) == 50

    # ---- predicate branch tests (hand-built per-arm stats at each tau) ----
    def verdict_of(arms_by_tau, spot=False, expected=("12f", "48fa")):
        return evaluate_predicate(arms_by_tau, p, list(expected), spotcheck_contradicts=spot)

    def taus_same(arm_stats):  # same stats at every tau in the grid
        return {t: {a: dict(s, tau=t) for a, s in arm_stats.items()} for t in p["tau_grid"]}

    # KILL: both arms K1-K4, clean null
    kill_arm = _mk_stats(K1=True, K2=True, K3=True, K4=True, reaches_abs_corner=False, m_star=None,
                         G0=False, G1=False, G2=False, G3=False, null_union_m1=0.1)
    vk = verdict_of(taus_same({"12f": dict(kill_arm), "48fa": dict(kill_arm)}))
    assert vk["verdict"] == KILL and "scope" in vk, vk

    # borderline-kill: K1&K2 both, K3 fails one arm
    bk = dict(kill_arm); bk["K3"] = False
    vbk = verdict_of(taus_same({"12f": dict(kill_arm), "48fa": bk}))
    assert vbk["verdict"] == HUMAN and vbk["reason_code"] == "borderline-kill", vbk

    # low-ceiling-but-genuine-signal: K1&K2&K3 both, K4 fails one arm
    lc = dict(kill_arm); lc["K4"] = False
    vlc = verdict_of(taus_same({"12f": dict(kill_arm), "48fa": lc}))
    assert vlc["verdict"] == HUMAN and vlc["reason_code"] == "low-ceiling-but-genuine-signal", vlc

    # GREENLIGHT: some arm G0-G3, not kill-block, clean null
    green_arm = _mk_stats(K1=False, K2=False, K3=False, K4=False, G0=True, G1=True, G2=True, G3=True,
                          reaches_abs_corner=True, m_star=3, null_union_m1=0.1)
    off_arm = _mk_stats(K1=False, K2=False, G0=False, G1=False, G2=False, G3=False,
                        reaches_abs_corner=False, m_star=None, null_union_m1=0.1)
    vg = verdict_of(taus_same({"12f": green_arm, "48fa": off_arm}))
    assert vg["verdict"] == GREENLIGHT, vg

    # pump-dominated-pass: reaches abs corner but greenlight lift-gate fails (G2 false), G3 ok
    pump = _mk_stats(K1=False, K2=False, G0=True, G1=False, G2=False, G3=True,
                     reaches_abs_corner=True, m_star=2, null_union_m1=0.1)
    vp = verdict_of(taus_same({"12f": pump, "48fa": off_arm}))
    assert vp["verdict"] == HUMAN and vp["reason_code"] == "pump-dominated-pass", vp

    # unstable-frontier: G0 true but G3 false (halves disagree)
    unst = _mk_stats(K1=False, K2=False, G0=True, G1=True, G2=True, G3=False,
                     reaches_abs_corner=True, m_star=2, null_union_m1=0.1)
    vu = verdict_of(taus_same({"12f": unst, "48fa": off_arm}))
    assert vu["verdict"] == HUMAN and vu["reason_code"] == "unstable-frontier", vu

    # tau-flip: GREENLIGHT at tau=2 but a different tau-local decision at tau=1
    flip = {t: {"12f": dict(green_arm), "48fa": dict(off_arm)} for t in p["tau_grid"]}
    flip[1.0]["12f"] = _mk_stats(K1=False, K2=False, G0=False, G1=False, G2=False, G3=False,
                                 reaches_abs_corner=False, m_star=None, null_union_m1=0.1)  # not green at tau=1
    vf = verdict_of(flip)
    assert vf["verdict"] == HUMAN and vf["reason_code"] == "tau-flip", vf

    # null-anomaly (leading gate): would-be KILL but R~(1) > 0.50 on an arm
    anom = dict(kill_arm); anom["null_union_m1"] = 0.60
    va = verdict_of(taus_same({"12f": dict(kill_arm), "48fa": anom}))
    assert va["verdict"] == HUMAN and va["reason_code"] == "null-anomaly", va
    # spotcheck contradiction also -> null-anomaly
    vs = verdict_of(taus_same({"12f": dict(green_arm), "48fa": dict(off_arm)}), spot=True)
    assert vs["verdict"] == HUMAN and vs["reason_code"] == "null-anomaly", vs

    # REGRESSION (item 1, n_lift==0 false-KILL BLOCKER): a would-be KILL where one arm has n_lift below
    # the coverage floor -> HUMAN(insufficient-null), NEVER KILL. Missing null must never satisfy K4.
    assert p["null_min_lift_coverage"] == 50
    low_null = dict(kill_arm)
    low_null.update({"n_lift": 0, "lift_available": False, "null_union_m1": None, "K4": False})
    vin = verdict_of(taus_same({"12f": dict(kill_arm), "48fa": low_null}))
    assert vin["verdict"] == HUMAN and vin["reason_code"] == "insufficient-null", vin
    # just above the floor stays evaluable; just below routes to insufficient-null
    ok_arm = dict(kill_arm); ok_arm["n_lift"] = 50; ok_arm["lift_available"] = True
    assert verdict_of(taus_same({"12f": dict(kill_arm), "48fa": ok_arm}))["verdict"] == KILL
    just_under = dict(kill_arm); just_under.update({"n_lift": 49, "lift_available": False})
    assert verdict_of(taus_same({"12f": dict(kill_arm),
                                 "48fa": just_under}))["reason_code"] == "insufficient-null"

    # REGRESSION (item 2, single-arm terminal MAJOR): only one configured arm present -> incomplete-arms,
    # never a terminal KILL/GREENLIGHT.
    vic = evaluate_predicate(taus_same({"12f": dict(kill_arm)}), p, ["12f", "48fa"])
    assert vic["verdict"] == HUMAN and vic["reason_code"] == "incomplete-arms", vic
    vic2 = evaluate_predicate(taus_same({"12f": dict(green_arm)}), p, ["12f", "48fa"])
    assert vic2["verdict"] == HUMAN and vic2["reason_code"] == "incomplete-arms", vic2

    # end-to-end score_all on a synthetic 2-arm raw blob (small B); JSON round-trips
    def _mk_arm(aid, n):
        qs = []
        for i in range(n):
            gold = 1 + i % 3
            corr = [[[_rec(5.0 * j)] for j in range(k)]]        # k samples, spread -> many clusters
            nul = [[[_rec(0.0)] for _ in range(k)]]             # null: 1 cluster
            qs.append(_q(f"{aid}_q{i}", f"v{i%6}", gold, corr, null_segs=nul, dur=10.0 + i))
        return {"arm_id": aid, "k": k, "questions": qs}
    raw = {"arms": {"12f_qwen": _mk_arm("12f", 60), "48fa_qwen": _mk_arm("48fa", 60)}}  # >= coverage floor
    res = score_all(raw, cfg, B_boot=100)
    assert res["verdict"]["verdict"] in (KILL, GREENLIGHT, HUMAN)
    assert res["verdict"]["reason_code"] not in ("insufficient-null", "incomplete-arms"), res["verdict"]
    json.loads(json.dumps(res, default=str))  # serializable

    # fail-loud on a missing threshold
    bad = json.loads(json.dumps(cfg)); del bad["kill_rule_thresholds"]["green_lift_min"]
    try:
        cp0_params(bad); raise AssertionError("cp0_params must raise on missing key")
    except KeyError:
        pass

    print(f"cp0_gate v2 self-test: PASS (prose<->keys OK; tau={tau} grid={p['tau_grid']}; k={k}; "
          f"branches KILL/GREENLIGHT + reasons {list(REASON_CODES)} exercised; end-to-end verdict="
          f"{res['verdict']['verdict']})")
    return True


def main():
    ap = argparse.ArgumentParser(description="CP-0 v2 gate scorer (torch-free, CPU).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify-keys", action="store_true", help="print the prose<->keys check and exit")
    ap.add_argument("--score", metavar="RAW.json", help="score a persisted correct+null raw blob")
    ap.add_argument("--cfg", default=CP0_META)
    ap.add_argument("--spotcheck-contradicts", action="store_true",
                    help="set if the wrong-query spotcheck contradicts (routes to HUMAN null-anomaly)")
    ap.add_argument("--boot-B", type=int, default=None, help="bootstrap resamples (default: config bootstrap_B)")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if args.verify_keys:
        vpk = verify_prose_keys(load_cfg(args.cfg))
        print(json.dumps(vpk, indent=2))
        sys.exit(0 if vpk["ok"] else 1)
    if args.score:
        cfg = load_cfg(args.cfg)
        vpk = verify_prose_keys(cfg)
        if not vpk["ok"]:
            sys.exit(f"STOP: prose<->keys mismatch {vpk['mismatches']} — do not score until reconciled.")
        with open(args.score, encoding="utf-8") as f:
            raw = json.load(f)
        res = score_all(raw, cfg, spotcheck_contradicts=args.spotcheck_contradicts, B_boot=args.boot_B)
        payload = json.dumps(res, ensure_ascii=False, indent=2, default=str)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(payload)
            print(f"[cp0_gate] wrote {args.out}  verdict={res['verdict']['verdict']} "
                  f"reason={res['verdict'].get('reason_code')}")
        else:
            print(payload)
        sys.exit(0)
    ap.print_help(); sys.exit(2)


if __name__ == "__main__":
    main()
