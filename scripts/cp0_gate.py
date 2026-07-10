#!/usr/bin/env python
"""CP-0 zero-train sampling-oracle KILL-GATE scorer (torch-free, CPU-only).

Scores the sample-k records persisted by the CP-0 runner (`scripts/cp0_run.py`) against the pre-
registered LABEL-ONLY kill rule in `research/countledger_cp0_gate_meta.json`. This is the offline
CPU half of CP-0: the GPU runner emits per-segment k-sample record lists; THIS module turns them
into the union/vote frontiers and the KILL_D1 / GREENLIGHT_TRAIN / HUMAN_FABLE_LEAF verdict.

WHY dedup distinct temporal instances first (the anti-pump): count matching in
`ledger_v.event_precision_recall` is a LABEL-ONLY multiset (every count instance carries the single
COUNT_INSTANCE_LABEL; the timestamp is NOT in the match key). So raw concatenation of k samples pumps
recall -> 1.0 by emission volume WITHOUT perceiving more events. CP-0 therefore clusters the pooled
records by timestamp (|Δt| <= TAU) into distinct instances BEFORE scoring, so the union is bounded by
temporal COVERAGE, not emission volume (config `union_and_vote_definition`).

POOLING PARITY: every pooled (recall, precision, q-level) number is produced by feeding a synthesized
`extracted` list of the right length into `ledger_v.summarize_extraction` — the SAME pooler bar (i)
uses — so CP-0 numbers pool exactly the way the frozen bar will. The scorer never re-implements the
pooling math (see `_score_pooled`).

ALL numeric thresholds (TAU, k, temperature/top_p/seed, kill-rule corners) are loaded FROM the config
at runtime — nothing is hardcoded, so freezing the config binds this code. A missing field fails loudly.

⚠️ STATUS / SCOPE (read `blocker_2026_07_10` in the config): the LABEL-ONLY design this module scores
is BLOCKED_PENDING_REDESIGN. A cross-family (GPT-5.6-Sol) review argues the timestamp-cluster union is
a timestamp-diversity pump, not a perception test, and wants (1) detections GROUNDED on gold-span
timestamps (one-to-one predicted<->gold match) instead of label-only, and (2) a paired WRONG-INPUT null
with the verdict gated on the correct-input LIFT over the null. Fable (R-7 author) adjudicates before any
freeze/run. This module is the faithful implementation of the CURRENT (label-only) spec, structured so
the redesign slots into two seams:
  * `_score_pooled`'s per-question count function `count_fn` is the label-only leg — a gold-timestamp
    matcher would replace the synthesized `extracted` list with a one-to-one predicted<->gold match.
  * `apply_kill_rule` reads a single arm-frontier dict — a wrong-input null is a SECOND frontier whose
    LIFT (correct - null) the rule would gate on. Neither is built here (unblessed + unspecified).

Torch-free: imports only `ledger_v` (+ its torch-free deps scc_core / loong_common / ecbench_data).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List, Optional

import ledger_v as L  # torch-free: reuse summarize_extraction, oracle_records, COUNT_INSTANCE_LABEL

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CP0_META = os.path.join(ROOT, "research", "countledger_cp0_gate_meta.json")

# Verdict labels (verbatim from the config kill_rule_PRE_REGISTERED keys).
KILL = "KILL_D1"
GREENLIGHT = "GREENLIGHT_TRAIN"
HUMAN = "HUMAN_FABLE_LEAF"

# The kill only ever licenses a claim about the two FROZEN Qwen extraction configs, never the whole D1
# direction (cross-family review point #5). Surfaced on every verdict so the artifact carries the caveat.
_SCOPE_CAVEAT = ("Any KILL is scoped to THESE frozen extraction configs (the two Qwen arms at their "
                 "frame/audio budgets), NOT to the D1 direction as a whole.")


# ───────────────────────────── config loading (fail loudly; never hardcode) ─────────────────────────────

def load_cfg(path: str = CP0_META) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _need(d: dict, *keys):
    """Navigate nested dict keys; raise a clear KeyError if any level is missing (fail loudly per guard)."""
    cur = d
    trail = []
    for k in keys:
        trail.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"CP-0 config missing required field: {'.'.join(str(t) for t in trail)}")
        cur = cur[k]
    return cur


def cp0_params(cfg: dict) -> dict:
    """Pull + validate every numeric CP-0 needs FROM the config. Fails loudly on any missing field."""
    s = _need(cfg, "sampling")
    kr = _need(cfg, "kill_rule_thresholds")
    p = {
        "k": _need(s, "num_return_sequences_k"),
        "k_sweep": list(_need(s, "k_sweep_reported")),
        "temperature": _need(s, "temperature"),
        "top_p": _need(s, "top_p"),
        "seed": _need(s, "seed"),
        "tau": _need(cfg, "union_and_vote_definition", "tau_seconds"),
        "kill_relaxed_recall": _need(kr, "kill_relaxed_recall"),
        "kill_relaxed_precision": _need(kr, "kill_relaxed_precision"),
        "kill_plateau_lo_k": _need(kr, "kill_plateau_lo_k"),
        "kill_plateau_hi_k": _need(kr, "kill_plateau_hi_k"),
        "kill_plateau_delta_lt": _need(kr, "kill_plateau_delta_lt"),
        "kill_plateau_recall_hi_k_max": _need(kr, "kill_plateau_recall_hi_k_max"),
        "greenlight_recall": _need(kr, "greenlight_recall"),
        "greenlight_precision": _need(kr, "greenlight_precision"),
    }
    # light type sanity — a stringified threshold would silently break comparisons
    for key in ("k", "kill_plateau_lo_k", "kill_plateau_hi_k"):
        p[key] = int(p[key])
    for key in ("tau", "temperature", "top_p", "kill_relaxed_recall", "kill_relaxed_precision",
                "kill_plateau_delta_lt", "kill_plateau_recall_hi_k_max", "greenlight_recall",
                "greenlight_precision"):
        p[key] = float(p[key])
    return p


# ───────────────────────────── distinct-instance clustering (the anti-pump core) ─────────────────────────────

def cluster_segment(record_lists: List[List[dict]], tau: float,
                    k_use: Optional[int] = None) -> List[dict]:
    """Cluster the pooled count records of ONE segment across its k samples into distinct temporal instances.

    `record_lists`: list of k lists (one per sample) of record dicts; each record has a `t` timestamp.
    `k_use`: use only samples [0, k_use) (None = all) — this is the k'-sweep restriction.

    Clustering is ANCHOR-BASED greedy: sort pooled records by t; the first opens a cluster with anchor =
    its t; each later record joins the current cluster iff (t - anchor) <= tau, else opens a new cluster.
    This bounds every cluster to a tau-wide window from its anchor, so all members of a cluster are
    pairwise within tau — the literal reading of "instances whose t are within TAU into one instance".
    (Deliberately NOT single-linkage chaining, which can absorb 0/1.9/3.8s into one 3.8s-wide cluster >
    tau — the failure mode the cross-family review flagged.)  KNOWN BOUNDARY ARTIFACT: with tau=2, times
    {0, 1.5, 2.5} yield clusters {0,1.5} and {2.5} even though 1.5 and 2.5 are only 1.0 apart — inherent
    to any one-pass anchored sweep; deterministic given the sort.

    Returns a list of clusters; each = {"t_anchor", "support" (# distinct sample idxs contributing),
    "n_records"}. `support` is computed over the samples actually used (< k_use).
    """
    k = len(record_lists)
    use = k if k_use is None else min(int(k_use), k)
    pooled = []  # (t, sample_idx) — insertion order preserved as the stable tiebreak
    for j in range(use):
        for rec in record_lists[j] or []:
            t = rec.get("t")
            # Real path coerces an unparseable timestamp to the segment start, so t is numeric in practice;
            # None is a defensive fallback that never fires on real runner output.
            t = 0.0 if t is None else float(t)
            pooled.append((t, j))
    pooled.sort(key=lambda x: (x[0], x[1]))  # stable: equal (t, sample) keep insertion order
    clusters: List[dict] = []
    for t, j in pooled:
        if clusters and (t - clusters[-1]["t_anchor"]) <= tau:
            c = clusters[-1]
            c["_samples"].add(j)
            c["n_records"] += 1
        else:
            clusters.append({"t_anchor": t, "_samples": {j}, "n_records": 1})
    for c in clusters:
        c["support"] = len(c.pop("_samples"))
    return clusters


# ───────────────────────────── per-question predicted-count functions ─────────────────────────────
# Each maps a question's segment records to an integer predicted count E. _score_pooled feeds E into the
# shared bar-(i) pooler. These are the LABEL-ONLY leg (the redesign seam noted in the module docstring).

def union_count(segments: List[List[List[dict]]], tau: float, k_prime: int) -> int:
    """#distinct clusters (support>=1) using the FIRST k' samples, summed over segments (= union_recall(k'))."""
    return sum(len(cluster_segment(seg, tau, k_use=k_prime)) for seg in segments)


def vote_count(segments: List[List[List[dict]]], tau: float, m: int, k: int) -> int:
    """#clusters with sample-support >= m (all k samples), summed over segments (= the vote-m frontier point)."""
    total = 0
    for seg in segments:
        total += sum(1 for c in cluster_segment(seg, tau, k_use=k) if c["support"] >= m)
    return total


def bar_metric_count(segments: List[List[List[dict]]], k: int) -> int:
    """Label-only bar-metric union: per segment take the MAX record-count over the k samples, sum over
    segments. Reported ONLY for comparability to how bar (i) scores; it is gameable-by-emission (a single
    verbose sample inflates it with no temporal dedup) and is flagged as such in the output."""
    total = 0
    for seg in segments:
        counts = [len(seg[j] or []) for j in range(min(k, len(seg)))]
        total += max(counts) if counts else 0
    return total


def _sample0_total(segments: List[List[List[dict]]]) -> int:
    """# records the FIRST sample (greedy proxy) emitted across all segments — the silence detector."""
    return sum(len(seg[0] or []) for seg in segments if seg)


# ───────────────────────────── pooled scoring via the frozen bar-(i) pooler ─────────────────────────────

def _synth_extracted(n: int) -> List[dict]:
    """n synthesized count records carrying COUNT_INSTANCE_LABEL. Under the label-only match this makes
    ledger_v pooling give precision=min(n,gold)/n, recall=min(n,gold)/gold, and q-level correct iff n==gold."""
    return [{"segment": None, "event": L.COUNT_INSTANCE_LABEL, "t": None, "span": ""} for _ in range(n)]


def _slim(summary: dict, tot_ext: int, tot_gold: int) -> dict:
    return {
        "recall": summary["recall"],
        "precision": summary["precision"],
        "question_level": summary["question_level"],
        "n_questions": summary["n_questions"],
        "ext": tot_ext,
        "gold": tot_gold,
        "ext_over_gold": round(tot_ext / tot_gold, 4) if tot_gold else 0.0,
    }


def _score_pooled(questions: List[dict], count_fn: Callable[[dict], int]) -> dict:
    """Pool (recall, precision, q-level, ext/gold) over `questions` EXACTLY like bar (i).

    `questions`: list of {"row": <minimal row with gold_n>, "segments": [ [k reclists] per segment ]}.
    `count_fn(q) -> int`: the predicted count E for that question (union / vote / bar-metric).

    Delegates the actual pooling to ledger_v.summarize_extraction via a synthesized extracted list of
    length E per question, so the micro-average matches the frozen bar's pooling. (This synthesized-list
    step is the LABEL-ONLY seam; a gold-timestamp-grounded redesign replaces it with a real match.)
    """
    per_q = []
    tot_ext = tot_gold = 0
    for q in questions:
        e = int(count_fn(q))
        tot_ext += e
        tot_gold += int(q["row"]["gold"]["n"])
        per_q.append({"extracted": _synth_extracted(e), "row": q["row"], "segments": None})
    summary = L.summarize_extraction(per_q, mode="p1b")
    return _slim(summary, tot_ext, tot_gold)


# ───────────────────────────── raw records -> scoring questions ─────────────────────────────

def questions_from_arm(arm_data: dict) -> List[dict]:
    """Turn a persisted arm blob (from cp0_run) into the `questions` list _score_pooled consumes.

    Only gold_n is load-bearing for label-only count scoring (oracle_records builds gold_n records of
    COUNT_INSTANCE_LABEL regardless of spans), so a minimal row {"gold": {"kind":"count","n":gold_n}} is
    reconstructed. `segments` is the per-segment list of k record-lists, carried through verbatim.
    """
    out = []
    for q in arm_data["questions"]:
        gold_n = int(q["gold_n"])
        out.append({
            "question_id": q.get("question_id"),
            "row": {"gold": {"kind": "count", "n": gold_n}},
            "segments": q["segments"],
            "n_gold_spans": q.get("n_gold_spans"),
        })
    return out


# ───────────────────────────── score one arm (frontiers + per-question detail) ─────────────────────────────

def score_arm(arm_data: dict, cfg: dict,
              greedy_silence_ids: Optional[set] = None) -> dict:
    """Score one Qwen arm into the union/vote/bar-metric/silence frontiers + per-question JSON.

    `greedy_silence_ids`: optional set of question_ids that the frozen greedy (do_sample=False) probe left
    silent. If given, the silence subset uses it; else it falls back to sample-0 silence (do_sample proxy).
    """
    p = cp0_params(cfg)
    tau = p["tau"]
    # Resolve the sampled k: prefer the persisted value; else infer it from the record-list structure
    # (every segment holds k sample-lists). Never exceed the config k.
    arm_k = arm_data.get("k")
    if arm_k is None:
        arm_k = max((len(seg) for q in arm_data["questions"] for seg in q["segments"]), default=p["k"]) or p["k"]
    k = min(int(arm_k), p["k"])
    k_sweep = [kp for kp in p["k_sweep"] if kp <= k]  # clamp the sweep to what was sampled
    qs = questions_from_arm(arm_data)

    union = {kp: _score_pooled(qs, lambda q, kp=kp: union_count(q["segments"], tau, kp)) for kp in k_sweep}
    vote = {m: _score_pooled(qs, lambda q, m=m: vote_count(q["segments"], tau, m, k)) for m in range(1, k + 1)}
    bar_metric = _score_pooled(qs, lambda q: bar_metric_count(q["segments"], k))

    # silence subset
    if greedy_silence_ids is not None:
        sil = [q for q in qs if str(q.get("question_id")) in {str(i) for i in greedy_silence_ids}]
        sil_basis = "greedy_silence_ids (frozen do_sample=False probe)"
    else:
        sil = [q for q in qs if _sample0_total(q["segments"]) == 0]
        sil_basis = "sample-0 silence (do_sample proxy; no greedy_silence_ids supplied)"
    sil_ids = [str(q.get("question_id")) for q in sil]
    silence = {
        "n": len(sil),
        "frac": round(len(sil) / len(qs), 4) if qs else 0.0,
        "basis": sil_basis,
        "question_ids": sil_ids,
        "union": ({kp: _score_pooled(sil, lambda q, kp=kp: union_count(q["segments"], tau, kp))
                   for kp in k_sweep} if sil else {}),
        "vote": ({m: _score_pooled(sil, lambda q, m=m: vote_count(q["segments"], tau, m, k))
                  for m in range(1, k + 1)} if sil else {}),
    }

    # per-question detail (config metrics_reported: question_id, gold_n, per-k cluster count, support hist)
    per_question = []
    for q in qs:
        segs = q["segments"]
        support_hist: Dict[int, int] = {}
        for seg in segs:
            for c in cluster_segment(seg, tau, k_use=k):
                support_hist[c["support"]] = support_hist.get(c["support"], 0) + 1
        per_question.append({
            "question_id": q.get("question_id"),
            "gold_n": int(q["row"]["gold"]["n"]),
            "n_gold_spans": q.get("n_gold_spans"),
            "union_cluster_count_per_k": {kp: union_count(segs, tau, kp) for kp in k_sweep},
            "bar_metric_count": bar_metric_count(segs, k),
            "sample0_records": _sample0_total(segs),
            "sample_support_hist": {int(s): int(c) for s, c in sorted(support_hist.items())},
        })

    return {
        "arm_id": arm_data.get("arm_id"),
        "config": arm_data.get("config"),
        "k": k,
        "k_sweep": k_sweep,
        "tau": tau,
        "n_questions": len(qs),
        "union": union,            # keyed by k' (int): union_recall(k') distinct-instance frontier
        "vote": vote,              # keyed by m (int): vote-m (recall, precision, q-level) frontier
        "bar_metric_union": bar_metric,
        "bar_metric_note": "LABEL-ONLY bar metric (max records/segment over k, capped by gold at scoring). "
                           "GAMEABLE-BY-EMISSION — comparability read only, NOT the perception ceiling.",
        "silence_subset": silence,
        "per_question": per_question,
    }


# ───────────────────────────── the pre-registered kill rule ─────────────────────────────

def _norm_intkeys(d: dict) -> dict:
    """union/vote frontiers are int-keyed in memory but string-keyed after a JSON round-trip; normalize."""
    return {int(k): v for k, v in d.items()}


def apply_kill_rule(frontier_by_arm: Dict[str, dict], cfg: dict) -> dict:
    """Implement kill_rule_PRE_REGISTERED VERBATIM over both arms; return the verdict + triggering numbers.

    `frontier_by_arm`: {arm_id: {"vote": {m: {recall,precision,...}}, "union": {k': {recall,...}}}} — the
    `score_arm` output (only the `vote` and `union` sub-dicts are read).

    Rule (label-only, from the config):
      GREENLIGHT_TRAIN : SOME arm has SOME m with recall >= g_r AND precision >= g_p.
      KILL_D1          : BOTH arms (a) have NO m reaching the RELAXED corner (recall >= 0.60 AND
                         precision >= 0.85) — "stays below" — AND (b) union recall@hi_k is PLATEAUED
                         (recall@hi_k - recall@lo_k < delta) at <= recall_hi_k_max.
      HUMAN_FABLE_LEAF : anything in between.
    GREENLIGHT and KILL are mutually exclusive (the greenlight corner dominates the relaxed corner, so a
    greenlight point means that arm does NOT stay below relaxed -> KILL's "both arms" fails); evaluated
    greenlight-first for clarity. KILL requires BOTH arms present ("KILL fires only if BOTH arms plateau").
    """
    p = cp0_params(cfg)
    arms = list(frontier_by_arm.items())

    # GREENLIGHT: any arm, any m reaching the strict corner
    greenlight_hits = []
    for arm, fr in arms:
        for m, s in _norm_intkeys(fr["vote"]).items():
            if s["recall"] >= p["greenlight_recall"] and s["precision"] >= p["greenlight_precision"]:
                greenlight_hits.append({"arm": arm, "m": m,
                                        "recall": s["recall"], "precision": s["precision"]})
    if greenlight_hits:
        return {
            "verdict": GREENLIGHT,
            "rule": _need(cfg, "kill_rule_PRE_REGISTERED", "GREENLIGHT_TRAIN"),
            "greenlight_hits": greenlight_hits,
            "thresholds": {"greenlight_recall": p["greenlight_recall"],
                           "greenlight_precision": p["greenlight_precision"]},
            "scope_caveat": _SCOPE_CAVEAT,
        }

    # KILL: both arms stay-below-relaxed AND plateaued
    per_arm = {}
    both_present = len(arms) >= 2
    all_kill = both_present
    for arm, fr in arms:
        vote = _norm_intkeys(fr["vote"])
        union = _norm_intkeys(fr["union"])
        feasible = [{"m": m, "recall": s["recall"], "precision": s["precision"]}
                    for m, s in vote.items()
                    if s["recall"] >= p["kill_relaxed_recall"] and s["precision"] >= p["kill_relaxed_precision"]]
        stays_below = (len(feasible) == 0)
        hi_k, lo_k = p["kill_plateau_hi_k"], p["kill_plateau_lo_k"]
        if hi_k in union and lo_k in union:
            hi, lo = union[hi_k]["recall"], union[lo_k]["recall"]
            plateaued = ((hi - lo) < p["kill_plateau_delta_lt"]) and (hi <= p["kill_plateau_recall_hi_k_max"])
            plateau_note = None
        else:
            # Sampled k < hi_k so the plateau leg has no evidence — KILL cannot be established for this arm
            # (routes to HUMAN). Never happens on the real k=8 run (union sweep {1,2,4,8} always has 4 & 8).
            hi = lo = None
            plateaued = False
            plateau_note = (f"union frontier lacks k'={hi_k} and/or {lo_k} (present: {sorted(union)}); "
                            f"plateau leg not evaluable -> cannot KILL")
        per_arm[arm] = {
            "stays_below_relaxed": stays_below,
            "feasible_relaxed_points": feasible,
            "plateaued": plateaued,
            "union_recall_hi_k": hi, "union_recall_lo_k": lo,
            "plateau_delta": (round(hi - lo, 4) if hi is not None else None),
            "plateau_note": plateau_note,
        }
        all_kill = all_kill and stays_below and plateaued

    if all_kill:
        return {
            "verdict": KILL,
            "rule": _need(cfg, "kill_rule_PRE_REGISTERED", "KILL_D1"),
            "per_arm": per_arm,
            "thresholds": {"kill_relaxed_recall": p["kill_relaxed_recall"],
                           "kill_relaxed_precision": p["kill_relaxed_precision"],
                           "kill_plateau_delta_lt": p["kill_plateau_delta_lt"],
                           "kill_plateau_recall_hi_k_max": p["kill_plateau_recall_hi_k_max"],
                           "kill_plateau_lo_k": p["kill_plateau_lo_k"],
                           "kill_plateau_hi_k": p["kill_plateau_hi_k"]},
            "scope_caveat": _SCOPE_CAVEAT,
        }

    note = None
    if not both_present:
        note = (f"Only {len(arms)} arm(s) present; KILL_D1 requires BOTH arms plateauing, so KILL cannot "
                f"fire — routing to HUMAN_FABLE_LEAF.")
    return {
        "verdict": HUMAN,
        "rule": _need(cfg, "kill_rule_PRE_REGISTERED", "HUMAN_FABLE_LEAF"),
        "per_arm": per_arm,
        "greenlight_hits": greenlight_hits,
        "note": note,
        "scope_caveat": _SCOPE_CAVEAT,
    }


# ───────────────────────────── end-to-end scoring of a raw-records blob ─────────────────────────────

def score_all(raw: dict, cfg: dict, greedy_silence_ids: Optional[set] = None) -> dict:
    """Score every arm in a raw-records blob (`{"arms": {arm_id: arm_data}, ...}`) + apply the kill rule.

    Returns a JSON-serializable results dict (frontiers per arm + the verdict). CPU / torch-free.
    """
    arms_raw = raw.get("arms") or {}
    frontier_by_arm = {aid: score_arm(ad, cfg, greedy_silence_ids=greedy_silence_ids)
                       for aid, ad in arms_raw.items()}
    verdict = apply_kill_rule(frontier_by_arm, cfg) if frontier_by_arm else {
        "verdict": HUMAN, "note": "no arms present", "scope_caveat": _SCOPE_CAVEAT}
    return {
        "gate": "CP-0",
        "status_note": "DIAGNOSTIC ONLY (SHOULD_11 quarantine): CP-0 numbers do NOT become "
                       "best_zero_train_cell and do NOT re-anchor any bar.",
        "design_status": cfg.get("status"),
        "trial_set": cfg.get("trial_set"),
        "params": cp0_params(cfg),
        "arms": frontier_by_arm,
        "verdict": verdict,
    }


# ───────────────────────────── CPU self-test ─────────────────────────────

def _rec(t):
    return {"segment": (0, 60), "event": L.COUNT_INSTANCE_LABEL, "t": t, "span": ""}


def _mk_arm(arm_id, questions):
    """questions: list of (gold_n, segments) where segments = [ [k reclists] per segment ]."""
    return {"arm_id": arm_id, "config": {"frames": 12}, "k": None, "questions": [
        {"question_id": f"{arm_id}_q{i}", "gold_n": gn, "n_gold_spans": len(segs), "segments": segs}
        for i, (gn, segs) in enumerate(questions)]}


def _selftest() -> bool:
    cfg = load_cfg()
    p = cp0_params(cfg)
    tau = p["tau"]
    k = p["k"]

    # (b) clustering: two instances within TAU collapse; outside TAU stay two.
    within = [[_rec(10.0)], [_rec(10.0 + tau - 0.01)]]          # Δt < tau -> 1 cluster, support 2
    outside = [[_rec(10.0)], [_rec(10.0 + tau + 0.5)]]          # Δt > tau -> 2 clusters, support 1 each
    cw = cluster_segment(within, tau)
    co = cluster_segment(outside, tau)
    assert len(cw) == 1 and cw[0]["support"] == 2, (len(cw), cw)
    assert len(co) == 2 and all(c["support"] == 1 for c in co), co
    # exact-tau boundary joins (t - anchor == tau <= tau)
    assert len(cluster_segment([[_rec(0.0)], [_rec(tau)]], tau)) == 1

    # (e) worked example by hand (local k=3): s0=[5,6,30], s1=[5.5], s2=[31], tau=2
    #   sorted t: 5(s0) 5.5(s1) 6(s0) 30(s0) 31(s2)
    #   anchor 5 -> {5,5.5,6} (all within 2 of anchor 5), support {s0,s1}=2
    #   30 breaks (30-5>2) -> anchor 30 -> {30,31}, support {s0,s2}=2
    seg = [[_rec(5.0), _rec(6.0), _rec(30.0)], [_rec(5.5)], [_rec(31.0)]]
    cl = cluster_segment(seg, tau=2.0)
    assert len(cl) == 2, cl
    assert sorted(c["support"] for c in cl) == [2, 2], cl
    assert union_count([seg], 2.0, k_prime=3) == 2
    assert vote_count([seg], 2.0, m=2, k=3) == 2
    assert vote_count([seg], 2.0, m=3, k=3) == 0
    assert bar_metric_count([seg], k=3) == 3      # s0 emits 3 records; max over samples

    # (a) union caps at gold_n: gold_n=2 but 3 temporally-distinct clusters -> recall 1.0, precision 2/3
    q_cap = {"question_id": "cap", "row": {"gold": {"kind": "count", "n": 2}},
             "segments": [[[_rec(0.0)], [_rec(10.0)], [_rec(20.0)]]]}   # 3 samples, 3 far-apart clusters
    assert union_count(q_cap["segments"], tau, 3) == 3
    cap = _score_pooled([q_cap], lambda q: union_count(q["segments"], tau, 3))
    assert cap["recall"] == 1.0, cap
    assert abs(cap["precision"] - (2 / 3)) < 1e-4, cap
    assert cap["ext"] == 3 and cap["gold"] == 2 and cap["question_level"] == 0.0

    # (c) vote-m: recall non-increasing, precision non-decreasing in m.
    #   one segment, 8 samples: cluster A (t~0) support 8, B (t~20) support 4, C (t~40) support 1; gold_n=1
    seg8 = [[_rec(0.0), _rec(20.0), _rec(40.0)]] + [[_rec(0.0), _rec(20.0)]] * 3 + [[_rec(0.0)]] * 4
    q_mono = {"question_id": "mono", "row": {"gold": {"kind": "count", "n": 1}}, "segments": [seg8]}
    votes = {m: _score_pooled([q_mono], lambda q, m=m: vote_count(q["segments"], tau, m, 8))
             for m in range(1, 9)}
    rec_seq = [votes[m]["recall"] for m in range(1, 9)]
    pre_seq = [votes[m]["precision"] for m in range(1, 9)]
    assert all(rec_seq[i + 1] <= rec_seq[i] + 1e-9 for i in range(len(rec_seq) - 1)), rec_seq
    assert all(pre_seq[i + 1] >= pre_seq[i] - 1e-9 for i in range(len(pre_seq) - 1)), pre_seq
    assert votes[1]["ext"] == 3 and votes[8]["ext"] == 1  # m=1 keeps all 3, m=8 keeps only support-8 A

    # score_arm smoke + silence subset (sample-0 emits nothing on q1)
    arm = _mk_arm("12f_qwen", [(2, [[[_rec(0.0)], [_rec(10.0)], [_rec(20.0)]]]),
                               (1, [[[], [], []]])])
    sc = score_arm(arm, cfg)
    assert sc["k"] == 3 and set(sc["union"]) == {1, 2}      # k_sweep clamped to sampled k=3 -> {1,2}
    assert sc["silence_subset"]["n"] == 1 and sc["silence_subset"]["frac"] == 0.5
    assert sc["per_question"][0]["sample_support_hist"]        # non-empty histogram

    # (d) kill/greenlight/human branches fire on synthetic frontiers built from config thresholds.
    gr, gp = p["greenlight_recall"], p["greenlight_precision"]
    rr, rp = p["kill_relaxed_recall"], p["kill_relaxed_precision"]
    hi_k, lo_k = p["kill_plateau_hi_k"], p["kill_plateau_lo_k"]
    pmax, dlt = p["kill_plateau_recall_hi_k_max"], p["kill_plateau_delta_lt"]

    def _pt(recall, precision):
        return {"recall": recall, "precision": precision, "question_level": 0.0}

    # GREENLIGHT: one arm reaches the strict corner at some m
    gl_arm = {"vote": {1: _pt(gr + 0.02, gp + 0.02), 2: _pt(0.1, 1.0)},
              "union": {lo_k: _pt(0.5, 1.0), hi_k: _pt(0.5, 1.0)}}
    weak_arm = {"vote": {1: _pt(0.10, 0.10)}, "union": {lo_k: _pt(0.1, 1.0), hi_k: _pt(0.1, 1.0)}}
    assert apply_kill_rule({"a": gl_arm, "b": weak_arm}, cfg)["verdict"] == GREENLIGHT

    # KILL: BOTH arms below the relaxed corner AND plateaued low
    kill_arm = {"vote": {1: _pt(rr - 0.05, rp - 0.10), 2: _pt(0.2, 1.0)},
                "union": {lo_k: _pt(pmax - dlt / 2, 1.0), hi_k: _pt(pmax, 1.0)}}   # delta<dlt, hi<=pmax
    kr = apply_kill_rule({"a": dict(kill_arm), "b": dict(kill_arm)}, cfg)
    assert kr["verdict"] == KILL, kr
    # single arm cannot KILL (needs both)
    assert apply_kill_rule({"a": dict(kill_arm)}, cfg)["verdict"] == HUMAN

    # HUMAN (between): reaches relaxed corner but not greenlight, on both arms
    mid_arm = {"vote": {1: _pt((rr + gr) / 2, (rp + gp) / 2)},   # >= relaxed, < greenlight
               "union": {lo_k: _pt(0.4, 1.0), hi_k: _pt(0.5, 1.0)}}
    assert apply_kill_rule({"a": dict(mid_arm), "b": dict(mid_arm)}, cfg)["verdict"] == HUMAN
    # HUMAN (below relaxed but NOT plateaued -> not kill): union recall@hi_k above the plateau ceiling
    notplateau = {"vote": {1: _pt(rr - 0.05, rp - 0.10)},
                  "union": {lo_k: _pt(pmax, 1.0), hi_k: _pt(pmax + 0.20, 1.0)}}  # hi>pmax and delta>=dlt
    assert apply_kill_rule({"a": dict(notplateau), "b": dict(notplateau)}, cfg)["verdict"] == HUMAN

    # end-to-end score_all + JSON round-trip (verdict survives string-keyed frontiers)
    res = score_all({"arms": {"12f_qwen": arm, "48fa_qwen": _mk_arm("48fa_qwen", [(2, [[[_rec(0.0)]]])])}}, cfg)
    assert res["verdict"]["verdict"] in (KILL, GREENLIGHT, HUMAN)
    reloaded = json.loads(json.dumps(res))       # string-keys the int frontiers
    assert apply_kill_rule(reloaded["arms"], cfg)["verdict"] == res["verdict"]["verdict"]

    # missing-field fails loudly
    bad = json.loads(json.dumps(cfg))
    del bad["kill_rule_thresholds"]["greenlight_recall"]
    try:
        cp0_params(bad)
        raise AssertionError("cp0_params should have raised on a missing threshold")
    except KeyError:
        pass

    # defensive None-t does not crash
    assert len(cluster_segment([[{"event": L.COUNT_INSTANCE_LABEL, "t": None}]], tau)) == 1

    print(f"cp0_gate self-test: PASS (tau={tau}, k={k}, k_sweep={p['k_sweep']}; "
          f"corners relaxed={rr}/{rp} greenlight={gr}/{gp} plateau<{dlt}@<= {pmax})")
    return True


def main():
    ap = argparse.ArgumentParser(description="CP-0 zero-train kill-gate scorer (torch-free, CPU).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--score", metavar="RAW.json", help="score a persisted raw-records blob from cp0_run")
    ap.add_argument("--cfg", default=CP0_META, help="CP-0 config (default research/countledger_cp0_gate_meta.json)")
    ap.add_argument("--greedy-silence", metavar="IDS.json",
                    help="optional JSON list of question_ids the frozen greedy probe left silent")
    ap.add_argument("--out", help="write results JSON here (default: stdout)")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)

    if args.score:
        cfg = load_cfg(args.cfg)
        with open(args.score, encoding="utf-8") as f:
            raw = json.load(f)
        gsi = None
        if args.greedy_silence:
            with open(args.greedy_silence, encoding="utf-8") as f:
                gsi = set(json.load(f))
        res = score_all(raw, cfg, greedy_silence_ids=gsi)
        payload = json.dumps(res, ensure_ascii=False, indent=2, default=str)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(payload)
            print(f"[cp0_gate] wrote {args.out}  verdict={res['verdict']['verdict']}")
        else:
            print(payload)
        sys.exit(0)

    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
