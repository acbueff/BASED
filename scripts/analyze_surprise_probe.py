#!/usr/bin/env python3
"""R3-1 precision-at-length probe — the Direction-B decisive instrument (REQ R3-1/D1/D2/D3/R3-11).

Reads the per-trial records of the SURPRISE arm (Arm A) and the NEEDLE baseline arm, both produced by
`scripts/eval_ruler_official.py` (each rec carries `answer_value_spans` + `retained_positions` + `score`),
and computes, PER (task, ctx_len) cell:

  - **P(answer-token ∈ top-256)** — the R3-11 atomic event: for s_niah/mk_niah a trial HITS iff ALL gold
    VALUE tokens of the queried needle are in the retained top-256; for mv_niah the per-trial value is the
    UNION-RECALL over the 4 values (fraction whose full value span ⊆ retained) — matching `score_recall`.
  - cluster-bootstrap CI (by trial; B=2000, fixed seed) of P_probe and of EM.
  - the D2 probe↑/↓ cut (probe↑ ⇔ CI-lower(P_probe) > τ_S=0.50) and the R3-11 EM↑/↓ cut
    (EM↑ ⇔ CI-lower(EM) > 0.327; EM↓ ⇔ CI-upper(EM) ≤ 0.327; straddle = EM-indeterminate).
  - the D3 2×2 branch per cell, the D1 qualifying-cell set, and the R3-10 aggregate override.

This is ANALYSIS only (CPU). The EARNED/SCOPED/REFUTED verdict CI rules (R3-1 floors, R3-2, R2-3) are also
reported per cell. Nothing here runs the model. Frozen constants below are the pre-registered values.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TAU_S = 0.50          # D2 probe↑ floor + SCOPED precision backstop
TAU_E = 0.70          # R3-1 EARNED precision bar (capped by P_needle per cell)
EM_FLOOR = 0.327      # R3-2 / R3-11 label-free floor anchor
DELTA_NONINF = 0.05   # R2-3 non-inferiority margin
B_BOOT = 2000
BOOT_SEED = 0
# D1: qualifying 16K/32K cells are those where the F31 needle is itself ≥ 0.327 (frozen from F31 H1_needle).
D1_QUALIFYING = {("s_niah", 16384), ("s_niah", 32768), ("mv_niah", 16384), ("mv_niah", 32768)}


def _span_set(span):
    return set(range(int(span[0]), int(span[1])))


def per_trial_probe(rec):
    """Return (probe_value in [0,1], em in [0,1]) for one trial record.
    probe: s/mk = 1.0 iff the (single) gold value span ⊆ retained top-256; mv = union-recall over values.
    em: the recorded `score` (exact for s/mk, recall for mv) — already on the same footing."""
    spans = rec.get("answer_value_spans") or []
    retained = set(int(p) for p in (rec.get("retained_positions") or []))
    em = float(rec.get("score", 0))
    if not spans:
        return None, em  # not probe-able (e.g. a non-NIAH task or missing instrumentation)
    hits = [1.0 if _span_set(sp) and _span_set(sp).issubset(retained) else 0.0 for sp in spans]
    probe = float(np.mean(hits)) if hits else 0.0  # s/mk: 1 span → {0,1}; mv: union-recall over values
    return probe, em


def _cluster_bootstrap(values, B=B_BOOT, seed=BOOT_SEED):
    """Percentile bootstrap of the mean over trials (each trial = one cluster). Returns (lo, mean, hi)
    at the 95% two-sided interval (2.5/97.5 percentiles)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.array([arr[rng.integers(0, arr.size, arr.size)].mean() for _ in range(B)])
    return float(np.percentile(means, 2.5)), float(arr.mean()), float(np.percentile(means, 97.5))


def _cluster_bootstrap_onesided(values, tail, B=B_BOOT, seed=BOOT_SEED):
    """ONE-SIDED percentile bootstrap of the mean over trials (each trial = one cluster = niah_trial),
    α=0.05 — the FROZEN T2-5/T3-1 dissociation instrument. tail='lower' → the 5th-percentile one-sided
    LOWER bound (used for the cue fires-bar); tail='upper' → the 95th-percentile one-sided UPPER bound
    (used for the value quiet-bar). Returns (mean, bound)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.array([arr[rng.integers(0, arr.size, arr.size)].mean() for _ in range(B)])
    q = 5.0 if tail == "lower" else 95.0
    return float(arr.mean()), float(np.percentile(means, q))


def per_trial_cue(rec):
    """T3-1: 1.0 iff ALL gold CUE value spans ⊆ retained top-256 (the COMPRESSIBLE within-chunk cue
    fired), else 0.0. None if the trial carries no cue (a non-dissociation run)."""
    spans = rec.get("answer_cue_spans") or []
    if not spans:
        return None
    retained = set(int(p) for p in (rec.get("retained_positions") or []))
    hits = [1.0 if _span_set(sp) and _span_set(sp).issubset(retained) else 0.0 for sp in spans]
    return float(np.mean(hits)) if hits else 0.0


def dissociation_cell(recs):
    """Per-cell DOUBLE-DISSOCIATION stats (T3-1) from a TIE+`--dissociation` arm: the compressible cue's
    fire-rate (one-sided LOWER CI vs τ_S) and the incompressible value's hit-rate (one-sided UPPER CI vs
    τ_S), both on the SAME haystack (matched competition). The conjunction + the M0 license:
      cue_fires   := CI-lower(P_cue)  >  τ_S=0.50      (the cue machinery WORKS at within-chunk range d)
      value_quiet := CI-upper(P_value) ≤ τ_S=0.50      (the value is NOT ranked, the M0 prediction)
      dissociation_clears := cue_fires ∧ value_quiet   ⇒ M0 LICENSED (incompressibility, not range-blindness)
    Returns None for a cell with no cue (not a dissociation cell)."""
    cues, vals = [], []
    for r in recs:
        c = per_trial_cue(r)
        if c is not None:
            cues.append(c)
        v, _ = per_trial_probe(r)
        if v is not None:
            vals.append(v)
    if not cues:
        return None
    cue_mean, cue_lo = _cluster_bootstrap_onesided(cues, "lower")
    val_mean, val_hi = _cluster_bootstrap_onesided(vals, "upper") if vals else (None, None)
    fires = bool(cue_lo > TAU_S)
    value_quiet = bool(val_hi is not None and val_hi <= TAU_S)
    clears = bool(fires and value_quiet)
    return {
        "n_trials": len(recs), "n_cue": len(cues), "n_value": len(vals),
        "P_cue_mean": cue_mean, "P_cue_ci_low_1s": cue_lo,
        "P_value_mean": val_mean, "P_value_ci_high_1s": val_hi,
        "cue_fires": fires, "value_quiet": value_quiet, "dissociation_clears": clears,
        "m0_licensed": clears,
        "interpretation": (
            "M0 ISOLATED: TIE ranks the compressible within-chunk cue but NOT the incompressible value "
            "→ the value's invisibility is incompressibility, not range-blindness" if clears else
            "M0-vs-range NOT isolated → report 'TIE fails on NIAH; M0 not isolated' "
            "(cue did not fire and/or value not quiet)"),
    }


def cell_stats(recs):
    """Per-cell probe + EM stats with cluster-bootstrap CIs. recs = the trials of ONE (task, ctx_len)."""
    probes, ems, exacts = [], [], []
    for r in recs:
        p, e = per_trial_probe(r)
        ems.append(e)
        if p is not None:
            probes.append(p)
        ex = r.get("answer_value_exact")
        if ex is not None:
            exacts.extend(bool(x) for x in ex)
    p_lo, p_mean, p_hi = _cluster_bootstrap(probes) if probes else (None, None, None)
    e_lo, e_mean, e_hi = _cluster_bootstrap(ems) if ems else (0.0, 0.0, 0.0)
    # code r2 NIT: the fraction of value spans that fell back to the whole needle (BPE-boundary merge);
    # a high rate would conservatively DEPRESS P_probe, so surface it as a per-cell diagnostic.
    fallback_frac = (1.0 - float(np.mean(exacts))) if exacts else None
    return {
        "n_trials": len(recs), "n_probeable": len(probes),
        "P_probe_mean": p_mean, "P_probe_ci_low": p_lo, "P_probe_ci_high": p_hi,
        "EM_mean": e_mean, "EM_ci_low": e_lo, "EM_ci_high": e_hi,
        "value_span_fallback_frac": fallback_frac,
    }


def classify_branch(surprise_cell, needle_cell):
    """The D2 probe axis + R3-11 EM axis cut → the D3 2×2 branch, for one cell.
    needle_cell supplies P_needle (point) for the R3-1 min(τ_E, P_needle) floor (analysis-only here)."""
    p_lo = surprise_cell["P_probe_ci_low"]
    e_lo, e_hi = surprise_cell["EM_ci_low"], surprise_cell["EM_ci_high"]
    probe_up = (p_lo is not None and p_lo > TAU_S)           # D2
    if e_lo is not None and e_lo > EM_FLOOR:                  # R3-11 EM axis
        em = "up"
    elif e_hi is not None and e_hi <= EM_FLOOR:
        em = "down"
    else:
        em = "indeterminate"
    if em == "indeterminate":
        branch = "EM-indeterminate"                          # no off-diagonal override (R3-11)
    elif probe_up and em == "up":
        branch = "EARNED-candidate"                          # probe↑∧EM↑
    elif probe_up and em == "down":
        branch = "READ-WALL→M5(revises F31)"                 # probe↑∧EM↓  (load-bearing)
    elif (not probe_up) and em == "down":
        branch = "REFUTED"                                   # probe↓∧EM↓
    else:
        branch = "INVESTIGATE(spurious)"                     # probe↓∧EM↑
    return {"probe_up": bool(probe_up), "em_axis": em, "branch": branch,
            "P_needle_point": (needle_cell or {}).get("P_probe_mean")}


def _group(records):
    """Group flat records into {(task, ctx_len): [recs]}."""
    cells = {}
    for r in records:
        cells.setdefault((r["task"], int(r["ctx_len"])), []).append(r)
    return cells


def analyze(surprise_records, needle_records, dissociation_records=None):
    s_cells = {k: cell_stats(v) for k, v in _group(surprise_records).items()}
    n_cells = {k: cell_stats(v) for k, v in _group(needle_records).items()}
    out = {"_meta": {"tau_s": TAU_S, "tau_e": TAU_E, "em_floor": EM_FLOOR,
                     "delta_noninf": DELTA_NONINF, "B_boot": B_BOOT, "boot_seed": BOOT_SEED,
                     "d1_qualifying": sorted([f"{t}@{c}" for t, c in D1_QUALIFYING]),
                     "dissociation_ci": "one-sided percentile bootstrap, B=2000, cluster=niah_trial, "
                                        "alpha=0.05 (cue: lower bound > tau_s; value: upper bound <= tau_s)"},
           "cells": {}, "d1_branches": {}}
    for k in sorted(s_cells, key=lambda x: (x[0], x[1])):
        cl = classify_branch(s_cells[k], n_cells.get(k))
        ck = f"{k[0]}@{k[1]}"
        out["cells"][ck] = {"surprise": s_cells[k], "needle": n_cells.get(k), **cl}
        if k in D1_QUALIFYING:
            out["d1_branches"][ck] = cl["branch"]
    # R3-10 aggregate: M5/read-wall override fires iff ≥2 of 4 D1 cells in READ-WALL; a 2/2 diagonal
    # split with no majority → "mixed signal — no aggregate selection verdict".
    branches = list(out["d1_branches"].values())
    n_readwall = sum(b.startswith("READ-WALL") for b in branches)
    n_earned = sum(b == "EARNED-candidate" for b in branches)
    n_ref = sum(b == "REFUTED" for b in branches)
    if n_readwall >= 2:
        agg = "READ-CHANNEL WALL → M5 reframe (REVISES F31): probe puts the needle in top-256 but EM fails"
    elif n_earned >= 3:
        agg = "EARNED-candidate aggregate (≥3/4 D1 cells); apply the full EARNED CI rules"
    elif n_ref >= 3:
        agg = "REFUTED aggregate (≥3/4 D1 cells): selection is the wall (2nd sharp negative, gate permitting)"
    else:
        agg = "MIXED SIGNAL — no aggregate selection verdict (report per-cell branches)"
    out["aggregate"] = {"n_d1": len(branches), "n_readwall": n_readwall,
                        "n_earned": n_earned, "n_refuted": n_ref, "verdict": agg}

    # ── T3-1 DOUBLE DISSOCIATION (the M0-isolation the headline rests on). Computed from a TIE arm run
    #    with --dissociation (cue + value spans on the SAME haystack). Per D1 cell: cue-fires ∧ value-quiet
    #    ⇒ M0 LICENSED. The aggregate license requires the dissociation to clear in EVERY dissociation D1
    #    cell (conservative); otherwise the headline must read "TIE fails on NIAH; M0 NOT isolated". ──
    if dissociation_records:
        diss = {}
        for k, v in _group(dissociation_records).items():
            dc = dissociation_cell(v)
            if dc is not None:
                diss[f"{k[0]}@{k[1]}"] = {**dc, "is_d1": k in D1_QUALIFYING}
        d1_diss = {ck: d for ck, d in diss.items() if d["is_d1"]}
        n_clear = sum(d["dissociation_clears"] for d in d1_diss.values())
        m0_overall = bool(d1_diss) and n_clear == len(d1_diss)     # clears in EVERY D1 dissociation cell
        out["dissociation"] = {
            "cells": diss,
            "n_d1_dissociation_cells": len(d1_diss),
            "n_d1_clears": n_clear,
            "m0_licensed_overall": m0_overall,
            "verdict": (
                "M0 ISOLATED across all D1 dissociation cells → the headline 'arbitrary needle is "
                "invisible to label-free per-chunk predictability (incompressibility)' is LICENSED"
                if m0_overall else
                "M0 NOT isolated in ≥1 D1 cell → report the WEAKER 'TIE fails on NIAH; M0-vs-range "
                "not isolated' for those cells (T3-1d)"),
        }
    return out


def _load_records(path):
    d = json.load(open(path))
    # eval_ruler_official writes a list of per-trial records under a key; accept a few shapes.
    if isinstance(d, list):
        return d
    for key in ("records", "per_trial", "trials"):
        if key in d and isinstance(d[key], list):
            return d[key]
    # else: flatten any list-of-dicts values
    recs = []
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "task" in v[0]:
            recs.extend(v)
    return recs


def main():
    ap = argparse.ArgumentParser(description="R3-1 precision-at-length probe analysis")
    ap.add_argument("--surprise", required=True,
                    help="results JSON for the Arm-A label-free arm (SURPRISE in Direction B; the raw-TIE "
                         "arm for O16) — the precision-at-length value-side probe runs on this")
    ap.add_argument("--needle", required=True, help="results JSON for the NEEDLE baseline arm")
    ap.add_argument("--dissociation", default=None,
                    help="O16 (T3-1): results JSON for the TIE+--dissociation arm (cue + value spans on "
                         "the SAME haystack). When given, adds the double-dissociation section (cue fires ∧ "
                         "value quiet ⇒ M0 licensed).")
    ap.add_argument("--out", default="paper_results_surprise_probe.json")
    args = ap.parse_args()
    diss = _load_records(args.dissociation) if args.dissociation else None
    res = analyze(_load_records(args.surprise), _load_records(args.needle), dissociation_records=diss)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["aggregate"], indent=2))
    if "dissociation" in res:
        print(json.dumps({"dissociation": res["dissociation"]["verdict"],
                          "m0_licensed_overall": res["dissociation"]["m0_licensed_overall"]}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
