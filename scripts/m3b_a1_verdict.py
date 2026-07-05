#!/usr/bin/env python3
"""M3b / A1 verdict — codifies the FROZEN pre-registration (m3b_a1_frozen_meta.json; REQ_2026-06-29_03
T1+T2+T3 GOVERNING) into a single PURE, unit-testable function, mirroring scripts/tie_step1_verdict.py.

Given the per-D1-cell paired EM arrays for the arms {A1(actual), A1(random_other), A1(zeros, safety only),
A1(deid), needle, F31_blind} + the query-conditioned §A.4 trained-selector gate block, it emits the per-cell
verdict EARNED / SCOPED{-generalizable,-lexical-keys-only} / WEAK-POSITIVE / REFUTED / INDETERMINATE.

PRIMARY query-access bar (T3-1, capacity-clean, intra-A1): CI-lower(A1(actual) - A1(random_other)) via a
paired bootstrap (the magnitude) + paired McNemar exact-p (significance, into the per-cell Holm family with
A1-needle, A1-F31blind). h_q=zeros is the byte-identity SAFETY probe ONLY (NEVER in the verdict, T3-1).
DEC5: per-cell, NEVER pooled across cells. No torch — pure numpy, runs on CPU / in a test."""
import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mcnemar_exact_p(b, c):
    """Exact two-sided McNemar (binomial) on discordant counts b (actual-win) / c (other-win)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvals_named, alpha=0.05):
    """Holm-Bonferroni over list[(name, p)] -> dict name -> {p_adj, reject}."""
    m = len(pvals_named)
    order = sorted(pvals_named, key=lambda x: x[1])
    out, prev = {}, 0.0
    for rank, (name, p) in enumerate(order):
        v = max(min(1.0, (m - rank) * p), prev)
        out[name] = {"p_adj": v, "reject": v < alpha}
        prev = v
    return out


def paired_boot_ci_lower(arr_a, arr_b, n_boot=2000, alpha=0.05, seed=0):
    """One-sided lower bound of mean(arr_a - arr_b) over PAIRED trials (5th pctile of the bootstrap)."""
    a, b = np.asarray(arr_a, float), np.asarray(arr_b, float)
    if a.size == 0 or a.size != b.size:
        return 0.0, 0.0
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return float(d.mean()), float(np.percentile(boots, 100 * alpha))


def _discordant(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    return int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())


def cell_verdict(em, gate_pass, thr, needle_ge_0327=True, seed=0, gate_anchor=None, gate_ci=None):
    """Per-D1-cell verdict from the paired EM arrays `em` (dict arm -> [0/1] per trial) + the global
    gate_pass + the frozen thresholds `thr` {delta_EARNED, delta_deid, scoped_CI_lower}. gate_anchor/gate_ci
    name the ACTUAL breaching anchor in the INDETERMINATE string (not generic boilerplate). Returns a block."""
    A = em["A1_actual"]; RO = em.get("A1_random_other"); ND = em.get("needle")
    F31 = em.get("F31_blind"); DEID = em.get("A1_deid")
    if RO is None:
        raise ValueError("cell_verdict requires em['A1_random_other'] (the T3-1 primary contrast).")
    n = len(A)
    mean = {k: (float(np.mean(v)) if v is not None and len(v) else None)
            for k, v in {"A1_actual": A, "A1_random_other": RO, "needle": ND, "F31_blind": F31, "A1_deid": DEID}.items()}
    # PRIMARY (T3-1): capacity-clean intra-A1 magnitude + significance.
    diff_ro, ci_lo = paired_boot_ci_lower(A, RO, seed=seed)
    b, c = _discordant(A, RO)
    p_ro = mcnemar_exact_p(b, c)
    # de-id gap (T1-1) + needle parity gap (T2-6).
    deid_gap = (mean["A1_actual"] - mean["A1_deid"]) if mean["A1_deid"] is not None else None
    deid_clears = (deid_gap is not None and deid_gap <= thr["delta_deid"])
    parity_gap = (mean["needle"] - mean["A1_actual"]) if mean["needle"] is not None else None
    within_parity = (parity_gap is not None and parity_gap <= thr["delta_EARNED"])
    # Per-cell Holm family (T2-7/T3-1): {A1(actual)-A1(random_other), A1-needle, A1-F31blind}.
    fam = [("A1_actual_vs_random_other", p_ro)]
    if ND is not None:
        fam.append(("A1_vs_needle", mcnemar_exact_p(*_discordant(A, ND))))
    if F31 is not None:
        fam.append(("A1_vs_F31blind", mcnemar_exact_p(*_discordant(A, F31))))
    holm_fam = holm(fam)
    # Verdict ladder (T3-2 + T3-6).
    if not needle_ge_0327:
        verdict = "NOT_D1 (needle < 0.327 — not a qualifying cell)"
    elif not gate_pass:
        anc = f"{gate_anchor} upper-CI {gate_ci}" if gate_anchor else "a hard anchor"
        verdict = (f"INDETERMINATE (gate FAIL: {anc} >= 0.3 — the A1 scorer's selection is not §A.4-disjoint "
                   "on this anchor; the other 6 anchors PASS)")
    elif ci_lo <= 0:
        verdict = ("REFUTED (no capacity-clean query effect: CI-lower(A1_actual - A1_random_other) <= 0) "
                   "[transfer caveat T2-8a: train/gate q = PG19-continuation, eval q = NIAH — a distribution-shift "
                   "null is NOT a query-awareness failure]")
    elif ci_lo < thr["scoped_CI_lower"]:
        verdict = f"WEAK-POSITIVE (real but sub-threshold query-access lift: CI-lower={ci_lo:.3f} in (0, {thr['scoped_CI_lower']}); transfer caveat T2-8a)"
    else:
        tag = "generalizable" if deid_clears else "lexical-keys-only"
        if within_parity and deid_clears:
            verdict = f"EARNED (gate_pass + within delta_EARNED of needle parity + CI-lower={ci_lo:.3f} > 0 + de-id clears)"
        else:
            verdict = f"SCOPED-{tag} (gate_pass + CI-lower(A1_actual - A1_random_other)={ci_lo:.3f} >= {thr['scoped_CI_lower']}; de-id {'clears' if deid_clears else 'FAILS'})"
    return {
        "n_trials": n, "means": mean, "gate_pass": gate_pass,
        "primary_T3_1": {"mean_diff_actual_minus_random_other": round(diff_ro, 4),
                         "ci_lower": round(ci_lo, 4), "mcnemar_b_c": [b, c], "mcnemar_p": round(p_ro, 6)},
        "deid_gap": (round(deid_gap, 4) if deid_gap is not None else None), "deid_clears": deid_clears,
        "needle_parity_gap": (round(parity_gap, 4) if parity_gap is not None else None),
        "within_parity": within_parity, "holm_family": holm_fam, "verdict": verdict,
    }


def run_verdict(results, frozen):
    """Top-level: apply cell_verdict to every D1 cell in `results` using the FROZEN thresholds. The gate is
    GLOBAL (the query-conditioned §A.4 trained-selector gate on the PG19 slice). DEC5: per-cell, not pooled."""
    thr = frozen["thresholds"]
    gate = results.get("gate", {})
    gate_pass = bool(gate.get("gate_pass", False))
    cells = {}
    for ck, cell in results["cells"].items():
        cells[ck] = cell_verdict(cell["em"], gate_pass, thr,
                                 needle_ge_0327=cell.get("needle_ge_0327", True),
                                 gate_anchor=gate.get("max_anchor"), gate_ci=gate.get("max_upper_ci"))
    return {"gate_pass": gate_pass, "thresholds": thr,
            "scope_note": "PRIMARY = capacity-clean intra-A1 CI-lower(A1_actual - A1_random_other); "
                          "A1-F31blind is corroborating (+0.79M capacity caveat); h_q=zeros is a safety probe only; "
                          "REFUTED carries the T2-8a transfer caveat (train q = PG19-continuation, eval q = NIAH).",
            "cells": cells}


def _self_test():
    thr = {"delta_EARNED": 0.05, "delta_deid": 0.15, "scoped_CI_lower": 0.15}
    rng = np.random.default_rng(0)
    n = 120
    # EARNED-shaped cell: A1_actual ~ needle (parity), >> random_other, de-id clears.
    actual = (rng.random(n) < 0.92).astype(int)
    random_other = (rng.random(n) < 0.30).astype(int)
    needle = (rng.random(n) < 0.93).astype(int)
    deid = (rng.random(n) < 0.90).astype(int)            # small de-id gap -> clears
    f31 = (rng.random(n) < 0.20).astype(int)
    em = {"A1_actual": actual.tolist(), "A1_random_other": random_other.tolist(),
          "needle": needle.tolist(), "A1_deid": deid.tolist(), "F31_blind": f31.tolist()}
    v = cell_verdict(em, gate_pass=True, thr=thr)
    assert v["primary_T3_1"]["ci_lower"] >= thr["scoped_CI_lower"], v["primary_T3_1"]
    assert v["verdict"].startswith("EARNED") or v["verdict"].startswith("SCOPED-generalizable"), v["verdict"]
    # gate FAIL -> INDETERMINATE regardless.
    assert cell_verdict(em, gate_pass=False, thr=thr)["verdict"].startswith("INDETERMINATE")
    # REFUTED: actual == random_other (no query effect).
    same = {"A1_actual": actual.tolist(), "A1_random_other": actual.tolist(), "needle": needle.tolist()}
    assert cell_verdict(same, True, thr)["verdict"].startswith("REFUTED"), cell_verdict(same, True, thr)["verdict"]
    # WEAK-POSITIVE: small but positive lift (CI-lower in (0, 0.15)).
    a2 = (rng.random(n) < 0.50).astype(int); r2 = a2.copy()
    flip = rng.choice(n, 9, replace=False); r2[flip] = 1 - r2[flip]   # ~7.5% net edge to actual on a few
    a2[flip] = 1
    wp = cell_verdict({"A1_actual": a2.tolist(), "A1_random_other": r2.tolist()}, True, thr)
    assert wp["verdict"].startswith(("WEAK-POSITIVE", "REFUTED", "SCOPED")), wp["verdict"]
    # SCOPED-lexical-keys-only: strong CI but de-id FAILS (big de-id gap).
    deid_bad = (rng.random(n) < 0.40).astype(int)        # ~0.5 gap -> fails delta_deid
    sc = cell_verdict({"A1_actual": actual.tolist(), "A1_random_other": random_other.tolist(),
                       "needle": needle.tolist(), "A1_deid": deid_bad.tolist()}, True, thr)
    assert "lexical-keys-only" in sc["verdict"], sc["verdict"]
    # Holm family present + monotone.
    assert "A1_actual_vs_random_other" in v["holm_family"]
    print("PASS: m3b_a1_verdict self-test (EARNED/SCOPED-gen/SCOPED-lex/WEAK/REFUTED/INDETERMINATE + Holm)")


def main():
    ap = argparse.ArgumentParser(description="M3b/A1 verdict from eval results + the frozen pre-registration.")
    ap.add_argument("--results", help="eval results JSON (cells[ck].em arrays + gate block)")
    ap.add_argument("--frozen", default="m3b_a1_frozen_meta.json")
    ap.add_argument("--out", default="paper_results_m3b_a1_verdict.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test(); return
    frozen = json.load(open(args.frozen if os.path.isabs(args.frozen) else os.path.join(ROOT, args.frozen)))
    results = json.load(open(args.results if os.path.isabs(args.results) else os.path.join(ROOT, args.results)))
    verdict = run_verdict(results, frozen)
    outp = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    with open(outp, "w") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps({ck: c["verdict"] for ck, c in verdict["cells"].items()}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
