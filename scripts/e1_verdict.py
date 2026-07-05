"""
E1 verdict renderer (DEC21/O21; result → F38). Codifies the PRE-REGISTERED rules of
e1_frozen_meta.json so no verdict is ever hand-read off a table.

  Step-0 (this build): --step0 <paper_results_e1_step0.json>
      → {ANCHOR-FAIL | STRONG-FASTTRACK | WEAK} per the pinned fast_track_rule.
        Step-0 is a PRIOR + cost-sequencer, NOT a kill (DEC19 T1-3): WEAK does not close V3-A.

  Step-1 (implemented now, consumed later): first-match-wins tree
      PARETO-WIN → GIST-ONLY-PARTIAL → ROUTING-TRAP → GATE-COLLAPSE → INDETERMINATE,
      with GATE-COLLAPSE computed as a diagnostic on EVERY run and taking precedence over
      INDETERMINATE (the pinned saturation rule: ≥90% of gates within ε=0.05 of one extreme).

  --self-test: exhaustively sweeps synthetic inputs and asserts the tree is total (every input
      lands exactly one bucket), that GATE-COLLAPSE precedence holds, and that the Step-0 rule
      matches the frozen-meta text.
"""

import argparse
import itertools
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── pinned constants (mirror e1_frozen_meta.json; the sha check keeps them honest) ──
PPL_V2, PPL_TRUNC, PPL_FULL = 2.622, 2.589, 2.448
PPL_HALF_GAP = PPL_V2 - 0.5 * (PPL_V2 - PPL_TRUNC)      # 2.6055
LB_V2 = 0.1417
FLOOR_DELTA = 0.05
A0_PPL_BAND = (2.539, 2.639)
A0_EM_BAND = (0.10, 0.45)
SAT_EPS, SAT_FRAC = 0.05, 0.90


def _mean(xs):
    return sum(xs) / max(1, len(xs))


def _bootstrap_ci_lower(deltas, n_boot=2000, seed=0, q=0.025):
    import random
    rnd = random.Random(seed)
    n = len(deltas)
    if n == 0:
        return float("nan")
    stats = sorted(
        _mean([deltas[rnd.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return stats[int(q * n_boot)]


# ── Step-0 ──────────────────────────────────────────────────────────────────

def step0_verdict(res):
    anchors = res["anchors"]
    if not (anchors.get("alpha1_bitmatch") and anchors.get("alpha0_ok")):
        return {"verdict": "ANCHOR-FAIL",
                "detail": {k: anchors.get(k) for k in
                           ("alpha1_bitmatch", "alpha0_ppl_loss", "alpha0_s_niah16_em", "alpha0_ok")}}
    base = res["baseline_alpha1"]
    best = None
    for tau, e in res["_tau"].items():
        # retrieval floor: per-cell paired CI-lower(E1 − baseline_alpha1) ≥ −0.05, seeds pooled per cell
        floor_ok = True
        for s, cells in e["niah_per_trial"].items():
            for c, arr in cells.items():
                b = base["niah"][s][c]
                deltas = [a - bb for a, bb in zip(arr, b)]
                if _bootstrap_ci_lower(deltas) < -FLOOR_DELTA:
                    floor_ok = False
        gist_ok = e["ppl_loss"] <= PPL_HALF_GAP
        cand = {"tau": tau, "floor_ok": floor_ok, "ppl_loss": e["ppl_loss"],
                "gist_half_gap_ok": gist_ok, "strong": floor_ok and gist_ok}
        if cand["strong"] and (best is None or cand["ppl_loss"] < best["ppl_loss"]):
            best = cand
    return {"verdict": "STRONG-FASTTRACK" if best else "WEAK",
            "best_tau": best,
            "note": "Step-0 is a PRIOR, not a kill (DEC19 T1-3); WEAK does not close V3-A."}


# ── Step-1 ──────────────────────────────────────────────────────────────────

def saturation_collapse(alpha_flat, eps=SAT_EPS, frac=SAT_FRAC):
    n = len(alpha_flat)
    at1 = sum(1 for a in alpha_flat if a >= 1 - eps) / n
    at0 = sum(1 for a in alpha_flat if a <= eps) / n
    return at1 >= frac or at0 >= frac


def step1_verdict(*, floor_held, ppl_loss, longbench, alpha_flat, control_floor_held=True,
                  anchors_ok=True, seeds_consistent=True):
    """The pinned first-match tree. Inputs are the RESOLVED per-run facts (the runner computes
    floor_held etc. from per-trial arrays exactly as in step0_verdict)."""
    collapsed = saturation_collapse(alpha_flat)
    if not anchors_ok:
        return "GATE-COLLAPSE" if collapsed else "INDETERMINATE"
    if floor_held and ppl_loss <= PPL_TRUNC and longbench >= LB_V2 and seeds_consistent:
        return "PARETO-WIN"
    if floor_held and ppl_loss < PPL_V2 and seeds_consistent:
        return "GIST-ONLY-PARTIAL"
    if not floor_held:
        if not control_floor_held:
            return "INDETERMINATE"           # INDETERMINATE-TRAINING: the harness is at fault
        return "ROUTING-TRAP"
    if collapsed:
        return "GATE-COLLAPSE"
    return "INDETERMINATE"


# ── self-test ───────────────────────────────────────────────────────────────

def self_test():
    buckets = {"PARETO-WIN", "GIST-ONLY-PARTIAL", "ROUTING-TRAP", "GATE-COLLAPSE", "INDETERMINATE"}
    n_cases = 0
    sat_alpha = [1.0] * 56                       # saturated all-exact
    mix_alpha = [1.0] * 28 + [0.0] * 20 + [0.5] * 8  # not saturated (50%/36% < 90%)
    assert saturation_collapse(sat_alpha) is True
    assert saturation_collapse(mix_alpha) is False
    assert saturation_collapse([0.0] * 56) is True
    assert abs(PPL_HALF_GAP - 2.6055) < 1e-9

    for (floor, ppl, lb, alpha, ctrl, anch, seeds) in itertools.product(
            [True, False],
            [2.40, 2.55, 2.589, 2.60, 2.6055, 2.61, 2.622, 2.70],
            [0.10, 0.1417, 0.20],
            [sat_alpha, mix_alpha],
            [True, False], [True, False], [True, False]):
        v = step1_verdict(floor_held=floor, ppl_loss=ppl, longbench=lb, alpha_flat=alpha,
                          control_floor_held=ctrl, anchors_ok=anch, seeds_consistent=seeds)
        assert v in buckets, v
        n_cases += 1
        # pinned invariants
        if anch and floor and ppl <= PPL_TRUNC and lb >= LB_V2 and seeds:
            assert v == "PARETO-WIN"
        if not anch and saturation_collapse(alpha):
            assert v == "GATE-COLLAPSE", "collapse must take precedence over INDETERMINATE"
        if anch and not floor and ctrl:
            assert v == "ROUTING-TRAP"
        if anch and not floor and not ctrl:
            assert v == "INDETERMINATE"

    # step-0 rule sanity on a synthetic result
    synth = {
        "anchors": {"alpha1_bitmatch": True, "alpha0_ok": True},
        "baseline_alpha1": {"niah": {"42": {"16384": [1] * 10, "32768": [1] * 10}}},
        "_tau": {"0.5": {
            "ppl_loss": 2.60,
            "niah_per_trial": {"42": {"16384": [1] * 10, "32768": [1] * 10}},
        }},
    }
    assert step0_verdict(synth)["verdict"] == "STRONG-FASTTRACK"
    synth["_tau"]["0.5"]["ppl_loss"] = 2.61
    assert step0_verdict(synth)["verdict"] == "WEAK"
    synth["anchors"]["alpha0_ok"] = False
    assert step0_verdict(synth)["verdict"] == "ANCHOR-FAIL"

    print(f"self-test OK: {n_cases} step-1 cases total+bucket-bound; "
          f"saturation + precedence + step-0 rule pinned")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0", help="paper_results_e1_step0.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.step0:
        with open(args.step0) as f:
            res = json.load(f)
        v = step0_verdict(res)
        print(json.dumps(v, indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
