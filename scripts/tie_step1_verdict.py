#!/usr/bin/env python3
"""O16/TIE Step-1 VERDICT — codifies the frozen Step-2 trigger AND so it is EVALUATED, not just specified
(red-team BLOCKER analysis-freeze-trigger / C3). Also enforces the W-consistency the freeze requires
(red-team BLOCKER tie_window_mismatch / B1). Pure analysis (CPU); reads the Step-1 artifacts and writes a
machine-readable verdict that downstream (and a human) consult BEFORE any Step-2 training.

Frozen rule (tie_step1_frozen_meta.json):
  Step-2 (trained TIE selector) runs IFF
    (Step-1 §A.4 TOKEN gate PASSES)  AND  (CI-lower(raw-TIE value-in-top-256) > tau_S=0.50 on >=1 D1 cell)
  with the headline window W=128 (the {64,256} band guard is reported for robustness, not the trigger).
  gate-FAIL => INDETERMINATE (no capability claim). gate-PASS + trigger-FALSE => ship the 4th sharp
  negative (F33); do NOT run Step-2. The M0 license comes from the double-dissociation section.

This script NEVER launches Step-2 — it emits `step2_triggered` (the codified AND) + the verdict label and
inlines them into the artifact, so a downstream step cannot silently train past a non-triggering gate.
Fail-closed: a missing/garbled input exits non-zero.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.analyze_surprise_probe import (  # noqa: E402
    per_trial_probe, _cluster_bootstrap_onesided, _group, TAU_S, D1_QUALIFYING)

FROZEN_BAND = (64, 128, 256)
HEADLINE_W = 128


def _load(path):
    p = path if Path(path).is_absolute() else (ROOT / path)
    if not Path(p).exists():
        raise SystemExit(f"FAIL-CLOSED: required Step-1 artifact missing: {p}")
    return json.loads(Path(p).read_text())


def _records(payload):
    if isinstance(payload, list):
        return payload
    for k in ("records", "per_trial", "trials"):
        if isinstance(payload.get(k), list):
            return payload[k]
    recs = []
    for v in payload.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "task" in v[0]:
            recs.extend(v)
    return recs


def _token_gate_block(gate_meta):
    """Return the Step-1 TOKEN gate block from a run_tie_mine artifact's _meta."""
    arm = gate_meta.get("step1_token_gate_arm")
    g = (gate_meta.get("disjointness_gate") or {})
    return g.get(arm) if arm else None


def value_trigger_per_cell(records):
    """Per D1 cell: CI-lower(value-in-top-256) one-sided (B=2000, cluster=niah_trial, alpha=0.05).
    Returns {cell: {ci_low, mean, n}} and whether ANY D1 cell fires (> tau_S)."""
    out, fires = {}, False
    for (task, ctx), recs in _group(records).items():
        if (task, ctx) not in D1_QUALIFYING:
            continue
        probes = [p for p, _ in (per_trial_probe(r) for r in recs) if p is not None]
        if not probes:
            continue
        mean, lo = _cluster_bootstrap_onesided(probes, "lower")
        cell_fires = bool(lo > TAU_S)
        fires = fires or cell_fires
        out[f"{task}@{ctx}"] = {"value_in_top256_mean": round(mean, 4),
                                "ci_low_1s": round(lo, 4), "fires": cell_fires, "n": len(probes)}
    return out, fires


def main():
    ap = argparse.ArgumentParser(description="O16/TIE Step-1 verdict (codified Step-2 trigger + W-consistency)")
    ap.add_argument("--gate", required=True, help="run_tie_mine gate JSON (token+span §A.4 gates)")
    ap.add_argument("--tie-w128", required=True, help="raw-TIE eval JSON at the headline W=128")
    ap.add_argument("--tie-w64", default=None, help="raw-TIE eval JSON at W=64 (band guard)")
    ap.add_argument("--tie-w256", default=None, help="raw-TIE eval JSON at W=256 (band guard)")
    ap.add_argument("--probe", default=None, help="analyze_surprise_probe JSON (for the M0 dissociation verdict)")
    ap.add_argument("--out", default="paper_results_tie_step1_verdict.json")
    args = ap.parse_args()

    gate = _load(args.gate)
    gate_meta = gate.get("_meta", gate)
    tok_gate = _token_gate_block(gate_meta)
    if tok_gate is None:
        raise SystemExit("FAIL-CLOSED: gate JSON carries no Step-1 token gate block (step1_token_gate_arm).")
    gate_pass = bool(tok_gate.get("gate_pass"))
    gate_W = gate_meta.get("tie_window_W")

    w128 = _load(args.tie_w128)
    w128_W = (w128.get("_meta", {}).get("budgets", {}) or {}).get("haste_tie_window")

    # ── B1 W-consistency (FAIL-CLOSED): the gate window AND the headline raw-TIE window MUST both be the
    #    frozen headline W=128, else the §A.4 gate does not certify the signal the EM was measured on. ──
    if gate_W != HEADLINE_W:
        raise SystemExit(f"FAIL-CLOSED (B1): gate mined at W={gate_W} != frozen headline W={HEADLINE_W}.")
    if w128_W != HEADLINE_W:
        raise SystemExit(f"FAIL-CLOSED (B1): --tie-w128 arm has haste_tie_window={w128_W} != {HEADLINE_W}.")
    band = {"W128": value_trigger_per_cell(_records(w128))}
    band_meta = {"W128": w128_W}
    for tag, path, expect in (("W64", args.tie_w64, 64), ("W256", args.tie_w256, 256)):
        if not path:
            continue
        arm = _load(path)
        w = (arm.get("_meta", {}).get("budgets", {}) or {}).get("haste_tie_window")
        if w != expect:
            raise SystemExit(f"FAIL-CLOSED (B1): --tie-{tag.lower()} arm haste_tie_window={w} != {expect} "
                             f"(band guard must use the frozen {FROZEN_BAND}).")
        band[tag] = value_trigger_per_cell(_records(arm))
        band_meta[tag] = w

    # ── C3 codified trigger AND (headline W=128): gate_pass AND (any D1 cell CI-lower > tau_S). ──
    headline_cells, headline_fires = band["W128"]
    step2_triggered = bool(gate_pass and headline_fires)

    # ── M0 license from the dissociation section (if the probe analysis is supplied). ──
    m0 = None
    if args.probe:
        probe = _load(args.probe)
        d = probe.get("dissociation")
        if isinstance(d, dict):
            m0 = {"m0_licensed_overall": d.get("m0_licensed_overall"),
                  "verdict": d.get("verdict"), "n_d1_clears": d.get("n_d1_clears"),
                  "n_d1_dissociation_cells": d.get("n_d1_dissociation_cells")}

    if not gate_pass:
        verdict = ("INDETERMINATE: the §A.4 token gate FAILED — raw-TIE is not attention/needle-disjoint, "
                   "so it cannot support a capability claim (R3-4). Do NOT run Step-2.")
    elif step2_triggered:
        verdict = ("STEP-2 TRIGGERED: gate PASSED and raw-TIE ranks the value into top-256 (CI-lower > 0.50) "
                   "on >=1 D1 cell — the M0 prior did NOT hold. Run the trained Step-2 (a HUMAN decision; "
                   "this script does not auto-train).")
    else:
        base = ("REFUTED-candidate (the expected 4th sharp negative, F33): gate PASSED + needle-disjoint, "
                "but raw-TIE never ranks the value into top-256 (trigger FALSE) — Step-2 is NOT run.")
        # The M0 (incompressibility) attribution is LICENSED only if the double-dissociation CLEARED
        # (cue fires AND value quiet). Report the honest status — do NOT assert M0 when it was not isolated.
        if m0 is None:
            m0_clause = " (No dissociation arm supplied — M0 attribution not evaluated.)"
        elif m0.get("m0_licensed_overall"):
            m0_clause = (" The double-dissociation CLEARED in every D1 cell → the M0 (incompressibility) "
                         "attribution is LICENSED.")
        else:
            m0_clause = (" The double-dissociation did NOT clear (m0_licensed_overall=False) → M0 is NOT "
                         "isolated; report the WEAKER 'TIE fails on NIAH; M0-vs-range not isolated' (T3-1d). "
                         "Inspect whether the compressible cue itself failed to rank (cue P=0 ⇒ the failure "
                         "is selection-competition / cue-construction, NOT cleanly incompressibility).")
        verdict = base + m0_clause

    out = {
        "_meta": {"experiment": "O16/TIE Step-1 codified verdict (trigger AND + W-consistency)",
                  "frozen_ref": "tie_step1_frozen_meta.json", "tau_S": TAU_S, "headline_W": HEADLINE_W,
                  "gate": args.gate, "tie_w128": args.tie_w128, "tie_w64": args.tie_w64,
                  "tie_w256": args.tie_w256, "probe": args.probe},
        "gate_pass": gate_pass,
        "gate_window_W": gate_W,
        "band_windows": band_meta,
        "headline_trigger_cells": headline_cells,
        "headline_trigger_fires": headline_fires,
        "step2_triggered": step2_triggered,           # the codified AND (gate_pass AND headline_fires)
        "band_guard": {k: v[0] for k, v in band.items()},
        "m0_dissociation": m0,
        "verdict": verdict,
    }
    Path(args.out if Path(args.out).is_absolute() else ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"gate_pass": gate_pass, "step2_triggered": step2_triggered,
                      "m0_licensed_overall": (m0 or {}).get("m0_licensed_overall"),
                      "verdict": verdict}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
