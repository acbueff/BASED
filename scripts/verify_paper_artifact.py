#!/usr/bin/env python3
"""Verify a HASTE eval artifact meets the paper-grade contract — reproducible from the JSON alone.

Checks, for any artifact written by eval_ruler_official.py / eval_lveval.py / eval_babilong.py
(or W1):
  1. `_meta` carries every required provenance field (DEC9).
  2. a non-empty `per_trial` array is present and every record has the required fields.
  3. every saved aggregate in `results` RE-DERIVES from the saved `per_trial` array (the F19/DEC10
     "summary drifted from the array" guard).
  4. (BABILong) the dual-background stamp is present and every condition carries BOTH backgrounds.

Usage:
    python scripts/verify_paper_artifact.py <artifact.json> [<artifact2.json> ...]
Exit code 0 if all pass, 1 otherwise — usable as a CI / pre-run gate.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.paper_artifact import (
    REQUIRED_META_FIELDS, REQUIRED_TRIAL_FIELDS, rederive_check,
    assert_trials_complete, assert_provenance_coverage, assert_meta_complete,
    assert_disjointness_gate, assert_trained_selector_gate, assert_headline_admissible,
)


def _group_keys(payload):
    """The grouping the writer actually used (recorded in _meta), else a best-effort inference."""
    recorded = payload.get("_meta", {}).get("aggregate_group_keys")
    if recorded:
        return tuple(recorded)
    per_trial = payload.get("per_trial", [])
    if not per_trial:
        return ("ctx_len",)
    keys = [k for k in ("background", "hops", "tier", "ctx_len") if k in per_trial[0]]
    return tuple(keys) or ("ctx_len",)


def verify(path):
    problems = []
    payload = json.loads(Path(path).read_text())

    meta = payload.get("_meta", {})
    per_trial = payload.get("per_trial", [])
    # Dual-background (BABILong) artifacts must also carry the `dual_background` meta block.
    is_dual_bg = bool(per_trial) and "background" in per_trial[0]
    meta_extra = ("dual_background",) if is_dual_bg else ()
    # Reuse the writer's strict validator (non-empty backend strings, budgets shape, …) so the gate
    # can't be looser than write_artifact (REV_2026-06-23_01__r2 F3).
    try:
        assert_meta_complete(meta, extra_required=meta_extra)
    except ValueError as e:
        problems.append(f"_meta: {e}")

    # §A.4 disjointness gate (DEC15): a generic-HEADLINE arm must carry a passing gate stamp.
    # No-op when no generic_headline_arms are declared (dormant until M3).
    try:
        assert_disjointness_gate(meta)
    except ValueError as e:
        problems.append(f"§A.4 disjointness gate: {e}")

    # R4-4 (round-3 panel): if a POST-TRAINING trained-selector gate is stamped (headline M3a artifact),
    # machine-check its SHAPE too. No-op when absent. The verifier checks BOTH gates.
    try:
        assert_trained_selector_gate(meta)
    except ValueError as e:
        problems.append(f"§A.4 trained-selector gate: {e}")

    # R5-1 (round-4 panel): a DOWNSTREAM-GENERIC HEADLINE artifact must carry the FULL passing chain —
    # headline_admissible AND mining_gate_pass AND trained_gate_pass AND a shape-valid trained_selector_gate.
    # Closes the hole where assert_trained_selector_gate returns early (no-op) on a NONE/failed trained gate
    # so a headline-marked artifact with no admissibility passed verification. No-op for non-headline JSONs.
    try:
        assert_headline_admissible(meta)
    except ValueError as e:
        problems.append(f"R5-1 headline admissibility: {e}")

    # M1 (DEC15) fail-closed overlap/position-scheme stamp: an M1 RULER artifact must self-identify its
    # arm so the code→JSON→verdict chain can't be broken by a missing/wrong stamp. No-op for non-M1 JSONs.
    if meta.get("milestone") == "M1":
        b = meta.get("budgets", {})
        ov = b.get("haste_selection_overlap")
        if not isinstance(ov, int) or ov not in (0, 16, 32, 64):
            problems.append(f"M1 stamp: _meta.budgets.haste_selection_overlap must be int in "
                            f"{{0,16,32,64}}, got {ov!r}")
        if not b.get("haste_position_scheme"):
            problems.append("M1 stamp: _meta.budgets.haste_position_scheme missing")

    # O16/TIE stamp checks (red-team B3/C1/E2) — keyed on haste_strategy so they fire regardless of the
    # milestone tag. A TIE eval artifact MUST carry a banded window in the FROZEN band {64,128,256}
    # (T2-4; an off-band W is a pre-registration violation), and a dissociation artifact MUST carry the
    # cue spans the M0 conjunction reads.
    b = meta.get("budgets", {})
    if b.get("haste_strategy") == "tie":
        w = b.get("haste_tie_window")
        if not isinstance(w, int) or w not in (64, 128, 256):
            problems.append(f"O16 stamp: _meta.budgets.haste_tie_window must be int in the frozen band "
                            f"{{64,128,256}} for --strategy tie, got {w!r}")
    diss = meta.get("dissociation")
    if isinstance(diss, dict) and diss.get("enabled"):
        niah = [r for r in per_trial if str(r.get("task", "")).endswith("niah")]
        if niah and not any("answer_cue_spans" in r for r in niah):
            problems.append("O16 dissociation stamp: _meta.dissociation.enabled but NO NIAH per_trial "
                            "record carries answer_cue_spans (the M0 conjunction would be unmeasurable)")

    if not per_trial:
        problems.append("per_trial array is empty or absent")
    else:
        # Field + nested-corpus completeness (fail-closed validator, reused so it can't drift).
        try:
            assert_trials_complete(per_trial)
        except ValueError as e:
            problems.append(f"per_trial completeness: {e}")
        # Backend + per-method budget coverage for every emitted condition.
        try:
            assert_provenance_coverage(per_trial, meta)
        except ValueError as e:
            problems.append(f"provenance coverage: {e}")

    gk = _group_keys(payload)
    ok, agg_problems = rederive_check(payload, group_keys=gk)
    if not ok:
        problems.append(f"aggregate re-derivation FAILED (group_keys={gk}): {agg_problems}")

    # Dual-background invariant (BABILong artifacts).
    if "background" in (per_trial[0] if per_trial else {}):
        by_cond = {}
        for r in per_trial:
            by_cond.setdefault(r["condition"], set()).add(r["background"])
        labels = set()
        for bgs in by_cond.values():
            labels |= bgs
        if len(labels) < 2:
            problems.append(f"dual-background contract: only background(s) {sorted(labels)} present")
        for cond, bgs in by_cond.items():
            if bgs != labels:
                problems.append(f"dual-background: condition '{cond}' missing {sorted(labels - bgs)}")

    return problems


def main():
    paths = sys.argv[1:]
    if not paths:
        print("usage: verify_paper_artifact.py <artifact.json> [...]")
        raise SystemExit(2)
    all_ok = True
    for path in paths:
        problems = verify(path)
        if problems:
            all_ok = False
            print(f"✗ {path}")
            for p in problems:
                print(f"    - {p}")
        else:
            print(f"✓ {path}  (per_trial + _meta complete; aggregates re-derive)")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
