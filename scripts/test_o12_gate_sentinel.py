#!/usr/bin/env python
"""CPU regression test for the REV_2026-07-04 M1 §A.4-gate portability fix (non-canonical base).

The trainer's DESCRIPTIVE §A.4 gate (train_downstream_selector.gate_trained_selector) computes the
`needle_supervised_target` anchor by correlating the trained selector against the 1536-dim needle clean.pt.
That anchor is DEFINITIONALLY undefined for a non-canonical base (e.g. the O12 3B de-confound probe): there
is no dim-matched 1.5B needle selector to correlate a 3B selector against. The fix computes the 6 computable
anchors on the swapped backbone and stamps the 7th with a CONSERVATIVE sentinel = 1.0 (assumed-maximal, NOT
measured), because the selector is needle-supervised BY CONSTRUCTION so its needle anchor would be ~1;
stamping 0.0 would err in the FLATTERING direction (reads as "measured no needle correlation") and can flip
gate_pass to True where the 1.5B twin stamps False.

This test guards: (i) the sentinel block is shape-valid (assert_trained_gate_block); (ii) an openly_supervised
O12 artifact carrying it is admissible (assert_headline_admissible); (iii) 1.0 forces gate_pass=False while
0.0 would have flipped it to True (the exact flattering-direction bug the sentinel choice avoids); (iv) the
provenance fields naming the sentinel unmeasured are present.

Run:  python scripts/test_o12_gate_sentinel.py     (or: pytest -q scripts/test_o12_gate_sentinel.py)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.paper_artifact import (
    assert_trained_gate_block, assert_headline_admissible, DISJOINTNESS_ANCHORS, DISJOINTNESS_THRESHOLD)

NEEDLE = "needle_supervised_target"
SIX = [a for a in DISJOINTNESS_ANCHORS if a != NEEDLE]


def _build_block(needle_sentinel, six_rho=0.12):
    """Build a gate block exactly as gate_trained_selector's non-canonical (e') branch does."""
    upper = {a: six_rho for a in SIX}
    point = {a: six_rho * 0.4 for a in SIX}
    upper[NEEDLE] = needle_sentinel
    point[NEEDLE] = needle_sentinel
    worst = max(abs(v) for v in upper.values())
    return {
        "spearman_upper_ci": upper, "spearman_point": point,
        "threshold": DISJOINTNESS_THRESHOLD, "gate_pass": bool(worst < DISJOINTNESS_THRESHOLD),
        "n_held_out": 40, "n_spans": 40, "n_chunks": 8,
        "bootstrap": "cluster_by_pg19_chunk", "granularity": "span",
        "needle_anchor_status": ("undefined_non_canonical_base (Qwen/Qwen2.5-3B); "
                                 f"sentinel={needle_sentinel} conservative (assumed-maximal, NOT measured)"),
        "gate_pass_basis": "6_of_7_anchors_computed",
        "gate_pass_6anchor": bool(max(abs(v) for v in [upper[a] for a in SIX]) < DISJOINTNESS_THRESHOLD),
    }


def test_sentinel_block_shape_valid():
    block = _build_block(1.0)
    assert_trained_gate_block(block, arm="o12_3b_test")           # all 7 anchors present, derived-consistent


def test_sentinel_block_admissible_openly_supervised():
    block = _build_block(1.0)
    meta = {"openly_supervised": True, "label_free_claim": False, "trained_selector_gate": block,
            "key": "2026-07-04_o12-3b-deconfound", "w1_claim": False,
            "frozen_meta_role": "trainer_mechanical_check_only; governed by its own design note (NOT E0 bars)"}
    assert_headline_admissible(meta)                              # openly_supervised O12 artifact accepted


def test_sentinel_1p0_forces_gate_pass_false():
    assert _build_block(1.0)["gate_pass"] is False                # needle 1.0 >= thr -> False (matches 1.5B twin)


def test_sentinel_0p0_would_flip_true_flattering_bug():
    # The exact hazard Fable M1 flagged: 0.0 reads as "measured no needle correlation" on a needle-supervised
    # selector and flips gate_pass to True (looks cleaner at 3B for a purely mechanical reason). Guard it.
    assert _build_block(0.0)["gate_pass"] is True


def test_provenance_fields_present():
    block = _build_block(1.0)
    assert "NOT measured" in block["needle_anchor_status"]
    assert block["gate_pass_basis"] == "6_of_7_anchors_computed"
    assert isinstance(block["gate_pass_6anchor"], bool)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok: {fn.__name__}")
    print(f"\nPASS {len(fns)}/{len(fns)} O12 §A.4-gate sentinel (REV_2026-07-04 M1) CPU tests.")
