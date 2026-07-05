#!/usr/bin/env python
"""CPU test for scripts/e0_a8_verdict.py — the ORDERED verdict tree (DEC20/O20). NO GPU.

Covers cpu_tests_required_pre_GPU #6: the ordered tree is exhaustive + mutually exclusive on a
synthetic grid over all 6 axes (deid_capacity ternary); + the axis-derivation helpers, the freeze
fail-closed check, and one representative state per bucket. Run: `python scripts/test_e0_verdict.py`.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
import e0_a8_verdict as V

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
META = json.load(open(os.path.join(ROOT, "e0_a8_frozen_meta.json")))

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def _raises(fn, exc=Exception):
    try:
        fn()
        return False
    except exc:
        return True
    except Exception:
        return False


# 1) MECE self-test (the load-bearing test #6)
n, seen = V.self_test(META)
check("self-test: 128/128 combos classified, MECE (4-valued de-id) + tree bound to frozen meta", n == 128)
check("self-test: all 9 buckets reachable", set(seen) == set(V.BUCKETS))
check("classify: nondiagnostic de-id on a parity-pass -> INDETERMINATE_CAPACITY (RT-8a, not EARNED)",
      V.classify(True, True, True, "nondiagnostic", True, False) == "INDETERMINATE_CAPACITY")

# 2) one representative state per bucket (the ordered-tree branches)
cases = {
    # control fails -> nothing else matters
    "INDETERMINATE_TRAINING": dict(control_pass=False, headline_parity=True, bce_only_parity=True,
                                   deid_capacity="clear", transfer_win=True, on_corpus_query_probe=True),
    # parity pass -> de-id branch
    "MEMORIZATION":           dict(control_pass=True, headline_parity=True, bce_only_parity=True,
                                   deid_capacity="fail", transfer_win=True, on_corpus_query_probe=True),
    "INDETERMINATE_CAPACITY": dict(control_pass=True, headline_parity=True, bce_only_parity=True,
                                   deid_capacity="straddle", transfer_win=True, on_corpus_query_probe=True),
    "EARNED":                 dict(control_pass=True, headline_parity=True, bce_only_parity=True,
                                   deid_capacity="clear", transfer_win=True, on_corpus_query_probe=False),
    "RECOVERS_BUT_NIAH_BOUND":dict(control_pass=True, headline_parity=True, bce_only_parity=True,
                                   deid_capacity="clear", transfer_win=False, on_corpus_query_probe=False),
    # parity fail -> margin / probe / transfer branch
    "MARGIN_INDETERMINATE":   dict(control_pass=True, headline_parity=False, bce_only_parity=True,
                                   deid_capacity="clear", transfer_win=False, on_corpus_query_probe=False),
    "INDETERMINATE_TRANSFER": dict(control_pass=True, headline_parity=False, bce_only_parity=False,
                                   deid_capacity="clear", transfer_win=True, on_corpus_query_probe=True),
    "TRANSFER_WITHOUT_PARITY":dict(control_pass=True, headline_parity=False, bce_only_parity=False,
                                   deid_capacity="clear", transfer_win=True, on_corpus_query_probe=False),
    "WALL_DEEPER":            dict(control_pass=True, headline_parity=False, bce_only_parity=False,
                                   deid_capacity="clear", transfer_win=False, on_corpus_query_probe=False),
}
for bucket, state in cases.items():
    check(f"branch -> {bucket}", V.classify(**state) == bucket)

# 3) determinism + first-match-wins dominance
check("control-fail dominates (INDETERMINATE_TRAINING regardless of the rest)",
      all(V.classify(False, hp, bp, dc, tw, pr) == "INDETERMINATE_TRAINING"
          for hp in (True, False) for bp in (True, False) for dc in V.DEID_VALUES
          for tw in (True, False) for pr in (True, False)))
check("de-id FAIL dominates transfer on a parity-pass (MEMORIZATION for transfer_win in {T,F})",
      V.classify(True, True, True, "fail", True, True) == "MEMORIZATION"
      and V.classify(True, True, True, "fail", False, False) == "MEMORIZATION")
check("bad deid_capacity raises",
      _raises(lambda: V.classify(True, True, True, "maybe", True, True)))

# 4) axis-derivation helpers
check("parity_axis PASS (all cells >= -delta, legacy floats)", V.parity_axis([-0.02, 0.01, 0.0, 0.03], 0.05) is True)
check("parity_axis FAIL (one cell below -delta)", V.parity_axis([-0.02, -0.20, 0.0, 0.03], 0.05) is False)
check("parity_axis raises with <4 counted cells", _raises(lambda: V.parity_axis([0.0, 0.0, 0.0], 0.05)))
# F2: dict cells gated on the comparator floor (0.327) — a floored-comparator cell is DROPPED (non-diagnostic)
check("parity_axis drops comparator-floored cells (F2) -> too few counted -> raises",
      _raises(lambda: V.parity_axis(
          [{"ci_lower": 0.0, "comparator_em": 0.10}, {"ci_lower": 0.0, "comparator_em": 0.20},
           {"ci_lower": 0.0, "comparator_em": 0.5}, {"ci_lower": 0.0, "comparator_em": 0.6}], 0.05)))
check("parity_axis PASS on >=4 comparator-non-floored dict cells",
      V.parity_axis([{"ci_lower": -0.01, "comparator_em": 0.9}] * 4, 0.05) is True)
check("deid_cell_axis fail/clear/straddle", V.deid_cell_axis(0.20, 0.30, 0.15) == "fail"
      and V.deid_cell_axis(-0.05, 0.10, 0.15) == "clear" and V.deid_cell_axis(0.05, 0.25, 0.15) == "straddle")
check("deid_reduce worst-cell = fail dominates",
      V.deid_reduce([{"ci_lo": -0.05, "ci_hi": 0.10, "above_floor": True},
                     {"ci_lo": 0.20, "ci_hi": 0.30, "above_floor": True}], 0.15) == "fail")
check("deid_reduce excludes floored cells (clears on the above-floor one)",
      V.deid_reduce([{"ci_lo": 0.20, "ci_hi": 0.30, "above_floor": False},
                     {"ci_lo": -0.05, "ci_hi": 0.10, "above_floor": True}], 0.15) == "clear")
# BLOCKER D1-3/F1: no diagnostic cell -> 'nondiagnostic' (NOT 'clear' -> NOT EARNED)
check("deid_reduce empty -> nondiagnostic (D1-3)", V.deid_reduce([], 0.15) == "nondiagnostic")
check("deid_reduce all-floored -> nondiagnostic (D1-3)",
      V.deid_reduce([{"ci_lo": 0.2, "ci_hi": 0.3, "above_floor": False}], 0.15) == "nondiagnostic")
# D6-3: a cell whose de-id LOST the answer (valid=False) is excluded
check("deid_reduce excludes valid=False cells (D6-3)",
      V.deid_reduce([{"ci_lo": -0.05, "ci_hi": 0.10, "above_floor": True, "valid": False}], 0.15) == "nondiagnostic")
check("transfer_win_cell needs ci_lo>0 AND point>=threshold",
      V.transfer_win_cell(0.03, 0.25, 0.215) is True
      and V.transfer_win_cell(-0.01, 0.25, 0.215) is False
      and V.transfer_win_cell(0.03, 0.10, 0.215) is False)

# 5) freeze fail-closed. NB the committed META is now FROZEN (bfe2ae1) -> clean; build an UNFROZEN copy to
#    verify detection, and confirm the committed frozen META is clean. (Test is freeze-state-agnostic.)
def _unfreeze(m):
    p = json.loads(json.dumps(m))
    p["thresholds"].pop("transfer_win_point_min", None)
    p["battery_RT1_optionA"]["W1_KILL_tier_construction_disjoint"]["win_bar"] = \
        "point >= a PINNED threshold, e.g. 0.5*0.43, quote before freeze"
    return p
UNFROZEN = _unfreeze(META)
offenders = V.check_freeze(UNFROZEN)
check("freeze detects surviving placeholders on an UNFROZEN meta (fail-closed works)", len(offenders) > 0)
check("freeze offenders include the binding transfer numeric (D1-2)",
      any("transfer_win_point_min" in o[0] for o in offenders))
FROZEN = META    # the committed meta is frozen (transfer_win_point_min pinned + no placeholders)
check("freeze clean once every field + the binding numeric is committed", V.check_freeze(FROZEN) == [])

# 6) end-to-end derive_axes -> classify (against a FROZEN meta; the transfer bar binds from the meta, not results)
def res_base(**over):
    r = dict(control_pass=True,
             headline_parity_cells=[{"ci_lower": -0.01, "comparator_em": 0.9}] * 4,   # comparator non-floored
             bce_only_parity_cells=[{"ci_lower": -0.02, "comparator_em": 0.9}] * 4,
             deid_cells=[{"ci_lo": -0.05, "ci_hi": 0.10, "above_floor": True, "valid": True}],
             transfer_cells=[{"ci_lo": 0.03, "point": 0.25, "threshold": 0.215}],
             on_corpus_query_probe_pass=False)
    r.update(over); return r
check("derive_axes+classify -> EARNED on a synthetic clean run (transfer bar from frozen meta)",
      V.classify(**V.derive_axes(res_base(), FROZEN)) == "EARNED")
# BLOCKER D1-3 end-to-end: a parity-pass run whose de-id control never ran -> INDETERMINATE_CAPACITY, NOT EARNED
check("derive_axes+classify: empty deid_cells on a parity-pass -> INDETERMINATE_CAPACITY (not EARNED)",
      V.classify(**V.derive_axes(res_base(deid_cells=[]), FROZEN)) == "INDETERMINATE_CAPACITY")
# BLOCKER D1-2 end-to-end: a results transfer threshold disagreeing with the frozen numeric fails closed
check("derive_axes fails closed on a transfer threshold that disagrees with the frozen numeric (D1-2)",
      _raises(lambda: V.derive_axes(res_base(transfer_cells=[{"ci_lo": 0.03, "point": 0.25, "threshold": 0.10}]), FROZEN), SystemExit))
# D1-2: an UNFROZEN meta (no transfer_win_point_min) fails closed in derive_axes
check("derive_axes fails closed against an UNFROZEN meta (no transfer_win_point_min)",
      _raises(lambda: V.derive_axes(res_base(), UNFROZEN), SystemExit))

print(f"\nPASS {n_pass}/{n_pass} e0_a8_verdict CPU tests.")
