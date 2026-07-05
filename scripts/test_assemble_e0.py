#!/usr/bin/env python
"""CPU test for the E0/A8 results assembler (3/3). NO GPU. Synthetic per-trial EM arrays -> assemble ->
derive_axes -> classify, asserting the end-to-end bucket (EARNED / WALL_DEEPER / MEMORIZATION) + the paired
bootstrap CI. Run: `python scripts/test_assemble_e0.py`."""
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import assemble_e0_results as A
import e0_a8_verdict as V

META = json.load(open(os.path.join(A.ROOT, "e0_a8_frozen_meta.json")))
assert META["thresholds"].get("transfer_win_point_min") is not None, "META must be frozen for this test"
n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def _raises(fn):
    try:
        fn(); return False
    except Exception:
        return True


def arr(ones, n=50):
    return [1] * ones + [0] * (n - ones)


REC = ["s_niah@16384", "s_niah@32768", "mk_niah@16384", "mk_niah@32768"]   # >=4 recovery cells
VT = ["vt@16384", "vt@32768"]

# 1) paired bootstrap CI basics
lo, hi, pt = A.paired_bootstrap_ci([1] * 20, [0] * 20)
check("paired_ci: a>>b -> point 1.0, ci_lo > 0", abs(pt - 1.0) < 1e-9 and lo > 0)
lo, hi, pt = A.paired_bootstrap_ci([1, 0] * 10, [1, 0] * 10)
check("paired_ci: a==b -> point 0, ci spans 0", abs(pt) < 1e-9 and lo <= 0 <= hi)
check("paired_ci: mismatched lengths raise", _raises(lambda: A.paired_bootstrap_ci([1], [1, 0])))


def inter(a8, control, vt_a8, vt_blind, a8_deid, bce_only=None, ocq=None):
    return {
        "recovery_cells": REC, "w1_kill_cells": VT, "deid_cells": REC,
        "arms": {
            "a8": {**{c: a8 for c in REC}, **{c: vt_a8 for c in VT}},
            "control": {c: control for c in REC},
            "bce_only": {c: (bce_only or a8) for c in REC},
            "a8_deid": {c: a8_deid for c in REC},
            "needle_blind": {c: vt_blind for c in VT},
            "on_corpus_query": {"probe": ocq if ocq is not None else [0] * 50},
        },
    }


# 2) EARNED: A8 recovers parity (~control), vt transfer WIN (point 0.30 >= 0.215, > floor), de-id clears, control ~0.98
earned = inter(a8=arr(49), control=arr(49), vt_a8=arr(15), vt_blind=arr(0), a8_deid=arr(48))
res = A.assemble(earned, META)
check("EARNED: control_pass True (control ~0.98 >= 0.939)", res["control_pass"] is True)
check("EARNED: assemble -> derive_axes -> classify == EARNED",
      V.classify(**V.derive_axes(res, META)) == "EARNED")
check("EARNED: transfer cell threshold bound to frozen 0.215", res["transfer_cells"][0]["threshold"] == 0.215)

# 3) WALL_DEEPER: A8 fails parity (0.0 vs control 0.98), bce-only also fails, control reproduces, vt at floor, probe fails
wall = inter(a8=arr(0), control=arr(49), vt_a8=arr(0), vt_blind=arr(0), a8_deid=arr(0), bce_only=arr(0), ocq=arr(0))
check("WALL_DEEPER: assemble -> classify == WALL_DEEPER",
      V.classify(**V.derive_axes(A.assemble(wall, META), META)) == "WALL_DEEPER")

# 4) MEMORIZATION: parity ✔ but de-id collapses (0.98 -> 0.0 drop >> 0.15)
memo = inter(a8=arr(49), control=arr(49), vt_a8=arr(15), vt_blind=arr(0), a8_deid=arr(0))
check("MEMORIZATION: parity✔ + de-id fail -> classify == MEMORIZATION",
      V.classify(**V.derive_axes(A.assemble(memo, META), META)) == "MEMORIZATION")

# 5) INDETERMINATE_TRAINING: control does NOT reproduce ~0.989
badctl = inter(a8=arr(49), control=arr(20), vt_a8=arr(15), vt_blind=arr(0), a8_deid=arr(48))
r = A.assemble(badctl, META)
check("INDETERMINATE_TRAINING: control 0.40 < 0.939 -> control_pass False -> classify INDETERMINATE_TRAINING",
      r["control_pass"] is False and V.classify(**V.derive_axes(r, META)) == "INDETERMINATE_TRAINING")

# 6) TRANSFER_WITHOUT_PARITY: parity ✘ (a8 0 vs control 0.98), bce-only ✘, probe ✘, but vt transfer WIN
twp = inter(a8=arr(0), control=arr(49), vt_a8=arr(15), vt_blind=arr(0), a8_deid=arr(0), bce_only=arr(0), ocq=arr(0))
# a8 recovery is 0 but a8 vt is 0.30 -> transfer win; set a8 vt separately: inter uses a8[VT]=vt_a8 (0.30), a8[REC]=0
check("TRANSFER_WITHOUT_PARITY: parity✘ + bce✘ + probe✘ + vt transfer WIN",
      V.classify(**V.derive_axes(A.assemble(twp, META), META)) == "TRANSFER_WITHOUT_PARITY")

# 7) cells_from_ruler: group eval_ruler_official per_trial by task@ctx_len, filter by condition
pt = [{"task": "s_niah", "ctx_len": 16384, "condition": "haste", "score": 1},
      {"task": "s_niah", "ctx_len": 16384, "condition": "haste", "score": 0},
      {"task": "s_niah", "ctx_len": 16384, "condition": "full", "score": 1},   # other condition -> excluded
      {"task": "vt", "ctx_len": 32768, "condition": "haste", "score": 1.0}]
cells = A.cells_from_ruler(pt, condition="haste")
check("cells_from_ruler groups by task@ctx_len + filters condition + rounds score",
      cells == {"s_niah@16384": [1, 0], "vt@32768": [1]})

# 8) FLOORED control (<0.327 on all recovery cells): parity_axis would raise on <4 counted cells, but the
#    node-1 short-circuit returns INDETERMINATE_TRAINING instead of crashing (real-run robustness).
floored_ctl = inter(a8=arr(49), control=arr(0), vt_a8=arr(15), vt_blind=arr(0), a8_deid=arr(48))
rr = A.assemble(floored_ctl, META)
check("floored control (all comparator cells <0.327) -> control_pass False", rr["control_pass"] is False)
check("floored control -> derive_axes does NOT raise; classify == INDETERMINATE_TRAINING",
      V.classify(**V.derive_axes(rr, META)) == "INDETERMINATE_TRAINING")

print(f"\nPASS {n_pass}/{n_pass} assemble_e0 CPU tests.")
