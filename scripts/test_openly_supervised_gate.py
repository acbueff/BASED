#!/usr/bin/env python
"""CPU test for the DEC20/RT-3 --openly-supervised discipline shift. NO GPU.

Covers cpu_tests_required_pre_GPU: "--openly-supervised: §A.4 runs, stamps Δρ, does NOT raise SystemExit;
the label-free kill path UNCHANGED." Tests both enforcement points:
  - evaluation.paper_artifact.assert_headline_admissible (the verifier)
  - scripts.train_downstream_selector.enforce_headline_admissible (the trainer)
Run: `python scripts/test_openly_supervised_gate.py`.
"""
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evaluation.paper_artifact import assert_headline_admissible, DISJOINTNESS_ANCHORS
from scripts.train_downstream_selector import enforce_headline_admissible, assert_openly_supervised_ok

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def raises(fn, exc=Exception):
    try:
        fn()
        return False
    except exc:
        return True
    except Exception:
        return False


# A valid DESCRIPTIVE trained-selector gate block: gate_pass=False, internally consistent
# (needle_supervised_target 0.46 >= 0.3 threshold -> derived pass False). This is the EXPECTED shape for
# an openly-supervised leg (it is ALLOWED to correlate with the needle anchor — that is the point).
DESC_GATE_FAIL = {
    "spearman_upper_ci": {a: (0.46 if a == "needle_supervised_target" else 0.12) for a in DISJOINTNESS_ANCHORS},
    "threshold": 0.3, "gate_pass": False, "n_chunks": 200, "n_spans": 6000,
}

# ── the verifier (assert_headline_admissible) ──────────────────────────────────────────────────────
# 1) openly-supervised + no label-free claim + a descriptive (gate-FAIL) block -> EXEMPT (no raise)
check("openly_supervised gate-FAIL is descriptive (verifier does NOT raise)",
      not raises(lambda: assert_headline_admissible(
          {"openly_supervised": True, "label_free_claim": False, "trained_selector_gate": DESC_GATE_FAIL})))

# 2) openly-supervised that ALSO claims label-free -> RAISES (DEC15 symmetric clause; carve-out not exploitable)
check("openly_supervised + label_free_claim=True RAISES (mutual exclusivity)",
      raises(lambda: assert_headline_admissible(
          {"openly_supervised": True, "label_free_claim": True, "trained_selector_gate": DESC_GATE_FAIL}), ValueError))

# 3) openly-supervised but MISSING the descriptive Δρ block -> RAISES (provenance still required)
check("openly_supervised without a trained_selector_gate block RAISES",
      raises(lambda: assert_headline_admissible(
          {"openly_supervised": True, "label_free_claim": False}), ValueError))

# 4) LABEL-FREE path UNCHANGED: a label-free headline (no openly_supervised marker) with gate-FAIL still RAISES
check("label-free headline gate-FAIL still RAISES (kill path unchanged)",
      raises(lambda: assert_headline_admissible(
          {"headline_seed": 137, "headline_admissible": False,
           "mining_gate_pass": False, "trained_gate_pass": False,
           "trained_selector_gate": DESC_GATE_FAIL}), ValueError))

# 5) a non-headline, non-supervised artifact is still exempt (no markers) -> no raise
check("plain non-headline artifact is exempt (unchanged)",
      not raises(lambda: assert_headline_admissible({"some_other": 1})))

# ── the trainer (enforce_headline_admissible) ──────────────────────────────────────────────────────
# 6) openly-supervised non-admissible headline -> NO raise (§A.4 is descriptive, artifact kept)
check("enforce: openly_supervised non-admissible headline does NOT raise",
      not raises(lambda: enforce_headline_admissible(
          is_headline_run=True, headline_admissible=False, mining_pass=False,
          trained_gate={"gate_pass": False}, artifact_paths=(), openly_supervised=True)))

# 7) LABEL-FREE path UNCHANGED: non-admissible headline WITHOUT the flag -> RAISES SystemExit
check("enforce: label-free non-admissible headline RAISES SystemExit (kill path unchanged)",
      raises(lambda: enforce_headline_admissible(
          is_headline_run=True, headline_admissible=False, mining_pass=False,
          trained_gate={"gate_pass": False}, artifact_paths=(), openly_supervised=False), SystemExit))

# 8) enforce is a no-op for an admissible / non-headline run (both paths), regardless of the flag
check("enforce: admissible headline is a no-op (both flag states)",
      not raises(lambda: enforce_headline_admissible(True, True, True, {"gate_pass": True}, (), False))
      and not raises(lambda: enforce_headline_admissible(False, False, False, None, (), False)))

# ── the interlock (D2-1/D2-3): the carve-out is not exploitable by a label-free leg ─────────────────
check("interlock: --openly-supervised + label-free target 'tie' RAISES (D2-1)",
      raises(lambda: assert_openly_supervised_ok(True, "tie", True), SystemExit))
check("interlock: --openly-supervised + label-free target 'downstream_delta' RAISES (D2-1)",
      raises(lambda: assert_openly_supervised_ok(True, "downstream_delta", True), SystemExit))
check("interlock: --openly-supervised without --all-seeds RAISES (D2-3, headline claim needs 3 seeds)",
      raises(lambda: assert_openly_supervised_ok(True, "hard_negative", False), SystemExit))
check("interlock: --openly-supervised + hard_negative + all-seeds is OK (A8)",
      not raises(lambda: assert_openly_supervised_ok(True, "hard_negative", True)))
check("interlock: no-op when the flag is off (label-free target allowed without the flag)",
      not raises(lambda: assert_openly_supervised_ok(False, "tie", False)))

print(f"\nPASS {n_pass}/{n_pass} openly-supervised (DEC20/RT-3) CPU tests.")
