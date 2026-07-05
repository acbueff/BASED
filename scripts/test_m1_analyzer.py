#!/usr/bin/env python3
"""CPU self-test for scripts/analyze_m1_overlap.py — verifies the fail-closed verdict logic
(methods r2 BLOCKERs: coverage enforced, compact-null fail-closed, binary-score + milestone asserts,
vacuous-recovery fail). Crafts tiny synthetic arm JSONs and checks verdict / exit behavior.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
ANALYZER = os.path.join(ROOT, "scripts", "analyze_m1_overlap.py")

# minimal expected universe: ctx 32768, depth 0.5, seed 42, n=2  (plus an in-window cell ctx 4096 depth 0.5)
EXP = ["--expect-ctx", "4096,32768", "--expect-depths", "0.5", "--expect-seeds", "42", "--expect-n", "2"]


def _row(ti, ctx, depth, score, pred, gold="78227"):
    return {"task": "s_niah", "condition": "haste", "ctx_len": ctx, "depth": depth,
            "trial_index": ti, "seed": 42, "score": score, "prediction": pred, "gold": [gold],
            "metric": "exact_match", "corpus": {"dataset_id": "pg19", "split": "test", "background": "pg19",
            "selection_key": f"k{ti}"}}


def _write(tmp, name, overlap, scheme, rows, milestone="M1"):
    p = os.path.join(tmp, name)
    json.dump({"per_trial": rows, "_meta": {"milestone": milestone,
              "budgets": {"haste_selection_overlap": overlap, "haste_position_scheme": scheme}}}, open(p, "w"))
    return p


def _run(tmp, ov0, ov, comp, extra=()):
    out = os.path.join(tmp, "verdict.json")
    r = subprocess.run([PY, ANALYZER, "--overlap0", ov0, "--overlap", ov, "--compact", comp,
                        "--out", out, "--force", *EXP, *extra], capture_output=True, text=True)
    v = json.load(open(out))["verdict"] if os.path.exists(out) and r.returncode == 0 else None
    return r.returncode, v, r.stdout + r.stderr


def main():
    tmp = tempfile.mkdtemp()
    # full universe: ctx{4096,32768} x depth0.5 x seed42 x ti{0,1}. depth0.5@32K ti0 fails in overlap0.
    def universe(d05_32k_scores, d05_32k_preds, inwin_scores=(1, 1)):
        return [_row(0, 4096, 0.5, inwin_scores[0], "78227.x"), _row(1, 4096, 0.5, inwin_scores[1], "78227.x"),
                _row(0, 32768, 0.5, d05_32k_scores[0], d05_32k_preds[0]),
                _row(1, 32768, 0.5, d05_32k_scores[1], d05_32k_preds[1])]
    ok = True

    # 1. clean recovery: overlap0 ti0@32K fails (0, pred drops digit), overlap64 recovers (1, full gold). compact==overlap0.
    base_rows = universe((0, 1), ("8227.x", "78227.x"))
    ov_rows = universe((1, 1), ("78227.x", "78227.x"))
    b = _write(tmp, "b.json", 0, "inherited_rope", base_rows)
    o = _write(tmp, "o.json", 64, "inherited_rope", ov_rows)
    c = _write(tmp, "c.json", 0, "compact", base_rows)  # compact == overlap0 exactly
    rc, v, log = _run(tmp, b, o, c)
    ok &= (rc == 0 and v == "HASTE_CLEARS"); print(f"[1] clean recovery -> {v} (rc={rc})  {'OK' if v=='HASTE_CLEARS' else 'FAIL'}")

    # 2. F26 fail: overlap64 'recovers' score=1 but prediction does NOT contain gold -> not CLEARS.
    ov_bad = universe((1, 1), ("99999.x", "78227.x"))
    o2 = _write(tmp, "o2.json", 64, "inherited_rope", ov_bad)
    rc, v, log = _run(tmp, b, o2, c)
    ok &= (v != "HASTE_CLEARS"); print(f"[2] F26 mechanism fail -> {v}  {'OK' if v!='HASTE_CLEARS' else 'FAIL'}")

    # 3. compact non-null: compact differs from overlap0 -> INDETERMINATE.
    comp_bad = universe((1, 1), ("78227.x", "78227.x"))  # compact 'recovers' -> not a null
    c2 = _write(tmp, "c2.json", 0, "compact", comp_bad)
    rc, v, log = _run(tmp, b, o, c2)
    ok &= (v == "INDETERMINATE"); print(f"[3] compact non-null -> {v}  {'OK' if v=='INDETERMINATE' else 'FAIL'}")

    # 4. missing coverage: drop a cell from overlap0 -> fail-closed INDETERMINATE.
    b_short = _write(tmp, "bs.json", 0, "inherited_rope", base_rows[:-1])
    rc, v, log = _run(tmp, b_short, o, c)
    ok &= (v != "HASTE_CLEARS"); print(f"[4] missing coverage -> {v}  {'OK' if v!='HASTE_CLEARS' else 'FAIL'}")

    # 5. non-binary score -> hard fail-closed (SystemExit nonzero).
    nb = universe((0.5, 1), ("8227.x", "78227.x"))
    bnb = _write(tmp, "bnb.json", 0, "inherited_rope", nb)
    rc, v, log = _run(tmp, bnb, o, c)
    ok &= (rc != 0 and "non-binary" in log); print(f"[5] non-binary score -> rc={rc}  {'OK' if rc!=0 else 'FAIL'}")

    # 6. missing milestone -> hard fail-closed.
    bnm = _write(tmp, "bnm.json", 0, "inherited_rope", base_rows, milestone=None)
    rc, v, log = _run(tmp, bnm, o, c)
    ok &= (rc != 0 and "milestone" in log); print(f"[6] missing M1 stamp -> rc={rc}  {'OK' if rc!=0 else 'FAIL'}")

    # 7. vacuous: overlap0 has NO depth0.5@32K failure -> INDETERMINATE (not a vacuous pass).
    base_nofail = universe((1, 1), ("78227.x", "78227.x"))
    bnf = _write(tmp, "bnf.json", 0, "inherited_rope", base_nofail)
    cnf = _write(tmp, "cnf.json", 0, "compact", base_nofail)
    rc, v, log = _run(tmp, bnf, o, cnf)
    ok &= (v == "INDETERMINATE"); print(f"[7] vacuous (no baseline failure) -> {v}  {'OK' if v=='INDETERMINATE' else 'FAIL'}")

    # 8. compact arm stamped overlap>0 (not the null arm in disguise) -> INDETERMINATE (methods r3 BLOCKER).
    c64 = _write(tmp, "c64.json", 64, "compact", base_rows)
    rc, v, log = _run(tmp, b, o, c64)
    ok &= (v == "INDETERMINATE"); print(f"[8] compact overlap>0 -> {v}  {'OK' if v=='INDETERMINATE' else 'FAIL'}")

    # 9. headline overlap arm != expected N=64 (e.g. the N=32 sensitivity arm) -> not CLEARS (methods r3 MAJOR).
    o32 = _write(tmp, "o32.json", 32, "inherited_rope", ov_rows)
    rc, v, log = _run(tmp, b, o32, c)
    ok &= (v != "HASTE_CLEARS"); print(f"[9] wrong headline overlap (32!=64) -> {v}  {'OK' if v!='HASTE_CLEARS' else 'FAIL'}")

    print("\nM1 ANALYZER FAIL-CLOSED TESTS:", "ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
