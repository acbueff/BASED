#!/usr/bin/env python
"""CPU test for the E0/A8 de-id / KPR-rename capacity control + the on-corpus-query probe (D6, RT-8/T2-8a).
NO GPU. Covers cpu_tests_required_pre_GPU: "de-id harness: template-strip removes the carrier sentence;
floor-precondition gates the drop." Run: `python scripts/test_deid_capacity.py`.
"""
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "scripts"))
from evaluation.deid_capacity import (
    deid_query, deid_needle, kpr_rename, floor_precondition_ok, deid_cell,
    make_on_corpus_query_probe, vt_needle_blind_query,
)
import e0_a8_verdict as V

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def raises(fn, exc=Exception):
    try:
        fn(); return False
    except exc:
        return True
    except Exception:
        return False


# 1) deid_query strips the {key}
q0 = "What is the special magic Pittsburgh number? The special magic Pittsburgh number is:"
qd = deid_query(q0, "Pittsburgh")
check("deid_query removes the key from the query", "pittsburgh" not in qd.lower() and "marked location" in qd)

# 2) deid_needle (RT-8c): drops the key AND changes the template shape; value survives; fail-closed if value lost
orig_template = "The special magic Pittsburgh number is 42917."
nd, ok = deid_needle(orig_template, "Pittsburgh", "42917")
check("deid_needle: the value survives", ok and "42917" in nd)
check("deid_needle: the key is stripped", "pittsburgh" not in nd.lower())
check("deid_needle RT-8c: the carrier TEMPLATE is changed (not just the key)",
      "special magic" not in nd.lower() and nd.strip() != orig_template)
_, ok2 = deid_needle("x", "Pittsburgh", "42917", generic_carrier="a carrier with no value slot")
check("deid_needle fails closed if the answer value is lost", ok2 is False)

# 3) kpr_rename substitutes the gold entity in context + answers + answer_keywords
ctx = "In 1970 the composer Ludwig Beethoven wrote the piece in Bonn."
ans = ["Ludwig Beethoven"]
kw = ["Beethoven"]
nctx, nans, nkw = kpr_rename(ctx, ans, kw, "Beethoven", "Qarnwell")
check("kpr_rename: entity gone from context", "beethoven" not in nctx.lower() and "Qarnwell" in nctx)
check("kpr_rename: answers + keywords renamed", nans == ["Ludwig Qarnwell"] and nkw == ["Qarnwell"])

# 4) floor precondition (RT-8a)
check("floor_precondition_ok: base EM above floor -> interpretable", floor_precondition_ok(0.30, 0.20) is True)
check("floor_precondition_ok: base EM at/below floor -> non-diagnostic", floor_precondition_ok(0.05, 0.20) is False)

# 5) deid_cell + integration with the verdict's per-cell reduction (a floored cell is EXCLUDED)
above = deid_cell(base_em=0.40, deid_ci_lo=-0.05, deid_ci_hi=0.10, floor=0.20, delta_deid=0.15)  # clears
floored = deid_cell(base_em=0.05, deid_ci_lo=0.25, deid_ci_hi=0.35, floor=0.20, delta_deid=0.15)  # would "fail" but floored
check("deid_cell: above-floor cell flagged above_floor=True", above["above_floor"] is True)
check("deid_cell: floored cell flagged above_floor=False", floored["above_floor"] is False)
check("verdict integration: floored 'fail'-looking cell is EXCLUDED -> axis clears on the above-floor cell",
      V.deid_reduce([above, floored], 0.15) == "clear")
# and a genuine above-floor fail dominates
above_fail = deid_cell(base_em=0.40, deid_ci_lo=0.25, deid_ci_hi=0.35, floor=0.20, delta_deid=0.15)
check("verdict integration: an above-floor genuine fail -> axis 'fail'",
      V.deid_reduce([above, above_fail], 0.15) == "fail")

# 6) on-corpus-query probe (T2-8a)
trial = {"query_ids": [1, 2, 3], "probe_ids": [1, 2, 3], "full_ids": [9, 9, 1, 2, 3]}
probe = make_on_corpus_query_probe(trial, corpus_query_ids=[7, 8])
check("on-corpus-query probe: query/probe swapped to the corpus-distribution query",
      probe["query_ids"] == [7, 8] and probe["probe_ids"] == [7, 8] and probe["_probe"] == "on_corpus_query_T2_8a")
check("on-corpus-query probe: does not mutate the original trial", trial["query_ids"] == [1, 2, 3])
check("on-corpus-query probe: empty corpus query RAISES", raises(lambda: make_on_corpus_query_probe(trial, []), ValueError))

# 7) vt needle-blind floor arm
vtq = "What is the value of V7? The value of V7 is:"
vbq = vt_needle_blind_query(vtq, ["V1", "V7", "V13"])
check("vt_needle_blind_query strips variable names", "V7" not in vbq and "target variable" in vbq)

# 8) D6-2 word boundaries: renaming 'Bonn' must NOT corrupt the superstring 'Bonnet'
nctx2, _, _ = kpr_rename("The Bonnet shop in Bonn sold hats.", ["x"], ["x"], "Bonn", "Qarnwell")
check("kpr_rename D6-2: superstring 'Bonnet' NOT corrupted; standalone 'Bonn' renamed",
      "Bonnet" in nctx2 and "Qarnwell" in nctx2 and "in Bonn " not in nctx2)
check("deid_query D6-2: word-bounded key strip does not touch superstrings",
      "Pittsburgher" in deid_query("A Pittsburgher near Pittsburgh today.", "Pittsburgh"))

# 9) D6-3: a valid=False de-id cell (answer lost) is excluded by deid_reduce -> nondiagnostic
cell_bad = deid_cell(base_em=0.40, deid_ci_lo=0.25, deid_ci_hi=0.35, floor=0.20, delta_deid=0.15, valid=False)
check("deid_cell carries valid flag", cell_bad["valid"] is False)
check("deid_reduce excludes a valid=False (broken de-id) cell -> nondiagnostic (D6-3)",
      V.deid_reduce([cell_bad], 0.15) == "nondiagnostic")

print(f"\nPASS {n_pass}/{n_pass} de-id capacity / on-corpus-query (D6) CPU tests.")
