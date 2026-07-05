#!/usr/bin/env python
"""CPU test for the E0/A8 LV-Eval-KPR de-id capacity control (scripts/eval_lveval.py). NO GPU. Covers
_synthetic_replacement (guaranteed != gold, type-aware) + deid_lveval_example (KPR-rename gold in
context+answers+keywords, fail-closed on a lost answer). Run: `python scripts/test_lveval_deid.py`."""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import eval_lveval as L

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


# 1) _synthetic_replacement: always != gold, type-aware (numeric -> same-length number; string -> name)
r_num = L._synthetic_replacement("428913", 0)
check("synthetic_replacement numeric: same length, != gold", len(r_num) == 6 and r_num != "428913" and r_num.isdigit())
r_str = L._synthetic_replacement("Beethoven", 3)
check("synthetic_replacement string: != gold, alphabetic name", r_str != "Beethoven" and any(c.isalpha() for c in r_str))
check("synthetic_replacement deterministic per idx", L._synthetic_replacement("428913", 0) == r_num)

# 2) deid_lveval_example: rename the gold entity in context + answers + keywords (word-bounded)
ctx = "The secret access code of Acme Corp is 428913. The secret access code of Zephyr Ltd is 771002."
ans, kw = ["428913"], ["428913"]
nctx, nans, nkw, ok = L.deid_lveval_example(ctx, ans, kw, 0)
check("deid_lveval: ok True (renamed answer survives in context)", ok is True)
check("deid_lveval: the gold answer is renamed in the context", "428913" not in nctx and nans[0] in nctx)
check("deid_lveval: answers + keywords renamed to the replacement", nans == [nans[0]] and nkw == [nans[0]] and nans[0] != "428913")
check("deid_lveval: the DISTRACTOR's different value is untouched (word-bounded)", "771002" in nctx)

# 3) fail-closed: an empty answer -> ok False (cell non-diagnostic)
_, _, _, ok2 = L.deid_lveval_example("some context", [], [], 0)
check("deid_lveval: empty answer -> ok False (fail-closed)", ok2 is False)

# 4) string entity de-id (multi-word, word-bounded)
ctx2 = "In 1809 the composer Ludwig Beethoven wrote a sonata. A Beethovenian critic praised it."
nctx2, nans2, nkw2, ok3 = L.deid_lveval_example(ctx2, ["Ludwig Beethoven"], ["Ludwig Beethoven"], 2)
check("deid_lveval string: gold phrase renamed, superstring 'Beethovenian' untouched",
      "Ludwig Beethoven" not in nctx2 and "Beethovenian" in nctx2 and ok3)

print(f"\nPASS {n_pass}/{n_pass} LV-Eval-KPR de-id (RT-8) CPU tests.")
