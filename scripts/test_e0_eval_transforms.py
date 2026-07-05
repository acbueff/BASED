#!/usr/bin/env python
"""CPU test for the E0/A8 (DEC20) eval-script trial transforms in scripts/eval_ruler_official.py:
the RT-8c de-id CAPACITY-control transform (deid_s_niah_trial) + the vt needle-blind FLOOR-arm transform
(vt_needle_blind_trial). NO GPU (pure trial->trial reconstruction with a mock tokenizer). The query-aware
run_haste h_q threading is validated by the GPU-smoke; this covers the CPU-testable structure.
Run: `python scripts/test_e0_eval_transforms.py`.
"""
import os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import eval_ruler_official as E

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


class MockTok:
    """Whitespace word-split tokenizer: each distinct token gets a stable id; decode is exact."""
    def __init__(self):
        self.v, self.inv = {}, {}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            if w not in self.v:
                i = len(self.v) + 1
                self.v[w], self.inv[i] = i, w
            ids.append(self.v[w])
        return ids

    def decode(self, ids):
        return " ".join(self.inv.get(int(i), "?") for i in ids)


tok = MockTok()

# ── an s_niah trial built consistently with the mock tokenizer ──────────────────────────────────────
city, number = "Tokyo", "12345"
needle = f"The special magic {city} number is: {number}."
query = f"What is the special magic {city} number? The special magic {city} number is: "
needle_ids = tok.encode(needle)
query_ids = tok.encode(query)
haystack = tok.encode("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu")
insert = 4
ctx = haystack[:insert] + needle_ids + haystack[insert:]
s_trial = {
    "full_ids": ctx + query_ids, "query_ids": query_ids,
    "ctx_len": len(ctx), "depth": 0.5, "answers": [number], "task": "s_niah",
    "meta": {"city": city, "number": number},
    "selection": {"needle_span": [insert, insert + len(needle_ids)]},
}

dt, valid = E.deid_s_niah_trial(s_trial, tok)
dq_text = tok.decode(dt["query_ids"])
# The de-id CONTEXT (the haystack+carrier, excluding the query tail) is where a head could TEMPLATE-match a
# needle; that is what RT-8c strips. The query is only h_q, so it retains its own phrasing minus the key.
from evaluation.deid_capacity import deid_needle as _dn
deid_nids = tok.encode(_dn(needle, city, number)[0])
expected_ctx = ctx[:insert] + deid_nids + ctx[insert + len(needle_ids):]
dctx_text = tok.decode(expected_ctx)
check("deid_s_niah: valid True (value survived)", valid is True and dt["meta"]["deid_valid"] is True)
check("deid_s_niah: the {city} key is stripped from the query", city not in dq_text and "marked location" in dq_text)
check("deid_s_niah: the value survives in the de-id context", number in dctx_text)
check("deid_s_niah: the {city} key is stripped from the de-id context", city not in dctx_text)
check("deid_s_niah RT-8c: the needle carrier TEMPLATE is gone from the CONTEXT (not just the key)",
      "special" not in dctx_text and "magic" not in dctx_text)
# structural: full_ids == de-id ctx (needle span swapped) + de-id query; needle_span updated to the new len.
check("deid_s_niah: full_ids == de-id(ctx) + de-id(query)", dt["full_ids"] == expected_ctx + dt["query_ids"])
check("deid_s_niah: needle_span updated to the de-id carrier length",
      dt["selection"]["needle_span"] == [insert, insert + len(deid_nids)])
check("deid_s_niah: query_ids replaced by the de-id query", dt["query_ids"] != query_ids)
check("deid_s_niah: pairing preserved — answers/meta.number/task unchanged",
      dt["answers"] == [number] and dt["meta"]["number"] == number and dt["task"] == "s_niah")

# fail-closed: the de-id validity flows from deid_needle's `ok` (value must survive the carrier). A carrier
# with no value slot -> ok False -> deid_s_niah_trial would set deid_valid False (assembler excludes the cell).
from evaluation.deid_capacity import deid_needle
_, ok_lost = deid_needle("x", city, "99999", generic_carrier="carrier with NO value slot")
check("deid_needle fail-closed: value lost -> ok False (drives deid_valid False, cell non-diagnostic)",
      ok_lost is False)

# s_niah-only guard
check("deid_s_niah_trial raises on a non-s_niah trial",
      raises(lambda: E.deid_s_niah_trial({**s_trial, "task": "mk_niah"}, tok), AssertionError))

# ── vt needle-blind FLOOR arm ─────────────────────────────────────────────────────────────────────
tv, var_names = "V7", ["V1", "V7", "V13"]
vt_query = f"What is the value of {tv}? The value of {tv} is: "
vt_qids = tok.encode(vt_query)
vt_ctx = tok.encode("VAR V1 = 44444 VAR V7 = V1 VAR V13 = V7 and some filler words here")
vt_trial = {
    "full_ids": vt_ctx + vt_qids, "query_ids": vt_qids, "ctx_len": len(vt_ctx),
    "depth": -1, "answers": ["44444"], "task": "vt",
    "meta": {"chain_len": 3, "target_var": tv, "var_names": var_names},
    "selection": {},
}
vb = E.vt_needle_blind_trial(vt_trial, tok)
vbq_text = tok.decode(vb["query_ids"])
check("vt_needle_blind: target var stripped from the query", tv not in vbq_text and "target variable" in vbq_text)
check("vt_needle_blind: full_ids == ctx + blind query", vb["full_ids"] == vt_ctx + vb["query_ids"])
check("vt_needle_blind: meta flagged", vb["meta"].get("vt_needle_blind") is True)
check("vt_needle_blind: answers/ctx preserved (pairing)", vb["answers"] == ["44444"])
check("vt_needle_blind_trial raises on a non-vt trial",
      raises(lambda: E.vt_needle_blind_trial({**vt_trial, "task": "s_niah"}, tok), AssertionError))

print(f"\nPASS {n_pass}/{n_pass} E0/A8 eval-script transform CPU tests.")
