#!/usr/bin/env python
"""CPU test for the NoLiMa-two-hop harness (scripts/eval_nolima.py) — the E0/A8 within-construction capacity
control. Covers the construction's LEXICAL DECOUPLING, the --deid KPR-rename of the bridge org, EM scoring,
and the leak-filter eval-text source. NO GPU (the background insertion + model run reuse already-tested
helpers + the GPU-smoke). Run: `python scripts/test_eval_nolima.py`."""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import eval_nolima as N
from evaluation.deid_capacity import kpr_rename

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


# 1) lexical decoupling: the query names the PERSON (absent from fact2), the answer is the CITY (absent from fact1)
f1, f2, dis, q, ans = N._two_hop("Aldous Renwick", "the Halden Institute", "Trondheim", "Palermo")
check("two-hop: answer is the city", ans == "Trondheim")
check("two-hop: fact1 has person+org, NOT the answer city",
      "Aldous Renwick" in f1 and "Halden Institute" in f1 and "Trondheim" not in f1)
check("two-hop: fact2 has org+city, NOT the query person",
      "Halden Institute" in f2 and "Trondheim" in f2 and "Aldous Renwick" not in f2)
check("two-hop: the query names the person (the decoupled hop-1 key)", "Aldous Renwick" in q)
check("two-hop: the query does NOT contain the answer city (no literal match)", "Trondheim" not in q)
check("two-hop: the distractor is a literal person+WRONG-city trap",
      "Aldous Renwick" in dis and "Palermo" in dis and "Trondheim" not in dis)

# 2) the --deid KPR-rename of the bridge org (the exact code path build_two_hop_trials uses)
org, org_alt, city = "the Halden Institute", "the Calderon Group", "Trondheim"
f1d, _, _ = kpr_rename(f1, [city], [city], org, org_alt)
f2d, _, _ = kpr_rename(f2, [city], [city], org, org_alt)
check("deid: bridge org renamed in both facts", "Halden Institute" not in (f1d + f2d) and "Calderon Group" in f1d)
check("deid: the answer city is UNCHANGED (only the bridge is renamed)", city in f2d)
check("deid: the chain still resolves via the renamed bridge (org_alt in both facts)",
      "Calderon Group" in f1d and "Calderon Group" in f2d)

# 3) EM scoring (contains-based; the model may preamble)
check("score_em: answer present -> 1.0", N.score_em("The answer is Trondheim, I think.", ["Trondheim"]) == 1.0)
check("score_em: answer absent -> 0.0", N.score_em("It is Palermo.", ["Trondheim"]) == 0.0)
check("score_em: case-insensitive", N.score_em("trondheim", ["Trondheim"]) == 1.0)

# 4) the leak-filter eval-text source: n strings containing the two-hop surface text
texts = N.nolima_eval_texts(n=8, seed=0)
check("nolima_eval_texts: returns n non-empty strings", len(texts) == 8 and all(isinstance(t, str) and t for t in texts))
check("nolima_eval_texts: text carries the two-hop construction (works for / headquarters)",
      all(("works for" in t and "headquarters" in t) for t in texts))

# 5) disjoint alt-org pool (the de-id replacement is NOT in the base org pool -> a genuine rename)
check("deid pool disjoint: ORGS ∩ ORGS_ALT == empty", not (set(N.ORGS) & set(N.ORGS_ALT)))
check("deid pool aligned: same length so index-matched rename is well-defined", len(N.ORGS) == len(N.ORGS_ALT))

# 6) the T2-8a single-hop OCQ probe construction (on-distribution, lexically decoupled)
g, dis1, q1, ans1 = N._single_hop("Mira Castellan", "Palermo", "Trondheim")
check("single-hop: answer is the city", ans1 == "Palermo")
check("single-hop: gold has person + answer city, query does NOT contain the answer city",
      "Mira Castellan" in g and "Palermo" in g and "Palermo" not in q1)
check("single-hop: DECOUPLED — the query word ('reside') is ABSENT from the gold ('settled')",
      "reside" in q1 and "reside" not in g and "settled" in g)
check("single-hop: distractor is a literal person + WRONG-place trap",
      "Mira Castellan" in dis1 and "Trondheim" in dis1 and "Palermo" not in dis1)

# 7) DEC9 provenance contract (regression: the GPU-smoke caught a missing _meta.budgets) — every emitted
# condition's budget key must be stamped so write_artifact does not fail-close at the write step.
from evaluation.paper_artifact import CONDITION_BUDGET_KEY, assert_provenance_coverage
from scripts.eval_ruler_official import (HASTE_K_RETAINED, HASTE_STATE_TOKENS, HASTE_REENCODE_LAYERS,
                                         SNAPKV_BUDGET, SNAPKV_WINDOW, RETRIEVAL_TOP_K, LLMLINGUA_TARGET_TOKEN)
_budgets = {"haste_k_retained": HASTE_K_RETAINED, "haste_state_tokens": HASTE_STATE_TOKENS,
            "haste_reencode_layers": HASTE_REENCODE_LAYERS, "snapkv_budget": SNAPKV_BUDGET,
            "snapkv_window": SNAPKV_WINDOW, "bm25_top_k": RETRIEVAL_TOP_K, "sbert_top_k": RETRIEVAL_TOP_K,
            "sbert_model": "all-MiniLM-L6-v2", "llmlingua_target_token": LLMLINGUA_TARGET_TOKEN,
            "max_gen": N.MAX_GEN, "max_input_tokens": None}   # MUST stay in sync with eval_nolima.main _meta.budgets
_conds = list(N.SUPPORTED_CONDITIONS)
_pt = [{"condition": c} for c in _conds]
_meta = {"backends": {c: "sdpa" for c in _conds}, "budgets": _budgets}
assert_provenance_coverage(_pt, _meta)     # raises if any emitted condition's budget key is missing
check("DEC9 provenance: every SUPPORTED_CONDITION has a stamped budget key (write_artifact-safe)",
      all((CONDITION_BUDGET_KEY.get(c) is None) or (CONDITION_BUDGET_KEY[c] in _budgets) for c in _conds))

# 8) REAL NoLiMa parsing (amodaresi/NoLiMa schema) — pure, no network
import numpy as _np
check("_fill_nolima fills CHAR + place chain",
      N._fill_nolima("Actually, {CHAR} lives next to {1}.", "Yuki", ["the Kiasma museum", "Helsinki", "Uusimaa"])
      == "Actually, Yuki lives next to the Kiasma museum.")


class _WsTok:
    def __init__(self): self.v = {}
    def encode(self, t, add_special_tokens=False):
        return [self.v.setdefault(w, len(self.v) + 1) for w in t.split()]
    def decode(self, ids):
        inv = {i: w for w, i in self.v.items()}
        return " ".join(inv.get(int(i), "?") for i in ids)


_ns = [{"id": "0401", "needle": "Actually, {CHAR} lives next to {1}.",
        "questions": {"onehop": "Which character has been to {2}?", "twohop": "Which character has been to {3}?"},
        "character_set": ["Yuki", "Stuart"],
        "tests": {"T17": {"input_args": ["the Kiasma museum", "Helsinki", "Uusimaa"]}}}]
_tok = _WsTok()
_book = [_tok.encode("filler book token " * 200)]   # a long fake tokenized haystack
_tr = N.nolima_trials_from(_ns, _book, ["16k"], 4, "twohop", _tok, _np.random.default_rng(0))
check("nolima_trials_from: produces trials", len(_tr) >= 1 and _tr[0]["task"] == "nolima_real_twohop")
_t0 = _tr[0]
_ctx = _tok.decode(_t0["full_ids"][:-len(_t0["query_ids"])])
_q = _tok.decode(_t0["query_ids"])
check("real NoLiMa: answer is the CHAR", _t0["answers"][0] in ("Yuki", "Stuart"))
check("real NoLiMa: needle (place1=Kiasma) is in the CONTEXT", "Kiasma" in _ctx)
check("real NoLiMa: twohop query place (Uusimaa) present in the QUERY, ABSENT from the needle (decoupled)",
      "Uusimaa" in _q and "Uusimaa" not in _ctx)
check("real NoLiMa: the character answer is in the needle context (not spuriously in the query)",
      _t0["answers"][0] in _ctx and _t0["answers"][0] not in _q)

print(f"\nPASS {n_pass}/{n_pass} eval_nolima (two-hop + single-hop OCQ + REAL NoLiMa parsing) CPU tests.")
