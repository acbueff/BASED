#!/usr/bin/env python
"""CPU test for the E0/A8 hard-negative corpus generator (D4, RT-6a). NO GPU.

The four programmatic constructions produce valid records that (a) satisfy the schema, (b) carry aligned
(gold, distractor) margin pairs, (c) ROUND-TRIP through build_hard_negative_labels -> the contrastive margin
(closing corpus->labels->loss), and (d) integrate with the leak filter. The local free-form generator is
GPU-gated. Run: `python scripts/test_hard_negative_corpus.py`.
"""
import os, sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evaluation.hard_negative_corpus import (
    assemble_record, make_cfi, make_kpr, make_nolima, make_in2,
    generate_free_form_local, build_corpus, SpanRole,
)
from scripts.train_downstream_selector import build_hard_negative_labels, contrastive_margin_loss, span_scores_from_tokens
from evaluation.hard_negative_leak_filter import filter_corpus, REQUIRED_EVAL_SPLITS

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
    """whitespace tokenizer -> stable int ids (no model)."""
    def __init__(self):
        self.vocab = {}
    def encode(self, text):
        out = []
        for w in text.split():
            out.append(self.vocab.setdefault(w, len(self.vocab) + 1))
        return out
    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(i, "?") for i in ids)


T = MockTok()

# 1) the four constructions produce schema-valid records with aligned pairs
cfi = make_cfi("the treaty was signed in vienna in 1815",
               "the treaty was signed in geneva in 1820",   # embedding-near, factually-different
               "prologue filler about european diplomacy",
               "epilogue filler about the ensuing decades", T)
check("CFI: schema keys present",
      all(k in cfi for k in ("chunk_ids", "span_bounds", "gold_span_idx", "distractor_span_idx", "pairs", "construction", "text")))
check("CFI: one gold, one distractor, one aligned pair",
      cfi["gold_span_idx"] == [1] and cfi["distractor_span_idx"] == [2] and cfi["pairs"] == [[1, 2]])
check("CFI: construction tag", cfi["construction"] == "CFI")

kpr = make_kpr("director aldous renwick approved the budget",
               "director thomas approved the budget", "intro", "outro", T)
check("KPR: gold=renamed positive, distractor=orig-key, paired", kpr["pairs"] == [[1, 2]] and kpr["construction"] == "KPR")

nol = make_nolima("she stored the ledger beneath the third floorboard",   # query word 'hidden' ABSENT
                  "the document was hidden in the vault",                  # literal 'hidden' match trap
                  "filler a", "filler b", T)
check("NoLiMa: decoupled gold + literal-match distractor paired", nol["pairs"] == [[1, 2]] and nol["construction"] == "NoLiMa")

in2 = make_in2(["fact one the courier left at dawn", "fact two the courier carried the seal"],
               ["decoy the courier slept late", "decoy the seal was broken"], "connective filler", T)
check("IN2: >=2 golds, each paired to a following distractor",
      len(in2["gold_span_idx"]) == 2 and len(in2["pairs"]) == 2 and in2["construction"] == "IN2")
# verify each IN2 pair points gold->distractor and the distractor index is a real distractor span
for gi, di in in2["pairs"]:
    check(f"IN2 pair ({gi},{di}): gold in gold set, distractor in distractor set",
          gi in in2["gold_span_idx"] and di in in2["distractor_span_idx"])

# 2) assemble_record fails closed
check("assemble_record: gold pair_with a non-distractor RAISES",
      raises(lambda: assemble_record(
          [{"text": "a b", "role": SpanRole.GOLD, "pair_with": 1},
           {"text": "c d", "role": SpanRole.FILLER}], T, "CFI"), ValueError))
check("assemble_record: no gold RAISES",
      raises(lambda: assemble_record([{"text": "a b", "role": SpanRole.FILLER}], T, "CFI"), ValueError))
check("IN2 with <2 golds RAISES", raises(lambda: make_in2(["only one"], ["d"], "f", T), ValueError))

# 3) ROUND-TRIP: corpus record -> build_hard_negative_labels -> the margin (the corpus->labels->loss loop)
recs = [cfi, kpr, nol]
chunk_size = max(len(r["chunk_ids"]) for r in recs)
chunks, labels, sb, pairs, qids = build_hard_negative_labels(recs, chunk_size)
# the CFI gold span (span 1) tokens must be labeled 1.0
g_s, g_e = cfi["span_bounds"][1]
check("round-trip: gold-span tokens labeled 1.0", labels[0][g_s:g_e] == [1.0] * (g_e - g_s))
check("round-trip: pairs carried through", pairs[0] == [(1, 2)] and sb[0] == [tuple(b) for b in cfi["span_bounds"]])
# feed synthetic per-token scores where gold >> distractor -> margin satisfied (loss 0); reversed -> violated
C = chunk_size
hi_gold = torch.zeros(C);
gs, ge = cfi["span_bounds"][1]; ds, de = cfi["span_bounds"][2]
hi_gold[gs:ge] = 5.0                                   # gold high, distractor 0
ss = span_scores_from_tokens(hi_gold, sb[0])
check("round-trip: gold-high scores -> margin satisfied (0)", float(contrastive_margin_loss(ss, pairs[0], margin=1.0)) == 0.0)
lo_gold = torch.zeros(C); lo_gold[ds:de] = 5.0         # distractor high, gold 0 -> violated
ss2 = span_scores_from_tokens(lo_gold, sb[0])
check("round-trip: distractor-high scores -> margin violated (>0)", float(contrastive_margin_loss(ss2, pairs[0], margin=1.0)) > 0.0)

# 4) leak-filter integration
EVAL_NEEDLE = "the special magic number hidden at secret location alpha is exactly seven three nine one"
eval_texts = {s: ([EVAL_NEEDLE] if s == "niah_single" else ["filler for this split only please"]) for s in REQUIRED_EVAL_SPLITS}
clean_rec = make_cfi("an entirely original passage about tin mining in cornwall long ago",
                     "an entirely original passage about copper mining in devon long ago", "p", "q", T)
leaky_rec = make_cfi(EVAL_NEEDLE, "a benign distractor sentence here", "p", "q", T)
kept, rejected, report = filter_corpus([clean_rec, leaky_rec], eval_texts, text_key="text")
check("leak filter: rejects the corpus record that copied an eval 10-gram",
      len(kept) == 1 and len(rejected) == 1 and rejected[0]["construction"] == "CFI")

# 5) free-form generator is GPU-gated (no external API); works with an injected stub
check("generate_free_form_local RAISES without an injected generator",
      raises(lambda: generate_free_form_local(["p1", "p2"]), RuntimeError))
check("generate_free_form_local works with an injected local generator",
      generate_free_form_local(["p1"], generator=lambda ps: [p.upper() for p in ps]) == ["P1"])

# 6) build_corpus schema check + tally
bundle = build_corpus([cfi, kpr, nol, in2])
check("build_corpus: by_construction tally", bundle["_meta"]["by_construction"] == {"CFI": 1, "KPR": 1, "NoLiMa": 1, "IN2": 1})
check("build_corpus: fails closed on a malformed record",
      raises(lambda: build_corpus([{"construction": "X"}]), ValueError))

# 7) build_corpus does NOT assert no_niah_templates on faith (critic MINOR)
check("build_corpus: no_niah_templates UNVERIFIED without a leak report",
      "UNVERIFIED" in bundle["_meta"]["no_niah_templates"] and bundle["_meta"]["leak_filtered"] is False)
verified_bundle = build_corpus([cfi], leak_report={"n_rejected": 0, "empty_splits": []})
check("build_corpus: no_niah_templates VERIFIED with a clean leak report",
      "VERIFIED" in verified_bundle["_meta"]["no_niah_templates"] and verified_bundle["_meta"]["leak_filtered"] is True)
check("build_corpus: a leak report with empty splits stays UNVERIFIED",
      "UNVERIFIED" in build_corpus([cfi], leak_report={"n_rejected": 0, "empty_splits": ["niah_single"]})["_meta"]["no_niah_templates"])

print(f"\nPASS {n_pass}/{n_pass} hard-negative-corpus (D4) CPU tests.")
