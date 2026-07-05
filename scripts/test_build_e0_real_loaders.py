#!/usr/bin/env python
"""CPU test for the E0/A8 real corpus loaders (scripts/build_e0_corpus.py): passages_from_chunks (PG19-TRAIN
text -> construction passages) + eval_texts_for_leakfilter (per-split leak-filter eval text covering EVERY
REQUIRED_EVAL_SPLITS) + a mini end-to-end on the REAL eval-text loader (surface leak filter, mock generator).
NO GPU/network (the PG19 stream + Gemma are the GPU wrappers; these pure functions are exercised directly).
Run: `python scripts/test_build_e0_real_loaders.py`."""
import os, random, sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import build_e0_corpus as B
from evaluation.hard_negative_leak_filter import REQUIRED_EVAL_SPLITS

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


PASSAGE_KEYS = {"gold", "filler_before", "filler_after", "key", "alt_key",
                "decoupled_gold", "literal_trap", "decoupled_query"}

# 1) passages_from_chunks: real text -> structured passages; KPR key extracted from a capitalized entity
chunk_with_cap = " ".join(["filla"] * 30 + ["Captain", "Aldous", "rode", "north"] + ["fillb"] * 40)
chunk_no_cap = " ".join([f"word{w}" for w in range(90)])
ps = B.passages_from_chunks([chunk_with_cap, chunk_no_cap, "too short"], random.Random(0))
check("passages_from_chunks: drops the too-short chunk (< 40 words)", len(ps) == 2)
check("passages_from_chunks: every passage carries all construction fields",
      all(PASSAGE_KEYS <= set(p) for p in ps))
check("passages_from_chunks: KPR key extracted from a real capitalized entity when present",
      ps[0]["key"] in ("Captain", "Aldous"))
check("passages_from_chunks: fallback synthetic key when no capitalized entity", ps[1]["key"].startswith("Subject"))
check("passages_from_chunks: alt_key disjoint from the extracted key", ps[0]["alt_key"] != ps[0]["key"])
check("passages_from_chunks: NoLiMa decoupled query does NOT reuse the decoupled-gold destination phrase",
      "settled" in ps[0]["decoupled_gold"] and "settled" not in ps[0]["decoupled_query"])
check("passages_from_chunks: gold + filler are real chunk text (no eval template)",
      "special magic" not in ps[0]["gold"] and "VAR " not in ps[0]["gold"])

# 2) eval_texts_for_leakfilter: covers EVERY REQUIRED_EVAL_SPLITS, all non-empty (leak filter fail-closed)
et = B.eval_texts_for_leakfilter(tokenizer=None, n=4, seed=0, load_real_lveval=False)
check("eval_texts: covers EXACTLY REQUIRED_EVAL_SPLITS", set(et.keys()) == set(REQUIRED_EVAL_SPLITS))
check("eval_texts: every split has >=1 non-empty text", all(et[s] and all(t for t in et[s]) for s in REQUIRED_EVAL_SPLITS))
check("eval_texts: NIAH split carries the leak-prone template", any("special magic" in t for t in et["niah_single"]))
check("eval_texts: ruler_vt carries the VAR template", any("VAR " in t for t in et["ruler_vt"]))
check("eval_texts: nolima_two_hop carries the two-hop construction", any("headquarters" in t for t in et["nolima_two_hop"]))

# 3) mini end-to-end on the REAL eval-text loader (surface leak filter, mock tokenizer + generator)
tok = B._MockTok()
gen = lambda prompts: [f"a distinct-fact sentence number {k}" for k in range(len(prompts))]
bundle, report, rejected = B.build_e0_corpus(ps * 4, tok, gen, et, n_each=2, seed=0)
check("end-to-end: 4 constructions x n_each -> 8 records", bundle["_meta"]["n_records"] == 8)
check("end-to-end: leak filter ran with no empty splits", not report["empty_splits"])
check("end-to-end: PG19-derived corpus records do NOT leak the NIAH template -> kept",
      bundle["_meta"]["by_construction"] == {"CFI": 2, "KPR": 2, "NoLiMa": 2, "IN2": 2})

print(f"\nPASS {n_pass}/{n_pass} build_e0 real-loader CPU tests.")
