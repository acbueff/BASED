#!/usr/bin/env python
"""CPU test for the E0/A8 leak guard (RT-7). NO GPU.

Covers cpu_tests_required_pre_GPU: "leak filter: fail-closed on an injected eval-family n-gram; enumerates
every eval split; semantic screen catches a paraphrase." Run: `python scripts/test_leak_filter.py`.
"""
import math, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evaluation.hard_negative_leak_filter import (
    ngrams, build_eval_ngram_index, surface_leak, filter_corpus, semantic_leak,
    assert_pg19_train_disjoint_from_haystack, REQUIRED_EVAL_SPLITS,
)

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


# a distinctive >=10-word eval sentence
EVAL_NEEDLE = "the special magic number hidden at secret location alpha is exactly seven three nine one"
EVAL_TEXTS = {s: ([EVAL_NEEDLE] if s == "niah_single" else ["unrelated filler text for this split only"])
              for s in REQUIRED_EVAL_SPLITS}

# 1) ngrams basics
check("ngrams: 10-grams of an 11-word sentence -> 2", len(ngrams("a b c d e f g h i j k", 10)) == 2)
check("ngrams: too-short text -> empty", ngrams("a b c", 10) == set())

# 2) fail-closed on an incomplete eval-split enumeration
incomplete = {s: EVAL_TEXTS[s] for s in REQUIRED_EVAL_SPLITS[:-1]}   # drop one required split
check("build_eval_ngram_index fails closed on a missing required split",
      raises(lambda: build_eval_ngram_index(incomplete), ValueError))
idx = build_eval_ngram_index(EVAL_TEXTS)
check("build_eval_ngram_index: all required splits present", set(idx) >= set(REQUIRED_EVAL_SPLITS))

# 3) surface_leak: a candidate that copies a 10-gram from the eval needle is caught
leaky = "here is a document. " + EVAL_NEEDLE + " and then some more prose."
check("surface_leak: injected eval 10-gram is detected", "niah_single" in surface_leak(leaky, idx))
check("surface_leak: clean prose is not flagged",
      surface_leak("a wholly different passage about botany and rivers in the north country today", idx) == [])

# 4) filter_corpus: rejects the leaking record, keeps the clean one, reports counts
records = [
    {"id": "clean", "text": "an original passage about medieval trade routes and spices across the sea lanes"},
    {"id": "leaky", "text": leaky},
]
kept, rejected, report = filter_corpus(records, EVAL_TEXTS)
check("filter_corpus: keeps the clean record only", [r["id"] for r in kept] == ["clean"])
check("filter_corpus: rejects the leaking record (surface)",
      len(rejected) == 1 and rejected[0]["_leak"]["kind"] == "surface")
check("filter_corpus report: counts + required splits + sha present",
      report["n_kept"] == 1 and report["n_rejected"] == 1
      and report["required_eval_splits"] == list(REQUIRED_EVAL_SPLITS) and report["eval_index_sha"])

# 5) semantic screen: a PARAPHRASE (no shared 10-gram) is caught by the embedder but missed by surface
VOCAB = "magic number hidden secret location alpha seven three nine one river botany spice trade".split()


def bow(text):
    w = text.lower().split()
    return [float(w.count(t)) for t in VOCAB]


paraphrase = "at alpha location the hidden magic number is seven, three, nine and one exactly"
check("paraphrase evades the surface 10-gram filter",
      surface_leak(paraphrase, idx) == [])   # reordered -> no shared 10-gram
check("semantic_leak catches the paraphrase (high BoW cosine)",
      semantic_leak(paraphrase, [EVAL_NEEDLE], embedder=bow, sem_threshold=0.8) is True)
check("semantic_leak passes unrelated text",
      semantic_leak("a treatise on riverine botany and spice", [EVAL_NEEDLE], embedder=bow, sem_threshold=0.8) is False)
check("semantic_leak is skipped (False) when no embedder is supplied",
      semantic_leak(paraphrase, [EVAL_NEEDLE], embedder=None) is False)
# filter_corpus WITH the embedder rejects the paraphrase as semantic
kept2, rej2, rep2 = filter_corpus([{"id": "para", "text": paraphrase}], EVAL_TEXTS,
                                  embedder=bow, sem_threshold=0.8)
check("filter_corpus with embedder rejects the paraphrase as 'semantic'",
      len(rej2) == 1 and rej2[0]["_leak"]["kind"] == "semantic" and rep2["semantic_screen"] is True)

# 6) PG19-TRAIN ⟂ haystack disjointness stamp
train_ng = ngrams("a fresh training passage about arctic exploration and long polar nights in winter", 10)
hay_ng = ngrams("a completely separate haystack passage concerning desert caravans and dunes at noon", 10)
stamp = assert_pg19_train_disjoint_from_haystack(train_ng, hay_ng)
check("pg19⟂haystack: disjoint -> stamp with shared=0", stamp["pg19_train_haystack_disjoint"] and stamp["shared"] == 0)
check("pg19⟂haystack: overlap RAISES",
      raises(lambda: assert_pg19_train_disjoint_from_haystack(train_ng, train_ng), ValueError))

# 7) D5-3: the report self-audits per-split n-gram counts + empty splits
check("filter_corpus report carries ngrams_per_split + empty_splits (D5-3)",
      "ngrams_per_split" in report and "empty_splits" in report
      and set(report["ngrams_per_split"]) >= set(REQUIRED_EVAL_SPLITS))

# 8) D5-5: _cos fails closed on an embedder dim mismatch (rather than silently truncating -> under-screen)
from evaluation.hard_negative_leak_filter import _cos
check("_cos raises on a dim mismatch (D5-5)", raises(lambda: _cos([1.0, 2.0], [1.0, 2.0, 3.0]), ValueError))
check("_cos ok on equal dims", abs(_cos([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9)

print(f"\nPASS {n_pass}/{n_pass} leak-filter (RT-7) CPU tests.")
