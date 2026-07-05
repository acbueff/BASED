"""E0/A8 leak guard (RT-7 / leak_guard_RT7) — the load-bearing W1 protection.

The W1-clean claim is VOID if any eval-family item leaks into the training corpus. This module is the
fail-closed 10-gram overlap filter over EVERY enumerated eval split + a pluggable semantic-near-duplicate
screen + the PG19-TRAIN ⟂ haystack disjointness stamp. It emits a reviewer-greppable verification artifact
(mirrors the F17 split-leak precedent). torch-free -> runs on CPU; the embedder for the semantic screen is
injected (a real sentence-embedder at corpus-build time; a mock in the CPU test).

Fail-closed semantics:
  - `filter_corpus` RAISES if the caller does not supply an n-gram index for EVERY required eval split
    (an incomplete enumeration silently under-filters -> we refuse to run).
  - a candidate record with ANY 10-gram shared with ANY eval split is REJECTED (never kept).
  - the semantic screen (if an embedder is given) REJECTS a candidate whose max cosine to any eval text
    exceeds `sem_threshold` (catches paraphrase leak that surface n-grams miss — CFI distractors are
    near-duplicates by construction).
"""
import hashlib
import re

# Every eval split the corpus must be blind to (frozen: leak_guard_RT7.filter). An enumeration missing any
# of these fails closed in filter_corpus (under-filtering would void W1 silently).
REQUIRED_EVAL_SPLITS = (
    "niah_single", "niah_multikey", "niah_multivalue",   # NIAH s/mk/mv
    "ruler_vt",                                           # the RT-1 construction-DISJOINT W1-kill cell
    "lveval_factrecall_kpr",                              # LV-Eval-KPR (within-construction control)
    "babilong_qa1", "babilong_qa2",                       # BABILong
    "nolima_two_hop",                                     # NoLiMa (held-out; the corpus has NoLiMa-SINGLE, RT-8c)
)

_WORD = re.compile(r"[a-z0-9]+")


def _words(text):
    return _WORD.findall(text.lower())


def ngrams(text, n=10):
    """Set of word-level n-grams (lowercased, alnum tokens). n=10 per an2024/leak_guard_RT7."""
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(0, max(0, len(w) - n + 1))} if len(w) >= n else set()


def build_eval_ngram_index(eval_texts_by_split, n=10):
    """eval_texts_by_split: {split_name: [text, ...]} -> {split_name: set-of-ngrams}. FAILS CLOSED if any
    REQUIRED_EVAL_SPLITS is absent (an incomplete enumeration would under-filter and void W1 silently)."""
    missing = [s for s in REQUIRED_EVAL_SPLITS if s not in eval_texts_by_split]
    if missing:
        raise ValueError(f"leak filter refuses to run: eval-split enumeration MISSING {missing} "
                         f"(every one of REQUIRED_EVAL_SPLITS must be supplied — under-filtering voids W1)")
    return {split: set().union(*(ngrams(t, n) for t in texts)) if texts else set()
            for split, texts in eval_texts_by_split.items()}


def surface_leak(candidate_text, eval_ngram_index, n=10):
    """Return the list of splits the candidate shares >=1 n-gram with (empty == clean)."""
    cand = ngrams(candidate_text, n)
    if not cand:
        return []
    return [split for split, idx in eval_ngram_index.items() if cand & idx]


def _cos(a, b):
    import math
    if len(a) != len(b):   # D5-5: fail CLOSED on an embedder dim mismatch rather than silently truncating (zip) -> under-screening
        raise ValueError(f"embedder dim mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (na * nb)


def semantic_leak(candidate_text, eval_texts, embedder, sem_threshold=0.9):
    """True if the candidate's max cosine to any eval text exceeds sem_threshold. `embedder`: text -> vector.
    Skipped (returns False) if embedder is None — but the CALLER must log that the semantic layer was off."""
    if embedder is None:
        return False
    cv = embedder(candidate_text)
    return any(_cos(cv, embedder(t)) > sem_threshold for t in eval_texts)


def filter_corpus(records, eval_texts_by_split, n=10, embedder=None, sem_threshold=0.9,
                  text_key="text"):
    """Fail-closed filter. `records`: corpus items each with a text field. Returns
    (kept, rejected, report). `rejected` items carry the reason (surface split(s) or 'semantic'). The
    report is the reviewer-greppable verification artifact."""
    idx = build_eval_ngram_index(eval_texts_by_split, n)     # fail-closed on incomplete enumeration
    flat_eval = [t for texts in eval_texts_by_split.values() for t in texts]
    kept, rejected = [], []
    for r in records:
        text = r.get(text_key, "")
        splits = surface_leak(text, idx, n)
        if splits:
            rejected.append({**r, "_leak": {"kind": "surface", "splits": splits}})
            continue
        if semantic_leak(text, flat_eval, embedder, sem_threshold):
            rejected.append({**r, "_leak": {"kind": "semantic", "threshold": sem_threshold}})
            continue
        kept.append(r)
    report = {
        "_doc": "E0/A8 leak-guard verification artifact (RT-7). W1 is VOID if any eval item leaks.",
        "n_gram": n, "sem_threshold": sem_threshold, "semantic_screen": embedder is not None,
        "required_eval_splits": list(REQUIRED_EVAL_SPLITS),
        "enumerated_eval_splits": sorted(eval_texts_by_split.keys()),
        "n_records_in": len(records), "n_kept": len(kept), "n_rejected": len(rejected),
        "rejected_by": _tally(rejected),
        "eval_index_sha": _index_sha(idx),
        # D5-3 self-audit: a reviewer can grep these to see a degenerate/empty index (a fail-OPEN "clean")
        "ngrams_per_split": {split: len(idx[split]) for split in idx},
        "empty_splits": sorted(s for s in idx if not idx[s]),
    }
    return kept, rejected, report


def assert_pg19_train_disjoint_from_haystack(pg19_train_ngrams, haystack_ngrams):
    """VERIFY (not assert-on-faith, RT-7) that PG19-TRAIN ∩ (NIAH/BABILong PG19 haystack) = empty at the
    n-gram level. Returns a stamp dict; RAISES if a shared n-gram exists (F17/W3 leak discipline)."""
    overlap = pg19_train_ngrams & haystack_ngrams
    if overlap:
        raise ValueError(f"PG19-TRAIN ⟂ haystack VIOLATED: {len(overlap)} shared n-grams "
                         f"(e.g. {next(iter(overlap))}) — the corpus source is NOT disjoint from the eval haystack")
    return {"pg19_train_haystack_disjoint": True, "n_train_ngrams": len(pg19_train_ngrams),
            "n_haystack_ngrams": len(haystack_ngrams), "shared": 0}


def _tally(rejected):
    out = {}
    for r in rejected:
        k = r["_leak"]["kind"]
        out[k] = out.get(k, 0) + 1
    return out


def _index_sha(idx):
    h = hashlib.sha256()
    for split in sorted(idx):
        h.update(split.encode())
        h.update(str(len(idx[split])).encode())
    return h.hexdigest()[:16]
