"""Shared loaders for the LV-Eval / BABILong paper-grade writers.

Keeps background-corpus loading (and the deterministic offline fixture used for smoke tests)
in one place so eval_lveval.py and eval_babilong.py don't re-implement it. Network access is
always IPv4-forced (the host's IPv6 is broken and HF downloads hang otherwise).

Backgrounds carry a stable source id so every constructed example records WHICH document(s) it
was built from — the selection-key half of the provenance contract.
"""

import socket
from contextlib import contextmanager

import numpy as np


@contextmanager
def force_ipv4():
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4
    try:
        yield
    finally:
        socket.getaddrinfo = _orig


# Predeclared background corpora (DEC12 dual-background control).
# `pg19` is the in-distribution background; `non_pg19` is the predeclared out-of-distribution
# background — a HASTE-only gain that vanishes off-PG19 is contamination, not a win.
BACKGROUNDS = {
    "pg19":     {"dataset_id": "emozilla/pg19",          "split": "test", "text_field": "text"},
    "non_pg19": {"dataset_id": "HuggingFaceFW/fineweb-edu", "split": "train", "text_field": "text"},
}


def _offline_docs(label, tokenizer, num_docs, min_token_len, seed):
    """Deterministic synthetic background — distinct token distribution per label.

    Used by `--offline` smoke runs so the writer/contract can be exercised with zero network.
    Token ids are drawn from a label-specific sub-range of the vocab so `pg19` and `non_pg19`
    offline backgrounds are genuinely different streams (the smoke still tests the dual-background
    machinery, just not the real corpora). The artifact records source=offline_synthetic so a
    smoke output can never be mistaken for a real-corpus run.
    """
    vocab = getattr(tokenizer, "vocab_size", 150000) or 150000
    lo, hi = (1000, vocab // 3) if label == "pg19" else (vocab // 3, 2 * vocab // 3)
    rng = np.random.default_rng(seed + (0 if label == "pg19" else 9999))
    docs = []
    for d in range(num_docs):
        ids = rng.integers(lo, hi, size=max(min_token_len, 1024)).tolist()
        docs.append({"ids": ids, "doc_id": f"offline-{label}-{d}", "source": "offline_synthetic"})
    return docs


def load_background_docs(label, tokenizer, num_docs=20, min_token_len=40000,
                         offline=False, seed=42):
    """Load background documents as token-id lists with stable ids.

    Returns list of {"ids": [int], "doc_id": str, "source": str}. `label` must be a key of
    BACKGROUNDS. With offline=True, returns a deterministic synthetic background (smoke only).
    """
    if label not in BACKGROUNDS:
        raise ValueError(f"unknown background '{label}' (known: {sorted(BACKGROUNDS)})")
    if offline:
        return _offline_docs(label, tokenizer, num_docs, min_token_len, seed)

    spec = BACKGROUNDS[label]
    docs = []
    with force_ipv4():
        from datasets import load_dataset
        ds = load_dataset(spec["dataset_id"], split=spec["split"], streaming=True)
        buf, buf_src = [], []
        for i, ex in enumerate(ds):
            text = ex.get(spec["text_field"], "")
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) >= min_token_len:
                # Long doc (book-like): use directly.
                docs.append({"ids": ids, "doc_id": f"{spec['dataset_id']}#{i}",
                             "source": spec["dataset_id"]})
            else:
                # Short doc (web-like): accumulate into a pseudo-doc of the target length.
                buf.extend(ids); buf_src.append(i)
                if len(buf) >= min_token_len:
                    docs.append({"ids": list(buf),
                                 "doc_id": f"{spec['dataset_id']}#{buf_src[0]}-{buf_src[-1]}",
                                 "source": spec["dataset_id"]})
                    buf, buf_src = [], []
            if len(docs) >= num_docs:
                break
    if not docs:
        raise RuntimeError(f"loaded 0 docs for background '{label}' ({spec['dataset_id']})")
    return docs


def slice_background(bg_docs, target_tokens, rng):
    """Deterministically slice a background span of target_tokens. Returns (ids, doc_id, start)."""
    d = int(rng.integers(len(bg_docs)))
    doc = bg_docs[d]
    ids = doc["ids"]
    if len(ids) <= target_tokens:
        return list(ids), doc["doc_id"], 0
    start = int(rng.integers(0, len(ids) - target_tokens))
    return list(ids[start:start + target_tokens]), doc["doc_id"], start


def insert_sentences(background_ids, sentence_id_lists, rng):
    """Scatter sentence token-id lists into the background at deterministic ascending positions.

    Returns (combined_ids, positions). Mirrors the RULER/BABILong needle-insertion convention.
    """
    out = list(background_ids)
    positions = []
    n = len(sentence_id_lists)
    for i, s_ids in enumerate(sentence_id_lists):
        frac = (i + 1) / (n + 1)
        pos = int(frac * (len(out) - len(s_ids)))
        pos = max(1, min(pos, len(out) - 1))
        out = out[:pos] + list(s_ids) + out[pos:]
        positions.append(pos)
    return out, positions
