"""Shared NIAH trial generation — single source of truth for all eval scripts.

Design decisions (documented for reproducibility):
  - Haystack: direct token slice, no decode→re-encode roundtrip
  - Total sequence length: exactly ctx_len tokens (needle + probe + answer budgeted)
  - Insertion formula: depth * (available - len(needle_ids)), prevents truncation at high depth
  - RNG: numpy default_rng only (not random.Random, which has different sequences)
  - Doc source position: random offset for diversity across trials
  - PG19 split for eval: "test" (training scripts use "train")
"""

import socket
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch

NEEDLE_TEMPLATE = "The special code is {code}."
PROBE_TEXT = "The special code is "

DEFAULT_CONTEXT_LENGTHS = [4096, 8192, 16384]
DEFAULT_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
DEFAULT_N_PER = 10

PG19_EVAL_SPLIT = "test"
PG19_TRAIN_SPLIT = "train"


def load_pg19_docs(
    tokenizer,
    num_docs: int = 50,
    min_token_len: int = 8192,
    split: str = PG19_EVAL_SPLIT,
    dataset_id: str = "emozilla/pg19",
) -> List[List[int]]:
    """Load PG19 documents as token-id lists, filtered by minimum token length."""
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4

    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_id, split=split, streaming=True)
        docs = []
        for example in ds:
            ids = tokenizer.encode(example["text"], add_special_tokens=False)
            if len(ids) >= min_token_len:
                docs.append(ids)
            if len(docs) >= num_docs:
                break
    finally:
        socket.getaddrinfo = _orig

    return docs


def generate_niah_trials(
    docs: List[List[int]],
    tokenizer,
    seed: int = 42,
    context_lengths: List[int] = None,
    depths: List[float] = None,
    n_per: int = DEFAULT_N_PER,
    needle_template: str = NEEDLE_TEMPLATE,
    probe_text: str = PROBE_TEXT,
) -> List[Dict]:
    """Generate deterministic NIAH trials.

    Returns a list of dicts, each with:
      full_ids: complete token sequence (exactly ctx_len tokens)
      answer_ids: the needle answer tokens
      probe_ids: the probe prefix tokens
      code: the needle secret string
      ctx_len: context length for this trial
      depth: needle depth for this trial
      needle_pos: (start, end) token indices of needle in full_ids
      doc_idx: which document was used
    """
    if context_lengths is None:
        context_lengths = DEFAULT_CONTEXT_LENGTHS
    if depths is None:
        depths = DEFAULT_DEPTHS

    rng = np.random.default_rng(seed)
    trials = []

    for ctx_len in context_lengths:
        for depth in depths:
            for _ in range(n_per):
                code = f"{rng.integers(1000, 9999)}"
                needle = needle_template.format(code=code)
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe_ids = tokenizer.encode(probe_text, add_special_tokens=False)
                answer_ids = tokenizer.encode(code, add_special_tokens=False)

                overhead = len(needle_ids) + len(probe_ids) + len(answer_ids)
                available = ctx_len - overhead

                doc_idx = int(rng.integers(0, len(docs)))
                doc = docs[doc_idx]
                start = int(rng.integers(0, max(1, len(doc) - available)))
                haystack = doc[start:start + available]

                insert_pos = int(depth * (len(haystack) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack) - len(needle_ids) - 1))

                full_ids = (
                    haystack[:insert_pos]
                    + needle_ids
                    + haystack[insert_pos:]
                )
                full_ids = full_ids[:ctx_len - len(probe_ids) - len(answer_ids)]
                full_ids = full_ids + probe_ids + answer_ids

                needle_start = insert_pos
                needle_end = insert_pos + len(needle_ids)

                trials.append({
                    "full_ids": full_ids,
                    "answer_ids": answer_ids,
                    "probe_ids": probe_ids,
                    "code": code,
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "needle_pos": (needle_start, needle_end),
                    "doc_idx": doc_idx,
                })

    return trials


@torch.no_grad()
def eval_teacher_forcing(model, trial: Dict, device: str) -> int:
    """Evaluate a single NIAH trial via teacher-forced exact match. Returns 0 or 1."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    input_ids = torch.tensor([full_ids], device=device)
    logits = model(input_ids=input_ids).logits[0]
    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1].argmax().item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


def generate_ppl_sequences(
    docs: List[List[int]],
    seed: int = 42,
    n_seqs: int = 50,
    total_tokens: int = 10240,
) -> List[List[int]]:
    """Generate deterministic PPL evaluation sequences.

    Each sequence is a contiguous span of total_tokens from a random doc.
    Default total_tokens=10240 = CHUNK_SIZE(2048) * (NUM_CHUNKS(4) + 1).
    Resamples on short docs to guarantee exactly n_seqs sequences.
    """
    eligible = [i for i, d in enumerate(docs) if len(d) >= total_tokens]
    if not eligible:
        raise ValueError(
            f"No docs have >= {total_tokens} tokens. "
            f"Pass min_token_len={total_tokens} to load_pg19_docs."
        )
    rng = np.random.default_rng(seed)
    seqs = []
    while len(seqs) < n_seqs:
        doc_idx = eligible[int(rng.integers(0, len(eligible)))]
        doc = docs[doc_idx]
        start = int(rng.integers(0, len(doc) - total_tokens))
        seqs.append(doc[start:start + total_tokens])
    return seqs


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    """Bootstrap confidence interval. Uses fixed seed for reproducibility."""
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(
        np.percentile(means, (1 + ci) / 2 * 100))


def build_result_summary(
    trials: List[Dict],
    scores: List[int],
    context_lengths: List[int] = None,
) -> Dict:
    """Build a per-context-length and overall summary from trial scores."""
    if context_lengths is None:
        context_lengths = sorted(set(t["ctx_len"] for t in trials))

    result = {
        "overall": float(np.mean(scores)),
        "n": len(scores),
    }
    for ctx_len in context_lengths:
        key = f"niah_{ctx_len // 1024}k"
        mask = [i for i, t in enumerate(trials) if t["ctx_len"] == ctx_len]
        result[key] = float(np.mean([scores[i] for i in mask])) if mask else 0.0

    boot_rng = np.random.default_rng(0)
    arr = np.array(scores, dtype=float)
    means = [np.mean(boot_rng.choice(arr, size=len(arr), replace=True)) for _ in range(2000)]
    result["ci_95"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    return result
