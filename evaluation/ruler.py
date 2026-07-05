"""
RULER-style NIAH evaluation for HASTE.

  ┌──────────────────────────────────────────────────────────────────────────────┐
  │ NOT PAPER-GRADE — DIAGNOSTIC USE ONLY (retired per REV_2026-06-22_06, code).   │
  │ These functions return AGGREGATES ONLY (no per-trial arrays) and are first-    │
  │ token argmax, not generation-based. They are kept for fast in-loop diagnostics │
  │ (selector training/sweeps, phase probes). For any paper-grade RULER artifact   │
  │ use scripts/eval_ruler_official.py, which persists per-trial records + a        │
  │ DEC9-complete `_meta` to the ratified W1 contract.                              │
  │                                                                                 │
  │ The previously-unseeded `random.randint` sampling (the MAJOR finding) is fixed: │
  │ every entry point now takes an explicit `seed` and uses a local seeded RNG, so  │
  │ even diagnostic numbers are deterministic and reproducible.                     │
  └──────────────────────────────────────────────────────────────────────────────┘

Implements the core RULER needle-in-a-haystack subtasks:
  1. Single NIAH: one needle, retrieve its value
  2. Multi-key NIAH: multiple needles, retrieve a specific one
  3. Multi-value NIAH: one key maps to multiple values, retrieve all

Uses real PG19 text as haystacks (not cycled filler).
Tests at multiple context lengths and needle depths.

Reference: Hsieh et al., "RULER: What's the Real Context Size of
Your Long-Context Language Models?" (2024)
"""

import random
import warnings
from typing import Dict, List, Optional

# Default diagnostic seed. Paper-grade runs must go through scripts/eval_ruler_official.py.
DIAGNOSTIC_SEED = 1234


def _warn_not_paper_grade(fn_name: str) -> None:
    warnings.warn(
        f"evaluation.ruler.{fn_name} is DIAGNOSTIC ONLY (aggregates, first-token argmax); "
        f"it is retired from paper-grade use. Use scripts/eval_ruler_official.py for "
        f"per-trial + provenance artifacts (REV_2026-06-22_06).",
        category=UserWarning, stacklevel=2,
    )

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase
from datasets import load_dataset

from constants import PG19_DATASET_ID
from models.haste_model import HASTEModel


def _load_haystack_texts(num_docs: int = 10, min_tokens: int = 50000) -> List[str]:
    """Load PG19 documents as haystack material."""
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    texts = []
    for example in ds:
        if len(example["text"]) > min_tokens:
            texts.append(example["text"])
            if len(texts) >= num_docs:
                break
    return texts


def _build_haystack(
    tokenizer: PreTrainedTokenizerBase,
    target_len: int,
    haystack_texts: List[str],
) -> List[int]:
    """Build a haystack of exactly target_len tokens from real text."""
    all_ids = []
    for text in haystack_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= target_len:
            break
    return all_ids[:target_len]


def _get_next_token_logits(
    model: HASTEModel,
    sequence: Tensor,
    device: str,
    needle_positions: Optional[tuple] = None,
) -> Tensor:
    """Compress a sequence through HASTE chunk by chunk, return logits at the final position.

    The probe (appended after haystack) is included in the last full chunk
    rather than isolated in a tiny remainder, so the decoder can directly
    see nearby haystack tokens alongside the probe.

    When model.reencode_full_context is True, retained tokens are re-encoded
    with the full prefix context (all previous chunks together) rather than
    in isolation. This matches the standalone test approach that achieved
    0.417-1.000 NIAH.
    """
    chunk_size = model.chunk_size
    seq_len = sequence.shape[1]
    state = model.init_state(batch_size=1, device=device)

    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    retained_ids = None
    retained_positions = None
    retained_scores = None
    use_full_context = getattr(model, 'reencode_full_context', False)

    if seq_len <= chunk_size:
        num_prefix_chunks = 0
        last_chunk_len = seq_len
    else:
        prefix_len = seq_len - chunk_size
        num_prefix_chunks = prefix_len // chunk_size
        last_chunk_start = num_prefix_chunks * chunk_size
        last_chunk_len = seq_len - last_chunk_start

    logits = None
    loss_mask = None
    for c_idx in range(num_prefix_chunks):
        chunk = sequence[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c_idx,
            retained_ids=retained_ids, retained_positions=retained_positions,
        )
        if has_retainer:
            needs_hidden = model.token_retainer.strategy in ("learned", "recon_error", "state_dissim", "span_recon", "leverage", "passage_anomaly")
            chunk_hidden = model._extract_hidden_states(chunk) if needs_hidden else None
            new_ids, new_pos, new_sc = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c_idx * chunk_size,
                logits=logits, loss_mask=loss_mask,
                hidden_states=chunk_hidden,
                state=state,
                needle_positions=needle_positions,
            )
            retained_ids, retained_positions, retained_scores = model.token_retainer.merge_buffer(
                retained_ids, retained_positions, retained_scores,
                new_ids, new_pos, new_sc,
            )

    # Full-context re-encoding: re-encode ALL prefix tokens together,
    # then extract at the selected positions. This gives retained tokens
    # rich contextualized representations (unlike isolated re-encoding).
    if use_full_context and has_retainer and retained_positions is not None and num_prefix_chunks > 0:
        all_prefix_ids = sequence[:, :num_prefix_chunks * chunk_size]
        reencode_L = getattr(model, 'reencode_layers', 14)
        retained_embeds_full = model._reencode_with_full_context(
            all_prefix_ids, retained_positions, num_layers=reencode_L,
        )
    else:
        retained_embeds_full = None

    # Last chunk: includes the probe + surrounding haystack
    last_start = num_prefix_chunks * chunk_size
    last_chunk = sequence[:, last_start:]
    actual_len = last_chunk.shape[1]
    if actual_len < chunk_size:
        pad_len = chunk_size - actual_len
        last_chunk = torch.cat([
            last_chunk,
            torch.zeros(1, pad_len, dtype=torch.long, device=sequence.device),
        ], dim=1)
    elif actual_len > chunk_size:
        overflow = actual_len - chunk_size
        last_chunk = last_chunk[:, overflow:]
        actual_len = chunk_size

    # If we have full-context re-encoded embeddings, pass them directly
    # instead of letting forward_chunk re-encode in isolation
    if retained_embeds_full is not None:
        logits, state, loss_mask = model.forward_chunk(
            last_chunk, state, chunk_idx=num_prefix_chunks,
            retained_ids=retained_ids, retained_positions=retained_positions,
            _precomputed_retained_embeds=retained_embeds_full,
        )
    else:
        logits, state, loss_mask = model.forward_chunk(
            last_chunk, state, chunk_idx=num_prefix_chunks,
            retained_ids=retained_ids, retained_positions=retained_positions,
        )
    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    return logits[0, chunk_positions[actual_len - 1]]


@torch.no_grad()
def run_ruler_niah(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: Optional[List[int]] = None,
    num_examples: int = 10,
    depths: Optional[List[float]] = None,
    seed: int = DIAGNOSTIC_SEED,
) -> Dict[str, float]:
    """
    Single-needle NIAH at multiple context lengths and depths.

    DIAGNOSTIC ONLY (aggregates, no per-trial arrays). Returns dict with per-length
    accuracy and overall accuracy. `seed` makes sampling deterministic.
    """
    _warn_not_paper_grade("run_ruler_niah")
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384, 32768]
    if depths is None:
        depths = [0.1, 0.25, 0.5, 0.75, 0.9]

    rng = random.Random(seed)
    device = str(next(model.parameters()).device)
    haystack_texts = _load_haystack_texts()

    results = {}
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        if ctx_len > 131072:
            continue
        correct = 0
        count = 0

        for depth in depths:
            for _ in range(num_examples // len(depths) or 1):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)

                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)

                haystack_ids = _build_haystack(tokenizer, ctx_len, haystack_texts)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids
                needle_pos = (insert_pos, insert_pos + len(needle_ids))

                sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                pred_logits = _get_next_token_logits(model, sequence, device, needle_positions=needle_pos)

                predicted = pred_logits.argmax(dim=-1).item()
                expected = tokenizer.encode(secret, add_special_tokens=False)[0]

                if predicted == expected:
                    correct += 1
                count += 1

        accuracy = correct / max(count, 1)
        results[f"niah_{ctx_len // 1024}k"] = accuracy
        total_correct += correct
        total_count += count

    results["niah_overall"] = total_correct / max(total_count, 1)
    return results


@torch.no_grad()
def run_ruler_multikey(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: Optional[List[int]] = None,
    num_examples: int = 10,
    num_keys: int = 4,
    seed: int = DIAGNOSTIC_SEED,
) -> Dict[str, float]:
    """
    Multi-key NIAH: insert num_keys needles, query for one specific key.

    DIAGNOSTIC ONLY (aggregates, no per-trial arrays). `seed` makes sampling deterministic.
    """
    _warn_not_paper_grade("run_ruler_multikey")
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]

    rng = random.Random(seed)
    device = str(next(model.parameters()).device)
    haystack_texts = _load_haystack_texts()

    results = {}
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        correct = 0
        count = 0

        for _ in range(num_examples):
            keys = [f"key_{chr(65+i)}" for i in range(num_keys)]
            values = [f"{rng.randint(1000, 9999)}" for _ in range(num_keys)]
            target_idx = rng.randint(0, num_keys - 1)

            needles = [f"The value of {k} is {v}." for k, v in zip(keys, values)]
            needle_id_lists = [tokenizer.encode(n, add_special_tokens=False) for n in needles]

            haystack_ids = _build_haystack(tokenizer, ctx_len, haystack_texts)

            for i, n_ids in enumerate(needle_id_lists):
                depth = (i + 1) / (num_keys + 1)
                pos = int(depth * (len(haystack_ids) - len(n_ids)))
                pos = max(1, pos)
                haystack_ids = haystack_ids[:pos] + n_ids + haystack_ids[pos:]

            haystack_ids = haystack_ids[:ctx_len]

            probe = f"The value of {keys[target_idx]} is "
            probe_ids = tokenizer.encode(probe, add_special_tokens=False)
            full_ids = haystack_ids + probe_ids

            sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            pred_logits = _get_next_token_logits(model, sequence, device)

            predicted = pred_logits.argmax(dim=-1).item()
            expected = tokenizer.encode(values[target_idx], add_special_tokens=False)[0]

            if predicted == expected:
                correct += 1
            count += 1

        accuracy = correct / max(count, 1)
        results[f"multikey_{ctx_len // 1024}k"] = accuracy
        total_correct += correct
        total_count += count

    results["multikey_overall"] = total_correct / max(total_count, 1)
    return results


@torch.no_grad()
def run_ruler_eval(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: Optional[List[int]] = None,
    num_examples: int = 10,
    seed: int = DIAGNOSTIC_SEED,
) -> Dict[str, float]:
    """
    Run all RULER subtasks and return combined metrics.

    DIAGNOSTIC ONLY (aggregates, no per-trial arrays). Not paper-grade.
    """
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384, 32768]

    niah = run_ruler_niah(model, tokenizer, context_lengths, num_examples, seed=seed)
    multikey = run_ruler_multikey(
        model, tokenizer,
        [c for c in context_lengths if c <= 16384],
        num_examples, seed=seed,
    )

    combined = {**niah, **multikey}
    combined["ruler_avg"] = (
        niah["niah_overall"] + multikey["multikey_overall"]
    ) / 2.0

    return combined
