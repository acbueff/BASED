"""
Proxy evaluation suite for HASTE.

Combines synthetic recall tests, context-recovery perplexity, and
throughput measurement into a single metrics dict used by the reward
function during architecture search.
"""

import time
from typing import Dict, List, Optional

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from models.haste_model import HASTEModel
from evaluation.synthetic import (
    run_synthetic_niah,
    run_synthetic_variable_tracking,
    _build_filler_text,
)
from evaluation.perplexity import compute_context_recovery


@torch.no_grad()
def _measure_throughput(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    num_sequences: int = 3,
    seq_length: int = 8192,
) -> float:
    """
    Measure HASTE throughput relative to the base model.

    Processes *num_sequences* of *seq_length* tokens through both the base
    model (direct forward) and HASTE (chunked compression + forward), then
    returns the ratio: haste_tokens_per_sec / base_tokens_per_sec.

    A ratio of 1.0 means HASTE is as fast as the base model; lower means
    HASTE is slower due to the extra compression overhead.
    """
    device = next(model.parameters()).device
    chunk_size = model.chunk_size

    # Build synthetic sequences
    filler_text = _build_filler_text(seq_length + 256, tokenizer)
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)[:seq_length]
    input_ids = torch.tensor(filler_ids, dtype=torch.long, device=device).unsqueeze(0)

    # --- Base model throughput ---
    # Truncate to the model's max position if necessary; for throughput
    # measurement we only need a representative forward pass.
    base_input = input_ids[:, :min(seq_length, chunk_size)]
    torch.cuda.synchronize() if device.type == "cuda" else None

    t0 = time.perf_counter()
    for _ in range(num_sequences):
        _ = model.base_model(input_ids=base_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t1 = time.perf_counter()
    base_time = t1 - t0
    base_tokens = num_sequences * base_input.shape[1]
    base_tps = base_tokens / max(base_time, 1e-9)

    # --- HASTE throughput ---
    torch.cuda.synchronize() if device.type == "cuda" else None

    t0 = time.perf_counter()
    for _ in range(num_sequences):
        state = model.init_state(batch_size=1, device=str(device))
        num_chunks = seq_length // chunk_size
        for c_idx in range(num_chunks):
            chunk = input_ids[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
            _, state, _ = model.forward_chunk(chunk, state, chunk_idx=c_idx)
        remainder = seq_length % chunk_size
        if remainder > 0:
            last = input_ids[:, num_chunks * chunk_size:]
            pad_len = chunk_size - remainder
            padded = torch.cat([
                last,
                torch.zeros(1, pad_len, dtype=torch.long, device=device),
            ], dim=1)
            _, state, _ = model.forward_chunk(padded, state, chunk_idx=num_chunks)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t1 = time.perf_counter()
    haste_time = t1 - t0
    haste_tokens = num_sequences * seq_length
    haste_tps = haste_tokens / max(haste_time, 1e-9)

    return haste_tps / max(base_tps, 1e-9)


def _load_ppl_sequences(
    tokenizer: PreTrainedTokenizerBase,
    num_sequences: int,
    seq_length: int = 8192,
    device: str = "cuda",
) -> List[Tensor]:
    """Load real PG19 validation documents for perplexity evaluation."""
    from datasets import load_dataset
    from constants import PG19_DATASET_ID

    ds = load_dataset(PG19_DATASET_ID, split="validation", streaming=True)
    sequences = []
    for example in ds:
        if len(sequences) >= num_sequences:
            break
        ids = tokenizer.encode(example["text"], add_special_tokens=False)
        if len(ids) >= seq_length:
            ids = ids[:seq_length]
            sequences.append(torch.tensor(ids, dtype=torch.long, device=device))
    return sequences


@torch.no_grad()
def evaluate_mk_needle_manifold(model, trial, tokenizer, threshold=0.93):
    """F4 per-needle re-encode manifold check (R3-4 / R4-D) — the re-encode-manifold term of the
    3-way mk decomposition.

    For each needle span i (all-k, in the POST-TRUNCATION coordinate frame of trial['full_ids']),
    re-encode the retained tokens of THAT needle via HASTEModel._reencode_retained and compute a
    logit-argmax exact-match EM_i: does the re-encoded needle, fed back through the frozen base
    model, predict its OWN value token at the value position? This isolates whether the gold-
    selected needle re-encodes onto a retrievable manifold (the EXPECTED mk cause: O9 interference /
    F4 ~73% retention), independent of selection and budget.

    This is NOT the single-needle generation-EM in scripts/paper_exp_exactmatch.py (tuple,
    generation-based); it is a NEW per-needle, all-k, re-encode-manifold logit-argmax probe.

    Args:
        model: a HASTEModel (uses ._reencode_retained + .base_model).
        trial: a dict with 'full_ids' and selection.needle_spans = list of all-k (start,end) spans
            in the post-truncation frame. The needle text is the official RULER template
            "The special magic {city} number is: {number}." — the target token is the value's
            leading token (the token immediately after "is: ").
        tokenizer: for locating the value token within each needle span.
        threshold: per-needle pass bar for the committed test (reported, not used to gate here).

    Returns:
        {"manifold_em": mean(needle_em),
         "per_needle": [{"needle_span": [s,e], "needle_em": 0/1,
                         "needle_retained_frac": float, "value_token": int, "pred_token": int}, ...],
         "threshold": threshold}
    """
    full_ids = trial["full_ids"]
    sel = trial.get("selection", {})
    spans = sel.get("needle_spans") or []
    device = next(model.parameters()).device

    per_needle = []
    for span in spans:
        s, e = int(span[0]), int(span[1])
        needle_ids_list = full_ids[s:e]
        if len(needle_ids_list) == 0:
            continue
        needle_ids = torch.tensor([needle_ids_list], dtype=torch.long, device=device)

        # Locate the value token within the needle: the official template ends with ": {number}."
        # The value's leading token is the first token after the "is: " marker. We find it by
        # decoding and matching the trailing number, falling back to the second-to-last token.
        value_rel = _find_value_token_index(needle_ids_list, tokenizer)
        if value_rel is None or value_rel == 0:
            # No identifiable value position → cannot score this needle's manifold; skip.
            continue
        value_token = needle_ids_list[value_rel]

        # Re-encode the FULL needle span (so the value token has its in-needle left context), then
        # inject the re-encoded embeds through the base model and read the argmax at the position
        # that PREDICTS the value token (i.e. value_rel - 1).
        reenc = model._reencode_retained(
            needle_ids, getattr(model, "reencode_layers", 14),
            retained_positions=torch.tensor([list(range(s, e))], dtype=torch.long, device=device))
        out = model.base_model(inputs_embeds=reenc.to(device))
        logits = out.logits  # (1, L, V)
        pred_token = int(logits[0, value_rel - 1, :].argmax(dim=-1).item())
        em = int(pred_token == value_token)

        # needle_retained_frac: with the per-needle manifold probe we re-encode the WHOLE span, so
        # by construction the retained fraction is 1.0; for the oracle/selected pipeline a caller
        # may pass a precomputed frac via trial. Report 1.0 here (full-span re-encode).
        per_needle.append({
            "needle_span": [s, e],
            "needle_em": em,
            "needle_retained_frac": 1.0,
            "value_token": int(value_token),
            "pred_token": pred_token,
        })

    manifold_em = (sum(p["needle_em"] for p in per_needle) / len(per_needle)) if per_needle else 0.0
    return {"manifold_em": manifold_em, "per_needle": per_needle, "threshold": threshold}


def _find_value_token_index(needle_ids_list, tokenizer):
    """Locate the value (number) token within a RULER needle id-list.

    Template: "The special magic {city} number is: {number}." The value is the {number}; its
    leading token follows the "is: " marker. We decode progressively and return the index of the
    first token whose cumulative decode introduces a digit run after the "is:" marker, falling back
    to the last digit-bearing token. Returns a 0-based index into needle_ids_list, or None.
    """
    decoded = [tokenizer.decode([t]) for t in needle_ids_list]
    # Indices of digit-bearing tokens (the value is the trailing {number} before the final ".").
    digit_idxs = [i for i, d in enumerate(decoded) if any(ch.isdigit() for ch in d)]
    if not digit_idxs:
        return None
    # The value's leading token = the START of the LAST contiguous digit run.
    digit_set = set(digit_idxs)
    j = digit_idxs[-1]
    while (j - 1) in digit_set:
        j -= 1
    return j


@torch.no_grad()
def run_proxy_eval(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    num_niah: int = 20,
    num_vt: int = 20,
    num_ppl_seqs: int = 50,
    context_lengths: Optional[List[int]] = None,
) -> Dict[str, float]:
    """
    Run the full proxy evaluation suite.

    Returns a dict with:
      - niah_recall: Needle-in-a-Haystack accuracy
      - variable_tracking: Variable tracking accuracy
      - synthetic_recall: Average of niah_recall and variable_tracking
      - context_recovery: Perplexity-based context recovery score
      - throughput_ratio: HASTE throughput / base model throughput
    """
    if context_lengths is None:
        context_lengths = [4096, 8192]

    device = str(next(model.parameters()).device)

    # --- Synthetic recall ---
    niah = run_synthetic_niah(
        model, tokenizer,
        num_examples=num_niah,
        context_lengths=context_lengths,
    )

    vt = run_synthetic_variable_tracking(
        model, tokenizer,
        num_examples=num_vt,
        context_lengths=context_lengths,
    )

    synthetic_recall = (niah + vt) / 2.0

    # --- Context recovery ---
    ppl_sequences = _load_ppl_sequences(
        tokenizer,
        num_sequences=num_ppl_seqs,
        seq_length=max(context_lengths),
        device=device,
    )
    cr = compute_context_recovery(
        model, tokenizer, ppl_sequences,
        chunk_size=min(2048, max(context_lengths) // 2),
    )

    # --- RULER NIAH (proper benchmark) ---
    from evaluation.ruler import run_ruler_eval
    ruler = run_ruler_eval(
        model, tokenizer,
        context_lengths=[4096, 8192, 16384],
        num_examples=10,
    )

    # --- Throughput ---
    throughput_ratio = _measure_throughput(model, tokenizer)

    return {
        "niah_recall": niah,
        "variable_tracking": vt,
        "synthetic_recall": synthetic_recall,
        "context_recovery": cr,
        "throughput_ratio": throughput_ratio,
        **ruler,
    }
