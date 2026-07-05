"""
Perplexity and context-recovery evaluation for HASTE.

Compares HASTE compression against truncation (lower bound) and
full-context (oracle upper bound) to compute a context_recovery score.
"""

import math
from typing import List

import torch
from torch import Tensor
from transformers import PreTrainedModel

from models.haste_model import HASTEModel


@torch.no_grad()
def compute_perplexity(model: PreTrainedModel, input_ids: Tensor) -> float:
    """
    Compute per-token perplexity on a single sequence.

    Args:
        model: A HuggingFace causal LM.
        input_ids: (1, seq_len) token ID tensor.

    Returns:
        Perplexity (float) = exp(average cross-entropy loss per token).
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)

    outputs = model(input_ids=input_ids, labels=input_ids)
    # outputs.loss is the mean cross-entropy over all valid label positions
    return math.exp(outputs.loss.item())


@torch.no_grad()
def _compute_haste_perplexity(
    haste_model: HASTEModel,
    input_ids: Tensor,
    last_chunk_size: int,
) -> float:
    """
    Compress all tokens before the last chunk through HASTE, then compute
    perplexity on the last chunk conditioned on the accumulated state.

    Args:
        haste_model: The full HASTE model.
        input_ids: (1, seq_len) full token sequence.
        last_chunk_size: Number of tokens in the final evaluation chunk.

    Returns:
        Perplexity on the last chunk (float).
    """
    device = input_ids.device
    seq_len = input_ids.shape[1]
    chunk_size = haste_model.chunk_size

    # Split into prefix (to compress) and evaluation tail
    prefix_len = seq_len - last_chunk_size
    if prefix_len <= 0:
        # Sequence too short for compression; fall back to direct eval
        return compute_perplexity(haste_model.base_model, input_ids)

    prefix_ids = input_ids[:, :prefix_len]
    eval_ids = input_ids[:, prefix_len:]

    # --- Compress prefix through HASTE chunk by chunk ---
    state = haste_model.init_state(batch_size=1, device=str(device))
    num_prefix_chunks = prefix_len // chunk_size
    prefix_remainder = prefix_len % chunk_size

    has_retainer = hasattr(haste_model, 'token_retainer') and haste_model.token_retainer is not None
    ret_ids = None
    ret_pos = None
    ret_sc = None

    def _update_retention(logits, chunk, loss_mask, c_idx):
        nonlocal ret_ids, ret_pos, ret_sc
        if has_retainer:
            needs_hidden = haste_model.token_retainer.strategy in ("learned", "recon_error", "state_dissim", "span_recon", "leverage", "passage_anomaly")
            chunk_hidden = haste_model._extract_hidden_states(chunk) if needs_hidden else None
            n_ids, n_pos, n_sc = haste_model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c_idx * chunk_size,
                logits=logits, loss_mask=loss_mask,
                hidden_states=chunk_hidden,
                state=state,
            )
            ret_ids, ret_pos, ret_sc = haste_model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, n_ids, n_pos, n_sc,
            )

    for c_idx in range(num_prefix_chunks):
        chunk = prefix_ids[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        logits, state, loss_mask = haste_model.forward_chunk(
            chunk, state, chunk_idx=c_idx,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        _update_retention(logits, chunk, loss_mask, c_idx)

    # Handle remainder of prefix
    next_chunk_idx = num_prefix_chunks
    if prefix_remainder > 0:
        last_prefix = prefix_ids[:, num_prefix_chunks * chunk_size:]
        pad_len = chunk_size - prefix_remainder
        padded = torch.cat([
            last_prefix,
            torch.zeros(1, pad_len, dtype=torch.long, device=device),
        ], dim=1)
        logits, state, loss_mask = haste_model.forward_chunk(
            padded, state, chunk_idx=next_chunk_idx,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        _update_retention(logits, padded, loss_mask, next_chunk_idx)
        next_chunk_idx += 1

    # --- Evaluate on the last chunk with compressed state ---
    # Process eval_ids through forward_chunk so state tokens are prepended
    # If eval_ids is longer than chunk_size, process in chunks, accumulating state
    eval_len = eval_ids.shape[1]
    num_eval_chunks = eval_len // chunk_size
    eval_remainder = eval_len % chunk_size

    total_loss = 0.0
    total_tokens = 0

    for c_idx in range(num_eval_chunks):
        chunk = eval_ids[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        logits, state, loss_mask = haste_model.forward_chunk(
            chunk, state, chunk_idx=next_chunk_idx + c_idx,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        # Extract chunk-only logits using loss_mask (handles both
        # prepend layout where state is a prefix, and KV injection
        # where logits are chunk-only)
        chunk_pos = loss_mask[0].nonzero(as_tuple=True)[0]
        chunk_logits = logits[:, chunk_pos[:-1], :]
        chunk_targets = chunk[:, 1:]

        loss = torch.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.size(-1)),
            chunk_targets.reshape(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_tokens += chunk_targets.numel()

    if eval_remainder > 0:
        last_eval = eval_ids[:, num_eval_chunks * chunk_size:]
        pad_len = chunk_size - eval_remainder
        padded = torch.cat([
            last_eval,
            torch.zeros(1, pad_len, dtype=torch.long, device=device),
        ], dim=1)
        logits, state, loss_mask = haste_model.forward_chunk(
            padded, state, chunk_idx=next_chunk_idx + num_eval_chunks,
        )
        chunk_pos = loss_mask[0].nonzero(as_tuple=True)[0]
        chunk_logits = logits[:, chunk_pos[:eval_remainder - 1], :]
        chunk_targets = last_eval[:, 1:]

        loss = torch.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.size(-1)),
            chunk_targets.reshape(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_tokens += chunk_targets.numel()

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    return math.exp(avg_loss)


@torch.no_grad()
def compute_context_recovery(
    model: HASTEModel,
    tokenizer,
    sequences: List[Tensor],
    chunk_size: int = 2048,
) -> float:
    """
    Context-recovery metric comparing HASTE against truncation and oracle baselines.

    For each sequence:
      - ppl_trunc: base model on last *chunk_size* tokens only (truncation baseline)
      - ppl_full:  base model on full sequence (oracle, up to 32K)
      - ppl_haste: HASTE compression of prefix, then eval on last *chunk_size*

    context_recovery = (ppl_trunc - ppl_haste) / (ppl_trunc - ppl_full)
    Capped to [0, 1].  If denominator <= 1e-6, context_recovery = 0.0.

    Args:
        model: HASTEModel instance.
        tokenizer: Tokenizer (unused in computation, kept for API consistency).
        sequences: List of pre-tokenized tensors, each with >= 8K tokens.
        chunk_size: Size of the evaluation tail chunk.

    Returns:
        Average context_recovery across all sequences (float in [0, 1]).
    """
    device = next(model.parameters()).device
    base_model = model.base_model
    max_oracle_length = 32768

    recoveries = []

    for seq in sequences:
        if seq.dim() == 1:
            seq = seq.unsqueeze(0)
        seq = seq.to(device)
        seq_len = seq.shape[1]

        if seq_len < chunk_size + 1:
            # Sequence too short for meaningful evaluation
            continue

        # --- Truncation baseline: last chunk_size tokens only ---
        trunc_ids = seq[:, -chunk_size:]
        ppl_trunc = compute_perplexity(base_model, trunc_ids)

        # --- Oracle: full sequence (up to max_oracle_length) ---
        oracle_ids = seq[:, -max_oracle_length:] if seq_len > max_oracle_length else seq
        ppl_full = compute_perplexity(base_model, oracle_ids)

        # --- HASTE: compress prefix, evaluate on last chunk_size ---
        ppl_haste = _compute_haste_perplexity(model, seq, last_chunk_size=chunk_size)

        # --- Context recovery ---
        denom = ppl_trunc - ppl_full
        if denom <= 1e-6:
            recovery = 0.0
        else:
            recovery = (ppl_trunc - ppl_haste) / denom
            recovery = max(0.0, min(1.0, recovery))

        recoveries.append(recovery)

    if not recoveries:
        return 0.0

    return sum(recoveries) / len(recoveries)
