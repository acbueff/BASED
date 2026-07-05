"""
Baseline perplexity computations for HASTE evaluation.

Provides truncation and oracle (full-context) perplexity baselines
that HASTE's context_recovery metric is measured against.
"""

import math
from typing import List

import torch
from torch import Tensor
from transformers import PreTrainedModel

from evaluation.perplexity import compute_perplexity


@torch.no_grad()
def compute_truncation_perplexity(
    base_model: PreTrainedModel,
    tokenizer,
    sequences: List[Tensor],
    chunk_size: int,
) -> float:
    """
    Truncation baseline: run the base model on only the last *chunk_size*
    tokens of each sequence.

    Args:
        base_model: HuggingFace causal LM.
        tokenizer: Tokenizer (unused; kept for API consistency).
        sequences: List of pre-tokenized tensors.
        chunk_size: Number of trailing tokens to evaluate on.

    Returns:
        Average perplexity across all sequences.
    """
    device = next(base_model.parameters()).device
    perplexities = []

    for seq in sequences:
        if seq.dim() == 1:
            seq = seq.unsqueeze(0)
        seq = seq.to(device)

        if seq.shape[1] < chunk_size:
            trunc = seq
        else:
            trunc = seq[:, -chunk_size:]

        ppl = compute_perplexity(base_model, trunc)
        perplexities.append(ppl)

    if not perplexities:
        return float("inf")

    return sum(perplexities) / len(perplexities)


@torch.no_grad()
def compute_oracle_perplexity(
    base_model: PreTrainedModel,
    tokenizer,
    sequences: List[Tensor],
    max_length: int = 32768,
) -> float:
    """
    Oracle baseline: run the base model on the full sequence (up to
    *max_length* tokens).

    Args:
        base_model: HuggingFace causal LM.
        tokenizer: Tokenizer (unused; kept for API consistency).
        sequences: List of pre-tokenized tensors.
        max_length: Maximum number of tokens to feed (from the end of each
                    sequence) to stay within the model's context window.

    Returns:
        Average perplexity across all sequences.
    """
    device = next(base_model.parameters()).device
    perplexities = []

    for seq in sequences:
        if seq.dim() == 1:
            seq = seq.unsqueeze(0)
        seq = seq.to(device)

        if seq.shape[1] > max_length:
            seq = seq[:, -max_length:]

        ppl = compute_perplexity(base_model, seq)
        perplexities.append(ppl)

    if not perplexities:
        return float("inf")

    return sum(perplexities) / len(perplexities)
