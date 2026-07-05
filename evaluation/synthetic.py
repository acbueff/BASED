"""
Synthetic recall evaluation tests for HASTE.

Needle-in-a-haystack (NIAH) and variable-tracking tests that are
fully self-contained — no external data downloads required.
"""

import random
from typing import List

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from models.haste_model import HASTEModel


# ---------------------------------------------------------------------------
# Filler text generation
# ---------------------------------------------------------------------------

# PG19-style filler paragraphs (public domain prose snippets, hand-written to
# avoid any copyright concerns).  We cycle through these to build haystacks.
_FILLER_PARAGRAPHS = [
    "The morning sun cast long shadows across the cobblestone streets as "
    "merchants began to arrange their stalls. Fresh bread and dried herbs "
    "filled the air with a warm fragrance that drifted lazily through the "
    "narrow alleyways of the old quarter.",

    "Far beyond the ridge, the river wound its way through a valley of "
    "ancient oaks and silver birches. A heron stood motionless at the water's "
    "edge, watching for the faintest ripple that might betray the presence "
    "of a trout beneath the surface.",

    "The library contained volumes dating back several centuries, their "
    "leather bindings cracked with age. Dust motes floated in shafts of "
    "light that fell through the tall arched windows, illuminating rows of "
    "shelves that stretched toward the vaulted ceiling.",

    "A cold wind blew across the open plain, bending the dry grass in long "
    "waves that resembled the surface of a restless sea. Somewhere in the "
    "distance a church bell tolled the hour, its sound thin and fragile "
    "against the vast emptiness of the landscape.",

    "The workshop was cluttered with gears, springs, and half-finished "
    "mechanisms. On the central bench sat a brass device of considerable "
    "complexity, its purpose known only to the elderly inventor who had "
    "spent the better part of a decade perfecting its design.",

    "Rain drummed steadily on the tin roof as the travellers gathered around "
    "the fireplace. Outside, the road had turned to mud, and the horses "
    "stood patiently under the stable awning, steam rising from their flanks "
    "in the cool evening air.",

    "The harbour was crowded with fishing boats returning from the morning "
    "catch. Gulls wheeled overhead, their cries mingling with the shouts of "
    "the dock workers who hauled crates of glistening mackerel onto the "
    "stone quay.",

    "In the garden behind the manor house, roses climbed the south-facing "
    "wall in profusion. A gardener knelt among the flower beds, carefully "
    "transplanting seedlings from the cold frame into their final positions "
    "before the last frost of the season.",
]


def _build_filler_text(target_token_count: int, tokenizer: PreTrainedTokenizerBase) -> str:
    """Build filler text that tokenizes to approximately *target_token_count* tokens."""
    paragraphs = []
    current_count = 0
    idx = 0
    while current_count < target_token_count:
        para = _FILLER_PARAGRAPHS[idx % len(_FILLER_PARAGRAPHS)]
        paragraphs.append(para)
        current_count += len(tokenizer.encode(para, add_special_tokens=False))
        idx += 1
    return " ".join(paragraphs)


def _tokenize_to_length(text: str, tokenizer: PreTrainedTokenizerBase, length: int) -> Tensor:
    """Tokenize *text* and truncate / pad to exactly *length* tokens."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) >= length:
        ids = ids[:length]
    else:
        # Cycle filler tokens to reach the desired length
        while len(ids) < length:
            ids = ids + ids[:length - len(ids)]
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# NIAH (Needle in a Haystack)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_synthetic_niah(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    num_examples: int = 20,
    context_lengths: List[int] = None,
) -> float:
    """
    Needle-in-a-Haystack recall test.

    For each example we:
      1. Generate a haystack of filler text.
      2. Insert a needle sentence ("The secret number is XXXX.") at a random
         depth within the haystack.
      3. Compress the full context through HASTE chunk-by-chunk.
      4. Prompt the model (with the accumulated HASTE state) to predict the
         next token after "The secret number is ".
      5. Score 1 if the model's top-1 prediction is the first token of the
         four-digit number, 0 otherwise.

    Returns the fraction of correct predictions across all examples and
    context lengths (float in [0, 1]).
    """
    if context_lengths is None:
        context_lengths = [4096, 8192]

    device = next(model.parameters()).device
    chunk_size = model.chunk_size
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        for _ in range(num_examples):
            # --- build needle ---
            secret = f"{random.randint(1000, 9999)}"
            needle_sentence = f"The secret number is {secret}."
            needle_ids = tokenizer.encode(needle_sentence, add_special_tokens=False)

            # --- build haystack ---
            filler_text = _build_filler_text(ctx_len + 256, tokenizer)
            filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)

            # Insert needle at a random depth (between 10% and 90%)
            available = ctx_len - len(needle_ids) - 1
            if available < 2:
                continue
            insert_pos = random.randint(max(1, int(available * 0.10)),
                                        int(available * 0.90))
            full_ids = filler_ids[:insert_pos] + needle_ids + filler_ids[insert_pos:]
            full_ids = full_ids[:ctx_len]

            # --- build probe (last chunk ends with the prompt) ---
            probe_text = "The secret number is "
            probe_ids = tokenizer.encode(probe_text, add_special_tokens=False)

            # Append probe tokens at the end
            sequence_ids = full_ids + probe_ids
            sequence = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)

            # --- compress through HASTE chunk by chunk ---
            seq_len = sequence.shape[1]
            state = model.init_state(batch_size=1, device=str(device))
            num_chunks = seq_len // chunk_size
            remainder = seq_len % chunk_size

            logits = None
            for c_idx in range(num_chunks):
                chunk = sequence[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
                logits, state, _ = model.forward_chunk(chunk, state, chunk_idx=c_idx)

            if remainder > 0:
                last_chunk = sequence[:, num_chunks * chunk_size:]
                pad_len = chunk_size - remainder
                padded_chunk = torch.cat([
                    last_chunk,
                    torch.zeros(1, pad_len, dtype=torch.long, device=device),
                ], dim=1)
                logits, state, _ = model.forward_chunk(
                    padded_chunk, state, chunk_idx=num_chunks,
                )
                pred_logits = logits[0, model.num_state_tokens + remainder - 1]
            else:
                pred_logits = logits[0, -1]

            predicted_token = pred_logits.argmax(dim=-1).item()

            # The expected first token of the secret number
            expected_token = tokenizer.encode(secret, add_special_tokens=False)[0]
            if predicted_token == expected_token:
                total_correct += 1
            total_count += 1

    return total_correct / max(total_count, 1)


# ---------------------------------------------------------------------------
# Variable tracking
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_synthetic_variable_tracking(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    num_examples: int = 20,
    context_lengths: List[int] = None,
) -> float:
    """
    Variable-tracking recall test.

    For each example we:
      1. Place "X = <value>" near the start of the context.
      2. Fill the rest with filler text.
      3. Append the probe "X = " at the very end.
      4. Compress through HASTE and check if the model predicts <value>.

    Returns the fraction of correct predictions (float in [0, 1]).
    """
    if context_lengths is None:
        context_lengths = [4096, 8192]

    device = next(model.parameters()).device
    chunk_size = model.chunk_size
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        for _ in range(num_examples):
            # --- build variable assignment ---
            value = random.randint(100, 9999)
            assignment = f"X = {value}"
            assignment_ids = tokenizer.encode(assignment, add_special_tokens=False)

            # --- build filler ---
            filler_text = _build_filler_text(ctx_len + 256, tokenizer)
            filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)

            # Place assignment within first 10% of context
            insert_pos = random.randint(0, max(1, int(ctx_len * 0.10)))
            full_ids = filler_ids[:insert_pos] + assignment_ids + filler_ids[insert_pos:]
            full_ids = full_ids[:ctx_len]

            # --- probe ---
            probe_text = "X = "
            probe_ids = tokenizer.encode(probe_text, add_special_tokens=False)

            sequence_ids = full_ids + probe_ids
            sequence = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)

            # --- compress through HASTE ---
            seq_len = sequence.shape[1]
            state = model.init_state(batch_size=1, device=str(device))
            num_chunks = seq_len // chunk_size
            remainder = seq_len % chunk_size

            logits = None
            for c_idx in range(num_chunks):
                chunk = sequence[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
                logits, state, _ = model.forward_chunk(chunk, state, chunk_idx=c_idx)

            if remainder > 0:
                last_chunk = sequence[:, num_chunks * chunk_size:]
                pad_len = chunk_size - remainder
                padded_chunk = torch.cat([
                    last_chunk,
                    torch.zeros(1, pad_len, dtype=torch.long, device=device),
                ], dim=1)
                logits, state, _ = model.forward_chunk(
                    padded_chunk, state, chunk_idx=num_chunks,
                )
                pred_logits = logits[0, model.num_state_tokens + remainder - 1]
            else:
                pred_logits = logits[0, -1]

            predicted_token = pred_logits.argmax(dim=-1).item()
            expected_token = tokenizer.encode(str(value), add_special_tokens=False)[0]

            if predicted_token == expected_token:
                total_correct += 1
            total_count += 1

    return total_correct / max(total_count, 1)
