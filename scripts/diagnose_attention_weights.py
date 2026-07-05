#!/usr/bin/env python
"""
Diagnostic: Measure attention weight distribution across retained vs chunk positions
in HASTE's frozen Qwen2.5-1.5B decoder during a single NIAH trial.

Tests hypothesis: retrieval heads completely ignore retained token embeddings
when prepended via inputs_embeds, explaining the 0.350 NIAH score regardless
of whether 0 or 512 retained tokens are used.

Layout:  [soft_state (m=32) | retained (k=256) | chunk (C=2048)]
Positions: [0..31]            [32..287]           [288..2335]
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from constants import BASE_MODEL_ID, MODELS_CACHE, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer

# ── Config ───────────────────────────────────────────────────────────────────
NUM_STATE_TOKENS = 32
MAX_RETAINED = 256
CHUNK_SIZE = 2048
REENCODE_LAYERS = 14
CONTEXT_LEN = 4096
NEEDLE_DEPTH = 0.5
SEED = 42

RETRIEVAL_HEADS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "retrieval_heads_qwen25_1.5b.json",
)


def load_retrieval_heads(path, top_k=17):
    with open(path) as f:
        data = json.load(f)
    heads = data["retrieval_heads"][:top_k]
    return [(h["layer"], h["head"], h["score"]) for h in heads]


def build_haste_model(base_model, tokenizer):
    """Build HASTE model with retention enabled, surprise strategy."""
    haste = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=NUM_STATE_TOKENS,
        chunk_size=CHUNK_SIZE,
        extraction_layer="final",
        encoder_kwargs={"mlp_hidden_factor": 2},
    ).to(device="cuda", dtype=torch.bfloat16)

    retainer = TokenRetainer(max_retained=MAX_RETAINED, strategy="surprise")
    retainer._tokenizer = tokenizer
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = REENCODE_LAYERS

    return haste


def build_niah_trial(tokenizer, context_len, depth):
    """Build a single NIAH trial: haystack + needle + probe."""
    random.seed(SEED)
    secret = f"{random.randint(1000, 9999)}"
    needle = f"The special code is {secret}."
    probe = "The special code is "

    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    probe_ids = tokenizer.encode(probe, add_special_tokens=False)

    # Load haystack
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    haystack_text = ""
    for ex in ds:
        if len(ex["text"]) > 50000:
            haystack_text = ex["text"]
            break
    haystack_ids = tokenizer.encode(haystack_text, add_special_tokens=False)[:context_len]

    insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
    insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

    full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
    full_ids = full_ids[:context_len] + probe_ids

    return full_ids, secret, needle_ids, probe_ids


class AttentionCapture:
    """Hook-based attention weight capture for all layers."""

    def __init__(self, model):
        self.hooks = []
        self.captured = {}  # layer_idx -> (B, num_heads, S, S)
        self._install_hooks(model)

    def _install_hooks(self, base_model):
        inner = getattr(base_model, "model", None)
        if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
            inner = inner.model
        if inner is None or not hasattr(inner, "layers"):
            raise RuntimeError("Cannot find model.layers")

        for layer_idx in range(len(inner.layers)):
            attn_module = inner.layers[layer_idx].self_attn

            def make_hook(li):
                def hook_fn(module, args, kwargs, output):
                    # output is (attn_output, attn_weights)
                    # attn_weights shape: (B, num_heads, S, S) with eager attention
                    if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                        self.captured[li] = output[1].detach().cpu()
                return hook_fn

            h = attn_module.register_forward_hook(make_hook(layer_idx), with_kwargs=True)
            self.hooks.append(h)

    def clear(self):
        self.captured = {}

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def process_through_haste(haste_model, sequence_ids, device):
    """Process sequence through HASTE chunk by chunk, returning state for last chunk.

    Returns:
        last_chunk_input_ids: the input_ids of the last chunk
        retained_ids: retained token IDs fed to last chunk
        retained_positions: positions of retained tokens
        num_prefix_chunks: number of prefix chunks processed
    """
    chunk_size = haste_model.chunk_size
    seq_len = len(sequence_ids)
    sequence = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)

    state = haste_model.init_state(batch_size=1, device=device)
    retainer = haste_model.token_retainer

    retained_ids = None
    retained_positions = None
    retained_scores = None

    # Determine chunk split
    if seq_len <= chunk_size:
        num_prefix_chunks = 0
    else:
        prefix_len = seq_len - chunk_size
        num_prefix_chunks = prefix_len // chunk_size

    # Process prefix chunks (no attention capture needed)
    for c_idx in range(num_prefix_chunks):
        start = c_idx * chunk_size
        end = start + chunk_size
        chunk = sequence[:, start:end]

        logits, state, loss_mask = haste_model.forward_chunk(
            chunk, state, chunk_idx=c_idx,
            retained_ids=retained_ids, retained_positions=retained_positions,
        )

        # Score and select tokens for retention
        new_ids, new_pos, new_sc = retainer.score_and_select(
            chunk, chunk_start_pos=c_idx * chunk_size,
            logits=logits, loss_mask=loss_mask,
        )
        retained_ids, retained_positions, retained_scores = retainer.merge_buffer(
            retained_ids, retained_positions, retained_scores,
            new_ids, new_pos, new_sc,
        )

    # Prepare last chunk
    last_start = num_prefix_chunks * chunk_size
    last_chunk = sequence[:, last_start:]
    actual_len = last_chunk.shape[1]
    if actual_len < chunk_size:
        pad_len = chunk_size - actual_len
        last_chunk = torch.cat([
            last_chunk,
            torch.zeros(1, pad_len, dtype=torch.long, device=device),
        ], dim=1)
    elif actual_len > chunk_size:
        overflow = actual_len - chunk_size
        last_chunk = last_chunk[:, overflow:]
        actual_len = chunk_size

    return last_chunk, retained_ids, retained_positions, state, num_prefix_chunks, actual_len


def analyze_attention_weights(captured_attns, retrieval_heads, m, k, C, actual_len):
    """Analyze attention distribution across state/retained/chunk segments.

    Args:
        captured_attns: dict layer_idx -> (B, num_heads, S, S) attention weights
        retrieval_heads: list of (layer, head, score)
        m: num state tokens
        k: num retained tokens
        C: chunk size
        actual_len: actual number of meaningful tokens in chunk
    """
    total_seq_len = m + k + C
    state_range = (0, m)          # [0, 32)
    retained_range = (m, m + k)   # [32, 288)
    chunk_range = (m + k, m + k + C)  # [288, 2336)

    # Probe is the LAST meaningful token in the chunk segment
    # actual_len tokens in chunk, probe is the last one
    probe_pos_in_seq = m + k + actual_len - 1

    print(f"\n{'='*80}")
    print(f"ATTENTION WEIGHT ANALYSIS")
    print(f"{'='*80}")
    print(f"Sequence layout: [state 0..{m-1}] [retained {m}..{m+k-1}] [chunk {m+k}..{m+k+C-1}]")
    print(f"Total sequence length: {total_seq_len}")
    print(f"Probe token position in sequence: {probe_pos_in_seq}")
    print(f"Actual meaningful chunk tokens: {actual_len}")
    print()

    # Header
    print(f"{'Layer':>5} {'Head':>4} {'Score':>7} | "
          f"{'State':>8} {'Retained':>8} {'Chunk':>8} | "
          f"{'MaxRetAttn':>10} {'ArgmaxRetPos':>12}")
    print("-" * 90)

    all_retained_fracs = []
    all_max_retained = []

    for layer_idx, head_idx, head_score in retrieval_heads:
        if layer_idx not in captured_attns:
            print(f"L{layer_idx:>3} H{head_idx:>2}  {head_score:.4f} | MISSING (layer not captured)")
            continue

        attn = captured_attns[layer_idx]  # (1, num_heads, S, S)
        # Get attention from probe position to all positions
        probe_attn = attn[0, head_idx, probe_pos_in_seq, :]  # (S,)

        # Compute fractions
        state_attn = probe_attn[state_range[0]:state_range[1]].sum().item()
        retained_attn = probe_attn[retained_range[0]:retained_range[1]].sum().item()
        chunk_attn = probe_attn[chunk_range[0]:chunk_range[1]].sum().item()
        total = state_attn + retained_attn + chunk_attn

        if total > 0:
            state_frac = state_attn / total
            retained_frac = retained_attn / total
            chunk_frac = chunk_attn / total
        else:
            state_frac = retained_frac = chunk_frac = 0.0

        # Max attention to any single retained position
        ret_weights = probe_attn[retained_range[0]:retained_range[1]]
        max_ret_attn = ret_weights.max().item()
        argmax_ret_pos = ret_weights.argmax().item() + m  # position in sequence

        print(f"L{layer_idx:>3} H{head_idx:>2}  {head_score:.4f} | "
              f"{state_frac:>7.4f}  {retained_frac:>7.4f}  {chunk_frac:>7.4f} | "
              f"{max_ret_attn:>10.6f}  {argmax_ret_pos:>10d}")

        all_retained_fracs.append(retained_frac)
        all_max_retained.append(max_ret_attn)

    print("-" * 90)

    if all_retained_fracs:
        print(f"\nSUMMARY across {len(all_retained_fracs)} retrieval heads:")
        print(f"  Mean attention fraction to RETAINED: {sum(all_retained_fracs)/len(all_retained_fracs):.6f}")
        print(f"  Max attention fraction to RETAINED:  {max(all_retained_fracs):.6f}")
        print(f"  Min attention fraction to RETAINED:  {min(all_retained_fracs):.6f}")
        print(f"  Max single-position retained attn:   {max(all_max_retained):.6f}")
        print()

    # Also check ALL heads (not just retrieval) to see if ANY head attends to retained
    print(f"\n{'='*80}")
    print("FULL LAYER SCAN: Top attention to retained across ALL 12 heads")
    print(f"{'='*80}")
    top_retained_heads = []
    for layer_idx in sorted(captured_attns.keys()):
        attn = captured_attns[layer_idx]
        for h in range(attn.shape[1]):
            probe_attn = attn[0, h, probe_pos_in_seq, :]
            ret_frac = probe_attn[retained_range[0]:retained_range[1]].sum().item()
            total = probe_attn.sum().item()
            if total > 0:
                ret_frac_norm = ret_frac / total
            else:
                ret_frac_norm = 0.0
            top_retained_heads.append((layer_idx, h, ret_frac_norm))

    top_retained_heads.sort(key=lambda x: -x[2])
    print(f"\nTop 20 heads by attention to retained tokens (from probe pos):")
    print(f"{'Layer':>5} {'Head':>4} {'RetainedFrac':>12}")
    print("-" * 25)
    for layer_idx, h, frac in top_retained_heads[:20]:
        is_retrieval = any(l == layer_idx and hd == h for l, hd, _ in retrieval_heads)
        marker = " *RH*" if is_retrieval else ""
        print(f"L{layer_idx:>3} H{h:>2}  {frac:>11.6f}{marker}")

    # Also: compare with a baseline — what does attention look like for a
    # NON-probe token deep in the chunk?
    mid_chunk_pos = m + k + actual_len // 2
    print(f"\n{'='*80}")
    print(f"CONTROL: Attention from mid-chunk position ({mid_chunk_pos}) in retrieval heads")
    print(f"{'='*80}")
    print(f"{'Layer':>5} {'Head':>4} | {'State':>8} {'Retained':>8} {'Chunk':>8}")
    print("-" * 50)
    for layer_idx, head_idx, _ in retrieval_heads:
        if layer_idx not in captured_attns:
            continue
        attn = captured_attns[layer_idx]
        mid_attn = attn[0, head_idx, mid_chunk_pos, :]
        s = mid_attn[state_range[0]:state_range[1]].sum().item()
        r = mid_attn[retained_range[0]:retained_range[1]].sum().item()
        c = mid_attn[chunk_range[0]:chunk_range[1]].sum().item()
        t = s + r + c
        if t > 0:
            print(f"L{layer_idx:>3} H{head_idx:>2}  | {s/t:>7.4f}  {r/t:>7.4f}  {c/t:>7.4f}")


def main():
    device = "cuda"
    torch.manual_seed(SEED)
    random.seed(SEED)

    print("Loading retrieval heads...")
    retrieval_heads = load_retrieval_heads(RETRIEVAL_HEADS_PATH)
    print(f"  {len(retrieval_heads)} retrieval heads loaded")
    for l, h, s in retrieval_heads:
        print(f"    L{l} H{h} score={s:.4f}")

    print("\nLoading base model with eager attention...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        cache_dir=MODELS_CACHE,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",  # CRITICAL: needed to get attention weights
    ).to(device)
    base_model.eval()

    print("Building HASTE model...")
    haste_model = build_haste_model(base_model, tokenizer)
    haste_model.eval()

    print(f"  State tokens (m): {NUM_STATE_TOKENS}")
    print(f"  Max retained (k): {MAX_RETAINED}")
    print(f"  Chunk size (C):   {CHUNK_SIZE}")
    print(f"  Re-encode layers: {REENCODE_LAYERS}")

    print("\nBuilding NIAH trial...")
    full_ids, secret, needle_ids, probe_ids = build_niah_trial(
        tokenizer, CONTEXT_LEN, NEEDLE_DEPTH
    )
    print(f"  Total tokens: {len(full_ids)}")
    print(f"  Secret: {secret}")
    print(f"  Needle: {tokenizer.decode(needle_ids)}")
    print(f"  Probe:  {tokenizer.decode(probe_ids)}")

    print("\nProcessing prefix chunks through HASTE...")
    with torch.no_grad():
        last_chunk, retained_ids, retained_pos, state, n_prefix, actual_len = \
            process_through_haste(haste_model, full_ids, device)

    print(f"  Prefix chunks processed: {n_prefix}")
    if retained_ids is not None:
        print(f"  Retained buffer size: {retained_ids.shape[1]}")
        # Show what tokens were retained
        ret_tokens = tokenizer.decode(retained_ids[0][:20].tolist())
        print(f"  First 20 retained tokens: {ret_tokens!r}")
    else:
        print("  WARNING: No retained tokens!")

    k = retained_ids.shape[1] if retained_ids is not None else 0
    m = NUM_STATE_TOKENS

    print(f"\nInstalling attention hooks on all {base_model.config.num_hidden_layers} layers...")
    capture = AttentionCapture(base_model)

    print("Running last chunk forward pass with attention capture...")
    with torch.no_grad():
        logits, final_state, loss_mask = haste_model.forward_chunk(
            last_chunk, state, chunk_idx=n_prefix,
            retained_ids=retained_ids, retained_positions=retained_pos,
        )

    print(f"  Captured attention from {len(capture.captured)} layers")

    # Check prediction
    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    pred_logits = logits[0, chunk_positions[actual_len - 1]]
    predicted_token = pred_logits.argmax(dim=-1).item()
    expected_token = tokenizer.encode(secret, add_special_tokens=False)[0]
    predicted_text = tokenizer.decode([predicted_token])
    print(f"\n  Predicted token: {predicted_text!r} (id={predicted_token})")
    print(f"  Expected token:  {secret!r} first token id={expected_token}")
    print(f"  Correct: {predicted_token == expected_token}")

    # Analyze
    analyze_attention_weights(
        capture.captured, retrieval_heads,
        m=m, k=k, C=CHUNK_SIZE, actual_len=actual_len,
    )

    # Bonus: verify that attention weights sum to ~1
    print(f"\n{'='*80}")
    print("SANITY CHECK: attention weight sums for probe position")
    print(f"{'='*80}")
    probe_pos = m + k + actual_len - 1
    for layer_idx in [8, 14, 19, 20]:
        if layer_idx in capture.captured:
            attn = capture.captured[layer_idx]
            for h in range(attn.shape[1]):
                s = attn[0, h, probe_pos, :probe_pos+1].sum().item()
                if h == 0:
                    print(f"  L{layer_idx} H{h}: sum={s:.6f} (should be ~1.0)")

    capture.remove()
    print("\nDone.")


if __name__ == "__main__":
    main()
