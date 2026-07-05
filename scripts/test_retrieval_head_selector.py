"""
Phase 8 Diagnostic: Test retrieval-head attention as a token selection signal.

End-to-end test:
  1. Load retrieval head identification results
  2. Load trained HASTE model with eager attention (for attention weights)
  3. Run RULER NIAH, using retrieval-head attention to score tokens
  4. Compare against 0.117 ceiling and 0.383 truncation

This is a diagnostic — not integrated into the training pipeline.
If NIAH > 0.20, the signal is promising and worth full integration.
"""

import sys
import os
import json
import random
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONUNBUFFERED"] = "1"
logging.basicConfig(level=logging.INFO, format="%(message)s")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from constants import PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer


def load_retrieval_heads(path, top_k=17):
    with open(path) as f:
        data = json.load(f)
    heads = [(h["layer"], h["head"]) for h in data["retrieval_heads"][:top_k]]
    print(f"Loaded {len(heads)} retrieval heads from {path}")
    return heads


def load_haystack(tokenizer, num_tokens=50000):
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    all_ids = []
    for ex in ds:
        ids = tokenizer.encode(ex["text"], add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= num_tokens:
            break
    return all_ids[:num_tokens]


def score_tokens_by_retrieval_heads(attentions, retrieval_heads, chunk_offset, chunk_len):
    """Score chunk tokens by total attention received from retrieval heads.

    Args:
        attentions: tuple of (n_layers,) tensors, each (B, n_heads, S, S)
        retrieval_heads: list of (layer_idx, head_idx)
        chunk_offset: where chunk tokens start in the sequence
        chunk_len: number of chunk tokens

    Returns:
        scores: (1, chunk_len)
    """
    device = attentions[0].device
    scores = torch.zeros(1, chunk_len, device=device)

    for layer_idx, head_idx in retrieval_heads:
        attn = attentions[layer_idx]  # (B, n_heads, S, S)
        head_attn = attn[0, head_idx]  # (S, S)
        # Sum attention received by each chunk position from all query positions
        received = head_attn[:, chunk_offset:chunk_offset + chunk_len].sum(dim=0)
        scores[0] += received

    return scores


@torch.no_grad()
def run_niah_with_retrieval_heads(
    model,
    tokenizer,
    retrieval_heads,
    context_lengths=None,
    num_examples=10,
    depths=None,
):
    """Run RULER NIAH using retrieval-head attention for token selection."""
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]
    if depths is None:
        depths = [0.1, 0.25, 0.5, 0.75, 0.9]

    device = str(next(model.parameters()).device)
    chunk_size = model.chunk_size
    m = model.num_state_tokens
    max_retained = 256

    haystack_ids = load_haystack(tokenizer)
    rng = random.Random(42)

    results = {}
    total_correct = 0
    total_count = 0

    # We need attention weights, so we must use eager attention.
    # The base model should have been loaded with attn_implementation="eager"
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    for ctx_len in context_lengths:
        correct = 0
        count = 0

        for depth in depths:
            for _ in range(num_examples // len(depths) or 1):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)

                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)

                hay = haystack_ids[:ctx_len]
                insert_pos = int(depth * (len(hay) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(hay) - len(needle_ids) - 1))

                full_ids = hay[:insert_pos] + needle_ids + hay[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids

                # Process through HASTE chunk by chunk
                state = model.init_state(1, device)
                ret_ids = None
                ret_pos = None
                ret_sc = None

                seq_len = len(full_ids)
                num_chunks = seq_len // chunk_size
                remainder = seq_len % chunk_size

                logits = None
                for c_idx in range(num_chunks):
                    chunk = torch.tensor(
                        full_ids[c_idx * chunk_size:(c_idx + 1) * chunk_size],
                        dtype=torch.long, device=device,
                    ).unsqueeze(0)

                    logits, state, loss_mask = model.forward_chunk(
                        chunk, state, chunk_idx=c_idx,
                        retained_ids=ret_ids, retained_positions=ret_pos,
                    )

                    # Get attention from the base model for this forward pass
                    # We need to re-run with output_attentions=True
                    # Build the same input that forward_chunk built
                    inject_kwargs = _build_inject_kwargs(model, state, chunk, c_idx, ret_ids, ret_pos)
                    model_inputs = model.injector.prepare_inputs(**inject_kwargs)
                    model_inputs.pop("_loss_mask", None)
                    model_inputs.pop("_kv_injection", None)
                    model_inputs["output_attentions"] = True

                    attn_outputs = model.base_model(**model_inputs)
                    attentions = attn_outputs.attentions

                    # Score chunk tokens by retrieval-head attention
                    total_seq = logits.shape[1]
                    chunk_offset = total_seq - chunk_size
                    rh_scores = score_tokens_by_retrieval_heads(
                        attentions, retrieval_heads, chunk_offset, chunk_size,
                    )

                    # Select top tokens
                    n_select = min(max_retained // 2, chunk_size)
                    _, top_idx = rh_scores.topk(n_select, dim=1)
                    new_ids = torch.gather(chunk, 1, top_idx)
                    new_pos = (top_idx + c_idx * chunk_size).long()
                    new_sc = torch.gather(rh_scores, 1, top_idx)

                    if ret_ids is None:
                        ret_ids = new_ids
                        ret_pos = new_pos
                        ret_sc = new_sc
                    else:
                        all_ids = torch.cat([ret_ids, new_ids], dim=1)
                        all_pos = torch.cat([ret_pos, new_pos], dim=1)
                        all_sc = torch.cat([ret_sc, new_sc], dim=1)
                        k = min(max_retained, all_ids.shape[1])
                        _, top_k = all_sc.topk(k, dim=1)
                        ret_ids = torch.gather(all_ids, 1, top_k)
                        ret_pos = torch.gather(all_pos, 1, top_k)
                        ret_sc = torch.gather(all_sc, 1, top_k)
                        # Sort by position
                        sort_idx = ret_pos.argsort(dim=1)
                        ret_ids = torch.gather(ret_ids, 1, sort_idx)
                        ret_pos = torch.gather(ret_pos, 1, sort_idx)
                        ret_sc = torch.gather(ret_sc, 1, sort_idx)

                    del attentions, attn_outputs
                    torch.cuda.empty_cache()

                # Handle remainder
                if remainder > 0:
                    last_chunk = full_ids[num_chunks * chunk_size:]
                    pad_len = chunk_size - remainder
                    padded_ids = last_chunk + [tokenizer.pad_token_id or 0] * pad_len
                    chunk = torch.tensor(padded_ids, dtype=torch.long, device=device).unsqueeze(0)
                    logits, state, loss_mask = model.forward_chunk(
                        chunk, state, chunk_idx=num_chunks,
                        retained_ids=ret_ids, retained_positions=ret_pos,
                    )
                    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
                    pred_logits = logits[0, chunk_positions[remainder - 1]]
                else:
                    pred_logits = logits[0, -1]

                predicted = pred_logits.argmax(dim=-1).item()
                expected = tokenizer.encode(secret, add_special_tokens=False)[0]

                if predicted == expected:
                    correct += 1
                count += 1

        accuracy = correct / max(count, 1)
        results[f"niah_{ctx_len // 1024}k"] = accuracy
        total_correct += correct
        total_count += count
        print(f"  NIAH {ctx_len // 1024}K: {accuracy:.3f} ({correct}/{count})")

    results["niah_overall"] = total_correct / max(total_count, 1)
    return results


def _build_inject_kwargs(model, state, chunk_ids, chunk_idx, ret_ids, ret_pos):
    """Reconstruct the injector kwargs from forward_chunk logic."""
    B, C = chunk_ids.shape
    m = model.num_state_tokens
    device = chunk_ids.device

    injected_state = model.position.apply_position_embedding(state)
    state_position_ids = model.position.assign_positions(
        batch_size=B, chunk_idx=chunk_idx, chunk_size=C, device=device,
    )
    chunk_start = model.position.get_chunk_start_position(chunk_idx, C)
    chunk_position_ids = torch.arange(
        chunk_start, chunk_start + C, device=device,
    ).unsqueeze(0).expand(B, -1)

    chunk_embeds = model._get_chunk_embeds(chunk_ids)
    chunk_attention_mask = torch.ones(B, C, device=device, dtype=torch.long)

    retained_embeds = None
    if ret_ids is not None and ret_ids.shape[1] > 0:
        retained_embeds = model._get_chunk_embeds(ret_ids)

    kwargs = dict(
        state_tokens=injected_state,
        chunk_embeds=chunk_embeds,
        chunk_attention_mask=chunk_attention_mask,
        chunk_position_ids=chunk_position_ids,
        state_position_ids=state_position_ids,
    )
    if retained_embeds is not None:
        kwargs["retained_embeds"] = retained_embeds
        kwargs["retained_position_ids"] = ret_pos

    return kwargs


def main():
    heads_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "retrieval_heads_qwen25_1.5b.json",
    )
    if not os.path.exists(heads_path):
        print(f"ERROR: Run identify_retrieval_heads.py first to create {heads_path}")
        sys.exit(1)

    retrieval_heads = load_retrieval_heads(heads_path)

    print("Building HASTE model with eager attention...")
    # We need the base model with eager attention for attention weight extraction
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B",
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )

    model = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=32,
        chunk_size=2048,
        extraction_layer="final",
    )

    # Load trained weights if available
    ckpt_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "checkpoints", "hybrid_base", "haste_trainable.pt",
    )
    if os.path.exists(ckpt_path):
        print(f"Loading trained weights from {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cuda", weights_only=True)
        model.load_state_dict(state_dict, strict=False)
    else:
        print("WARNING: No trained checkpoint found, using random HASTE weights")

    model.eval()
    model.to(dtype=torch.bfloat16, device="cuda")

    # Set up token retainer (strategy doesn't matter, we score manually)
    model.token_retainer = TokenRetainer(max_retained=256, strategy="retrieval_head")
    model.token_retainer._tokenizer = tokenizer

    print("\n" + "=" * 60)
    print("Retrieval-Head Token Selection Diagnostic")
    print("=" * 60)
    print(f"Retrieval heads: {len(retrieval_heads)}")
    print(f"Baselines: NTP-ceiling=0.117, Truncation=0.383, Oracle=0.667")
    print()

    results = run_niah_with_retrieval_heads(
        model, tokenizer, retrieval_heads,
        context_lengths=[4096, 8192],
        num_examples=10,
    )

    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    for k, v in sorted(results.items()):
        print(f"  {k}: {v:.4f}")

    niah = results["niah_overall"]
    print(f"\n  vs NTP ceiling (0.117): {'BREAKS CEILING' if niah > 0.15 else 'same ceiling'}")
    print(f"  vs Truncation (0.383):  {'BEATS' if niah > 0.383 else 'below'}")
    print(f"  vs Oracle (0.667):      {niah/0.667*100:.1f}% of oracle")


if __name__ == "__main__":
    main()
