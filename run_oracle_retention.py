"""
Oracle Retention Test: Can the frozen decoder retrieve RULER needles
if they are placed DIRECTLY in the hybrid retention buffer?

This bypasses surprise-based selection entirely — the retention buffer
contains the literal needle tokens. If the decoder STILL can't retrieve
them, the bottleneck is absolute (decoder can't query prefix tokens at all).
If it CAN, then NER-guided token selection is viable.

Setup:
  1. Train best config with prepend_hybrid (soft + raw retention)
  2. At eval time, build RULER examples
  3. For each example, find the needle token positions and inject them
     directly into the retention buffer
  4. Run HASTE forward with oracle-selected retained tokens
  5. Compare RULER scores: oracle vs surprise-based vs soft-only vs truncation
"""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"

import torch
import importlib
from typing import List, Dict, Optional

print("=" * 60, flush=True)
print("ORACLE RETENTION TEST", flush=True)
print("=" * 60, flush=True)

# ============================================================
# Step 1: Train hybrid model
# ============================================================
print("\n--- Training hybrid model (m=32 soft + k=256 raw) ---", flush=True)

import haste_pipeline
importlib.reload(haste_pipeline)

haste_pipeline.ENCODER_TYPE = "mean_pool"
haste_pipeline.ACCUMULATOR_TYPE = "neural_memory"
haste_pipeline.INJECTOR_TYPE = "prepend_hybrid"
haste_pipeline.NUM_STATE_TOKENS = 32
haste_pipeline.EXTRACTION_LAYER = "final"
haste_pipeline.MODEL_SIZE = "1.5B"
haste_pipeline.MODEL_ID_OVERRIDE = None
haste_pipeline.DELTA_SELF_STUDY = 0.0
haste_pipeline.RETENTION_ENABLED = True
haste_pipeline.MAX_RETAINED_TOKENS = 256
haste_pipeline.RETENTION_STRATEGY = "surprise"
haste_pipeline.TOTAL_TRAIN_STEPS = 2000
haste_pipeline.SEED_OFFSET = 0
haste_pipeline.EPSILON_NEEDLE = 0.0
haste_pipeline.ZETA_DIVERSITY = 0.0
haste_pipeline.SELECTIVE_LORA_ENABLED = False

result = haste_pipeline.build_and_train(mode="quick")
model = result["model"]
tokenizer = result["tokenizer"]

print(f"  Training loss: {result['training_metrics'].get('final_loss', 'N/A')}", flush=True)

# ============================================================
# Step 2: RULER evaluation functions
# ============================================================
from datasets import load_dataset
from constants import PG19_DATASET_ID


def load_haystack_texts(num_docs=10, min_tokens=50000):
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    texts = []
    for ex in ds:
        if len(ex["text"]) > min_tokens:
            texts.append(ex["text"])
            if len(texts) >= num_docs:
                break
    return texts


def build_haystack(tokenizer, target_len, haystack_texts):
    all_ids = []
    for text in haystack_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= target_len:
            break
    return all_ids[:target_len]


@torch.no_grad()
def run_ruler_with_oracle(
    model, tokenizer, mode="oracle",
    context_lengths=None, num_examples=10, depths=None,
):
    """
    Run RULER NIAH with different retention modes:
      "oracle"    — inject literal needle tokens into retention buffer
      "surprise"  — normal surprise-based selection (baseline for hybrid)
      "soft_only" — no retention, just soft state tokens
    """
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]
    if depths is None:
        depths = [0.1, 0.25, 0.5, 0.75, 0.9]

    device = str(next(model.parameters()).device)
    haystack_texts = load_haystack_texts()
    chunk_size = model.chunk_size

    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    results = {}
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        correct = 0
        count = 0

        for depth in depths:
            for _ in range(num_examples // len(depths) or 1):
                secret = f"{random.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)

                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)

                haystack_ids = build_haystack(tokenizer, ctx_len, haystack_texts)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids

                # Process through HASTE chunks
                sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                seq_len = sequence.shape[1]
                state = model.init_state(batch_size=1, device=device)

                num_chunks = seq_len // chunk_size
                remainder = seq_len % chunk_size

                ret_ids = None
                ret_pos = None
                ret_sc = None

                # Track which chunk contains the needle
                needle_start_in_seq = insert_pos
                needle_end_in_seq = insert_pos + len(needle_ids)

                for c_idx in range(num_chunks):
                    chunk_start = c_idx * chunk_size
                    chunk_end = (c_idx + 1) * chunk_size
                    chunk = sequence[:, chunk_start:chunk_end]

                    logits, state, loss_mask = model.forward_chunk(
                        chunk, state, chunk_idx=c_idx,
                        retained_ids=ret_ids, retained_positions=ret_pos,
                    )

                    if mode == "oracle" and has_retainer:
                        # Check if needle is in this chunk
                        if needle_start_in_seq < chunk_end and needle_end_in_seq > chunk_start:
                            # Needle overlaps with this chunk
                            local_start = max(0, needle_start_in_seq - chunk_start)
                            local_end = min(chunk_size, needle_end_in_seq - chunk_start)
                            oracle_ids = chunk[:, local_start:local_end]
                            oracle_pos = torch.arange(
                                chunk_start + local_start,
                                chunk_start + local_end,
                                device=device,
                            ).unsqueeze(0)
                            oracle_sc = torch.ones(1, oracle_ids.shape[1], device=device) * 999.0

                            if ret_ids is not None:
                                ret_ids = torch.cat([ret_ids, oracle_ids], dim=1)
                                ret_pos = torch.cat([ret_pos, oracle_pos], dim=1)
                                ret_sc = torch.cat([ret_sc, oracle_sc], dim=1)
                            else:
                                ret_ids = oracle_ids
                                ret_pos = oracle_pos
                                ret_sc = oracle_sc

                            # Trim to max retained
                            max_ret = model.token_retainer.max_retained
                            if ret_ids.shape[1] > max_ret:
                                topk = ret_sc[0].topk(max_ret).indices
                                topk_sorted = topk.sort().values
                                ret_ids = ret_ids[:, topk_sorted]
                                ret_pos = ret_pos[:, topk_sorted]
                                ret_sc = ret_sc[:, topk_sorted]
                        else:
                            # Non-needle chunk: use surprise selection normally
                            surprise = model.token_retainer.compute_surprise(logits, chunk, loss_mask)
                            n_ids, n_pos, n_sc = model.token_retainer.select_tokens(
                                chunk, surprise, chunk_start_pos=c_idx * chunk_size,
                            )
                            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                                ret_ids, ret_pos, ret_sc, n_ids, n_pos, n_sc,
                            )

                    elif mode == "surprise" and has_retainer:
                        surprise = model.token_retainer.compute_surprise(logits, chunk, loss_mask)
                        n_ids, n_pos, n_sc = model.token_retainer.select_tokens(
                            chunk, surprise, chunk_start_pos=c_idx * chunk_size,
                        )
                        ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                            ret_ids, ret_pos, ret_sc, n_ids, n_pos, n_sc,
                        )

                    elif mode == "soft_only":
                        pass  # No retention

                # Handle remainder
                if remainder > 0:
                    last_chunk = sequence[:, num_chunks * chunk_size:]
                    pad_len = chunk_size - remainder
                    padded = torch.cat([
                        last_chunk,
                        torch.zeros(1, pad_len, dtype=torch.long, device=device),
                    ], dim=1)
                    logits, state, loss_mask = model.forward_chunk(
                        padded, state, chunk_idx=num_chunks,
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

    results["niah_overall"] = total_correct / max(total_count, 1)
    return results


# ============================================================
# Step 3: Run all three modes
# ============================================================
random.seed(42)

print("\n--- Running RULER: Oracle retention ---", flush=True)
random.seed(42)
oracle_results = run_ruler_with_oracle(model, tokenizer, mode="oracle",
    context_lengths=[4096, 8192, 16384], num_examples=20)
print(f"  Oracle: {json.dumps({k: round(v, 4) for k, v in oracle_results.items()})}", flush=True)

print("\n--- Running RULER: Surprise retention ---", flush=True)
random.seed(42)
surprise_results = run_ruler_with_oracle(model, tokenizer, mode="surprise",
    context_lengths=[4096, 8192, 16384], num_examples=20)
print(f"  Surprise: {json.dumps({k: round(v, 4) for k, v in surprise_results.items()})}", flush=True)

print("\n--- Running RULER: Soft-only (no retention) ---", flush=True)
random.seed(42)
soft_results = run_ruler_with_oracle(model, tokenizer, mode="soft_only",
    context_lengths=[4096, 8192, 16384], num_examples=20)
print(f"  Soft-only: {json.dumps({k: round(v, 4) for k, v in soft_results.items()})}", flush=True)

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60, flush=True)
print("ORACLE RETENTION SUMMARY", flush=True)
print("=" * 60, flush=True)
print(f"{'Mode':<20} {'4K':>8} {'8K':>8} {'16K':>8} {'Overall':>8}", flush=True)
print("-" * 52, flush=True)

for name, res in [("Oracle", oracle_results), ("Surprise", surprise_results), ("Soft-only", soft_results)]:
    print(f"{name:<20} {res.get('niah_4k', 0):>8.3f} {res.get('niah_8k', 0):>8.3f} "
          f"{res.get('niah_16k', 0):>8.3f} {res.get('niah_overall', 0):>8.3f}", flush=True)

print(f"{'Truncation (ref)':<20} {'0.500':>8} {'0.500':>8} {'0.300':>8} {'0.383':>8}", flush=True)

print("\n=== Oracle retention test complete ===", flush=True)
