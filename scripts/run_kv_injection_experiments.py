"""
KV-Cache Injection Experiments: Testing whether processed KV representations
fix the retention buffer problem.

Experiments:
  1. Full KV-cache (no eviction) — upper bound for chunked KV approach
  2. KV-cache evicted to k=256 with oracle selection
  3. KV-cache evicted to k=256 with surprise selection
  4. KV-cache evicted to k=256 with random selection
  5. Contextual re-encoding (retained tokens through L decoder layers)
"""

import sys
import os
import random
import logging
import json
import gc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONUNBUFFERED"] = "1"
logging.basicConfig(level=logging.INFO, format="%(message)s")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from constants import PG19_DATASET_ID

device = "cuda"


def load_model():
    print("Loading Qwen2.5-1.5B...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16, device_map="cuda",
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    model.eval()
    return model, tokenizer


def load_haystack(tokenizer, num_tokens=50000):
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    all_ids = []
    for ex in ds:
        all_ids.extend(tokenizer.encode(ex["text"], add_special_tokens=False))
        if len(all_ids) >= num_tokens:
            break
    return all_ids[:num_tokens]


def build_niah_example(hay_ids, tokenizer, ctx_len, depth, rng):
    secret = str(rng.randint(1000, 9999))
    needle = "The special code is " + secret + "."
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    probe = "The special code is "
    probe_ids = tokenizer.encode(probe, add_special_tokens=False)

    hay = hay_ids[:ctx_len]
    insert_pos = int(depth * (len(hay) - len(needle_ids)))
    insert_pos = max(1, min(insert_pos, len(hay) - len(needle_ids) - 1))
    full = hay[:insert_pos] + needle_ids + hay[insert_pos:]
    full = full[:ctx_len] + probe_ids

    expected = tokenizer.encode(secret, add_special_tokens=False)[0]
    return full, insert_pos, insert_pos + len(needle_ids), expected


@torch.no_grad()
def run_niah(name, forward_fn, model, tokenizer, hay_ids,
             context_lengths=None, num_examples=20, depths=None):
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]
    if depths is None:
        depths = [0.1, 0.25, 0.5, 0.75, 0.9]

    results = {}
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        correct = 0
        count = 0
        rng = random.Random(42)

        for depth in depths:
            for _ in range(num_examples // len(depths) or 1):
                full_ids, needle_start, needle_end, expected = build_niah_example(
                    hay_ids, tokenizer, ctx_len, depth, rng,
                )
                try:
                    pred_logits = forward_fn(
                        full_ids, model, needle_start, needle_end,
                    )
                    predicted = pred_logits.argmax(dim=-1).item()
                    if predicted == expected:
                        correct += 1
                except Exception as e:
                    print(f"    Error: {e}", flush=True)
                count += 1

        acc = correct / max(count, 1)
        results[f"niah_{ctx_len // 1024}k"] = acc
        total_correct += correct
        total_count += count
        print(f"    {ctx_len // 1024}K: {correct}/{count} = {acc:.3f}", flush=True)

    results["niah_overall"] = total_correct / max(total_count, 1)
    return results


# ============================================================
# Experiment 1: Full KV-cache (chunked processing, no eviction)
# ============================================================
def exp1_full_kv(token_ids, model, needle_start, needle_end):
    """Process all tokens through decoder in chunks, accumulating KV cache."""
    chunk_size = 2048
    ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = ids.shape[1]
    past_kv = None

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk = ids[:, start:end]
        out = model(input_ids=chunk, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values

    return out.logits[0, -1]


# ============================================================
# Experiment 2: KV-cache evicted to k entries (oracle selection)
# ============================================================
def make_kv_eviction_fn(k, selection="oracle"):
    def forward_fn(token_ids, model, needle_start, needle_end):
        chunk_size = 2048
        ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        seq_len = ids.shape[1]

        # First pass: accumulate full KV cache for prefix (all but last chunk)
        n_prefix = seq_len - chunk_size
        if n_prefix <= 0:
            out = model(input_ids=ids, use_cache=False)
            return out.logits[0, -1]

        prefix_ids = ids[:, :n_prefix]
        chunk_ids = ids[:, n_prefix:]

        # Get full KV for prefix
        prefix_out = model(input_ids=prefix_ids, use_cache=True)
        past_kv = prefix_out.past_key_values

        # Evict KV to keep only k entries
        # DynamicCache API: past_kv.layers[i].keys/values shape (B, heads, seq, head_dim)
        kv_len = past_kv.layers[0].keys.shape[2]

        if kv_len > k:
            if selection == "oracle":
                needle_indices = list(range(
                    min(needle_start, kv_len),
                    min(needle_end, kv_len),
                ))
                remaining = k - len(needle_indices)
                if remaining > 0:
                    non_needle = [i for i in range(kv_len) if i not in needle_indices]
                    stride = max(1, len(non_needle) // remaining)
                    extra = non_needle[::stride][:remaining]
                    keep_indices = sorted(needle_indices + extra)
                else:
                    keep_indices = sorted(needle_indices[:k])
            elif selection == "random":
                keep_indices = sorted(random.sample(range(kv_len), k))
            elif selection == "surprise":
                with torch.no_grad():
                    logits = prefix_out.logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = prefix_ids[:, 1:].contiguous()
                    per_token_loss = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        reduction="none",
                    )
                    scores = torch.cat([
                        torch.zeros(1, device=device),
                        per_token_loss,
                    ])
                    _, top_k_idx = scores.topk(k)
                    keep_indices = sorted(top_k_idx.tolist())
            elif selection == "recent":
                keep_indices = list(range(kv_len - k, kv_len))
            else:
                keep_indices = list(range(k))

            keep_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)
            from transformers import DynamicCache
            evicted_kv = DynamicCache()
            for layer in past_kv.layers:
                new_layer = type(layer)()
                new_layer.keys = layer.keys[:, :, keep_tensor, :]
                new_layer.values = layer.values[:, :, keep_tensor, :]
                new_layer.is_initialized = True
                new_layer.dtype = layer.dtype
                new_layer.device = layer.device
                evicted_kv.layers.append(new_layer)
            past_kv = evicted_kv

        # Process final chunk with evicted KV cache
        kept_len = past_kv.layers[0].keys.shape[2]
        pos_ids = torch.arange(
            kept_len, kept_len + chunk_ids.shape[1], device=device,
        ).unsqueeze(0)

        out = model(
            input_ids=chunk_ids,
            past_key_values=past_kv,
            use_cache=False,
            position_ids=pos_ids,
        )
        return out.logits[0, -1]

    return forward_fn


# ============================================================
# Experiment 5: Contextual re-encoding of retained embeddings
# ============================================================
def make_reencoding_fn(num_layers=14):
    def forward_fn(token_ids, model, needle_start, needle_end):
        chunk_size = 2048
        ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        seq_len = ids.shape[1]

        n_prefix = seq_len - chunk_size
        if n_prefix <= 0:
            out = model(input_ids=ids, use_cache=False)
            return out.logits[0, -1]

        prefix_ids = ids[:, :n_prefix]
        chunk_ids = ids[:, n_prefix:]

        # Get embeddings for prefix tokens
        inner = model.model
        prefix_hidden = inner.embed_tokens(prefix_ids)  # (1, n_prefix, d)

        # Run through num_layers of the decoder for contextualization
        B, S = prefix_ids.shape
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        extra_kwargs = {}
        if hasattr(inner, "rotary_emb"):
            extra_kwargs["position_embeddings"] = inner.rotary_emb(prefix_hidden, pos_ids)

        for i in range(min(num_layers, len(inner.layers))):
            layer_out = inner.layers[i](prefix_hidden, **extra_kwargs)
            prefix_hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        # Select k=256 positions (oracle: include needle)
        k = 256
        if n_prefix > k:
            needle_indices = list(range(
                min(needle_start, n_prefix),
                min(needle_end, n_prefix),
            ))
            remaining = k - len(needle_indices)
            non_needle = [i for i in range(n_prefix) if i not in needle_indices]
            stride = max(1, len(non_needle) // remaining) if remaining > 0 else 1
            extra = non_needle[::stride][:remaining] if remaining > 0 else []
            keep_indices = sorted(needle_indices + extra)[:k]
            keep_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)
            retained_hidden = prefix_hidden[:, keep_tensor, :]
        else:
            retained_hidden = prefix_hidden

        # Get chunk embeddings
        chunk_embeds = inner.embed_tokens(chunk_ids)

        # Concatenate retained (contextualized) + chunk embeddings
        combined = torch.cat([retained_hidden, chunk_embeds], dim=1)
        total_len = combined.shape[1]
        pos_ids = torch.arange(total_len, device=device).unsqueeze(0)
        attn_mask = torch.ones(1, total_len, device=device, dtype=torch.long)

        out = model(
            inputs_embeds=combined,
            position_ids=pos_ids,
            attention_mask=attn_mask,
        )
        return out.logits[0, -1]

    return forward_fn


def main():
    model, tokenizer = load_model()
    hay_ids = load_haystack(tokenizer)

    experiments = [
        ("1_full_kv_no_eviction", exp1_full_kv,
         "Full KV cache accumulated across chunks (upper bound)"),
        ("2_kv_evict_oracle_k256", make_kv_eviction_fn(256, "oracle"),
         "KV evicted to 256, oracle selection (needle KV entries kept)"),
        ("3_kv_evict_surprise_k256", make_kv_eviction_fn(256, "surprise"),
         "KV evicted to 256, surprise selection"),
        ("4_kv_evict_random_k256", make_kv_eviction_fn(256, "random"),
         "KV evicted to 256, random selection"),
        ("5_kv_evict_recent_k256", make_kv_eviction_fn(256, "recent"),
         "KV evicted to 256, keep most recent"),
        ("6_reencoded_14layers_oracle", make_reencoding_fn(14),
         "Retained embeds re-encoded through 14 decoder layers (oracle selection)"),
    ]

    all_results = {}

    for name, fn, desc in experiments:
        print(f"\n{'='*60}", flush=True)
        print(f"{name}: {desc}", flush=True)
        print(f"{'='*60}", flush=True)

        try:
            results = run_niah(name, fn, model, tokenizer, hay_ids,
                               context_lengths=[4096, 8192, 16384],
                               num_examples=20)
            all_results[name] = results
            print(f"  OVERALL: {results['niah_overall']:.4f}", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            all_results[name] = {"niah_overall": -1, "error": str(e)}

        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print(f"\n{'='*60}", flush=True)
    print("SUMMARY: KV Injection Experiments", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"{'Method':<40} {'4K':>6} {'8K':>6} {'16K':>6} {'Overall':>8}", flush=True)
    print("-" * 70, flush=True)

    for name, results in all_results.items():
        if "error" in results:
            print(f"{name:<40} FAILED: {results['error'][:30]}", flush=True)
        else:
            niah_4k = results.get("niah_4k", 0)
            niah_8k = results.get("niah_8k", 0)
            niah_16k = results.get("niah_16k", 0)
            overall = results["niah_overall"]
            print(f"{name:<40} {niah_4k:>6.3f} {niah_8k:>6.3f} {niah_16k:>6.3f} {overall:>8.4f}", flush=True)

    # Reference scores
    print("-" * 70, flush=True)
    print(f"{'HASTE any selector (reference)':<40} {'0.200':>6} {'0.100':>6} {'0.050':>6} {'0.1167':>8}", flush=True)
    print(f"{'Truncation (reference)':<40} {'':>6} {'':>6} {'':>6} {'0.3830':>8}", flush=True)
    print(f"{'Oracle prepend (reference)':<40} {'0.550':>6} {'0.650':>6} {'0.800':>6} {'0.6670':>8}", flush=True)
    print(f"{'Full context 4K (reference)':<40} {'1.000':>6} {'':>6} {'':>6} {'1.0000':>8}", flush=True)

    # Save results
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "kv_injection_results.json",
    )
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)
    print("\n=== KV injection experiments complete ===", flush=True)


if __name__ == "__main__":
    main()
