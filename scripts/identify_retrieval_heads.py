"""
Identify retrieval heads in frozen Qwen2.5-1.5B.

Protocol from Wu et al. (arxiv:2404.15574, ICLR 2025):
  1. Create NIAH examples with known needle positions
  2. Run through model with output_attentions=True
  3. For each (layer, head), compute retrieval score:
     how much attention the probe position directs to needle positions
  4. Heads with consistently high scores = retrieval heads

Output: a JSON file mapping (layer, head) -> retrieval_score,
sorted by score descending. Top ~5% are retrieval heads.
"""

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from constants import PG19_DATASET_ID


def build_niah_example(tokenizer, haystack_ids, target_len, needle_text, depth):
    """Insert needle at given depth into haystack, append probe."""
    needle_ids = tokenizer.encode(needle_text, add_special_tokens=False)
    hay = haystack_ids[:target_len]

    insert_pos = int(depth * (len(hay) - len(needle_ids)))
    insert_pos = max(1, min(insert_pos, len(hay) - len(needle_ids) - 1))

    full = hay[:insert_pos] + needle_ids + hay[insert_pos:]
    full = full[:target_len]

    needle_start = insert_pos
    needle_end = insert_pos + len(needle_ids)

    probe = "The special code is "
    probe_ids = tokenizer.encode(probe, add_special_tokens=False)
    full = full + probe_ids

    return full, needle_start, needle_end, len(full) - len(probe_ids)


def load_haystack(tokenizer, num_tokens=50000):
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    all_ids = []
    for ex in ds:
        ids = tokenizer.encode(ex["text"], add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= num_tokens:
            break
    return all_ids[:num_tokens]


@torch.no_grad()
def compute_retrieval_scores(model, tokenizer, num_examples=30, context_len=4096):
    """Run NIAH probes, accumulate per-head retrieval scores."""
    device = next(model.parameters()).device
    config = model.config
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads

    scores = np.zeros((n_layers, n_heads))
    counts = 0

    haystack_ids = load_haystack(tokenizer)
    depths = [0.1, 0.25, 0.5, 0.75, 0.9]
    rng = random.Random(42)

    for ex_idx in range(num_examples):
        secret = f"{rng.randint(1000, 9999)}"
        needle = f"The special code is {secret}."
        depth = depths[ex_idx % len(depths)]

        full_ids, needle_start, needle_end, probe_start = build_niah_example(
            tokenizer, haystack_ids, context_len, needle, depth,
        )

        input_ids = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

        outputs = model(input_ids=input_ids, output_attentions=True)
        attentions = outputs.attentions

        probe_pos = len(full_ids) - 1

        for layer_idx, attn in enumerate(attentions):
            # attn shape: (B, n_heads, seq_len, seq_len)
            for head_idx in range(n_heads):
                attn_weights = attn[0, head_idx, probe_pos, :]
                needle_attn = attn_weights[needle_start:needle_end].sum().item()
                scores[layer_idx, head_idx] += needle_attn

        counts += 1

        if (ex_idx + 1) % 5 == 0:
            print(f"  Processed {ex_idx + 1}/{num_examples} examples", flush=True)

        del outputs, attentions
        torch.cuda.empty_cache()

    scores /= max(counts, 1)
    return scores


def identify_top_heads(scores, percentile=95):
    """Return (layer, head) pairs above the given percentile."""
    threshold = np.percentile(scores, percentile)
    heads = []
    for layer in range(scores.shape[0]):
        for head in range(scores.shape[1]):
            if scores[layer, head] >= threshold:
                heads.append({
                    "layer": int(layer),
                    "head": int(head),
                    "score": float(scores[layer, head]),
                })
    heads.sort(key=lambda x: x["score"], reverse=True)
    return heads, float(threshold)


def main():
    import os
    BASE = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")
    TAG = "3b" if "3B" in BASE else ("7b" if "7B" in BASE else "1.5b")
    print(f"Loading model {BASE} (tag {TAG})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",  # need explicit attention weights
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE)

    print("Computing retrieval scores (30 NIAH probes at 4K context)...", flush=True)
    scores = compute_retrieval_scores(model, tokenizer, num_examples=30, context_len=4096)

    retrieval_heads, threshold = identify_top_heads(scores, percentile=95)

    n_layers = scores.shape[0]
    n_heads = scores.shape[1]
    total = n_layers * n_heads

    print(f"\n{'='*60}")
    print(f"Retrieval Head Analysis — Qwen2.5-1.5B")
    print(f"{'='*60}")
    print(f"Total heads: {total} ({n_layers} layers × {n_heads} heads)")
    print(f"Retrieval heads (top 5%): {len(retrieval_heads)}")
    print(f"Threshold: {threshold:.4f}")
    print(f"\nTop retrieval heads:")
    for h in retrieval_heads[:20]:
        print(f"  Layer {h['layer']:2d}, Head {h['head']:2d}: score={h['score']:.4f}")

    all_scores = []
    for layer in range(n_layers):
        for head in range(n_heads):
            all_scores.append({
                "layer": int(layer),
                "head": int(head),
                "score": float(scores[layer, head]),
            })
    all_scores.sort(key=lambda x: x["score"], reverse=True)

    result = {
        "model": BASE,
        "num_examples": 30,
        "context_len": 4096,
        "threshold_percentile": 95,
        "threshold_score": threshold,
        "retrieval_heads": retrieval_heads,
        "all_scores": all_scores,
        "score_matrix": scores.tolist(),
    }

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            f"retrieval_heads_qwen25_{TAG}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out_path}")

    print(f"\nScore distribution:")
    print(f"  Min: {scores.min():.4f}")
    print(f"  Mean: {scores.mean():.4f}")
    print(f"  Median: {np.median(scores):.4f}")
    print(f"  P95: {np.percentile(scores, 95):.4f}")
    print(f"  P99: {np.percentile(scores, 99):.4f}")
    print(f"  Max: {scores.max():.4f}")

    print(f"\nPer-layer max retrieval score:")
    for layer in range(n_layers):
        max_score = scores[layer].max()
        max_head = scores[layer].argmax()
        marker = " <<<" if max_score >= threshold else ""
        print(f"  Layer {layer:2d}: max={max_score:.4f} (head {max_head}){marker}")


if __name__ == "__main__":
    main()
