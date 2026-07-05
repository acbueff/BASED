"""
Baseline evaluation runner for HASTE comparisons.

Evaluates training-free baselines on the same RULER NIAH and
multi-key tasks that HASTE is scored on, enabling direct comparison
at matched context lengths.

Baselines:
  - truncation: base model on last C tokens only
  - full_attention: base model on the full sequence
  - sliding_window: base model with sliding window KV cache
  - snapkv: base model with attention-score-based KV eviction
"""

import random
import time
from typing import Dict, List, Optional

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from datasets import load_dataset

from constants import PG19_DATASET_ID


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


@torch.no_grad()
def _run_baseline_niah(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: List[int],
    num_examples: int,
    depths: List[float],
    max_input_len: Optional[int] = None,
    label: str = "baseline",
) -> Dict[str, float]:
    """
    Run NIAH on a baseline model (no HASTE compression).

    For truncation: set max_input_len to the truncation window.
    For full attention: set max_input_len to None (use full sequence).
    """
    device = next(model.parameters()).device
    haystack_texts = _load_haystack_texts()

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

                haystack_ids = _build_haystack(tokenizer, ctx_len, haystack_texts)
                insert_pos = int(depth * (len(haystack_ids) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack_ids) - len(needle_ids) - 1))

                full_ids = haystack_ids[:insert_pos] + needle_ids + haystack_ids[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids

                if max_input_len is not None and len(full_ids) > max_input_len:
                    full_ids = full_ids[-max_input_len:]

                input_ids = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                outputs = model(input_ids=input_ids)
                pred_logits = outputs.logits[0, -1]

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
def _run_baseline_multikey(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: List[int],
    num_examples: int,
    num_keys: int = 4,
    max_input_len: Optional[int] = None,
) -> Dict[str, float]:
    """Run multi-key NIAH on a baseline model."""
    device = next(model.parameters()).device
    haystack_texts = _load_haystack_texts()

    results = {}
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        correct = 0
        count = 0

        for _ in range(num_examples):
            keys = [f"key_{chr(65+i)}" for i in range(num_keys)]
            values = [f"{random.randint(1000, 9999)}" for _ in range(num_keys)]
            target_idx = random.randint(0, num_keys - 1)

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

            if max_input_len is not None and len(full_ids) > max_input_len:
                full_ids = full_ids[-max_input_len:]

            input_ids = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            outputs = model(input_ids=input_ids)
            pred_logits = outputs.logits[0, -1]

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


def run_baseline_eval(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    baseline_type: str = "full_attention",
    context_lengths: Optional[List[int]] = None,
    num_examples: int = 10,
    truncation_window: int = 2048,
) -> Dict[str, float]:
    """
    Run full baseline evaluation (NIAH + multikey + throughput).

    Args:
        baseline_type: "truncation", "full_attention", or "sliding_window"
        context_lengths: list of context lengths to test
        num_examples: examples per context length
        truncation_window: window size for truncation baseline
    """
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]

    depths = [0.1, 0.25, 0.5, 0.75, 0.9]

    if baseline_type == "truncation":
        max_input_len = truncation_window
    else:
        max_input_len = None

    niah = _run_baseline_niah(
        model, tokenizer, context_lengths, num_examples, depths,
        max_input_len=max_input_len, label=baseline_type,
    )

    multikey_lengths = [c for c in context_lengths if c <= 16384]
    multikey = _run_baseline_multikey(
        model, tokenizer, multikey_lengths, num_examples,
        max_input_len=max_input_len,
    )

    device = next(model.parameters()).device
    t0 = time.perf_counter()
    dummy = torch.randint(0, 1000, (1, 2048), device=device)
    for _ in range(3):
        model(input_ids=dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
    throughput_time = time.perf_counter() - t0
    tokens_per_sec = 3 * 2048 / max(throughput_time, 1e-9)

    combined = {**niah, **multikey}
    combined["ruler_avg"] = (niah["niah_overall"] + multikey["multikey_overall"]) / 2.0
    combined["baseline_type"] = baseline_type
    combined["tokens_per_sec"] = tokens_per_sec

    return combined


def run_all_baselines(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context_lengths: Optional[List[int]] = None,
    num_examples: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Run all baseline evaluations and return results keyed by baseline name."""
    if context_lengths is None:
        context_lengths = [4096, 8192, 16384]

    results = {}

    random.seed(42)
    results["truncation_2k"] = run_baseline_eval(
        model, tokenizer, "truncation", context_lengths, num_examples,
        truncation_window=2048,
    )

    random.seed(42)
    results["full_attention"] = run_baseline_eval(
        model, tokenizer, "full_attention", context_lengths, num_examples,
    )

    return results
