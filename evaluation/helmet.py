"""
HELMET-lite evaluation for HASTE.

Application-centric tasks where gist-based compression should outperform
truncation: many-shot ICL (SST-2 sentiment) and topic discrimination.

Reference: Yen et al., "HELMET: How to Evaluate Long-Context Language
Models Effectively and Thoroughly" (ICLR 2025)
"""

import random
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedTokenizerBase
from datasets import load_dataset

from models.haste_model import HASTEModel


def _format_sst2_example(text: str, label: int, include_label: bool = True) -> str:
    sentiment = "positive" if label == 1 else "negative"
    if include_label:
        return f"Review: {text}\nSentiment: {sentiment}\n\n"
    return f"Review: {text}\nSentiment:"


def _load_sst2(max_examples: int = 500) -> List[dict]:
    ds = load_dataset("glue", "sst2", split="validation")
    examples = []
    for ex in ds:
        examples.append({"text": ex["sentence"], "label": ex["label"]})
        if len(examples) >= max_examples:
            break
    return examples


def _haste_icl_predict(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    demo_text: str,
    test_text: str,
    pos_token_id: int,
    neg_token_id: int,
    device: str,
) -> int:
    """Compress demos through HASTE, predict sentiment of test example."""
    demo_ids = tokenizer.encode(demo_text, add_special_tokens=False)
    test_ids = tokenizer.encode(test_text, add_special_tokens=False)

    chunk_size = model.chunk_size
    state = model.init_state(batch_size=1, device=device)

    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    ret_ids = None
    ret_pos = None
    ret_sc = None

    num_demo_chunks = len(demo_ids) // chunk_size
    for c_idx in range(num_demo_chunks):
        chunk = torch.tensor(
            demo_ids[c_idx * chunk_size:(c_idx + 1) * chunk_size],
            dtype=torch.long, device=device,
        ).unsqueeze(0)
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c_idx,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        if has_retainer:
            needs_hidden = model.token_retainer.strategy in ("learned", "recon_error", "state_dissim", "span_recon", "leverage", "passage_anomaly")
            chunk_hidden = model._extract_hidden_states(chunk) if needs_hidden else None
            n_ids, n_pos, n_sc = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c_idx * chunk_size,
                logits=logits, loss_mask=loss_mask,
                hidden_states=chunk_hidden,
                state=state,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, n_ids, n_pos, n_sc,
            )

    demo_remainder = len(demo_ids) - num_demo_chunks * chunk_size
    combined = demo_ids[num_demo_chunks * chunk_size:] + test_ids
    pad_len = chunk_size - len(combined) % chunk_size if len(combined) % chunk_size != 0 else 0
    combined = combined + [tokenizer.pad_token_id] * pad_len

    last_idx = num_demo_chunks
    for start in range(0, len(combined), chunk_size):
        chunk = torch.tensor(
            combined[start:start + chunk_size],
            dtype=torch.long, device=device,
        ).unsqueeze(0)
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=last_idx,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        last_idx += 1

    last_logits = logits[0, -1 - pad_len, :]
    pos_score = last_logits[pos_token_id].item()
    neg_score = last_logits[neg_token_id].item()
    return 1 if pos_score > neg_score else 0


def _truncation_icl_predict(
    base_model,
    tokenizer: PreTrainedTokenizerBase,
    full_text: str,
    max_len: int,
    pos_token_id: int,
    neg_token_id: int,
    device: str,
) -> int:
    """Truncation baseline: keep last max_len tokens, predict sentiment."""
    all_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(all_ids) > max_len:
        all_ids = all_ids[-max_len:]
    input_ids = torch.tensor(all_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = base_model(input_ids=input_ids)
    last_logits = outputs.logits[0, -1, :]
    pos_score = last_logits[pos_token_id].item()
    neg_score = last_logits[neg_token_id].item()
    return 1 if pos_score > neg_score else 0


@torch.no_grad()
def run_helmet_icl(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    n_shots_list: Optional[List[int]] = None,
    num_test: int = 50,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Many-shot ICL on SST-2 sentiment classification.

    Tests whether HASTE's compressed demonstrations outperform truncation
    (which can only fit the last few demos in its context window).

    Returns dict with per-shot-count accuracy for both HASTE and truncation.
    """
    if n_shots_list is None:
        n_shots_list = [4, 16, 64]

    device = str(next(model.parameters()).device)
    rng = random.Random(seed)

    examples = _load_sst2(max_examples=400)
    rng.shuffle(examples)

    pos_token_id = tokenizer.encode(" positive", add_special_tokens=False)[0]
    neg_token_id = tokenizer.encode(" negative", add_special_tokens=False)[0]

    chunk_size = model.chunk_size
    trunc_len = chunk_size

    results = {}

    for n_shots in n_shots_list:
        if n_shots + num_test > len(examples):
            continue

        demos = examples[:n_shots]
        tests = examples[n_shots:n_shots + num_test]

        demo_text = "".join(
            _format_sst2_example(d["text"], d["label"]) for d in demos
        )

        haste_correct = 0
        trunc_correct = 0

        for test_ex in tests:
            test_text = _format_sst2_example(test_ex["text"], test_ex["label"], include_label=False)
            true_label = test_ex["label"]

            haste_pred = _haste_icl_predict(
                model, tokenizer, demo_text, test_text,
                pos_token_id, neg_token_id, device,
            )
            haste_correct += int(haste_pred == true_label)

            full_text = demo_text + test_text
            trunc_pred = _truncation_icl_predict(
                model.base_model, tokenizer, full_text, trunc_len,
                pos_token_id, neg_token_id, device,
            )
            trunc_correct += int(trunc_pred == true_label)

        haste_acc = haste_correct / num_test
        trunc_acc = trunc_correct / num_test

        results[f"icl_{n_shots}shot_haste"] = haste_acc
        results[f"icl_{n_shots}shot_trunc"] = trunc_acc
        results[f"icl_{n_shots}shot_delta"] = haste_acc - trunc_acc

    if results:
        haste_keys = [k for k in results if k.endswith("_haste")]
        trunc_keys = [k for k in results if k.endswith("_trunc")]
        results["icl_haste_avg"] = sum(results[k] for k in haste_keys) / len(haste_keys)
        results["icl_trunc_avg"] = sum(results[k] for k in trunc_keys) / len(trunc_keys)
        results["icl_delta_avg"] = results["icl_haste_avg"] - results["icl_trunc_avg"]

    return results


@torch.no_grad()
def run_helmet_topic_disc(
    model: HASTEModel,
    tokenizer: PreTrainedTokenizerBase,
    num_pairs: int = 20,
) -> Dict[str, float]:
    """
    Topic discrimination: does HASTE-compressed context prefer same-book
    continuations over cross-book continuations?

    For each book pair (A, B):
    - Compress A's prefix through HASTE
    - Measure PPL on A's continuation (same-book) vs B's continuation (cross-book)
    - HASTE should show larger PPL gap than truncation (better discrimination)
    """
    from evaluation.perplexity import compute_perplexity
    from datasets import load_dataset
    from constants import PG19_DATASET_ID

    device = str(next(model.parameters()).device)
    chunk_size = model.chunk_size
    context_len = 4 * chunk_size
    eval_len = chunk_size

    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    books = []
    for ex in ds:
        ids = tokenizer.encode(ex["text"], add_special_tokens=False)
        if len(ids) >= context_len + eval_len:
            books.append(ids)
            if len(books) >= num_pairs + 1:
                break

    if len(books) < 2:
        return {"topic_disc_haste": 0.0, "topic_disc_trunc": 0.0}

    haste_same_ppls = []
    haste_cross_ppls = []
    trunc_same_ppls = []
    trunc_cross_ppls = []

    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    for i in range(min(num_pairs, len(books) - 1)):
        book_a = books[i]
        book_b = books[(i + 1) % len(books)]

        prefix_a = book_a[:context_len]
        cont_a = book_a[context_len:context_len + eval_len]
        cont_b = book_b[context_len:context_len + eval_len]

        state = model.init_state(1, device)
        ret_ids = None
        ret_pos = None
        ret_sc = None

        num_chunks = context_len // chunk_size
        for c_idx in range(num_chunks):
            chunk = torch.tensor(
                prefix_a[c_idx * chunk_size:(c_idx + 1) * chunk_size],
                dtype=torch.long, device=device,
            ).unsqueeze(0)
            logits, state, loss_mask = model.forward_chunk(
                chunk, state, chunk_idx=c_idx,
                retained_ids=ret_ids, retained_positions=ret_pos,
            )
            if has_retainer:
                surprise = model.token_retainer.compute_surprise(logits, chunk, loss_mask)
                n_ids, n_pos, n_sc = model.token_retainer.select_tokens(
                    chunk, surprise, chunk_start_pos=c_idx * chunk_size,
                )
                ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                    ret_ids, ret_pos, ret_sc, n_ids, n_pos, n_sc,
                )

        for cont, ppl_list in [(cont_a, haste_same_ppls), (cont_b, haste_cross_ppls)]:
            eval_chunk = torch.tensor(cont[:chunk_size], dtype=torch.long, device=device).unsqueeze(0)
            logits, _, loss_mask = model.forward_chunk(
                eval_chunk, state, chunk_idx=num_chunks,
                retained_ids=ret_ids, retained_positions=ret_pos,
            )
            chunk_pos = loss_mask[0].nonzero(as_tuple=True)[0]
            chunk_logits = logits[:, chunk_pos[:-1], :]
            targets = eval_chunk[:, 1:]
            loss = F.cross_entropy(
                chunk_logits.reshape(-1, chunk_logits.size(-1)),
                targets.reshape(-1),
            )
            ppl_list.append(torch.exp(loss).item())

        trunc_prefix = torch.tensor(
            prefix_a[-chunk_size:], dtype=torch.long, device=device
        ).unsqueeze(0)
        for cont, ppl_list in [(cont_a, trunc_same_ppls), (cont_b, trunc_cross_ppls)]:
            eval_ids = torch.tensor(cont[:chunk_size], dtype=torch.long, device=device).unsqueeze(0)
            combined = torch.cat([trunc_prefix, eval_ids], dim=1)
            outputs = model.base_model(input_ids=combined)
            eval_logits = outputs.logits[:, chunk_size:-1, :]
            targets = eval_ids[:, 1:]
            loss = F.cross_entropy(
                eval_logits.reshape(-1, eval_logits.size(-1)),
                targets.reshape(-1),
            )
            ppl_list.append(torch.exp(loss).item())

    def _avg(lst):
        return sum(lst) / max(len(lst), 1)

    haste_disc = _avg(haste_cross_ppls) - _avg(haste_same_ppls)
    trunc_disc = _avg(trunc_cross_ppls) - _avg(trunc_same_ppls)

    return {
        "topic_haste_same_ppl": _avg(haste_same_ppls),
        "topic_haste_cross_ppl": _avg(haste_cross_ppls),
        "topic_haste_disc": haste_disc,
        "topic_trunc_same_ppl": _avg(trunc_same_ppls),
        "topic_trunc_cross_ppl": _avg(trunc_cross_ppls),
        "topic_trunc_disc": trunc_disc,
        "topic_disc_delta": haste_disc - trunc_disc,
    }
