#!/usr/bin/env python3
"""
Build a cached teacher-gist dataset with headroom filtering.

For each PG19 document prefix (K chunks of C tokens), this script:
  1. Generates gist probe questions (entity, setting, repeated, topic, event)
  2. Runs the full-context base model to produce teacher answers
  3. Runs the truncation baseline (last C tokens + probe) for the same questions
  4. Computes logprob scores for both conditions
  5. Filters probes by headroom: keeps only probes where full-context meaningfully
     beats truncation (the probe tests information BEYOND the last chunk)

Output: a JSONL cache file where each line is a probe with all metadata.
The TwoLaneProbeDataset can load this directly instead of generating regex answers.

Usage:
    python scripts/build_teacher_gist_cache.py [--num-docs 100] [--num-chunks 4] [--threshold 2.0]
"""

import argparse
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from constants import (
    BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID,
    CHECKPOINTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048

GIST_QUESTIONS = {
    "entity": [
        "Who are the people mentioned in the previous passage?\nAnswer:",
        "List the main characters or people discussed earlier.\nAnswer:",
        "Name the individuals referenced in the preceding text.\nAnswer:",
    ],
    "setting": [
        "Where does the scene in the previous passage take place?\nAnswer:",
        "What location or setting is described in the preceding text?\nAnswer:",
        "Describe the place mentioned in the earlier passage.\nAnswer:",
    ],
    "topic": [
        "What is the previous passage mainly about?\nAnswer:",
        "Summarize the main topic of the preceding text in one sentence.\nAnswer:",
        "What subject is being discussed in the earlier passage?\nAnswer:",
    ],
    "event": [
        "What happened in the previous passage?\nAnswer:",
        "Describe the main event from the preceding text.\nAnswer:",
        "What action or event occurred earlier in the text?\nAnswer:",
    ],
    "cross_chunk": [
        "What was happening at the beginning of this passage, before the most recent events?\nAnswer:",
        "Describe something that was mentioned early in the passage but not repeated near the end.\nAnswer:",
        "What characters or events from earlier in the text are no longer present in the most recent part?\nAnswer:",
    ],
}


@torch.no_grad()
def generate_teacher_answer(model, input_ids, device, max_new_tokens=40):
    """Generate a greedy answer from the model given input_ids (list of ints)."""
    input_t = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model.generate(
        input_t,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
    )
    answer_ids = outputs[0, len(input_ids):].tolist()
    return answer_ids


@torch.no_grad()
def compute_answer_logprob(model, context_ids, answer_ids, device):
    """Compute sum and mean log-prob of answer_ids given context_ids."""
    full_ids = context_ids + answer_ids
    if len(full_ids) > 32768:
        full_ids = full_ids[-32768:]
        n_trimmed = len(context_ids) + len(answer_ids) - 32768
        context_ids = context_ids[n_trimmed:]

    input_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = model(input_ids=input_t)
    logits = outputs.logits[0]  # (seq_len, V)

    n_a = len(answer_ids)
    total_lp = 0.0
    per_token_lp = []
    for j in range(n_a):
        logit_pos = -(n_a - j) - 1
        log_probs = F.log_softmax(logits[logit_pos].float(), dim=-1)
        lp = log_probs[answer_ids[j]].item()
        total_lp += lp
        per_token_lp.append(lp)

    return total_lp, total_lp / max(1, n_a), per_token_lp


@torch.no_grad()
def compute_greedy_match(model, context_ids, reference_ids, device, max_tokens=None):
    """Generate greedily from context and check if output matches reference."""
    if max_tokens is None:
        max_tokens = len(reference_ids)
    gen_ids = generate_teacher_answer(model, context_ids, device, max_new_tokens=max_tokens)
    gen_ids = gen_ids[:len(reference_ids)]
    exact = int(gen_ids == reference_ids)
    n_match = sum(1 for a, b in zip(gen_ids, reference_ids) if a == b)
    return exact, n_match / max(1, len(reference_ids)), gen_ids


def build_cache(args):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    model.eval()

    logger.info(f"Loading PG19 documents (max {args.num_docs})...")
    ds = load_dataset(PG19_DATASET_ID, split="train", streaming=True)
    docs = []
    for ex in ds:
        ids = tokenizer.encode(ex["text"], add_special_tokens=False)
        min_len = CHUNK_SIZE * args.num_chunks
        if len(ids) >= min_len + CHUNK_SIZE:
            docs.append(ids)
        if len(docs) >= args.num_docs:
            break
    logger.info(f"Loaded {len(docs)} documents")

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", f"teacher_gist_cache_k{args.num_chunks}.jsonl",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    total_probes = 0
    kept_probes = 0
    skipped_no_headroom = 0
    skipped_empty = 0
    probe_type_counts = {}

    t0 = time.time()

    with open(out_path, "w") as fout:
        for doc_idx, doc_ids in enumerate(docs):
            total_len = CHUNK_SIZE * args.num_chunks
            max_start = len(doc_ids) - total_len - 1
            if max_start < 0:
                continue

            n_excerpts = min(args.excerpts_per_doc, max(1, max_start // total_len))

            for excerpt_idx in range(n_excerpts):
                start = rng.randint(0, max_start)
                prefix_ids = doc_ids[start:start + total_len]

                for probe_type, templates in GIST_QUESTIONS.items():
                    question = rng.choice(templates)
                    q_ids = tokenizer.encode(question, add_special_tokens=False)

                    # --- Full-context teacher ---
                    full_input = prefix_ids + q_ids
                    if len(full_input) > 32768:
                        full_input = full_input[-32768:]
                    teacher_answer_ids = generate_teacher_answer(
                        model, full_input, device, max_new_tokens=args.max_answer_tokens)

                    if not teacher_answer_ids:
                        skipped_empty += 1
                        continue

                    # Truncate answer at EOS or newline token
                    eos_id = tokenizer.eos_token_id
                    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
                    clean_answer_ids = []
                    for tid in teacher_answer_ids:
                        if tid == eos_id:
                            break
                        if newline_ids and tid == newline_ids[0] and len(clean_answer_ids) > 3:
                            break
                        clean_answer_ids.append(tid)

                    if len(clean_answer_ids) < 2:
                        skipped_empty += 1
                        continue

                    teacher_answer_ids = clean_answer_ids
                    teacher_text = tokenizer.decode(teacher_answer_ids, skip_special_tokens=True)

                    # Full-context logprob of teacher answer
                    full_lp_sum, full_lp_mean, full_lp_per = compute_answer_logprob(
                        model, prefix_ids + q_ids, teacher_answer_ids, device)

                    # --- Truncation baseline ---
                    trunc_prefix = prefix_ids[-CHUNK_SIZE:]
                    trunc_input = trunc_prefix + q_ids

                    # Truncation logprob of the SAME teacher answer
                    trunc_lp_sum, trunc_lp_mean, trunc_lp_per = compute_answer_logprob(
                        model, trunc_input, teacher_answer_ids, device)

                    # Truncation's own greedy answer (for comparison)
                    trunc_exact, trunc_token_acc, trunc_gen_ids = compute_greedy_match(
                        model, trunc_input, teacher_answer_ids, device)
                    trunc_text = tokenizer.decode(trunc_gen_ids, skip_special_tokens=True)

                    total_probes += 1

                    # Headroom: how much better full-context is than truncation
                    headroom = full_lp_mean - trunc_lp_mean

                    record = {
                        "doc_idx": doc_idx,
                        "excerpt_start": start,
                        "probe_type": probe_type,
                        "question": question,
                        "question_ids": q_ids,
                        "teacher_answer": teacher_text,
                        "teacher_answer_ids": teacher_answer_ids,
                        "full_context_logprob_sum": round(full_lp_sum, 4),
                        "full_context_logprob_mean": round(full_lp_mean, 4),
                        "truncation_logprob_sum": round(trunc_lp_sum, 4),
                        "truncation_logprob_mean": round(trunc_lp_mean, 4),
                        "headroom": round(headroom, 4),
                        "truncation_greedy_text": trunc_text,
                        "truncation_greedy_exact_match": trunc_exact,
                        "truncation_greedy_token_acc": round(trunc_token_acc, 4),
                        "prefix_token_count": len(prefix_ids),
                        "num_chunks": args.num_chunks,
                        "chunk_size": CHUNK_SIZE,
                    }

                    if headroom >= args.threshold:
                        record["passes_filter"] = True
                        record["prefix_ids"] = prefix_ids
                        kept_probes += 1
                    else:
                        record["passes_filter"] = False
                        skipped_no_headroom += 1

                    probe_type_counts[probe_type] = probe_type_counts.get(probe_type, 0) + 1
                    fout.write(json.dumps(record) + "\n")

            if (doc_idx + 1) % 5 == 0:
                elapsed = time.time() - t0
                logger.info(
                    f"Doc {doc_idx+1}/{len(docs)} | "
                    f"total={total_probes} kept={kept_probes} "
                    f"no_headroom={skipped_no_headroom} empty={skipped_empty} | "
                    f"{elapsed:.0f}s"
                )

    elapsed = time.time() - t0

    # Write summary
    summary = {
        "total_probes": total_probes,
        "kept_probes": kept_probes,
        "skipped_no_headroom": skipped_no_headroom,
        "skipped_empty": skipped_empty,
        "headroom_threshold": args.threshold,
        "probe_type_counts": probe_type_counts,
        "num_docs": len(docs),
        "num_chunks": args.num_chunks,
        "chunk_size": CHUNK_SIZE,
        "excerpts_per_doc": args.excerpts_per_doc,
        "max_answer_tokens": args.max_answer_tokens,
        "elapsed_seconds": round(elapsed, 1),
        "model_id": BASE_MODEL_ID,
    }

    summary_path = out_path.replace(".jsonl", "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"DONE in {elapsed:.0f}s")
    logger.info(f"Total probes generated: {total_probes}")
    logger.info(f"Kept (headroom >= {args.threshold}): {kept_probes} ({100*kept_probes/max(1,total_probes):.1f}%)")
    logger.info(f"Filtered out (no headroom): {skipped_no_headroom}")
    logger.info(f"Skipped (empty answer): {skipped_empty}")
    logger.info(f"By type: {probe_type_counts}")
    logger.info(f"Cache: {out_path}")
    logger.info(f"Summary: {summary_path}")

    # Headroom distribution
    headrooms = []
    with open(out_path) as f:
        for line in f:
            rec = json.loads(line)
            headrooms.append(rec["headroom"])

    if headrooms:
        arr = np.array(headrooms)
        logger.info(f"\nHeadroom distribution:")
        logger.info(f"  mean={arr.mean():.3f}  std={arr.std():.3f}")
        logger.info(f"  min={arr.min():.3f}  25%={np.percentile(arr,25):.3f}  "
                    f"50%={np.percentile(arr,50):.3f}  75%={np.percentile(arr,75):.3f}  "
                    f"max={arr.max():.3f}")
        for t in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
            n = (arr >= t).sum()
            logger.info(f"  headroom >= {t:.1f}: {n} ({100*n/len(arr):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build cached teacher-gist dataset")
    parser.add_argument("--num-docs", type=int, default=100,
                        help="Number of PG19 documents to process")
    parser.add_argument("--num-chunks", type=int, default=4,
                        help="Number of chunks per prefix (K)")
    parser.add_argument("--excerpts-per-doc", type=int, default=3,
                        help="Random excerpts per document")
    parser.add_argument("--max-answer-tokens", type=int, default=40,
                        help="Max tokens in teacher answer")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Minimum headroom (full_lp_mean - trunc_lp_mean) to keep probe")
    args = parser.parse_args()
    build_cache(args)
