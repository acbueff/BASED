#!/usr/bin/env python3
"""BM25 and SBERT retrieval baselines on NIAH.

Tests whether simple retrieval can match HASTE's needle-in-a-haystack
performance. Splits context into chunks, retrieves top-k by query
similarity, feeds retrieved chunks to the base model.

Usage:
    python scripts/eval_retrieval_baselines_niah.py [--n-per 10] [--chunk-size 512]

Outputs:
    paper_results_retrieval_baselines_niah.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, eval_teacher_forcing,
    build_result_summary, NEEDLE_TEMPLATE, PROBE_TEXT,
)

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B"

CONTEXT_LENGTHS = [4096, 8192, 16384]
NEEDLE_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]


@torch.no_grad()
def eval_retrieval_niah(model, tokenizer, trial, retriever, device, top_k=3, chunk_size=512):
    """Retrieval-based NIAH: retrieve chunks by query, feed to model."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    probe_ids = trial["probe_ids"]

    # Split context (excluding probe + answer) into chunks
    ctx_end = len(full_ids) - len(probe_ids) - len(answer_ids)
    ctx_ids = full_ids[:ctx_end]

    chunks = []
    for i in range(0, len(ctx_ids), chunk_size):
        chunk_ids = ctx_ids[i:i + chunk_size]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunks.append({"text": chunk_text, "ids": chunk_ids})

    if not chunks:
        return 0

    # Query is the probe text
    query = PROBE_TEXT

    # Retrieve top-k chunks
    if retriever["type"] == "bm25":
        from rank_bm25 import BM25Okapi
        tokenized_corpus = [c["text"].lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.lower().split())
        top_indices = np.argsort(scores)[-top_k:][::-1]
    elif retriever["type"] == "sbert":
        sbert = retriever["model"]
        corpus_texts = [c["text"] for c in chunks]
        q_emb = sbert.encode([query], convert_to_tensor=True)
        c_emb = sbert.encode(corpus_texts, convert_to_tensor=True, batch_size=32)
        sims = torch.nn.functional.cosine_similarity(q_emb, c_emb).cpu().numpy()
        top_indices = np.argsort(sims)[-top_k:][::-1]
    else:
        raise ValueError(f"Unknown retriever type: {retriever['type']}")

    # Build input: retrieved chunks + probe + answer
    retrieved_ids = []
    for idx in sorted(top_indices):  # preserve document order
        retrieved_ids.extend(chunks[idx]["ids"])

    # Truncate retrieved to fit in context window
    max_retrieved = 2048 - len(probe_ids) - len(answer_ids)
    if len(retrieved_ids) > max_retrieved:
        retrieved_ids = retrieved_ids[:max_retrieved]

    input_ids_list = retrieved_ids + probe_ids + answer_ids
    input_ids = torch.tensor([input_ids_list], device=device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0]

    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1].argmax().item() == answer_ids[j]
    )

    # Also check if needle was in retrieved chunks
    needle_start, needle_end = trial["needle_pos"]
    needle_positions = set(range(needle_start, needle_end))
    retrieved_positions = set()
    for idx in top_indices:
        chunk_start = idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, len(ctx_ids))
        retrieved_positions.update(range(chunk_start, chunk_end))
    needle_retrieved = len(needle_positions & retrieved_positions) > 0

    return n_correct == n_ans, needle_retrieved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per", type=int, default=10, help="Trials per (context_len, depth) cell")
    parser.add_argument("--chunk-size", type=int, default=512, help="Retrieval chunk size in tokens")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
    model.eval()

    print("Loading PG19 documents...")
    docs = load_pg19_docs(tokenizer, num_docs=50, min_token_len=8192)
    print(f"  Loaded {len(docs)} documents")

    n_total = len(CONTEXT_LENGTHS) * len(NEEDLE_DEPTHS) * args.n_per
    print(f"\nGenerating {n_total} NIAH trials...")
    trials = generate_niah_trials(
        docs, tokenizer, seed=args.seed, n_per=args.n_per,
        context_lengths=CONTEXT_LENGTHS, depths=NEEDLE_DEPTHS,
    )

    results = {}

    # ── Full context baseline ──
    print("\nRunning full-context baseline...")
    t0 = time.time()
    full_scores = []
    for trial in trials:
        em = eval_teacher_forcing(model, trial, DEVICE)
        full_scores.append(em)
    elapsed = time.time() - t0
    overall = np.mean(full_scores)
    print(f"  Full context NIAH EM: {overall:.3f} ({elapsed:.1f}s)")
    results["full_context"] = build_result_summary(trials, full_scores)

    # ── Truncation baseline ──
    print("\nRunning truncation baseline...")
    t0 = time.time()
    trunc_scores = []
    for trial in trials:
        trunc_trial = dict(trial)
        if len(trunc_trial["full_ids"]) > 2048:
            trunc_trial["full_ids"] = trunc_trial["full_ids"][-2048:]
        em = eval_teacher_forcing(model, trunc_trial, DEVICE)
        trunc_scores.append(em)
    elapsed = time.time() - t0
    overall = np.mean(trunc_scores)
    print(f"  Truncation NIAH EM: {overall:.3f} ({elapsed:.1f}s)")
    results["truncation"] = build_result_summary(trials, trunc_scores)

    # ── BM25 retrieval ──
    print(f"\nRunning BM25 retrieval (chunk_size={args.chunk_size}, top_k={args.top_k})...")
    bm25_retriever = {"type": "bm25"}
    t0 = time.time()
    bm25_scores = []
    bm25_retrieved = []
    for trial in trials:
        em, needle_found = eval_retrieval_niah(
            model, tokenizer, trial, bm25_retriever, DEVICE,
            top_k=args.top_k, chunk_size=args.chunk_size)
        bm25_scores.append(em)
        bm25_retrieved.append(needle_found)
    elapsed = time.time() - t0
    overall = np.mean(bm25_scores)
    retrieval_rate = np.mean(bm25_retrieved)
    print(f"  BM25 NIAH EM: {overall:.3f}, needle retrieval rate: {retrieval_rate:.3f} ({elapsed:.1f}s)")
    results["bm25"] = build_result_summary(trials, bm25_scores)
    results["bm25"]["needle_retrieval_rate"] = retrieval_rate

    # ── SBERT retrieval ──
    print(f"\nRunning SBERT retrieval (chunk_size={args.chunk_size}, top_k={args.top_k})...")
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    sbert_retriever = {"type": "sbert", "model": sbert}
    t0 = time.time()
    sbert_scores = []
    sbert_retrieved = []
    for trial in trials:
        em, needle_found = eval_retrieval_niah(
            model, tokenizer, trial, sbert_retriever, DEVICE,
            top_k=args.top_k, chunk_size=args.chunk_size)
        sbert_scores.append(em)
        sbert_retrieved.append(needle_found)
    elapsed = time.time() - t0
    overall = np.mean(sbert_scores)
    retrieval_rate = np.mean(sbert_retrieved)
    print(f"  SBERT NIAH EM: {overall:.3f}, needle retrieval rate: {retrieval_rate:.3f} ({elapsed:.1f}s)")
    results["sbert"] = build_result_summary(trials, sbert_scores)
    results["sbert"]["needle_retrieval_rate"] = retrieval_rate

    # ── Summary ──
    print("\n" + "=" * 60)
    print("NIAH RETRIEVAL BASELINES SUMMARY")
    print("=" * 60)
    print(f"{'Method':<20} {'Overall':<10} {'4K':<10} {'8K':<10} {'16K':<10}")
    print("-" * 60)
    for method in ["full_context", "truncation", "bm25", "sbert"]:
        r = results[method]
        print(f"{method:<20} {r['overall']:<10.3f} {r['niah_4k']:<10.3f} "
              f"{r['niah_8k']:<10.3f} {r['niah_16k']:<10.3f}")

    # Add HASTE reference from existing results
    haste_ref = HASTE_ROOT / "paper_results_selector_swap.json"
    if haste_ref.exists():
        with open(haste_ref) as f:
            sel = json.load(f)
        lr = sel["learned"]["niah"]
        print(f"{'HASTE learned':<20} {lr['overall']:<10.3f} {lr['niah_4k']:<10.3f} "
              f"{lr['niah_8k']:<10.3f} {lr['niah_16k']:<10.3f}")

    results["_meta"] = {
        "n_per": args.n_per,
        "chunk_size": args.chunk_size,
        "top_k": args.top_k,
        "seed": args.seed,
        "context_lengths": CONTEXT_LENGTHS,
        "needle_depths": NEEDLE_DEPTHS,
    }

    out_path = HASTE_ROOT / "paper_results_retrieval_baselines_niah.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
