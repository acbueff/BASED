#!/usr/bin/env python3
"""LongLLMLingua compression baseline on NIAH + LongBench.

Tests whether token-level prompt compression preserves exact facts (NIAH)
and downstream QA quality (LongBench) compared to HASTE and KV baselines.

Usage:
    python scripts/eval_llmlingua_baselines.py [--niah-n-per 10] [--lb-max-examples 50]

Outputs:
    paper_results_llmlingua_niah.json
    paper_results_llmlingua_longbench.json
"""

import argparse
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B"
PG19_DATASET_ID = "emozilla/pg19"
LONGBENCH_DIR = Path("/tmp/longbench_data/data")

CONTEXT_LENGTHS = [4096, 8192, 16384]
NEEDLE_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
NEEDLE_TEMPLATE = "The special code is {code}."
PROBE_TEXT = "The special code is "


# ── Metrics ──

def normalize_answer(s):
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(c for c in s if c not in string.punctuation)
    s = " ".join(s.split())
    return s


def token_f1(pred, gold_list):
    best_f1 = 0.0
    for gold in gold_list:
        pred_toks = normalize_answer(pred).split()
        gold_toks = normalize_answer(gold).split()
        if not pred_toks or not gold_toks:
            best_f1 = max(best_f1, float(pred_toks == gold_toks))
            continue
        common = Counter(pred_toks) & Counter(gold_toks)
        n_common = sum(common.values())
        if n_common == 0:
            continue
        prec = n_common / len(pred_toks)
        rec = n_common / len(gold_toks)
        f1 = 2 * prec * rec / (prec + rec)
        best_f1 = max(best_f1, f1)
    return best_f1


# ── NIAH ──

from evaluation.niah_trials import (
    load_pg19_docs as _load_pg19_docs,
    generate_niah_trials as _generate_niah_trials_shared,
    eval_teacher_forcing as _eval_tf_shared,
    NEEDLE_TEMPLATE as _NEEDLE_TMPL,
)


def generate_niah_trials_with_text(tokenizer, n_per=10, seed=42):
    """Use shared trial generator, then add context_text and needle_text for LLMLingua."""
    docs = _load_pg19_docs(tokenizer, num_docs=50, min_token_len=8192)
    trials = _generate_niah_trials_shared(
        docs, tokenizer, seed=seed, n_per=n_per,
        context_lengths=CONTEXT_LENGTHS, depths=NEEDLE_DEPTHS,
    )
    for t in trials:
        ctx_end = len(t["full_ids"]) - len(t["probe_ids"]) - len(t["answer_ids"])
        t["context_text"] = tokenizer.decode(t["full_ids"][:ctx_end], skip_special_tokens=True)
        t["needle_text"] = _NEEDLE_TMPL.format(code=t["code"])
    return docs, trials


@torch.no_grad()
def eval_teacher_forcing(model, full_ids, answer_ids, device):
    input_ids = torch.tensor([full_ids], device=device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0]
    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1].argmax().item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


def run_niah(compressor, model, tokenizer, args):
    n_total = len(CONTEXT_LENGTHS) * len(NEEDLE_DEPTHS) * args.niah_n_per
    print(f"\nGenerating {n_total} NIAH trials (with context_text for LLMLingua)...")
    docs, trials = generate_niah_trials_with_text(tokenizer, n_per=args.niah_n_per, seed=args.seed)
    print(f"  Loaded {len(docs)} docs, {len(trials)} trials")

    results = {}

    # Full-context baseline
    print("\nRunning full-context baseline...")
    t0 = time.time()
    full_scores = []
    for trial in trials:
        em = eval_teacher_forcing(model, trial["full_ids"], trial["answer_ids"], DEVICE)
        full_scores.append(em)
    elapsed = time.time() - t0
    print(f"  Full context NIAH EM: {np.mean(full_scores):.3f} ({elapsed:.1f}s)")
    results["full_context"] = build_niah_result(trials, full_scores)

    # LongLLMLingua compressed
    for target in [2048, 1024]:
        print(f"\nRunning LLMLingua target_token={target}...")
        t0 = time.time()
        ling_scores = []
        needle_preserved = []
        for trial in trials:
            ctx = trial["context_text"]
            # Split into ~512-char segments for LLMLingua
            seg_len = 512
            segments = [ctx[i:i+seg_len] for i in range(0, len(ctx), seg_len)]

            try:
                compressed = compressor.compress_prompt(
                    context=segments,
                    question=PROBE_TEXT,
                    target_token=target,
                    condition_in_question="after_condition",
                    use_sentence_level_filter=False,
                )
                compressed_text = compressed["compressed_prompt"]
            except Exception as e:
                compressed_text = ctx[:2000]

            # Check needle preserved
            preserved = trial["needle_text"] in compressed_text
            needle_preserved.append(preserved)

            # Build full sequence: compressed context + probe + answer
            compressed_ids = tokenizer.encode(compressed_text, add_special_tokens=False)
            full = compressed_ids + trial["probe_ids"] + trial["answer_ids"]

            em = eval_teacher_forcing(model, full, trial["answer_ids"], DEVICE)
            ling_scores.append(em)

        elapsed = time.time() - t0
        overall = np.mean(ling_scores)
        preserve_rate = np.mean(needle_preserved)
        print(f"  LLMLingua-{target} NIAH EM: {overall:.3f}, "
              f"needle preserved: {preserve_rate:.3f} ({elapsed:.1f}s)")
        results[f"llmlingua_{target}"] = build_niah_result(trials, ling_scores)
        results[f"llmlingua_{target}"]["needle_preserved_rate"] = float(preserve_rate)

    # Summary
    print("\n" + "=" * 60)
    print("NIAH LLMLINGUA SUMMARY")
    print("=" * 60)
    for method in results:
        if method.startswith("_"):
            continue
        r = results[method]
        print(f"  {method:<25} EM={r['overall']:.3f}  "
              f"4K={r['niah_4k']:.3f}  8K={r['niah_8k']:.3f}  16K={r['niah_16k']:.3f}")

    results["_meta"] = {
        "n_per": args.niah_n_per,
        "seed": args.seed,
        "context_lengths": CONTEXT_LENGTHS,
        "needle_depths": NEEDLE_DEPTHS,
    }

    out_path = HASTE_ROOT / "paper_results_llmlingua_niah.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if hasattr(x, "item") else x)
    print(f"\nSaved to {out_path}")
    return results


# ── LongBench ──

def build_prompt(task, context, question):
    if task in ("qasper", "multifieldqa_en"):
        return (f"Read the following document and answer the question.\n\n"
                f"Document: {context}\n\nQuestion: {question}\n\nAnswer:")
    elif task == "hotpotqa":
        return (f"Answer the following question based on the provided context.\n\n"
                f"Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    return f"{context}\n\nQuestion: {question}\n\nAnswer:"


@torch.no_grad()
def generate_greedy(model, input_ids, max_new_tokens=50, eos_token_id=None):
    ids = input_ids.to(DEVICE)
    past = None
    generated = []
    for _ in range(max_new_tokens):
        if past is None:
            out = model(input_ids=ids, use_cache=True)
        else:
            out = model(input_ids=ids[:, -1:], past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok.item())
        ids = torch.cat([ids, next_tok.unsqueeze(0)], dim=1)
        if eos_token_id and next_tok.item() == eos_token_id:
            break
    return generated


def run_longbench(compressor, model, tokenizer, args):
    tasks = ["qasper", "hotpotqa", "multifieldqa_en"]
    max_ctx = 14336
    min_ctx = 2048

    print("\nLoading LongBench data...")
    all_examples = {}
    for task in tasks:
        path = LONGBENCH_DIR / f"{task}.jsonl"
        examples = []
        with open(path) as f:
            for line in f:
                item = json.loads(line)
                ctx = item["context"]
                q = item["input"]
                answers = item["answers"]
                if isinstance(answers, str):
                    answers = [answers]
                ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
                if len(ctx_ids) < min_ctx or len(ctx_ids) > max_ctx:
                    continue
                examples.append({
                    "context": ctx,
                    "question": q,
                    "answers": answers,
                    "task": task,
                    "ctx_tokens": len(ctx_ids),
                })
                if len(examples) >= args.lb_max_examples:
                    break
        all_examples[task] = examples
        ctx_lens = [e["ctx_tokens"] for e in examples]
        print(f"  {task}: {len(examples)} examples "
              f"(ctx: {min(ctx_lens)}-{max(ctx_lens)}, med={sorted(ctx_lens)[len(ctx_lens)//2]})")

    results = {}

    for target in [2048]:
        print(f"\n--- LLMLingua target_token={target} ---")
        for task in tasks:
            exs = all_examples[task]
            print(f"  Running on {task} ({len(exs)} examples)...")
            t0 = time.time()
            task_results = []
            for ex in exs:
                ctx = ex["context"]
                q = ex["question"]

                seg_len = 512
                segments = [ctx[i:i+seg_len] for i in range(0, len(ctx), seg_len)]

                try:
                    compressed = compressor.compress_prompt(
                        context=segments,
                        question=q,
                        target_token=target,
                        condition_in_question="after_condition",
                        use_sentence_level_filter=False,
                    )
                    compressed_ctx = compressed["compressed_prompt"]
                    # Remove the appended question from compressed output
                    if compressed_ctx.endswith(q):
                        compressed_ctx = compressed_ctx[:-len(q)].strip()
                except Exception:
                    compressed_ctx = ctx[:3000]

                prompt = build_prompt(task, compressed_ctx, q)
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                if len(ids) > 4096:
                    ids = ids[-4096:]
                input_ids = torch.tensor([ids], device=DEVICE)

                gen_ids = generate_greedy(model, input_ids, args.max_new_tokens, tokenizer.eos_token_id)
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                f1 = token_f1(pred, ex["answers"])
                task_results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})

            mean_f1 = np.mean([r["f1"] for r in task_results])
            elapsed = time.time() - t0
            print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
            results[f"{task}/llmlingua_{target}"] = {
                "mean_f1": float(mean_f1),
                "n": len(task_results),
                "per_example_f1": [r["f1"] for r in task_results],
            }

    # Summary
    print("\n" + "=" * 60)
    print("LONGBENCH LLMLINGUA SUMMARY")
    print("=" * 60)
    conditions = sorted(set(k.split("/")[1] for k in results))
    for cond in conditions:
        vals = [results[f"{t}/{cond}"]["mean_f1"] for t in tasks if f"{t}/{cond}" in results]
        task_str = "  ".join(f"{t}={results[f'{t}/{cond}']['mean_f1']:.3f}" for t in tasks if f"{t}/{cond}" in results)
        print(f"  {cond}: avg={np.mean(vals):.3f}  {task_str}")

    results["_meta"] = {
        "tasks": tasks,
        "max_examples": args.lb_max_examples,
        "max_new_tokens": args.max_new_tokens,
    }

    out_path = HASTE_ROOT / "paper_results_llmlingua_longbench.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    return results


def build_niah_result(trials, scores):
    result = {"overall": float(np.mean(scores)), "n": len(scores)}
    for ctx_len in CONTEXT_LENGTHS:
        key = f"niah_{ctx_len // 1024}k"
        mask = [i for i, t in enumerate(trials) if t["ctx_len"] == ctx_len]
        result[key] = float(np.mean([scores[i] for i in mask])) if mask else 0.0
    ci = bootstrap_ci(scores)
    result["ci"] = ci
    return result


def bootstrap_ci(scores, n_boot=2000, alpha=0.05):
    scores = np.array(scores)
    n = len(scores)
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(scores, size=n, replace=True)) for _ in range(n_boot)]
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return [float(lo), float(hi)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--niah-n-per", type=int, default=10)
    parser.add_argument("--lb-max-examples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-niah", action="store_true")
    parser.add_argument("--skip-longbench", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmlingua import PromptCompressor

    print("Loading compressor (uses Qwen2.5-1.5B as the small model)...")
    compressor = PromptCompressor(model_name=BASE_MODEL_ID, device_map="cuda")

    print("Loading base model for evaluation...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
    model.eval()

    if not args.skip_niah:
        run_niah(compressor, model, tokenizer, args)

    if not args.skip_longbench:
        run_longbench(compressor, model, tokenizer, args)


if __name__ == "__main__":
    main()
