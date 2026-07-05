#!/usr/bin/env python3
"""HELMET-style pilot evaluation for HASTE.

Implements 3 of 7 HELMET categories (Yen et al., 2025, "HELMET: How to
Evaluate Long-Context Language Models Effectively and Thoroughly"):

  1. Recall (JSON KV): synthetic key-value retrieval, SubEM metric
  2. RAG (TriviaQA): open-domain QA with answer passage + PG19 distractors, SubEM
  3. ICL (TREC Coarse): many-shot in-context classification, accuracy

HELMET-style: uses the same task *categories* and metrics as HELMET, but with
self-contained data generation rather than the official 34GB HELMET dataset.
RAG uses TriviaQA (not Natural Questions) with constructed gold passages.

Conditions tested: truncation, full, haste

Usage:
    python scripts/eval_helmet_pilot.py [--max-examples 30]
    python scripts/eval_helmet_pilot.py --tasks json_kv,rag_tqa,icl_trec
    python scripts/eval_helmet_pilot.py --conditions truncation,full,haste

Outputs:
    paper_results_helmet_pilot.json
"""

import argparse
import json
import os
import random
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")  # HASTE_BASE_MODEL override (3B probe); unset -> 1.5B
CHUNK_SIZE = 2048
PG19_DATASET_ID = "emozilla/pg19"

DEFAULT_CONTEXT_LENGTHS = [4096, 8192]
DEFAULT_MAX_EXAMPLES = 30
DEFAULT_TASKS = "json_kv,rag_tqa,icl_trec"
DEFAULT_CONDITIONS = "truncation,full,haste"

TASK_SPECS = {
    "json_kv": {
        "name": "JSON KV Recall",
        "metric": "subem",
        "max_gen": 16,
        "helmet_category": "recall",
    },
    "rag_tqa": {
        "name": "RAG (TriviaQA)",
        "metric": "subem",
        "max_gen": 32,
        "helmet_category": "rag",
    },
    "icl_trec": {
        "name": "ICL (TREC Coarse)",
        "metric": "accuracy",
        "max_gen": 8,
        "helmet_category": "icl",
    },
}


# ── Metrics ──

def substring_em(pred, answers):
    """Substring exact match (SubEM): 1.0 if any gold answer is a substring of pred."""
    pred_lower = pred.strip().lower()
    for ans in answers:
        if ans.strip().lower() in pred_lower:
            return 1.0
    return 0.0


def accuracy_match(pred, answers):
    """Accuracy: 1.0 if predicted label matches gold label."""
    pred_clean = pred.strip().lower()
    for ans in answers:
        if pred_clean.startswith(ans.strip().lower()):
            return 1.0
    return 0.0


# ── Task 1: JSON KV Recall ──
# Following HELMET's JSON KV task: generate a large JSON dict with random
# key-value pairs, query for a specific key's value.

def generate_json_kv_trials(tokenizer, rng, ctx_len, n, num_kv=None):
    """Generate JSON KV recall trials.

    Creates a JSON object with many random key-value pairs, then asks
    for the value associated with a specific key.
    """
    if num_kv is None:
        num_kv = ctx_len // 40

    trials = []
    for _ in range(n):
        keys = [f"key_{rng.integers(10000, 99999)}" for _ in range(num_kv)]
        values = [f"value_{rng.integers(10000, 99999)}" for _ in range(num_kv)]
        target_idx = int(rng.integers(num_kv))

        kv_pairs = [f'  "{k}": "{v}"' for k, v in zip(keys, values)]
        json_str = "{\n" + ",\n".join(kv_pairs) + "\n}"

        target_key = keys[target_idx]
        target_value = values[target_idx]

        prompt = (f"Below is a JSON object with many key-value pairs. "
                  f"Find the value for the key \"{target_key}\".\n\n"
                  f"{json_str}\n\n"
                  f"The value for key \"{target_key}\" is: ")

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

        if len(prompt_ids) > ctx_len + 200:
            reduce_n = int(num_kv * ctx_len / len(prompt_ids) * 0.9)
            kv_pairs = kv_pairs[:reduce_n]
            if target_idx >= reduce_n:
                kv_pairs.append(f'  "{target_key}": "{target_value}"')
            json_str = "{\n" + ",\n".join(kv_pairs) + "\n}"
            prompt = (f"Below is a JSON object with many key-value pairs. "
                      f"Find the value for the key \"{target_key}\".\n\n"
                      f"{json_str}\n\n"
                      f"The value for key \"{target_key}\" is: ")
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

        trials.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "answers": [target_value],
            "task": "json_kv",
            "ctx_len": ctx_len,
            "metric_fn": "subem",
        })
    return trials


# ── Task 2: RAG (TriviaQA) ──
# HELMET-style RAG: provide many passages (one containing the answer),
# query with a question. Uses TriviaQA questions + PG19 distractor passages.

def load_trivia_qa_data(max_examples=200):
    """Load TriviaQA questions + answers from HuggingFace."""
    import socket
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4

    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext",
                      split="validation", streaming=True, trust_remote_code=True)
    examples = []
    for item in ds:
        question = item.get("question", "")
        answer = item.get("answer", {})
        if not question or not answer:
            continue
        value = answer.get("value", "")
        aliases = answer.get("aliases", [])
        all_answers = list(set([value] + aliases))
        if not value:
            continue
        examples.append({"question": question, "answers": all_answers[:5],
                         "primary_answer": value})
        if len(examples) >= max_examples:
            break

    socket.getaddrinfo = _orig
    return examples


def load_pg19_filler(tokenizer, num_docs=10, min_len=20000):
    import socket
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4

    from datasets import load_dataset
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    texts = []
    for example in ds:
        if len(example["text"]) > min_len:
            texts.append(example["text"][:20000])
            if len(texts) >= num_docs:
                break

    socket.getaddrinfo = _orig
    return texts


def generate_rag_tqa_trials(tqa_data, filler_texts, tokenizer, rng, ctx_len, n):
    """Generate RAG trials: TriviaQA question, answer embedded in PG19 filler."""
    trials = []
    chunk_size = 300

    filler_pool = []
    for ft in filler_texts:
        for i in range(0, min(len(ft), 8000), chunk_size):
            filler_pool.append(ft[i:i + chunk_size])

    for idx in range(min(n, len(tqa_data))):
        ex = tqa_data[idx]
        question = ex["question"]
        answers = ex["answers"]
        primary = ex["primary_answer"]

        gold_passage = (f"According to established sources, the answer to the "
                        f"question \"{question}\" is {primary}. This is a "
                        f"well-documented fact.")

        target_chars = ctx_len * 3
        passages = [gold_passage]
        while len(" ".join(passages)) < target_chars and filler_pool:
            fi = int(rng.integers(len(filler_pool)))
            passages.append(filler_pool[fi])

        rng.shuffle(passages)

        context = "\n\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(passages))
        prompt = (f"Answer the following question based on the provided passages.\n\n"
                  f"{context}\n\n"
                  f"Question: {question}\n"
                  f"Answer: ")

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > ctx_len + 200:
            prompt_ids = prompt_ids[:ctx_len + 100]

        trials.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "answers": answers,
            "task": "rag_tqa",
            "ctx_len": ctx_len,
            "metric_fn": "subem",
        })
    return trials


# ── Task 3: ICL (TREC Coarse) ──
# Following HELMET's ICL category: provide many labeled examples,
# classify a new example.

TREC_COARSE_LABELS = [
    "abbreviation", "description and abstract concepts", "entities",
    "human beings", "locations", "numeric values",
]


def load_trec_data():
    """Load TREC coarse classification data from SetFit/TREC-QC."""
    import socket
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4

    from datasets import load_dataset
    ds = load_dataset("SetFit/TREC-QC", split="train")
    test_ds = load_dataset("SetFit/TREC-QC", split="test")

    socket.getaddrinfo = _orig
    return list(ds), list(test_ds)


def generate_icl_trec_trials(train_data, test_data, tokenizer, rng, ctx_len, n):
    """Generate ICL trials with TREC classification examples."""
    trials = []

    for idx in range(min(n, len(test_data))):
        test_ex = test_data[idx]
        test_q = test_ex["text"]
        test_label = test_ex["label_coarse_text"]

        target_chars = ctx_len * 3
        demos = []
        indices = rng.permutation(len(train_data))
        char_count = 0
        for ti in indices:
            tr = train_data[ti]
            demo_text = f"Question: {tr['text']}\nCategory: {tr['label_coarse_text']}"
            demos.append(demo_text)
            char_count += len(demo_text) + 2
            if char_count > target_chars:
                break

        context = "\n\n".join(demos)
        prompt = (f"Classify each question into one of these categories: "
                  f"{', '.join(TREC_COARSE_LABELS)}.\n\n"
                  f"{context}\n\n"
                  f"Question: {test_q}\nCategory: ")

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > ctx_len + 200:
            prompt_ids = prompt_ids[:ctx_len + 100]

        trials.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "answers": [test_label],
            "task": "icl_trec",
            "ctx_len": ctx_len,
            "metric_fn": "accuracy",
        })
    return trials


# ── Scoring ──

def score_trial(trial, generated_text):
    fn = trial["metric_fn"]
    if fn == "subem":
        return substring_em(generated_text, trial["answers"])
    elif fn == "accuracy":
        return accuracy_match(generated_text, trial["answers"])
    return 0.0


# ── Generation helpers ──

@torch.no_grad()
def generate_greedy(model, input_ids, max_new_tokens=32, eos_token_id=None):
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


@torch.no_grad()
def generate_from_embeds(model, inputs_embeds, attention_mask, position_ids,
                         max_new_tokens=32, eos_token_id=None):
    out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1)
    generated = [next_tok.item()]

    embed_layer = model.get_input_embeddings()
    seq_len = inputs_embeds.shape[1]

    for _ in range(max_new_tokens - 1):
        new_embed = embed_layer(next_tok.unsqueeze(0))
        new_pos = torch.tensor([[seq_len + len(generated) - 1]], device=DEVICE)
        new_mask = torch.ones(1, seq_len + len(generated), device=DEVICE,
                              dtype=attention_mask.dtype)
        out = model(inputs_embeds=new_embed, attention_mask=new_mask,
                    position_ids=new_pos, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok.item())
        if eos_token_id and next_tok.item() == eos_token_id:
            break
    return generated


# ── Condition evaluators ──

def run_truncation(model, tokenizer, trials, max_gen):
    results = []
    for trial in trials:
        ids = trial["prompt_ids"]
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append(score_trial(trial, pred))
    return results


def run_full_context(model, tokenizer, trials, max_gen):
    results = []
    for trial in trials:
        ids = trial["prompt_ids"]
        if len(ids) > 18000:
            ids = ids[:18000]
        input_ids = torch.tensor([ids], device=DEVICE)
        try:
            gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        results.append(score_trial(trial, pred))
    return results


def run_haste(haste_model, tokenizer, trials, max_gen):
    has_retainer = (hasattr(haste_model, 'token_retainer')
                    and haste_model.token_retainer is not None)
    results = []
    for trial in trials:
        prompt_ids = trial["prompt_ids"]
        seq_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        seq_len = seq_tensor.shape[1]

        state = haste_model.init_state(1, DEVICE)
        ret_ids = ret_pos = ret_sc = None
        num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)

        for c in range(num_prefix):
            chunk = seq_tensor[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
            logits, state, loss_mask = haste_model.forward_chunk(
                chunk, state, chunk_idx=c,
                retained_ids=ret_ids, retained_positions=ret_pos,
            )
            if has_retainer:
                needs_h = haste_model.token_retainer.strategy in (
                    "learned", "recon_error", "state_dissim", "span_recon",
                    "leverage", "passage_anomaly",
                )
                ch = haste_model._extract_hidden_states(chunk) if needs_h else None
                ni, np_, ns = haste_model.token_retainer.score_and_select(
                    chunk, chunk_start_pos=c * CHUNK_SIZE,
                    logits=logits, loss_mask=loss_mask,
                    hidden_states=ch, state=state,
                )
                ret_ids, ret_pos, ret_sc = haste_model.token_retainer.merge_buffer(
                    ret_ids, ret_pos, ret_sc, ni, np_, ns,
                )

        last_start = num_prefix * CHUNK_SIZE
        last_chunk = seq_tensor[:, last_start:]
        B, C_last = last_chunk.shape

        injected_state = haste_model.position.apply_position_embedding(state)
        state_pos = haste_model.position.assign_positions(
            batch_size=1, chunk_idx=num_prefix, chunk_size=C_last, device=DEVICE)

        chunk_embeds = haste_model._get_chunk_embeds(last_chunk)
        chunk_mask = torch.ones(1, C_last, device=DEVICE, dtype=torch.long)
        chunk_start = haste_model.position.get_chunk_start_position(num_prefix, C_last)
        chunk_pos = torch.arange(chunk_start, chunk_start + C_last, device=DEVICE).unsqueeze(0)

        retained_embeds = None
        if ret_ids is not None and ret_ids.shape[1] > 0:
            retained_embeds = haste_model._reencode_retained(ret_ids, 14)

        inject_kwargs = dict(
            state_tokens=injected_state,
            chunk_embeds=chunk_embeds,
            chunk_attention_mask=chunk_mask,
            chunk_position_ids=chunk_pos,
            state_position_ids=state_pos,
        )
        if retained_embeds is not None:
            inject_kwargs["retained_embeds"] = retained_embeds
            inject_kwargs["retained_position_ids"] = ret_pos

        model_inputs = haste_model.injector.prepare_inputs(**inject_kwargs)
        model_inputs.pop("_loss_mask", None)
        model_inputs.pop("_kv_injection", None)

        gen_ids = generate_from_embeds(
            haste_model.base_model,
            model_inputs["inputs_embeds"],
            model_inputs["attention_mask"],
            model_inputs["position_ids"],
            max_new_tokens=max_gen,
            eos_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append(score_trial(trial, pred))
    return results


# ── HASTE model loading ──

def load_haste(base_model, device, tokenizer):
    from models.haste_model import HASTEModel
    from models.retention import TokenRetainer, LearnedTokenScorer
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=4, lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)

    haste = HASTEModel(
        base_model=peft_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=64,
        chunk_size=CHUNK_SIZE,
        extraction_layer="final",
    )
    haste.reencode_retained = True
    haste.reencode_layers = 14
    haste.reencode_full_context = True

    scorer_path = HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt"
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=DTYPE).eval()

    retainer = TokenRetainer(max_retained=256, strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer
    haste.token_retainer = retainer

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    ckpt_path = HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing, unexpected = haste.load_state_dict(state_dict, strict=False)
    print(f"  HASTE loaded: {len(state_dict)} keys, {len(missing)} missing")

    haste = haste.to(device=device, dtype=DTYPE)
    haste.eval()
    return haste


# ── Main ──

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES)
    parser.add_argument("--tasks", type=str, default=DEFAULT_TASKS)
    parser.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    parser.add_argument("--context-lengths", type=str,
                        default=",".join(str(c) for c in DEFAULT_CONTEXT_LENGTHS))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tasks = args.tasks.split(",")
    conditions = args.conditions.split(",")
    context_lengths = [int(c) for c in args.context_lengths.split(",")]
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    print("HELMET-Compatible Pilot Evaluation")
    print(f"Tasks: {tasks}")
    print(f"Conditions: {conditions}")
    print(f"Context lengths: {context_lengths}")
    print(f"Examples per (task, ctx_len): {args.max_examples}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    # ── Generate trials ──
    all_trials = {}

    if "json_kv" in tasks:
        print("\nGenerating JSON KV recall trials...")
        kv_trials = []
        for ctx_len in context_lengths:
            kv_trials.extend(generate_json_kv_trials(
                tokenizer, rng, ctx_len, args.max_examples))
        all_trials["json_kv"] = kv_trials
        print(f"  {len(kv_trials)} trials")

    if "rag_tqa" in tasks:
        print("\nLoading TriviaQA data...")
        tqa_data = load_trivia_qa_data(
            max_examples=args.max_examples * len(context_lengths) + 20)
        print(f"  Loaded {len(tqa_data)} TriviaQA examples")
        if tqa_data:
            print("Loading PG19 filler text...")
            filler_texts = load_pg19_filler(tokenizer)
            tqa_trials = []
            for ctx_len in context_lengths:
                tqa_trials.extend(generate_rag_tqa_trials(
                    tqa_data, filler_texts, tokenizer, rng, ctx_len, args.max_examples))
            all_trials["rag_tqa"] = tqa_trials
            print(f"  {len(tqa_trials)} RAG trials")
        else:
            print("  WARNING: no TriviaQA data loaded, skipping rag_tqa")
            tasks = [t for t in tasks if t != "rag_tqa"]

    if "icl_trec" in tasks:
        print("\nLoading TREC classification data...")
        try:
            trec_train, trec_test = load_trec_data()
            print(f"  Train: {len(trec_train)}, Test: {len(trec_test)}")
            icl_trials = []
            for ctx_len in context_lengths:
                icl_trials.extend(generate_icl_trec_trials(
                    trec_train, trec_test, tokenizer, rng, ctx_len, args.max_examples))
            all_trials["icl_trec"] = icl_trials
            print(f"  {len(icl_trials)} ICL trials")
        except Exception as e:
            print(f"  WARNING: TREC load failed ({e}), skipping icl_trec")
            tasks = [t for t in tasks if t != "icl_trec"]

    tasks = [t for t in tasks if t in all_trials]

    results = {}

    # ── Base-model conditions ──
    base_conds = [c for c in conditions if c in ("truncation", "full")]
    if base_conds:
        print("\nLoading base model...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model.eval()

        for task in tasks:
            spec = TASK_SPECS[task]
            trials = all_trials[task]
            max_gen = spec["max_gen"]

            for cond in base_conds:
                print(f"\n  {task}/{cond} ({len(trials)} trials)...")
                t0 = time.time()
                if cond == "truncation":
                    scores = run_truncation(model, tokenizer, trials, max_gen)
                elif cond == "full":
                    scores = run_full_context(model, tokenizer, trials, max_gen)
                elapsed = time.time() - t0
                mean = float(np.mean(scores))
                print(f"    {spec['metric']}={mean:.3f} ({elapsed:.1f}s)")

                per_ctx = {}
                for ctx_len in context_lengths:
                    mask = [i for i, t in enumerate(trials) if t["ctx_len"] == ctx_len]
                    per_ctx[f"{ctx_len // 1024}k"] = (
                        float(np.mean([scores[i] for i in mask])) if mask else 0.0)

                results[f"{task}/{cond}"] = {
                    "mean": mean, "metric": spec["metric"],
                    "n": len(scores), "per_ctx": per_ctx,
                    "elapsed_s": round(elapsed, 1),
                }

        del model
        torch.cuda.empty_cache()

    # ── HASTE condition ──
    if "haste" in conditions:
        print("\nLoading HASTE LoRA r4...")
        haste_base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        haste_base.eval()
        haste_model = load_haste(haste_base, DEVICE, tokenizer)

        for task in tasks:
            spec = TASK_SPECS[task]
            trials = all_trials[task]
            max_gen = spec["max_gen"]
            print(f"\n  {task}/haste ({len(trials)} trials)...")
            t0 = time.time()
            scores = run_haste(haste_model, tokenizer, trials, max_gen)
            elapsed = time.time() - t0
            mean = float(np.mean(scores))
            print(f"    {spec['metric']}={mean:.3f} ({elapsed:.1f}s)")

            per_ctx = {}
            for ctx_len in context_lengths:
                mask = [i for i, t in enumerate(trials) if t["ctx_len"] == ctx_len]
                per_ctx[f"{ctx_len // 1024}k"] = (
                    float(np.mean([scores[i] for i in mask])) if mask else 0.0)

            results[f"{task}/haste"] = {
                "mean": mean, "metric": spec["metric"],
                "n": len(scores), "per_ctx": per_ctx,
                "elapsed_s": round(elapsed, 1),
            }

        del haste_model, haste_base
        torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 80)
    print("HELMET PILOT RESULTS")
    print("=" * 80)

    for task in tasks:
        spec = TASK_SPECS[task]
        print(f"\n{spec['name']} (HELMET category: {spec['helmet_category']}, "
              f"metric={spec['metric']}):")
        header = f"  {'Condition':<15}"
        for ctx_len in context_lengths:
            header += f" {ctx_len//1024}K{'':<5}"
        header += f" {'Mean':<8}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for cond in conditions:
            key = f"{task}/{cond}"
            if key not in results:
                continue
            r = results[key]
            row = f"  {cond:<15}"
            for ctx_len in context_lengths:
                v = r["per_ctx"].get(f"{ctx_len // 1024}k", 0)
                row += f" {v:<8.3f}"
            row += f" {r['mean']:<8.3f}"
            print(row)

    # Save
    out_path = HASTE_ROOT / "paper_results_helmet_pilot.json"
    save_data = {
        "results": results,
        "_meta": {
            "tasks": {t: TASK_SPECS[t] for t in tasks},
            "conditions": conditions,
            "context_lengths": context_lengths,
            "max_examples": args.max_examples,
            "seed": args.seed,
            "model": BASE_MODEL_ID,
            "note": "HELMET-style pilot (Yen et al., 2025). "
                    "Same task categories and metrics, self-contained data generation. "
                    "RAG uses TriviaQA + constructed gold passages (not NQ).",
        }
    }
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
