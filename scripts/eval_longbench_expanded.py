#!/usr/bin/env python3
"""Expanded LongBench evaluation: 4 QA + 2 summarization tasks.

Extends the 3-task pilot (qasper, hotpotqa, multifieldqa_en) with:
  - 2wikimqa (multi-hop QA, token F1)
  - gov_report (summarization, ROUGE-L)
  - multi_news (summarization, ROUGE-L)

Conditions: HASTE LoRA, truncation, full context, BM25, SBERT,
            LLMLingua, SnapKV.

Uses official LongBench task definitions and standard metrics:
  QA tasks: token-level F1 (matching LongBench evaluation)
  Summarization tasks: ROUGE-L F-measure

Usage:
    python scripts/eval_longbench_expanded.py [--max-examples 50]
    python scripts/eval_longbench_expanded.py --tasks 2wikimqa,gov_report,multi_news
    python scripts/eval_longbench_expanded.py --conditions truncation,full,bm25

Outputs:
    paper_results_longbench_expanded.json
"""

import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HASTE_ROOT = Path(__file__).resolve().parent.parent
LONGBENCH_DIR = Path("/tmp/longbench_data/data")
CHUNK_SIZE = 2048
MAX_CTX_TOKENS = 14336
MIN_CTX_TOKENS = 2048
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B"

# Task definitions: name -> (category, metric, max_new_tokens)
TASK_DEFS = {
    # QA tasks (from pilot)
    "qasper":           ("qa",   "f1",      50),
    "hotpotqa":         ("qa",   "f1",      50),
    "multifieldqa_en":  ("qa",   "f1",      50),
    # New QA task
    "2wikimqa":         ("qa",   "f1",      50),
    # Summarization tasks
    "gov_report":       ("summ", "rouge_l", 512),
    "multi_news":       ("summ", "rouge_l", 256),
}

DEFAULT_TASKS = list(TASK_DEFS.keys())
DEFAULT_CONDITIONS = "truncation,full,haste,snapkv,bm25,sbert,llmlingua"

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


def rouge_l_score(pred, gold_list):
    """Compute ROUGE-L F-measure against best gold reference."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    best = 0.0
    for gold in gold_list:
        scores = scorer.score(gold, pred)
        best = max(best, scores["rougeL"].fmeasure)
    return best


def compute_metric(pred, gold_list, metric_name):
    if metric_name == "f1":
        return token_f1(pred, gold_list)
    elif metric_name == "rouge_l":
        return rouge_l_score(pred, gold_list)
    raise ValueError(f"Unknown metric: {metric_name}")


# ── Data loading ──

def load_task(task_name, tokenizer, max_examples):
    path = LONGBENCH_DIR / f"{task_name}.jsonl"
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping")
        return []
    category, metric, max_gen = TASK_DEFS[task_name]
    examples = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            ctx = item["context"]
            question = item["input"]
            answers = item["answers"]
            if isinstance(answers, str):
                answers = [answers]

            ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
            if len(ctx_ids) < MIN_CTX_TOKENS or len(ctx_ids) > MAX_CTX_TOKENS:
                continue

            prompt = build_prompt(task_name, ctx, question)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

            examples.append({
                "context": ctx,
                "question": question,
                "answers": answers,
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "ctx_ids": ctx_ids,
                "ctx_tokens": len(ctx_ids),
                "task": task_name,
                "category": category,
                "metric": metric,
                "max_new_tokens": max_gen,
            })
            if len(examples) >= max_examples:
                break
    return examples


def build_prompt(task, context, question):
    if task in ("qasper", "multifieldqa_en"):
        return (f"Read the following document and answer the question.\n\n"
                f"Document: {context}\n\nQuestion: {question}\n\nAnswer:")
    elif task in ("hotpotqa", "2wikimqa"):
        return (f"Answer the following question based on the provided context.\n\n"
                f"Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    elif task == "gov_report":
        return (f"Write a summary of the following government report.\n\n"
                f"Report: {context}\n\nSummary:")
    elif task == "multi_news":
        return (f"Write a summary of the following news articles.\n\n"
                f"Articles: {context}\n\nSummary:")
    return f"{context}\n\n{question}"


# ── Generation helpers ──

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


@torch.no_grad()
def generate_from_embeds(model, inputs_embeds, attention_mask, position_ids,
                         max_new_tokens=50, eos_token_id=None):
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
        new_mask = torch.ones(1, seq_len + len(generated), device=DEVICE, dtype=attention_mask.dtype)
        out = model(inputs_embeds=new_embed, attention_mask=new_mask,
                    position_ids=new_pos, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok.item())
        if eos_token_id and next_tok.item() == eos_token_id:
            break
    return generated


# ── Text chunking for retrieval ──

def chunk_text(text, tokenizer, chunk_size=512):
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(all_ids), chunk_size):
        cids = all_ids[i:i + chunk_size]
        ctext = tokenizer.decode(cids, skip_special_tokens=True)
        chunks.append({"text": ctext, "ids": cids, "start": i})
    return chunks


# ── Condition: Truncation ──

def eval_truncation(model, tokenizer, examples, default_max_tokens):
    results = []
    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ids = ex["prompt_ids"]
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


# ── Condition: Full context ──

def eval_full_context(model, tokenizer, examples, default_max_tokens):
    results = []
    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ids = ex["prompt_ids"]
        if len(ids) > 16384:
            ids = ids[:16384]
        input_ids = torch.tensor([ids], device=DEVICE)
        try:
            gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


# ── Condition: BM25 retrieval ──

def eval_bm25(model, tokenizer, examples, default_max_tokens, top_k=3):
    from rank_bm25 import BM25Okapi
    results = []
    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ctx = ex["context"]
        question = ex["question"]
        chunks = chunk_text(ctx, tokenizer, chunk_size=512)
        if not chunks:
            results.append({"score": 0.0, "metric": ex["metric"],
                            "pred": "", "gold": ex["answers"][0][:300]})
            continue

        corpus = [c["text"] for c in chunks]
        tokenized_corpus = [c.lower().split() for c in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = question.lower().split()
        scores = bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-top_k:][::-1]

        retrieved = "\n".join(corpus[i] for i in top_indices)
        prompt = build_prompt(ex["task"], retrieved, question)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


# ── Condition: SBERT retrieval ──

def eval_sbert(model, tokenizer, examples, default_max_tokens, top_k=3):
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    results = []
    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ctx = ex["context"]
        question = ex["question"]
        chunks = chunk_text(ctx, tokenizer, chunk_size=512)
        if not chunks:
            results.append({"score": 0.0, "metric": ex["metric"],
                            "pred": "", "gold": ex["answers"][0][:300]})
            continue

        corpus = [c["text"] for c in chunks]
        q_emb = sbert.encode([question], convert_to_tensor=True)
        c_emb = sbert.encode(corpus, convert_to_tensor=True, batch_size=32)
        sims = torch.nn.functional.cosine_similarity(q_emb, c_emb).cpu().numpy()
        top_indices = np.argsort(sims)[-top_k:][::-1]

        retrieved = "\n".join(corpus[i] for i in top_indices)
        prompt = build_prompt(ex["task"], retrieved, question)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


# ── Condition: LLMLingua ──

def eval_llmlingua(compressor, model, tokenizer, examples, default_max_tokens,
                   target_token=2048):
    results = []
    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ctx = ex["context"]
        question = ex["question"]

        seg_len = 512
        segments = [ctx[i:i+seg_len] for i in range(0, len(ctx), seg_len)]

        try:
            compressed = compressor.compress_prompt(
                context=segments,
                question=question,
                target_token=target_token,
                condition_in_question="after_condition",
                use_sentence_level_filter=False,
            )
            compressed_ctx = compressed["compressed_prompt"]
            if compressed_ctx.endswith(question):
                compressed_ctx = compressed_ctx[:-len(question)].strip()
        except Exception:
            compressed_ctx = ctx[:3000]

        prompt = build_prompt(ex["task"], compressed_ctx, question)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > 4096:
            ids = ids[-4096:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


# ── Condition: SnapKV ──

def eval_snapkv(model, tokenizer, examples, default_max_tokens, budget=2048):
    from transformers.cache_utils import DynamicCache
    results = []
    window = 64

    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ids = ex["prompt_ids"]
        if len(ids) > 16384:
            ids = ids[:16384]
        input_ids = torch.tensor([ids], device=DEVICE)
        orig_seq_len = len(ids)

        try:
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=True)
                past = out.past_key_values

                if orig_seq_len > budget:
                    pruned_past = prune_kv_from_cache(model, past, budget, window, orig_seq_len)
                    next_tok = out.logits[:, -1, :].argmax(dim=-1)
                    gen_ids = [next_tok.item()]
                    past = pruned_past
                    cur_pos = orig_seq_len
                    for _ in range(max_gen - 1):
                        pos_ids = torch.tensor([[cur_pos]], device=DEVICE)
                        out2 = model(input_ids=next_tok.unsqueeze(0),
                                     past_key_values=past, use_cache=True,
                                     position_ids=pos_ids)
                        past = out2.past_key_values
                        next_tok = out2.logits[:, -1, :].argmax(dim=-1)
                        gen_ids.append(next_tok.item())
                        cur_pos += 1
                        if next_tok.item() == tokenizer.eos_token_id:
                            break
                else:
                    gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)

                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""

        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})
    return results


def prune_kv_from_cache(model, past_kv, budget, window, seq_len):
    """Value-norm-based KV pruning (SnapKV-style without attention weights)."""
    from transformers.cache_utils import DynamicCache

    is_dynamic = isinstance(past_kv, DynamicCache)
    num_layers = len(past_kv.layers) if is_dynamic else len(past_kv)

    if is_dynamic:
        first_k = past_kv.layers[0].keys
    else:
        first_k = past_kv[0][0]

    B = first_k.shape[0]
    prefix_len = seq_len - window
    prefix_budget = budget - window

    if prefix_budget <= 0 or prefix_len <= 0:
        return past_kv

    cum_scores = torch.zeros(B, prefix_len, device=first_k.device)
    for layer_idx in range(num_layers):
        if is_dynamic:
            v = past_kv.layers[layer_idx].values
        else:
            _, v = past_kv[layer_idx]
        prefix_v = v[:, :, :prefix_len, :]
        v_norms = prefix_v.float().norm(dim=-1)
        cum_scores += v_norms.sum(dim=1)

    _, prefix_top = cum_scores.topk(min(prefix_budget, prefix_len), dim=-1, sorted=True)
    prefix_top = prefix_top.sort(dim=-1).values

    window_indices = torch.arange(prefix_len, seq_len, device=first_k.device).unsqueeze(0).expand(B, -1)
    keep_indices = torch.cat([prefix_top, window_indices], dim=-1)

    pruned_cache = DynamicCache()
    actual_budget = keep_indices.shape[1]
    for layer_idx in range(num_layers):
        if is_dynamic:
            k = past_kv.layers[layer_idx].keys
            v = past_kv.layers[layer_idx].values
        else:
            k, v = past_kv[layer_idx]
        num_heads, head_dim = k.shape[1], k.shape[3]
        idx = keep_indices.unsqueeze(1).unsqueeze(3).expand(B, num_heads, actual_budget, head_dim)
        k_pruned = torch.gather(k, 2, idx)
        v_pruned = torch.gather(v, 2, idx)
        pruned_cache.update(k_pruned, v_pruned, layer_idx)
    return pruned_cache


# ── Condition: HASTE ──

def load_haste(base_model, device, tokenizer=None):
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

    scorer_path = HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt"
    if scorer_path.exists():
        scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
        scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
        scorer = scorer.to(device=device, dtype=DTYPE).eval()
    else:
        scorer = None

    retainer = TokenRetainer(max_retained=256, strategy="learned")
    if tokenizer:
        retainer._tokenizer = tokenizer
    if scorer is not None:
        retainer.learned_scorer = scorer
    haste.token_retainer = retainer

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    ckpt_path = HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"
    if ckpt_path.exists():
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        print(f"  HASTE loaded: {len(state_dict)} keys, {len(missing)} missing, {len(unexpected)} unexpected")

    haste = haste.to(device=device, dtype=DTYPE)
    haste.eval()
    return haste


@torch.no_grad()
def eval_haste(haste_model, tokenizer, examples, default_max_tokens):
    results = []
    has_retainer = hasattr(haste_model, 'token_retainer') and haste_model.token_retainer is not None

    for ex in examples:
        max_gen = ex.get("max_new_tokens", default_max_tokens)
        ctx_ids = ex["ctx_ids"]
        question = ex["question"]

        q_text = f"\n\nQuestion: {question}\n\nAnswer:"
        if ex["category"] == "summ":
            if ex["task"] == "gov_report":
                q_text = "\n\nSummary:"
            elif ex["task"] == "multi_news":
                q_text = "\n\nSummary:"
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)

        full_seq = ctx_ids + q_ids
        seq_tensor = torch.tensor(full_seq, dtype=torch.long, device=DEVICE).unsqueeze(0)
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
        m = haste_model.num_state_tokens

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
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        score = compute_metric(pred, ex["answers"], ex["metric"])
        results.append({"score": score, "metric": ex["metric"],
                        "pred": pred[:300], "gold": ex["answers"][0][:300]})

    return results


# ── Main ──

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    parser.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    parser.add_argument("--llmlingua-target", type=int, default=2048)
    args = parser.parse_args()

    conditions = args.conditions.split(",")
    tasks = args.tasks.split(",")

    print(f"Tasks: {tasks}")
    print(f"Conditions: {conditions}")
    print(f"Max examples per task: {args.max_examples}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    print("\nLoading LongBench data...")
    all_examples = {}
    for task in tasks:
        if task not in TASK_DEFS:
            print(f"  WARNING: unknown task {task}, skipping")
            continue
        exs = load_task(task, tokenizer, args.max_examples)
        all_examples[task] = exs
        if exs:
            ctx_lens = [e["ctx_tokens"] for e in exs]
            cat, met, mnt = TASK_DEFS[task]
            print(f"  {task} [{cat}/{met}]: {len(exs)} examples "
                  f"(ctx: {min(ctx_lens)}-{max(ctx_lens)}, "
                  f"med={sorted(ctx_lens)[len(ctx_lens)//2]}, max_gen={mnt})")
        else:
            print(f"  {task}: 0 examples (skipped)")
    tasks = [t for t in tasks if t in all_examples and all_examples[t]]

    results = {}

    # ── Base-model conditions (truncation, full, bm25, sbert) ──
    base_conds = [c for c in conditions if c in ("truncation", "full", "bm25", "sbert")]
    if base_conds:
        print("\nLoading SDPA base model...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model.eval()

        for task in tasks:
            exs = all_examples[task]
            print(f"\n{'='*60}")
            print(f"Task: {task} ({len(exs)} examples, metric={exs[0]['metric']})")
            print(f"{'='*60}")

            for cond in base_conds:
                print(f"  Running {cond}...")
                t0 = time.time()
                if cond == "truncation":
                    res = eval_truncation(model, tokenizer, exs, 50)
                elif cond == "full":
                    res = eval_full_context(model, tokenizer, exs, 50)
                elif cond == "bm25":
                    res = eval_bm25(model, tokenizer, exs, 50)
                elif cond == "sbert":
                    res = eval_sbert(model, tokenizer, exs, 50)
                mean_score = np.mean([r["score"] for r in res])
                elapsed = time.time() - t0
                metric_name = exs[0]["metric"].upper().replace("_", "-")
                print(f"    {metric_name}={mean_score:.3f} ({elapsed:.1f}s)")
                results[f"{task}/{cond}"] = {
                    "mean_score": float(mean_score),
                    "metric": exs[0]["metric"],
                    "n": len(res),
                    "per_example": res,
                }

        del model
        torch.cuda.empty_cache()

    # ── LLMLingua condition ──
    if "llmlingua" in conditions:
        print("\nLoading LLMLingua compressor...")
        from llmlingua import PromptCompressor
        compressor = PromptCompressor(model_name=BASE_MODEL_ID, device_map="cuda")

        print("Loading base model for LLMLingua evaluation...")
        model_ll = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model_ll.eval()

        for task in tasks:
            exs = all_examples[task]
            print(f"\n  Running LLMLingua-{args.llmlingua_target} on {task}...")
            t0 = time.time()
            res = eval_llmlingua(compressor, model_ll, tokenizer, exs, 50,
                                target_token=args.llmlingua_target)
            mean_score = np.mean([r["score"] for r in res])
            elapsed = time.time() - t0
            metric_name = exs[0]["metric"].upper().replace("_", "-")
            print(f"    {metric_name}={mean_score:.3f} ({elapsed:.1f}s)")
            results[f"{task}/llmlingua"] = {
                "mean_score": float(mean_score),
                "metric": exs[0]["metric"],
                "n": len(res),
                "per_example": res,
            }

        del model_ll, compressor
        torch.cuda.empty_cache()

    # ── HASTE condition ──
    if "haste" in conditions:
        print("\nLoading SDPA model + HASTE checkpoint...")
        model_for_haste = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model_for_haste.eval()
        haste_model = load_haste(model_for_haste, DEVICE, tokenizer)

        for task in tasks:
            exs = all_examples[task]
            print(f"\n  Running HASTE LoRA on {task}...")
            t0 = time.time()
            res = eval_haste(haste_model, tokenizer, exs, 50)
            mean_score = np.mean([r["score"] for r in res])
            elapsed = time.time() - t0
            metric_name = exs[0]["metric"].upper().replace("_", "-")
            print(f"    {metric_name}={mean_score:.3f} ({elapsed:.1f}s)")
            results[f"{task}/haste_lora"] = {
                "mean_score": float(mean_score),
                "metric": exs[0]["metric"],
                "n": len(res),
                "per_example": res,
            }

        del haste_model, model_for_haste
        torch.cuda.empty_cache()

    # ── SnapKV condition ──
    if "snapkv" in conditions:
        print("\nLoading SDPA model for SnapKV...")
        model_snap = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model_snap.eval()

        for task in tasks:
            exs = all_examples[task]
            print(f"\n  Running SnapKV k=2048 on {task}...")
            t0 = time.time()
            res = eval_snapkv(model_snap, tokenizer, exs, 50, budget=2048)
            mean_score = np.mean([r["score"] for r in res])
            elapsed = time.time() - t0
            metric_name = exs[0]["metric"].upper().replace("_", "-")
            print(f"    {metric_name}={mean_score:.3f} ({elapsed:.1f}s)")
            results[f"{task}/snapkv_k2048"] = {
                "mean_score": float(mean_score),
                "metric": exs[0]["metric"],
                "n": len(res),
                "per_example": res,
            }

        del model_snap
        torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 80)
    print("EXPANDED LONGBENCH SUMMARY")
    print("=" * 80)

    all_conds = sorted(set(k.split("/")[1] for k in results))

    # Group by category
    for cat_name, cat_key in [("QA Tasks (Token F1)", "qa"), ("Summarization (ROUGE-L)", "summ")]:
        cat_tasks = [t for t in tasks if TASK_DEFS.get(t, ("", "", 0))[0] == cat_key]
        if not cat_tasks:
            continue
        print(f"\n{cat_name}")
        header = f"  {'Task':<20}" + "".join(f"{c:<15}" for c in all_conds)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for task in cat_tasks:
            row = f"  {task:<20}"
            for cond in all_conds:
                key = f"{task}/{cond}"
                if key in results:
                    row += f"{results[key]['mean_score']:<15.3f}"
                else:
                    row += f"{'—':<15}"
            print(row)

        if len(cat_tasks) > 1:
            row = f"  {'AVG':<20}"
            for cond in all_conds:
                vals = [results[f"{t}/{cond}"]["mean_score"]
                        for t in cat_tasks if f"{t}/{cond}" in results]
                row += f"{np.mean(vals):<15.3f}" if vals else f"{'—':<15}"
            print(row)

    # Overall summary
    print(f"\n{'Overall Average'}")
    row = f"  {'ALL':<20}"
    for cond in all_conds:
        vals = [results[f"{t}/{cond}"]["mean_score"]
                for t in tasks if f"{t}/{cond}" in results]
        row += f"{np.mean(vals):<15.3f}" if vals else f"{'—':<15}"
    print(row)

    # ── Save results ──
    out_path = HASTE_ROOT / "paper_results_longbench_expanded.json"

    summary = {}
    for key, val in results.items():
        summary[key] = {
            "mean_score": val["mean_score"],
            "metric": val["metric"],
            "n": val["n"],
            "per_example_scores": [r["score"] for r in val["per_example"]],
        }
    summary["_meta"] = {
        "tasks": tasks,
        "task_defs": {k: {"category": v[0], "metric": v[1], "max_new_tokens": v[2]}
                      for k, v in TASK_DEFS.items() if k in tasks},
        "conditions": conditions,
        "max_examples": args.max_examples,
        "llmlingua_target": args.llmlingua_target,
        "chunk_size": CHUNK_SIZE,
        "ctx_range": [MIN_CTX_TOKENS, MAX_CTX_TOKENS],
        "model": BASE_MODEL_ID,
    }

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
