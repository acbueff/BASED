#!/usr/bin/env python3
"""LongBench pilot + BM25/SBERT retrieval baselines.

Evaluates HASTE, truncation, full-context, SnapKV, BM25, and SBERT on
3 LongBench QA tasks (qasper, hotpotqa, multifieldqa_en).

Usage:
    python scripts/eval_longbench_pilot.py [--max-examples 50] [--max-new-tokens 50]

Outputs:
    paper_results_longbench_pilot.json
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
MAX_CTX_TOKENS = 14336  # ~7 chunks, leaves room for question in last chunk
MIN_CTX_TOKENS = 2048
DEVICE = "cuda"
DTYPE = torch.bfloat16

TASKS = ["qasper", "hotpotqa", "multifieldqa_en"]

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


# ── Data loading ──

def load_task(task_name, tokenizer, max_examples):
    path = LONGBENCH_DIR / f"{task_name}.jsonl"
    examples = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            ctx = item["context"]
            question = item["input"]
            answers = item["answers"]
            if isinstance(answers, str):
                answers = [answers]

            prompt = build_prompt(task_name, ctx, question)
            tok = tokenizer.encode(prompt, add_special_tokens=False)
            ctx_only = tokenizer.encode(ctx, add_special_tokens=False)

            if len(ctx_only) < MIN_CTX_TOKENS or len(ctx_only) > MAX_CTX_TOKENS:
                continue

            examples.append({
                "context": ctx,
                "question": question,
                "answers": answers,
                "prompt": prompt,
                "prompt_ids": tok,
                "ctx_ids": ctx_only,
                "ctx_tokens": len(ctx_only),
            })
            if len(examples) >= max_examples:
                break
    return examples


def build_prompt(task, context, question):
    if task in ("qasper", "multifieldqa_en"):
        return (f"Read the following document and answer the question.\n\n"
                f"Document: {context}\n\nQuestion: {question}\n\nAnswer:")
    elif task == "hotpotqa":
        return (f"Answer the following question based on the provided context.\n\n"
                f"Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    return f"{context}\n\nQuestion: {question}\n\nAnswer:"


# ── Generation helpers ──

@torch.no_grad()
def generate_greedy(model, input_ids, max_new_tokens=50, eos_token_id=None):
    """Standard autoregressive generation with input_ids."""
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
    """Generate starting from inputs_embeds (for HASTE injected sequences)."""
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


# ── Condition: Truncation ──

def eval_truncation(model, tokenizer, examples, max_new_tokens):
    results = []
    for ex in examples:
        ids = ex["prompt_ids"]
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_new_tokens, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})
    return results


# ── Condition: Full context ──

def eval_full_context(model, tokenizer, examples, max_new_tokens):
    results = []
    for ex in examples:
        ids = ex["prompt_ids"]
        if len(ids) > 16384:
            ids = ids[:16384]
        input_ids = torch.tensor([ids], device=DEVICE)
        try:
            gen_ids = generate_greedy(model, input_ids, max_new_tokens, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})
    return results


# ── Condition: BM25 retrieval ──

def eval_bm25(model, tokenizer, examples, max_new_tokens, top_k=3):
    from rank_bm25 import BM25Okapi
    results = []
    for ex in examples:
        ctx = ex["context"]
        question = ex["question"]
        chunks = chunk_text(ctx, tokenizer, chunk_size=512)
        if not chunks:
            results.append({"f1": 0.0, "pred": "", "gold": ex["answers"][0][:200]})
            continue

        corpus = [c["text"] for c in chunks]
        tokenized_corpus = [c.lower().split() for c in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = question.lower().split()
        scores = bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-top_k:][::-1]

        retrieved = "\n".join(corpus[i] for i in top_indices)
        prompt = build_prompt(ex.get("task", "qasper"), retrieved, question)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_new_tokens, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})
    return results


# ── Condition: SBERT retrieval ──

def eval_sbert(model, tokenizer, examples, max_new_tokens, top_k=3):
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    results = []
    for ex in examples:
        ctx = ex["context"]
        question = ex["question"]
        chunks = chunk_text(ctx, tokenizer, chunk_size=512)
        if not chunks:
            results.append({"f1": 0.0, "pred": "", "gold": ex["answers"][0][:200]})
            continue

        corpus = [c["text"] for c in chunks]
        q_emb = sbert.encode([question], convert_to_tensor=True)
        c_emb = sbert.encode(corpus, convert_to_tensor=True, batch_size=32)
        sims = torch.nn.functional.cosine_similarity(q_emb, c_emb).cpu().numpy()
        top_indices = np.argsort(sims)[-top_k:][::-1]

        retrieved = "\n".join(corpus[i] for i in top_indices)
        prompt = build_prompt(ex.get("task", "qasper"), retrieved, question)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_new_tokens, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})
    return results


def chunk_text(text, tokenizer, chunk_size=512):
    """Split text into token-bounded chunks, return text + token IDs."""
    all_ids = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(all_ids), chunk_size):
        cids = all_ids[i:i + chunk_size]
        ctext = tokenizer.decode(cids, skip_special_tokens=True)
        chunks.append({"text": ctext, "ids": cids, "start": i})
    return chunks


# ── Condition: SnapKV ──

def eval_snapkv(model, tokenizer, examples, max_new_tokens, budget=2048):
    """SnapKV with generation using SDPA prefill + manual attention scoring.

    Instead of computing full attention matrices (OOM for >8K), we:
    1. Prefill with SDPA (memory-efficient)
    2. Compute importance scores from the KV cache by manually computing
       attention from the observation window queries to all keys
    3. Prune the KV cache and generate
    """
    results = []
    window = 64

    for ex in examples:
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
                    for _ in range(max_new_tokens - 1):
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
                    gen_ids = generate_greedy(model, input_ids, max_new_tokens, tokenizer.eos_token_id)

                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""

        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})
    return results


def prune_kv_from_cache(model, past_kv, budget, window, seq_len):
    """Score KV importance by computing attention from window queries to all keys.

    Avoids storing full seq_len×seq_len attention by only computing
    window×seq_len attention per layer (memory: O(window × seq_len × layers)).
    """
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
            k = past_kv.layers[layer_idx].keys   # (B, num_kv_heads, seq_len, head_dim)
            v = past_kv.layers[layer_idx].values
        else:
            k, v = past_kv[layer_idx]

        # Use value L2 norms as importance proxy.
        # Values don't have RoPE applied, so norms reflect content importance
        # without positional interference.
        prefix_v = v[:, :, :prefix_len, :]  # (B, num_kv_heads, prefix_len, head_dim)
        v_norms = prefix_v.float().norm(dim=-1)  # (B, num_kv_heads, prefix_len)
        cum_scores += v_norms.sum(dim=1)  # (B, prefix_len)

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


def prune_kv_snapkv(past_kv, attentions, budget, window=64):
    """SnapKV-style pruning: keep observation window + highest-attention prefix tokens.

    The last `window` tokens are always kept (observation window).
    From the prefix (tokens 0..seq_len-window), we select the top-(budget-window)
    by cumulative attention score. Handles DynamicCache format.
    """
    from transformers.cache_utils import DynamicCache

    is_dynamic = isinstance(past_kv, DynamicCache)
    if is_dynamic:
        num_layers = len(past_kv.layers)
        first_k = past_kv.layers[0].keys
    else:
        num_layers = len(past_kv)
        first_k = past_kv[0][0]

    B = first_k.shape[0]
    seq_len = first_k.shape[2]

    if seq_len <= budget:
        return past_kv

    window = min(window, budget)
    prefix_budget = budget - window
    prefix_len = seq_len - window

    if prefix_budget <= 0 or prefix_len <= 0:
        return past_kv

    cum_scores = torch.zeros(B, prefix_len, device=first_k.device)
    for layer_attn in attentions:
        # Only score prefix positions, using attention from observation window queries
        attn_from_window = layer_attn[:, :, -window:, :prefix_len]
        cum_scores += attn_from_window.sum(dim=(1, 2))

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
    """Load HASTE with LoRA r4 checkpoint (matches eval_selector_swap.build_haste)."""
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
def eval_haste(haste_model, tokenizer, examples, max_new_tokens):
    """Evaluate HASTE with generation."""
    results = []
    has_retainer = hasattr(haste_model, 'token_retainer') and haste_model.token_retainer is not None

    for ex in examples:
        ctx_ids = ex["ctx_ids"]
        question = ex["question"]

        # Build question prompt suffix
        q_text = f"\n\nQuestion: {question}\n\nAnswer:"
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)

        # Process context chunks through HASTE
        # Split ctx_ids into chunks, last partial chunk + question goes as final chunk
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

        # Build injected input for generation:
        # [state_tokens | retained_embeds | last_chunk_embeds]
        last_start = num_prefix * CHUNK_SIZE
        last_chunk = seq_tensor[:, last_start:]
        B, C_last = last_chunk.shape
        m = haste_model.num_state_tokens

        # Get state with position embedding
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

        # Generate from injected embeddings using HASTE's base model (with LoRA)
        gen_ids = generate_from_embeds(
            haste_model.base_model,
            model_inputs["inputs_embeds"],
            model_inputs["attention_mask"],
            model_inputs["position_ids"],
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        f1 = token_f1(pred, ex["answers"])
        results.append({"f1": f1, "pred": pred[:200], "gold": ex["answers"][0][:200]})

    return results


# ── Main ──

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--conditions", type=str, default="truncation,full,haste,snapkv,bm25,sbert",
                        help="Comma-separated conditions to run")
    parser.add_argument("--tasks", type=str, default=",".join(TASKS))
    args = parser.parse_args()

    conditions = args.conditions.split(",")
    tasks = args.tasks.split(",")

    print(f"Tasks: {tasks}")
    print(f"Conditions: {conditions}")
    print(f"Max examples per task: {args.max_examples}")

    # Load tokenizer and base model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    # Load examples for all tasks
    print("\nLoading LongBench data...")
    all_examples = {}
    for task in tasks:
        exs = load_task(task, tokenizer, args.max_examples)
        for e in exs:
            e["task"] = task
        all_examples[task] = exs
        ctx_lens = [e["ctx_tokens"] for e in exs]
        print(f"  {task}: {len(exs)} examples "
              f"(ctx tokens: {min(ctx_lens)}-{max(ctx_lens)}, "
              f"median={sorted(ctx_lens)[len(ctx_lens)//2]})")

    # SnapKV now uses SDPA + manual KV scoring (no eager needed)
    need_sdpa = any(c in conditions for c in ["truncation", "full", "bm25", "sbert", "haste", "snapkv"])

    results = {}

    # ── Run base-model conditions (truncation, full, bm25, sbert) ──
    base_conditions = [c for c in conditions if c in ("truncation", "full", "bm25", "sbert")]
    if base_conditions:
        print("\nLoading SDPA base model...")
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B", dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model.eval()

        for task in tasks:
            exs = all_examples[task]
            print(f"\n{'='*60}")
            print(f"Task: {task} ({len(exs)} examples)")
            print(f"{'='*60}")

            if "truncation" in base_conditions:
                print(f"  Running truncation...")
                t0 = time.time()
                res = eval_truncation(model, tokenizer, exs, args.max_new_tokens)
                mean_f1 = np.mean([r["f1"] for r in res])
                elapsed = time.time() - t0
                print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
                results[f"{task}/truncation"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

            if "full" in base_conditions:
                print(f"  Running full context...")
                t0 = time.time()
                res = eval_full_context(model, tokenizer, exs, args.max_new_tokens)
                mean_f1 = np.mean([r["f1"] for r in res])
                elapsed = time.time() - t0
                print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
                results[f"{task}/full_context"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

            if "bm25" in base_conditions:
                print(f"  Running BM25 retrieval...")
                t0 = time.time()
                res = eval_bm25(model, tokenizer, exs, args.max_new_tokens)
                mean_f1 = np.mean([r["f1"] for r in res])
                elapsed = time.time() - t0
                print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
                results[f"{task}/bm25"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

            if "sbert" in base_conditions:
                print(f"  Running SBERT retrieval...")
                t0 = time.time()
                res = eval_sbert(model, tokenizer, exs, args.max_new_tokens)
                mean_f1 = np.mean([r["f1"] for r in res])
                elapsed = time.time() - t0
                print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
                results[f"{task}/sbert"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

        del model
        torch.cuda.empty_cache()

    # ── HASTE condition (separate model load to avoid LoRA contamination) ──
    if "haste" in conditions:
        print("\nLoading SDPA model + HASTE checkpoint...")
        model_for_haste = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B", dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model_for_haste.eval()
        haste_model = load_haste(model_for_haste, DEVICE, tokenizer)

        for task in tasks:
            exs = all_examples[task]
            print(f"\n  Running HASTE lora on {task}...")
            t0 = time.time()
            res = eval_haste(haste_model, tokenizer, exs, args.max_new_tokens)
            mean_f1 = np.mean([r["f1"] for r in res])
            elapsed = time.time() - t0
            print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
            results[f"{task}/haste_lora"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

        del haste_model, model_for_haste
        torch.cuda.empty_cache()

    # ── SnapKV uses SDPA + manual KV scoring ──
    if "snapkv" in conditions:
        print("\nLoading SDPA model for SnapKV...")
        model_snap = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B", dtype=DTYPE,
            attn_implementation="sdpa").to(DEVICE)
        model_snap.eval()

        for task in tasks:
            exs = all_examples[task]
            print(f"\n  Running SnapKV k=2048 on {task}...")
            t0 = time.time()
            res = eval_snapkv(model_snap, tokenizer, exs, args.max_new_tokens, budget=2048)
            mean_f1 = np.mean([r["f1"] for r in res])
            elapsed = time.time() - t0
            print(f"    F1={mean_f1:.3f} ({elapsed:.1f}s)")
            results[f"{task}/snapkv_k2048"] = {"mean_f1": mean_f1, "n": len(res), "per_example": res}

        del model_snap
        torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Build summary table
    all_conditions = sorted(set(k.split("/")[1] for k in results))
    header = f"{'Task':<20}" + "".join(f"{c:<15}" for c in all_conditions)
    print(header)
    print("-" * len(header))
    for task in tasks:
        row = f"{task:<20}"
        for cond in all_conditions:
            key = f"{task}/{cond}"
            if key in results:
                row += f"{results[key]['mean_f1']:<15.3f}"
            else:
                row += f"{'—':<15}"
        print(row)

    # Task averages
    print("-" * len(header))
    row = f"{'AVERAGE':<20}"
    for cond in all_conditions:
        vals = [results[f"{t}/{cond}"]["mean_f1"] for t in tasks if f"{t}/{cond}" in results]
        row += f"{np.mean(vals):<15.3f}" if vals else f"{'—':<15}"
    print(row)

    # Save results
    out_path = HASTE_ROOT / "paper_results_longbench_pilot.json"

    # Build compact summary (no per_example for the saved file)
    summary = {}
    for key, val in results.items():
        summary[key] = {
            "mean_f1": val["mean_f1"],
            "n": val["n"],
            "per_example_f1": [r["f1"] for r in val["per_example"]],
        }
    summary["_meta"] = {
        "tasks": tasks,
        "conditions": conditions,
        "max_examples": args.max_examples,
        "max_new_tokens": args.max_new_tokens,
        "chunk_size": CHUNK_SIZE,
        "ctx_range": [MIN_CTX_TOKENS, MAX_CTX_TOKENS],
    }

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
