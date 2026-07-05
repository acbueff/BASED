#!/usr/bin/env python3
"""
Clean two-lane ablation — verifies lane specialization with proper controls.

Conditions (all on the same eval set, same RNG seed):
  1. baseline_retention_only: original HASTE, no type embeddings, no gate, m=64 + k=256
  2. fact_only_remove:        trained two-lane checkpoint, gist positions REMOVED from sequence
  3. fact_only_zero:          trained two-lane checkpoint, gist positions zeroed (the broken version)
  4. both_lanes:              trained two-lane checkpoint, both lanes active
  5. gist_only_remove:        trained two-lane checkpoint, retained tokens REMOVED from sequence
  6. untrained_type_embed:    fresh (untrained) type embeddings + gate, m=64 + k=256

Metrics:
  - NIAH exact-match (teacher-forced, all 4 digits)
  - Full-answer log-likelihood (sum of log-probs over all answer tokens)
  - Gist probes: entity, setting, repeated concept (token accuracy)
  - Truncation/current-chunk baseline for gist probes

Usage:
    python scripts/run_two_lane_ablation.py
"""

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

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from training.gist_probes import generate_gist_probes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048
NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95]
N_PER_CELL = 3  # trials per (length, depth) = 3 * 7 * 3 = 63 total
NUM_CHUNKS_GIST = 4  # 8K prefix for gist eval
GIST_EXAMPLES = 30


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(np.percentile(means, (1 + ci) / 2 * 100))


# ============================================================
# Data
# ============================================================

_haystack_cache = None

def load_haystack_docs(num_docs=20, min_len=50000):
    global _haystack_cache
    if _haystack_cache is not None:
        return _haystack_cache
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    docs = []
    for ex in ds:
        if len(ex["text"]) > min_len:
            docs.append(ex["text"])
            if len(docs) >= num_docs:
                break
    _haystack_cache = docs
    return docs


def load_pg19_ids(tokenizer, num_docs=50, min_len=50000):
    ds = load_dataset(PG19_DATASET_ID, split="test", streaming=True)
    docs = []
    for ex in ds:
        if len(ex["text"]) > min_len:
            ids = tokenizer.encode(ex["text"], add_special_tokens=False)
            if len(ids) >= CHUNK_SIZE * NUM_CHUNKS_GIST:
                docs.append(ids)
            if len(docs) >= num_docs:
                break
    return docs


def build_haystack(tokenizer, target_len, rng):
    docs = load_haystack_docs()
    doc = rng.choice(docs)
    all_ids = tokenizer.encode(doc, add_special_tokens=False)
    if len(all_ids) <= target_len:
        return all_ids[:target_len]
    start = rng.randint(0, len(all_ids) - target_len)
    return all_ids[start:start + target_len]


# ============================================================
# Model factory
# ============================================================

def make_model(base_model, device, dtype, tokenizer, k=256, m=64,
               use_type_embeddings=False, use_gist_gate=False,
               load_two_lane_ckpt=False):
    haste = HASTEModel(
        base_model=base_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=m,
        chunk_size=CHUNK_SIZE,
        extraction_layer="final",
    ).to(device=device, dtype=dtype)

    scorer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "checkpoints", "learned_token_scorer_clean.pt")
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype).eval()

    retainer = TokenRetainer(max_retained=k, strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = 14

    if use_type_embeddings or use_gist_gate:
        haste.enable_two_lane(
            use_type_embeddings=use_type_embeddings,
            use_gist_gate=use_gist_gate,
        )

    if load_two_lane_ckpt:
        ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                 "checkpoints", "two_lane_gist_trained.pt")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"  Loaded two-lane checkpoint: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")

    return haste


# ============================================================
# NIAH exact-match + log-likelihood
# ============================================================

@torch.no_grad()
def evaluate_niah(model, tokenizer, device, rng):
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    trials = []

    for ctx_len in NIAH_CONTEXT_LENGTHS:
        for depth in NIAH_DEPTHS:
            for trial_idx in range(N_PER_CELL):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)
                answer_ids = tokenizer.encode(secret, add_special_tokens=False)

                haystack = build_haystack(tokenizer, ctx_len, rng)
                insert_pos = int(depth * (len(haystack) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack) - len(needle_ids) - 1))

                full_ids = haystack[:insert_pos] + needle_ids + haystack[insert_pos:]
                prefix_ids = full_ids[:ctx_len]
                needle_pos = (insert_pos, insert_pos + len(needle_ids))

                # Teacher-forced: include answer in input
                tf_ids = prefix_ids + probe_ids + answer_ids
                sequence = torch.tensor(tf_ids, dtype=torch.long, device=device).unsqueeze(0)
                logits = _haste_forward(model, sequence, device, needle_pos, has_retainer)

                n_ans = len(answer_ids)
                n_correct = 0
                total_logprob = 0.0
                for j in range(n_ans):
                    logit_vec = logits[-(n_ans - j) - 1, :]
                    pred = logit_vec.argmax(dim=-1).item()
                    if pred == answer_ids[j]:
                        n_correct += 1
                    log_probs = F.log_softmax(logit_vec.float(), dim=-1)
                    total_logprob += log_probs[answer_ids[j]].item()

                # Greedy generation: autoregressive from probe only
                gen_ids = _haste_generate(
                    model, prefix_ids, probe_ids, n_ans,
                    device, needle_pos, has_retainer)
                gen_match = int(gen_ids == answer_ids)

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "exact_match": int(n_correct == n_ans),
                    "greedy_match": gen_match,
                    "n_correct": n_correct,
                    "n_tokens": n_ans,
                    "answer_logprob": total_logprob,
                    "avg_token_logprob": total_logprob / n_ans,
                    "generated": tokenizer.decode(gen_ids) if gen_ids else "",
                    "expected": secret,
                })

    # Aggregate
    from collections import defaultdict
    by_len = defaultdict(list)
    all_em = []
    all_gm = []
    all_lp = []
    for t in trials:
        by_len[t["ctx_len"]].append(t)
        all_em.append(t["exact_match"])
        all_gm.append(t["greedy_match"])
        all_lp.append(t["avg_token_logprob"])

    result = {"exact_match": {}, "greedy_match": {}, "logprob": {}}
    for cl, ts in sorted(by_len.items()):
        k = f"{cl // 1024}k"
        ems = [t["exact_match"] for t in ts]
        gms = [t["greedy_match"] for t in ts]
        lps = [t["avg_token_logprob"] for t in ts]
        result["exact_match"][k] = round(np.mean(ems), 4)
        result["greedy_match"][k] = round(np.mean(gms), 4)
        result["logprob"][k] = round(np.mean(lps), 4)

    result["exact_match"]["overall"] = round(np.mean(all_em), 4)
    result["exact_match"]["ci"] = list(bootstrap_ci(all_em))
    result["greedy_match"]["overall"] = round(np.mean(all_gm), 4)
    result["greedy_match"]["ci"] = list(bootstrap_ci(all_gm))
    result["logprob"]["overall"] = round(np.mean(all_lp), 4)
    result["logprob"]["ci"] = list(bootstrap_ci(all_lp))
    result["n"] = len(trials)
    return result


def _haste_prefix_pass(model, all_ids_list, device, needle_pos, has_retainer):
    """Process prefix chunks through HASTE using same split as _haste_forward.

    Splits so the last CHUNK_SIZE-ish tokens become the generation context,
    while earlier full chunks go through retention. This matches teacher-forced
    behavior and avoids short-chunk encoder artifacts.

    Returns: (state, ret_ids, ret_pos, num_prefix_chunks, tail_ids)
    where tail_ids are the tokens to use as generation context.
    """
    seq_len = len(all_ids_list)
    all_t = torch.tensor(all_ids_list, dtype=torch.long, device=device).unsqueeze(0)
    state = model.init_state(1, device=device)
    ret_ids = None
    ret_pos = None
    ret_sc = None

    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    for c in range(num_prefix):
        chunk = all_t[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, lm = model.forward_chunk(
            chunk, state, chunk_idx=c,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        if has_retainer:
            needs_h = model.token_retainer.strategy in (
                "learned", "recon_error", "state_dissim", "span_recon",
                "leverage", "passage_anomaly",
            )
            ch = model._extract_hidden_states(chunk) if needs_h else None
            ni, np_, ns = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c * CHUNK_SIZE,
                logits=logits, loss_mask=lm,
                hidden_states=ch, state=state,
                needle_positions=needle_pos,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    tail_ids = all_ids_list[num_prefix * CHUNK_SIZE:]
    return state, ret_ids, ret_pos, num_prefix, tail_ids


def _haste_forward(model, sequence, device, needle_pos, has_retainer):
    seq_len = sequence.shape[1]
    state = model.init_state(1, device=device)
    ret_ids = None
    ret_pos = None
    ret_sc = None

    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    for c in range(num_prefix):
        chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, lm = model.forward_chunk(
            chunk, state, chunk_idx=c,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        if has_retainer:
            needs_h = model.token_retainer.strategy in (
                "learned", "recon_error", "state_dissim", "span_recon",
                "leverage", "passage_anomaly",
            )
            ch = model._extract_hidden_states(chunk) if needs_h else None
            ni, np_, ns = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c * CHUNK_SIZE,
                logits=logits, loss_mask=lm,
                hidden_states=ch, state=state,
                needle_positions=needle_pos,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    last = sequence[:, num_prefix * CHUNK_SIZE:]
    actual_len = last.shape[1]
    logits, _, lm = model.forward_chunk(
        last, state, chunk_idx=num_prefix,
        retained_ids=ret_ids, retained_positions=ret_pos,
    )
    chunk_positions = lm[0].nonzero(as_tuple=True)[0]
    return logits[0, chunk_positions[:actual_len], :]


def _haste_generate(model, prefix_ids, probe_ids, n_tokens, device, needle_pos, has_retainer):
    """Greedy autoregressive generation through HASTE.

    Uses the same prefix split as _haste_forward: trailing prefix tokens
    are included in the generation context (not processed for retention).
    This ensures the encoder sees a normal-length chunk, avoiding
    short-chunk artifacts that corrupt the state.
    """
    # Combine prefix + probe so the split matches _haste_forward
    all_ids = list(prefix_ids) + list(probe_ids)
    state, ret_ids, ret_pos, num_prefix, tail_ids = _haste_prefix_pass(
        model, all_ids, device, needle_pos, has_retainer)

    gen_context = list(tail_ids)
    n_probe_and_prefix_tail = len(gen_context)
    generated = []

    for _ in range(n_tokens):
        ctx_t = torch.tensor(gen_context, dtype=torch.long, device=device).unsqueeze(0)
        logits, _, lm = model.forward_chunk(
            ctx_t, state, chunk_idx=num_prefix,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        chunk_positions = lm[0].nonzero(as_tuple=True)[0]
        last_chunk_pos = chunk_positions[len(gen_context) - 1]
        next_token = logits[0, last_chunk_pos, :].argmax(dim=-1).item()
        generated.append(next_token)
        gen_context.append(next_token)

    return generated


# ============================================================
# Gist evaluation with baselines
# ============================================================

@torch.no_grad()
def evaluate_gist(model, tokenizer, docs, device, rng, include_baselines=False,
                  base_model=None, gist_cache_path=None):
    """Evaluate gist probes with token accuracy AND logprob.

    If gist_cache_path is provided, iterates cached records directly — each
    record contains its own prefix_ids, ensuring probe/prefix alignment.
    Otherwise falls back to regex-based probes on random prefixes.
    """
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    probe_types = ["entity", "setting", "repeated", "topic", "event", "cross_chunk"]
    results_acc = {t: [] for t in probe_types}
    results_lp = {t: [] for t in probe_types}
    trunc_acc = {t: [] for t in probe_types}
    trunc_lp = {t: [] for t in probe_types}
    full_acc = {t: [] for t in probe_types}
    full_lp = {t: [] for t in probe_types}

    cached_probes = None
    if gist_cache_path and os.path.exists(gist_cache_path):
        import json as _json
        cached_probes = []
        with open(gist_cache_path) as f:
            for line in f:
                rec = _json.loads(line)
                if rec.get("passes_filter", False) and "prefix_ids" in rec:
                    cached_probes.append(rec)
        logger.info(f"Loaded {len(cached_probes)} cached teacher probes (with prefix) from {gist_cache_path}")

    if cached_probes:
        eval_set = rng.sample(cached_probes, min(GIST_EXAMPLES, len(cached_probes)))
        for rec in eval_set:
            prefix_ids = rec["prefix_ids"]
            q_ids = rec["question_ids"]
            a_ids = rec["teacher_answer_ids"]
            probe_type = rec["probe_type"]
            if not a_ids:
                continue

            n_chunks = len(prefix_ids) // CHUNK_SIZE
            chunks = torch.tensor(prefix_ids, dtype=torch.long, device=device).reshape(
                1, n_chunks, CHUNK_SIZE)

            state = model.init_state(1, device=device)
            ret_ids = None
            ret_pos = None
            ret_sc = None

            for k in range(n_chunks):
                chunk = chunks[:, k, :]
                logits, state, lm = model.forward_chunk(
                    chunk, state, chunk_idx=k,
                    retained_ids=ret_ids, retained_positions=ret_pos,
                )
                if has_retainer:
                    needs_h = model.token_retainer.strategy in (
                        "learned", "recon_error", "state_dissim", "span_recon",
                        "leverage", "passage_anomaly",
                    )
                    ch = model._extract_hidden_states(chunk) if needs_h else None
                    ni, np_, ns = model.token_retainer.score_and_select(
                        chunk, chunk_start_pos=k * CHUNK_SIZE,
                        logits=logits, loss_mask=lm,
                        hidden_states=ch, state=state,
                    )
                    ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                        ret_ids, ret_pos, ret_sc, ni, np_, ns,
                    )

            acc, lp = _eval_probe_on_state(model, state, ret_ids, ret_pos,
                                           q_ids, a_ids, tokenizer, device)
            if probe_type in results_acc:
                results_acc[probe_type].append(acc)
                results_lp[probe_type].append(lp)

            if include_baselines and base_model is not None:
                t_acc, t_lp = _eval_probe_truncation(
                    base_model, prefix_ids, q_ids, a_ids, tokenizer, device)
                f_acc, f_lp = _eval_probe_full_context(
                    base_model, prefix_ids, q_ids, a_ids, tokenizer, device)
                if probe_type in trunc_acc:
                    trunc_acc[probe_type].append(t_acc)
                    trunc_lp[probe_type].append(t_lp)
                    full_acc[probe_type].append(f_acc)
                    full_lp[probe_type].append(f_lp)
    else:
        # Fallback: regex-based probes on random prefixes
        for trial in range(GIST_EXAMPLES):
            doc_ids = rng.choice(docs)
            total = CHUNK_SIZE * NUM_CHUNKS_GIST
            if len(doc_ids) <= total:
                continue
            start = rng.randint(0, len(doc_ids) - total - 1)
            prefix_ids = doc_ids[start:start + total]

            text = tokenizer.decode(prefix_ids, skip_special_tokens=True)
            raw_probes = generate_gist_probes(text, rng, max_probes=2)
            if not raw_probes:
                continue

            chunks = torch.tensor(prefix_ids, dtype=torch.long, device=device).reshape(
                1, NUM_CHUNKS_GIST, CHUNK_SIZE)

            state = model.init_state(1, device=device)
            ret_ids = None
            ret_pos = None
            ret_sc = None

            for k in range(NUM_CHUNKS_GIST):
                chunk = chunks[:, k, :]
                logits, state, lm = model.forward_chunk(
                    chunk, state, chunk_idx=k,
                    retained_ids=ret_ids, retained_positions=ret_pos,
                )
                if has_retainer:
                    needs_h = model.token_retainer.strategy in (
                        "learned", "recon_error", "state_dissim", "span_recon",
                        "leverage", "passage_anomaly",
                    )
                    ch = model._extract_hidden_states(chunk) if needs_h else None
                    ni, np_, ns = model.token_retainer.score_and_select(
                        chunk, chunk_start_pos=k * CHUNK_SIZE,
                        logits=logits, loss_mask=lm,
                        hidden_states=ch, state=state,
                    )
                    ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                        ret_ids, ret_pos, ret_sc, ni, np_, ns,
                    )

            for probe in raw_probes:
                q_ids = tokenizer.encode(probe.question, add_special_tokens=False)
                a_ids = tokenizer.encode(probe.answer, add_special_tokens=False)
                if not a_ids:
                    continue

                acc, lp = _eval_probe_on_state(model, state, ret_ids, ret_pos,
                                               q_ids, a_ids, tokenizer, device)
                if probe.probe_type in results_acc:
                    results_acc[probe.probe_type].append(acc)
                    results_lp[probe.probe_type].append(lp)

                if include_baselines and base_model is not None:
                    t_acc, t_lp = _eval_probe_truncation(
                        base_model, prefix_ids, q_ids, a_ids, tokenizer, device)
                    f_acc, f_lp = _eval_probe_full_context(
                        base_model, prefix_ids, q_ids, a_ids, tokenizer, device)
                    if probe.probe_type in trunc_acc:
                        trunc_acc[probe.probe_type].append(t_acc)
                        trunc_lp[probe.probe_type].append(t_lp)
                        full_acc[probe.probe_type].append(f_acc)
                        full_lp[probe.probe_type].append(f_lp)

    summary = {
        "token_accuracy": _aggregate_gist(results_acc),
        "logprob": _aggregate_gist(results_lp),
    }
    if include_baselines:
        summary["truncation_accuracy"] = _aggregate_gist(trunc_acc)
        summary["truncation_logprob"] = _aggregate_gist(trunc_lp)
        summary["full_context_accuracy"] = _aggregate_gist(full_acc)
        summary["full_context_logprob"] = _aggregate_gist(full_lp)
    return summary


def _eval_probe_on_state(model, state, ret_ids, ret_pos, q_ids, a_ids, tokenizer, device):
    """Returns (token_accuracy, mean_logprob)."""
    probe_answer = torch.tensor(q_ids + a_ids, dtype=torch.long, device=device).unsqueeze(0)
    n_q = len(q_ids)
    n_a = len(a_ids)

    if probe_answer.shape[1] < CHUNK_SIZE:
        pad_len = CHUNK_SIZE - probe_answer.shape[1]
        probe_answer = torch.cat([
            probe_answer,
            torch.full((1, pad_len), tokenizer.eos_token_id or 0, dtype=torch.long, device=device),
        ], dim=1)

    logits, _, lm = model.forward_chunk(
        probe_answer[:, :CHUNK_SIZE], state, chunk_idx=NUM_CHUNKS_GIST,
        retained_ids=ret_ids, retained_positions=ret_pos,
    )
    chunk_start = lm[0].nonzero(as_tuple=True)[0][0].item()
    ans_start = chunk_start + n_q - 1

    n_correct = 0
    total_lp = 0.0
    n_scored = 0
    for j in range(min(n_a, logits.shape[1] - ans_start - 1)):
        logit_vec = logits[0, ans_start + j, :]
        pred = logit_vec.argmax(dim=-1).item()
        if pred == a_ids[j]:
            n_correct += 1
        log_probs = F.log_softmax(logit_vec.float(), dim=-1)
        total_lp += log_probs[a_ids[j]].item()
        n_scored += 1

    token_acc = n_correct / n_a
    mean_lp = total_lp / max(1, n_scored)
    return token_acc, mean_lp


def _eval_probe_truncation(base_model, prefix_ids, q_ids, a_ids, tokenizer, device):
    """Truncation baseline: last CHUNK_SIZE tokens of prefix + probe.
    Returns (token_accuracy, mean_logprob)."""
    trunc_ids = prefix_ids[-CHUNK_SIZE:] + q_ids + a_ids
    if len(trunc_ids) > 32768:
        trunc_ids = trunc_ids[-32768:]
    input_t = torch.tensor(trunc_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = base_model(input_ids=input_t)
    logits = outputs.logits[0]

    n_a = len(a_ids)
    n_correct = 0
    total_lp = 0.0
    for j in range(n_a):
        logit_vec = logits[-(n_a - j) - 1, :]
        pred = logit_vec.argmax(dim=-1).item()
        if pred == a_ids[j]:
            n_correct += 1
        log_probs = F.log_softmax(logit_vec.float(), dim=-1)
        total_lp += log_probs[a_ids[j]].item()

    return n_correct / n_a, total_lp / max(1, n_a)


def _eval_probe_full_context(base_model, prefix_ids, q_ids, a_ids, tokenizer, device):
    """Full-context baseline: all prefix tokens + probe.
    Returns (token_accuracy, mean_logprob)."""
    full_ids = prefix_ids + q_ids + a_ids
    if len(full_ids) > 32768:
        full_ids = full_ids[-32768:]
    input_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    outputs = base_model(input_ids=input_t)
    logits = outputs.logits[0]

    n_a = len(a_ids)
    n_correct = 0
    total_lp = 0.0
    for j in range(n_a):
        logit_vec = logits[-(n_a - j) - 1, :]
        pred = logit_vec.argmax(dim=-1).item()
        if pred == a_ids[j]:
            n_correct += 1
        log_probs = F.log_softmax(logit_vec.float(), dim=-1)
        total_lp += log_probs[a_ids[j]].item()

    return n_correct / n_a, total_lp / max(1, n_a)


def _aggregate_gist(results):
    summary = {}
    all_scores = []
    for ptype, scores in results.items():
        if scores:
            summary[ptype] = {"mean": round(np.mean(scores), 4), "n": len(scores)}
            all_scores.extend(scores)
    if all_scores:
        summary["overall"] = {
            "mean": round(np.mean(all_scores), 4),
            "ci": list(bootstrap_ci(all_scores)),
            "n": len(all_scores),
        }
    return summary


# ============================================================
# Main
# ============================================================

def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading model and data...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    docs = load_pg19_ids(tokenizer, num_docs=50)
    logger.info(f"Loaded {len(docs)} PG19 documents")

    conditions = [
        {
            "name": "baseline_retention_only",
            "type_embed": False, "gate": False, "load_ckpt": False,
            "dropout": None,
            "desc": "Original HASTE, no type embeddings, no gate",
        },
        {
            "name": "both_lanes",
            "type_embed": True, "gate": True, "load_ckpt": True,
            "dropout": None,
            "desc": "Trained two-lane, both lanes active",
        },
        {
            "name": "fact_only_remove",
            "type_embed": True, "gate": True, "load_ckpt": True,
            "dropout": "fact_only_remove",
            "desc": "Trained two-lane, gist REMOVED from sequence",
        },
        {
            "name": "fact_only_zero",
            "type_embed": True, "gate": True, "load_ckpt": True,
            "dropout": "fact_only",
            "desc": "Trained two-lane, gist zeroed (positions kept)",
        },
        {
            "name": "gist_only_remove",
            "type_embed": True, "gate": True, "load_ckpt": True,
            "dropout": "gist_only_remove",
            "desc": "Trained two-lane, retained tokens REMOVED",
        },
        {
            "name": "untrained_type_embed",
            "type_embed": True, "gate": True, "load_ckpt": False,
            "dropout": None,
            "desc": "Fresh (untrained) type embeddings + gate",
        },
    ]

    all_results = {}

    for cond in conditions:
        name = cond["name"]
        logger.info(f"\n{'='*60}")
        logger.info(f"  {name}: {cond['desc']}")
        logger.info(f"{'='*60}")
        t0 = time.time()

        model = make_model(
            base_model, device, dtype, tokenizer,
            use_type_embeddings=cond["type_embed"],
            use_gist_gate=cond["gate"],
            load_two_lane_ckpt=cond["load_ckpt"],
        )
        model.eval()

        if cond["dropout"]:
            model.set_memory_dropout(cond["dropout"])

        # Same RNG seeds for all conditions
        niah = evaluate_niah(model, tokenizer, device, random.Random(SEED + 42))
        is_first = (name == conditions[0]["name"])
        gist_cache = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                  "data", "teacher_gist_cache_k4.jsonl")
        gist = evaluate_gist(model, tokenizer, docs, device, random.Random(SEED + 43),
                             include_baselines=is_first,
                             base_model=base_model if is_first else None,
                             gist_cache_path=gist_cache if os.path.exists(gist_cache) else None)

        model.set_memory_dropout(None)
        elapsed = time.time() - t0

        all_results[name] = {
            "niah": niah,
            "gist": gist,
            "elapsed_s": round(elapsed, 1),
        }

        em = niah["exact_match"]["overall"]
        gr = niah["greedy_match"]["overall"]
        lp = niah["logprob"]["overall"]
        g_acc = gist.get("token_accuracy", {}).get("overall", {}).get("mean", 0)
        g_lp = gist.get("logprob", {}).get("overall", {}).get("mean", 0)
        logger.info(f"  NIAH exact={em:.3f} greedy={gr:.3f} logprob={lp:.3f}")
        logger.info(f"  Gist acc={g_acc:.3f} logprob={g_lp:.3f}")
        logger.info(f"  Time: {elapsed:.0f}s")

        del model
        torch.cuda.empty_cache()

    # Summary table
    logger.info(f"\n{'='*70}")
    logger.info("SUMMARY")
    logger.info(f"{'='*70}")
    header = f"{'Condition':<28} {'NIAH-EM':>8} {'Greedy':>8} {'NIAH-LP':>8} {'G-Acc':>6} {'G-LP':>7}  {'NIAH CI':>18}"
    logger.info(header)
    logger.info("-" * 85)
    for name, r in all_results.items():
        em = r["niah"]["exact_match"]["overall"]
        gr = r["niah"]["greedy_match"]["overall"]
        lp = r["niah"]["logprob"]["overall"]
        g_acc = r["gist"].get("token_accuracy", {}).get("overall", {}).get("mean", 0)
        g_lp = r["gist"].get("logprob", {}).get("overall", {}).get("mean", 0)
        ci = r["niah"]["exact_match"].get("ci", [0, 0])
        logger.info(f"{name:<28} {em:>8.3f} {gr:>8.3f} {lp:>8.3f} {g_acc:>6.3f} {g_lp:>7.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]")

    out_dir = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(out_dir, "paper_results_two_lane_ablation.json")
    with open(path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to {path}")


if __name__ == "__main__":
    main()
