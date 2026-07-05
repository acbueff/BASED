#!/usr/bin/env python3
"""
Phase G.1: Llama-3.2-1B HASTE cross-backbone smoke test.

End-to-end pipeline:
  1. Train Llama-specific learned token selector on PG19
  2. Train HASTE two-lane (clean dropout) on Llama backbone
  3. Train HASTE two-lane + LoRA r4
  4. Evaluate NIAH across all conditions (paired trials)
  5. Evaluate perplexity on held-out PG19

Decision rule: If Llama reproduces qualitative NIAH ladder
(lora > clean > baseline_retention > truncation), add cross-backbone
mechanism table to paper. If not, report raw-gap result as future work.

Usage:
    python scripts/train_and_eval_llama_haste.py [--skip-selector] [--skip-training] [--niah-trials 10]
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from constants import MODELS_CACHE, PG19_DATASET_ID, SEED
from evaluation.niah_trials import (
    load_pg19_docs,
    generate_niah_trials,
    eval_teacher_forcing,
    build_result_summary,
)
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
LLAMA_MODEL_ID = "meta-llama/Llama-3.2-1B"
DEVICE = "cuda"
DTYPE = torch.bfloat16

CHUNK_SIZE = 2048
NUM_STATE_TOKENS = 64
MAX_RETAINED_TOKENS = 256
REENCODE_LAYERS = 8  # half of Llama-3.2-1B's 16 layers

SELECTOR_EPOCHS = 30
SELECTOR_LR = 1e-3
SELECTOR_POS_WEIGHT = 50.0
SELECTOR_NUM_EXAMPLES = 2000

TWO_LANE_STEPS = 2000
TWO_LANE_LR = 1e-4
TWO_LANE_NUM_CHUNKS = 4
TWO_LANE_BATCH_SIZE = 2
TWO_LANE_GRAD_ACCUM = 8
TWO_LANE_WARMUP = 100

LORA_RANK = 4
LORA_ALPHA = 8

NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Train Llama-specific learned selector
# ════════════════════════════════════════════════════════════════════════════

from training.train_selector import (
    CLEAN_TEMPLATES, NeedleDetectionDataset, extract_all_hidden_states,
)


def train_llama_selector(device=DEVICE):
    """Train a learned token selector on Llama-3.2-1B hidden states."""
    logger.info("=" * 70)
    logger.info("STEP 1: Train Llama-specific learned token selector")
    logger.info("=" * 70)

    torch.manual_seed(SEED)
    random.seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(
        LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("[1/4] Generating training data (PG19 + clean needle templates)...")
    t0 = time.time()
    dataset = NeedleDetectionDataset(
        tokenizer, num_examples=SELECTOR_NUM_EXAMPLES, chunk_size=CHUNK_SIZE,
        needle_prob=0.8, max_needles_per_chunk=3, templates=CLEAN_TEMPLATES,
    )
    n_with = sum(1 for ex in dataset.examples if ex["labels"].sum() > 0)
    n_needle_tok = sum(ex["labels"].sum().item() for ex in dataset.examples)
    logger.info(f"  {len(dataset)} chunks, {n_with} with needles, "
                f"{n_needle_tok:.0f} needle tokens ({n_needle_tok / (len(dataset) * CHUNK_SIZE) * 100:.1f}%)")
    logger.info(f"  Time: {time.time() - t0:.1f}s")

    logger.info("[2/4] Extracting hidden states from frozen Llama decoder...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    extraction_layer = base_model.config.num_hidden_layers  # final layer (16)
    hidden_states, labels = extract_all_hidden_states(
        base_model, dataset, extraction_layer, batch_size=8, device=device,
    )
    hidden_dim = hidden_states.shape[-1]
    logger.info(f"  Hidden states: {hidden_states.shape} (dim={hidden_dim})")
    logger.info(f"  Time: {time.time() - t0:.1f}s")

    del base_model
    torch.cuda.empty_cache()

    logger.info("[3/4] Training selector MLP...")
    t0 = time.time()
    scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256).to(device)

    N = hidden_states.shape[0]
    n_train = int(0.9 * N)
    train_h, train_l = hidden_states[:n_train], labels[:n_train]
    val_h, val_l = hidden_states[n_train:], labels[n_train:]

    optimizer = torch.optim.AdamW(scorer.parameters(), lr=SELECTOR_LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SELECTOR_EPOCHS)
    pw = torch.tensor([SELECTOR_POS_WEIGHT], device=device)

    best_val_f1 = 0.0
    best_state = None
    batch_size = 32

    for epoch in range(SELECTOR_EPOCHS):
        scorer.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            h = train_h[idx].to(device)
            l = train_l[idx].to(device)
            scores = scorer(h)
            loss = F.binary_cross_entropy_with_logits(scores, l, pos_weight=pw)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        scorer.eval()
        with torch.no_grad():
            val_scores = []
            for start in range(0, len(val_h), batch_size):
                h = val_h[start:start + batch_size].to(device)
                s = scorer(h)
                val_scores.append(s.cpu())
            val_scores = torch.cat(val_scores, dim=0)

            preds = (val_scores > 0).float()
            tp = ((preds == 1) & (val_l == 1)).sum().item()
            fp = ((preds == 1) & (val_l == 0)).sum().item()
            fn = ((preds == 0) & (val_l == 1)).sum().item()
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

            k = 128
            topk_recall_sum = 0.0
            topk_count = 0
            for i in range(len(val_scores)):
                if val_l[i].sum() > 0:
                    _, topk_idx = val_scores[i].topk(min(k, val_scores.shape[1]))
                    captured = val_l[i][topk_idx].sum().item()
                    total = val_l[i].sum().item()
                    topk_recall_sum += captured / max(total, 1)
                    topk_count += 1
            topk_recall = topk_recall_sum / max(topk_count, 1)

        avg_loss = epoch_loss / max(n_batches, 1)
        logger.info(f"  Epoch {epoch+1:3d}/{SELECTOR_EPOCHS}: loss={avg_loss:.4f} "
                    f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
                    f"top-{k}_recall={topk_recall:.3f}")

        if f1 > best_val_f1:
            best_val_f1 = f1
            best_state = {k_: v.cpu().clone() for k_, v in scorer.state_dict().items()}

    if best_state is not None:
        scorer.load_state_dict(best_state)

    save_path = CKPT_DIR / "llama_learned_token_scorer.pt"
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(scorer.state_dict(), save_path)
    logger.info(f"  Best val F1: {best_val_f1:.3f}")
    logger.info(f"  Saved to {save_path}")
    logger.info(f"  Time: {time.time() - t0:.1f}s")

    return scorer, best_val_f1, hidden_dim


# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Train HASTE two-lane on Llama
# ════════════════════════════════════════════════════════════════════════════

def _cosine_lr(step, warmup, total):
    if step < warmup:
        return float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


DROPOUT_SCHEDULE = {
    "both": 0.40,
    "gist_only_remove": 0.25,
    "fact_only_remove": 0.25,
    "neither": 0.10,
}


def build_haste_llama(base_model, tokenizer, scorer, lora_rank=0,
                      enable_two_lane=True, device=DEVICE, dtype=DTYPE):
    """Build HASTE model on Llama backbone."""
    model_to_wrap = base_model
    if lora_rank > 0:
        lora_config = LoraConfig(
            r=lora_rank, lora_alpha=lora_rank * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        )
        model_to_wrap = get_peft_model(base_model, lora_config)

    haste = HASTEModel(
        base_model=model_to_wrap,
        encoder_type="mean_pool", accumulator_type="neural_memory",
        injector_type="prepend_hybrid", position_scheme="inherited_rope",
        num_state_tokens=NUM_STATE_TOKENS, chunk_size=CHUNK_SIZE,
        extraction_layer="final",
    ).to(device=device, dtype=dtype)

    hidden_dim = base_model.config.hidden_size
    retainer = TokenRetainer(max_retained=MAX_RETAINED_TOKENS, strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer.to(device=device, dtype=dtype).eval()
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = REENCODE_LAYERS

    if enable_two_lane:
        haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    return haste


def train_two_lane_llama(haste, tokenizer, total_steps=TWO_LANE_STEPS,
                         device=DEVICE):
    """Train HASTE two-lane on Llama backbone using PG19."""
    from training.data_loader import ChunkedDocumentDataset
    from training.losses import HasteLossComputer
    from training.gist_probes import TwoLaneProbeDataset
    from training.two_lane_trainer import TwoLaneTrainer

    hidden_dim = haste.hidden_dim

    logger.info("  Loading PG19 training data...")
    docs = []
    ds = load_dataset(PG19_DATASET_ID, split="validation", streaming=True)
    for item in ds:
        ids = tokenizer.encode(item["text"], add_special_tokens=False)
        if len(ids) >= CHUNK_SIZE * (TWO_LANE_NUM_CHUNKS + 1):
            docs.append(ids)
        if len(docs) >= 100:
            break
    logger.info(f"  Loaded {len(docs)} PG19 documents")

    probe_dataset = TwoLaneProbeDataset(
        tokenized_docs=docs, tokenizer=tokenizer,
        chunk_size=CHUNK_SIZE, num_chunks=TWO_LANE_NUM_CHUNKS,
        gist_ratio=0.5, seed=SEED,
    )
    logger.info(f"  Probe dataset: {len(probe_dataset)} windows")

    def collate_probes(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        return {
            "input_ids": input_ids,
            "probe_type": [b["probe_type"] for b in batch],
            "probe_ids": [b["probe_ids"] for b in batch],
            "answer_ids": [b["answer_ids"] for b in batch],
        }

    probe_loader = DataLoader(
        probe_dataset, batch_size=TWO_LANE_BATCH_SIZE, shuffle=True,
        collate_fn=collate_probes, drop_last=True,
    )

    ntp_dataset = ChunkedDocumentDataset(
        tokenized_docs=docs, chunk_size=CHUNK_SIZE,
        num_chunks=TWO_LANE_NUM_CHUNKS,
        eos_token_id=tokenizer.eos_token_id or 0,
    )
    ntp_loader = DataLoader(ntp_dataset, batch_size=TWO_LANE_BATCH_SIZE,
                            shuffle=True, drop_last=True)

    loss_computer = HasteLossComputer(
        hidden_dim=hidden_dim, alpha=0.0, beta=0.0, gamma=0.0, zeta=0.0,
        num_state_tokens=NUM_STATE_TOKENS, chunk_size=CHUNK_SIZE,
    ).to(device=device, dtype=DTYPE)

    trainer = TwoLaneTrainer(
        model=haste, probe_dataloader=probe_loader,
        ntp_dataloader=ntp_loader, loss_computer=loss_computer,
        lr=TWO_LANE_LR, weight_decay=0.01,
        warmup_steps=TWO_LANE_WARMUP, max_grad_norm=1.0,
        w_gist=0.5, w_fact=0.4, w_ntp=0.1,
        dropout_schedule=DROPOUT_SCHEDULE, device=device,
    )

    logger.info(f"  Starting two-lane training ({total_steps} steps)...")
    metrics = trainer.train(num_steps=total_steps)
    return metrics


# ════════════════════════════════════════════════════════════════════════════
# STEP 3: NIAH evaluation (paired, all conditions)
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_haste_niah(haste, trial, tokenizer, device):
    """Evaluate HASTE on a single NIAH trial via chunked processing."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    probe_ids = trial["probe_ids"]

    prefix_len = len(full_ids) - len(probe_ids) - len(answer_ids)
    prefix_ids = full_ids[:prefix_len]
    suffix_ids = full_ids[prefix_len:]

    B = 1
    state = haste.init_state(B, device=device)
    retained_ids = None
    retained_positions = None
    retained_scores = None
    has_retainer = hasattr(haste, 'token_retainer') and haste.token_retainer is not None
    C = haste.chunk_size

    chunks = [prefix_ids[i:i+C] for i in range(0, len(prefix_ids), C)]
    for ci, chunk in enumerate(chunks):
        if len(chunk) < C:
            eos_id = tokenizer.eos_token_id or 0
            chunk = chunk + [eos_id] * (C - len(chunk))
        chunk_t = torch.tensor([chunk], device=device)

        needs_hidden = (
            has_retainer and haste.token_retainer.strategy in
            ("learned", "recon_error", "state_dissim", "span_recon",
             "leverage", "passage_anomaly")
        )
        fwd_out = haste.forward_chunk(
            input_ids=chunk_t, prev_state=state, chunk_idx=ci,
            return_chunk_hidden=needs_hidden,
            retained_ids=retained_ids, retained_positions=retained_positions,
        )
        if needs_hidden:
            logits, state, loss_mask, chunk_hidden = fwd_out
        else:
            logits, state, loss_mask = fwd_out
            chunk_hidden = None

        if has_retainer:
            retainer = haste.token_retainer
            new_ids, new_pos, new_sc = retainer.score_and_select(
                chunk_t, chunk_start_pos=ci * C,
                logits=logits, loss_mask=loss_mask,
                hidden_states=chunk_hidden, state=state,
            )
            retained_ids, retained_positions, retained_scores = retainer.merge_buffer(
                retained_ids, retained_positions, retained_scores,
                new_ids, new_pos, new_sc,
            )

    # Final chunk: suffix (probe + answer)
    if len(suffix_ids) < C:
        eos_id = tokenizer.eos_token_id or 0
        suffix_padded = suffix_ids + [eos_id] * (C - len(suffix_ids))
    else:
        suffix_padded = suffix_ids[:C]
    suffix_t = torch.tensor([suffix_padded], device=device)

    fwd_out = haste.forward_chunk(
        input_ids=suffix_t, prev_state=state, chunk_idx=len(chunks),
        retained_ids=retained_ids, retained_positions=retained_positions,
    )
    logits_out, _, _ = fwd_out[:3]

    chunk_positions = logits_out.shape[1] - C
    n_ans = len(answer_ids)
    ans_offset = len(probe_ids)
    n_correct = 0
    for j in range(n_ans):
        logit_pos = chunk_positions + ans_offset + j - 1
        if logit_pos < logits_out.shape[1]:
            pred = logits_out[0, logit_pos].argmax().item()
            if pred == answer_ids[j]:
                n_correct += 1
    return int(n_correct == n_ans)


def eval_ppl(model, tokenizer, docs, num_seqs=50, seq_len=8192, device=DEVICE):
    """Evaluate NTP perplexity on held-out PG19 sequences."""
    rng = np.random.default_rng(SEED)
    losses = []
    for i in range(min(num_seqs, len(docs))):
        doc = docs[i]
        if len(doc) < seq_len:
            continue
        start = rng.integers(0, len(doc) - seq_len)
        ids = doc[start:start + seq_len]
        input_ids = torch.tensor([ids], device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, labels=input_ids)
        losses.append(out.loss.item())
    return float(np.mean(losses)) if losses else float('nan')


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-selector", action="store_true",
                        help="Skip selector training (use existing checkpoint)")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip HASTE training (use existing checkpoints)")
    parser.add_argument("--niah-trials", type=int, default=10,
                        help="Trials per (context_length, depth) cell")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    total_t0 = time.time()

    # ── Step 1: Selector ──
    scorer_path = CKPT_DIR / "llama_learned_token_scorer.pt"

    if args.skip_selector and scorer_path.exists():
        logger.info("Loading existing Llama selector from checkpoint...")
        hidden_dim = 2048  # Llama-3.2-1B
        scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256)
        scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
        scorer = scorer.to(DEVICE, DTYPE).eval()
        selector_f1 = None
    else:
        scorer, selector_f1, hidden_dim = train_llama_selector()
        scorer = scorer.to(DEVICE, DTYPE).eval()

    # ── Step 2: Train HASTE (clean dropout) ──
    clean_ckpt_path = CKPT_DIR / "llama_two_lane_clean_dropout.pt"
    lora_ckpt_path = CKPT_DIR / "llama_two_lane_lora_r4.pt"

    if not args.skip_training:
        logger.info("=" * 70)
        logger.info("STEP 2a: Train HASTE two-lane (clean dropout) on Llama")
        logger.info("=" * 70)

        base_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()
        tokenizer = AutoTokenizer.from_pretrained(
            LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        haste_clean = build_haste_llama(base_model, tokenizer, scorer, lora_rank=0)
        logger.info(f"  Trainable params: {haste_clean.trainable_param_count():,}")

        clean_metrics = train_two_lane_llama(haste_clean, tokenizer, total_steps=TWO_LANE_STEPS)
        logger.info(f"  Clean training done. Final loss: {clean_metrics.get('final_loss', 'N/A')}")

        trainable_state = {k: v.cpu() for k, v in haste_clean.state_dict().items()
                          if any(k.startswith(p) for p in
                                 ["encoder.", "accumulator.", "type_embeddings.",
                                  "gist_gate.", "injector."])}
        torch.save(trainable_state, clean_ckpt_path)
        logger.info(f"  Saved clean checkpoint: {clean_ckpt_path} ({len(trainable_state)} keys)")

        del haste_clean, base_model
        torch.cuda.empty_cache()

        # ── Step 2b: Train with LoRA r4 ──
        logger.info("=" * 70)
        logger.info("STEP 2b: Train HASTE two-lane + LoRA r4 on Llama")
        logger.info("=" * 70)

        base_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()

        haste_lora = build_haste_llama(base_model, tokenizer, scorer, lora_rank=LORA_RANK)
        logger.info(f"  Trainable params: {haste_lora.trainable_param_count():,}")

        lora_metrics = train_two_lane_llama(haste_lora, tokenizer, total_steps=TWO_LANE_STEPS)
        logger.info(f"  LoRA training done. Final loss: {lora_metrics.get('final_loss', 'N/A')}")

        lora_state = {k: v.cpu() for k, v in haste_lora.state_dict().items()
                      if any(k.startswith(p) for p in
                             ["encoder.", "accumulator.", "type_embeddings.",
                              "gist_gate.", "injector.", "base_model."])}
        torch.save(lora_state, lora_ckpt_path)
        logger.info(f"  Saved LoRA checkpoint: {lora_ckpt_path} ({len(lora_state)} keys)")

        del haste_lora, base_model
        torch.cuda.empty_cache()

    # ── Step 3: Paired NIAH evaluation ──
    logger.info("=" * 70)
    logger.info("STEP 3: Paired NIAH evaluation (all conditions)")
    logger.info("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("  Loading PG19 docs...")
    docs = load_pg19_docs(tokenizer, num_docs=50)
    logger.info(f"  Loaded {len(docs)} documents")

    n_total = len(NIAH_CONTEXT_LENGTHS) * len(NIAH_DEPTHS) * args.niah_trials
    logger.info(f"  Generating {n_total} NIAH trials...")
    trials = generate_niah_trials(
        docs, tokenizer, seed=args.seed, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )

    all_results = {}

    # ── Condition 1: Full context (vanilla Llama) ──
    logger.info("  [1/5] Full context...")
    base_model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE,
        attn_implementation="sdpa", trust_remote_code=True,
    ).to(DEVICE)
    base_model.eval()

    t0 = time.time()
    full_scores = [eval_teacher_forcing(base_model, t, DEVICE) for t in trials]
    logger.info(f"    EM: {np.mean(full_scores):.3f} ({time.time() - t0:.1f}s)")
    all_results["full_context"] = build_result_summary(trials, full_scores, NIAH_CONTEXT_LENGTHS)

    # PPL on full context
    ppl_full = eval_ppl(base_model, tokenizer, docs, num_seqs=50, seq_len=8192)
    all_results["ppl_full_context"] = ppl_full
    logger.info(f"    PPL loss: {ppl_full:.4f}")

    # ── Condition 2: Truncation ──
    logger.info("  [2/5] Truncation (last 2048)...")
    t0 = time.time()
    trunc_scores = []
    for trial in trials:
        trunc_trial = dict(trial)
        if len(trunc_trial["full_ids"]) > CHUNK_SIZE:
            trunc_trial["full_ids"] = trunc_trial["full_ids"][-CHUNK_SIZE:]
        em = eval_teacher_forcing(base_model, trunc_trial, DEVICE)
        trunc_scores.append(em)
    logger.info(f"    EM: {np.mean(trunc_scores):.3f} ({time.time() - t0:.1f}s)")
    all_results["truncation"] = build_result_summary(trials, trunc_scores, NIAH_CONTEXT_LENGTHS)

    # PPL on truncation
    ppl_trunc_losses = []
    for i in range(min(50, len(docs))):
        doc = docs[i]
        if len(doc) < 8192:
            continue
        ids = doc[:8192][-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        with torch.no_grad():
            out = base_model(input_ids=input_ids, labels=input_ids)
        ppl_trunc_losses.append(out.loss.item())
    ppl_trunc = float(np.mean(ppl_trunc_losses)) if ppl_trunc_losses else float('nan')
    all_results["ppl_truncation"] = ppl_trunc
    logger.info(f"    PPL loss: {ppl_trunc:.4f}")

    del base_model
    torch.cuda.empty_cache()

    # ── Condition 3: Baseline retention (selector + re-encoding, no gist training) ──
    logger.info("  [3/5] Baseline retention (selector + re-encoding, no HASTE training)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE,
        attn_implementation="sdpa", trust_remote_code=True,
    ).to(DEVICE)
    base_model.eval()

    haste_baseline = build_haste_llama(base_model, tokenizer, scorer,
                                       lora_rank=0, enable_two_lane=True)
    haste_baseline.eval()

    t0 = time.time()
    baseline_scores = [eval_haste_niah(haste_baseline, t, tokenizer, DEVICE) for t in trials]
    logger.info(f"    EM: {np.mean(baseline_scores):.3f} ({time.time() - t0:.1f}s)")
    all_results["baseline_retention"] = build_result_summary(trials, baseline_scores, NIAH_CONTEXT_LENGTHS)

    del haste_baseline, base_model
    torch.cuda.empty_cache()

    # ── Condition 4: Clean dropout (trained HASTE, no LoRA) ──
    if clean_ckpt_path.exists():
        logger.info("  [4/5] Clean dropout (trained HASTE)...")
        base_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE,
            attn_implementation="sdpa", trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()

        haste_clean = build_haste_llama(base_model, tokenizer, scorer,
                                        lora_rank=0, enable_two_lane=True)
        state_dict = torch.load(clean_ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste_clean.load_state_dict(state_dict, strict=False)
        logger.info(f"    Loaded clean ckpt: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")
        haste_clean.eval()

        t0 = time.time()
        clean_scores = [eval_haste_niah(haste_clean, t, tokenizer, DEVICE) for t in trials]
        logger.info(f"    EM: {np.mean(clean_scores):.3f} ({time.time() - t0:.1f}s)")
        all_results["clean_both"] = build_result_summary(trials, clean_scores, NIAH_CONTEXT_LENGTHS)

        del haste_clean, base_model
        torch.cuda.empty_cache()
    else:
        logger.warning("  [4/5] Skipped — no clean checkpoint found")

    # ── Condition 5: LoRA r4 ──
    if lora_ckpt_path.exists():
        logger.info("  [5/5] LoRA r4 (trained HASTE + decoder LoRA)...")
        base_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID, cache_dir=MODELS_CACHE, dtype=DTYPE,
            attn_implementation="sdpa", trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()

        haste_lora = build_haste_llama(base_model, tokenizer, scorer,
                                       lora_rank=LORA_RANK, enable_two_lane=True)
        state_dict = torch.load(lora_ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste_lora.load_state_dict(state_dict, strict=False)
        logger.info(f"    Loaded LoRA ckpt: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")
        haste_lora.eval()

        t0 = time.time()
        lora_scores = [eval_haste_niah(haste_lora, t, tokenizer, DEVICE) for t in trials]
        logger.info(f"    EM: {np.mean(lora_scores):.3f} ({time.time() - t0:.1f}s)")
        all_results["lora_both"] = build_result_summary(trials, lora_scores, NIAH_CONTEXT_LENGTHS)

        del haste_lora, base_model
        torch.cuda.empty_cache()
    else:
        logger.warning("  [5/5] Skipped — no LoRA checkpoint found")

    # ── Summary ──
    logger.info("\n" + "=" * 80)
    logger.info("LLAMA-3.2-1B HASTE CROSS-BACKBONE RESULTS")
    logger.info("=" * 80)
    logger.info(f"{'Condition':<25} {'EM':>8} {'4K':>8} {'8K':>8} {'16K':>8} {'95% CI':>18}")
    logger.info("-" * 80)
    for cond in ["full_context", "truncation", "baseline_retention", "clean_both", "lora_both"]:
        if cond in all_results and isinstance(all_results[cond], dict):
            r = all_results[cond]
            ci = r.get("ci_95", [0, 0])
            logger.info(f"{cond:<25} {r['overall']:>8.3f} {r.get('niah_4k', 0):>8.3f} "
                        f"{r.get('niah_8k', 0):>8.3f} {r.get('niah_16k', 0):>8.3f} "
                        f"[{ci[0]:.3f}, {ci[1]:.3f}]")

    if "ppl_full_context" in all_results:
        logger.info(f"\nPPL: full={all_results['ppl_full_context']:.4f} "
                    f"trunc={all_results['ppl_truncation']:.4f}")

    # Qualitative ladder check
    ladder_conds = ["truncation", "baseline_retention", "clean_both", "lora_both"]
    ladder_vals = [all_results[c]["overall"] for c in ladder_conds if c in all_results and isinstance(all_results[c], dict)]
    if len(ladder_vals) == 4:
        monotone = all(ladder_vals[i] <= ladder_vals[i+1] for i in range(len(ladder_vals) - 1))
        logger.info(f"\nQualitative ladder check (trunc < baseline < clean < lora): "
                    f"{'PASS' if monotone else 'FAIL'}")
        logger.info(f"  Values: {' < '.join(f'{v:.3f}' for v in ladder_vals)}")

    # ── Save results ──
    all_results["_meta"] = {
        "model": LLAMA_MODEL_ID,
        "niah_trials_per_cell": args.niah_trials,
        "n_total_trials": n_total,
        "seed": args.seed,
        "context_lengths": NIAH_CONTEXT_LENGTHS,
        "depths": NIAH_DEPTHS,
        "chunk_size": CHUNK_SIZE,
        "num_state_tokens": NUM_STATE_TOKENS,
        "max_retained_tokens": MAX_RETAINED_TOKENS,
        "reencode_layers": REENCODE_LAYERS,
        "two_lane_steps": TWO_LANE_STEPS,
        "lora_rank": LORA_RANK,
        "selector_f1": selector_f1,
        "total_time_s": time.time() - total_t0,
    }

    out_path = ROOT / "paper_results_llama_haste_smoke.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")
    logger.info(f"Total time: {(time.time() - total_t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
