#!/usr/bin/env python3
"""
Phase G.2: Scale check — HASTE on 7B-class models.

Runs the full HASTE pipeline (selector training, clean two-lane, LoRA r4,
paired NIAH + PPL evaluation) on one or more 7B-class backbones.

Usage:
    # Run both models sequentially:
    python scripts/train_and_eval_scale_haste.py

    # Run only one:
    python scripts/train_and_eval_scale_haste.py --models qwen2.5-7b
    python scripts/train_and_eval_scale_haste.py --models llama-3.1-8b

    # Skip training (eval only with existing checkpoints):
    python scripts/train_and_eval_scale_haste.py --skip-training

    # Skip selector training:
    python scripts/train_and_eval_scale_haste.py --skip-selector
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
    load_pg19_docs as load_pg19_eval_docs,
    generate_niah_trials as generate_niah_trials_shared,
    eval_teacher_forcing as eval_teacher_forcing_shared,
    build_result_summary,
)
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from training.train_selector import (
    CLEAN_TEMPLATES, NeedleDetectionDataset, extract_all_hidden_states,
)
from training.gist_probes import TwoLaneProbeDataset
from training.data_loader import ChunkedDocumentDataset
from training.losses import HasteLossComputer
from training.two_lane_trainer import TwoLaneTrainer, DROPOUT_SCHEDULE_CLEAN

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
DEVICE = "cuda"
DTYPE = torch.bfloat16

MODEL_CONFIGS = {
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B",
        "hidden_size": 3584,
        "num_layers": 28,
        "reencode_layers": 14,
        "chunk_size": 2048,
        "num_state_tokens": 64,
        "max_retained_tokens": 256,
        "train_batch_size": 1,
        "train_grad_accum": 8,
        "train_steps": 2000,
        "train_lr": 1e-4,
        "lora_rank": 4,
        "selector_batch_size": 4,
    },
    "llama-3.1-8b": {
        "model_id": "meta-llama/Llama-3.1-8B",
        "hidden_size": 4096,
        "num_layers": 32,
        "reencode_layers": 16,
        "chunk_size": 2048,
        "num_state_tokens": 64,
        "max_retained_tokens": 256,
        "train_batch_size": 1,
        "train_grad_accum": 8,
        "train_steps": 2000,
        "train_lr": 1e-4,
        "lora_rank": 4,
        "selector_batch_size": 2,
        "selector_num_examples": 1000,
    },
}

NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
NEEDLE_TEMPLATE = "The special code is {code}."
PROBE_TEXT = "The special code is "

DROPOUT_SCHEDULE = {
    "both": 0.40,
    "gist_only_remove": 0.25,
    "fact_only_remove": 0.25,
    "neither": 0.10,
}


# ── Shared utilities ─────────────────────────────────────────────────────────

def load_pg19_docs_for_training(tokenizer, num_docs=50, min_len=50000):
    """Load PG19 docs for training (uses test split for backward compat with eval docs)."""
    return load_pg19_eval_docs(tokenizer, num_docs=num_docs, min_token_len=min_len)


# ── Step 1: Selector training ────────────────────────────────────────────────

def train_selector(cfg, model_key):
    logger.info("=" * 70)
    logger.info(f"SELECTOR TRAINING: {model_key} ({cfg['model_id']})")
    logger.info("=" * 70)

    torch.manual_seed(SEED)
    random.seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"], cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("[1/3] Generating training data...")
    t0 = time.time()
    num_sel_examples = cfg.get("selector_num_examples", 2000)
    dataset = NeedleDetectionDataset(
        tokenizer, num_examples=num_sel_examples, chunk_size=cfg["chunk_size"],
        needle_prob=0.8, max_needles_per_chunk=3, templates=CLEAN_TEMPLATES,
    )
    logger.info(f"  {len(dataset)} chunks, time: {time.time() - t0:.1f}s")

    logger.info("[2/3] Extracting hidden states...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
    ).to(DEVICE)
    base_model.eval()

    extraction_layer = base_model.config.num_hidden_layers
    hidden_states, labels = extract_all_hidden_states(
        base_model, dataset, extraction_layer,
        batch_size=cfg["selector_batch_size"], device=DEVICE,
    )
    hidden_dim = hidden_states.shape[-1]
    logger.info(f"  Shape: {hidden_states.shape}, dim={hidden_dim}, time: {time.time() - t0:.1f}s")

    del base_model
    torch.cuda.empty_cache()

    logger.info("[3/3] Training selector MLP (30 epochs)...")
    t0 = time.time()
    scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256).to(DEVICE)

    N = hidden_states.shape[0]
    n_train = int(0.9 * N)
    train_h, train_l = hidden_states[:n_train], labels[:n_train]
    val_h, val_l = hidden_states[n_train:], labels[n_train:]

    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    pw = torch.tensor([50.0], device=DEVICE)

    best_val_f1 = 0.0
    best_state = None
    batch_size = 32

    for epoch in range(30):
        scorer.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            h = train_h[idx].to(DEVICE)
            l = train_l[idx].to(DEVICE)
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
            val_scores = torch.cat([
                scorer(val_h[s:s+batch_size].to(DEVICE)).cpu()
                for s in range(0, len(val_h), batch_size)
            ], dim=0)
            preds = (val_scores > 0).float()
            tp = ((preds == 1) & (val_l == 1)).sum().item()
            fp = ((preds == 1) & (val_l == 0)).sum().item()
            fn = ((preds == 0) & (val_l == 1)).sum().item()
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        if epoch % 10 == 9 or epoch == 0:
            logger.info(f"  Epoch {epoch+1:3d}/30: loss={epoch_loss/max(n_batches,1):.4f} "
                        f"P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

        if f1 > best_val_f1:
            best_val_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in scorer.state_dict().items()}

    if best_state is not None:
        scorer.load_state_dict(best_state)

    save_path = CKPT_DIR / f"{model_key}_learned_token_scorer.pt"
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(scorer.state_dict(), save_path)
    logger.info(f"  Best val F1: {best_val_f1:.3f}, saved to {save_path}")
    logger.info(f"  Time: {time.time() - t0:.1f}s")

    del hidden_states, labels, train_h, train_l, val_h, val_l
    torch.cuda.empty_cache()

    return scorer, best_val_f1, hidden_dim


# ── Step 2: Build + train HASTE ──────────────────────────────────────────────

def build_haste(base_model, tokenizer, scorer, cfg, lora_rank=0):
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
        num_state_tokens=cfg["num_state_tokens"], chunk_size=cfg["chunk_size"],
        extraction_layer="final",
    ).to(device=DEVICE, dtype=DTYPE)

    retainer = TokenRetainer(max_retained=cfg["max_retained_tokens"], strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer.to(device=DEVICE, dtype=DTYPE).eval()
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = cfg["reencode_layers"]

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)
    return haste


def train_haste(haste, tokenizer, cfg, model_key, phase_name="clean"):
    num_chunks = 4
    logger.info(f"  Loading PG19 data for {model_key} {phase_name}...")
    docs = []
    ds = load_dataset(PG19_DATASET_ID, split="validation", streaming=True)
    for item in ds:
        ids = tokenizer.encode(item["text"], add_special_tokens=False)
        if len(ids) >= cfg["chunk_size"] * (num_chunks + 1):
            docs.append(ids)
        if len(docs) >= 100:
            break
    logger.info(f"  {len(docs)} documents loaded")

    probe_dataset = TwoLaneProbeDataset(
        tokenized_docs=docs, tokenizer=tokenizer,
        chunk_size=cfg["chunk_size"], num_chunks=num_chunks,
        gist_ratio=0.5, seed=SEED,
    )

    def collate_probes(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        return {
            "input_ids": input_ids,
            "probe_type": [b["probe_type"] for b in batch],
            "probe_ids": [b["probe_ids"] for b in batch],
            "answer_ids": [b["answer_ids"] for b in batch],
        }

    probe_loader = DataLoader(
        probe_dataset, batch_size=cfg["train_batch_size"], shuffle=True,
        collate_fn=collate_probes, drop_last=True,
    )

    ntp_dataset = ChunkedDocumentDataset(
        tokenized_docs=docs, chunk_size=cfg["chunk_size"],
        num_chunks=num_chunks, eos_token_id=tokenizer.eos_token_id or 0,
    )
    ntp_loader = DataLoader(ntp_dataset, batch_size=cfg["train_batch_size"],
                            shuffle=True, drop_last=True)

    loss_computer = HasteLossComputer(
        hidden_dim=haste.hidden_dim, alpha=0.0, beta=0.0, gamma=0.0, zeta=0.0,
        num_state_tokens=cfg["num_state_tokens"], chunk_size=cfg["chunk_size"],
    ).to(device=DEVICE, dtype=DTYPE)

    trainer = TwoLaneTrainer(
        model=haste, probe_dataloader=probe_loader,
        ntp_dataloader=ntp_loader, loss_computer=loss_computer,
        lr=cfg["train_lr"], weight_decay=0.01,
        warmup_steps=100, max_grad_norm=1.0,
        w_gist=0.5, w_fact=0.4, w_ntp=0.1,
        dropout_schedule=DROPOUT_SCHEDULE, device=DEVICE,
    )

    logger.info(f"  Training {cfg['train_steps']} steps ({phase_name})...")
    metrics = trainer.train(num_steps=cfg["train_steps"])
    return metrics


# ── Step 3: NIAH evaluation ──────────────────────────────────────────────────


@torch.no_grad()
def eval_haste_niah(haste, trial, tokenizer, device):
    full_ids = trial["full_ids"]
    probe_ids = trial["probe_ids"]
    answer_ids = trial["answer_ids"]
    prefix_len = len(full_ids) - len(probe_ids) - len(answer_ids)
    prefix_ids = full_ids[:prefix_len]
    suffix_ids = full_ids[prefix_len:]

    state = haste.init_state(1, device=device)
    retained_ids = None
    retained_positions = None
    retained_scores = None
    has_retainer = hasattr(haste, 'token_retainer') and haste.token_retainer is not None
    C = haste.chunk_size

    chunks = [prefix_ids[i:i+C] for i in range(0, len(prefix_ids), C)]
    for ci, chunk in enumerate(chunks):
        if len(chunk) < C:
            chunk = chunk + [tokenizer.eos_token_id or 0] * (C - len(chunk))
        chunk_t = torch.tensor([chunk], device=device)
        needs_hidden = has_retainer and haste.token_retainer.strategy == "learned"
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

    if len(suffix_ids) < C:
        suffix_padded = suffix_ids + [tokenizer.eos_token_id or 0] * (C - len(suffix_ids))
    else:
        suffix_padded = suffix_ids[:C]
    suffix_t = torch.tensor([suffix_padded], device=device)

    fwd_out = haste.forward_chunk(
        input_ids=suffix_t, prev_state=state, chunk_idx=len(chunks),
        retained_ids=retained_ids, retained_positions=retained_positions,
    )
    logits_out = fwd_out[0]
    chunk_positions = logits_out.shape[1] - C
    n_ans = len(answer_ids)
    ans_offset = len(probe_ids)
    n_correct = 0
    for j in range(n_ans):
        logit_pos = chunk_positions + ans_offset + j - 1
        if logit_pos < logits_out.shape[1]:
            if logits_out[0, logit_pos].argmax().item() == answer_ids[j]:
                n_correct += 1
    return int(n_correct == n_ans)


def eval_ppl(model, docs, num_seqs=50, seq_len=8192, device=DEVICE):
    rng = np.random.default_rng(SEED)
    losses = []
    for i in range(min(num_seqs, len(docs))):
        if len(docs[i]) < seq_len:
            continue
        start = rng.integers(0, len(docs[i]) - seq_len)
        ids = docs[i][start:start + seq_len]
        input_ids = torch.tensor([ids], device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, labels=input_ids)
        losses.append(out.loss.item())
    return float(np.mean(losses)) if losses else float('nan')


# ── Full pipeline for one model ──────────────────────────────────────────────

def run_model(model_key, cfg, args):
    model_t0 = time.time()
    logger.info("\n" + "=" * 80)
    logger.info(f"SCALE CHECK: {model_key} ({cfg['model_id']})")
    logger.info("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"], cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Selector ──
    scorer_path = CKPT_DIR / f"{model_key}_learned_token_scorer.pt"
    if args.skip_selector and scorer_path.exists():
        logger.info(f"Loading existing selector from {scorer_path}")
        scorer = LearnedTokenScorer(hidden_dim=cfg["hidden_size"], bottleneck=256)
        scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
        scorer = scorer.to(DEVICE, DTYPE).eval()
        selector_f1 = None
    else:
        scorer, selector_f1, _ = train_selector(cfg, model_key)
        scorer = scorer.to(DEVICE, DTYPE).eval()

    # ── Train clean ──
    clean_ckpt = CKPT_DIR / f"{model_key}_two_lane_clean_dropout.pt"
    lora_ckpt = CKPT_DIR / f"{model_key}_two_lane_lora_r4.pt"

    if not args.skip_training:
        logger.info(f"\n{'='*70}")
        logger.info(f"TRAIN CLEAN: {model_key}")
        logger.info(f"{'='*70}")
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()

        haste_clean = build_haste(base_model, tokenizer, scorer, cfg, lora_rank=0)
        logger.info(f"  Trainable params: {haste_clean.trainable_param_count():,}")
        clean_metrics = train_haste(haste_clean, tokenizer, cfg, model_key, "clean")

        trainable_state = {k: v.cpu() for k, v in haste_clean.state_dict().items()
                          if any(k.startswith(p) for p in
                                 ["encoder.", "accumulator.", "type_embeddings.",
                                  "gist_gate.", "injector."])}
        CKPT_DIR.mkdir(exist_ok=True)
        torch.save(trainable_state, clean_ckpt)
        logger.info(f"  Saved clean checkpoint: {clean_ckpt} ({len(trainable_state)} keys)")

        del haste_clean, base_model
        torch.cuda.empty_cache()

        # ── Train LoRA ──
        logger.info(f"\n{'='*70}")
        logger.info(f"TRAIN LORA r4: {model_key}")
        logger.info(f"{'='*70}")
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE, trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()

        haste_lora = build_haste(base_model, tokenizer, scorer, cfg, lora_rank=cfg["lora_rank"])
        logger.info(f"  Trainable params: {haste_lora.trainable_param_count():,}")
        lora_metrics = train_haste(haste_lora, tokenizer, cfg, model_key, "lora_r4")

        lora_state = {k: v.cpu() for k, v in haste_lora.state_dict().items()
                      if any(k.startswith(p) for p in
                             ["encoder.", "accumulator.", "type_embeddings.",
                              "gist_gate.", "injector.", "base_model."])}
        torch.save(lora_state, lora_ckpt)
        logger.info(f"  Saved LoRA checkpoint: {lora_ckpt} ({len(lora_state)} keys)")

        del haste_lora, base_model
        torch.cuda.empty_cache()

    # ── Eval ──
    logger.info(f"\n{'='*70}")
    logger.info(f"NIAH EVALUATION: {model_key}")
    logger.info(f"{'='*70}")

    logger.info("  Loading PG19 docs...")
    docs = load_pg19_eval_docs(tokenizer, num_docs=50, min_token_len=8192)
    n_total = len(NIAH_CONTEXT_LENGTHS) * len(NIAH_DEPTHS) * args.niah_trials
    logger.info(f"  Generating {n_total} NIAH trials...")
    trials = generate_niah_trials_shared(
        docs, tokenizer, seed=args.seed, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )

    all_results = {}

    # Full context
    logger.info("  [1/5] Full context...")
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE,
        attn_implementation="sdpa", trust_remote_code=True,
    ).to(DEVICE)
    base_model.eval()
    t0 = time.time()
    full_scores = [eval_teacher_forcing_shared(base_model, t, DEVICE) for t in trials]
    logger.info(f"    EM: {np.mean(full_scores):.3f} ({time.time()-t0:.1f}s)")
    all_results["full_context"] = build_result_summary(trials, full_scores)
    ppl_full = eval_ppl(base_model, docs)
    all_results["ppl_full_context"] = ppl_full
    logger.info(f"    PPL loss: {ppl_full:.4f}")

    # Truncation
    logger.info("  [2/5] Truncation...")
    t0 = time.time()
    trunc_scores = []
    for trial in trials:
        tt = dict(trial)
        if len(tt["full_ids"]) > cfg["chunk_size"]:
            tt["full_ids"] = tt["full_ids"][-cfg["chunk_size"]:]
        trunc_scores.append(eval_teacher_forcing_shared(base_model, tt, DEVICE))
    logger.info(f"    EM: {np.mean(trunc_scores):.3f} ({time.time()-t0:.1f}s)")
    all_results["truncation"] = build_result_summary(trials, trunc_scores)

    trunc_ppl_losses = []
    for i in range(min(50, len(docs))):
        if len(docs[i]) < 8192:
            continue
        ids = docs[i][:8192][-cfg["chunk_size"]:]
        with torch.no_grad():
            out = base_model(input_ids=torch.tensor([ids], device=DEVICE),
                             labels=torch.tensor([ids], device=DEVICE))
        trunc_ppl_losses.append(out.loss.item())
    all_results["ppl_truncation"] = float(np.mean(trunc_ppl_losses)) if trunc_ppl_losses else float('nan')
    logger.info(f"    PPL loss: {all_results['ppl_truncation']:.4f}")

    del base_model
    torch.cuda.empty_cache()

    # Baseline retention
    logger.info("  [3/5] Baseline retention...")
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE,
        attn_implementation="sdpa", trust_remote_code=True,
    ).to(DEVICE)
    base_model.eval()
    haste_b = build_haste(base_model, tokenizer, scorer, cfg, lora_rank=0)
    haste_b.eval()
    t0 = time.time()
    baseline_scores = [eval_haste_niah(haste_b, t, tokenizer, DEVICE) for t in trials]
    logger.info(f"    EM: {np.mean(baseline_scores):.3f} ({time.time()-t0:.1f}s)")
    all_results["baseline_retention"] = build_result_summary(trials, baseline_scores)
    del haste_b, base_model
    torch.cuda.empty_cache()

    # Clean
    if clean_ckpt.exists():
        logger.info("  [4/5] Clean HASTE...")
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE,
            attn_implementation="sdpa", trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()
        haste_c = build_haste(base_model, tokenizer, scorer, cfg, lora_rank=0)
        sd = torch.load(clean_ckpt, map_location="cpu", weights_only=True)
        miss, unexp = haste_c.load_state_dict(sd, strict=False)
        logger.info(f"    Loaded: {len(sd)} keys, {len(miss)} missing")
        haste_c.eval()
        t0 = time.time()
        clean_scores = [eval_haste_niah(haste_c, t, tokenizer, DEVICE) for t in trials]
        logger.info(f"    EM: {np.mean(clean_scores):.3f} ({time.time()-t0:.1f}s)")
        all_results["clean_both"] = build_result_summary(trials, clean_scores)
        del haste_c, base_model
        torch.cuda.empty_cache()

    # LoRA
    if lora_ckpt.exists():
        logger.info("  [5/5] LoRA r4...")
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], cache_dir=MODELS_CACHE, dtype=DTYPE,
            attn_implementation="sdpa", trust_remote_code=True,
        ).to(DEVICE)
        base_model.eval()
        haste_l = build_haste(base_model, tokenizer, scorer, cfg, lora_rank=cfg["lora_rank"])
        sd = torch.load(lora_ckpt, map_location="cpu", weights_only=True)
        miss, unexp = haste_l.load_state_dict(sd, strict=False)
        logger.info(f"    Loaded: {len(sd)} keys, {len(miss)} missing")
        haste_l.eval()
        t0 = time.time()
        lora_scores = [eval_haste_niah(haste_l, t, tokenizer, DEVICE) for t in trials]
        logger.info(f"    EM: {np.mean(lora_scores):.3f} ({time.time()-t0:.1f}s)")
        all_results["lora_both"] = build_result_summary(trials, lora_scores)
        del haste_l, base_model
        torch.cuda.empty_cache()

    # Summary
    logger.info(f"\n{'='*80}")
    logger.info(f"{model_key.upper()} RESULTS")
    logger.info(f"{'='*80}")
    logger.info(f"{'Condition':<25} {'EM':>8} {'4K':>8} {'8K':>8} {'16K':>8} {'95% CI':>18}")
    logger.info("-" * 80)
    for cond in ["full_context", "truncation", "baseline_retention", "clean_both", "lora_both"]:
        if cond in all_results and isinstance(all_results[cond], dict):
            r = all_results[cond]
            ci = r.get("ci_95", [0, 0])
            logger.info(f"{cond:<25} {r['mean']:>8.3f} {r.get('4k',0):>8.3f} "
                        f"{r.get('8k',0):>8.3f} {r.get('16k',0):>8.3f} "
                        f"[{ci[0]:.3f}, {ci[1]:.3f}]")
    logger.info(f"PPL: full={all_results.get('ppl_full_context','?'):.4f} "
                f"trunc={all_results.get('ppl_truncation','?'):.4f}")

    all_results["_meta"] = {
        "model": cfg["model_id"],
        "model_key": model_key,
        "config": cfg,
        "niah_trials_per_cell": args.niah_trials,
        "seed": args.seed,
        "selector_f1": selector_f1,
        "total_time_s": time.time() - model_t0,
    }

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="qwen2.5-7b,llama-3.1-8b",
                        help="Comma-separated model keys")
    parser.add_argument("--skip-selector", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--niah-trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    total_t0 = time.time()
    model_keys = [m.strip() for m in args.models.split(",")]
    combined_results = {}

    for model_key in model_keys:
        if model_key not in MODEL_CONFIGS:
            logger.error(f"Unknown model: {model_key}. Available: {list(MODEL_CONFIGS.keys())}")
            continue
        cfg = MODEL_CONFIGS[model_key]
        results = run_model(model_key, cfg, args)
        combined_results[model_key] = results

        out_path = ROOT / f"paper_results_{model_key.replace('.', '')}_haste_scale.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved {model_key} results to {out_path}")

    # Combined summary
    if len(combined_results) > 1:
        logger.info(f"\n{'='*80}")
        logger.info("COMBINED SCALE CHECK SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"{'Model':<20} {'Trunc':>8} {'Full':>8} {'Baseline':>8} "
                    f"{'Clean':>8} {'LoRA':>8}")
        logger.info("-" * 70)
        for mk, r in combined_results.items():
            vals = []
            for c in ["truncation", "full_context", "baseline_retention", "clean_both", "lora_both"]:
                if c in r and isinstance(r[c], dict):
                    vals.append(f"{r[c]['mean']:>8.3f}")
                else:
                    vals.append(f"{'—':>8}")
            logger.info(f"{mk:<20} {''.join(vals)}")

    combined_out = ROOT / "paper_results_scale_check_combined.json"
    with open(combined_out, "w") as f:
        json.dump(combined_results, f, indent=2)
    logger.info(f"\nCombined results saved to {combined_out}")
    logger.info(f"Total time: {(time.time() - total_t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
