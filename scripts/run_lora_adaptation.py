#!/usr/bin/env python3
"""
LoRA adaptation ladder — adds low-rank adapters to base model attention
projections, trains jointly with two-lane objectives using DROPOUT_SCHEDULE_CLEAN.

Starts from the clean-dropout two-lane checkpoint (encoder/accumulator/type_embed/gate),
adds LoRA rank-4 on q/k/v/o projections, and trains everything together.

Usage:
    python scripts/run_lora_adaptation.py [--rank 4] [--steps 500]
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from training.losses import HasteLossComputer
from training.data_loader import ChunkedDocumentDataset
from training.two_lane_trainer import TwoLaneTrainer, DROPOUT_SCHEDULE_CLEAN
from training.gist_probes import CachedTeacherGistDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048
NUM_CHUNKS = 4
LR = 1e-4
BATCH_SIZE = 1
W_GIST = 0.5
W_FACT = 0.4
W_NTP = 0.1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_model_with_lora(base_model, device, dtype, tokenizer, lora_rank=4,
                         k=256, m=64, seed=42):
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)
    lora_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    logger.info(f"LoRA rank={lora_rank}: {lora_params:,} trainable params in base model")

    haste = HASTEModel(
        base_model=peft_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=m,
        chunk_size=CHUNK_SIZE,
        extraction_layer="final",
    ).to(device=device, dtype=dtype)

    scorer_path = os.path.join(ROOT, "checkpoints", "learned_token_scorer_clean.pt")
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=dtype).eval()

    retainer = TokenRetainer(max_retained=k, strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = 14

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    # Load clean-dropout checkpoint for encoder/accumulator/type_embed/gate
    seed_tag = f"_s{seed}" if seed != 42 else ""
    clean_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_clean_dropout{seed_tag}.pt")
    if os.path.exists(clean_ckpt):
        state_dict = torch.load(clean_ckpt, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded clean-dropout checkpoint: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")
    else:
        logger.warning("No clean-dropout checkpoint found — training from scratch")

    # Freeze scorer during training
    for p in haste.token_retainer.learned_scorer.parameters():
        p.requires_grad = False

    total_trainable = sum(p.numel() for p in haste.parameters() if p.requires_grad)
    logger.info(f"Total trainable params (HASTE + LoRA): {total_trainable:,}")

    return haste


def load_pg19_docs(tokenizer, num_docs=50, min_len=50000):
    ds = load_dataset(PG19_DATASET_ID, split="train", streaming=True)
    docs = []
    for example in ds:
        if len(example["text"]) > min_len:
            ids = tokenizer.encode(example["text"], add_special_tokens=False)
            if len(ids) >= CHUNK_SIZE * NUM_CHUNKS:
                docs.append(ids)
            if len(docs) >= num_docs:
                break
    return docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    logger.info("Loading PG19 documents...")
    docs = load_pg19_docs(tokenizer, num_docs=50)
    logger.info(f"Loaded {len(docs)} documents")

    # Build model with LoRA
    model = make_model_with_lora(base_model, device, dtype, tokenizer,
                                 lora_rank=args.rank, seed=args.seed)

    if hasattr(model.base_model, "gradient_checkpointing_enable"):
        model.base_model.gradient_checkpointing_enable()

    # Probe dataset
    cache_path = os.path.join(ROOT, "data", "teacher_gist_cache_k4.jsonl")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing gist cache: {cache_path}")

    probe_dataset = CachedTeacherGistDataset(
        cache_path=cache_path,
        tokenized_docs=docs,
        tokenizer=tokenizer,
        chunk_size=CHUNK_SIZE,
        num_chunks=NUM_CHUNKS,
        gist_ratio=0.5,
        seed=args.seed,
    )
    logger.info(f"Probe dataset: {len(probe_dataset.gist_probes)} gist probes, "
                f"{len(probe_dataset.documents)} fact windows")

    def collate_probes(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        return {
            "input_ids": input_ids,
            "probe_type": [b["probe_type"] for b in batch],
            "probe_ids": [b["probe_ids"] for b in batch],
            "answer_ids": [b["answer_ids"] for b in batch],
        }

    probe_loader = DataLoader(
        probe_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_probes, drop_last=True,
    )

    # NTP data
    ntp_dataset = ChunkedDocumentDataset(
        tokenized_docs=docs, chunk_size=CHUNK_SIZE,
        num_chunks=NUM_CHUNKS, eos_token_id=tokenizer.eos_token_id or 0,
    )
    ntp_loader = DataLoader(ntp_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    loss_computer = HasteLossComputer()

    # Train
    trainer = TwoLaneTrainer(
        model=model,
        probe_dataloader=probe_loader,
        ntp_dataloader=ntp_loader,
        loss_computer=loss_computer,
        lr=args.lr,
        w_gist=W_GIST,
        w_fact=W_FACT,
        w_ntp=W_NTP,
        dropout_schedule=DROPOUT_SCHEDULE_CLEAN,
    )

    logger.info(f"Training {args.steps} steps with LoRA rank={args.rank}, "
                f"DROPOUT_SCHEDULE_CLEAN, LR={args.lr}")

    train_metrics = trainer.train(args.steps)
    logger.info(f"Training done: {train_metrics}")

    # Save checkpoint: HASTE components + LoRA adapters
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    seed_tag = f"_s{args.seed}" if args.seed != 42 else ""
    ckpt_name = f"two_lane_lora_r{args.rank}{seed_tag}.pt"
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)

    trainable_state = {}
    for k_name, v in model.state_dict().items():
        is_haste_component = any(k_name.startswith(prefix) for prefix in [
            "encoder.", "accumulator.", "type_embeddings.", "gist_gate.",
            "injector.type_embeddings.", "injector.gist_gate.",
        ])
        is_lora = "lora_" in k_name
        if is_haste_component or is_lora:
            trainable_state[k_name] = v

    torch.save(trainable_state, ckpt_path)
    logger.info(f"Checkpoint saved: {ckpt_path} ({len(trainable_state)} keys)")

    # Save training summary
    clean_seed_tag = f"_s{args.seed}" if args.seed != 42 else ""
    summary_path = os.path.join(ROOT, f"paper_results_lora_r{args.rank}_train{seed_tag}.json")
    with open(summary_path, "w") as f:
        json.dump({
            "lora_rank": args.rank,
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "dropout_schedule": "DROPOUT_SCHEDULE_CLEAN",
            "steps": args.steps,
            "seed": args.seed,
            "lr": args.lr,
            "batch_size": BATCH_SIZE,
            "w_gist": W_GIST,
            "w_fact": W_FACT,
            "w_ntp": W_NTP,
            "train_metrics": train_metrics,
            "checkpoint": ckpt_path,
            "warm_start_from": f"two_lane_clean_dropout{clean_seed_tag}.pt",
        }, f, indent=2, default=str)
    logger.info(f"Training summary saved to {summary_path}")


if __name__ == "__main__":
    main()
