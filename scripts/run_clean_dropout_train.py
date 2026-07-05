#!/usr/bin/env python3
"""
Clean-dropout retraining — uses DROPOUT_SCHEDULE_CLEAN (physical removal modes)
instead of DROPOUT_SCHEDULE (zeroed modes).

Trains from scratch with CachedTeacherGistDataset for gist probes.
Saves checkpoint to checkpoints/two_lane_clean_dropout.pt.

Usage:
    python scripts/run_clean_dropout_train.py [--steps 500]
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
LR = 3e-4
BATCH_SIZE = 1
W_GIST = 0.5
W_FACT = 0.4
W_NTP = 0.1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_model(base_model, device, dtype, tokenizer, k=256, m=64):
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
    parser.add_argument("--steps", type=int, default=500)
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

    # Build model
    model = make_model(base_model, device, dtype, tokenizer)

    if hasattr(model.base_model, "gradient_checkpointing_enable"):
        model.base_model.gradient_checkpointing_enable()

    for p in model.token_retainer.learned_scorer.parameters():
        p.requires_grad = False

    # Probe dataset — CachedTeacherGistDataset with aligned prefix_ids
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

    # Train with DROPOUT_SCHEDULE_CLEAN
    trainer = TwoLaneTrainer(
        model=model,
        probe_dataloader=probe_loader,
        ntp_dataloader=ntp_loader,
        loss_computer=loss_computer,
        lr=LR,
        w_gist=W_GIST,
        w_fact=W_FACT,
        w_ntp=W_NTP,
        dropout_schedule=DROPOUT_SCHEDULE_CLEAN,
    )

    logger.info(f"Training {args.steps} steps with DROPOUT_SCHEDULE_CLEAN:")
    logger.info(f"  Schedule: {DROPOUT_SCHEDULE_CLEAN}")
    logger.info(f"  LR={LR}, W_GIST={W_GIST}, W_FACT={W_FACT}, W_NTP={W_NTP}")

    train_metrics = trainer.train(args.steps)
    logger.info(f"Training done: {train_metrics}")

    # Save checkpoint
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    seed_tag = f"_s{args.seed}" if args.seed != 42 else ""
    ckpt_path = os.path.join(ckpt_dir, f"two_lane_clean_dropout{seed_tag}.pt")
    trainable_state = {
        k: v for k, v in model.state_dict().items()
        if any(k.startswith(prefix) for prefix in [
            "encoder.", "accumulator.", "type_embeddings.", "gist_gate.",
            "injector.type_embeddings.", "injector.gist_gate.",
        ])
    }
    torch.save(trainable_state, ckpt_path)
    logger.info(f"Checkpoint saved: {ckpt_path} ({len(trainable_state)} keys)")

    # Save training summary
    summary_path = os.path.join(ROOT, f"paper_results_clean_dropout_train{seed_tag}.json")
    with open(summary_path, "w") as f:
        json.dump({
            "dropout_schedule": "DROPOUT_SCHEDULE_CLEAN",
            "schedule_detail": DROPOUT_SCHEDULE_CLEAN,
            "steps": args.steps,
            "seed": args.seed,
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "w_gist": W_GIST,
            "w_fact": W_FACT,
            "w_ntp": W_NTP,
            "train_metrics": train_metrics,
            "checkpoint": ckpt_path,
            "gist_probes": len(probe_dataset.gist_probes),
            "fact_windows": len(probe_dataset.documents),
        }, f, indent=2, default=str)
    logger.info(f"Training summary saved to {summary_path}")


if __name__ == "__main__":
    main()
