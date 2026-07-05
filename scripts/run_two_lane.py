#!/usr/bin/env python3
"""
Two-Lane Memory Experiment — trains and evaluates specialized gist + fact lanes.

Phase 1: Type embedding ablation (no training, just evaluate type embed effect)
Phase 2: Train gist lane with probe objectives
Phase 3: Full ablation matrix (gist-only, fact-only, both, no-type, etc.)

Usage:
    python scripts/run_two_lane.py --phase 1    # type embedding ablation
    python scripts/run_two_lane.py --phase 2    # train gist + evaluate
    python scripts/run_two_lane.py --phase all   # full pipeline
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from training.gist_probes import (
    TwoLaneProbeDataset, generate_gist_probes, GistProbe,
    GIST_PROBE_TEMPLATES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# Config
# ============================================================

CHUNK_SIZE = 2048
NUM_CHUNKS = 4  # 8K prefix context (lower for VRAM)
TRAIN_STEPS = 500
EVAL_EXAMPLES = 20
LR = 3e-4
BATCH_SIZE = 1
W_GIST = 0.5
W_FACT = 0.4
W_NTP = 0.1

NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(np.percentile(means, (1 + ci) / 2 * 100))


# ============================================================
# Data loading
# ============================================================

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


# ============================================================
# Gist evaluation — can the model answer context probes?
# ============================================================

@torch.no_grad()
def evaluate_gist_probes(model, tokenizer, docs, device, rng, num_examples=20):
    """Evaluate gist probe accuracy using teacher-forced scoring."""
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    results = {"entity": [], "setting": [], "repeated": [], "topic": []}

    for trial in range(num_examples):
        doc_ids = rng.choice(docs)
        total = CHUNK_SIZE * NUM_CHUNKS
        if len(doc_ids) <= total:
            continue
        start = rng.randint(0, len(doc_ids) - total - 1)
        prefix_ids = doc_ids[start:start + total]

        text = tokenizer.decode(prefix_ids, skip_special_tokens=True)
        probes = generate_gist_probes(text, rng, max_probes=2)
        if not probes:
            continue

        chunks = torch.tensor(prefix_ids, dtype=torch.long, device=device).reshape(1, NUM_CHUNKS, CHUNK_SIZE)

        # Accumulate state through prefix
        state = model.init_state(1, device=device)
        retained_ids = None
        retained_positions = None
        retained_scores = None

        for k in range(NUM_CHUNKS):
            chunk = chunks[:, k, :]
            logits, state, loss_mask = model.forward_chunk(
                chunk, state, chunk_idx=k,
                retained_ids=retained_ids, retained_positions=retained_positions,
            )
            if has_retainer:
                needs_hidden = model.token_retainer.strategy in (
                    "learned", "recon_error", "state_dissim", "span_recon",
                    "leverage", "passage_anomaly",
                )
                hidden = model._extract_hidden_states(chunk) if needs_hidden else None
                new_ids, new_pos, new_sc = model.token_retainer.score_and_select(
                    chunk, chunk_start_pos=k * CHUNK_SIZE,
                    logits=logits, loss_mask=loss_mask,
                    hidden_states=hidden, state=state,
                )
                retained_ids, retained_positions, retained_scores = model.token_retainer.merge_buffer(
                    retained_ids, retained_positions, retained_scores,
                    new_ids, new_pos, new_sc,
                )

        # Evaluate each probe
        for probe in probes:
            q_ids = tokenizer.encode(probe.question, add_special_tokens=False)
            a_ids = tokenizer.encode(probe.answer, add_special_tokens=False)
            if not a_ids:
                continue

            probe_answer = torch.tensor(q_ids + a_ids, dtype=torch.long, device=device).unsqueeze(0)
            n_q = len(q_ids)
            n_a = len(a_ids)

            # Pad if needed
            if probe_answer.shape[1] < CHUNK_SIZE:
                pad_len = CHUNK_SIZE - probe_answer.shape[1]
                probe_answer = torch.cat([
                    probe_answer,
                    torch.full((1, pad_len), tokenizer.eos_token_id, dtype=torch.long, device=device),
                ], dim=1)

            logits, _, loss_mask = model.forward_chunk(
                probe_answer[:, :CHUNK_SIZE], state, chunk_idx=NUM_CHUNKS,
                retained_ids=retained_ids, retained_positions=retained_positions,
            )

            chunk_start = loss_mask[0].nonzero(as_tuple=True)[0][0].item()
            ans_logit_start = chunk_start + n_q - 1

            n_correct = 0
            for j in range(min(n_a, logits.shape[1] - ans_logit_start - 1)):
                pred = logits[0, ans_logit_start + j, :].argmax(dim=-1).item()
                if pred == a_ids[j]:
                    n_correct += 1

            token_accuracy = n_correct / n_a
            results[probe.probe_type].append(token_accuracy)

    summary = {}
    all_scores = []
    for ptype, scores in results.items():
        if scores:
            summary[ptype] = {
                "mean": round(np.mean(scores), 4),
                "n": len(scores),
            }
            all_scores.extend(scores)

    if all_scores:
        summary["overall"] = {
            "mean": round(np.mean(all_scores), 4),
            "ci": list(bootstrap_ci(all_scores)),
            "n": len(all_scores),
        }

    return summary


# ============================================================
# NIAH exact-match evaluation (reuse from exactmatch script)
# ============================================================

@torch.no_grad()
def evaluate_niah_exactmatch(model, tokenizer, docs, device, rng,
                              context_lengths=None, depths=None, n_per=3):
    """Quick NIAH exact-match evaluation."""
    context_lengths = context_lengths or NIAH_CONTEXT_LENGTHS
    depths = depths or NIAH_DEPTHS
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    trials = []

    for ctx_len in context_lengths:
        for depth in depths:
            for trial_idx in range(n_per):
                secret = f"{rng.randint(1000, 9999)}"
                needle = f"The special code is {secret}."
                needle_ids = tokenizer.encode(needle, add_special_tokens=False)
                probe = "The special code is "
                probe_ids = tokenizer.encode(probe, add_special_tokens=False)
                answer_ids = tokenizer.encode(secret, add_special_tokens=False)

                doc_ids = rng.choice(docs)
                all_ids = tokenizer.encode(tokenizer.decode(doc_ids[:ctx_len * 2]), add_special_tokens=False)
                haystack = all_ids[:ctx_len]

                insert_pos = int(depth * (len(haystack) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack) - len(needle_ids) - 1))

                full_ids = haystack[:insert_pos] + needle_ids + haystack[insert_pos:]
                full_ids = full_ids[:ctx_len] + probe_ids + answer_ids
                needle_pos = (insert_pos, insert_pos + len(needle_ids))

                sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

                # Chunked HASTE forward
                seq_len = sequence.shape[1]
                state = model.init_state(1, device=device)
                retained_ids_buf = None
                retained_positions_buf = None
                retained_scores_buf = None

                num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
                for c in range(num_prefix):
                    chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
                    logits, state, loss_mask = model.forward_chunk(
                        chunk, state, chunk_idx=c,
                        retained_ids=retained_ids_buf, retained_positions=retained_positions_buf,
                    )
                    if has_retainer:
                        needs_h = model.token_retainer.strategy in (
                            "learned", "recon_error", "state_dissim", "span_recon",
                            "leverage", "passage_anomaly",
                        )
                        ch = model._extract_hidden_states(chunk) if needs_h else None
                        ni, np_, ns = model.token_retainer.score_and_select(
                            chunk, chunk_start_pos=c * CHUNK_SIZE,
                            logits=logits, loss_mask=loss_mask,
                            hidden_states=ch, state=state,
                            needle_positions=needle_pos,
                        )
                        retained_ids_buf, retained_positions_buf, retained_scores_buf = model.token_retainer.merge_buffer(
                            retained_ids_buf, retained_positions_buf, retained_scores_buf,
                            ni, np_, ns,
                        )

                last_start = num_prefix * CHUNK_SIZE
                last_chunk = sequence[:, last_start:]

                logits, _, loss_mask = model.forward_chunk(
                    last_chunk, state, chunk_idx=num_prefix,
                    retained_ids=retained_ids_buf, retained_positions=retained_positions_buf,
                )

                chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
                actual_len = last_chunk.shape[1]
                real_logits = logits[0, chunk_positions[:actual_len], :]

                n_ans = len(answer_ids)
                n_correct = 0
                for j in range(n_ans):
                    pred = real_logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()
                    if pred == answer_ids[j]:
                        n_correct += 1

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "all_tokens_correct": int(n_correct == n_ans),
                    "n_correct_tokens": n_correct,
                    "n_answer_tokens": n_ans,
                })

    # Aggregate
    from collections import defaultdict
    by_len = defaultdict(list)
    all_scores = []
    for t in trials:
        by_len[t["ctx_len"]].append(t["all_tokens_correct"])
        all_scores.append(t["all_tokens_correct"])

    result = {}
    for cl, scores in sorted(by_len.items()):
        k = f"niah_{cl // 1024}k"
        result[k] = round(np.mean(scores), 4)

    result["overall"] = round(np.mean(all_scores), 4)
    result["ci"] = list(bootstrap_ci(all_scores))
    result["n"] = len(all_scores)
    return result


# ============================================================
# Model factory
# ============================================================

def make_model(base_model, device, dtype, tokenizer, k=256, m=64,
               use_type_embeddings=False, use_gist_gate=False):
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

    # Add retention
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

    return haste


# ============================================================
# Phase 1: Type embedding ablation (pre-training evaluation)
# ============================================================

def run_phase1(base_model, tokenizer, docs, device, dtype):
    logger.info("=" * 60)
    logger.info("PHASE 1: Type Embedding Ablation (pre-training)")
    logger.info("=" * 60)

    configs = [
        {"name": "baseline_no_type", "type_embed": False, "gate": False},
        {"name": "type_embed_only", "type_embed": True, "gate": False},
        {"name": "type_embed_gate", "type_embed": True, "gate": True},
    ]

    results = {}
    rng = random.Random(SEED + 100)

    for cfg in configs:
        logger.info(f"\n--- {cfg['name']} ---")
        model = make_model(
            base_model, device, dtype, tokenizer,
            use_type_embeddings=cfg["type_embed"],
            use_gist_gate=cfg["gate"],
        )

        niah = evaluate_niah_exactmatch(model, tokenizer, docs, device, random.Random(SEED + 42))
        gist = evaluate_gist_probes(model, tokenizer, docs, device, random.Random(SEED + 43))

        results[cfg["name"]] = {
            "niah": niah,
            "gist": gist,
            "config": cfg,
        }

        logger.info(f"  NIAH exact-match: {niah['overall']:.3f}")
        if "overall" in gist:
            logger.info(f"  Gist probes: {gist['overall']['mean']:.3f}")

        del model
        torch.cuda.empty_cache()

    return results


# ============================================================
# Phase 2: Train gist lane
# ============================================================

def run_phase2(base_model, tokenizer, docs, device, dtype):
    logger.info("=" * 60)
    logger.info("PHASE 2: Two-Lane Training")
    logger.info("=" * 60)

    from training.losses import HasteLossComputer
    from training.data_loader import ChunkedDocumentDataset
    from training.two_lane_trainer import TwoLaneTrainer

    # Create model with type embeddings
    model = make_model(
        base_model, device, dtype, tokenizer,
        use_type_embeddings=True, use_gist_gate=True,
    )

    # Enable gradient checkpointing to save VRAM
    if hasattr(model.base_model, "gradient_checkpointing_enable"):
        model.base_model.gradient_checkpointing_enable()

    # Freeze the learned scorer during gist training
    for p in model.token_retainer.learned_scorer.parameters():
        p.requires_grad = False

    # Create probe dataset
    probe_dataset = TwoLaneProbeDataset(
        tokenized_docs=docs,
        tokenizer=tokenizer,
        chunk_size=CHUNK_SIZE,
        num_chunks=NUM_CHUNKS,
        gist_ratio=0.5,
        seed=SEED,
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

    # Pre-training evaluation
    logger.info("Pre-training evaluation...")
    model.eval()
    pre_niah = evaluate_niah_exactmatch(model, tokenizer, docs, device, random.Random(SEED + 42))
    pre_gist = evaluate_gist_probes(model, tokenizer, docs, device, random.Random(SEED + 43))
    logger.info(f"  Pre-train NIAH: {pre_niah['overall']:.3f}")
    if "overall" in pre_gist:
        logger.info(f"  Pre-train Gist: {pre_gist['overall']['mean']:.3f}")

    # Train
    trainer = TwoLaneTrainer(
        model=model,
        probe_dataloader=probe_loader,
        ntp_dataloader=ntp_loader,
        loss_computer=loss_computer,
        lr=LR,
        w_gist=W_GIST,
        w_fact=W_FACT,
        w_ntp=W_NTP,
    )

    logger.info(f"Training for {TRAIN_STEPS} steps...")
    train_metrics = trainer.train(TRAIN_STEPS)
    logger.info(f"Training done: {train_metrics}")

    # Post-training evaluation
    logger.info("Post-training evaluation...")
    model.eval()
    post_niah = evaluate_niah_exactmatch(model, tokenizer, docs, device, random.Random(SEED + 42))
    post_gist = evaluate_gist_probes(model, tokenizer, docs, device, random.Random(SEED + 43))
    logger.info(f"  Post-train NIAH: {post_niah['overall']:.3f}")
    if "overall" in post_gist:
        logger.info(f"  Post-train Gist: {post_gist['overall']['mean']:.3f}")

    # Ablation: gist-only vs fact-only vs both
    logger.info("\nAblation: lane isolation...")
    ablation_results = {}
    for mode_name, mode in [("both", None), ("gist_only", "gist_only"), ("fact_only", "fact_only")]:
        model.set_memory_dropout(mode)
        niah = evaluate_niah_exactmatch(model, tokenizer, docs, device, random.Random(SEED + 42))
        gist = evaluate_gist_probes(model, tokenizer, docs, device, random.Random(SEED + 43))
        model.set_memory_dropout(None)

        ablation_results[mode_name] = {"niah": niah, "gist": gist}
        logger.info(f"  {mode_name}: NIAH={niah['overall']:.3f} "
                     f"Gist={gist.get('overall', {}).get('mean', 0):.3f}")

    # Save checkpoint
    ckpt_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    ckpt_path = os.path.join(ckpt_dir, "two_lane_gist_trained.pt")
    trainable_state = {
        k: v for k, v in model.state_dict().items()
        if any(k.startswith(prefix) for prefix in [
            "encoder.", "accumulator.", "type_embeddings.", "gist_gate.",
            "injector.type_embeddings.", "injector.gist_gate.",
        ])
    }
    torch.save(trainable_state, ckpt_path)
    logger.info(f"Checkpoint saved: {ckpt_path}")

    return {
        "pre_training": {"niah": pre_niah, "gist": pre_gist},
        "post_training": {"niah": post_niah, "gist": post_gist},
        "train_metrics": train_metrics,
        "ablation": ablation_results,
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", choices=["1", "2", "all"])
    args = parser.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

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

    results = {}
    out_dir = os.path.dirname(os.path.dirname(__file__))

    if args.phase in ("1", "all"):
        results["phase1"] = run_phase1(base_model, tokenizer, docs, device, dtype)

    if args.phase in ("2", "all"):
        results["phase2"] = run_phase2(base_model, tokenizer, docs, device, dtype)

    results_path = os.path.join(out_dir, "paper_results_two_lane.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
