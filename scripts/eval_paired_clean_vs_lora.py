#!/usr/bin/env python3
"""
Paired evaluation: clean-dropout vs LoRA r4 on the SAME trials.

Reloads base model fresh for each condition to avoid PEFT contamination.
Evaluates both NIAH (exact-match) and perplexity (NTP loss on held-out PG19).

Usage:
    python scripts/eval_paired_clean_vs_lora.py [--rank 4] [--niah-trials 5]
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED, PG19_DATASET_ID
from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, generate_ppl_sequences,
    bootstrap_ci, build_result_summary,
)
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048
NUM_CHUNKS = 4
NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_base_model(device, dtype):
    """Load a fresh base model (no PEFT contamination)."""
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    model.eval()
    return model


def build_haste(base_model, device, dtype, tokenizer, ckpt_path, lora_rank=0,
                use_two_lane=True, k=256, m=64):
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
        num_state_tokens=m, chunk_size=CHUNK_SIZE, extraction_layer="final",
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

    if use_two_lane:
        haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    if ckpt_path:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"  Loaded {os.path.basename(ckpt_path)}: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")

    haste.eval()
    return haste


@torch.no_grad()
def eval_niah_trial(model, trial, device):
    """Run one NIAH trial, return all_correct (0/1)."""
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    needle_pos = trial["needle_pos"]

    sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = sequence.shape[1]
    state = model.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None

    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    for c in range(num_prefix):
        chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, loss_mask = model.forward_chunk(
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
                logits=logits, loss_mask=loss_mask,
                hidden_states=ch, state=state,
                needle_positions=needle_pos,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    last_start = num_prefix * CHUNK_SIZE
    last_chunk = sequence[:, last_start:]
    logits, _, loss_mask = model.forward_chunk(
        last_chunk, state, chunk_idx=num_prefix,
        retained_ids=ret_ids, retained_positions=ret_pos,
    )

    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    actual_len = last_chunk.shape[1]
    real_logits = logits[0, chunk_positions[:actual_len], :]

    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if real_logits[-(n_ans - j) - 1, :].argmax(dim=-1).item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


# ── Perplexity evaluation ──

@torch.no_grad()
def eval_ppl_haste(model, seq_ids, device):
    """Compute per-token NTP loss on last chunk after HASTE prefix processing."""
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    n_chunks = len(seq_ids) // CHUNK_SIZE
    prefix_len = (n_chunks - 1) * CHUNK_SIZE
    prefix = seq_ids[:prefix_len]
    eval_chunk = seq_ids[prefix_len:prefix_len + CHUNK_SIZE]

    chunks = torch.tensor(prefix, dtype=torch.long, device=device).reshape(1, n_chunks - 1, CHUNK_SIZE)
    state = model.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None

    for k in range(n_chunks - 1):
        chunk = chunks[:, k, :]
        logits, state, loss_mask = model.forward_chunk(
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
                logits=logits, loss_mask=loss_mask,
                hidden_states=ch, state=state,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    eval_t = torch.tensor(eval_chunk, dtype=torch.long, device=device).unsqueeze(0)
    logits, _, loss_mask = model.forward_chunk(
        eval_t, state, chunk_idx=n_chunks - 1,
        retained_ids=ret_ids, retained_positions=ret_pos,
    )

    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    real_logits = logits[0, chunk_positions[:CHUNK_SIZE], :]

    targets = eval_t[0, :CHUNK_SIZE]
    shift_logits = real_logits[:-1]
    shift_targets = targets[1:]

    loss = F.cross_entropy(shift_logits.float(), shift_targets, reduction='mean')
    return loss.item()


@torch.no_grad()
def eval_ppl_raw(base_model, seq_ids, device):
    """Compute per-token NTP loss with raw base model (full context)."""
    input_t = torch.tensor(seq_ids, dtype=torch.long, device=device).unsqueeze(0)
    if input_t.shape[1] > 32768:
        input_t = input_t[:, -32768:]
    outputs = base_model(input_ids=input_t)
    logits = outputs.logits[0]

    eval_start = max(0, len(seq_ids) - CHUNK_SIZE)
    eval_logits = logits[eval_start:-1]
    eval_targets = input_t[0, eval_start + 1:]

    loss = F.cross_entropy(eval_logits.float(), eval_targets, reduction='mean')
    return loss.item()


@torch.no_grad()
def eval_ppl_trunc(base_model, seq_ids, device):
    """Compute per-token NTP loss with truncation (last chunk only)."""
    trunc = seq_ids[-CHUNK_SIZE:]
    input_t = torch.tensor(trunc, dtype=torch.long, device=device).unsqueeze(0)
    outputs = base_model(input_ids=input_t)
    logits = outputs.logits[0]

    shift_logits = logits[:-1]
    shift_targets = input_t[0, 1:]

    loss = F.cross_entropy(shift_logits.float(), shift_targets, reduction='mean')
    return loss.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--niah-trials", type=int, default=5,
                        help="Trials per (context_len, depth) combination")
    parser.add_argument("--ppl-seqs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Training seed — selects matching checkpoint")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading PG19 documents...")
    docs = load_pg19_docs(tokenizer, num_docs=50, min_token_len=CHUNK_SIZE * NUM_CHUNKS)
    logger.info(f"Loaded {len(docs)} documents")

    # Pre-generate all trials
    niah_trials = generate_niah_trials(
        docs, tokenizer, seed=SEED, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    logger.info(f"Generated {len(niah_trials)} NIAH trials")

    ppl_seqs = generate_ppl_sequences(
        docs, seed=SEED + 99, n_seqs=args.ppl_seqs,
        total_tokens=CHUNK_SIZE * (NUM_CHUNKS + 1),
    )
    logger.info(f"Generated {len(ppl_seqs)} perplexity sequences")

    seed_tag = f"_s{args.seed}" if args.seed != 42 else ""
    clean_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_clean_dropout{seed_tag}.pt")
    lora_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_lora_r{args.rank}{seed_tag}.pt")

    conditions = [
        {"name": "clean_both", "ckpt": clean_ckpt, "lora": 0, "dropout": None, "two_lane": True},
        {"name": "clean_fact_only", "ckpt": clean_ckpt, "lora": 0, "dropout": "fact_only_remove", "two_lane": True},
        {"name": "lora_both", "ckpt": lora_ckpt, "lora": args.rank, "dropout": None, "two_lane": True},
        {"name": "lora_fact_only", "ckpt": lora_ckpt, "lora": args.rank, "dropout": "fact_only_remove", "two_lane": True},
        {"name": "baseline_retention", "ckpt": None, "lora": 0, "dropout": None, "two_lane": False},
    ]

    results = {}

    for cond in conditions:
        name = cond["name"]
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating {name} (lora={cond['lora']})...")

        # Fresh base model for each condition
        base_model = load_base_model(device, dtype)

        model = build_haste(
            base_model, device, dtype, tokenizer,
            ckpt_path=cond["ckpt"],
            lora_rank=cond["lora"],
            use_two_lane=cond["two_lane"],
        )
        if cond["dropout"]:
            model.set_memory_dropout(cond["dropout"])

        # NIAH
        t0 = time.time()
        niah_scores = [eval_niah_trial(model, t, device) for t in niah_trials]
        niah_time = time.time() - t0

        by_len = defaultdict(list)
        for trial, score in zip(niah_trials, niah_scores):
            by_len[trial["ctx_len"]].append(score)

        niah_result = {
            "overall": round(np.mean(niah_scores), 4),
            "ci": list(bootstrap_ci(niah_scores)),
            "n": len(niah_scores),
        }
        for cl, scores in sorted(by_len.items()):
            niah_result[f"niah_{cl // 1024}k"] = round(np.mean(scores), 4)

        # Perplexity
        t0 = time.time()
        ppl_losses = [eval_ppl_haste(model, seq, device) for seq in ppl_seqs]
        ppl_time = time.time() - t0

        ppl_result = {
            "mean_loss": round(np.mean(ppl_losses), 4),
            "std": round(np.std(ppl_losses), 4),
            "ci": list(bootstrap_ci(ppl_losses)),
            "n": len(ppl_losses),
            "perplexity": round(np.exp(np.mean(ppl_losses)), 2),
        }

        niah_result["per_trial"] = niah_scores
        ppl_result["per_seq"] = [round(l, 6) for l in ppl_losses]
        results[name] = {"niah": niah_result, "ppl": ppl_result}

        if cond["dropout"]:
            model.set_memory_dropout(None)
        del model, base_model
        torch.cuda.empty_cache()

        logger.info(f"  NIAH: overall={niah_result['overall']:.3f} "
                     f"4k={niah_result.get('niah_4k', 0):.3f} "
                     f"8k={niah_result.get('niah_8k', 0):.3f} "
                     f"16k={niah_result.get('niah_16k', 0):.3f} "
                     f"({niah_time:.0f}s)")
        logger.info(f"  PPL: loss={ppl_result['mean_loss']:.4f} "
                     f"ppl={ppl_result['perplexity']:.2f} "
                     f"({ppl_time:.0f}s)")

    # Raw baselines (no HASTE) — need fresh base model
    logger.info(f"\n{'='*60}")
    logger.info("Computing raw baselines (full-context and truncation PPL)...")
    base_model = load_base_model(device, dtype)

    full_losses = [eval_ppl_raw(base_model, seq, device) for seq in ppl_seqs]
    trunc_losses = [eval_ppl_trunc(base_model, seq, device) for seq in ppl_seqs]

    results["raw_full_context"] = {
        "ppl": {
            "mean_loss": round(np.mean(full_losses), 4),
            "perplexity": round(np.exp(np.mean(full_losses)), 2),
            "ci": list(bootstrap_ci(full_losses)),
            "n": len(full_losses),
            "per_seq": [round(l, 6) for l in full_losses],
        }
    }
    results["raw_truncation"] = {
        "ppl": {
            "mean_loss": round(np.mean(trunc_losses), 4),
            "perplexity": round(np.exp(np.mean(trunc_losses)), 2),
            "ci": list(bootstrap_ci(trunc_losses)),
            "n": len(trunc_losses),
            "per_seq": [round(l, 6) for l in trunc_losses],
        }
    }

    del base_model
    torch.cuda.empty_cache()

    logger.info(f"  Full-context PPL: loss={np.mean(full_losses):.4f} ppl={np.exp(np.mean(full_losses)):.2f}")
    logger.info(f"  Truncation PPL: loss={np.mean(trunc_losses):.4f} ppl={np.exp(np.mean(trunc_losses)):.2f}")

    # Summary table
    logger.info(f"\n{'='*80}")
    logger.info(f"PAIRED RESULTS — CLEAN vs LoRA r{args.rank} (n_niah={len(niah_trials)}, n_ppl={len(ppl_seqs)})")
    logger.info(f"{'='*80}")
    logger.info(f"{'Condition':<25} {'NIAH':>6} {'NIAH CI':>18}  {'PPL-Loss':>8} {'PPL':>8}")
    logger.info("-" * 75)

    for name in ["baseline_retention", "clean_both", "clean_fact_only",
                  "lora_both", "lora_fact_only"]:
        r = results[name]
        n = r["niah"]
        p = r["ppl"]
        logger.info(f"{name:<25} {n['overall']:>6.3f} [{n['ci'][0]:>7.3f}, {n['ci'][1]:>7.3f}]  "
                     f"{p['mean_loss']:>8.4f} {p['perplexity']:>8.2f}")

    for name in ["raw_full_context", "raw_truncation"]:
        p = results[name]["ppl"]
        logger.info(f"{name:<25} {'—':>6} {'':>18}  {p['mean_loss']:>8.4f} {p['perplexity']:>8.2f}")

    # Key deltas
    if "clean_both" in results and "clean_fact_only" in results:
        d = results["clean_both"]["niah"]["overall"] - results["clean_fact_only"]["niah"]["overall"]
        logger.info(f"\nClean: both - fact_only NIAH = {d:+.3f}")
    if "lora_both" in results and "lora_fact_only" in results:
        d = results["lora_both"]["niah"]["overall"] - results["lora_fact_only"]["niah"]["overall"]
        logger.info(f"LoRA:  both - fact_only NIAH = {d:+.3f}")

    if "clean_both" in results and "lora_both" in results:
        dp = results["lora_both"]["ppl"]["mean_loss"] - results["clean_both"]["ppl"]["mean_loss"]
        logger.info(f"PPL delta (LoRA - clean both): {dp:+.4f}")

    results["_meta"] = {
        "seed": args.seed,
        "rank": args.rank,
        "niah_trials_per_cell": args.niah_trials,
        "ppl_seqs": args.ppl_seqs,
        "trial_generator": "evaluation.niah_trials",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path = os.path.join(ROOT, f"paper_results_paired_clean_vs_lora_r{args.rank}{seed_tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
