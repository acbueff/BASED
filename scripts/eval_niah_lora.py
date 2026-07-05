#!/usr/bin/env python3
"""
NIAH exact-match evaluation on the LoRA r4 checkpoint.
Compares to clean-dropout and baseline.

Usage:
    python scripts/eval_niah_lora.py [--rank 4]
"""

import json
import logging
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from evaluation.niah_trials import load_pg19_docs, generate_niah_trials
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048
NUM_CHUNKS = 4
NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
N_PER = 3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(np.percentile(means, (1 + ci) / 2 * 100))


def make_model(base_model, device, dtype, tokenizer, k=256, m=64,
               use_type_embeddings=False, use_gist_gate=False,
               load_ckpt=False, ckpt_path=None, lora_rank=0):
    model_to_wrap = base_model
    if lora_rank > 0:
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model_to_wrap = get_peft_model(base_model, lora_config)

    haste = HASTEModel(
        base_model=model_to_wrap,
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

    if use_type_embeddings or use_gist_gate:
        haste.enable_two_lane(
            use_type_embeddings=use_type_embeddings,
            use_gist_gate=use_gist_gate,
        )

    if load_ckpt and ckpt_path:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"  Loaded {os.path.basename(ckpt_path)}: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")

    return haste


@torch.no_grad()
def evaluate_niah(model, niah_trials, device):
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    all_scores = []

    for trial in niah_trials:
        full_ids = trial["full_ids"]
        answer_ids = trial["answer_ids"]
        needle_pos = trial["needle_pos"]

        sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)

        seq_len = sequence.shape[1]
        state = model.init_state(1, device=device)
        ret_ids = None
        ret_pos = None
        ret_sc = None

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
        n_correct = 0
        for j in range(n_ans):
            pred = real_logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()
            if pred == answer_ids[j]:
                n_correct += 1

        all_scores.append(int(n_correct == n_ans))

    by_len = defaultdict(list)
    for trial, score in zip(niah_trials, all_scores):
        by_len[trial["ctx_len"]].append(score)

    result = {}
    for cl, scores in sorted(by_len.items()):
        result[f"niah_{cl // 1024}k"] = round(np.mean(scores), 4)
    result["overall"] = round(np.mean(all_scores), 4)
    result["ci"] = list(bootstrap_ci(all_scores))
    result["n"] = len(all_scores)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=4)
    cli_args = parser.parse_args()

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

    niah_trials = generate_niah_trials(
        docs, tokenizer, seed=SEED + 42, n_per=N_PER,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    logger.info(f"Generated {len(niah_trials)} NIAH trials")

    lora_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_lora_r{cli_args.rank}.pt")
    clean_ckpt = os.path.join(ROOT, "checkpoints", "two_lane_clean_dropout.pt")

    conditions = [
        {"name": "baseline_retention_only", "type_embed": False, "gate": False, "ckpt": None, "dropout": None, "lora": 0},
        {"name": "both_lanes_lora", "type_embed": True, "gate": True, "ckpt": lora_ckpt, "dropout": None, "lora": cli_args.rank},
        {"name": "fact_only_remove_lora", "type_embed": True, "gate": True, "ckpt": lora_ckpt, "dropout": "fact_only_remove", "lora": cli_args.rank},
        {"name": "gist_only_remove_lora", "type_embed": True, "gate": True, "ckpt": lora_ckpt, "dropout": "gist_only_remove", "lora": cli_args.rank},
        {"name": "both_lanes_clean", "type_embed": True, "gate": True, "ckpt": clean_ckpt, "dropout": None, "lora": 0},
        {"name": "fact_only_remove_clean", "type_embed": True, "gate": True, "ckpt": clean_ckpt, "dropout": "fact_only_remove", "lora": 0},
    ]

    results = {}

    for cond in conditions:
        name = cond["name"]
        logger.info(f"\nEvaluating {name}...")
        t0 = time.time()

        model = make_model(
            base_model, device, dtype, tokenizer,
            use_type_embeddings=cond["type_embed"],
            use_gist_gate=cond["gate"],
            load_ckpt=cond["ckpt"] is not None,
            ckpt_path=cond["ckpt"],
            lora_rank=cond["lora"],
        )
        model.eval()
        if cond["dropout"]:
            model.set_memory_dropout(cond["dropout"])

        niah = evaluate_niah(model, niah_trials, device)
        results[name] = niah

        if cond["dropout"]:
            model.set_memory_dropout(None)
        del model
        torch.cuda.empty_cache()

        elapsed = time.time() - t0
        logger.info(f"  {name}: overall={niah['overall']:.3f} "
                     f"4k={niah.get('niah_4k', 0):.3f} "
                     f"8k={niah.get('niah_8k', 0):.3f} "
                     f"16k={niah.get('niah_16k', 0):.3f} "
                     f"({elapsed:.0f}s)")

    # Summary table
    logger.info(f"\n{'='*80}")
    logger.info(f"NIAH RESULTS — LoRA r{cli_args.rank} vs CLEAN DROPOUT")
    logger.info(f"{'='*80}")
    logger.info(f"{'Condition':<30} {'Overall':>8} {'4K':>6} {'8K':>6} {'16K':>6}")
    logger.info("-" * 60)
    for name, niah in results.items():
        logger.info(f"{name:<30} {niah['overall']:>8.3f} "
                     f"{niah.get('niah_4k', 0):>6.3f} "
                     f"{niah.get('niah_8k', 0):>6.3f} "
                     f"{niah.get('niah_16k', 0):>6.3f}")

    # Key comparisons
    if "both_lanes_lora" in results and "fact_only_remove_lora" in results:
        delta = results["both_lanes_lora"]["overall"] - results["fact_only_remove_lora"]["overall"]
        logger.info(f"\nLoRA: both - fact_only_remove = {delta:+.3f}")
    if "both_lanes_clean" in results and "fact_only_remove_clean" in results:
        delta = results["both_lanes_clean"]["overall"] - results["fact_only_remove_clean"]["overall"]
        logger.info(f"Clean: both - fact_only_remove = {delta:+.3f}")

    out_path = os.path.join(ROOT, f"paper_results_niah_lora_r{cli_args.rank}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
