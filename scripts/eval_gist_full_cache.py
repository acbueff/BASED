#!/usr/bin/env python3
"""
High-power gist evaluation over the full cached teacher-probe set.

Evaluates all 328 passing probes (with stored prefix_ids) across all HASTE
conditions plus truncation and full-context baselines. Skips NIAH to save time.

Reports:
  - Per-probe paired deltas: condition_lp - truncation_lp, condition_lp - full_context_lp
  - Aggregate by probe type (entity, setting, topic, event, cross_chunk)
  - Per-condition summary with bootstrap CIs

Usage:
    python scripts/eval_gist_full_cache.py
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
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2048


def bootstrap_ci(scores, n_boot=2000, ci=0.95):
    arr = np.array(scores, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    means = [np.mean(np.random.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100)), float(np.percentile(means, (1 + ci) / 2 * 100))


def make_model(base_model, device, dtype, tokenizer, k=256, m=64,
               use_type_embeddings=False, use_gist_gate=False,
               load_two_lane_ckpt=False, ckpt_override=None,
               lora_rank=0):
    model_to_wrap = base_model
    if lora_rank > 0:
        from peft import LoraConfig, get_peft_model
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
        if ckpt_override:
            ckpt_path = ckpt_override
        else:
            ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                     "checkpoints", "two_lane_gist_trained.pt")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"  Loaded checkpoint {os.path.basename(ckpt_path)}: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")

    return haste


@torch.no_grad()
def eval_probe_haste(model, prefix_ids, q_ids, a_ids, device):
    """Evaluate a single probe through HASTE. Returns (token_acc, mean_logprob)."""
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    n_chunks = len(prefix_ids) // CHUNK_SIZE
    chunks = torch.tensor(prefix_ids, dtype=torch.long, device=device).reshape(1, n_chunks, CHUNK_SIZE)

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

    # Probe chunk
    probe_answer = torch.tensor(q_ids + a_ids, dtype=torch.long, device=device).unsqueeze(0)
    n_q = len(q_ids)
    n_a = len(a_ids)

    tokenizer_eos = model.base_model.config.eos_token_id or 0
    if probe_answer.shape[1] < CHUNK_SIZE:
        pad_len = CHUNK_SIZE - probe_answer.shape[1]
        probe_answer = torch.cat([
            probe_answer,
            torch.full((1, pad_len), tokenizer_eos, dtype=torch.long, device=device),
        ], dim=1)

    logits, _, lm = model.forward_chunk(
        probe_answer[:, :CHUNK_SIZE], state, chunk_idx=n_chunks,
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

    return n_correct / n_a, total_lp / max(1, n_scored)


@torch.no_grad()
def eval_probe_baseline(base_model, prefix_ids, q_ids, a_ids, device, mode="full"):
    """Evaluate a single probe with raw base model.
    mode='full': all prefix tokens. mode='trunc': last CHUNK_SIZE tokens."""
    if mode == "trunc":
        ctx = prefix_ids[-CHUNK_SIZE:] + q_ids + a_ids
    else:
        ctx = prefix_ids + q_ids + a_ids
    if len(ctx) > 32768:
        ctx = ctx[-32768:]

    input_t = torch.tensor(ctx, dtype=torch.long, device=device).unsqueeze(0)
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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help="Path to two-lane checkpoint (default: checkpoints/two_lane_gist_trained.pt)")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix for output file name (e.g. '_clean_dropout')")
    parser.add_argument("--lora-rank", type=int, default=0,
                        help="LoRA rank (0 = no LoRA, >0 = apply LoRA before loading checkpoint)")
    cli_args = parser.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    cache_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "data", "teacher_gist_cache_k4.jsonl")
    probes = []
    with open(cache_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("passes_filter", False) and "prefix_ids" in rec:
                probes.append(rec)
    logger.info(f"Loaded {len(probes)} cached probes with prefix_ids")
    if cli_args.checkpoint:
        logger.info(f"Using checkpoint override: {cli_args.checkpoint}")
    else:
        logger.info("Using default checkpoint: two_lane_gist_trained.pt")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_model.eval()

    conditions = [
        {"name": "baseline_retention_only", "type_embed": False, "gate": False, "load_ckpt": False, "dropout": None},
        {"name": "both_lanes", "type_embed": True, "gate": True, "load_ckpt": True, "dropout": None},
        {"name": "fact_only_remove", "type_embed": True, "gate": True, "load_ckpt": True, "dropout": "fact_only_remove"},
        {"name": "gist_only_remove", "type_embed": True, "gate": True, "load_ckpt": True, "dropout": "gist_only_remove"},
        {"name": "untrained_type_embed", "type_embed": True, "gate": True, "load_ckpt": False, "dropout": None},
    ]

    # Per-probe results: probe_idx -> {condition_name: {acc, lp}, trunc: {acc, lp}, full: {acc, lp}}
    per_probe = [{} for _ in probes]

    # --- Baselines first ---
    logger.info("Evaluating truncation + full-context baselines...")
    t0 = time.time()
    for i, probe in enumerate(probes):
        prefix_ids = probe["prefix_ids"]
        q_ids = probe["question_ids"]
        a_ids = probe["teacher_answer_ids"]

        t_acc, t_lp = eval_probe_baseline(base_model, prefix_ids, q_ids, a_ids, device, mode="trunc")
        f_acc, f_lp = eval_probe_baseline(base_model, prefix_ids, q_ids, a_ids, device, mode="full")
        per_probe[i]["truncation"] = {"acc": t_acc, "lp": t_lp}
        per_probe[i]["full_context"] = {"acc": f_acc, "lp": f_lp}
        per_probe[i]["probe_type"] = probe["probe_type"]
        per_probe[i]["headroom_cached"] = probe["headroom"]

        if (i + 1) % 50 == 0:
            logger.info(f"  Baselines: {i+1}/{len(probes)} ({time.time()-t0:.0f}s)")
    logger.info(f"  Baselines done in {time.time()-t0:.0f}s")

    # --- HASTE conditions ---
    for cond in conditions:
        name = cond["name"]
        logger.info(f"\nEvaluating {name}...")
        t0 = time.time()

        model = make_model(
            base_model, device, dtype, tokenizer,
            use_type_embeddings=cond["type_embed"],
            use_gist_gate=cond["gate"],
            load_two_lane_ckpt=cond["load_ckpt"],
            ckpt_override=cli_args.checkpoint if cond["load_ckpt"] else None,
            lora_rank=cli_args.lora_rank if cond["load_ckpt"] else 0,
        )
        model.eval()
        if cond["dropout"]:
            model.set_memory_dropout(cond["dropout"])

        for i, probe in enumerate(probes):
            prefix_ids = probe["prefix_ids"]
            q_ids = probe["question_ids"]
            a_ids = probe["teacher_answer_ids"]

            acc, lp = eval_probe_haste(model, prefix_ids, q_ids, a_ids, device)
            per_probe[i][name] = {"acc": acc, "lp": lp}

            if (i + 1) % 50 == 0:
                logger.info(f"  {name}: {i+1}/{len(probes)} ({time.time()-t0:.0f}s)")

        model.set_memory_dropout(None)
        del model
        torch.cuda.empty_cache()
        logger.info(f"  {name} done in {time.time()-t0:.0f}s")

    # --- Analysis ---
    logger.info(f"\n{'='*80}")
    logger.info("RESULTS — FULL CACHE (n=%d)" % len(probes))
    logger.info(f"{'='*80}")

    # Aggregate by condition
    all_cond_names = ["truncation", "full_context"] + [c["name"] for c in conditions]
    logger.info(f"\n{'Condition':<28} {'Acc':>7} {'LP':>8} {'LP CI':>22}  {'vs Trunc':>9} {'vs Full':>9}")
    logger.info("-" * 90)

    for cname in all_cond_names:
        accs = [p[cname]["acc"] for p in per_probe if cname in p]
        lps = [p[cname]["lp"] for p in per_probe if cname in p]

        # Paired deltas
        deltas_trunc = []
        deltas_full = []
        for p in per_probe:
            if cname in p and "truncation" in p and "full_context" in p:
                deltas_trunc.append(p[cname]["lp"] - p["truncation"]["lp"])
                deltas_full.append(p[cname]["lp"] - p["full_context"]["lp"])

        mean_acc = np.mean(accs) if accs else 0
        mean_lp = np.mean(lps) if lps else 0
        ci = bootstrap_ci(lps) if lps else (0, 0)
        dt = np.mean(deltas_trunc) if deltas_trunc else 0
        df = np.mean(deltas_full) if deltas_full else 0

        logger.info(f"{cname:<28} {mean_acc:>7.4f} {mean_lp:>8.4f} [{ci[0]:>8.4f}, {ci[1]:>8.4f}]  {dt:>+9.4f} {df:>+9.4f}")

    # Break down by probe type
    probe_types = sorted(set(p["probe_type"] for p in per_probe))
    for ptype in probe_types:
        type_probes = [p for p in per_probe if p["probe_type"] == ptype]
        n = len(type_probes)
        logger.info(f"\n--- {ptype} (n={n}) ---")
        logger.info(f"{'Condition':<28} {'Acc':>7} {'LP':>8}  {'vs Trunc':>9} {'vs Full':>9}")

        for cname in all_cond_names:
            accs = [p[cname]["acc"] for p in type_probes if cname in p]
            lps = [p[cname]["lp"] for p in type_probes if cname in p]
            dt = [p[cname]["lp"] - p["truncation"]["lp"] for p in type_probes if cname in p and "truncation" in p]
            df = [p[cname]["lp"] - p["full_context"]["lp"] for p in type_probes if cname in p and "full_context" in p]

            mean_acc = np.mean(accs) if accs else 0
            mean_lp = np.mean(lps) if lps else 0
            mean_dt = np.mean(dt) if dt else 0
            mean_df = np.mean(df) if df else 0
            logger.info(f"{cname:<28} {mean_acc:>7.4f} {mean_lp:>8.4f}  {mean_dt:>+9.4f} {mean_df:>+9.4f}")

    # Paired significance: both_lanes vs fact_only_remove
    bl_lps = [p["both_lanes"]["lp"] for p in per_probe if "both_lanes" in p]
    fr_lps = [p["fact_only_remove"]["lp"] for p in per_probe if "fact_only_remove" in p]
    paired_diff = [b - f for b, f in zip(bl_lps, fr_lps)]
    if paired_diff:
        mean_d = np.mean(paired_diff)
        ci_d = bootstrap_ci(paired_diff)
        logger.info(f"\nPaired: both_lanes - fact_only_remove LP = {mean_d:+.4f}  CI [{ci_d[0]:+.4f}, {ci_d[1]:+.4f}]")

    # Save full per-probe results
    out_name = f"paper_results_gist_full_cache{cli_args.output_suffix}.json"
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), out_name)
    with open(out_path, "w") as f:
        json.dump({
            "n_probes": len(probes),
            "per_probe": per_probe,
            "conditions": [c["name"] for c in conditions],
        }, f, indent=2)
    logger.info(f"\nFull per-probe results saved to {out_path}")


if __name__ == "__main__":
    main()
