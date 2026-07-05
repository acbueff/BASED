#!/usr/bin/env python3
"""
P2: Controlled selector-swap ablation.

Tests whether HASTE's learned selector is the reason it preserves exact facts,
by swapping in attention-heuristic selectors (SnapKV-style, H2O-style) while
keeping re-encoding, injection, and the LoRA checkpoint fixed.

Attention scores are computed from a SEPARATE diagnostic base-model forward pass
(eager, output_attentions=True). The actual HASTE evaluation runs under SDPA
as normal. This avoids backend contamination.

Reports: NIAH EM, needle-retention diagnostics, PPL/context recovery.

Usage:
    python scripts/eval_selector_swap.py [--niah-trials 5] [--ppl-seqs 50]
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

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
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


# ── Attention-based scoring (separate diagnostic pass) ──

@torch.no_grad()
def compute_chunked_attn_scores(base_model_eager, prefix_ids, device, method="snapkv"):
    """Compute attention scores per chunk independently to match HASTE's streaming.

    Each chunk is scored in isolation (2048 tokens) to avoid O(n^2) memory from
    full-context attention matrices. For a 16K context, full attention would need
    ~138 GB across 28 layers — impossible even on 96 GB.

    Returns a list of (1, CHUNK_SIZE) score tensors, one per chunk.
    """
    n_chunks = len(prefix_ids) // CHUNK_SIZE
    chunk_scores = []

    for c in range(n_chunks):
        start = c * CHUNK_SIZE
        end = (c + 1) * CHUNK_SIZE
        chunk_ids = prefix_ids[start:end]

        seq = torch.tensor(chunk_ids, dtype=torch.long, device=device).unsqueeze(0)
        outputs = base_model_eager(input_ids=seq, output_attentions=True)
        attentions = outputs.attentions  # tuple of (1, heads, C, C)

        if method == "snapkv":
            obs_window = min(128, CHUNK_SIZE)
            scoring_layers = min(2, len(attentions))
            scores = torch.zeros(CHUNK_SIZE, device=device)
            for attn in attentions[-scoring_layers:]:
                obs = attn[0, :, -obs_window:, :]  # (heads, obs, C)
                scores += obs.mean(dim=0).mean(dim=0)
            scores /= scoring_layers
            chunk_scores.append(scores.unsqueeze(0))

        elif method == "h2o":
            scores = torch.zeros(CHUNK_SIZE, device=device)
            for attn in attentions:
                per_pos = attn[0].sum(dim=0).sum(dim=0)  # (C,) cumulative received
                scores += per_pos
            chunk_scores.append(scores.unsqueeze(0))

        del outputs, attentions
        torch.cuda.empty_cache()

    return chunk_scores


# ── Query-state pooling (M0 plumbing for the A1 query-conditioned head) ──

def _scorer_query_mode(model):
    """query_mode of the loaded learned scorer ('none' if query-blind / absent).

    Used to gate h_q computation: the ratified F21/O11 panels load the query-blind
    clean.pt scorer (query_mode absent → 'none'), so they skip h_q entirely and
    reproduce byte-identically. The A1 head (M3) sets query_mode → h_q is pooled.
    """
    retainer = getattr(model, "token_retainer", None)
    scorer = getattr(retainer, "learned_scorer", None) if retainer is not None else None
    return getattr(scorer, "query_mode", "none")


@torch.no_grad()
def pool_query_hidden(model, probe_ids, device):
    """Pool a single query state h_q (1, 1, D) from the probe/question tokens.

    Mean-pools the frozen extraction-layer hidden states of the probe (the SAME
    extraction path the chunk hidden states use), so the A1 query-conditioned scorer
    can condition selection on the query. The re-encoded fact cache does NOT depend on
    h_q (only score+gather does), so cross-query cache reuse is preserved.
    """
    if probe_ids is None or len(probe_ids) == 0:
        return None
    probe = torch.tensor(probe_ids, dtype=torch.long, device=device).unsqueeze(0)
    h = model._extract_hidden_states(probe)        # (1, P, D)
    return h.mean(dim=1, keepdim=True)             # (1, 1, D)


# ── Model loading ──

def load_base_model(device, dtype, eager=False):
    kwargs = dict(
        cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    )
    if eager:
        kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **kwargs).to(device)
    model.eval()
    return model


def build_haste(base_model, device, dtype, tokenizer, ckpt_path, lora_rank=0,
                strategy="learned", k=256, m=64, scorer_ckpt=None):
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

    if strategy == "learned":
        import hashlib

        def _sha(p):
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            return h.hexdigest()

        clean_path = os.path.join(ROOT, "checkpoints", "learned_token_scorer_clean.pt")
        if scorer_ckpt:
            scorer_path = scorer_ckpt if os.path.isabs(scorer_ckpt) else os.path.join(ROOT, "checkpoints", scorer_ckpt)
        else:
            scorer_path = clean_path
        loaded_sha = _sha(scorer_path)
        # Fail-closed checkpoint identity (O11, REQ §3(iv)): a generic-supervised arm passes an explicit
        # scorer_ckpt override; it must NOT be byte-identical to the needle clean.pt, or it would forge a
        # false PARITY ("EM_generic == EM_learned from a wiring bug"). Raise, never warn.
        if scorer_ckpt and os.path.exists(clean_path) and loaded_sha == _sha(clean_path):
            raise RuntimeError(
                f"O11 REFUSING to run: override scorer '{scorer_ckpt}' is byte-identical to the needle "
                f"clean.pt (sha {loaded_sha[:12]}). A generic arm loading the needle scorer would forge "
                f"PARITY — see REQ §3(iv).")
        logger.info(f"  scorer: {os.path.basename(scorer_path)} sha={loaded_sha[:12]}"
                    + (" [O11 override ≠ clean.pt]" if scorer_ckpt else ""))
        # Construct with the feature_mode + query_mode IMPLIED by the state_dict (M3b T3-4, single source
        # of truth LearnedTokenScorer.from_state_dict) so the A1 head (in_dim 3073) / F32 surprise head
        # (1537) load with the right arch and _scorer_query_mode reads 'query'; clean.pt round-trips.
        sd = torch.load(scorer_path, map_location="cpu", weights_only=True)
        scorer = LearnedTokenScorer.from_state_dict(sd, hidden_dim=1536, bottleneck=256)
        scorer = scorer.to(device=device, dtype=dtype).eval()
        if scorer.query_mode != "none":
            logger.info(f"  scorer query_mode={scorer.query_mode} (A1) — h_q will be pooled at eval/gate")
    else:
        scorer = None

    retainer = TokenRetainer(max_retained=k, strategy=strategy)
    retainer._tokenizer = tokenizer
    if scorer is not None:
        retainer.learned_scorer = scorer
    haste.token_retainer = retainer
    haste.reencode_retained = True
    haste.reencode_layers = 14

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    if ckpt_path:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = haste.load_state_dict(state_dict, strict=False)
        logger.info(f"  Loaded {os.path.basename(ckpt_path)}: {len(state_dict)} keys, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")

    haste.eval()
    return haste


# ── Evaluation with needle-retention diagnostics ──

@torch.no_grad()
def eval_niah_with_diagnostics(model, trial, device, attn_chunk_scores=None, h_q_override=None):
    """Run NIAH trial. Returns (exact_match, diagnostics_dict).

    If attn_chunk_scores is provided, uses those as external scores for
    the token retainer (overriding the retainer's internal scoring).

    h_q_override (M3b T3-3 isolator arms): None → pool h_q from trial['probe_ids'] (the standard A1
    path). An explicit (1,1,D) tensor → use it verbatim as the query state: ZEROS (the T1-4c byte-identity
    safety probe) or a random_other chunk's pooled h_q (the T3-1 capacity-clean verdict contrast). Applied
    ONLY when the scorer is query-aware (a query-blind scorer ignores h_q regardless). De-identification
    (T1-1) is a TRIAL-level transform of probe_ids, NOT an override — it flows through the standard pool.
    """
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    needle_start, needle_end = trial["needle_pos"]
    needle_positions = set(range(needle_start, needle_end))

    sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = sequence.shape[1]
    state = model.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None

    # M0 plumbing: pool a query state h_q from the probe once per trial and thread it into
    # selection. Gated on query-awareness so the query-blind clean.pt arms skip it and the
    # ratified F21/O11 panels reproduce byte-identically; the A1 head (M3) consumes it.
    query_hidden = None
    if has_retainer and _scorer_query_mode(model) != "none":
        if h_q_override is not None:                                # T3-3: zeros safety-probe / random_other verdict arm
            query_hidden = h_q_override.to(device)
        else:
            query_hidden = pool_query_hidden(model, trial.get("probe_ids"), device)

    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    retained_doc_positions = set()

    for c in range(num_prefix):
        chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        if has_retainer:
            if attn_chunk_scores is not None and c < len(attn_chunk_scores):
                scores = attn_chunk_scores[c].to(device)
                if scores.shape[1] != chunk.shape[1]:
                    scores = scores[:, :chunk.shape[1]]
                ni, np_, ns = model.token_retainer.select_tokens(
                    chunk, scores, c * CHUNK_SIZE)
            else:
                needs_h = model.token_retainer.strategy in (
                    "learned", "recon_error", "state_dissim", "span_recon",
                    "leverage", "passage_anomaly",
                )
                ch = model._extract_hidden_states(chunk) if needs_h else None
                ni, np_, ns = model.token_retainer.score_and_select(
                    chunk, chunk_start_pos=c * CHUNK_SIZE,
                    logits=logits, loss_mask=loss_mask,
                    hidden_states=ch, state=state,
                    needle_positions=trial["needle_pos"],
                    query_hidden=query_hidden,
                )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    # Track which positions survived
    if ret_pos is not None:
        retained_doc_positions = set(ret_pos[0].cpu().tolist())

    # Needle diagnostics
    needle_tokens_total = needle_end - needle_start
    retained_needle = retained_doc_positions & needle_positions
    needle_tokens_retained = len(retained_needle)
    any_retained = needle_tokens_retained > 0
    full_retained = needle_tokens_retained == needle_tokens_total
    frac_retained = needle_tokens_retained / max(1, needle_tokens_total)

    # Run last chunk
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
    exact_match = int(n_correct == n_ans)

    diag = {
        "any_needle_retained": any_retained,
        "full_needle_retained": full_retained,
        "needle_retention_frac": frac_retained,
        "needle_tokens_total": needle_tokens_total,
        "needle_tokens_retained": needle_tokens_retained,
        "cache_size_final": ret_pos.shape[1] if ret_pos is not None else 0,
    }

    return exact_match, diag


@torch.no_grad()
def eval_ppl_haste(model, seq_ids, device, attn_chunk_scores=None):
    """PPL on last chunk after HASTE prefix processing."""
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
            if attn_chunk_scores is not None and k < len(attn_chunk_scores):
                scores = attn_chunk_scores[k].to(device)
                if scores.shape[1] != chunk.shape[1]:
                    scores = scores[:, :chunk.shape[1]]
                ni, np_, ns = model.token_retainer.select_tokens(
                    chunk, scores, k * CHUNK_SIZE)
            else:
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
def eval_ppl_trunc(base_model, seq_ids, device):
    trunc = seq_ids[-CHUNK_SIZE:]
    input_t = torch.tensor(trunc, dtype=torch.long, device=device).unsqueeze(0)
    outputs = base_model(input_ids=input_t)
    logits = outputs.logits[0]
    loss = F.cross_entropy(logits[:-1].float(), input_t[0, 1:], reduction='mean')
    return loss.item()


@torch.no_grad()
def eval_ppl_raw(base_model, seq_ids, device):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--niah-trials", type=int, default=5)
    parser.add_argument("--ppl-seqs", type=int, default=50)
    parser.add_argument("--lora-rank", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading PG19 documents...")
    docs = load_pg19_docs(tokenizer, num_docs=50)
    logger.info(f"Loaded {len(docs)} documents")

    niah_trials = generate_niah_trials(
        docs, tokenizer, seed=SEED + 42, n_per=args.niah_trials,
        context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS,
    )
    logger.info(f"Generated {len(niah_trials)} NIAH trials")

    ppl_seqs = generate_ppl_sequences(
        docs, seed=SEED + 99, n_seqs=args.ppl_seqs,
        total_tokens=CHUNK_SIZE * (NUM_CHUNKS + 1),
    )
    logger.info(f"Generated {len(ppl_seqs)} PPL sequences")

    lora_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_lora_r{args.lora_rank}.pt")

    # ── Precompute attention scores for all NIAH trials and PPL sequences ──
    # Uses a separate eager base model; freed before HASTE runs.
    logger.info("Loading eager base model for attention-score computation...")
    base_eager = load_base_model(device, dtype, eager=True)

    logger.info("Precomputing SnapKV attention scores for NIAH trials...")
    niah_snapkv_scores = []
    for i, trial in enumerate(niah_trials):
        prefix_end = max(0, (len(trial["full_ids"]) - CHUNK_SIZE) // CHUNK_SIZE) * CHUNK_SIZE
        prefix = trial["full_ids"][:prefix_end]
        if len(prefix) > 0:
            scores = compute_chunked_attn_scores(base_eager, prefix, device, method="snapkv")
        else:
            scores = []
        niah_snapkv_scores.append(scores)
        if (i + 1) % 25 == 0:
            logger.info(f"  SnapKV NIAH scores: {i+1}/{len(niah_trials)}")

    logger.info("Precomputing H2O attention scores for NIAH trials...")
    niah_h2o_scores = []
    for i, trial in enumerate(niah_trials):
        prefix_end = max(0, (len(trial["full_ids"]) - CHUNK_SIZE) // CHUNK_SIZE) * CHUNK_SIZE
        prefix = trial["full_ids"][:prefix_end]
        if len(prefix) > 0:
            scores = compute_chunked_attn_scores(base_eager, prefix, device, method="h2o")
        else:
            scores = []
        niah_h2o_scores.append(scores)
        if (i + 1) % 25 == 0:
            logger.info(f"  H2O NIAH scores: {i+1}/{len(niah_trials)}")

    logger.info("Precomputing attention scores for PPL sequences...")
    ppl_snapkv_scores = []
    ppl_h2o_scores = []
    for i, seq in enumerate(ppl_seqs):
        n_chunks = len(seq) // CHUNK_SIZE
        prefix = seq[:(n_chunks - 1) * CHUNK_SIZE]
        if len(prefix) > 0:
            ppl_snapkv_scores.append(
                compute_chunked_attn_scores(base_eager, prefix, device, method="snapkv"))
            ppl_h2o_scores.append(
                compute_chunked_attn_scores(base_eager, prefix, device, method="h2o"))
        else:
            ppl_snapkv_scores.append([])
            ppl_h2o_scores.append([])
        if (i + 1) % 10 == 0:
            logger.info(f"  PPL attn scores: {i+1}/{len(ppl_seqs)}")

    del base_eager
    torch.cuda.empty_cache()
    logger.info("Eager model freed.")

    # Raw baselines under SDPA (same backend as all HASTE conditions)
    logger.info("Computing raw PPL baselines (SDPA)...")
    base_sdpa = load_base_model(device, dtype, eager=False)
    raw_full_losses = [eval_ppl_raw(base_sdpa, seq, device) for seq in ppl_seqs]
    raw_trunc_losses = [eval_ppl_trunc(base_sdpa, seq, device) for seq in ppl_seqs]
    del base_sdpa
    torch.cuda.empty_cache()
    logger.info("Raw baselines done.")

    # ── Define selector conditions ──
    # All use the same LoRA checkpoint, same re-encoding, same injection.
    # Only the token selection strategy differs.
    conditions = [
        {"name": "learned", "strategy": "learned", "attn_method": None},
        {"name": "attn_snapkv", "strategy": "external_scores", "attn_method": "snapkv"},
        {"name": "attn_h2o", "strategy": "external_scores", "attn_method": "h2o"},
        {"name": "recent", "strategy": "recent", "attn_method": None},
        {"name": "random", "strategy": "random", "attn_method": None},
        {"name": "uniform", "strategy": "uniform", "attn_method": None},
        {"name": "oracle", "strategy": "oracle", "attn_method": None},
    ]

    results = {}

    for cond in conditions:
        name = cond["name"]
        strategy = cond["strategy"]
        attn_method = cond["attn_method"]

        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating selector: {name}")

        # Fresh base model per condition to avoid contamination
        base_model = load_base_model(device, dtype)

        # For external_scores/recent: scores come from outside, so build with
        # a placeholder strategy. Only "learned" needs the scorer loaded.
        build_strategy = strategy
        if strategy in ("external_scores", "recent"):
            build_strategy = "random"

        model = build_haste(
            base_model, device, dtype, tokenizer,
            ckpt_path=lora_ckpt, lora_rank=args.lora_rank,
            strategy=build_strategy,
        )

        # Override strategy so select_tokens uses top-k (not "uniform" stride)
        if strategy in ("external_scores", "recent"):
            model.token_retainer.strategy = strategy

        # NIAH with diagnostics
        t0 = time.time()
        niah_scores = []
        all_diags = []

        for i, trial in enumerate(niah_trials):
            if attn_method == "snapkv":
                attn_scores = niah_snapkv_scores[i]
            elif attn_method == "h2o":
                attn_scores = niah_h2o_scores[i]
            elif strategy == "recent":
                # Generate recency scores: higher position = higher score
                prefix_end = max(0, (len(trial["full_ids"]) - CHUNK_SIZE) // CHUNK_SIZE) * CHUNK_SIZE
                n_prefix_chunks = prefix_end // CHUNK_SIZE
                attn_scores = []
                for c in range(n_prefix_chunks):
                    pos_scores = torch.arange(
                        c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE,
                        dtype=torch.float, device=device
                    ).unsqueeze(0)
                    attn_scores.append(pos_scores)
            else:
                attn_scores = None

            em, diag = eval_niah_with_diagnostics(model, trial, device, attn_scores)
            niah_scores.append(em)
            all_diags.append(diag)

        niah_time = time.time() - t0

        by_len = defaultdict(list)
        for trial, score in zip(niah_trials, niah_scores):
            by_len[trial["ctx_len"]].append(score)

        niah_result = {
            "overall": round(np.mean(niah_scores), 4),
            "ci": list(bootstrap_ci(niah_scores)),
            "n": len(niah_scores),
        }
        for cl, sc in sorted(by_len.items()):
            niah_result[f"niah_{cl // 1024}k"] = round(np.mean(sc), 4)

        # Aggregate needle diagnostics
        any_retained = np.mean([d["any_needle_retained"] for d in all_diags])
        full_retained = np.mean([d["full_needle_retained"] for d in all_diags])
        mean_frac = np.mean([d["needle_retention_frac"] for d in all_diags])
        mean_toks = np.mean([d["needle_tokens_retained"] for d in all_diags])

        needle_diag = {
            "any_retained_pct": round(any_retained * 100, 1),
            "full_retained_pct": round(full_retained * 100, 1),
            "mean_retention_frac": round(mean_frac, 4),
            "mean_tokens_retained": round(mean_toks, 2),
        }

        # PPL
        t0 = time.time()
        ppl_losses = []
        for i, seq in enumerate(ppl_seqs):
            if attn_method == "snapkv":
                ppl_attn = ppl_snapkv_scores[i]
            elif attn_method == "h2o":
                ppl_attn = ppl_h2o_scores[i]
            elif strategy == "recent":
                n_chunks = len(seq) // CHUNK_SIZE
                ppl_attn = []
                for c in range(n_chunks - 1):
                    pos_scores = torch.arange(
                        c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE,
                        dtype=torch.float, device=device
                    ).unsqueeze(0)
                    ppl_attn.append(pos_scores)
            else:
                ppl_attn = None
            ppl_losses.append(eval_ppl_haste(model, seq, device, ppl_attn))
        ppl_time = time.time() - t0

        ppl_result = {
            "mean_loss": round(np.mean(ppl_losses), 4),
            "std": round(np.std(ppl_losses), 4),
            "perplexity": round(np.exp(np.mean(ppl_losses)), 2),
            "ci": list(bootstrap_ci(ppl_losses)),
            "n": len(ppl_losses),
        }

        results[name] = {
            "niah": niah_result,
            "needle_diagnostics": needle_diag,
            "ppl": ppl_result,
        }

        logger.info(f"  NIAH: {niah_result['overall']:.3f} "
                     f"4k={niah_result.get('niah_4k', 0):.3f} "
                     f"8k={niah_result.get('niah_8k', 0):.3f} "
                     f"16k={niah_result.get('niah_16k', 0):.3f} "
                     f"({niah_time:.0f}s)")
        logger.info(f"  Needle: any={needle_diag['any_retained_pct']:.1f}% "
                     f"full={needle_diag['full_retained_pct']:.1f}% "
                     f"frac={needle_diag['mean_retention_frac']:.3f}")
        logger.info(f"  PPL: loss={ppl_result['mean_loss']:.4f} "
                     f"ppl={ppl_result['perplexity']:.2f} ({ppl_time:.0f}s)")

        del model, base_model
        torch.cuda.empty_cache()

    # Add raw baselines
    results["raw_full_context"] = {
        "ppl": {
            "mean_loss": round(np.mean(raw_full_losses), 4),
            "perplexity": round(np.exp(np.mean(raw_full_losses)), 2),
        }
    }
    results["raw_truncation"] = {
        "ppl": {
            "mean_loss": round(np.mean(raw_trunc_losses), 4),
            "perplexity": round(np.exp(np.mean(raw_trunc_losses)), 2),
        }
    }

    # Summary table
    logger.info(f"\n{'='*80}")
    logger.info(f"SELECTOR-SWAP ABLATION — All conditions use LoRA r{args.lora_rank} checkpoint")
    logger.info(f"{'='*80}")
    logger.info(f"{'Selector':<16} {'NIAH':>6} {'4K':>6} {'8K':>6} {'16K':>6} "
                 f"{'Needle%':>8} {'Full%':>6} {'PPL':>8} {'Loss':>8}")
    logger.info("-" * 85)

    for name in ["learned", "attn_snapkv", "attn_h2o", "recent", "random", "uniform", "oracle"]:
        if name not in results:
            continue
        r = results[name]
        n = r["niah"]
        nd = r["needle_diagnostics"]
        p = r["ppl"]
        logger.info(f"{name:<16} {n['overall']:>6.3f} "
                     f"{n.get('niah_4k', 0):>6.3f} {n.get('niah_8k', 0):>6.3f} "
                     f"{n.get('niah_16k', 0):>6.3f} "
                     f"{nd['any_retained_pct']:>7.1f}% {nd['full_retained_pct']:>5.1f}% "
                     f"{p['perplexity']:>8.2f} {p['mean_loss']:>8.4f}")

    for name in ["raw_full_context", "raw_truncation"]:
        p = results[name]["ppl"]
        logger.info(f"{name:<16} {'—':>6} {'—':>6} {'—':>6} {'—':>6} "
                     f"{'—':>8} {'—':>6} "
                     f"{p['perplexity']:>8.2f} {p['mean_loss']:>8.4f}")

    # Context recovery
    trunc_loss = np.mean(raw_trunc_losses)
    full_loss = np.mean(raw_full_losses)
    denom = trunc_loss - full_loss
    if abs(denom) > 1e-6:
        logger.info(f"\nContext Recovery (within SDPA backend):")
        for name in ["learned", "attn_snapkv", "attn_h2o", "recent", "random", "uniform", "oracle"]:
            if name not in results:
                continue
            method_loss = results[name]["ppl"]["mean_loss"]
            cr = (trunc_loss - method_loss) / denom
            results[name]["ppl"]["context_recovery"] = round(cr, 4)
            logger.info(f"  {name:<16}: CR = {cr:+.1%}")

    results["_meta"] = {
        "backend": "eager",
        "attn_implementation": "eager",
        "lora_rank": args.lora_rank,
        "niah_trials_per_cell": args.niah_trials,
        "ppl_seqs": args.ppl_seqs,
        "niah_seed": SEED + 42,
        "ppl_seed": SEED + 99,
        "trial_generator": "evaluation.niah_trials",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path = os.path.join(ROOT, "paper_results_selector_swap.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
