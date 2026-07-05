#!/usr/bin/env python3
"""M0c: regenerate paper_results_haste_eager.json in the paper-grade artifact format.

The legacy file has flat aggregates and NO `_meta`/`per_trial`, so it fails
`verify_paper_artifact.py`. This re-runs the eager-backend HASTE NIAH+PPL comparison
(reusing `scripts/eval_haste_eager` build/eval), emits a flat `per_trial` NIAH array (with
decoded predictions) + a DEC9-complete `_meta` via `evaluation.paper_artifact.write_artifact`,
and carries PPL/raw as `extra_top_level`. NIAH EM is the scored metric; PPL is provenance.

Run (fenhabbanis, ml env), behind the GPU lock:
    flock -w 36000 .overnight_gpu.lock /home/andbu/miniconda3/envs/ml/bin/python \
        scripts/restamp_haste_eager.py --niah-trials 5 --ppl-seqs 50 --out paper_results_haste_eager.json --force
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from evaluation.niah_trials import load_pg19_docs, generate_niah_trials, generate_ppl_sequences
from evaluation.paper_artifact import write_artifact, git_commit, now_iso, resolve_out_path
from scripts.eval_haste_eager import (
    CHUNK_SIZE, NIAH_CONTEXT_LENGTHS, NIAH_DEPTHS,
    load_base_model, build_haste, eval_ppl_haste, eval_ppl_raw, eval_ppl_trunc,
)


@torch.no_grad()
def _niah_pred(model, trial, device, tokenizer):
    """HASTE NIAH eval returning (em, prediction_str, gold_str) — decodes the argmax answer tokens."""
    full_ids = trial["full_ids"]; answer_ids = trial["answer_ids"]
    sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = sequence.shape[1]
    state = model.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None
    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    for c in range(num_prefix):
        chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c, retained_ids=ret_ids, retained_positions=ret_pos)
        ch = model._extract_hidden_states(chunk)
        ni, np_, ns = model.token_retainer.score_and_select(
            chunk, chunk_start_pos=c * CHUNK_SIZE, logits=logits, loss_mask=loss_mask,
            hidden_states=ch, state=state, needle_positions=trial["needle_pos"])
        ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(ret_ids, ret_pos, ret_sc, ni, np_, ns)
    last_start = num_prefix * CHUNK_SIZE
    last_chunk = sequence[:, last_start:]
    logits, _, loss_mask = model.forward_chunk(
        last_chunk, state, chunk_idx=num_prefix, retained_ids=ret_ids, retained_positions=ret_pos)
    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    real_logits = logits[0, chunk_positions[:last_chunk.shape[1]], :]
    n_ans = len(answer_ids)
    pred_ids = [int(real_logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()) for j in range(n_ans)]
    em = int(pred_ids == list(answer_ids))
    return em, tokenizer.decode(pred_ids), tokenizer.decode(answer_ids)


@torch.no_grad()
def _niah_raw_pred(base_model, trial, device, tokenizer, truncate=False):
    full_ids = trial["full_ids"]; answer_ids = trial["answer_ids"]
    ids = full_ids[-CHUNK_SIZE:] if truncate else full_ids
    if not truncate and len(ids) > 32768:
        return None
    seq = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    logits = base_model(input_ids=seq).logits[0]
    n_ans = len(answer_ids)
    pred_ids = [int(logits[-(n_ans - j) - 1, :].argmax(dim=-1).item()) for j in range(n_ans)]
    return int(pred_ids == list(answer_ids)), tokenizer.decode(pred_ids), tokenizer.decode(answer_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--niah-trials", type=int, default=5)
    ap.add_argument("--ppl-seqs", type=int, default=50)
    ap.add_argument("--num-docs", type=int, default=50)
    ap.add_argument("--out", type=str, default="paper_results_haste_eager.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.niah_trials, args.ppl_seqs, args.num_docs = 1, 4, 10
        if args.out == "paper_results_haste_eager.json":
            args.out = "paper_results_haste_eager_SMOKE.json"

    out_path = resolve_out_path(args.out, args.force)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    docs = load_pg19_docs(tok, num_docs=args.num_docs, split="test")
    niah = generate_niah_trials(docs, tok, seed=SEED + 42, n_per=args.niah_trials,
                                context_lengths=NIAH_CONTEXT_LENGTHS, depths=NIAH_DEPTHS)
    ppl = generate_ppl_sequences(docs, seed=SEED + 99, n_seqs=args.ppl_seqs, total_tokens=CHUNK_SIZE * 5)

    lora_ckpt = os.path.join(ROOT, "checkpoints", f"two_lane_lora_r{args.rank}.pt")
    clean_ckpt = os.path.join(ROOT, "checkpoints", "two_lane_clean_dropout.pt")
    conditions = [
        {"name": "lora_both", "ckpt": lora_ckpt, "lora": args.rank, "two_lane": True},
        {"name": "clean_both", "ckpt": clean_ckpt, "lora": 0, "two_lane": True},
        {"name": "baseline_retention", "ckpt": None, "lora": 0, "two_lane": False},
    ]

    t0 = time.time()
    per_trial = []
    ppl_block = {}
    idx = 0

    def corpus(trial):
        return {"dataset_id": "pg19", "split": "test", "background": "pg19",
                "selection_key": f"d{trial['doc_idx']}_c{trial['ctx_len']}_dep{trial['depth']}"}

    for cond in conditions:
        base = load_base_model(device, dtype)
        model = build_haste(base, device, dtype, tok, ckpt_path=cond["ckpt"],
                            lora_rank=cond["lora"], use_two_lane=cond["two_lane"])
        for t in niah:
            em, pred, gold = _niah_pred(model, t, device, tok)
            per_trial.append({
                "trial_index": idx, "task": "niah", "condition": cond["name"], "ctx_len": t["ctx_len"],
                "gold": gold, "prediction": pred, "score": em, "metric": "exact_match",
                "corpus": corpus(t), "seed": SEED + 42})
            idx += 1
        losses = [eval_ppl_haste(model, s, device) for s in ppl]
        ppl_block[cond["name"]] = {"mean_loss": round(float(np.mean(losses)), 4),
                                   "perplexity": round(float(np.exp(np.mean(losses))), 2), "n": len(losses)}
        del model, base; torch.cuda.empty_cache()

    # raw baselines (eager)
    base = load_base_model(device, dtype)
    for label, trunc in (("raw_full_context", False), ("raw_truncation", True)):
        for t in niah:
            r = _niah_raw_pred(base, t, device, tok, truncate=trunc)
            if r is None:
                continue
            em, pred, gold = r
            per_trial.append({
                "trial_index": idx, "task": "niah", "condition": label, "ctx_len": t["ctx_len"],
                "gold": gold, "prediction": pred, "score": em, "metric": "exact_match",
                "corpus": corpus(t), "seed": SEED + 42})
            idx += 1
        losses = ([eval_ppl_raw(base, s, device) for s in ppl] if not trunc
                  else [eval_ppl_trunc(base, s, device) for s in ppl])
        ppl_block[label] = {"mean_loss": round(float(np.mean(losses)), 4),
                            "perplexity": round(float(np.exp(np.mean(losses))), 2), "n": len(losses)}
    del base; torch.cuda.empty_cache()

    conds = sorted({r["condition"] for r in per_trial})
    meta = {
        "experiment": "M0c re-stamp: HASTE eager-backend NIAH+PPL (paper-artifact format; O5 hygiene)",
        "git_commit": git_commit(), "timestamp": now_iso(),
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "backends": {c: "eager" for c in conds},
        "seeds": [SEED + 42], "trial_generator": "evaluation.niah_trials",
        "corpus": {"dataset_id": "pg19", "split": "test", "background": "pg19"},
        "budgets": {"haste_k_retained": 256, "state_tokens": 64},
        "checkpoints": {"lora_both": f"two_lane_lora_r{args.rank}.pt", "clean_both": "two_lane_clean_dropout.pt"},
        "cli_args": vars(args), "elapsed_sec": round(time.time() - t0, 1),
        "note": "NIAH EM is the scored per_trial metric; PPL/raw carried as extra_top_level provenance. "
                "Eager backend (matches the KV-baseline backend); PPL not cross-backend-compared (DEC4).",
    }
    write_artifact(out_path, per_trial, meta, group_keys=("ctx_len",),
                   extra_top_level={"attention_impl": "eager", "ppl": ppl_block})
    print(f"wrote {out_path}: {len(per_trial)} per_trial NIAH records, {len(conds)} conditions "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
