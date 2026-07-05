#!/usr/bin/env python3
"""M0b: honest throughput re-measurement — HASTE vs FlashAttention FULL-attention.

The legacy 0.636× (F20, evaluation/proxy._measure_throughput) compared HASTE over the FULL
sequence against a base forward TRUNCATED to a single 2048 chunk (proxy.py:53), so the base
never paid the Θ(N²) prefill cost — it UNDER-measured HASTE's relative standing. This script
re-measures the predeclared protocol (REQ_2026-06-26_01 R2 / methods-opus-MINOR-3, code-MINOR-3):

  - Base = full-attention forward over the FULL sequence length L (the Θ(N²) prefill), same
    backend (SDPA / FlashAttention-backed on Blackwell) as HASTE — a fair, within-backend
    comparison (DEC4: never mix backends).
  - HASTE = chunked compress (⌈L/chunk⌉ × forward_chunk + select + merge) + final read.
  - Reported per length L ∈ {4096, 8192, 16384(, 32768)}: base/HASTE tokens-per-second, the
    ratio (HASTE/base), and TTFT (prefill wall time). n_runs timed + warmup, cuda.synchronize,
    batch=1, bf16. A ratio ≥ 1.0 at L means HASTE is at least as fast as full attention at L.

Honest framing (Y5): HASTE pays one fused full-length read + a Θ(k²) re-encode; full attention
pays Θ(L²). The ratio is expected to cross 1.0 as L grows (the Θ(N²) base dominates).

Run (fenhabbanis, ml env), behind the GPU lock:
    flock -w 36000 .overnight_gpu.lock /home/andbu/miniconda3/envs/ml/bin/python \
        scripts/measure_throughput_v2.py --out paper_results_throughput_v2.json
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION
from evaluation.paper_artifact import git_commit, now_iso, resolve_out_path
from scripts.eval_selector_swap import CHUNK_SIZE, build_haste


def _load_base(device, dtype, attn_impl):
    m = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation=attn_impl,
    ).to(device)
    m.eval()
    return m


@torch.no_grad()
def _time_base_full(base, ids, n_runs, warmup, device):
    """Full-attention forward over the FULL sequence (the Θ(N²) prefill / TTFT)."""
    for _ in range(warmup):
        base(input_ids=ids)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        base(input_ids=ids)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs


@torch.no_grad()
def _time_haste(model, ids, n_runs, warmup, device):
    """HASTE chunked compress + final read over the same full sequence."""
    L = ids.shape[1]
    chunk = model.chunk_size
    n_chunks = L // chunk

    def _one():
        state = model.init_state(batch_size=1, device=str(device))
        ret_ids = ret_pos = ret_sc = None
        for c in range(n_chunks):
            ck = ids[:, c * chunk:(c + 1) * chunk]
            logits, state, loss_mask = model.forward_chunk(
                ck, state, chunk_idx=c, retained_ids=ret_ids, retained_positions=ret_pos)
            ch = model._extract_hidden_states(ck)
            ni, np_, ns = model.token_retainer.score_and_select(
                ck, chunk_start_pos=c * chunk, logits=logits, loss_mask=loss_mask,
                hidden_states=ch, state=state)
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns)
        rem = L - n_chunks * chunk
        if rem > 0:
            ck = ids[:, n_chunks * chunk:]
            model.forward_chunk(ck, state, chunk_idx=n_chunks,
                                retained_ids=ret_ids, retained_positions=ret_pos)

    for _ in range(warmup):
        _one()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _one()
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--n-runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--attn-impl", type=str, default="sdpa",
                    help="backend for BOTH base full-attn and HASTE (within-backend, DEC4). "
                         "sdpa is FlashAttention-backed on Blackwell; flash_attention_2 also valid.")
    ap.add_argument("--out", type=str, default="paper_results_throughput_v2.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 length (4096), n_runs=2, warmup=1")
    args = ap.parse_args()

    if args.smoke:
        args.lengths, args.n_runs, args.warmup = "4096", 2, 1
        if args.out == "paper_results_throughput_v2.json":
            args.out = "paper_results_throughput_v2_SMOKE.json"

    out_path = resolve_out_path(args.out, args.force)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t_start = time.time()
    per_length = {}
    for L in lengths:
        ids = torch.randint(0, tok.vocab_size, (1, L), device=device)

        base = _load_base(device, dtype, args.attn_impl)
        base_t = _time_base_full(base, ids, args.n_runs, args.warmup, device)
        del base
        torch.cuda.empty_cache()

        haste = build_haste(_load_base(device, dtype, args.attn_impl), device, dtype, tok,
                            ckpt_path=os.path.join(ROOT, "checkpoints", "two_lane_lora_r4.pt"),
                            lora_rank=4, strategy="learned")
        haste_t = _time_haste(haste, ids, args.n_runs, args.warmup, device)
        del haste
        torch.cuda.empty_cache()

        base_tps = L / base_t
        haste_tps = L / haste_t
        per_length[str(L)] = {
            "base_full_attn_sec": round(base_t, 5),
            "haste_sec": round(haste_t, 5),
            "base_tokens_per_sec": round(base_tps, 1),
            "haste_tokens_per_sec": round(haste_tps, 1),
            "ratio_haste_over_base": round(haste_tps / base_tps, 4),
            "base_ttft_sec": round(base_t, 5),   # the full-attn forward IS the prefill/TTFT
        }
        print(f"L={L}: base={base_tps:.1f} tok/s  haste={haste_tps:.1f} tok/s  "
              f"ratio={haste_tps/base_tps:.3f}")

    payload = {
        "throughput": per_length,
        "_meta": {
            "experiment": "M0b throughput re-measurement: HASTE vs FA full-attention (full-length base)",
            "corrects": "F20 0.636x (legacy proxy compared HASTE-full vs base-truncated-to-1-chunk)",
            "git_commit": git_commit(),
            "timestamp": now_iso(),
            "base_model": BASE_MODEL_ID,
            "precision": PRECISION,
            "backend": args.attn_impl,
            "within_backend": "base full-attention and HASTE use the SAME backend (DEC4)",
            "lengths": lengths,
            "n_runs": args.n_runs,
            "warmup": args.warmup,
            "batch_size": 1,
            "chunk_size": CHUNK_SIZE,
            "k_retained": 256,
            "metric": "tokens_per_sec; ratio = haste_tps / base_tps; base TTFT = full-attn prefill wall",
            "note": "Y5 honest framing: HASTE pays one full-length read + Θ(k²) re-encode vs full attn Θ(L²).",
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nsaved {out_path}  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
