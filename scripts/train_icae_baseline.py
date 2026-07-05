#!/usr/bin/env python3
"""
Train an ICAE learned-compression baseline arm for O2/W2 (design ratified
`per REV_2026-06-22_03_o2-learned-compression-baseline__methods__r3`).

Two arms (the ratified minimum decisive set):
  --arm standard    : AE objective only            (standard learned-compression baseline)
  --arm supervised  : AE + PWC needle/fact objective on the SAME synthetic needle family HASTE saw
                      (the residual-W1 architecture-vs-supervision test)

Hygiene (DEC9): leak-free split (ICAE trains on PG19 `train`; selector/gate use `validation`; eval uses
`test` — three disjoint splits, F17); fresh base loaded per run; physical-removal not relevant (no dropout
lanes here); `_meta` provenance + training curve on every checkpoint. Memory budget matched to HASTE at
N=320 slots (≈ 256 raw + 64 soft token-equivalents).

NOTE on objectives: ICAE's third "LM/text-continuation" objective is intentionally omitted — the decoder is
FROZEN (LoRA off at decode), so its language-modelling ability is unchanged; only AE (compression fidelity)
and PWC (task) need training. Flagged for the code reviewer.

Usage:
    python scripts/train_icae_baseline.py --arm standard   [--mem 320 --lora-rank 16 --steps 2000]
    python scripts/train_icae_baseline.py --arm supervised [--mem 320 --lora-rank 16 --steps 2000]
    python scripts/train_icae_baseline.py --arm standard --smoke      # tiny: short ctx, small N, few steps
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, BASE_MODEL_HIDDEN
from evaluation.niah_trials import load_pg19_docs, generate_niah_trials, PG19_TRAIN_SPLIT
from models.icae import ICAEBaseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# Training context lengths the compressor must learn to handle. Includes the AE ≤4x operating point
# (≤1280 tokens → 320 slots) AND the eval lengths (4K/8K/16K) so ICAE is NOT unfairly forced to
# extrapolate to the budget HASTE is evaluated at (fairness — gives ICAE every chance to learn long
# compression). The G1 gate (separate, on validation) checks near-lossless only at ≤4x.
# AE curriculum (fixes the first Phase-3 under-trained reconstruction): emphasize the ≤4× near-lossless
# regime (≤1280 tok → 320 slots) that the G1 gate measures, while still exposing the model to longer eval
# contexts at LOW weight. ICAE is designed to be near-lossless at ≤4×; the first 4k-step run spent ~75% of
# AE gradient on impossible 6–26× compression and the gate regime never converged (G1≈0.45 ≪ 0.95).
AE_CTX_LENS    = [512, 768, 1024, 1280, 2048, 4096, 8192]
AE_CTX_WEIGHTS = [0.20, 0.18, 0.17, 0.15, 0.12, 0.10, 0.08]   # ~70% mass at ≤4× (≤1280 tok)
PWC_CTX_LENS   = [512, 1024, 1280]                            # answer-from-memory is feasible only ≤4×
SMOKE_CTX_LENS = [256, 384]
CTX_DROPOUT_P0, CTX_DROPOUT_P1 = 0.15, 0.50   # pre-registered memory-reliance schedule (REV_2026-06-24_02)


def sample_segment(docs, ctx_len, rng):
    """A contiguous `ctx_len`-token segment from a random eligible doc."""
    eligible = [d for d in docs if len(d) >= ctx_len + 1]
    d = eligible[int(rng.integers(0, len(eligible)))]
    start = int(rng.integers(0, len(d) - ctx_len))
    return d[start:start + ctx_len]


def _grad_breakdown(model):
    """Optimizer telemetry: pre-clip grad-norm grouped by module + the memory-slot / ae-token embedding grads
    — to attribute (not just detect) an optimization freeze. LoRA mode groups by LoRA matrix (A/B) and attn
    module (the Probe-B r256-freeze attribution); full-FT groups all trainable encoder weights by module
    family. Returns a compact ' k=v' string. Call AFTER backward(), BEFORE clip (grads still un-scaled)."""
    sq = {}
    if model.full_ft:
        groups = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                  "embed_tokens", "lm_head", "input_layernorm", "post_attention_layernorm")
        for name, p in model.base_model.named_parameters():
            if p.grad is None:
                continue
            mod = next((m for m in groups if m in name), "norm" if "norm" in name else "mod_other")
            sq[mod] = sq.get(mod, 0.0) + float(p.grad.detach().float().pow(2).sum().item())
    else:
        for name, p in model.base_model.named_parameters():
            if p.grad is None or "lora_" not in name:
                continue
            ab = "loraA" if "lora_A" in name else ("loraB" if "lora_B" in name else "loraX")
            mod = next((m for m in ("q_proj", "k_proj", "v_proj", "o_proj") if m in name), "mod_other")
            g2 = float(p.grad.detach().float().pow(2).sum().item())
            sq[ab] = sq.get(ab, 0.0) + g2
            sq[mod] = sq.get(mod, 0.0) + g2
    parts = {k: math.sqrt(v) for k, v in sq.items()}
    mem_g = float(model.memory_embeddings.grad.detach().float().norm().item()) \
        if model.memory_embeddings.grad is not None else 0.0
    ae_g = float(model.ae_token.grad.detach().float().norm().item()) \
        if model.ae_token.grad is not None else 0.0
    out = [f"mem_grad={mem_g:.4f}", f"ae_grad={ae_g:.4f}"]
    out += [f"{k}={parts[k]:.4f}" for k in sorted(parts)]
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["standard", "supervised"], required=True)
    ap.add_argument("--mem", type=int, default=320, help="memory slots (matched budget; 320 ≈ HASTE 256+64)")
    ap.add_argument("--lora-rank", type=int, default=16,
                    help="ICAE encoder LoRA rank (generous vs HASTE r4 so the baseline isn't starved; "
                         "the G1 AE-fidelity gate validates capacity)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=0,
                    help="LR warmup+cosine steps. DEFAULT 0 = constant LR — the only recipe that trains "
                         "(warmup+cosine FROZE both r128 and r256 at ~0.48; flat LR escapes that trap).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-docs", type=int, default=80)
    ap.add_argument("--pwc-ratio", type=float, default=0.5, help="fraction of supervised-arm steps using PWC")
    ap.add_argument("--ae-max-ctx", type=int, default=0,
                    help="diagnostic: cap AE training lengths to ≤ this (e.g. 1280 = pure ≤4×)")
    ap.add_argument("--diag-every", type=int, default=0,
                    help="diagnostic: every N steps log reconstruct_accuracy on a fixed 1024-tok segment")
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="max grad-norm for clipping; <=0 DISABLES clipping (Probe B: grad-clip-dilution test)")
    ap.add_argument("--grad-diag", action="store_true",
                    help="Probe B: at each diag step also log paired recon (real/zero/delta), pre-clip global "
                         "grad-norm, post/pre clip ratio, LoRA-grad norm by A/B & module, and slot-embed grad")
    ap.add_argument("--tag", type=str, default="",
                    help="optional suffix on checkpoint/summary output names (keeps parallel probe runs distinct)")
    ap.add_argument("--dora", action="store_true",
                    help="Probe C: use DoRA (weight-decomposed LoRA) instead of plain LoRA at the given rank")
    ap.add_argument("--ctx-dropout", action="store_true",
                    help="memory-reliance AE objective (approved REV_2026-06-24_02): replace an i.i.d. "
                         f"fraction of teacher-forced input context tokens with mask_token; FIXED linear "
                         f"schedule p={CTX_DROPOUT_P0}→{CTX_DROPOUT_P1} over training (label the arm "
                         "'ICAE + context-input-dropout', not canonical ICAE)")
    ap.add_argument("--full-ft", action="store_true",
                    help="Probe D (DEC13 addendum): train a FULLY trainable encoder copy (all base weights, "
                         "fp32 master + bf16 autocast compute) against a SEPARATE held frozen-decoder copy "
                         "instead of LoRA. Arm label 'ICAE + full-encoder-FT'. The LoRA path is untouched.")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="Probe D: save an intermediate checkpoint every N steps, tracking the best-by-diag "
                         "(6-seg recon_real) one as <ckpt>_best.pt; the final step always saves <ckpt>. The "
                         "gate later evals best-intermediate AND final (charter). 0 = only the final ckpt.")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="enable gradient checkpointing (needed for long ctx; in --full-ft it wraps only the "
                         "trainable encoder — the frozen decoder needs no grad — so it avoids the LoRA path's "
                         "disable_adapter recompute KNOWN-ISSUE; off by default, gated on the code review)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="run ONE AE + ONE PWC step at max train ctx (no GC) with backward, report peak "
                         "GPU memory, then exit — the no-GC long-context admissibility check (REV ...__code)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.mem = 16; args.lora_rank = 4; args.steps = 6; args.num_docs = 4
        ctx_lens = SMOKE_CTX_LENS
        ctx_weights = None
    else:
        ctx_lens = AE_CTX_LENS
        ctx_weights = AE_CTX_WEIGHTS
    if args.ae_max_ctx:                              # diagnostic: restrict to ≤ cap, renormalize weights
        keep = [(c, w) for c, w in zip(ctx_lens, ctx_weights or [1] * len(ctx_lens)) if c <= args.ae_max_ctx]
        ctx_lens = [c for c, _ in keep]
        tot = sum(w for _, w in keep)
        ctx_weights = [w / tot for _, w in keep]

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tag = f"_{args.tag}" if args.tag else ""
    arch_slug = "fullft" if args.full_ft else f"r{args.lora_rank}"
    out_name = f"icae_{args.arm}_m{args.mem}_{arch_slug}{tag}{'_SMOKE' if args.smoke else ''}.pt"
    ckpt_path = os.path.join(ROOT, "checkpoints", out_name)
    # best-by-diag intermediate checkpoint (part of the decisive gate path; guarded alongside the final).
    best_path = ckpt_path.replace(".pt", "_best.pt") if args.ckpt_every else None
    sum_path = os.path.join(ROOT, f"paper_results_{out_name.replace('.pt', '_train.json')}")
    if not args.preflight:                          # preflight writes no checkpoint/summary
        for p in (ckpt_path, sum_path, best_path):  # fail fast: guard ALL outputs (incl. _best) before training
            if p and os.path.exists(p) and not args.force:
                raise SystemExit(f"output exists: {p} — pass --force to overwrite")

    logger.info("Loading tokenizer + fresh base model (DEC9: fresh per condition)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.full_ft:
        # Probe D (DEC13 addendum): encoder = a FULLY trainable base copy in FP32 (master weights — bf16 weight
        # updates would underflow at the full-FT LR ~1e-5); decoder = a SEPARATE held frozen base copy in bf16,
        # never updated. Compute is bf16 via autocast (in the loop): "bf16 fwd/bwd + fp32 master + fp32 moments".
        logger.info("  [full-FT] loading trainable fp32 encoder + held frozen bf16 decoder (two base copies)...")
        encoder = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=torch.float32, trust_remote_code=True).to(device)
        frozen_decoder = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device)
        if args.grad_ckpt:                     # wraps ONLY the trainable encoder (decoder is frozen, no grad)
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            encoder.enable_input_require_grads()
        model = ICAEBaseline(encoder, num_mem_slots=args.mem, hidden_dim=BASE_MODEL_HIDDEN,
                             frozen_decoder=frozen_decoder).to(device)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device)
        lora_cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank * 2,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                              lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                              use_dora=args.dora)   # Probe C: DoRA reparametrization (magnitude+direction)
        peft_model = get_peft_model(base, lora_cfg)
        if args.grad_ckpt and hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            peft_model.enable_input_require_grads()
        model = ICAEBaseline(peft_model, num_mem_slots=args.mem, hidden_dim=BASE_MODEL_HIDDEN).to(device)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _arch = "full-encoder-FT" if args.full_ft else f"lora_r{args.lora_rank}"
    logger.info(f"ICAE arm={args.arm} mem={args.mem} arch={_arch} trainable={n_train:,}")
    # full-FT faithfulness: snapshot the held decoder so we can assert at the end it never co-adapted (DEC7).
    dec_fp_start = model.decoder_fingerprint()

    # full-FT runs bf16 compute under autocast over the fp32-master encoder; the LoRA path (bf16 base) is a
    # no-op nullcontext, so its numerics are unchanged.
    def _autocast():
        return torch.autocast("cuda", dtype=dtype) if args.full_ft else nullcontext()

    logger.info("Loading PG19 train docs (leak-free split=train)...")
    docs = load_pg19_docs(tokenizer, num_docs=args.num_docs, min_token_len=max(ctx_lens) + 1,
                          split=PG19_TRAIN_SPLIT)
    logger.info(f"{len(docs)} docs")

    if args.preflight:
        # No-GC long-context admissibility check: one AE + one PWC step at the max train ctx, WITH backward
        # (training-time memory is what risks OOM), report peak GPU memory. Evidence for REV ...__code.
        cl = max(ctx_lens)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        seg = torch.tensor([sample_segment(docs, cl, rng)], device=device)
        opt.zero_grad()
        with _autocast():
            ae_l = model.ae_loss(seg)
        ae_l.backward(); opt.step()
        peak_ae = torch.cuda.max_memory_allocated() / 1e9
        pf = generate_niah_trials(docs, tokenizer, seed=args.seed, context_lengths=[cl],
                                  depths=[0.5], n_per=1)[0]
        nt = len(pf["probe_ids"]) + len(pf["answer_ids"])
        opt.zero_grad()
        with _autocast():
            pwc_l = model.pwc_loss(torch.tensor([pf["full_ids"][:-nt]], device=device),
                                   torch.tensor([pf["probe_ids"]], device=device),
                                   torch.tensor([pf["answer_ids"]], device=device))
        pwc_l.backward(); opt.step()
        peak = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        _arch = "full-encoder-FT" if args.full_ft else f"r{args.lora_rank}"
        logger.info(f"PREFLIGHT ctx={cl} mem={args.mem} arch={_arch} grad_ckpt={args.grad_ckpt}: "
                    f"peak_ae={peak_ae:.1f}GB peak_overall={peak:.1f}GB / {total:.0f}GB")
        pf_name = "paper_results_icae_preflight_fullft.json" if args.full_ft else "paper_results_icae_preflight.json"
        pf_path = os.path.join(ROOT, pf_name)
        if os.path.exists(pf_path) and not args.force:
            raise SystemExit(f"preflight artifact exists: {pf_path} — pass --force to overwrite")
        json.dump({"ctx_len": cl, "mem_slots": args.mem, "lora_rank": args.lora_rank,
                   "full_ft": args.full_ft, "grad_checkpointing": args.grad_ckpt,
                   "peak_ae_gb": round(peak_ae, 2),
                   "peak_overall_gb": round(peak, 2), "gpu_total_gb": round(total, 1),
                   "fits": bool(peak < 0.9 * total),
                   "_meta": {"experiment": "O2 ICAE long-context memory preflight",
                             "base_model": BASE_MODEL_ID, "precision": PRECISION,
                             "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip()
                                           or "unknown",
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}},
                  open(pf_path, "w"), indent=2)
        logger.info(f"Saved {pf_path}")
        return

    # PWC (supervised arm) draws needle trials from the SAME generator/family used at eval, on the TRAIN
    # split — leak-free and supervision-matched to HASTE's selector.
    pwc_trials = []
    if args.arm == "supervised":
        pwc_trials = generate_niah_trials(docs, tokenizer, seed=args.seed,
                                          context_lengths=([ctx_lens[0]] if args.smoke else PWC_CTX_LENS),
                                          depths=[0.1, 0.5, 0.9], n_per=20 if not args.smoke else 1)
        logger.info(f"PWC needle trials (train split): {len(pwc_trials)}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    # LR schedule. DEFAULT (warmup=0) = CONSTANT LR — empirically the only recipe that trains: warmup+cosine
    # froze both r128 and r256 at ~0.48 (the gentle start settles into a metastable low-fidelity trap; the
    # flat high LR kicks out of it). Warmup+cosine kept opt-in for future tuning, but off by default.
    warmup = min(args.warmup, max(1, args.steps // 10)) if args.warmup > 0 else 0
    def _lr_lambda(s):
        if warmup <= 0:
            return 1.0                                    # constant LR (proven recipe)
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    model.train()
    # fixed set of segments for a low-noise recon-accuracy trend (single-segment recon varies 0.3-0.95).
    # Needed for the telemetry diag (--diag-every) AND the best-by-diag checkpoint selection (--ckpt-every).
    diag_len = 256 if args.smoke else 1024            # smoke docs are short; full runs use the 3.2× point
    diag_segs = ([torch.tensor([sample_segment(docs, diag_len, rng)], device=device) for _ in range(6)]
                 if (args.diag_every or args.ckpt_every) else None)

    def _diag_real():
        """Mean 6-seg clean teacher-forced recon_real (the best-by-diag selection signal; debug-only, never
        the gate). Runs under the model's compute precision (autocast bf16 in full-FT)."""
        model.eval()
        with torch.no_grad(), _autocast():
            pairs = [model.reconstruct_accuracy_pair(s) for s in diag_segs]
        model.train()
        return float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))

    # Probe-D intermediate checkpoint cadence: <ckpt>_best.pt (defined+guarded above) tracks the best-by-diag
    # step; <ckpt> is the final.
    best_diag, best_step = -1.0, -1
    ckpt_log = []
    curve = []
    t0 = time.time()
    for step in range(args.steps):
        opt.zero_grad()
        use_pwc = (args.arm == "supervised" and len(pwc_trials) > 0
                   and rng.random() < args.pwc_ratio)
        with _autocast():                            # bf16 compute over fp32 master in full-FT; no-op in LoRA
            if use_pwc:
                tr = pwc_trials[int(rng.integers(0, len(pwc_trials)))]
                n_tail = len(tr["probe_ids"]) + len(tr["answer_ids"])
                ctx = torch.tensor([tr["full_ids"][:-n_tail]], device=device)
                prompt = torch.tensor([tr["probe_ids"]], device=device)
                answer = torch.tensor([tr["answer_ids"]], device=device)
                loss = model.pwc_loss(ctx, prompt, answer)
                kind = "pwc"
            else:
                cl = int(rng.choice(ctx_lens, p=ctx_weights)) if ctx_weights else \
                    ctx_lens[int(rng.integers(0, len(ctx_lens)))]
                seg = torch.tensor([sample_segment(docs, cl, rng)], device=device)
                cdp = (CTX_DROPOUT_P0 + (CTX_DROPOUT_P1 - CTX_DROPOUT_P0) * step / max(1, args.steps - 1)) \
                    if args.ctx_dropout else 0.0
                loss = model.ae_loss(seg, ctx_dropout_p=cdp)
                kind = "ae"
        loss.backward()
        is_diag = bool(args.diag_every) and (step % args.diag_every == 0 or step == args.steps - 1)
        grad_str = _grad_breakdown(model) if (args.grad_diag and is_diag) else None  # pre-clip grads
        params = [p for p in model.parameters() if p.requires_grad]
        max_norm = args.grad_clip if args.grad_clip > 0 else float("inf")            # <=0 disables clipping
        pre_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm))           # returns PRE-clip norm
        clip_ratio = (max_norm / pre_norm) if (pre_norm > max_norm and max_norm != float("inf")) else 1.0
        opt.step()
        sched.step()
        curve.append({"step": step, "kind": kind, "loss": round(float(loss.item()), 4)})
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            logger.info(f"  step {step:5d}  {kind}  loss={loss.item():.4f}")
        if is_diag:
            real, zero = _diag_real()
            if args.grad_diag:
                logger.info(f"    [diag] step {step} recon_real={real:.4f} recon_zero={zero:.4f} "
                            f"delta={real - zero:.4f} | pre_clip_norm={pre_norm:.3f} "
                            f"clip_ratio={clip_ratio:.3f} | {grad_str}")
            else:
                logger.info(f"    [diag] step {step} recon_acc@1024(3.2x, 6seg)={real:.4f}")
        # Probe-D intermediate checkpoint cadence: at each --ckpt-every step (not the final, saved below),
        # compute a fresh 6-seg diag and overwrite <ckpt>_best.pt whenever it improves. The held-out gate
        # later evals best-intermediate AND final (charter); the in-training diag is debug-only (DEC13(a)).
        if args.ckpt_every and (step + 1) % args.ckpt_every == 0 and (step + 1) != args.steps:
            real_now, _ = _diag_real()
            ckpt_log.append({"step": step + 1, "diag_recon_real": round(real_now, 4)})
            if real_now > best_diag:
                best_diag, best_step = real_now, step + 1
                torch.save(model.trainable_state_dict(), best_path)
                logger.info(f"  [ckpt] step {step+1} diag_recon_real={real_now:.4f} -> NEW BEST "
                            f"(saved {os.path.basename(best_path)})")
            else:
                logger.info(f"  [ckpt] step {step+1} diag_recon_real={real_now:.4f} "
                            f"(best={best_diag:.4f}@{best_step})")

    # full-FT faithfulness gate (DEC7): the held decoder must be bit-identical to its pretrained init — if it
    # drifted, the experiment stopped testing a frozen-decoder ICAE. Verify BEFORE persisting the final ckpt
    # AND purge any best-intermediate ckpt, so a tainted run leaves NO usable artifact on disk to gate-eval.
    if args.full_ft:
        dec_fp_end = model.decoder_fingerprint()
        if dec_fp_start != dec_fp_end:
            if best_path and os.path.exists(best_path):
                os.remove(best_path)
            raise SystemExit(f"FATAL: frozen decoder co-adapted during full-FT "
                             f"(fingerprint {dec_fp_start} -> {dec_fp_end}); no checkpoint saved (best purged).")
        logger.info(f"  [full-FT] held-decoder fingerprint unchanged ({dec_fp_end}) — decoder stayed frozen.")

    torch.save(model.trainable_state_dict(), ckpt_path)
    logger.info(f"Saved checkpoint: {ckpt_path}")

    summary = {
        "arm": args.arm, "mem_slots": args.mem, "lora_rank": args.lora_rank,
        "full_ft": args.full_ft,
        "arch_label": ("ICAE + full-encoder-FT" if args.full_ft
                       else ("ICAE + context-input-dropout" if args.ctx_dropout
                             else f"icae LoRA-r{args.lora_rank}")),
        "encoder_precision": ("fp32-master/bf16-autocast" if args.full_ft else PRECISION),
        "grad_checkpointing": args.grad_ckpt,
        "steps": args.steps, "lr": args.lr, "warmup": warmup,
        "lr_schedule": "warmup+cosine" if warmup > 0 else "constant",
        "grad_clip": args.grad_clip, "dora": args.dora,
        "ctx_dropout": (f"{CTX_DROPOUT_P0}->{CTX_DROPOUT_P1}" if args.ctx_dropout else None),
        "tag": args.tag, "seed": args.seed,
        "ckpt_every": args.ckpt_every, "final_ckpt": ckpt_path,
        "best_ckpt": best_path, "best_diag_step": best_step, "best_diag_recon_real": round(best_diag, 4),
        "intermediate_ckpts": ckpt_log,
        "train_ctx_lens": ctx_lens, "ae_ctx_weights": ctx_weights,
        "pwc_ratio": args.pwc_ratio if args.arm == "supervised" else 0.0,
        "n_pwc_trials": len(pwc_trials), "trainable_params": n_train,
        "final_loss": curve[-1]["loss"], "loss_curve": curve,
        "_meta": {
            "experiment": "O2 ICAE learned-compression baseline (W2)"
                          + (" — Probe D full-encoder-FT (DEC13 addendum)" if args.full_ft else ""),
            "ratified_by": ("REV_2026-06-24_05_o2-icae-full-encoder-ft__methods__r2" if args.full_ft
                            else "REV_2026-06-22_03_o2-learned-compression-baseline__methods__r3"),
            "objectives": "AE" + (" + PWC(needle/fact)" if args.arm == "supervised" else "")
                          + "; LM-continuation omitted (frozen decoder)",
            "frozen_decoder": ("separate held immutable base copy (full-FT)" if args.full_ft
                               else "shared base via disable_adapter() (LoRA)"),
            "split_hygiene": "encoder=train (this); gate=validation; eval=test (3 disjoint, F17)",
            "base_model": BASE_MODEL_ID, "precision": PRECISION,
            "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown",
            "elapsed_sec": round(time.time() - t0, 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved training summary: {sum_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
