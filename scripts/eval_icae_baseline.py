#!/usr/bin/env python3
"""
O2/W2 — paired learned-compression evaluation: HASTE (incumbent) vs ICAE arms, on identical trials.

Mirrors the W1 panel (`eval_selector_panel_w1.py`): every condition runs on the SAME per-seed trial set so
EM arrays are paired for McNemar. Produces DATA ONLY; the three-way decision rule lives in
`scripts/analyze_o2_icae.py` (so the test is reproducible from the artifact).

Two stages:
  A. AE-FIDELITY GATE (pre-registered, on held-out PG19 `validation`, decided BEFORE test NIAH is read):
       G1 token-level reconstruction accuracy at ratios ≤4x   (threshold ≥0.95)   — hard, both arms
       G2 answer EM on within-capacity needle probes           (threshold ≥0.90)   — hard, both arms
       G3 needle-digit recoverability from slots                (threshold ≥0.90)   — hard for `supervised`,
                                                                                      diagnostic for `standard`
     A failed-gate arm is INADMISSIBLE as W2 evidence (`gate_admissible=false`); its NIAH is still recorded
     but the analyzer refuses to use it. (Ratified `per REV_..._methods__r3`.)
  B. PAIRED NIAH on PG19 `test`: HASTE `learned` (k=256, two_lane_lora_r4) + each admissible ICAE arm, on
     identical trials over seeds 42/137/2024, per-trial EM arrays + a full-context reference (>full-ctx flag)
     + ICAE per-trial needle-recoverability diagnostic.

KNOWN ITEMS FOR CODE REVIEW (flagged, not yet done — to settle before the long run):
  • RULER subset (mk/mv/vt) for ICAE needs generation-from-memory-embeds (see eval_ruler_official.generate_
    from_embeds); this script does the teacher-forced NIAH-EM gate slice first. RULER is the next extension.
  • Long-context (8K/16K) ICAE compression at eval is single-pass into N slots (no grad) — fits in memory;
    the TRAINING-time gradient-checkpointing path has a known recompute-mismatch (see train script) still open.

Usage:
    python scripts/eval_icae_baseline.py --arms standard,supervised \
        --standard-ckpt checkpoints/icae_standard_m320_r16.pt \
        --supervised-ckpt checkpoints/icae_supervised_m320_r16.pt
    python scripts/eval_icae_baseline.py --smoke --standard-ckpt <smoke.pt>
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, BASE_MODEL_HIDDEN
from evaluation.niah_trials import (
    load_pg19_docs, generate_niah_trials, eval_teacher_forcing, bootstrap_ci,
    PG19_EVAL_SPLIT,
)
from models.icae import ICAEBaseline
from scripts.eval_selector_swap import (
    NIAH_CONTEXT_LENGTHS, NIAH_DEPTHS, load_base_model, build_haste, eval_niah_with_diagnostics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_SEEDS = [42, 137, 2024]
VALIDATION_SPLIT = "validation"          # G1-G3 gate split (disjoint from train/test, F17)
GATE_RATIOS = [(512, 1.6), (1024, 3.2), (1280, 4.0)]   # (ctx_len, compression ratio into N=320)
# Normalized memory-headroom G1 (ratified per REV_2026-06-23_05_o2-icae-fidelity-gate-metric__methods__r2):
# per segment h = (recon_real - recon_zero) / (1 - recon_zero); pass a ratio iff mean(h) >= H_MEAN AND
# paired-bootstrap 95% LB of mean(h) >= H_LB AND mean(delta) >= DELTA_MIN (over all segs); exclude segments
# with (1 - recon_zero) < HEADROOM_EPS from h, require >= MIN_INCLUDED of N_SEG remaining; gate passes iff
# every ratio passes. This removes the frozen-LM floor a raw-recon bar conflated with compressor fidelity.
G1_N_SEG = 50
G1_MIN_INCLUDED = 45
G1_HEADROOM_EPS = 0.02
G1_H_MEAN, G1_H_LB, G1_DELTA_MIN = 0.80, 0.70, 0.15
G2_THRESH, G3_THRESH = 0.90, 0.90


def _bootstrap_mean_lb(arr, n_boot=10000, ci=0.95, seed=20260623):
    """Paired-bootstrap lower bound on the mean of `arr` (resampling segments)."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, (1 - ci) / 2 * 100))


def load_icae(ckpt_path, mem, lora_rank, device, dtype, full_ft=False):
    """Fresh base per arm (DEC9), load the arm's trainable state. LoRA mode: one PEFT base. full-FT mode
    (Probe D): a trainable fp32 encoder copy + a SEPARATE held frozen bf16 decoder copy, matching training."""
    if full_ft:
        encoder = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=torch.float32, trust_remote_code=True).to(device)
        frozen_decoder = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device)
        model = ICAEBaseline(encoder, num_mem_slots=mem, hidden_dim=BASE_MODEL_HIDDEN,
                             frozen_decoder=frozen_decoder).to(device)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert state.get("full_ft"), f"{ckpt_path} is not a full-FT checkpoint but --full-ft was set"
        n_enc, _ = model.load_trainable_state(state)
        logger.info(f"  loaded {os.path.basename(ckpt_path)} (full-FT): {n_enc} encoder tensors")
        model.eval()
        return model
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device)
    cfg = LoraConfig(r=lora_rank, lora_alpha=lora_rank * 2,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    peft_model = get_peft_model(base, cfg)
    model = ICAEBaseline(peft_model, num_mem_slots=mem, hidden_dim=BASE_MODEL_HIDDEN).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    n_lora, n_unexpected = model.load_trainable_state(state)
    logger.info(f"  loaded {os.path.basename(ckpt_path)}: {n_lora} LoRA keys, {n_unexpected} unexpected")
    model.eval()
    return model


def context_prompt_answer(trial, device):
    """Split a NIAH trial into (context, prompt, answer) for ICAE — context = everything before the
    trailing probe+answer that niah_trials appends."""
    n_tail = len(trial["probe_ids"]) + len(trial["answer_ids"])
    ctx = torch.tensor([trial["full_ids"][:-n_tail]], device=device)
    prompt = torch.tensor([trial["probe_ids"]], device=device)
    answer = torch.tensor([trial["answer_ids"]], device=device)
    return ctx, prompt, answer


@torch.no_grad()
def run_gate(model, arm, docs_val, tokenizer, device, smoke=False):
    """G1-G3 AE-fidelity gate on the validation split. Returns the gate dict (+ admissibility).

    G1 = normalized memory-headroom closure (ratified REV_2026-06-23_05_…__methods__r2): per segment the
    memory must close most of the reconstruction headroom the frozen LM leaves, with an absolute-contribution
    floor — so a weak compressor cannot pass merely because the base LM already reconstructs easy prose.
    """
    rng_seed = 7
    n_seg = 4 if smoke else G1_N_SEG
    min_incl = 2 if smoke else G1_MIN_INCLUDED
    ratios = [GATE_RATIOS[0]] if smoke else GATE_RATIOS
    # full-FT (Probe D) runs bf16 compute over an fp32-master encoder under autocast, matching the training-
    # time recon precision; a no-op for the LoRA arms (bf16 base).
    def _ac():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(model, "full_ft", False))

    g1_by_ratio = {}
    g1_pass = True
    for ctx_len, ratio in ratios:
        eligible = [d for d in docs_val if len(d) >= ctx_len]
        rng = np.random.default_rng(rng_seed + ctx_len)     # fixed, predeclared segments per ratio
        reals, zeros = [], []
        for _ in range(n_seg):
            d = eligible[int(rng.integers(0, len(eligible)))]
            start = int(rng.integers(0, len(d) - ctx_len)) if len(d) > ctx_len else 0
            seg = torch.tensor([d[start:start + ctx_len]], device=device)
            with _ac():
                r, z = model.reconstruct_accuracy_pair(seg)
            reals.append(r); zeros.append(z)
        reals = np.array(reals); zeros = np.array(zeros)
        delta = reals - zeros
        headroom = 1.0 - zeros
        incl = headroom >= G1_HEADROOM_EPS                   # exclude near-zero-headroom segs from h
        h = (delta[incl] / headroom[incl]) if incl.any() else np.array([])
        n_incl = int(incl.sum())
        mean_h = float(h.mean()) if len(h) else 0.0
        lb_h = _bootstrap_mean_lb(h) if len(h) else 0.0
        mean_delta = float(delta.mean())                     # absolute floor over ALL segments
        ratio_pass = (n_incl >= min_incl and mean_h >= G1_H_MEAN
                      and lb_h >= G1_H_LB and mean_delta >= G1_DELTA_MIN)
        g1_pass = g1_pass and ratio_pass
        g1_by_ratio[f"ratio_{ratio}x_ctx{ctx_len}"] = {
            "n_seg": n_seg, "n_included": n_incl,
            "recon_real": [round(float(x), 4) for x in reals],
            "recon_zero": [round(float(x), 4) for x in zeros],
            "delta": [round(float(x), 4) for x in delta],
            "headroom_closure": [round(float(x), 4) for x in h],
            "mean_h": round(mean_h, 4), "bootstrap_lb_h": round(lb_h, 4),
            "mean_delta": round(mean_delta, 4), "ratio_pass": bool(ratio_pass),
        }

    # G2/G3 — within-capacity needle probes (short ctx so the needle fits inside slot capacity)
    probe_ctx = 384 if not smoke else 256
    val_trials = generate_niah_trials(docs_val, tokenizer, seed=rng_seed,
                                      context_lengths=[probe_ctx], depths=[0.25, 0.5, 0.75],
                                      n_per=(1 if smoke else 8))
    em_hits, recover_fracs = [], []
    for tr in val_trials:
        ctx, prompt, answer = context_prompt_answer(tr, device)
        with _ac():
            em_hits.append(model.answer_em(ctx, prompt, answer))
            memory = model.compress(ctx)
            logits = model._decode_logits(memory, model._embed_dec(prompt), model._embed_dec(answer))
        N, P, A = model.num_mem, prompt.shape[1], answer.shape[1]
        pred = logits[0, N + P - 1: N + P + A - 1, :].argmax(-1)
        recover_fracs.append(float((pred == answer[0]).float().mean().item()))
    g2 = round(float(np.mean(em_hits)), 4)
    g3 = round(float(np.mean(recover_fracs)), 4)

    g2_pass = g2 >= G2_THRESH
    g3_pass = g3 >= G3_THRESH
    # G1+G2 hard for both arms; G3 hard only for supervised, diagnostic for standard.
    hard_pass = g1_pass and g2_pass and (g3_pass if arm == "supervised" else True)
    return {
        "g1_headroom_by_ratio": g1_by_ratio, "g1_pass": bool(g1_pass),
        "g2_answer_em": g2, "g2_pass": bool(g2_pass),
        "g3_needle_recover": g3, "g3_pass": bool(g3_pass),
        "g3_is_gating": (arm == "supervised"),
        "thresholds": {"g1_mean_h": G1_H_MEAN, "g1_lb_h": G1_H_LB, "g1_mean_delta": G1_DELTA_MIN,
                       "g1_headroom_eps": G1_HEADROOM_EPS, "g1_min_included": min_incl,
                       "g2": G2_THRESH, "g3": G3_THRESH},
        "gate_pass": bool(hard_pass), "gate_admissible": bool(hard_pass),
    }


def run_seed_niah(seed, n_per, docs_test, tokenizer, haste_ckpt, icae_models, device, dtype, smoke=False):
    """Paired NIAH for one seed: identical trials across HASTE-learned + ICAE arms."""
    ctx_lens = [256] if smoke else NIAH_CONTEXT_LENGTHS
    depths = [0.5] if smoke else NIAH_DEPTHS
    trials = generate_niah_trials(docs_test, tokenizer, seed=seed, n_per=n_per,
                                  context_lengths=ctx_lens, depths=depths)
    # Guard the prior [BLOCKER]: generate_niah_trials records ctx_len but only produces a full-length
    # sequence if the sampled doc is long enough. Docs are loaded at min_token_len=max(ctx_lens), so this
    # must hold exactly; assert it so a mislabeled 16K trial can never reach the paired comparison.
    actual_lens = [len(t["full_ids"]) for t in trials]
    bad = [(t["ctx_len"], n) for t, n in zip(trials, actual_lens) if n != t["ctx_len"]]
    assert not bad, f"trial length != ctx_len (load longer docs): {bad[:5]}"
    trial_ctx = [t["ctx_len"] for t in trials]
    logger.info(f"  seed {seed}: {len(trials)} NIAH trials (all len==ctx_len)")

    # full-context reference (>full-ctx flag), SDPA base
    base_sdpa = load_base_model(device, dtype, eager=False)
    full_ctx_em = [eval_teacher_forcing(base_sdpa, t, device) for t in trials]
    del base_sdpa; torch.cuda.empty_cache()

    seed_res = {"_trial_ctx_len": trial_ctx, "_trial_actual_len": actual_lens,
                "_full_context_niah_em": full_ctx_em}

    # HASTE incumbent (learned, k=256, two_lane_lora_r4) — reuse the validated builder
    base = load_base_model(device, dtype)
    haste = build_haste(base, device, dtype, tokenizer, ckpt_path=haste_ckpt,
                        lora_rank=4, strategy="learned", k=256, m=64)
    em = [eval_niah_with_diagnostics(haste, t, device)[0] for t in trials]
    seed_res["haste_learned"] = _niah_block(em, trial_ctx, family="incumbent")
    del haste, base; torch.cuda.empty_cache()

    # ICAE arms
    for arm, model in icae_models.items():
        em_arr, recover_arr = [], []
        ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(model, "full_ft", False))
        for t in trials:
            ctx, prompt, answer = context_prompt_answer(t, device)
            # no_grad is essential: the explicit compress/_decode_logits below are NOT inside an @torch.no_grad
            # method, so without this a 16K-ctx forward builds the full autograd graph and OOMs the full-FT
            # encoder (~88 GB). Eval is forward-only; this changes no numerics.
            with torch.no_grad(), ac:
                em_arr.append(model.answer_em(ctx, prompt, answer))
                memory = model.compress(ctx)
                logits = model._decode_logits(memory, model._embed_dec(prompt), model._embed_dec(answer))
            N, P, A = model.num_mem, prompt.shape[1], answer.shape[1]
            pred = logits[0, N + P - 1: N + P + A - 1, :].argmax(-1)
            recover_arr.append(float((pred == answer[0]).float().mean().item()))
        block = _niah_block(em_arr, trial_ctx, family=f"icae_{arm}")
        block["per_trial_needle_recover"] = [round(x, 4) for x in recover_arr]
        seed_res[f"icae_{arm}"] = block
    return seed_res


def _niah_block(em_arr, trial_ctx, family):
    em_np = np.array(em_arr)
    by_len = defaultdict(list)
    for cl, e in zip(trial_ctx, em_arr):
        by_len[cl].append(e)
    return {
        "family": family,
        "per_trial_em": [int(x) for x in em_arr],
        "niah": {"overall": round(float(em_np.mean()), 4),
                 "ci": [round(x, 4) for x in bootstrap_ci(em_arr)], "n": len(em_arr),
                 **{f"niah_{cl // 1024}k": round(float(np.mean(v)), 4) for cl, v in sorted(by_len.items())}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="standard,supervised")
    ap.add_argument("--standard-ckpt", type=str, default="checkpoints/icae_standard_m320_r16.pt")
    ap.add_argument("--supervised-ckpt", type=str, default="checkpoints/icae_supervised_m320_r16.pt")
    ap.add_argument("--mem", type=int, default=320)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--niah-per", type=int, default=10)
    ap.add_argument("--num-docs", type=int, default=50)
    ap.add_argument("--haste-ckpt", type=str, default="checkpoints/two_lane_lora_r4.pt")
    ap.add_argument("--out", type=str, default="paper_results_o2_icae_panel.json")
    ap.add_argument("--full-ft", action="store_true",
                    help="Probe D: load the arm(s) as full-encoder-FT (trainable fp32 encoder + held frozen "
                         "bf16 decoder), matching the training recipe; gate/NIAH compute runs under bf16 autocast.")
    ap.add_argument("--gate-only", action="store_true",
                    help="run ONLY Stage A (the _05 r2 admission gate) and skip the paired NIAH panel — the "
                         "gate is the sole admission signal (DEC13(a)); NIAH runs only once an arm clears.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arms = [a for a in args.arms.split(",") if a.strip()]
    if args.smoke:
        args.mem = 16; args.lora_rank = 4; args.niah_per = 1; args.num_docs = 4
        seeds = [42]
        if args.out == "paper_results_o2_icae_panel.json":
            args.out = "paper_results_o2_icae_panel_SMOKE.json"
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out_path = os.path.join(ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")

    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ckpt_for = {"standard": args.standard_ckpt, "supervised": args.supervised_ckpt}
    t0 = time.time()

    # ---- Stage A: AE-fidelity gate on validation ----
    logger.info("Loading PG19 validation docs (gate split)...")
    docs_val = load_pg19_docs(tokenizer, num_docs=(4 if args.smoke else 30),
                              min_token_len=(256 if args.smoke else 1280), split=VALIDATION_SPLIT)
    gates, icae_models = {}, {}
    for arm in arms:
        ckpt = os.path.join(ROOT, ckpt_for[arm]) if not os.path.isabs(ckpt_for[arm]) else ckpt_for[arm]
        logger.info(f"--- ICAE arm={arm}: load + gate{' (full-FT)' if args.full_ft else ''} ---")
        model = load_icae(ckpt, args.mem, args.lora_rank, device, dtype, full_ft=args.full_ft)
        gates[arm] = run_gate(model, arm, docs_val, tokenizer, device, smoke=args.smoke)
        _mh = {k: v["mean_h"] for k, v in gates[arm]["g1_headroom_by_ratio"].items()}
        logger.info(f"    gate: G1_pass={gates[arm]['g1_pass']} mean_h={_mh} G2={gates[arm]['g2_answer_em']} "
                    f"G3={gates[arm]['g3_needle_recover']} admissible={gates[arm]['gate_admissible']}")
        icae_models[arm] = model     # keep for stage B (single GPU; arms are small)

    # ---- Stage B: paired NIAH on test (skipped for --gate-only; gate is the sole admission signal) ----
    by_seed = {}
    if args.gate_only:
        logger.info("--gate-only: skipping the paired NIAH panel (Stage A gate is the sole admission signal).")
    else:
        logger.info("Loading PG19 test docs (eval split)...")
        # min_token_len = longest eval ctx, so every trial reaches its labeled length (fixes the 16K-mislabel
        # BLOCKER from REV_2026-06-22_04_…__code). Smoke uses tiny docs + a 256-token ctx.
        test_min_len = 256 if args.smoke else max(NIAH_CONTEXT_LENGTHS)
        docs_test = load_pg19_docs(tokenizer, num_docs=args.num_docs,
                                   min_token_len=test_min_len, split=PG19_EVAL_SPLIT)
        for seed in seeds:
            by_seed[str(seed)] = run_seed_niah(seed, args.niah_per, docs_test, tokenizer,
                                               os.path.join(ROOT, args.haste_ckpt), icae_models,
                                               device, dtype, smoke=args.smoke)

    out = {
        "gates": gates,
        "by_seed": by_seed,
        "_meta": {
            "experiment": "O2 ICAE learned-compression vs HASTE (W2)"
                          + (" — Probe D full-encoder-FT" if args.full_ft else ""),
            "ratified_by": ("REV_2026-06-24_05_o2-icae-full-encoder-ft__methods__r2" if args.full_ft
                            else "REV_2026-06-22_03_o2-learned-compression-baseline__methods__r3"),
            "full_ft": args.full_ft, "gate_only": args.gate_only, "ckpts": ckpt_for,
            "arms": arms, "mem_slots": args.mem, "icae_lora_rank": args.lora_rank,
            "haste_incumbent": "learned k=256 m=64 two_lane_lora_r4",
            "gate_split": VALIDATION_SPLIT, "eval_split": PG19_EVAL_SPLIT,
            "split_hygiene": "icae=train, gate=validation, eval=test (3 disjoint, F17)",
            "seeds": seeds, "niah_per_cell": args.niah_per,
            "metric_gate": "exact-retrieval EM; PPL reported separately, not gated (DEC4/F1/F9)",
            "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown",
            "base_model": BASE_MODEL_ID, "precision": PRECISION,
            "elapsed_sec": round(time.time() - t0, 1), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ruler_status": "ICAE on RULER/LV-Eval/BABILong INTENTIONALLY DEFERRED (DEC12(e) 'marked "
                            "incomplete'): matched-budget NIAH EM=0.0 @4-16K is the representative "
                            "exact-retrieval result; the gen-from-memory-embeds path is unbuilt by choice "
                            "(predictably ~0, scope-creep per DEC11; per REV_2026-06-24_11__methods ship).",
            "note": "Data only. Three-way decision rule in scripts/analyze_o2_icae.py.",
        },
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Saved {out_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
