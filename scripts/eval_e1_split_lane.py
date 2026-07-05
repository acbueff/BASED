"""
E1 / V3-A Step-0 driver — inference-only split-lane gate probe (DEC21, O21; result → F38).

Protocol (FROZEN in e1_frozen_meta.json — read it first; do not tune anything here after GPU):
  1. ANCHORS   — alpha=1 must bit-reproduce the unrouted v2 read (pass-through path); alpha=0
                 must land truncation-CLASS on PPL and s_niah (the F10 trunc row band).
  2. PROFILE   — per-KV-head output-deviation ranking (DuoAttention-style identification,
                 profiling-not-optimization): restrict ONE head to the streaming view at a time,
                 measure L2 deviation of read-chunk logits vs the alpha=1 baseline over
                 20 PG19-validation continuation probes + 20 proxy-recall probes (construction-
                 disjoint from the NIAH eval template — see frozen meta).
  3. TAU SWEEP — binarize gates at each pinned tau (keep top (1-tau) heads by deviation as
                 exact-lane), then measure the two tables n-small:
                   gist:      PG19 test loss (n=50 seqs, canonical protocol, seed 42)
                   retrieval: s_niah EM @16K/32K, n=60/cell, 3 trial seeds (42/137/2024)
  4. Write paper_results_e1_step0.json (per-trial arrays + DEC9 _meta; --out, no-clobber).

Step-0 is a PRIOR + cost-sequencer, NOT a kill (DEC19 T1-3 discipline; DuoAttention Fig 13 says
optimization >> profiling, so a weak profiled result does not close V3-A).

Usage (ml env, fenhabbanis):
  python scripts/eval_e1_split_lane.py --smoke            # GPU smoke: tiny n, full code path
  python scripts/eval_e1_split_lane.py                    # the pinned Step-0
  python scripts/eval_e1_split_lane.py --out paper_results_e1_step0.json
"""

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from transformers import AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE  # noqa: E402
from evaluation.niah_trials import (  # noqa: E402
    load_pg19_docs, generate_niah_trials, generate_ppl_sequences,
)
from evaluation.perplexity import _compute_haste_perplexity  # noqa: E402
from models.split_lane import attach_split_lane  # noqa: E402
from eval_selector_swap import (  # noqa: E402
    load_base_model, build_haste, eval_niah_with_diagnostics, CHUNK_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("e1_step0")

FROZEN_META_PATH = os.path.join(ROOT, "e1_frozen_meta.json")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_frozen_meta():
    with open(FROZEN_META_PATH) as f:
        meta = json.load(f)
    if not meta.get("_meta", {}).get("frozen"):
        raise RuntimeError("e1_frozen_meta.json is not marked frozen — refuse to run")
    return meta


# ── probes ──────────────────────────────────────────────────────────────────

def build_probes(tokenizer, meta, smoke=False):
    """Profiling probes: PG19-VALIDATION continuations + proxy-recall plants.

    Each probe = {'chunks': [3 x (1, C) LongTensor], 'score_positions': LongTensor of read-chunk
    positions whose logits enter the deviation metric}.
    """
    prof = meta["step0"]["profiling"]
    n_pg, n_rc = (2, 2) if smoke else (prof["n_probe_pg19"], prof["n_probe_recall"])
    rng = np.random.default_rng(prof["probe_seed"])
    docs = load_pg19_docs(tokenizer, num_docs=max(8, (n_pg + n_rc) // 2),
                          min_token_len=3 * CHUNK_SIZE + 64, split="validation")
    probes = []
    # (a) PG19 continuation probes: deviation over ALL read-chunk positions
    for _ in range(n_pg):
        doc = docs[int(rng.integers(0, len(docs)))]
        start = int(rng.integers(0, len(doc) - 3 * CHUNK_SIZE))
        seq = doc[start:start + 3 * CHUNK_SIZE]
        probes.append({
            "kind": "pg19",
            "ids": seq,
            "score_positions": list(range(CHUNK_SIZE)),  # whole read chunk
        })
    # (b) proxy-recall probes: plant the ledger fact in chunk 0; read chunk ends with
    # probe_template + code; deviation over the answer positions.
    names = prof["proxy_recall_construction"]["names"]
    ntpl = prof["proxy_recall_construction"]["needle_template"]
    ptpl = prof["proxy_recall_construction"]["probe_template"]
    for _ in range(n_rc):
        doc = docs[int(rng.integers(0, len(docs)))]
        start = int(rng.integers(0, len(doc) - 3 * CHUNK_SIZE))
        seq = list(doc[start:start + 3 * CHUNK_SIZE])
        name = names[int(rng.integers(0, len(names)))]
        code = f"{rng.integers(10000, 99999)}"
        needle_ids = tokenizer.encode(" " + ntpl.format(name=name, code=code),
                                      add_special_tokens=False)
        probe_ids = tokenizer.encode(" " + ptpl.format(name=name), add_special_tokens=False)
        answer_ids = tokenizer.encode(code, add_special_tokens=False)
        # plant mid-chunk-0
        ins = CHUNK_SIZE // 2
        seq = seq[:ins] + needle_ids + seq[ins:]
        # read chunk = last CHUNK_SIZE, ending with probe + answer
        tail = probe_ids + answer_ids
        seq = seq[:3 * CHUNK_SIZE - len(tail)] + tail
        n_ans = len(answer_ids)
        probes.append({
            "kind": "recall",
            "ids": seq,
            "score_positions": list(range(CHUNK_SIZE - n_ans - 1, CHUNK_SIZE - 1)),
        })
    return probes


@torch.no_grad()
def read_chunk_logits(haste, probe, device):
    """Run the 3-chunk probe through HASTE; return the READ (last) chunk logits at the scored
    positions. Prefix state/retention are alpha-INDEPENDENT (extraction is ungated), so callers
    may cache them — but at 3 chunks it is cheap enough to recompute; keep it simple + exact."""
    ids = torch.tensor(probe["ids"], dtype=torch.long, device=device).unsqueeze(0)
    state = haste.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None
    n_chunks = ids.shape[1] // CHUNK_SIZE
    logits = None
    for c in range(n_chunks):
        chunk = ids[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, loss_mask = haste.forward_chunk(
            chunk, state, chunk_idx=c, retained_ids=ret_ids, retained_positions=ret_pos)
        if c < n_chunks - 1 and getattr(haste, "token_retainer", None) is not None:
            ch = haste._extract_hidden_states(chunk)
            ni, np_, ns = haste.token_retainer.score_and_select(
                chunk, chunk_start_pos=c * CHUNK_SIZE, logits=logits, loss_mask=loss_mask,
                hidden_states=ch, state=state)
            ret_ids, ret_pos, ret_sc = haste.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns)
    # logits over the full injected read sequence; chunk segment = the LAST CHUNK_SIZE positions
    chunk_logits = logits[:, -CHUNK_SIZE:, :]
    sp = torch.tensor(probe["score_positions"], dtype=torch.long, device=device)
    return chunk_logits[0, sp, :].float()


def profile_heads(haste, router, probes, device):
    """Deviation D[l,g] = mean_probes L2( logits(head (l,g) streaming) − logits(alpha=1) )."""
    L, G = router.num_layers, router.num_kv_heads
    base = []
    router.set_alpha(1.0)
    for p in probes:
        base.append(read_chunk_logits(haste, p, device))
    dev = torch.zeros(L, G)
    t0 = time.time()
    for l in range(L):
        for g in range(G):
            a = torch.ones(L, G)
            a[l, g] = 0.0
            router.set_alpha(a)
            acc = 0.0
            for p, b in zip(probes, base):
                out = read_chunk_logits(haste, p, device)
                acc += torch.linalg.vector_norm(out - b).item() / math.sqrt(b.numel())
            dev[l, g] = acc / len(probes)
        logger.info(f"  profiled layer {l+1}/{L}  ({time.time()-t0:.0f}s)")
    router.set_alpha(1.0)
    return dev


# ── the two tables ──────────────────────────────────────────────────────────

def eval_ppl(haste, seqs, device):
    losses = []
    for seq in seqs:
        ids = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
        ppl = _compute_haste_perplexity(haste, ids, last_chunk_size=CHUNK_SIZE)
        losses.append(math.log(ppl))
    return losses


def eval_niah(haste, trials, device):
    per_trial = []
    for t in trials:
        em, _diag = eval_niah_with_diagnostics(haste, t, device)
        per_trial.append(int(em))
    return per_trial


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "paper_results_e1_step0.json"))
    ap.add_argument("--smoke", action="store_true", help="tiny n through the FULL code path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--profile-cache", default=os.path.join(ROOT, "e1_step0_profile.pt"),
                    help="deviation map cache (profiling is tau-independent)")
    ap.add_argument("--force", action="store_true", help="allow overwriting --out")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"refusing to clobber {args.out} (pass --force)")

    meta = load_frozen_meta()
    device = args.device
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    logger.info("loading base + HASTE (canonical: two_lane_lora_r4 + learned clean.pt, SDPA)")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE,
                                              trust_remote_code=True)
    base = load_base_model(device, dtype)
    haste = build_haste(base, device, dtype, tokenizer,
                        ckpt_path=os.path.join(ROOT, "checkpoints", "two_lane_lora_r4.pt"),
                        lora_rank=4, strategy="learned",
                        k=256, m=64)
    router = attach_split_lane(haste, n_sink=meta["architecture"]["gates"]["n_sink"])

    # ── data (pinned protocols) ──
    ppl_n = 4 if args.smoke else 50  # pinned: gist_table.ppl.protocol n_seqs=50
    niah_nper = 2 if args.smoke else meta["retrieval_table"]["step0_cells"]["n_per_depth"]
    seeds = [42] if args.smoke else meta["retrieval_table"]["step0_cells"]["trial_seeds"]
    ctxs = meta["retrieval_table"]["step0_cells"]["context_lengths"]
    depths = meta["retrieval_table"]["step0_cells"]["depths"]

    logger.info("loading PG19 test docs (PPL + NIAH haystacks)")
    docs = load_pg19_docs(tokenizer, num_docs=24, min_token_len=max(ctxs) + 64, split="test")
    ppl_seqs = generate_ppl_sequences(docs, seed=42, n_seqs=ppl_n, total_tokens=10240)
    trials_by_seed = {
        s: generate_niah_trials(docs, tokenizer, seed=s, context_lengths=ctxs,
                                depths=depths, n_per=niah_nper)
        for s in seeds
    }

    results = {"_tau": {}, "anchors": {}}

    # ── 1. ANCHORS ──
    logger.info("anchor alpha=1 (must bit-reproduce the unrouted read)")
    router.set_alpha(1.0)
    a1_probe = torch.tensor(ppl_seqs[0], dtype=torch.long, device=device).unsqueeze(0)
    l_routed = math.log(_compute_haste_perplexity(haste, a1_probe, last_chunk_size=CHUNK_SIZE))
    router.uninstall()
    l_plain = math.log(_compute_haste_perplexity(haste, a1_probe, last_chunk_size=CHUNK_SIZE))
    router.install()
    anchor1_ok = abs(l_routed - l_plain) < 1e-6
    logger.info(f"  alpha=1: routed {l_routed:.6f} vs plain {l_plain:.6f} → {'OK' if anchor1_ok else 'FAIL'}")

    logger.info("anchor alpha=0 (truncation-class)")
    router.set_alpha(0.0)
    a0_ppl = eval_ppl(haste, ppl_seqs, device)
    a0_niah16 = eval_niah(haste, [t for t in trials_by_seed[seeds[0]] if t["ctx_len"] == ctxs[0]], device)
    a0_loss = float(np.mean(a0_ppl))
    a0_em16 = float(np.mean(a0_niah16))
    lo, hi = 2.539, 2.639
    em_lo, em_hi = 0.10, 0.45
    anchor0_ok = (lo <= a0_loss <= hi) and (em_lo <= a0_em16 <= em_hi)
    logger.info(f"  alpha=0: PG19 loss {a0_loss:.4f} (band [{lo},{hi}]), s_niah@16K {a0_em16:.3f} "
                f"(band [{em_lo},{em_hi}]) → {'OK' if anchor0_ok else 'FAIL'}")
    results["anchors"] = {
        "alpha1_bitmatch": anchor1_ok,
        "alpha0_ppl_loss": a0_loss, "alpha0_ppl_losses": a0_ppl,
        "alpha0_s_niah16_em": a0_em16, "alpha0_s_niah16_per_trial": a0_niah16,
        "alpha0_ok": anchor0_ok,
    }

    # baseline (alpha=1) tables — the run-matched v2 reference for the floor
    logger.info("baseline alpha=1 tables (run-matched v2 reference)")
    router.set_alpha(1.0)
    base_ppl = eval_ppl(haste, ppl_seqs, device)
    base_niah = {s: {c: eval_niah(haste, [t for t in trials_by_seed[s] if t["ctx_len"] == c], device)
                     for c in ctxs} for s in seeds}
    results["baseline_alpha1"] = {
        "ppl_loss": float(np.mean(base_ppl)), "ppl_losses": base_ppl,
        "niah": {str(s): {str(c): v for c, v in d.items()} for s, d in base_niah.items()},
    }
    logger.info(f"  baseline: PG19 loss {np.mean(base_ppl):.4f}; "
                f"s_niah EMs {[float(np.mean(base_niah[s][c])) for s in seeds for c in ctxs]}")

    # ── 2. PROFILE ──
    if os.path.exists(args.profile_cache) and not args.smoke:
        logger.info(f"loading cached deviation map {args.profile_cache}")
        dev = torch.load(args.profile_cache, weights_only=True)
    else:
        logger.info("profiling per-KV-head output deviation (56 heads)")
        probes = build_probes(tokenizer, meta, smoke=args.smoke)
        dev = profile_heads(haste, router, probes, device)
        torch.save(dev, args.profile_cache)
    results["deviation_map"] = dev.tolist()

    # ── 3. TAU SWEEP ──
    taus = [0.5] if args.smoke else meta["step0"]["tau_grid"]
    flat = dev.flatten()
    for tau in taus:
        thresh = torch.quantile(flat, tau)
        alpha = (dev >= thresh).float()
        router.set_alpha(alpha)
        n_exact = int(alpha.sum().item())
        logger.info(f"tau={tau}: {n_exact}/{alpha.numel()} heads exact-lane")
        ppl_losses = eval_ppl(haste, ppl_seqs, device)
        niah = {s: {c: eval_niah(haste, [t for t in trials_by_seed[s] if t["ctx_len"] == c], device)
                    for c in ctxs} for s in seeds}
        entry = {
            "n_exact_heads": n_exact,
            "alpha": alpha.tolist(),
            "ppl_loss": float(np.mean(ppl_losses)),
            "ppl_losses": ppl_losses,
            "niah_em": {str(s): {str(c): float(np.mean(niah[s][c])) for c in ctxs} for s in seeds},
            "niah_per_trial": {str(s): {str(c): niah[s][c] for c in ctxs} for s in seeds},
        }
        results["_tau"][str(tau)] = entry
        logger.info(f"  tau={tau}: PG19 {entry['ppl_loss']:.4f}; "
                    f"EM {[entry['niah_em'][str(s)][str(c)] for s in seeds for c in ctxs]}")

    # ── write (DEC9) ──
    import subprocess
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=ROOT).decode().strip()
    except Exception:
        commit = "unknown"
    results["_meta"] = {
        "experiment": "E1_step0_split_lane_probe",
        "frozen_meta_sha256": _sha256(FROZEN_META_PATH),
        "commit": commit,
        "smoke": bool(args.smoke),
        "trial_generator": "evaluation/niah_trials.py",
        "ppl_protocol": meta["gist_table"]["ppl"]["protocol"],
        "seeds": seeds,
        "n_per_cell": niah_nper * len(depths),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": device,
        "attn_impl": getattr(base.config, "_attn_implementation", "sdpa"),
        "comparators": meta["gist_table"]["ppl"]["comparators"],
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
