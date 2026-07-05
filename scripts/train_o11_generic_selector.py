#!/usr/bin/env python3
"""
O11 — train the SAME 1536->256->1 LearnedTokenScorer on a GENERIC, needle-free
SIP-style future-attention target (arXiv:2601.14279), to test the residual W1
confound: does *any* supervised head on this architecture reach `learned`
parity, or is *needle-specific* supervision load-bearing?

Design ratified `ship` per REV_2026-06-24_09_o11-generic-supervision-control__methods__r2
(REQ_2026-06-24_09_…; rebuttal REBUT_…__methods). The ONLY thing that differs from the
F21 `learned` scorer (training/train_selector.py + scripts/paper_exp_p0_fixes.py) is the
per-token LABEL: instead of "is-this-an-injected-needle-token", the positive label is
"is-this-token in the top-p of normalized future-attention-received on needle-free PG19".
Architecture, features (frozen final-layer hidden states, dim 1536), optimizer/recipe
(AdamW lr=1e-3 wd=0.01, CosineAnnealingLR T_max=30, 30 epochs, batch 32, grad-clip 1.0,
90/10 split, BCE-with-logits, best-by-val-F1), and the saved state_dict format are all
byte-compatible with the F21 scorer, so the frozen checkpoint drops straight into the
existing W1 panel under strategy="learned".

Label (REQ §2): FA_i = mean_{layers L} mean_{heads} sum_{j>i} alpha_{j->i}, normalized by
the count of future query positions (C-1-i); label_i = 1 iff FA_i is in the top-p fraction
within the chunk. NO needle injection at any point (REQ §3(i)/(ii)).

Gates emitted for the methods read (REQ §3):
  (v)  learnability floor  — held-out val-AUC/F1 of the head on its OWN generic target;
                              a FAILURE verdict downstream is only asserted if AUC >> chance.
  (vii) pre-training label audit — position histogram, top-token exemplars, and the
                              correlation/overlap of the FA label with chunk-local position,
                              token frequency, a digit/caps (ner-proxy) mask, and the
                              attn_h2o quantity (the §7(ii) kinship, measured not assumed).

Split hygiene (F17): trains on PG19 `validation` (eval is `test`).

Usage:
    python scripts/train_o11_generic_selector.py [--seed 42] [--num-examples 2000]
        [--label-frac 0.005] [--pos-weight 50.0] [--layers all] [--epochs 30] [--out-name ...]
"""

import argparse
import hashlib
import json
import os
import random as py_random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, PG19_DATASET_ID
from models.retention import LearnedTokenScorer
# Reuse the CANONICAL feature extractor + training recipe — only the label is new (REQ §2).
from training.train_selector import extract_all_hidden_states, train_selector
from evaluation.long_context_common import force_ipv4  # host IPv6 is broken; PG19 streaming hangs otherwise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_SIZE = 2048
CLEAN_CKPT = os.path.join(ROOT, "checkpoints", "learned_token_scorer_clean.pt")


# ────────────────────────────────────────────────────────────────────────────
# Needle-free PG19 chunks (model-free) — identical chunking to NeedleDetection-
# Dataset MINUS the injection block (REQ §3(i): the injection is REMOVED, not p=0).
# ────────────────────────────────────────────────────────────────────────────

def build_pg19_chunks(tokenizer, num_examples, chunk_size, rng):
    from datasets import load_dataset
    all_ids = []
    with force_ipv4():  # host IPv6 is broken; PG19 streaming hangs otherwise (matches the eval loaders)
        ds = load_dataset(PG19_DATASET_ID, split="validation", streaming=True)
        for example in ds:
            all_ids.extend(tokenizer.encode(example["text"], add_special_tokens=False))
            if len(all_ids) >= num_examples * chunk_size * 2:
                break
    chunks = []
    for _ in range(num_examples):
        start = rng.randint(0, max(0, len(all_ids) - chunk_size - 100))
        chunk_ids = all_ids[start:start + chunk_size]
        if len(chunk_ids) < chunk_size:
            chunk_ids = chunk_ids + [tokenizer.pad_token_id] * (chunk_size - len(chunk_ids))
        chunks.append(chunk_ids[:chunk_size])
    return chunks


# ────────────────────────────────────────────────────────────────────────────
# SIP-style future-attention label (REQ §2) — eager output_attentions pass.
# ────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def future_attention_scores(base_model_eager, chunk_ids, device, layer_set="all", window=128):
    """Per-token FIXED-WINDOW future-attention-received FA_w[C] and the raw attn_h2o quantity h2o[C]
    (sum over layers/heads/queries of attention received incl. self — matches
    scripts/eval_selector_swap.compute_chunked_attn_scores method='h2o'), for the §7(ii) kinship audit.
    Computed on ONE needle-free chunk.

    FA_w[k] = mean_{layers in L} mean_{heads} ( (1/W) * sum_{q=k+1}^{k+W} A[h,q,k] )
      = the AVERAGE attention key k receives from the next W queries. A[h,q,k] is the causal attention
      weight from query q to key k (A[h,q,k]=0 for q<k). The fixed window W gives a CONSTANT denominator,
      replacing the original all-future /(C-1-k) normalization, which exploded at the chunk tail via
      attention recency (per the smoke §3(vii) audit: 90% of positives in the last decile) — REV_…_11
      target fix. Vectorized via a cumulative sum over the query dim:
        sum_{q=k+1}^{k+W} A[h,q,k] = csum[h, min(k+W,C-1), k] - csum[h, k, k]   (csum[h,k,k]=A[h,k,k]).
    """
    seq = torch.tensor(chunk_ids, dtype=torch.long, device=device).unsqueeze(0)
    out = base_model_eager(input_ids=seq, output_attentions=True)
    attentions = out.attentions  # tuple length L, each (1, H, C, C)
    L = len(attentions)
    if layer_set == "all":
        use = range(L)
    else:  # e.g. "14:28" → a contiguous band; pre-registered default is "all"
        lo, hi = (int(x) for x in layer_set.split(":"))
        use = range(lo, hi)

    C = seq.shape[1]
    idx = torch.arange(C, device=device)
    hi_row = torch.clamp(idx + window, max=C - 1)                   # window upper row per key column k
    fa_accum = torch.zeros(C, device=device, dtype=torch.float32)   # mean over layers of (mean over heads of windowed-received)
    h2o_accum = torch.zeros(C, device=device, dtype=torch.float32)  # h2o: sum over layers/heads/queries of received
    n_used = 0
    for li in use:
        A = attentions[li][0].float()                              # (H, C, C) = [head, query, key]
        csum = A.cumsum(dim=1)                                      # (H,C,C): csum[h,j,k] = sum_{q<=j} A[h,q,k]
        csum_hi = csum.gather(1, hi_row.view(1, 1, C).expand(A.shape[0], 1, C)).squeeze(1)  # (H,C): csum[h,hi[k],k]
        csum_self = csum[:, idx, idx]                              # (H,C): csum[h,k,k] = A[h,k,k] (causal)
        recv_w = (csum_hi - csum_self) / float(window)             # (H,C): (1/W) sum_{q=k+1}^{k+W} A[h,q,k]
        fa_accum += recv_w.mean(dim=0)                            # mean over heads → (C,)
        h2o_accum += A.sum(dim=1).sum(dim=0)                       # h2o (unchanged): received incl self, all q, sum heads
        n_used += 1
        del A, csum, csum_hi, csum_self, recv_w
    fa = fa_accum / max(n_used, 1)                                 # mean over layers (C,)
    del out, attentions
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return fa.cpu().numpy(), h2o_accum.cpu().numpy()


def binarize_topp(fa, p, lo, hi):
    """label_i = 1 iff FA_i is in the top-p fraction (of the WHOLE chunk, to hold the ~p positive rate)
    AND i is in the labelable interior [lo, hi) — edges and the partial-window tail (last W positions,
    where the fixed-window denominator is incomplete) are excluded so no position gets an inflated FA.
    """
    C = len(fa)
    cand = np.arange(lo, min(hi, C))
    n_pos = max(1, int(round(p * C)))
    order = cand[np.argsort(-fa[cand])]        # interior indices, descending FA
    labels = np.zeros(C, dtype=np.float32)
    labels[order[:n_pos]] = 1.0
    return labels


# ────────────────────────────────────────────────────────────────────────────
# Pre-training label audit (REQ §3(vii)) + learnability floor (REQ §3(v)).
# ────────────────────────────────────────────────────────────────────────────

import re
_NER_PROXY = re.compile(r"\d|[A-Z]{2,}")       # digit OR ≥2 consecutive capitals (ner-ish proxy)


def _rankcorr(x, y):
    """Spearman rank correlation (numpy-only)."""
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def label_audit(tokenizer, chunks, fa_list, h2o_list, label_list, p):
    """Characterize the FA label so a downstream failure cannot be dismissed as a trivial
    (position / punctuation / entity) target. Reported regardless of outcome (REQ §3(vii))."""
    C = CHUNK_SIZE
    pos_bins = np.zeros(10, dtype=float)       # normalized within-chunk position histogram of positives
    fa_all, pos_all, freq_proxy_all = [], [], []
    h2o_all = []
    ner_hits = ner_total = 0
    token_counter = {}
    # global token frequency over the corpus (proxy; needle-free)
    glob_freq = {}
    for ch in chunks:
        for t in ch:
            glob_freq[t] = glob_freq.get(t, 0) + 1
    total_tok = sum(glob_freq.values())

    for ch, fa, h2o, lab in zip(chunks, fa_list, h2o_list, label_list):
        pos_idx = np.where(lab > 0)[0]
        for k in pos_idx:
            pos_bins[min(9, int(10 * k / C))] += 1
            tok = ch[k]
            token_counter[tok] = token_counter.get(tok, 0) + 1
            dec = tokenizer.decode([tok])
            ner_total += 1
            if _NER_PROXY.search(dec):
                ner_hits += 1
        fa_all.append(fa)
        h2o_all.append(h2o)
        pos_all.append(np.arange(C, dtype=float) / C)
        freq_proxy_all.append(np.array([glob_freq.get(t, 0) / total_tok for t in ch], dtype=float))

    fa_all = np.concatenate(fa_all)
    h2o_all = np.concatenate(h2o_all)
    pos_all = np.concatenate(pos_all)
    freq_all = np.concatenate(freq_proxy_all)

    # overlap of the FA-positive mask with an attn_h2o top-p mask (the §7(ii) kinship, MEASURED)
    h2o_mask = np.zeros_like(h2o_all)
    n_pos_h2o = max(1, int(round(p * len(h2o_all))))
    h2o_mask[np.argsort(-h2o_all)[:n_pos_h2o]] = 1.0
    fa_mask = (np.concatenate(label_list) > 0).astype(float)
    inter = float((fa_mask * h2o_mask).sum())
    union = float(((fa_mask + h2o_mask) > 0).sum())
    h2o_iou = inter / max(union, 1.0)

    # Base ner-proxy rate over ALL tokens (decode each UNIQUE token once, weight by frequency) → enrichment.
    # ner_proxy_enrichment = (ner-rate among FA-positives) / (base ner-rate); >>1 ⇒ the needle-free FA label
    # preferentially marks needle-LIKE (digit/caps) tokens — the analyzer's accidental-detector gate (§3(vii)).
    ner_base_tok = sum(c for t, c in glob_freq.items() if _NER_PROXY.search(tokenizer.decode([t])))
    base_ner_rate = ner_base_tok / max(total_tok, 1)
    pos_ner_rate = ner_hits / max(ner_total, 1)
    ner_enrich = (pos_ner_rate / base_ner_rate) if base_ner_rate > 0 else None

    top_tokens = sorted(token_counter.items(), key=lambda kv: -kv[1])[:25]
    return {
        "positive_rate_realized": round(float(fa_mask.mean()), 5),
        "position_histogram_10bins_norm": [round(float(x / max(pos_bins.sum(), 1)), 4) for x in pos_bins],
        "top_positive_tokens": [{"token": tokenizer.decode([t]), "count": c} for t, c in top_tokens],
        "spearman_fa_vs_position": round(_rankcorr(fa_all, pos_all), 4),
        "spearman_fa_vs_token_freq": round(_rankcorr(fa_all, freq_all), 4),
        "spearman_fa_vs_attn_h2o": round(_rankcorr(fa_all, h2o_all), 4),
        "ner_proxy_overlap_of_positives": round(pos_ner_rate, 4),
        "ner_proxy_base_rate": round(base_ner_rate, 4),
        "ner_proxy_enrichment": (round(ner_enrich, 3) if ner_enrich is not None else None),
        "fa_vs_attn_h2o_topp_iou": round(h2o_iou, 4),
        "note": "FA is mechanistically related to attn_h2o (both attention-received) but NORMALIZED by "
                "future-position count; spearman/IoU quantify the kinship (REQ §7(ii)). High position/freq/"
                "ner correlation would flag a trivial target.",
    }


def roc_auc(scores, labels):
    """ROC-AUC via Mann-Whitney U (numpy-only). labels in {0,1}."""
    labels = labels.astype(int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    rank_pos = ranks[labels == 1].sum()
    auc = (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def val_learnability(scorer, hidden, labels, device):
    """Held-out val-AUC/F1 on the generic target (REQ §3(v)) using the SAME 90/10 split
    train_selector uses internally (n_train = int(0.9*N))."""
    N = hidden.shape[0]
    n_train = int(0.9 * N)
    val_h, val_l = hidden[n_train:], labels[n_train:]
    scorer.eval()
    sc = []
    with torch.no_grad():
        for s in range(0, len(val_h), 32):
            sc.append(scorer(val_h[s:s + 32].to(device)).cpu())
    sc = torch.cat(sc, dim=0).float().numpy().reshape(-1)
    lab = val_l.numpy().reshape(-1)
    preds = (sc > 0).astype(int)
    tp = int(((preds == 1) & (lab == 1)).sum()); fp = int(((preds == 1) & (lab == 0)).sum())
    fn = int(((preds == 0) & (lab == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"val_auc": round(roc_auc(sc, lab), 4), "val_f1": round(float(f1), 4),
            "val_precision": round(prec, 4), "val_recall": round(rec, 4),
            "val_positive_rate": round(float(lab.mean()), 5)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ────────────────────────────────────────────────────────────────────────────

class _ChunkDataset(torch.utils.data.Dataset):
    def __init__(self, chunks, labels):
        self.items = [{"input_ids": torch.tensor(c, dtype=torch.long),
                       "labels": torch.tensor(l, dtype=torch.float)} for c, l in zip(chunks, labels)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="training seed (42 primary; 137/2024 = robustness annex, REQ §6)")
    ap.add_argument("--num-examples", type=int, default=2000, help="PG19 chunks (matches the F21 scorer)")
    ap.add_argument("--label-frac", type=float, default=0.005,
                    help="top-p positive rate; default ~matches the needle scorer's ~0.5% (REQ §2 knob a)")
    ap.add_argument("--pos-weight", type=float, default=50.0, help="held fixed at the F21 regime (REQ §2)")
    ap.add_argument("--layers", type=str, default="all", help="layer set L for future-attention (default all; REQ §2 knob b)")
    ap.add_argument("--fa-window", type=int, default=128,
                    help="future-attention window W (constant denominator). Replaces the all-future /(C-1-i) "
                         "normalization that exploded at the chunk tail via attention recency (REV_…_11 target fix). "
                         "Methods-tunable; labelable interior = [10, C-W).")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out-name", type=str, default=None,
                    help="checkpoint basename; default learned_token_scorer_generic[_s<seed>].pt")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = py_random.Random(args.seed)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    out_name = args.out_name or (f"learned_token_scorer_generic_s{args.seed}.pt"
                                 if args.seed != 42 else "learned_token_scorer_generic.pt")
    save_path = os.path.join(ROOT, "checkpoints", out_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if os.path.exists(save_path) and not args.force:
        raise SystemExit(f"checkpoint exists: {save_path} — pass --force to overwrite")

    print(f"[1/5] PG19 validation chunks (needle-free), seed={args.seed} ...")
    chunks = build_pg19_chunks(tokenizer, args.num_examples, CHUNK_SIZE, rng)
    print(f"  {len(chunks)} chunks of {CHUNK_SIZE}")

    print(f"[2/5] Future-attention labels (eager, layers={args.layers}, W={args.fa_window}, p={args.label_frac}) ...")
    base_eager = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    base_eager.eval()
    fa_list, h2o_list, label_list = [], [], []
    label_lo, label_hi = 10, CHUNK_SIZE - args.fa_window     # labelable interior: skip the edge + the partial-window tail
    for ci, ch in enumerate(chunks):
        fa, h2o = future_attention_scores(base_eager, ch, device, layer_set=args.layers, window=args.fa_window)
        fa_list.append(fa); h2o_list.append(h2o)
        label_list.append(binarize_topp(fa, args.label_frac, label_lo, label_hi))
        if (ci + 1) % 200 == 0:
            print(f"    labeled {ci + 1}/{len(chunks)}")
    realized = float(np.concatenate(label_list).mean())
    print(f"  realized positive rate = {realized:.5f} (target {args.label_frac})")

    print("[3/5] Pre-training label audit (REQ §3(vii)) ...")
    audit = label_audit(tokenizer, chunks, fa_list, h2o_list, label_list, args.label_frac)
    print(f"  spearman(FA,pos)={audit['spearman_fa_vs_position']} spearman(FA,freq)={audit['spearman_fa_vs_token_freq']} "
          f"spearman(FA,h2o)={audit['spearman_fa_vs_attn_h2o']} ner_proxy_overlap={audit['ner_proxy_overlap_of_positives']} "
          f"h2o_topp_IoU={audit['fa_vs_attn_h2o_topp_iou']}")

    print("[4/5] Extract frozen final-layer features (SDPA, matching F21) + train ...")
    extraction_layer = base_eager.config.num_hidden_layers  # final layer (=28), F21 convention
    del base_eager                                          # free the eager (labeling-only) model first
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    # Features MUST come from the SAME attention backend as the F21 clean.pt scorer and the eval-time path
    # (default = SDPA), NOT the eager model used for labeling — otherwise the generic arm would carry a
    # one-sided bf16-rounding feature delta vs `learned` (only the LABEL may differ). Eager is used solely
    # to obtain output_attentions for the label; SDPA is used for the features the head actually consumes.
    base_sdpa = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_sdpa.eval()
    dataset = _ChunkDataset(chunks, label_list)
    hidden, labels = extract_all_hidden_states(base_sdpa, dataset, extraction_layer, batch_size=8, device=device)
    del base_sdpa
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    scorer, best_f1 = train_selector(hidden, labels, hidden.shape[-1],
                                     num_epochs=args.epochs, lr=1e-3, pos_weight=args.pos_weight, device=device)
    learn = val_learnability(scorer, hidden, labels, device)
    print(f"  learnability floor (REQ §3(v)): val_AUC={learn['val_auc']} val_F1={learn['val_f1']}")

    print("[5/5] Save checkpoint + provenance ...")
    torch.save(scorer.state_dict(), save_path)
    ckpt_sha = sha256_file(save_path)
    clean_sha = sha256_file(CLEAN_CKPT) if os.path.exists(CLEAN_CKPT) else None
    if clean_sha is not None and ckpt_sha == clean_sha:
        raise SystemExit("FATAL: generic checkpoint is byte-identical to the needle clean.pt — aborting (REQ §3(iv)).")
    results = {
        "checkpoint": os.path.relpath(save_path, ROOT),
        "checkpoint_sha256": ckpt_sha,
        "clean_ckpt_sha256": clean_sha,
        "target": "SIP-style future-attention BCE (needle-free PG19 validation)",
        "training_seed": args.seed,
        "num_examples": args.num_examples, "chunk_size": CHUNK_SIZE,
        "label_frac": args.label_frac, "positive_rate_realized": round(realized, 5),
        "pos_weight": args.pos_weight, "layers": args.layers, "epochs": args.epochs,
        "fa_window": args.fa_window, "label_interior": [10, CHUNK_SIZE - args.fa_window],
        "extraction_layer": extraction_layer, "hidden_dim": int(hidden.shape[-1]),
        "feature_extraction_backend": "sdpa (matches F21 clean.pt + eval-time _extract_hidden_states)",
        "label_attention_backend": "eager (output_attentions; labels only, not features)",
        "best_val_f1_during_training": round(float(best_f1), 4),
        "learnability_floor": learn,        # REQ §3(v)
        "label_audit": audit,               # REQ §3(vii)
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "split": "validation (selector); eval is test — F17 leak-free",
        "ratified_by": "REV_2026-06-24_09_o11-generic-supervision-control__methods__r2",
        "_meta": {"cli_args": vars(args),
                  "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown"},
    }
    res_path = os.path.join(ROOT, f"o11_generic_selector_train_s{args.seed}.json")
    if os.path.exists(res_path) and not args.force:
        raise SystemExit(f"results JSON exists: {res_path} — pass --force to overwrite")
    json.dump(results, open(res_path, "w"), indent=2)
    print(f"  saved {save_path}\n  sha256={ckpt_sha}\n  results → {res_path}\n  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
