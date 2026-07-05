#!/usr/bin/env python3
"""
A2 — Downstream-likelihood self-distillation label miner (HASTE v2, milestone M3).

For every fixed 64-token span of a needle-free PG19 TRAIN chunk, measure the frozen
1.5B Qwen's MEASURED end-task contribution of that span to a synthesized continuation:

    Delta_i = log p(y | span_i, q)  -  log p(y | (empty), q)

where (q, y) are synthesized from generic prose (q = an instruction + the sentence that
PRECEDES the span region; y = the sentence that FOLLOWS it). The label is the model's own
answer-likelihood delta, NOT an attention statistic and NOT a needle template — this is the
"mechanistically disjoint" generic target the F28 negative left open (research/...METHOD §A.4,
card A2; DEC15).

The miner also runs the SS A.4 disjointness gate on a HELD-OUT PG19 slice (split='validation',
disjoint from the train Delta-mining chunks): per-span Spearman(Delta, anchor) with a CLUSTER-bootstrap
UPPER-CI bound (resample PG19 chunks, not flattened spans — REV_2026-06-27_02 BLOCKER-1) against the
SEVEN canonical anchors {attn_h2o, attn_snapkv, attn_mass_mean, needle_supervised_target, recency_prior,
proximity_to_probe, lexical_overlap_with_y} imported from evaluation.paper_artifact.DISJOINTNESS_ANCHORS,
emitting the `_meta.disjointness_gate` block that `evaluation/paper_artifact.assert_disjointness_gate`
machine-checks (fail-closed). The gate FAILS CLOSED if clean.pt is absent or any anchor is degenerate
(all-zero / constant) — no zeros-substituted "pass" (BLOCKER-2). gate_pass is recorded but NEVER suppresses
output for a real gate: a failing gate downgrades the arm to INDETERMINATE downstream; the miner logs it
honestly. (--smoke without clean.pt emits a NON-headline artifact with no gate_pass=True block.)

Outputs (no-clobber; --force to overwrite):
  <out-name>.json   per-chunk {chunk_ids, span_bounds, span_deltas} + _meta (gate block + provenance)

Read-only contract notes honored:
  * Force IPv4 (host IPv6 broken; PG19 stream hangs otherwise) — evaluation.long_context_common.force_ipv4.
  * LC_ALL set for deterministic tokenization locale; NO HF_HUB_OFFLINE (we DO need to stream PG19).
  * PG19 TRAIN for mining (F17 leak discipline; eval is 'test', the gate held-out slice is 'validation').
  * Frozen backbone, no GPU training here. Re-uses compute_chunked_attn_scores (eval_selector_swap) for the
    attn_h2o / attn_snapkv anchors so the gate comparison is apples-to-apples with the panel.

Usage:
    python scripts/mine_downstream_labels.py [--seed 42] [--num-chunks 2000] [--span 64]
        [--gate-chunks 200] [--out-name downstream_labels_s42] [--smoke] [--force]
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
import torch.nn.functional as F

os.environ.setdefault("LC_ALL", "C.UTF-8")          # deterministic tokenization locale
# NOTE: do NOT set HF_HUB_OFFLINE — PG19 must stream from the hub.

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, PG19_DATASET_ID
from models.retention import LearnedTokenScorer
# §A.4 SURPRISE gate (REQ R3-7): the gated signal MUST be the SAME per-token base-forward NTP loss the
# Arm-A selector consumes in run_haste, so we import the canonical function rather than re-derive it.
from models.retention import base_forward_surprise
# O16 TIE (REQ T2-1/T2-2): the mined/gated TIE signal MUST be the SAME function Arm-A --strategy tie
# selection consumes in run_haste (eval==miner alignment, ε=1e-4) — import it, never re-derive.
from models.retention import base_forward_tie
from evaluation.long_context_common import force_ipv4
from evaluation.niah_trials import PG19_TRAIN_SPLIT          # 'train'
# Reuse the EXACT anchor routines the panel uses (apples-to-apples for the gate):
from scripts.eval_selector_swap import compute_chunked_attn_scores
# Reuse the CANONICAL feature extractor so the needle_supervised_target anchor sees the SAME
# feature distribution clean.pt was trained on (REV_2026-06-27_02 code MAJOR-3, byte-faithful).
from training.train_selector import extract_all_hidden_states
# §A.4 canonical constants — single source of truth (REV_2026-06-27_02 code MAJOR-4). The miner
# MUST NOT keep a private copy of the anchor list / threshold that can drift from the asserter.
from evaluation.paper_artifact import DISJOINTNESS_ANCHORS, DISJOINTNESS_THRESHOLD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_SIZE = 2048                                            # block-compatible with M2 / F21
SPAN_DEFAULT = 64                                            # fixed span granularity (M2 block size)
CLEAN_CKPT = os.path.join(ROOT, "checkpoints", "learned_token_scorer_clean.pt")

# REV_2026-06-27_02 r2 BLOCKER-2: a HEADLINE §A.4 gate may only be stamped if there are at least
# this many held-out PG19 CLUSTERS (chunks). This MATCHES cluster_spearman_upper_ci's bootstrap
# floor (below 8 clusters it cannot bootstrap and returns the point estimate as its own "upper" CI —
# which is NOT a real certification). A run with fewer clusters (incl. --smoke) emits a NON-headline
# artifact (_meta.smoke_no_headline_gate) that cannot train/eval a headline arm. Single source of truth.
MIN_HEADLINE_CHUNKS = 8

# The §A.4 anchors + threshold are IMPORTED from evaluation.paper_artifact (canonical set):
ANCHORS = DISJOINTNESS_ANCHORS                              # 7-anchor set (5 attention/needle/recency + 2 locality)
GATE_THRESHOLD = DISJOINTNESS_THRESHOLD                     # 0.3 (headline-admissible)
GRANULARITY = "span"                                        # token/span/block — we label per 64-tok span
# The label-free SURPRISE gate (REQ R3-7) is consumed PER-TOKEN by Arm-A selection, so it is gated at
# token granularity (anchors recomputed with span_len=1 so they are token-aligned to the surprise vector).
GRANULARITY_TOKEN = "token"
# Arm name for the label-free surprise gate (parallel to the downstream_delta arm). Stamped into
# generic_headline_arms / disjointness_gate exactly like the downstream arm so the §A.4 asserter checks it.
SURPRISE_ARM = "surprise_label_free"
# O16 TIE (REQ T2-8d). ONE run_tie_mine run emits BOTH gates from the same per-chunk TIE vector:
#   • TIE_TOKEN_ARM — the Step-1 raw-TIE pre-check gate (TOKEN granularity). Recorded under
#     disjointness_gate but NOT declared in generic_headline_arms (the §A.4 asserter loops only over
#     generic_headline_arms, so this is an extra, ignored-by-the-trainer block the verdict reads).
#   • tie_span_s{seed} — the Step-2 trainer's gate (SPAN granularity), the ONLY generic_headline_arm,
#     paired with the mined `span_ties` labels. Mirrors downstream_delta_s{seed} so the trainer path is
#     identical (it just reads `span_ties` instead of `span_deltas`).
TIE_TOKEN_ARM = "tie_token_label_free"
TIE_W_DEFAULT = 128                                        # REQ T2-4: banded-local window, FROZEN headline


def tie_gate_meta_block(token_gate, span_gate, has_labels, span_arm):
    """PURE assembly of the TIE _meta gate fragment (REQ T2-8d), unit-testable without a GPU.

    The load-bearing branching the §A.4 asserter + trainer depend on lives here, isolated:
      • disjointness_gate — {TIE_TOKEN_ARM: token_gate, span_arm: span_gate} for whichever is non-None;
      • step1_token_gate_arm — TIE_TOKEN_ARM when the token gate is present (the Step-1 verdict reads it);
      • generic_headline_arms — [span_arm] ONLY when the SPAN gate is present AND labels were mined. So
        `assert_disjointness_gate` loops over the SPAN arm (the trainer's gate) but NOT the extra TOKEN
        arm; a gate-only (--num-chunks 0) Step-1 artifact declares NO trainable headline arm.
    Returns a dict to merge into _meta (empty when neither gate is present — caller stamps the smoke marker)."""
    frag = {}
    dg = {}
    if token_gate is not None:
        dg[TIE_TOKEN_ARM] = token_gate
    if span_gate is not None:
        dg[span_arm] = span_gate
    if dg:
        frag["disjointness_gate"] = dg
        if token_gate is not None:
            frag["step1_token_gate_arm"] = TIE_TOKEN_ARM
        if span_gate is not None and has_labels:
            frag["generic_headline_arms"] = [span_arm]
    return frag


# ────────────────────────────────────────────────────────────────────────────
# Numpy-only Spearman (matches scripts/train_o11_generic_selector._rankcorr) +
# a CLUSTER bootstrap UPPER-CI bound (conservative direction for the gate).
# ────────────────────────────────────────────────────────────────────────────

class DegenerateAnchorError(RuntimeError):
    """Raised when an anchor (or Δ) vector is constant/all-zero — the gate CANNOT certify
    disjointness against a degenerate signal, so it must FAIL CLOSED rather than report
    rho=0 (a constant anchor would otherwise spuriously "pass")."""


def _rankcorr(x, y):
    """Spearman rank correlation (numpy-only).

    Raises DegenerateAnchorError on a constant input — a degenerate anchor cannot be certified
    disjoint (the old behaviour of returning 0.0 was the BLOCKER-2 loophole: a constant or
    all-zero anchor would silently pass the gate). Callers that legitimately tolerate a tiny
    bootstrap resample with zero variance must catch this; the gate path must NOT (fail-closed)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if len(x) < 2:
        raise DegenerateAnchorError("rankcorr needs >=2 points")
    if np.std(x) == 0 or np.std(y) == 0:
        raise DegenerateAnchorError("constant vector (std==0) — cannot rank-correlate")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def assert_anchor_nondegenerate(name, vec):
    """Fail-closed guard (BLOCKER-2): an anchor vector that is all-zero or constant (std==0)
    cannot be certified mechanistically disjoint, so we RAISE rather than substitute zeros."""
    v = np.asarray(vec, dtype=float)
    if v.size == 0:
        raise DegenerateAnchorError(f"anchor '{name}' is empty")
    if np.allclose(v, 0.0):
        raise DegenerateAnchorError(f"anchor '{name}' is all-zero (degenerate) — gate fails closed")
    if float(np.std(v)) == 0.0:
        raise DegenerateAnchorError(f"anchor '{name}' is constant (std==0) — gate fails closed")


def cluster_spearman_upper_ci(delta_by_chunk, anchor_by_chunk, n_boot=1000, ci=0.95, seed=0):
    """CLUSTER bootstrap UPPER bound of |Spearman(Δ, anchor)| (REV_2026-06-27_02 BLOCKER-1).

    Spans drawn from the same PG19 chunk / (q,y) draw are NOT independent, so resampling flattened
    span indices (the old `spearman_upper_ci`) understates the CI and is anti-conservative. Here each
    bootstrap draw resamples CHUNKS with replacement, pools their spans, and computes one Spearman on
    the pooled spans. The 97.5th-percentile of |rho| over draws is the cluster-level upper CI.

    Args:
      delta_by_chunk:  list of 1-D arrays — per-chunk per-span Δ (one array per held-out chunk).
      anchor_by_chunk: list of 1-D arrays — per-chunk per-span anchor values, aligned to delta_by_chunk.
    Returns:
      (point, upper, n_chunks, n_spans). `point` is |Spearman| on the fully-pooled spans; `upper` is
      the cluster-bootstrap 97.5th percentile (the value the gate compares to the threshold).
    The gate is conservative: comparing the UPPER CI to the threshold means cluster noise can only
    make the gate HARDER to pass, never spuriously pass.
    """
    delta_by_chunk = [np.asarray(d, dtype=float) for d in delta_by_chunk]
    anchor_by_chunk = [np.asarray(a, dtype=float) for a in anchor_by_chunk]
    n_chunks = len(delta_by_chunk)
    pooled_d = np.concatenate(delta_by_chunk) if n_chunks else np.array([])
    pooled_a = np.concatenate(anchor_by_chunk) if n_chunks else np.array([])
    n_spans = int(pooled_d.size)
    # Fail-closed on a degenerate pooled anchor / Δ (BLOCKER-2): _rankcorr raises, we do NOT swallow.
    point = abs(_rankcorr(pooled_d, pooled_a))
    if n_chunks < MIN_HEADLINE_CHUNKS:
        # Too few clusters to bootstrap meaningfully — return the point estimate as its own upper
        # bound. This is NOT a real certification: the caller (compute_disjointness_gate / the miner
        # main) must NOT stamp a HEADLINE gate when n_chunks < MIN_HEADLINE_CHUNKS (REV r2 BLOCKER-2).
        return point, point, n_chunks, n_spans
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    chunk_idx = np.arange(n_chunks)
    for b in range(n_boot):
        pick = rng.choice(chunk_idx, size=n_chunks, replace=True)        # resample CHUNKS
        d = np.concatenate([delta_by_chunk[i] for i in pick])
        a = np.concatenate([anchor_by_chunk[i] for i in pick])
        try:
            boots[b] = abs(_rankcorr(d, a))
        except DegenerateAnchorError:
            # A resample that happens to draw an all-identical pooled vector is uninformative;
            # treat it as |rho|=0 for THIS draw only (the pooled-point estimate above already
            # fail-closed on a globally-degenerate anchor).
            boots[b] = 0.0
    upper = float(np.percentile(boots, (1 + ci) / 2 * 100))
    return point, upper, n_chunks, n_spans


# ────────────────────────────────────────────────────────────────────────────
# Needle-free PG19 chunk stream (TRAIN for mining; VALIDATION for the gate slice).
# Mirrors NeedleDetectionDataset / build_pg19_chunks chunking minus any needle injection.
# A `skip_tokens` lets the held-out gate slice be drawn DISJOINT from the mining pool.
# ────────────────────────────────────────────────────────────────────────────

# REV_2026-06-27_02 r2 BLOCKER-3: the held-out PG19 `validation` gate slice is drawn with this seed
# offset. The post-training trained-selector gate (train_downstream_selector.gate_trained_selector) MUST
# score the IDENTICAL slice, so the offset is a named constant reused by both the miner and the trainer
# (do NOT re-roll a different RNG). Likewise GATE_SYNTH_SEED_OFFSET fixes the (q,y) synthesis RNG for the
# gate slice so probe placement / y is byte-identical across the mining-Δ gate and the trained gate.
GATE_SLICE_SEED_OFFSET = 7
GATE_SYNTH_SEED_OFFSET = 11
GATE_SPLIT = "validation"


def build_gate_slice(tokenizer, gate_chunks, chunk_size, seed):
    """Build the held-out PG19 `validation` gate slice EXACTLY as the miner's §A.4 gate uses it
    (REV_2026-06-27_02 r2 BLOCKER-3). Single source of truth so the post-training trained-selector
    gate scores the IDENTICAL chunks the mining-Δ gate used: split=GATE_SPLIT, RNG = Random(seed +
    GATE_SLICE_SEED_OFFSET). Returns a list of token-id lists.
    """
    return build_pg19_chunks(tokenizer, gate_chunks, chunk_size,
                             py_random.Random(seed + GATE_SLICE_SEED_OFFSET), split=GATE_SPLIT)


def build_pg19_chunks(tokenizer, num_chunks, chunk_size, rng, split, skip_tokens=0):
    all_ids = []
    target = (num_chunks * chunk_size * 2) + skip_tokens
    with force_ipv4():                                     # host IPv6 broken; stream hangs otherwise
        from datasets import load_dataset
        ds = load_dataset(PG19_DATASET_ID, split=split, streaming=True)
        for example in ds:
            all_ids.extend(tokenizer.encode(example["text"], add_special_tokens=False))
            if len(all_ids) >= target:
                break
    pool = all_ids[skip_tokens:] if skip_tokens else all_ids
    chunks = []
    for _ in range(num_chunks):
        hi = max(0, len(pool) - chunk_size - 100)
        start = rng.randint(0, hi) if hi > 0 else 0
        c = pool[start:start + chunk_size]
        if len(c) < chunk_size:
            c = c + [tokenizer.pad_token_id] * (chunk_size - len(c))
        chunks.append(c[:chunk_size])
    return chunks


# ────────────────────────────────────────────────────────────────────────────
# (q, y) synthesis from generic prose (OPEN DESIGN CHOICE — see report §e).
#
# Default form: pick a contiguous "probe region" inside the chunk. The PRECEDING ~24 tokens are
# wrapped as q = INSTR + preceding-sentence-text; the FOLLOWING ~24 tokens are y = the next-sentence
# continuation. Every fixed span in the chunk is then scored for how much conditioning on it raises
# log p(y | span, q). This makes "is this span worth keeping?" = "does it raise the model's own
# end-task likelihood of the held-out continuation?" — generic by construction, no needle.
#
# Tokenization discipline: q and y are tokenized ONCE (q_ids, y_ids) and reused byte-identically in
# BOTH the baseline ([q;y]) and every conditioned ([span;q;y]) forward, so Delta has no
# tokenization-artifact term (the span is prepended as raw ids; q/y ids never re-tokenized).
# ────────────────────────────────────────────────────────────────────────────

INSTR_IDS_CACHE = {}


def synth_qy(tokenizer, chunk_ids, span_len, rng, q_ctx=24, y_len=24):
    """Build (q_ids, y_ids, span_region) for one chunk.

    Returns:
      q_ids: list[int]  — instruction prefix + preceding-context ids (tokenized once)
      y_ids: list[int]  — continuation ids (tokenized once)
      probe_lo, probe_hi: int — the chunk interval [q_ctx-region | y-region] is excluded from
                                candidate spans (a span overlapping q or y would trivially leak y).
    """
    instr = "Continue the passage faithfully.\n"
    if instr not in INSTR_IDS_CACHE:
        INSTR_IDS_CACHE[instr] = tokenizer.encode(instr, add_special_tokens=False)
    instr_ids = INSTR_IDS_CACHE[instr]

    C = len(chunk_ids)
    # Place the probe region in the chunk interior so spans exist on BOTH sides.
    lo = rng.randint(q_ctx + span_len + 4, max(q_ctx + span_len + 5, C - y_len - span_len - 4))
    q_region = chunk_ids[lo - q_ctx:lo]                    # preceding sentence (proxy)
    y_region = chunk_ids[lo:lo + y_len]                    # following sentence (the continuation)
    q_ids = instr_ids + q_region
    y_ids = y_region
    probe_lo, probe_hi = lo - q_ctx, lo + y_len            # exclude this interval from candidate spans
    return q_ids, y_ids, probe_lo, probe_hi


# ────────────────────────────────────────────────────────────────────────────
# Teacher-forced y-logprob, baseline and span-conditioned.
# ────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _y_logprob_from_logits(logits_row, y_ids, device):
    """Sum teacher-forced logprobs of y given the logits at the positions that PREDICT y.

    logits_row: (T, V) for ONE sequence ending in [...; y]. The logit at position p predicts token
    p+1, so the logprob of y_ids[t] is read from logit row (y_start - 1 + t). Caller passes the row
    sliced to the full sequence; we index the last len(y) prediction positions.
    """
    yt = torch.tensor(y_ids, dtype=torch.long, device=device)
    n_y = len(y_ids)
    # positions predicting y are the last n_y prediction slots: rows [-(n_y+1) : -1]
    pred = logits_row[-(n_y + 1):-1, :].float()            # (n_y, V)
    logp = F.log_softmax(pred, dim=-1)
    return float(logp.gather(1, yt.view(-1, 1)).sum().item())


@torch.no_grad()
def baseline_logprob(model, q_ids, y_ids, device):
    """log p(y | (empty), q): ONE forward on [q; y], sum teacher-forced y logprobs. Once per chunk."""
    seq = torch.tensor([q_ids + y_ids], dtype=torch.long, device=device)
    logits = model(input_ids=seq).logits[0]                # (q+y, V)
    return _y_logprob_from_logits(logits, y_ids, device)


@torch.no_grad()
def conditioned_logprobs(model, span_lists, q_ids, y_ids, device, pad_id):
    """log p(y | span_i, q) for ALL spans of a chunk in ONE left-padded batched forward.

    Each row is [span_i; q; y]. Spans share q,y but may differ in length only if span_len varies;
    here span_len is FIXED so all rows are equal length and no padding is needed — but we keep the
    left-pad + attention-mask machinery so a variable terminal span (chunk tail) is also correct.

    Left-padding correctness: pad on the LEFT with pad_id, build an attention_mask that is 0 over the
    pad and 1 over real tokens, and pass position_ids that start at 0 at the first REAL token (so RoPE
    sees the same offsets a right-aligned sequence would). Because every row ends in [...; y] and we
    read the LAST n_y+1 logit rows, the y-prediction positions align across rows regardless of left
    pad width. Returns list[float] aligned to span_lists.
    """
    rows = [list(s) + q_ids + y_ids for s in span_lists]
    maxlen = max(len(r) for r in rows)
    B = len(rows)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, maxlen), dtype=torch.long, device=device)
    pos = torch.zeros((B, maxlen), dtype=torch.long, device=device)
    for i, r in enumerate(rows):
        L = len(r)
        input_ids[i, maxlen - L:] = torch.tensor(r, dtype=torch.long, device=device)
        attn[i, maxlen - L:] = 1
        pos[i, maxlen - L:] = torch.arange(L, device=device)   # RoPE positions start at 0 at first real tok
    logits = model(input_ids=input_ids, attention_mask=attn, position_ids=pos).logits  # (B, maxlen, V)
    out = []
    for i in range(B):
        out.append(_y_logprob_from_logits(logits[i], y_ids, device))
    return out


# ────────────────────────────────────────────────────────────────────────────
# Anchor signals on the HELD-OUT gate slice (per-span, mean over the 64 tokens).
# ────────────────────────────────────────────────────────────────────────────

def _span_bounds(C, span_len, probe_lo=None, probe_hi=None):
    """Fixed contiguous 64-token spans tiling [0, C); drop a span if it overlaps [probe_lo, probe_hi)."""
    bounds = []
    for s in range(0, C - span_len + 1, span_len):
        e = s + span_len
        if probe_lo is not None and not (e <= probe_lo or s >= probe_hi):
            continue                                       # span overlaps q/y region — would leak y
        bounds.append((s, e))
    return bounds


def _per_span_mean(per_token, bounds):
    """Mean of a (C,) per-token vector over each span."""
    return np.array([float(np.mean(per_token[s:e])) for (s, e) in bounds], dtype=float)


class _SingleChunkDataset(torch.utils.data.Dataset):
    """One-chunk dataset so the CANONICAL extract_all_hidden_states can be re-used verbatim
    (it expects a dataset yielding {'input_ids','labels'})."""

    def __init__(self, chunk_ids):
        self.items = [{"input_ids": torch.tensor(chunk_ids, dtype=torch.long),
                       "labels": torch.zeros(len(chunk_ids), dtype=torch.float)}]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@torch.no_grad()
def needle_supervised_per_token(scorer, base_sdpa, chunk_ids, device, dtype):
    """The needle-supervised clean.pt scorer's per-token output on a chunk.

    Anchor `needle_supervised_target` (REV_2026-06-27_02 code MAJOR-3): use the CANONICAL
    `training.train_selector.extract_all_hidden_states` so the feature distribution is BYTE-FAITHFUL
    to clean.pt's training path (same embed + layers[0:L], same final-layer index, same .float()
    cast). The previous inline re-implementation could drift from clean.pt's features and make the
    anchor an apples-to-oranges comparison. Then apply clean.pt's scorer to those features.
    Returns (C,) numpy.
    """
    extraction_layer = base_sdpa.config.num_hidden_layers   # final layer (F21 convention)
    ds = _SingleChunkDataset(chunk_ids)
    hidden, _ = extract_all_hidden_states(base_sdpa, ds, extraction_layer,
                                          batch_size=1, device=device)   # (1, C, D) float32
    scores = scorer(hidden.to(device))                      # (1, C)
    return scores[0].float().cpu().numpy()


def proximity_to_probe_per_span(C, span_len, bounds, probe_lo, probe_hi):
    """Anchor `proximity_to_probe` (REV_2026-06-27_02 methods-opus MAJOR-2): per-SPAN negative
    normalized distance from the span center to the probe (q/y region) center.

        prox_i = -|span_center_i - probe_center| / C

    Higher (closer to 0) = the span sits NEAR the q/y probe. Δ is loaded by construction with a
    local-continuation bias toward spans near the probe; this anchor probes that artifact directly.
    Returns a per-span (len(bounds),) numpy array aligned to `bounds`.
    """
    probe_center = 0.5 * (probe_lo + probe_hi)
    out = np.empty(len(bounds), dtype=float)
    for i, (s, e) in enumerate(bounds):
        center = 0.5 * (s + e)
        out[i] = -abs(center - probe_center) / max(C, 1)
    return out


def lexical_overlap_with_y_per_span(chunk_ids, bounds, y_ids):
    """Anchor `lexical_overlap_with_y` (REV_2026-06-27_02 methods-opus MAJOR-2): per-SPAN token-set
    Jaccard of the span's token ids vs the y (continuation) token ids.

        jac_i = |set(span_i) ∩ set(y)| / |set(span_i) ∪ set(y)|

    A span that lexically overlaps the model's local continuation raises log p(y|span,q) by
    construction; this anchor probes that bias directly. Returns a per-span (len(bounds),) array.
    """
    y_set = set(int(t) for t in y_ids)
    out = np.empty(len(bounds), dtype=float)
    for i, (s, e) in enumerate(bounds):
        span_set = set(int(t) for t in chunk_ids[s:e])
        union = span_set | y_set
        out[i] = (len(span_set & y_set) / len(union)) if union else 0.0
    return out


@torch.no_grad()
def attn_anchor_per_token(base_eager, chunk_ids, device, method):
    """attn_h2o / attn_snapkv per-token (C,) for ONE chunk, via the panel's exact routine."""
    chunk_scores = compute_chunked_attn_scores(base_eager, chunk_ids[:CHUNK_SIZE], device, method=method)
    # one 2048-chunk in, one (1, C) tensor out
    return chunk_scores[0][0].float().cpu().numpy()


def attn_mass_mean_per_token(h2o_per_token, snapkv_per_token):
    """attn_mass_mean: an aggregate attention-mass proxy = mean of the two normalized mass signals.

    Both h2o (received mass summed over layers/queries) and snapkv (recent-window received) are
    attention-mass quantities; we z-normalize each and average so the anchor captures the
    attention-voting CLASS, not a single heuristic (DISJOINTNESS_ANCHORS rationale)."""
    def _z(v):
        v = np.asarray(v, dtype=float)
        return (v - v.mean()) / (v.std() + 1e-8)
    return 0.5 * (_z(h2o_per_token) + _z(snapkv_per_token))


def recency_prior_per_token(C):
    """recency_prior: monotone position prior arange(C)/C (later = higher), the `recent` selector's signal."""
    return np.arange(C, dtype=float) / max(C - 1, 1)


def compute_chunk_anchors(ch, bounds, y_ids, plo, phi, span_len,
                          base_eager, base_sdpa, scorer, device, dtype):
    """The 7 canonical §A.4 anchors for ONE gate-slice chunk, mean-pooled per span (BLOCKER-3).

    SINGLE SOURCE OF TRUTH for the per-chunk anchor maths: BOTH the miner's mining-Δ gate AND the
    trainer's post-training trained-selector gate (train_downstream_selector.gate_trained_selector)
    call this, so the anchors are computed byte-identically against either "target" series. Requires
    a needle clean.pt-backed `scorer` (the needle_supervised_target anchor) — pass scorer=None ONLY for
    a non-headline path that omits that anchor. Returns {anchor_name: per-span (len(bounds),) np.array}.
    """
    out = {}
    h2o_t = attn_anchor_per_token(base_eager, ch, device, "h2o")
    snap_t = attn_anchor_per_token(base_eager, ch, device, "snapkv")
    mass_t = attn_mass_mean_per_token(h2o_t, snap_t)
    rec_t = recency_prior_per_token(len(ch))
    out["attn_h2o"] = _per_span_mean(h2o_t, bounds)
    out["attn_snapkv"] = _per_span_mean(snap_t, bounds)
    out["attn_mass_mean"] = _per_span_mean(mass_t, bounds)
    out["recency_prior"] = _per_span_mean(rec_t, bounds)
    out["proximity_to_probe"] = proximity_to_probe_per_span(len(ch), span_len, bounds, plo, phi)
    out["lexical_overlap_with_y"] = lexical_overlap_with_y_per_span(ch, bounds, y_ids)
    if scorer is not None:
        ns_t = needle_supervised_per_token(scorer, base_sdpa, ch, device, dtype)
        out["needle_supervised_target"] = _per_span_mean(ns_t, bounds)
    return out


@torch.no_grad()
def surprise_per_token(base_model, chunk_ids, device):
    """The canonical Direction-B per-token SURPRISE signal on ONE chunk (REQ R3-7).

    Calls `models.retention.base_forward_surprise` (a PLAIN base forward — no HASTE soft state, LoRA
    DISABLED) so the gated signal here is BYTE-IDENTICAL to the per-token NTP loss Arm-A selection
    consumes in `run_haste`: the §A.4 gate certifies the EXACT signal that drives retention, not a
    re-implementation that could drift. Returns (C,) numpy (position 0 = 0 by the shared CE convention).
    """
    input_ids = torch.tensor([list(chunk_ids)], dtype=torch.long, device=device)
    sup = base_forward_surprise(base_model, input_ids)      # (1, C)
    return sup[0].float().cpu().numpy()


def tie_per_token(base_model, chunk_ids, device, W):
    """The canonical O16 per-token TIE signal on ONE chunk (REQ T2-1/T2-2):
    `TIE_i = surprise_local − surprise_full`, `TIE_i := 0` for `i < W`.

    Calls `models.retention.base_forward_tie` — the SAME function Arm-A `--strategy tie` selection
    consumes in `run_haste` — so the gated/mined TIE here is BYTE-IDENTICAL to the per-token signal
    that drives retention (`tests/test_tie_eval_miner_alignment.py`, ε=1e-4), not a re-implementation
    that could drift. W = the banded-local window (FROZEN 128 for the headline; the band guard sweeps
    {64,256} in the Step-1 probe). Returns (C,) numpy (positions 0..W-1 = 0 by the T2-7 zeroing)."""
    input_ids = torch.tensor([list(chunk_ids)], dtype=torch.long, device=device)
    tie = base_forward_tie(base_model, input_ids, int(W))   # (1, C)
    return tie[0].float().cpu().numpy()


# ────────────────────────────────────────────────────────────────────────────

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def chunk_ids_sha(chunk_ids):
    """SHA-256 of a chunk's token-id list (R5-3 — slice identity = CONTENT, not just geometry).

    The R4-2 slice id hashes only the GEOMETRY (probe interval + span tiling); two held-out slices with
    the SAME length/seed but DIFFERENT chunk token content would tile identically and pass the geometry
    check. This hashes the chunk token ids themselves (a digest, not the full ids, to keep the JSON small)
    so the trained gate can assert it is scoring the IDENTICAL TEXT — not merely the identical tiling — the
    mining-Δ gate scored. Fail-closed on a mismatch."""
    canon = json.dumps([int(t) for t in chunk_ids], separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def gate_slice_id(gate_slice_per_chunk):
    """Content hash of the gate slice's per-chunk probe-interval + span tiling + chunk-content sha (R4-2/R4-3/R5-3).

    A canonical digest of the EXACT (probe_lo, probe_hi, span_bounds, chunk_ids_sha) the mining-Δ gate
    scored. The trainer's post-training gate recomputes the slice independently and re-hashes it; a mismatch
    in the digest means the two gates did NOT tile the SAME chunk content identically, so the trained gate
    FAILS CLOSED. R5-3 folds the per-chunk `chunk_ids_sha` into the hashed input so TEXT identity (not just
    tiling) is verified — the RNG/tiling can be identical-by-construction while the underlying PG19 content
    differs (e.g. a stream/split drift); without the content sha that would silently miscompare."""
    canon = json.dumps(
        [[r["probe_lo"], r["probe_hi"], r["span_bounds"], r.get("chunk_ids_sha")]
         for r in gate_slice_per_chunk],
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def compute_disjointness_gate(arm_name, delta_by_chunk, anchor_by_chunk, seed, granularity=GRANULARITY):
    """Build one `_meta.disjointness_gate[arm]` block from held-out PER-CHUNK Δ + anchors.

    delta_by_chunk:  list of per-chunk per-(span|token) target arrays (one per held-out chunk).
    anchor_by_chunk: {anchor_name: list of per-chunk per-(span|token) anchor arrays, aligned to delta_by_chunk}.
    granularity:     "span" (downstream_delta, mean-pooled 64-tok spans — DEFAULT, byte-identical to the M3a
                     path) or "token" (the label-free SURPRISE gate, span_len=1 token-aligned). The maths
                     are IDENTICAL — granularity only stamps the provenance string the asserter records;
                     for the surprise gate the "spans" ARE single tokens (one element per chunk token).

    Uses the CLUSTER bootstrap (resample chunks) so non-independence of same-chunk samples is honored
    (REV_2026-06-27_02 BLOCKER-1). FAILS CLOSED on a degenerate anchor (BLOCKER-2) — _rankcorr raises
    and we let it propagate. Emits exactly the shape assert_disjointness_gate enforces, plus n_chunks
    (the cluster count) and n_spans (the pooled sample count):
      spearman_upper_ci: {anchor: rho_upper}, threshold, gate_pass, n_held_out (=n_spans), granularity.
    gate_pass == (max_anchor |rho_upper| < threshold), evaluated at the CLUSTER level.
    """
    upper_ci, point_ci = {}, {}
    n_chunks = n_spans = 0
    for a in ANCHORS:
        pt, up, nc, ns = cluster_spearman_upper_ci(delta_by_chunk, anchor_by_chunk[a], seed=seed)
        upper_ci[a] = round(up, 4)
        point_ci[a] = round(pt, 4)
        n_chunks, n_spans = nc, ns
    worst = max(abs(v) for v in upper_ci.values())
    return {
        "spearman_upper_ci": upper_ci,
        "spearman_point": point_ci,                        # extra (logged, not required by the asserter)
        "threshold": GATE_THRESHOLD,
        "gate_pass": bool(worst < GATE_THRESHOLD),
        "n_held_out": int(n_spans),                        # asserter provenance = pooled spans/tokens
        "n_spans": int(n_spans),                           # explicit (REV BLOCKER-1)
        "n_chunks": int(n_chunks),                         # cluster count (REV BLOCKER-1)
        "bootstrap": "cluster_by_pg19_chunk",
        "granularity": granularity,
    }


def run_surprise_gate(args, tokenizer, dtype, device, out_path, t0):
    """§A.4 disjointness gate for the LABEL-FREE per-token SURPRISE signal (REQ R3-7).

    Mirrors the downstream_delta gate one-for-one, but the TARGET is the canonical Direction-B per-token
    base-forward NTP surprise (models.retention.base_forward_surprise) — the SAME signal Arm-A selection
    consumes in run_haste — and the gate is at TOKEN granularity (span_len=1), so the surprise vector and
    the 7 anchors are token-aligned. Everything else is reused verbatim: the SAME held-out PG19 validation
    slice (build_gate_slice), the SAME 7 canonical anchors (compute_chunk_anchors at span_len=1), the SAME
    cluster-bootstrap-by-chunk upper-CI gate (compute_disjointness_gate), the SAME fail-closed guards
    (clean.pt required for the needle_supervised_target anchor; MIN_HEADLINE_CHUNKS floor; conservative
    upper-CI >= point via cluster_spearman_upper_ci; threshold=0.3). Writes a gate JSON in the SAME shape
    the M3a gate writes (granularity="token", arm=SURPRISE_ARM).

    NOTE (deviation, documented): the surprise signal is LABEL-FREE (no (q,y) probe), but the two
    needle-aware anchors (proximity_to_probe, lexical_overlap_with_y) are DEFINED relative to a probe.
    We synthesize the SAME (q, y, plo, phi) per gate chunk the downstream gate uses (build_gate_slice +
    synth_qy with GATE_SYNTH_SEED_OFFSET) PURELY to give those two anchors a well-defined probe; the
    surprise target itself never sees q/y. This is the conservative choice — it tests whether label-free
    surprise accidentally rank-tracks probe-locality, which is exactly the artifact the gate must catch.
    Unlike the downstream gate, candidate "spans" are ALL C tokens (no probe-overlap exclusion): the
    target is not a conditioned-on-the-span likelihood, so a token coinciding with the probe cannot leak y.
    """
    # ── Held-out PG19 validation slice (single source of truth: build_gate_slice). ──
    print(f"[1/4] PG19 VALIDATION held-out gate slice (n={args.gate_chunks}) for the SURPRISE gate ...")
    gate_chunks = build_gate_slice(tokenizer, args.gate_chunks, CHUNK_SIZE, args.seed)

    # ── Frozen backbones: SDPA (surprise + needle features), eager (attention anchors). ──
    print("[2/4] Frozen backbones (SDPA surprise + eager attention) ...")
    base_sdpa = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_sdpa.eval()
    base_eager = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    base_eager.eval()

    # FAIL-CLOSED (BLOCKER-2): clean.pt MUST exist for the needle_supervised_target anchor. Identical
    # policy to the downstream gate: smoke without clean.pt emits a NON-headline artifact; a non-smoke
    # run refuses to emit a passing headline gate.
    scorer = None
    if os.path.exists(CLEAN_CKPT):
        scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
        scorer.load_state_dict(torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True))
        scorer = scorer.to(device).eval()
    elif args.smoke:
        print("  [smoke] clean.pt missing — NOT emitting a headline gate (smoke artifact only).")
    else:
        del base_eager, base_sdpa
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        raise SystemExit(
            "§A.4 SURPRISE FAIL-CLOSED: clean.pt absent — cannot compute the needle_supervised_target "
            "anchor; refusing to emit a passing headline gate (REV_2026-06-27_02 BLOCKER-2). "
            f"expected: {CLEAN_CKPT}")

    # ── §A.4 gate: per-token surprise vs each of the 7 anchors (TOKEN granularity, span_len=1). ──
    print("[3/4] §A.4 SURPRISE disjointness gate on held-out PG19 validation (token granularity) ...")
    headline_gate = scorer is not None
    surprise_by_chunk, anchor_by_chunk = [], {a: [] for a in ANCHORS}
    gate_slice_per_chunk = []
    for ch in gate_chunks:
        # The probe is synthesized IDENTICALLY to the downstream gate (so the two needle-aware anchors are
        # well-defined); the surprise target is label-free and never conditions on q/y.
        q_ids, y_ids, plo, phi = synth_qy(tokenizer, ch, args.span,
                                          py_random.Random(args.seed + GATE_SYNTH_SEED_OFFSET),
                                          q_ctx=args.q_ctx, y_len=args.y_len)
        # span_len=1 -> per-token tiling over ALL C tokens (no probe-overlap exclusion: surprise does not
        # condition on the span, so a probe-coincident token cannot leak y).
        bounds = _span_bounds(len(ch), 1)
        if not bounds:
            continue
        sup_t = surprise_per_token(base_sdpa, ch, device)              # (C,) canonical Arm-A surprise
        surprise_by_chunk.append(_per_span_mean(sup_t, bounds))        # span_len=1 -> token-aligned (C,)
        # 7 anchors at span_len=1 (token-aligned) via the SINGLE source-of-truth helper:
        anchors = compute_chunk_anchors(ch, bounds, y_ids, plo, phi, 1,
                                        base_eager, base_sdpa, scorer, device, dtype)
        for a, vec in anchors.items():
            anchor_by_chunk[a].append(vec)
        gate_slice_per_chunk.append({
            "probe_lo": int(plo), "probe_hi": int(phi),
            "span_bounds": [[int(s), int(e)] for (s, e) in bounds],
            "chunk_ids_sha": chunk_ids_sha(ch),
        })

    del base_eager, base_sdpa
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    arm_name = SURPRISE_ARM
    gate_block = None
    too_few_clusters = False
    if headline_gate:
        gate_block = compute_disjointness_gate(arm_name, surprise_by_chunk, anchor_by_chunk,
                                               seed=args.seed, granularity=GRANULARITY_TOKEN)
        print(f"  surprise gate spearman_upper_ci: {gate_block['spearman_upper_ci']}")
        print(f"  gate_pass = {gate_block['gate_pass']}  "
              f"(n_chunks={gate_block['n_chunks']}, n_tokens={gate_block['n_spans']})")
        if gate_block["n_chunks"] < MIN_HEADLINE_CHUNKS:
            too_few_clusters = True
            headline_gate = False
            print(f"  [non-headline] only {gate_block['n_chunks']} held-out clusters "
                  f"(< MIN_HEADLINE_CHUNKS={MIN_HEADLINE_CHUNKS}); the bootstrap cannot certify the gate. "
                  f"Emitting a NON-headline artifact (no gate_pass / generic_headline_arms).")
            gate_block = None
    else:
        print("  [smoke] no headline gate block emitted (clean.pt absent).")

    # ── Provenance + write (no-clobber). Same _meta shape/keys as the downstream gate. ──
    print("[4/4] Writing SURPRISE gate _meta ...")
    meta = {
        "experiment": "A.4 label-free SURPRISE disjointness gate (M3 PREP, REQ R3-7)",
        "target": "surprise",
        "target_signal": "models.retention.base_forward_surprise (per-token base-forward NTP loss; "
                          "no HASTE state, LoRA disabled) — identical to Arm-A run_haste selection signal",
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "span_len": 1, "chunk_size": CHUNK_SIZE,
        "miner_seed": int(args.seed),
        "gate_chunks": int(args.gate_chunks),
        "gate_split": GATE_SPLIT,
        "gate_slice_seed_offset": GATE_SLICE_SEED_OFFSET,
        "gate_synth_seed_offset": GATE_SYNTH_SEED_OFFSET,
        "gate_slice_per_chunk": gate_slice_per_chunk,
        "gate_slice_id": gate_slice_id(gate_slice_per_chunk) if gate_slice_per_chunk else None,
        "q_ctx": args.q_ctx, "y_len": args.y_len,
        "probe_role": "the (q,y) probe is synthesized ONLY to define proximity_to_probe + "
                      "lexical_overlap_with_y; the surprise target is label-free (never conditions on q/y)",
        "granularity": GRANULARITY_TOKEN,
        "split_gate": "validation (held-out, disjoint from any mining pool)",
        "clean_ckpt_sha256": (sha256_file(CLEAN_CKPT) if os.path.exists(CLEAN_CKPT) else None),
        "feature_backend_for_anchors": "eager (attn) + canonical extract_all_hidden_states (needle_supervised_target)",
        "cli_args": vars(args),
        "git_commit": os.popen("git -C %s rev-parse --short HEAD 2>/dev/null" % ROOT).read().strip() or "unknown",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "min_headline_chunks": MIN_HEADLINE_CHUNKS,
    }
    if headline_gate:
        meta["generic_headline_arms"] = [arm_name]
        meta["disjointness_gate"] = {arm_name: gate_block}
    else:
        meta["smoke_no_headline_gate"] = True
        if too_few_clusters:
            meta["non_headline_reason"] = "n_chunks_below_min_headline_chunks"
    payload = {"per_chunk": [], "_meta": meta}      # no per-chunk labels: surprise is label-free (gate only)
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"[done] wrote {out_path}  (surprise gate, {time.time() - t0:.0f}s)")


def run_tie_mine(args, tokenizer, dtype, device, out_path, t0):
    """O16 TIE miner (REQ T2-8d). ONE run emits, from the SAME per-chunk TIE vector
    (`tie_per_token` = `base_forward_tie(W)`, byte-identical to Arm-A `--strategy tie` selection):

      • Step-1 — a TOKEN-granularity §A.4 gate block (disjointness_gate[TIE_TOKEN_ARM]): the cheap
        raw-TIE pre-check on the held-out PG19 VALIDATION slice (span_len=1, the 7 anchors token-aligned,
        cluster-bootstrap by chunk). The Step-1 verdict reads its gate_pass + needle_supervised_target.
      • Step-2 — span-level `span_ties` labels (mean-pooled 64-tok spans) mined on PG19 TRAIN, PLUS a
        SPAN-granularity §A.4 gate (disjointness_gate[tie_span_s{seed}]). The span arm is the trainer's
        ONLY generic_headline_arm (the trainer reads `span_ties`, mirroring `span_deltas`).

    LABEL-FREE (per-token, like the surprise gate): spans tile ALL C tokens, NO probe-overlap exclusion
    (TIE does not condition on a span, so a probe-coincident token cannot leak y). The (q,y) probe is
    synthesized ONLY to give the two needle-aware anchors (proximity_to_probe, lexical_overlap_with_y) a
    well-defined target — identical to run_surprise_gate. `--num-chunks 0` ⇒ GATE-ONLY (Step-1 pre-check;
    no span_ties mined, no generic_headline_arm declared). Fail-closed on clean.pt absent (headline run).
    """
    W = int(args.window)
    span = args.span
    TIE_SPAN_ARM = f"tie_span_s{args.seed}"

    # ── Frozen backbones: SDPA (TIE forwards + needle feature), eager (attention anchors). ──
    # Pin attn_implementation="sdpa" EXPLICITLY (red-team MINER-ATTN): the eval path
    # (eval_ruler_official.py) pins SDPA, so the mined/gated TIE must be computed on the SAME backend or
    # the §A.4-gated signal could numerically diverge from the Arm-A selection signal it certifies.
    print(f"[1/4] Frozen backbones (SDPA TIE W={W} + eager attention) ...")
    base_sdpa = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    base_sdpa.eval()
    base_eager = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    base_eager.eval()

    # FAIL-CLOSED (REV_2026-06-27_02 BLOCKER-2): clean.pt MUST exist for needle_supervised_target.
    scorer = None
    if os.path.exists(CLEAN_CKPT):
        scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
        scorer.load_state_dict(torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True))
        scorer = scorer.to(device).eval()
    elif args.smoke:
        print("  [smoke] clean.pt missing — NOT emitting a headline gate (smoke artifact only).")
    else:
        del base_eager, base_sdpa
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        raise SystemExit(
            "§A.4 TIE FAIL-CLOSED: clean.pt absent — cannot compute the needle_supervised_target anchor; "
            f"refusing to emit a passing headline gate (REV_2026-06-27_02 BLOCKER-2). expected: {CLEAN_CKPT}")
    headline_gate = scorer is not None

    # ── 1. Step-2 LABELS: mine `span_ties` on PG19 TRAIN (skipped for the --num-chunks 0 gate-only run). ──
    per_chunk = []
    if args.num_chunks > 0:
        print(f"[2/4] Mining span_ties on PG19 TRAIN (n={args.num_chunks}, W={W}) ...")
        rng = py_random.Random(args.seed)
        chunks = build_pg19_chunks(tokenizer, args.num_chunks, CHUNK_SIZE, rng, split=PG19_TRAIN_SPLIT)
        for ci, ch in enumerate(chunks):
            tie_t = tie_per_token(base_sdpa, ch, device, W)          # (C,) canonical Arm-A TIE
            bounds = _span_bounds(len(ch), span)                     # 64-tok tiling, NO probe exclusion (label-free)
            if not bounds:
                continue
            span_ties = _per_span_mean(tie_t, bounds)                # (n_spans,)
            per_chunk.append({
                "chunk_ids": ch,
                "span_bounds": [list(b) for b in bounds],
                "span_ties": [round(float(d), 6) for d in span_ties],
            })
            if (ci + 1) % 200 == 0:
                print(f"    mined {ci + 1}/{len(chunks)} chunks")
    else:
        print("[2/4] --num-chunks 0 ⇒ GATE-ONLY (Step-1 pre-check; no span_ties mined).")

    # ── 2. BOTH §A.4 gates on the held-out PG19 VALIDATION slice, from ONE tie vector per chunk. ──
    print(f"[3/4] §A.4 TIE gates on held-out PG19 validation (n={args.gate_chunks}; token + span) ...")
    gate_chunks = build_gate_slice(tokenizer, args.gate_chunks, CHUNK_SIZE, args.seed)
    tie_tok_by_chunk, tie_span_by_chunk = [], []
    anchor_tok_by_chunk = {a: [] for a in ANCHORS}
    anchor_span_by_chunk = {a: [] for a in ANCHORS}
    gate_slice_per_chunk = []
    for ch in gate_chunks:
        # Probe synthesized IDENTICALLY to the surprise/Δ gate (defines the two needle-aware anchors only).
        q_ids, y_ids, plo, phi = synth_qy(tokenizer, ch, span,
                                          py_random.Random(args.seed + GATE_SYNTH_SEED_OFFSET),
                                          q_ctx=args.q_ctx, y_len=args.y_len)
        tbounds = _span_bounds(len(ch), 1)                           # token granularity (Step-1)
        sbounds = _span_bounds(len(ch), span)                        # 64-tok granularity (Step-2)
        if not tbounds or not sbounds:
            continue
        tie_t = tie_per_token(base_sdpa, ch, device, W)              # ONE TIE forward-pair, both gates derive from it
        tie_tok_by_chunk.append(_per_span_mean(tie_t, tbounds))      # token-aligned (C,)
        tie_span_by_chunk.append(_per_span_mean(tie_t, sbounds))     # 64-tok spans
        a_tok = compute_chunk_anchors(ch, tbounds, y_ids, plo, phi, 1,
                                      base_eager, base_sdpa, scorer, device, dtype)
        a_span = compute_chunk_anchors(ch, sbounds, y_ids, plo, phi, span,
                                       base_eager, base_sdpa, scorer, device, dtype)
        for a in ANCHORS:
            anchor_tok_by_chunk[a].append(a_tok[a])
            anchor_span_by_chunk[a].append(a_span[a])
        # gate_slice_per_chunk records the SPAN tiling (the trainer's post-training re-gate reconstructs
        # the span slice; the token gate uses the same chunks at span_len=1, no separate slice record).
        gate_slice_per_chunk.append({
            "probe_lo": int(plo), "probe_hi": int(phi),
            "span_bounds": [[int(s), int(e)] for (s, e) in sbounds],
            "chunk_ids_sha": chunk_ids_sha(ch),
        })

    del base_eager, base_sdpa
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ── 3. Gate blocks + MIN_HEADLINE_CHUNKS downgrade (BOTH gates share the cluster count). ──
    token_gate = span_gate = None
    too_few_clusters = False
    if headline_gate:
        token_gate = compute_disjointness_gate(TIE_TOKEN_ARM, tie_tok_by_chunk, anchor_tok_by_chunk,
                                               seed=args.seed, granularity=GRANULARITY_TOKEN)
        span_gate = compute_disjointness_gate(TIE_SPAN_ARM, tie_span_by_chunk, anchor_span_by_chunk,
                                              seed=args.seed, granularity=GRANULARITY)
        print(f"  TIE token gate: pass={token_gate['gate_pass']} "
              f"max|rho_upper|={max(abs(v) for v in token_gate['spearman_upper_ci'].values()):.3f} "
              f"needle_supervised_target={token_gate['spearman_upper_ci'].get('needle_supervised_target')} "
              f"(n_chunks={token_gate['n_chunks']}, n_tokens={token_gate['n_spans']})")
        print(f"  TIE span  gate: pass={span_gate['gate_pass']} "
              f"max|rho_upper|={max(abs(v) for v in span_gate['spearman_upper_ci'].values()):.3f} "
              f"(n_chunks={span_gate['n_chunks']}, n_spans={span_gate['n_spans']})")
        if token_gate["n_chunks"] < MIN_HEADLINE_CHUNKS:
            too_few_clusters = True
            headline_gate = False
            print(f"  [non-headline] only {token_gate['n_chunks']} held-out clusters "
                  f"(< MIN_HEADLINE_CHUNKS={MIN_HEADLINE_CHUNKS}); emitting a NON-headline artifact.")
            token_gate = span_gate = None
    else:
        print("  [smoke] no headline gate block emitted (clean.pt absent).")

    # ── 4. Provenance + write (no-clobber; same _meta shape/keys the other miners use). ──
    print("[4/4] Writing span_ties + TIE gate _meta ...")
    meta = {
        "experiment": "O16 TIE label-free long-range-dependency selector — mining + dual §A.4 gate (REQ T2-8d)",
        "target": "tie",
        "target_signal": "models.retention.base_forward_tie (surprise_local − surprise_full, i<W zeroed; "
                         "no HASTE state, LoRA disabled) — byte-identical to Arm-A --strategy tie selection",
        "tie_window_W": W,
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "span_len": span, "chunk_size": CHUNK_SIZE,
        "num_chunks_mined": len(per_chunk),
        "miner_seed": int(args.seed),
        "gate_chunks": int(args.gate_chunks),
        "gate_split": GATE_SPLIT,
        "gate_slice_seed_offset": GATE_SLICE_SEED_OFFSET,
        "gate_synth_seed_offset": GATE_SYNTH_SEED_OFFSET,
        "gate_slice_per_chunk": gate_slice_per_chunk,
        "gate_slice_id": gate_slice_id(gate_slice_per_chunk) if gate_slice_per_chunk else None,
        "q_ctx": args.q_ctx, "y_len": args.y_len,
        "probe_role": "the (q,y) probe is synthesized ONLY to define proximity_to_probe + "
                      "lexical_overlap_with_y; the TIE target is label-free (never conditions on q/y)",
        "label_definition": "span_ties = mean over the 64-tok span of base_forward_tie (TRAIN); "
                            "token gate = base_forward_tie at span_len=1 (VALIDATION)",
        "split_mining": PG19_TRAIN_SPLIT,
        "split_gate": "validation (held-out, disjoint from mining pool)",
        "clean_ckpt_sha256": (sha256_file(CLEAN_CKPT) if os.path.exists(CLEAN_CKPT) else None),
        "feature_backend_for_anchors": "eager (attn) + canonical extract_all_hidden_states (needle_supervised_target)",
        "cli_args": vars(args),
        "git_commit": os.popen("git -C %s rev-parse --short HEAD 2>/dev/null" % ROOT).read().strip() or "unknown",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "min_headline_chunks": MIN_HEADLINE_CHUNKS,
    }
    gate_frag = tie_gate_meta_block(token_gate, span_gate, has_labels=bool(per_chunk), span_arm=TIE_SPAN_ARM)
    if gate_frag:
        meta.update(gate_frag)
    else:
        meta["smoke_no_headline_gate"] = True
        if too_few_clusters:
            meta["non_headline_reason"] = "n_chunks_below_min_headline_chunks"
    payload = {"per_chunk": per_chunk, "_meta": meta}
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"[done] wrote {out_path}  (TIE: {len(per_chunk)} mined chunks, dual gate, {time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-chunks", type=int, default=2000, help="PG19 TRAIN chunks to mine Delta over")
    ap.add_argument("--span", type=int, default=SPAN_DEFAULT, help="fixed span length (block-compatible w/ M2)")
    ap.add_argument("--gate-chunks", type=int, default=200,
                    help="held-out PG19 validation chunks for the §A.4 gate (disjoint from mining pool)")
    ap.add_argument("--q-ctx", type=int, default=24, help="preceding-context tokens folded into q")
    ap.add_argument("--y-len", type=int, default=24, help="continuation tokens used as y")
    ap.add_argument("--cond-batch", type=int, default=0,
                    help="max spans per conditioned forward (0 = all spans of a chunk in one batch)")
    ap.add_argument("--target", type=str, default="downstream_delta",
                    choices=["downstream_delta", "surprise", "tie"],
                    help="gate target: 'downstream_delta' (A2 self-distillation Δ, DEFAULT); "
                         "'surprise' (label-free per-token base-forward NTP surprise, REQ R3-7; "
                         "gate-only, token granularity, no per-chunk labels mined); "
                         "'tie' (O16 label-free long-range-dependency surprise_local−surprise_full; "
                         "emits a TOKEN gate for Step-1 AND span_ties labels + a SPAN gate for Step-2)")
    ap.add_argument("--window", "-W", type=int, default=TIE_W_DEFAULT,
                    help="O16 (REQ T2-4): banded-local window W for --target tie. FROZEN 128 headline; "
                         "the {64,256} band guard is swept in the Step-1 probe (not NIAH-tuned).")
    ap.add_argument("--out-name", type=str, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny GPU smoke: 4 mining chunks, 4 gate chunks, prints shapes + gate")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.num_chunks = min(args.num_chunks, 4)
        args.gate_chunks = min(args.gate_chunks, 4)

    t0 = time.time()
    py_random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = py_random.Random(args.seed)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    # Target-aware default out-name so a surprise/tie run does NOT clobber a downstream_delta labels file.
    if args.target == "surprise":
        default_out = f"surprise_gate_s{args.seed}.json"
    elif args.target == "tie":
        default_out = f"tie_labels_s{args.seed}_W{args.window}.json"
    else:
        default_out = f"downstream_labels_s{args.seed}.json"
    out_name = args.out_name or default_out
    out_path = out_name if os.path.isabs(out_name) else os.path.join(ROOT, out_name)
    if not out_path.endswith(".json"):
        out_path += ".json"
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    # ── --target surprise: the LABEL-FREE per-token SURPRISE §A.4 gate (REQ R3-7). Gate-only (no Δ
    #    mining); reuses the held-out validation slice + 7 anchors + cluster-bootstrap gate. ──
    if args.target == "surprise":
        run_surprise_gate(args, tokenizer, dtype, device, out_path, t0)
        return

    # ── --target tie: O16 label-free long-range-dependency selector (REQ T2-8d). Emits a TOKEN gate
    #    (Step-1 pre-check) + span_ties labels + a SPAN gate (Step-2) from one per-chunk TIE vector. ──
    if args.target == "tie":
        run_tie_mine(args, tokenizer, dtype, device, out_path, t0)
        return

    # ── 1. PG19 TRAIN chunks (mining) + a DISJOINT VALIDATION slice (gate) ──
    print(f"[1/5] PG19 TRAIN chunks (mining, n={args.num_chunks}) ...")
    chunks = build_pg19_chunks(tokenizer, args.num_chunks, CHUNK_SIZE, rng, split=PG19_TRAIN_SPLIT)
    print(f"[1b]  PG19 VALIDATION held-out gate slice (n={args.gate_chunks}, disjoint pool) ...")
    # Single source of truth (BLOCKER-3): the trained-selector post-training gate reuses build_gate_slice
    # with the same seed so it scores the IDENTICAL held-out chunks.
    gate_chunks = build_gate_slice(tokenizer, args.gate_chunks, CHUNK_SIZE, args.seed)

    # ── 2. Frozen backbone (SDPA) for the likelihood deltas ──
    print("[2/5] Mining downstream-likelihood deltas (frozen SDPA forward) ...")
    base_sdpa = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_sdpa.eval()

    per_chunk = []
    for ci, ch in enumerate(chunks):
        q_ids, y_ids, plo, phi = synth_qy(tokenizer, ch, args.span, rng, q_ctx=args.q_ctx, y_len=args.y_len)
        bounds = _span_bounds(len(ch), args.span, plo, phi)
        if not bounds:
            continue
        base_lp = baseline_logprob(base_sdpa, q_ids, y_ids, device)         # ONCE per chunk
        span_lists = [ch[s:e] for (s, e) in bounds]
        bs = args.cond_batch or len(span_lists)
        cond_lps = []
        for st in range(0, len(span_lists), bs):
            cond_lps.extend(conditioned_logprobs(base_sdpa, span_lists[st:st + bs], q_ids, y_ids, device, pad_id))
        deltas = [c - base_lp for c in cond_lps]            # Delta = conditioned - baseline
        per_chunk.append({
            "chunk_ids": ch,
            "span_bounds": [list(b) for b in bounds],
            "span_deltas": [round(float(d), 6) for d in deltas],
            "q_ids": q_ids, "y_ids": y_ids,                 # for audit/repro (NOT used by trainer labels)
            "baseline_logprob": round(float(base_lp), 6),
        })
        if (ci + 1) % 200 == 0:
            print(f"    mined {ci + 1}/{len(chunks)} chunks")

    # ── 3. §A.4 gate on the held-out slice: per-span Delta vs each anchor ──
    print("[3/5] §A.4 disjointness gate on held-out PG19 validation ...")
    base_eager = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    base_eager.eval()
    # FAIL-CLOSED (REV_2026-06-27_02 BLOCKER-2): clean.pt MUST exist to compute the
    # needle_supervised_target anchor. The old code only warned and substituted zeros — a degenerate
    # anchor that the gate would then certify as "disjoint" (the loophole). In --smoke we DOWNGRADE to a
    # non-headline artifact (no gate_pass=True headline block emitted) rather than load the headline gate.
    scorer = None
    if os.path.exists(CLEAN_CKPT):
        scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
        scorer.load_state_dict(torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True))
        scorer = scorer.to(device).eval()
    elif args.smoke:
        print("  [smoke] clean.pt missing — NOT emitting a headline gate (smoke artifact only).")
    else:
        del base_eager, base_sdpa
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        raise SystemExit(
            "§A.4 FAIL-CLOSED: clean.pt absent — cannot compute the needle_supervised_target anchor; "
            "refusing to emit a passing headline gate (REV_2026-06-27_02 BLOCKER-2). "
            f"expected: {CLEAN_CKPT}")

    # Per-CHUNK arrays (NOT flattened) so the §A.4 gate can cluster-bootstrap by chunk (BLOCKER-1).
    headline_gate = scorer is not None
    delta_by_chunk, anchor_by_chunk = [], {a: [] for a in ANCHORS}
    # R4-2 (round-3 panel): persist the EXACT per-gate-chunk probe interval + span tiling the mining-Δ
    # gate used, so the trainer's post-training trained-selector gate can ASSERT (belt-and-suspenders)
    # that its independently-reconstructed (plo,phi)+bounds match this record byte-for-byte. The RNG is
    # already identical-by-construction (Random(seed+GATE_SYNTH_SEED_OFFSET) fresh per chunk in both); this
    # record makes a mismatch DETECTABLE rather than silently miscomparing. Field name: `gate_slice_per_chunk`.
    gate_slice_per_chunk = []
    for ch in gate_chunks:
        q_ids, y_ids, plo, phi = synth_qy(tokenizer, ch, args.span,
                                          py_random.Random(args.seed + GATE_SYNTH_SEED_OFFSET),
                                          q_ctx=args.q_ctx, y_len=args.y_len)
        bounds = _span_bounds(len(ch), args.span, plo, phi)
        if not bounds:
            continue
        base_lp = baseline_logprob(base_sdpa, q_ids, y_ids, device)
        span_lists = [ch[s:e] for (s, e) in bounds]
        cond_lps = conditioned_logprobs(base_sdpa, span_lists, q_ids, y_ids, device, pad_id)
        delta_by_chunk.append(np.array([c - base_lp for c in cond_lps], dtype=float))
        # 7 anchors, mean-pooled per span — via the SINGLE source-of-truth helper that the trainer's
        # post-training trained-selector gate also calls (BLOCKER-3, byte-identical anchor maths):
        anchors = compute_chunk_anchors(ch, bounds, y_ids, plo, phi, args.span,
                                        base_eager, base_sdpa, scorer, device, dtype)
        for a, vec in anchors.items():
            anchor_by_chunk[a].append(vec)
        # R4-2: record the probe interval + span tiling for THIS gate chunk (single source of truth the
        # trainer asserts against). `probe_lo`/`probe_hi` are the q/y interval; `span_bounds` is the tiling.
        # R5-3: also record a sha of the chunk token ids so the trained gate verifies TEXT identity (content),
        # not just geometry — two slices with the same tiling but different content must NOT compare equal.
        gate_slice_per_chunk.append({
            "probe_lo": int(plo), "probe_hi": int(phi),
            "span_bounds": [[int(s), int(e)] for (s, e) in bounds],
            "chunk_ids_sha": chunk_ids_sha(ch),
        })

    del base_eager, base_sdpa
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    arm_name = f"downstream_delta_s{args.seed}"
    gate_block = None
    too_few_clusters = False
    if headline_gate:
        gate_block = compute_disjointness_gate(arm_name, delta_by_chunk, anchor_by_chunk, seed=args.seed)
        print(f"  gate spearman_upper_ci: {gate_block['spearman_upper_ci']}")
        print(f"  gate_pass = {gate_block['gate_pass']}  "
              f"(n_chunks={gate_block['n_chunks']}, n_spans={gate_block['n_spans']})")
        # REV_2026-06-27_02 r2 BLOCKER-2: a HEADLINE gate requires >= MIN_HEADLINE_CHUNKS clusters.
        # Below the bootstrap floor cluster_spearman_upper_ci can only return the point estimate as its
        # own "upper" CI — that is NOT a certification, so we must NOT emit a headline block (gate_pass /
        # generic_headline_arms). DOWNGRADE to a non-headline artifact even if clean.pt exists. This
        # closes the loophole where n_chunks<8 (incl. --smoke) still stamped a headline block.
        if gate_block["n_chunks"] < MIN_HEADLINE_CHUNKS:
            too_few_clusters = True
            headline_gate = False
            print(f"  [non-headline] only {gate_block['n_chunks']} held-out clusters "
                  f"(< MIN_HEADLINE_CHUNKS={MIN_HEADLINE_CHUNKS}); the bootstrap cannot certify the gate. "
                  f"Emitting a NON-headline artifact (no gate_pass / generic_headline_arms).")
            gate_block = None
    else:
        # smoke without clean.pt: no headline gate (must NOT emit gate_pass=True).
        print("  [smoke] no headline gate block emitted (clean.pt absent).")

    # ── 4. Provenance + write (no-clobber) ──
    print("[4/5] Writing per-chunk labels + _meta ...")
    meta = {
        "experiment": "A2 downstream-likelihood label mining (M3 PREP)",
        "base_model": BASE_MODEL_ID, "precision": PRECISION,
        "span_len": args.span, "chunk_size": CHUNK_SIZE,
        "num_chunks_mined": len(per_chunk),
        # ── R4-3 (round-3 panel): EXPLICIT gate-slice provenance the trainer reads to reconstruct the
        # IDENTICAL slice. The trainer fail-closes for a headline run if ANY of these is absent (no
        # headline_seed / len(per_chunk) / 64 silent-default fallback). Single source of truth here. ──
        "miner_seed": int(args.seed),                      # seed the validation slice + synth RNG rolled from
        "gate_chunks": int(args.gate_chunks),              # requested held-out gate-chunk count
        "gate_split": GATE_SPLIT,                          # PG19 split the gate slice is drawn from
        "gate_slice_seed_offset": GATE_SLICE_SEED_OFFSET,  # build_gate_slice RNG offset
        "gate_synth_seed_offset": GATE_SYNTH_SEED_OFFSET,  # synth_qy probe-placement RNG offset
        # R4-2: per-gate-chunk probe interval + span tiling (the trainer asserts its reconstruction == this)
        # plus a single content-hash id so a slice mismatch is detectable in one comparison.
        "gate_slice_per_chunk": gate_slice_per_chunk,
        "gate_slice_id": gate_slice_id(gate_slice_per_chunk) if gate_slice_per_chunk else None,
        "q_ctx": args.q_ctx, "y_len": args.y_len,
        "qy_synthesis": "q = 'Continue the passage faithfully.' + preceding {q_ctx} toks; y = next {y_len} toks",
        "delta_definition": "log p(y|span_i,q) - log p(y|emptyset,q); baseline once per chunk; spans batched left-padded",
        "split_mining": PG19_TRAIN_SPLIT,
        "split_gate": "validation (held-out, disjoint from mining pool)",
        "clean_ckpt_sha256": (sha256_file(CLEAN_CKPT) if os.path.exists(CLEAN_CKPT) else None),
        "feature_backend_for_anchors": "eager (attn) + canonical extract_all_hidden_states (needle_supervised_target)",
        "cli_args": vars(args),
        "git_commit": os.popen("git -C %s rev-parse --short HEAD 2>/dev/null" % ROOT).read().strip() or "unknown",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta["min_headline_chunks"] = MIN_HEADLINE_CHUNKS      # the pre-registered cluster floor (BLOCKER-2)
    if headline_gate:
        # Only a real (clean.pt-backed) gate with >= MIN_HEADLINE_CHUNKS clusters may stamp the headline block.
        meta["generic_headline_arms"] = [arm_name]
        meta["disjointness_gate"] = {arm_name: gate_block}
    else:
        # explicit: NOT a headline-admissible artifact (clean.pt absent OR too few clusters).
        meta["smoke_no_headline_gate"] = True
        if too_few_clusters:
            # Record WHY (honest provenance): a real clean.pt-backed gate existed but had too few clusters.
            meta["non_headline_reason"] = "n_chunks_below_min_headline_chunks"
    payload = {"per_chunk": per_chunk, "_meta": meta}
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"[5/5] wrote {out_path}  ({len(per_chunk)} chunks, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
