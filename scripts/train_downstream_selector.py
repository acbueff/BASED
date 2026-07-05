#!/usr/bin/env python3
"""
A2 trainer (--target downstream_delta) — train the SAME 1536->256->1 LearnedTokenScorer on the
generic downstream-likelihood labels mined by scripts/mine_downstream_labels.py (HASTE v2, M3).

This is the generic HEADLINE arm of the M3 ablation ladder. The ONLY thing that differs from the
F21 `learned` / O11 `generic` scorers is the per-token LABEL: instead of "is-this-an-injected-needle"
(F21) or "top-p future-attention" (O11), the positive label is "is this fixed 64-token span in the
top-p by mined Delta = log p(y|span,q) - log p(y|empty,q)", broadcast to every token of the span.
Architecture, features (frozen final-layer SDPA hidden states, dim 1536), optimizer/recipe
(train_selector: AdamW lr=1e-3 wd=0.01, Cosine T_max=epochs, BCE-with-logits, best-by-val-F1) and the
saved state_dict format are byte-compatible with the F21 scorer, so the frozen checkpoint drops
straight into the eval_selector_swap panel under strategy="learned" with a scorer_ckpt override.

§A.4 contract (DEC15): the miner JSON carries `_meta.disjointness_gate[arm]`. This trainer COPIES that
block verbatim into the training-result JSON `_meta` so `evaluation.paper_artifact.assert_disjointness_gate`
machine-checks it fail-closed (SHAPE check). It refuses to run if the gate stamp is missing/malformed.
DEFENSE IN DEPTH (REV_2026-06-27_02 methods-opus MAJOR-5; NARROWED REV r2 MAJOR-3): `smoke_recheck_gate`
is a FAST LOCALITY/RECENCY PROVENANCE check — it recomputes a REAL ~200-span Spearman of the mined Δ
ONLY against the three anchors reconstructable from the mined per-chunk arrays WITHOUT a model forward
(proximity_to_probe, lexical_overlap_with_y, recency_prior) and FAILS CLOSED if any of those |rho| >= the
hard max. It catches a PLANTED locality/recency block (a hand-typed gate_pass=True that disagrees with the
actual mined Δ on a locality artifact). It does NOT — and cannot — re-check the attention/needle anchors
(those need a backbone forward); the FULL 7-anchor re-check on the TRAINED selector vs attention/needle is
the job of `gate_trained_selector` (which does the model forward). Fail-closed checkpoint identity: the
saved scorer must NOT be byte-identical to the needle clean.pt.

POST-TRAINING gate (REV_2026-06-27_02 BLOCKER-3): the mining-Δ gate certifies the LABEL, not the
TRAINED selector that actually drives retention. `gate_trained_selector` (below) recomputes the §A.4
gate on the FROZEN trained selector's per-token scores under the retention inference path vs the 7
anchors; the headline arm must pass BOTH gates. The gate-computation CORE is implemented here; the
eval-path feature/anchor extraction is a documented integration point the engineer wires to the panel.

Three training seeds 42/137/2024 produce learned_token_scorer_downstream_s{seed}.pt (DEC15: ≥3 for the
headline generic arm). The DEC12 frozen-headline ckpt = MEDIAN best-val-F1 seed, ties -> smallest seed
(select_headline_seed); the chosen seed is stamped in `_meta.headline_seed`. NOT picked by EM on NIAH.

Usage:
    python scripts/train_downstream_selector.py --labels downstream_labels_s42.json
        [--seed 42 | --all-seeds] [--target downstream_delta] [--top-p 0.05]
        [--pos-weight FLOAT (default: derived (1-r)/r)] [--epochs 30] [--out-name ...] [--smoke] [--force]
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

os.environ.setdefault("LC_ALL", "C.UTF-8")
# NOTE: do NOT set HF_HUB_OFFLINE — backbone weights stream/cache from the hub.

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION
from models.retention import LearnedTokenScorer
# Reuse the CANONICAL feature extractor + BCE trainer — only the LABEL is new.
from training.train_selector import extract_all_hidden_states, train_selector
from evaluation.paper_artifact import (
    assert_disjointness_gate, assert_trained_gate_block, assert_headline_admissible,
    DISJOINTNESS_ANCHORS, DISJOINTNESS_THRESHOLD,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_SIZE = 2048
CLEAN_CKPT = os.path.join(ROOT, "checkpoints", "learned_token_scorer_clean.pt")
# The CANONICAL 1.5B base the needle clean.pt anchor is defined against (the deployed W1 program). The
# needle_supervised_target §A.4 anchor = corr(trained selector, 1536-dim needle clean.pt) — DEFINITIONALLY
# undefined for any OTHER base (no dim-matched 1.5B needle selector to correlate against). The O12 3B probe
# swaps the base via HASTE_BASE_MODEL; the descriptive gate then skips that one anchor (REV_2026-07-04 M1,
# guarded on the base ID — NOT hidden_size, which a non-Qwen 1536-dim base would spoof; RT-3 TRAP-3).
CANONICAL_BASE_1P5B = "Qwen/Qwen2.5-1.5B"
TRAINING_SEEDS = (42, 137, 2024)            # DEC15: >=3 training seeds for the headline generic arm
# R5-2: suffix marking an UN-promoted (non-headline-claimable) artifact. A headline run writes per-seed
# checkpoints + result JSONs to `<final><HEADLINE_TMP>` first, then atomically promotes to `<final>` ONLY
# after BOTH gates + the R5-1 admissibility validator pass — so a gate raise leaves nothing headline-claimable.
HEADLINE_TMP = ".headline_tmp"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def derive_pos_weight(realized_pos_rate):
    """BCE pos_weight DERIVED from the realized positive token-rate r (REV_2026-06-27_02 MAJOR /
    code MAJOR-5 / methods-opus MAJOR-1).

    The F21 default 50.0 was tuned for F21's ~0.5% positive rate; top-p=0.05 over 64-token spans
    broadcast to tokens yields a ~6.25% realized rate, so 50.0 over-weights positives ~13x harder
    than the regime the BCE recipe was tuned for. The principled tie is pos_weight = neg/pos = (1-r)/r
    (≈15 at r=6.25%), so the effective positive:negative gradient matches the realized class balance.
    """
    r = float(realized_pos_rate)
    if not (0.0 < r < 1.0):
        raise SystemExit(f"realized positive token-rate {r} not in (0,1) — cannot derive pos_weight")
    return (1.0 - r) / r


def smoke_recheck_gate(per_chunk, n_spans=200, seed=0, label_key="span_deltas"):
    """FAST LOCALITY/RECENCY PROVENANCE check on the mined per-span scores (REV_2026-06-27_02 methods-opus
    MAJOR-5; NARROWED r2 MAJOR-3 — do NOT call this a full anchor re-check).

    `label_key` selects the mined series: 'span_deltas' (downstream_delta) or 'span_ties' (O16 TIE).
    For 'span_ties' the signal is LABEL-FREE: there is NO (q,y) probe and the span tiling has NO gap, so
    the two probe-defined anchors (proximity_to_probe, lexical_overlap_with_y) are UNDEFINED and are
    SKIPPED — the re-check is RECENCY-only (recency_prior IS reconstructable from C+bounds alone, and a
    recency artifact is the live disjointness concern for TIE's local term). For 'span_deltas' all three
    reconstructable anchors are checked as before.

    `assert_disjointness_gate` only validates the gate-block SHAPE. This is a fast, model-forward-FREE
    re-derivation that recomputes a real Spearman of the mined Δ ONLY against the three anchors that are
    RECONSTRUCTABLE from the mined per-chunk arrays alone: the two LOCALITY anchors (proximity_to_probe,
    lexical_overlap_with_y) and the RECENCY prior. Its scope is exactly those three: it catches a PLANTED
    locality/recency block — a hand-typed gate_pass=True that contradicts the mined Δ on a locality or
    recency artifact. It does NOT re-check "each anchor": the attention (attn_h2o/attn_snapkv/
    attn_mass_mean) and needle_supervised_target anchors require a backbone forward (the miner's job),
    so they are NOT covered here. The FULL 7-anchor re-check vs attention/needle on the TRAINED selector
    is `gate_trained_selector` (which does the model forward).

    Builds a ~`n_spans`-span sample by walking chunks in order and pooling their spans until the cap is
    reached, so the sample spans multiple chunks. Returns {spearman_point, n_spans, n_chunks, anchors,
    hard_max, worst}. FAILS CLOSED (SystemExit) if any locality/recency |rho| >= DISJOINTNESS_HARD_MAX.
    """
    # Imported lazily so the trainer's top-level import graph stays minimal and the miner stays the
    # single owner of the anchor maths.
    from scripts.mine_downstream_labels import (
        proximity_to_probe_per_span, lexical_overlap_with_y_per_span,
        recency_prior_per_token, _per_span_mean, _rankcorr, DegenerateAnchorError,
    )
    from evaluation.paper_artifact import DISJOINTNESS_HARD_MAX

    label_free = (label_key != "span_deltas")    # TIE: no probe ⇒ recency-only reconstructable re-check
    deltas, prox, lexj, rec = [], [], [], []
    n_chunks = 0
    for rec_obj in per_chunk:
        bounds = [tuple(b) for b in rec_obj["span_bounds"]]
        d = np.asarray(rec_obj[label_key], dtype=float)
        if len(bounds) == 0 or len(d) == 0:
            continue
        ids = rec_obj["chunk_ids"]
        C = len(ids)
        rec_c = _per_span_mean(recency_prior_per_token(C), bounds)
        if not label_free:
            y_ids = rec_obj.get("y_ids", [])
            # probe interval reconstructed from span gap is not stored, but proximity needs the probe
            # center; recover it from the EXCLUDED interval = the contiguous gap in the span tiling.
            plo, phi = _recover_probe_interval(bounds, C)
            prox.append(proximity_to_probe_per_span(C, bounds[0][1] - bounds[0][0], bounds, plo, phi))
            lexj.append(lexical_overlap_with_y_per_span(ids, bounds, y_ids))
        deltas.append(d); rec.append(rec_c)
        n_chunks += 1
        if sum(len(x) for x in deltas) >= n_spans:
            break

    if not deltas:
        raise SystemExit("[gate-recheck] no mined spans to re-check — refusing (defense-in-depth)")
    D = np.concatenate(deltas)[:n_spans]
    anchors = {"recency_prior": np.concatenate(rec)[:n_spans]}
    if not label_free:
        anchors["proximity_to_probe"] = np.concatenate(prox)[:n_spans]
        anchors["lexical_overlap_with_y"] = np.concatenate(lexj)[:n_spans]
    point = {}
    for name, vec in anchors.items():
        try:
            point[name] = round(abs(_rankcorr(D, vec)), 4)
        except DegenerateAnchorError:
            point[name] = 0.0       # a constant reconstructed anchor on this small sample is uninformative
    worst = max(point.values()) if point else 0.0
    if worst >= DISJOINTNESS_HARD_MAX:
        raise SystemExit(
            f"[gate-recheck] FAIL-CLOSED: a reconstructable anchor correlates with mined Δ at "
            f"|rho|={worst:.3f} >= hard max {DISJOINTNESS_HARD_MAX} — the stamped gate is inconsistent "
            f"with the actual mined deltas ({point}).")
    return {"spearman_point": point, "n_spans": int(D.size), "n_chunks": int(n_chunks),
            "hard_max": DISJOINTNESS_HARD_MAX, "worst": round(float(worst), 4)}


def _recover_probe_interval(bounds, C):
    """Recover the excluded q/y probe interval [plo,phi) from the gap in the (otherwise contiguous,
    span_len-strided) span tiling. The miner drops exactly the spans overlapping [plo,phi); the
    interval is the largest gap between consecutive span ends/starts. Falls back to chunk-center."""
    if not bounds:
        return C // 2, C // 2
    span_len = bounds[0][1] - bounds[0][0]
    # The tiling is at multiples of span_len; a gap > span_len between consecutive starts is the probe.
    starts = [s for (s, _e) in bounds]
    best_gap, plo, phi = 0, C // 2, C // 2
    for a, b in zip(starts, starts[1:]):
        gap = b - a
        if gap > span_len and gap > best_gap:
            best_gap, plo, phi = gap, a + span_len, b
    return plo, phi


def select_headline_seed(val_f1_by_seed):
    """DEC12 frozen-headline seed rule (REV_2026-06-27_02 methods-opus MAJOR-3).

    The single checkpoint that runs the new-benchmark cells (LV-Eval/BABILong) is the MEDIAN
    best-val-F1 seed of {42,137,2024}, ties broken by the SMALLEST seed. This is pre-registered so
    the headline is not a post-hoc moved goalpost. It is explicitly NOT "best EM on NIAH" (NIAH is the
    headline cell — picking the seed by it would be circular).

    Args:
      val_f1_by_seed: {seed:int -> best_val_f1:float} for all trained seeds.
    Returns:
      (headline_seed:int, rule:str). With an even seed count the LOWER-median (smaller-seed side)
      is returned, consistent with the smallest-seed tie-break.
    """
    if not val_f1_by_seed:
        raise SystemExit("select_headline_seed: no seeds provided")
    # Order by (val_f1, seed) so ties in F1 break to the smaller seed.
    ordered = sorted(val_f1_by_seed.items(), key=lambda kv: (kv[1], kv[0]))
    median_idx = (len(ordered) - 1) // 2          # lower-median → smaller-seed side on a tie
    headline_seed = ordered[median_idx][0]
    return headline_seed, "median best-val-F1 of trained seeds; ties -> smallest seed (DEC12)"


# ────────────────────────────────────────────────────────────────────────────
# POST-TRAINING §A.4 gate (REV_2026-06-27_02 BLOCKER-3).
# ────────────────────────────────────────────────────────────────────────────

def assert_m3a_query_mode(query_mode):
    """R4-5 (round-3 panel): the M3a trained-selector gate runs on a PROBE-FREE gate slice, so pooling a
    query state h_q from the chunk is only meaningful with a real probe. The headline M3a scorer MUST be
    query-blind (query_mode == 'none'). RAISE a clear error if a query-aware scorer is passed to the M3a
    gate. NOTE: a probe-bearing gate slice for query-aware (A1) checkpoints is an M3b deliverable — it is
    out of scope for this probe-free M3a gate."""
    if query_mode != "none":
        raise SystemExit(
            f"R4-5 FAIL-CLOSED: the M3a trained-selector gate requires a query-blind scorer "
            f"(query_mode=='none'), got query_mode={query_mode!r}. The M3a gate slice is PROBE-FREE, so a "
            f"query-aware (A1) scorer cannot be meaningfully gated here; a probe-bearing gate slice for "
            f"query-aware checkpoints is an M3b deliverable.")


def require_miner_provenance(mined_meta, field, labels_basename="mined.json"):
    """R4-3 (round-3 panel): read a miner provenance field needed to reconstruct the IDENTICAL gate slice
    EXPLICITLY from the mined JSON _meta; FAIL CLOSED (SystemExit) if absent/empty. NO silent default
    (headline_seed / len(per_chunk) / 64) — a default would let a DIFFERENT slice be scored than the
    mining-Δ gate used, breaking the BOTH-gates comparison."""
    if field not in mined_meta or mined_meta[field] in (None, "", {}, []):
        raise SystemExit(
            f"R4-3 FAIL-CLOSED: headline run needs miner provenance _meta.{field} to reconstruct the "
            f"IDENTICAL gate slice; it is absent/empty in {labels_basename}. Re-mine with a miner that "
            f"stamps gate-slice provenance (no silent default).")
    return mined_meta[field]


def enforce_headline_admissible(is_headline_run, headline_admissible, mining_pass, trained_gate,
                                artifact_paths=(), openly_supervised=False):
    """R4-1(b) (round-3 panel) FAIL-CLOSED: a HEADLINE run that is NOT admissible (mining_gate.gate_pass
    AND trained_selector_gate.gate_pass not both satisfied) must RAISE (SystemExit) — and NO
    headline-claimable artifact (checkpoint or results JSON marked headline) may survive. Removes any
    listed artifact_paths first so a failed headline arm leaves nothing mistakable for a headline artifact.
    No-op for a non-headline run or an admissible headline run. Returns nothing (raises on fail).

    DEC20 / RT-3 (the discipline shift): for an OPENLY-SUPERVISED leg (A8), §A.4 is DESCRIPTIVE (Δρ), NOT
    the admissibility kill — so this is a NO-OP (a §A.4 gate-FAIL is expected and fine; the artifact is
    kept). The label-free kill path is UNCHANGED (openly_supervised defaults False)."""
    if openly_supervised:
        return
    if not (is_headline_run and not headline_admissible):
        return
    removed = []
    for p in artifact_paths:
        if p and os.path.exists(p):
            os.remove(p); removed.append(os.path.relpath(p, ROOT))
    trained_pass = bool(trained_gate["gate_pass"]) if trained_gate is not None else None
    raise SystemExit(
        "R4-1(b) FAIL-CLOSED: headline run is NOT headline-admissible — at least one §A.4 gate failed "
        f"(mining_pass={mining_pass}, trained_pass={trained_pass}). No headline-claimable artifact may be "
        f"written; removed {removed}. The arm can NEVER support a headline / scoped / earned verdict.")


def assert_openly_supervised_ok(openly_supervised, target, all_seeds, smoke=False):
    """DEC20 / RT-3 interlock (D2-1/D2-3): --openly-supervised is the SUPERVISED carve-out from the §A.4
    kill. Guard it so it is not exploitable by a label-free leg: (a) it is INVALID for a LABEL-FREE target
    (tie/downstream_delta) — §A.4 BINDS any label-free claim (DEC15 symmetric clause); (b) it REQUIRES
    --all-seeds, since an openly-supervised leg is a HEADLINE claim (all 3 seeds) whose descriptive §A.4 Δρ
    block is computed only on a headline run (else the artifact carries openly_supervised=True with a
    trained_selector_gate=None and the verifier raises). No-op when the flag is off."""
    if not openly_supervised:
        return
    if target in ("tie", "downstream_delta"):
        raise SystemExit(
            f"--openly-supervised is INVALID for the label-free target '{target}' — §A.4 BINDS any label-free "
            "claim (DEC15/DEC20). Only a supervised leg (target=hard_negative [A8], or the needle-supervised "
            "capacity-matched control via --query-head) may declare openly-supervised.")
    if not all_seeds and not smoke:
        raise SystemExit(
            "--openly-supervised requires --all-seeds (except --smoke): an openly-supervised A8 HEADLINE claim "
            "trains all 3 seeds 42/137/2024 so the DESCRIPTIVE §A.4 Δρ block is computed + stamped (else the "
            "artifact would carry openly_supervised=True with trained_selector_gate=None and fail verification, D2-3).")


def gate_trained_selector_core(trained_scores_by_chunk, anchor_by_chunk, arm_name="downstream_delta",
                               seed=0):
    """Compute the §A.4 disjointness gate on the FROZEN TRAINED selector's per-span scores vs the 7
    anchors (REV_2026-06-27_02 BLOCKER-3). This is the GATE-COMPUTATION CORE — pure numpy, fully
    implemented and unit-testable. It is identical in form to the miner's mining-Δ gate but consumes
    the trained selector's per-token scores (mean-pooled per span) instead of the mined Δ.

    Args:
      trained_scores_by_chunk: list of 1-D arrays — the trained selector's per-SPAN score for each
          held-out chunk (under the retention inference path: the SAME extract_all_hidden_states +
          scorer the eval uses, mean-pooled over each 64-tok span).
      anchor_by_chunk: {anchor: list of per-chunk per-span anchor arrays} covering all 7
          DISJOINTNESS_ANCHORS, aligned to trained_scores_by_chunk (same layout the miner builds).
    Returns: a gate block of the SAME shape assert_disjointness_gate enforces, with gate_pass evaluated
    at the CLUSTER level (cluster bootstrap by chunk). FAILS CLOSED on a degenerate anchor.
    """
    from scripts.mine_downstream_labels import compute_disjointness_gate
    # Re-use the miner's cluster-bootstrap gate verbatim — only the "target" series differs (trained
    # selector scores instead of mined Δ), so the two gates are computed identically and comparably.
    return compute_disjointness_gate(arm_name, trained_scores_by_chunk, anchor_by_chunk, seed=seed)


@torch.no_grad()
def _score_trained_selector_on_slice(scorer_ckpt, tokenizer, gate_chunks, device, dtype, span_len,
                                     q_ids_by_chunk=None):
    """GPU-DEFERRED model forward (REV_2026-06-27_02 r2 BLOCKER-3, FIX-1 step (a)+(b)).

    THIS is the SINGLE GPU-dependent step of gate_trained_selector. It is the only thing exercised at
    M3a run time (everything downstream — pooling, anchor recompute, core, conjunction, stamping — is
    pure CPU and unit-tested with a monkeypatched stand-in for this function). It loads the FROZEN
    trained selector EXACTLY as the eval will (eval_selector_swap.build_haste(strategy='learned',
    scorer_ckpt=...)), then for each held-out chunk runs the RETENTION INFERENCE path
    (model._extract_hidden_states -> retainer.compute_learned_scores) so the per-token scores are
    byte-identical to retention inference. Returns a list of per-token (C,) numpy score arrays.

    q_ids_by_chunk (M3b T3-4): None = the M3a/TIE PROBE-FREE path — assert the scorer is query-blind +
    score h_q=None (M3a/TIE do NOT regress). A list (aligned to gate_chunks) = the A1 query-conditioned
    path: the scorer MUST be query-aware, and h_q is pooled per chunk from the RECONSTRUCTED synth_qy
    query ids (T3-4b: gate h_q <- reconstructed q, NOT stored mining q_ids; the byte-identity is on the
    SHARED pooling routine) and threaded into compute_learned_scores so the §A.4 gate certifies the
    ACTUAL A1 signal.

    Kept tiny and side-effect-isolated so the rest of gate_trained_selector is testable without a GPU.
    """
    # Imported lazily: these pull in torch model loading / the eval harness, which the CPU unit tests
    # never touch (they monkeypatch THIS function).
    from transformers import AutoModelForCausalLM
    from scripts.eval_selector_swap import build_haste, _scorer_query_mode, pool_query_hidden

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base.eval()
    # SAME load path the retention eval uses (strategy='learned' + scorer_ckpt override). build_haste
    # already fail-closes if the override is byte-identical to the needle clean.pt (forged PARITY).
    model = build_haste(base, device, dtype, tokenizer, ckpt_path=None,
                        lora_rank=0, strategy="learned", scorer_ckpt=scorer_ckpt)
    qmode = _scorer_query_mode(model)
    if q_ids_by_chunk is None:
        # ── M3a/TIE (R4-5): PROBE-FREE slice — the scorer MUST be query-blind (h_q is never pooled). ──
        assert_m3a_query_mode(qmode)
    else:
        # ── A1 (T3-4): query-conditioned gate — the scorer MUST be query-aware + one reconstructed q per chunk. ──
        if qmode != "query":
            raise SystemExit(f"q_ids_by_chunk supplied (A1 gate) but scorer query_mode={qmode!r} (expected 'query').")
        if len(q_ids_by_chunk) != len(gate_chunks):
            raise SystemExit(f"q_ids_by_chunk length {len(q_ids_by_chunk)} != gate_chunks {len(gate_chunks)} (fail-closed).")
    scores_by_chunk = []
    for ci, ch in enumerate(gate_chunks):
        chunk = torch.tensor(ch[:CHUNK_SIZE], dtype=torch.long, device=device).unsqueeze(0)
        h = model._extract_hidden_states(chunk)                     # (1, C, D) — eval feature path
        h_q = None if q_ids_by_chunk is None else pool_query_hidden(model, q_ids_by_chunk[ci], device)
        per_tok = model.token_retainer.compute_learned_scores(h, h_q=h_q)    # (1, C)
        scores_by_chunk.append(per_tok[0].float().cpu().numpy())
    del model, base
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return scores_by_chunk


def gate_trained_selector(scorer_ckpt, held_out_val_slice, tokenizer=None, seed=42, span_len=64,
                          device="cuda", dtype=None, score_fn=None, _require_clean=True,
                          miner_slice_per_chunk=None, miner_slice_id=None, scorer_query_mode=None):
    """POST-TRAINING §A.4 gate on the FROZEN TRAINED selector (REV_2026-06-27_02 r2 BLOCKER-3, FIX-1).

    The mining-Δ gate certifies the LABEL; this certifies the TRAINED SELECTOR that actually drives
    retention. The headline arm must pass BOTH. Recomputes the §A.4 gate on the trained selector's
    per-token scores — produced under the EXACT retention inference path (the eval's
    `model._extract_hidden_states` features + the loaded scorer, including A1 query conditioning if the
    scorer is query-aware) — vs the SAME 7 anchors on the SAME held-out PG19 `validation` slice the
    miner gate used.

    FULLY IMPLEMENTED + EXECUTABLE (no NotImplementedError). The ONLY GPU-dependent step is the single
    model-forward call `_score_trained_selector_on_slice` (FIX-1 (a)+(b)); it is injectable via
    `score_fn` so the CPU unit test exercises pooling/anchor-recompute/core/conjunction/stamping with
    SYNTHETIC per-token scores and NO GPU. The actual model forward runs at M3a run time.

    Steps (FIX-1):
      (a)+(b) load the frozen selector EXACTLY as eval will + score the held-out slice -> per-token scores
              [GPU-deferred: _score_trained_selector_on_slice, the single model forward];
      (c) mean-pool per-token scores into `span_len`-tok spans -> per-chunk per-span score arrays;
      (d) recompute the 7 canonical anchors per chunk via the miner's compute_chunk_anchors (FAIL CLOSED
          if clean.pt is missing or any anchor degenerate);
      (e) gate = gate_trained_selector_core(scores_by_chunk, anchor_by_chunk);
      (f) caller stamps the returned block into _meta.trained_selector_gate;
      (g) caller requires mining_gate.gate_pass AND this block's gate_pass for headline admissibility.

    Args:
      scorer_ckpt:        path to the frozen trained selector .pt (the headline ckpt).
      held_out_val_slice: the held-out PG19 `validation` chunks (token-id lists) — build it with
                          mine_downstream_labels.build_gate_slice(seed) so it is the SAME disjoint slice
                          the miner gate used (split='validation', seed offset +7).
      seed:               the miner seed — used to reconstruct the (q,y) synth RNG (seed +
                          GATE_SYNTH_SEED_OFFSET) byte-identically to the miner gate.
      score_fn:           OPTIONAL injection point for the GPU model forward (default:
                          _score_trained_selector_on_slice). The unit test passes a synthetic stand-in.
      _require_clean:     fail closed if checkpoints/learned_token_scorer_clean.pt is absent (needed for
                          the needle_supervised_target anchor). Tests pass False with a scorer-stubbed
                          compute_chunk_anchors.
      miner_slice_per_chunk: R4-2 belt-and-suspenders — the miner's per-gate-chunk record list
                          (`_meta.gate_slice_per_chunk`: {probe_lo, probe_hi, span_bounds}). When given,
                          the reconstructed (plo,phi)+bounds for EACH chunk MUST equal the miner's record;
                          fail closed (raise) on any mismatch. (RNG is identical-by-construction; this
                          makes a drift DETECTABLE.)
      miner_slice_id:     R4-2/R4-3 — the miner's content-hash id of the slice; the reconstructed slice is
                          re-hashed and MUST equal it (fail closed otherwise).
      scorer_query_mode:  R4-5 — the loaded scorer's query_mode. When provided (the real path passes it
                          from the loaded model; the CPU test passes it explicitly), it MUST be 'none' for
                          the M3a probe-free gate; a query-aware scorer raises.
    Returns: the trained-scorer gate block (assert_disjointness_gate-shaped, cluster-bootstrapped).
    """
    import random as _py_random
    import torch as _torch
    # Lazy imports of the miner's anchor maths (single source of truth) + the model loaders.
    from scripts.mine_downstream_labels import (
        synth_qy, _span_bounds, compute_chunk_anchors, GATE_SYNTH_SEED_OFFSET, gate_slice_id,
        chunk_ids_sha,
    )
    from transformers import AutoModelForCausalLM
    from models.retention import LearnedTokenScorer

    if dtype is None:
        dtype = _torch.bfloat16 if PRECISION == "bfloat16" else _torch.float16
    if not held_out_val_slice:
        raise SystemExit("gate_trained_selector: empty held-out validation slice — refusing (fail-closed)")
    # R4-5 / M3b T3-4: the M3a/TIE gate is probe-free (query-blind, enforced); the A1 path (query_mode==
    # 'query') is query-CONDITIONED — it reconstructs synth_qy per chunk + threads h_q (no assert).
    is_a1 = (scorer_query_mode == "query")
    if scorer_query_mode is not None and not is_a1:
        assert_m3a_query_mode(scorer_query_mode)
    # FAIL CLOSED if the needle clean.pt is absent (the needle_supervised_target anchor needs it). This
    # mirrors the miner's BLOCKER-2 fail-closed. Tests skip with _require_clean=False (scorer stubbed).
    if _require_clean and not os.path.exists(CLEAN_CKPT):
        raise SystemExit(
            f"gate_trained_selector FAIL-CLOSED: clean.pt absent — cannot compute the "
            f"needle_supervised_target anchor for the trained-selector gate. expected: {CLEAN_CKPT}")

    # M3b T3-4b: for the A1 query-conditioned gate, reconstruct the synth_qy QUERY ids per chunk (the SAME
    # deterministic Random(seed+GATE_SYNTH_SEED_OFFSET) the anchor loop below uses) so _score_trained_
    # selector_on_slice can pool the gate h_q per chunk. The gate h_q comes from the RECONSTRUCTED q (the
    # held-out slice has no stored mining q_ids); the train h_q comes from the stored mining q_ids — the
    # byte-identity test is on the shared pooling routine, not the tokens.
    q_ids_by_chunk = None
    if is_a1:
        if tokenizer is None:
            raise SystemExit("A1 gate (query_mode=='query') requires a tokenizer to reconstruct synth_qy queries.")
        q_ids_by_chunk = []
        for ch in held_out_val_slice:
            qy = synth_qy(tokenizer, ch, span_len,
                          _py_random.Random(seed + GATE_SYNTH_SEED_OFFSET), q_ctx=24, y_len=24)
            q_ids_by_chunk.append(qy[0])                            # synth_qy -> (q_ids, y_ids, plo, phi)

    # (a)+(b) GPU-DEFERRED single model forward -> per-token trained scores per chunk. The M3a/TIE call
    # signature is UNCHANGED (no q_ids kwarg) so existing injected score_fn stand-ins do not regress;
    # only the A1 path passes q_ids_by_chunk.
    fn = score_fn or _score_trained_selector_on_slice
    if q_ids_by_chunk is None:
        scores_per_token_by_chunk = fn(scorer_ckpt, tokenizer, held_out_val_slice, device, dtype, span_len)
    else:
        scores_per_token_by_chunk = fn(scorer_ckpt, tokenizer, held_out_val_slice, device, dtype, span_len,
                                       q_ids_by_chunk=q_ids_by_chunk)
    if len(scores_per_token_by_chunk) != len(held_out_val_slice):
        raise SystemExit("gate_trained_selector: score_fn returned wrong number of chunks (fail-closed)")

    # Load the backbones + needle scorer ONCE for the anchor recompute (skipped entirely when the test
    # injects a score_fn AND stubs compute_chunk_anchors — i.e. no GPU/model needed on the CPU path).
    base_eager = base_sdpa = scorer = None
    need_models = score_fn is None        # only the real path needs real backbones for the anchors
    # REV_2026-07-04 M1 / RT-3 TRAP-3: the needle clean.pt anchor is only DEFINED for the canonical 1.5B base.
    # Guard on the base ID (semantic), NOT hidden_size (a non-Qwen 1536-dim base would spoof the dim check).
    base_is_canonical = (BASE_MODEL_ID == CANONICAL_BASE_1P5B)
    # RT-3 TRAP-1: clean.pt EXISTS on this host, so the _require_clean existence check (above) passes; the real
    # 3B crash is the matmul of the 1536-dim clean.pt scorer on 2048-dim hidden states. The guard therefore lives
    # HERE (skip the clean.pt LOAD on a non-canonical base), not at the existence check.
    drop_needle = need_models and not base_is_canonical     # the real non-1.5B path: needle anchor undefined
    if need_models:
        base_sdpa = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device).eval()
        base_eager = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
            attn_implementation="eager").to(device).eval()
        if base_is_canonical:
            if int(base_sdpa.config.hidden_size) != 1536:   # defense: the canonical id MUST be the 1536-dim base
                raise SystemExit(
                    f"gate_trained_selector: canonical base {CANONICAL_BASE_1P5B} has hidden_size "
                    f"{base_sdpa.config.hidden_size} != 1536 — refusing (clean.pt anchor mismatch, fail-closed).")
            scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
            scorer.load_state_dict(_torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True))
            scorer = scorer.to(device).eval()
        else:
            # Non-canonical base (O12 3B probe): the needle_supervised_target anchor is undefined; skip the
            # clean.pt load and drop that ONE anchor (the other 6 compute genuinely on this backbone). The
            # dropped anchor is stamped with a conservative sentinel at block assembly (below).
            scorer = None
            print(f"[gate] non-canonical base {BASE_MODEL_ID} (hidden={base_sdpa.config.hidden_size}): "
                  f"needle_supervised_target anchor UNDEFINED -> descriptive gate on 6/7 anchors + conservative "
                  f"sentinel (REV_2026-07-04 M1).")

    # R4-2: collect the reconstructed per-chunk slice record (probe interval + tiling) so it can be
    # asserted equal to the miner's record (per-chunk) AND re-hashed to match the miner's slice id.
    recon_slice_per_chunk = []
    # RT-3 TRAP-2: with scorer=None (non-canonical base) compute_chunk_anchors OMITS the needle key, so the
    # assembly loop must iterate the ACTIVE anchors only (else anchors["needle_supervised_target"] KeyErrors).
    # The CPU-test path (score_fn injected, need_models False, drop_needle False) keeps all 7 unchanged.
    active_anchors = tuple(a for a in DISJOINTNESS_ANCHORS
                           if not (drop_needle and a == "needle_supervised_target"))
    scores_by_chunk, anchor_by_chunk = [], {a: [] for a in active_anchors}
    for ci, (ch, per_tok) in enumerate(zip(held_out_val_slice, scores_per_token_by_chunk)):
        if tokenizer is not None:
            # Reconstruct the SAME probe interval + bounds the miner gate used (identical synth RNG
            # seed+offset), so the trained scores and anchors tile the chunk EXACTLY as the mining-Δ
            # gate did. A fresh per-chunk RNG matches the miner's per-chunk synth_qy call.
            q_ids, y_ids, plo, phi = synth_qy(
                tokenizer, ch, span_len,
                _py_random.Random(seed + GATE_SYNTH_SEED_OFFSET), q_ctx=24, y_len=24)
            bounds = _span_bounds(len(ch), span_len, plo, phi)
        else:
            # Pure CPU test: no tokenizer/probe — the caller stubs compute_chunk_anchors; we still need
            # a plain span tiling to mean-pool the synthetic per-token scores.
            q_ids = y_ids = plo = phi = None
            bounds = _span_bounds(len(ch), span_len)
        # ── R4-2 belt-and-suspenders: the RNG is identical-by-construction (synth_qy with the SAME ──
        # Random(seed+GATE_SYNTH_SEED_OFFSET) fresh per chunk in BOTH the miner and here), so they match.
        # ASSERT it: the reconstructed (plo,phi) + span bounds MUST equal the miner's per-chunk record.
        # Fail closed (raise) on any mismatch so a code/seed/span drift can never silently miscompare.
        if miner_slice_per_chunk is not None:
            if ci >= len(miner_slice_per_chunk):
                raise SystemExit(
                    f"R4-2 FAIL-CLOSED: reconstructed gate slice has more chunks ({ci + 1}) than the "
                    f"miner's record ({len(miner_slice_per_chunk)}) — slice mismatch.")
            rec = miner_slice_per_chunk[ci]
            m_bounds = [tuple(b) for b in rec["span_bounds"]]
            if (int(rec["probe_lo"]), int(rec["probe_hi"])) != (int(plo), int(phi)):
                raise SystemExit(
                    f"R4-2 FAIL-CLOSED: chunk {ci} probe interval reconstructed=({plo},{phi}) != miner "
                    f"record=({rec['probe_lo']},{rec['probe_hi']}) — gate slice does NOT match the "
                    f"mining-Δ gate (RNG/seed/span drift).")
            if m_bounds != [tuple(b) for b in bounds]:
                raise SystemExit(
                    f"R4-2 FAIL-CLOSED: chunk {ci} span tiling reconstructed != miner record — the trained "
                    f"gate would tile the chunk differently than the mining-Δ gate did.")
            # ── R5-3: slice identity = CONTENT not just geometry. The miner stamps a sha of the chunk ──
            # token ids; assert the reconstructed chunk's sha equals it, so the trained gate verifies it is
            # scoring the IDENTICAL TEXT — not merely the identical tiling. Fail closed on any mismatch (a
            # stream/split drift would tile identically while the underlying PG19 content differs).
            rec_sha = rec.get("chunk_ids_sha")
            if rec_sha is not None:
                recon_sha = chunk_ids_sha(ch)
                if recon_sha != rec_sha:
                    raise SystemExit(
                        f"R5-3 FAIL-CLOSED: chunk {ci} content sha reconstructed={recon_sha[:16]} != miner "
                        f"record={str(rec_sha)[:16]} — the trained gate is scoring DIFFERENT chunk text than "
                        f"the mining-Δ gate did (same tiling, different content).")
        recon_slice_per_chunk.append({
            "probe_lo": int(plo) if plo is not None else None,
            "probe_hi": int(phi) if phi is not None else None,
            "span_bounds": [[int(s), int(e)] for (s, e) in bounds],
            "chunk_ids_sha": chunk_ids_sha(ch),
        })
        per_tok = np.asarray(per_tok, dtype=float)
        # (c) mean-pool per-token trained scores into span_len-tok spans.
        scores_by_chunk.append(np.array(
            [float(per_tok[s:e].mean()) for (s, e) in bounds], dtype=float))
        # (d) recompute the 7 anchors per chunk via the miner's single-source-of-truth helper.
        anchors = compute_chunk_anchors(ch, bounds, y_ids, plo, phi, span_len,
                                        base_eager, base_sdpa, scorer, device, dtype)
        for a in active_anchors:
            anchor_by_chunk[a].append(anchors[a])

    # R4-2: one-shot slice-id check (content hash over the whole reconstructed tiling). Only meaningful
    # when a real probe was reconstructed (tokenizer path); the miner's id is computed the same way.
    if miner_slice_id is not None and tokenizer is not None:
        recon_id = gate_slice_id(recon_slice_per_chunk)
        if recon_id != miner_slice_id:
            raise SystemExit(
                f"R4-2 FAIL-CLOSED: reconstructed gate-slice id {recon_id[:16]} != miner gate_slice_id "
                f"{str(miner_slice_id)[:16]} — the trained gate is NOT scoring the IDENTICAL slice the "
                f"mining-Δ gate used.")

    if need_models:
        del base_eager, base_sdpa, scorer
        if device.startswith("cuda"):
            _torch.cuda.empty_cache()

    arm = "trained_" + (os.path.splitext(os.path.basename(scorer_ckpt))[0] if scorer_ckpt else "selector")
    if not drop_needle:
        # (e) cluster-bootstrap 7-anchor gate on the TRAINED selector's per-span scores. FAILS CLOSED on a
        # degenerate anchor (compute_disjointness_gate -> _rankcorr raises DegenerateAnchorError).
        return gate_trained_selector_core(scores_by_chunk, anchor_by_chunk, arm_name=arm, seed=seed)

    # (e') REV_2026-07-04 M1 (non-canonical base): the needle_supervised_target anchor is UNDEFINED (no
    # dim-matched 1.5B needle selector). Compute the 6-anchor cluster-bootstrap gate (same maths as
    # compute_disjointness_gate — cluster_spearman_upper_ci per anchor, same GATE_THRESHOLD, same block
    # shape assert_trained_gate_block enforces), then STAMP the 7th anchor with a CONSERVATIVE sentinel.
    # WHY 1.0 not 0.0 (Fable M1): this selector is needle-supervised BY CONSTRUCTION, so its needle anchor
    # would be ~1 (its 1.5B twin's is near-1). Stamping 0.0 = "measured NO needle correlation" errs in the
    # FLATTERING direction and can flip gate_pass to True where the 1.5B twin stamps False. 1.0 is both
    # conservative (assumed-maximal) AND the best point estimate, and forces gate_pass=False consistently
    # with the 1.5B twin. gate_pass is DESCRIPTIVE here (openly-supervised, DEC20) so False costs nothing.
    from scripts.mine_downstream_labels import cluster_spearman_upper_ci, GATE_THRESHOLD
    _needle = "needle_supervised_target"
    upper_ci, point_ci = {}, {}
    n_chunks = n_spans = 0
    for a in active_anchors:                                # the 6 computable anchors (needle omitted)
        pt, up, nc, ns = cluster_spearman_upper_ci(scores_by_chunk, anchor_by_chunk[a], seed=seed)
        upper_ci[a] = round(up, 4); point_ci[a] = round(pt, 4); n_chunks, n_spans = nc, ns
    pass_6anchor = bool(max(abs(v) for v in upper_ci.values()) < GATE_THRESHOLD)
    SENTINEL = 1.0
    upper_ci[_needle] = SENTINEL; point_ci[_needle] = SENTINEL     # undefined -> conservative, NOT measured
    worst = max(abs(v) for v in upper_ci.values())
    return {
        "spearman_upper_ci": upper_ci,
        "spearman_point": point_ci,
        "threshold": GATE_THRESHOLD,
        "gate_pass": bool(worst < GATE_THRESHOLD),          # derived-consistent (worst=1.0 -> False)
        "n_held_out": int(n_spans),
        "n_spans": int(n_spans),
        "n_chunks": int(n_chunks),
        "bootstrap": "cluster_by_pg19_chunk",
        "granularity": "span",
        # ── provenance for the sentinel (so 1.0 is never read as measured) ──
        "needle_anchor_status": (f"undefined_non_canonical_base ({BASE_MODEL_ID}); "
                                 f"sentinel={SENTINEL} conservative (assumed-maximal, NOT measured)"),
        "gate_pass_basis": "6_of_7_anchors_computed",
        "gate_pass_6anchor": pass_6anchor,                  # the boolean over the 6 REAL anchors
    }


# ────────────────────────────────────────────────────────────────────────────
# Build per-token labels from the mined per-span deltas (top-p binary, broadcast).
# ────────────────────────────────────────────────────────────────────────────

def build_labels(per_chunk, top_p, chunk_size, label_key="span_deltas"):
    """For each chunk: rank its spans by the per-span importance score, mark the top-p fraction positive,
    broadcast to tokens.

    `label_key` selects the mined importance series: 'span_deltas' (A2 downstream_delta, DEFAULT) or
    'span_ties' (O16 TIE). The top-p binary recipe is IDENTICAL — only the score source differs.
    Returns (chunks, labels): lists aligned, each label a length-`chunk_size` {0,1} float vector.
    top-p is taken WITHIN each chunk (so the positive rate is ~uniform per chunk and matches the
    F21/O11 ~per-chunk positive-rate regime under the same pos_weight). A span with no score (e.g. a Δ
    span dropped near the q/y probe region; TIE tiles all spans) is implicitly negative (tokens stay 0).
    """
    chunks, labels = [], []
    for rec in per_chunk:
        ids = rec["chunk_ids"][:chunk_size]
        if len(ids) < chunk_size:
            # should not happen (miner pads), but guard
            ids = ids + [0] * (chunk_size - len(ids))
        bounds = rec["span_bounds"]
        deltas = np.asarray(rec[label_key], dtype=float)
        lab = np.zeros(chunk_size, dtype=np.float32)
        if len(deltas) > 0:
            n_pos = max(1, int(round(top_p * len(deltas))))
            top_idx = np.argsort(-deltas)[:n_pos]
            for j in top_idx:
                s, e = bounds[j]
                lab[s:min(e, chunk_size)] = 1.0
        chunks.append(ids)
        labels.append(lab.tolist())
    return chunks, labels


# ────────────────────────────────────────────────────────────────────────────
# D3 (E0/A8, RT-6a): the hard-negative corpus label builder + the contrastive margin loss.
# The corpus (evaluation/hard_negative_corpus.py) emits, per chunk: chunk_ids, span_bounds (ALL spans),
# gold_span_idx (POSITIVE), distractor_span_idx (NEGATIVE), and aligned `pairs` [[gold_i, distr_j], ...]
# for the margin s(gold) - s(matched_distractor) >= margin. build_labels' top-p recipe does NOT apply
# (labels are explicit here); the margin is a NET-NEW term on top of the existing BCE.
# ────────────────────────────────────────────────────────────────────────────

def build_hard_negative_labels(per_chunk, chunk_size):
    """Consume the hard-negative corpus per_chunk ->
    (chunks, labels, span_bounds_by_chunk, pairs_by_chunk, q_ids_by_chunk).
    Labels are EXPLICIT: gold-span tokens = 1.0, everything else (incl. distractor spans) = 0.0. `pairs`
    are aligned (gold_span_idx, matched_distractor_span_idx) per chunk for the contrastive margin.
    `q_ids_by_chunk[i]` is the per-record QUERY token ids (for the A8 query head's h_q; None if the record
    has no query — the query-blind fallback). Fails closed on a pair that references an out-of-range span
    index, OR (D3-1/D4-1) on a gold / pair-referenced span whose tokens fall past chunk_size (truncated
    away) — that would silently train a phantom margin term + a zero-positive BCE label."""
    chunks, labels, sb_by_chunk, pairs_by_chunk, q_ids_by_chunk = [], [], [], [], []
    for rec in per_chunk:
        ids = rec["chunk_ids"][:chunk_size]
        if len(ids) < chunk_size:
            ids = ids + [0] * (chunk_size - len(ids))
        bounds = rec["span_bounds"]
        pairs = [tuple(p) for p in rec.get("pairs", [])]
        for gi, di in pairs:
            if not (0 <= gi < len(bounds) and 0 <= di < len(bounds)):
                raise ValueError(f"hard-negative pair ({gi},{di}) out of range for {len(bounds)} spans")
        # D3-1/D4-1 fail-closed: every GOLD and pair-referenced span must fit fully within chunk_size
        # (e <= chunk_size). A truncated-away gold/distractor span is a phantom label/margin -> refuse.
        must_fit = set(rec.get("gold_span_idx", []))
        for gi, di in pairs:
            must_fit.update((gi, di))
        for si in must_fit:
            s, e = bounds[si]
            if e > chunk_size or s >= chunk_size:
                raise ValueError(f"span {si} bounds ({s},{e}) exceed chunk_size {chunk_size} — a gold / "
                                 f"pair-referenced span was truncated away (D3-1); rebuild the chunk to fit")
        lab = np.zeros(chunk_size, dtype=np.float32)
        for gi in rec.get("gold_span_idx", []):
            s, e = bounds[gi]
            lab[s:min(e, chunk_size)] = 1.0
        chunks.append(ids)
        labels.append(lab.tolist())
        sb_by_chunk.append([tuple(b) for b in bounds])
        pairs_by_chunk.append(pairs)
        q_ids_by_chunk.append(rec.get("q_ids"))
    return chunks, labels, sb_by_chunk, pairs_by_chunk, q_ids_by_chunk


def span_scores_from_tokens(token_scores, span_bounds):
    """Mean-pool a chunk's per-token scores (C,) over each span's [s,e) bounds -> per-span scores
    (num_spans,). Differentiable (torch mean), so the margin flows gradients to the scorer."""
    import torch
    C = token_scores.shape[0]
    out = []
    for s, e in span_bounds:
        e = min(e, C)
        out.append(token_scores[s:e].mean() if e > s else token_scores.new_zeros(()))
    return torch.stack(out) if out else token_scores.new_zeros((0,))


def contrastive_margin_loss(span_scores, pairs, margin):
    """Hinge margin over aligned (gold, distractor) span-index pairs (RT-6a):
    mean_pairs relu(margin - (s[gold] - s[distractor])). Zero for a satisfied pair
    (s[gold] - s[distractor] >= margin); positive + gradient-bearing for a violated one. 0.0 if no pairs."""
    import torch
    if not pairs:
        return span_scores.new_zeros(())
    terms = [torch.clamp(margin - (span_scores[gi] - span_scores[di]), min=0.0) for gi, di in pairs]
    return torch.stack(terms).mean()


def _atomic_promote(temp_to_final):
    """R5-2: atomically rename each temp artifact to its final headline path. os.replace is atomic on the
    same filesystem (both paths live under ROOT), so a final headline-claimable path either does not exist
    or is the fully-validated artifact — never a half-written intermediate."""
    for temp, final in temp_to_final:
        os.replace(temp, final)


def _remove_temp_artifacts(temp_to_final):
    """R5-2: best-effort removal of any temp (non-headline-marked) artifacts so a gate raise leaves NOTHING
    headline-claimable. Safe to call after a partial promote (missing temps are ignored)."""
    for temp, _final in temp_to_final:
        if temp and os.path.exists(temp):
            try:
                os.remove(temp)
            except OSError:
                pass


def assert_force_safe_for_headline(is_headline_run, force, final_paths):
    """R6-2 (round-5 design panel) FAIL-CLOSED: a headline rerun with --force must not be able to leave a
    STALE final headline artifact.

    The exception cleanup only removes `.headline_tmp` temps, so an OLD final checkpoint/result from a prior
    run would SURVIVE if the current trained gate raises. We pick the simplest robust option: DISALLOW
    --force for a headline run when any of `final_paths` already exists, and tell the user to remove them
    first. No-op for a non-headline run, when --force is not set, or when no final headline path exists.
    Raises SystemExit (the trainer's fail-closed convention) otherwise. Pure / side-effect-free so it is
    unit-testable without invoking main()."""
    if not (is_headline_run and force):
        return
    existing = [p for p in final_paths if p and os.path.exists(p)]
    if existing:
        raise SystemExit(
            "R6-2 FAIL-CLOSED: --force is not allowed for a HEADLINE run when final headline artifacts "
            "already exist, because a trained-gate raise would otherwise leave a STALE (no-longer-"
            "gate-validated) final headline artifact on disk. Remove the existing final headline "
            f"path(s) and re-run: {[os.path.relpath(p, ROOT) for p in existing]}")


class _ChunkDataset(torch.utils.data.Dataset):
    def __init__(self, chunks, labels):
        self.items = [{"input_ids": torch.tensor(c, dtype=torch.long),
                       "labels": torch.tensor(l, dtype=torch.float)} for c, l in zip(chunks, labels)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@torch.no_grad()
def extract_query_hidden(base_model, q_ids_list, extraction_layer_idx, device):
    """M3b / A1 (T2-1): pool h_q per chunk from its STORED mining `q_ids` — run the SAME manual
    extraction-layer forward `extract_all_hidden_states` uses (embed → layers[0..idx-1]), then MEAN-pool
    over the q tokens → (1, D). The POOLING ROUTINE (final-layer mean over the query tokens) matches the
    eval-side `eval_selector_swap.pool_query_hidden` (T3-4: the byte-identity is the routine, not the
    tokens — train uses the stored mining q_ids, the gate uses the reconstructed synth_qy q). Returns
    (N, 1, D) float32 aligned to the chunk order."""
    inner = getattr(base_model, "model", None)
    if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
        inner = inner.model
    out = []
    for q_ids in q_ids_list:
        ids = torch.tensor([list(q_ids)], dtype=torch.long, device=device)
        h = inner.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        extra = {}
        if hasattr(inner, "rotary_emb"):
            extra["position_embeddings"] = inner.rotary_emb(h, pos_ids)
        for i in range(extraction_layer_idx):
            lo = inner.layers[i](h, **extra)
            h = lo[0] if isinstance(lo, tuple) else lo
        out.append(h.mean(dim=1).float().cpu())          # (1, D) mean over the q tokens
    return torch.stack(out, dim=0)                       # (N, 1, D)


def train_query_selector(hidden_states, labels, h_q, hidden_dim, num_epochs=30,
                         lr=1e-3, pos_weight=50.0, device="cuda",
                         span_bounds_by_chunk=None, pairs_by_chunk=None, margin=None, margin_weight=1.0,
                         query_mode="query"):
    """M3b / A1: train the QUERY-CONDITIONED LearnedTokenScorer (query_mode='query'). Mirrors
    `training.train_selector.train_selector` EXACTLY (same 90/10 split, AdamW+cosine, BCE-with-logits +
    pos_weight, best-by-val-F1@thr0, batch_size=32) — the ONLY differences are (i) the head is built
    query_mode='query' and (ii) the per-chunk h_q is threaded into the forward. So an A1 vs F31-blind
    contrast differs only in the scorer's query-ACCESS, not the recipe. h_q: (N,1,D) aligned to
    hidden_states (N,C,D). Returns (scorer, best_val_f1).

    D3 (E0/A8, RT-6a): when `margin` is not None, add the contrastive term
    `margin_weight * mean_pairs relu(margin - (s[gold] - s[distractor]))` to the BCE, using the per-chunk
    span_bounds_by_chunk + pairs_by_chunk (aligned to hidden_states). margin=None -> BCE-ONLY, byte-identical
    to the M3b/A1 path (this is exactly the BCE_ONLY_ABLATION arm).

    A2/A4 (r2, haste_v2_aaai_strengthening_directions §3): query_mode='none' trains the 1536-dim
    query-BLIND head (h_q ignored, may be None) with the SAME recipe/margin machinery — the A8-blind /
    blind-control arms differ from the query arms ONLY in the scorer's query-ACCESS."""
    import torch.nn.functional as F
    blind = (query_mode == "none")
    scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256, query_mode=query_mode).to(device)
    N, C, D = hidden_states.shape
    if blind:
        h_q = torch.zeros(N, 1, D)      # placeholder for uniform slicing; NEVER fed to the scorer below
    assert h_q.shape[0] == N and h_q.shape[-1] == D, f"h_q {tuple(h_q.shape)} misaligned to hidden {tuple(hidden_states.shape)}"
    n_train = int(0.9 * N)
    tr_h, tr_l, tr_q = hidden_states[:n_train], labels[:n_train], h_q[:n_train]
    va_h, va_l, va_q = hidden_states[n_train:], labels[n_train:], h_q[n_train:]
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    pw = torch.tensor([pos_weight], device=device)
    best_val_f1, best_state, bs = 0.0, None, 32
    for epoch in range(num_epochs):
        scorer.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            h = tr_h[idx].to(device); l = tr_l[idx].to(device); q = tr_q[idx].to(device)
            scores = scorer(h) if blind else scorer(h, h_q=q)   # (B, C) — q is (B,1,D), broadcast over C
            loss = F.binary_cross_entropy_with_logits(scores, l, pos_weight=pw)
            if margin is not None and pairs_by_chunk is not None:   # D3 RT-6a: the contrastive margin term
                mterms = []
                for bi, orig in enumerate(idx.tolist()):
                    prs = pairs_by_chunk[orig]
                    if prs:
                        ss = span_scores_from_tokens(scores[bi], span_bounds_by_chunk[orig])
                        mterms.append(contrastive_margin_loss(ss, prs, margin))
                if mterms:
                    loss = loss + margin_weight * torch.stack(mterms).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0); opt.step()
        sched.step()
        scorer.eval()
        with torch.no_grad():
            vs = []
            for start in range(0, len(va_h), bs):
                vb = va_h[start:start + bs].to(device)
                vs.append((scorer(vb) if blind
                           else scorer(vb, h_q=va_q[start:start + bs].to(device))).cpu())
            vs = torch.cat(vs, dim=0)
            preds = (vs > 0).float()
            tp = ((preds == 1) & (va_l == 1)).sum().item()
            fp = ((preds == 1) & (va_l == 0)).sum().item()
            fn = ((preds == 0) & (va_l == 1)).sum().item()
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
    if best_state is not None:
        scorer.load_state_dict(best_state)
    return scorer, best_val_f1


def run_hard_negative(args, device=None):
    """E0/A8 (DEC20) — the openly-supervised hard-negative leg. SEPARATE from the mined-label main() flow so
    the label-free path stays BYTE-IDENTICAL. Loads the hard-negative corpus, trains the A1 query head
    (query_mode='query') with the contrastive margin on the explicit gold/distractor labels + aligned pairs,
    computes a DESCRIPTIVE query-conditioned §A.4 gate (Δρ provenance, NOT a kill — openly-supervised, DEC20/
    RT-3; reuses the M3b query-aware gate path via gate_trained_selector(scorer_query_mode='query') on a fresh
    held-out PG19 gate slice), and saves per-seed ckpts + result JSONs stamped openly_supervised=True. The
    components are CPU-unit-tested; the end-to-end path is validated by the GPU-smoke (--smoke)."""
    import datetime, subprocess
    from scripts.mine_downstream_labels import build_gate_slice
    if not args.openly_supervised:
        raise SystemExit("--target hard_negative requires --openly-supervised (A8 is an openly-supervised leg, DEC20).")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)

    corpus = json.load(open(args.labels))
    per_chunk = corpus.get("per_chunk", corpus if isinstance(corpus, list) else [])
    if args.num_chunks:
        per_chunk = per_chunk[:args.num_chunks]
    if args.smoke:
        per_chunk = per_chunk[:8]
    blind = bool(getattr(args, "blind_head", False))
    chunks, token_labels, sb, pairs, q_ids_list = build_hard_negative_labels(per_chunk, CHUNK_SIZE)
    if not chunks:
        raise SystemExit("E0/A8: corpus empty.")
    if not blind and any(q is None for q in q_ids_list):
        raise SystemExit("E0/A8: a record lacks q_ids (the A8 query head needs h_q per chunk; "
                         "the --blind-head arm does not).")
    n = len(chunks)
    realized = float(np.mean([np.mean(l) for l in token_labels]))
    pos_weight = derive_pos_weight(realized)
    print(f"[E0/A8] {n} hard-negative chunks (r={realized:.4f}, pos_weight={pos_weight:.2f}); "
          f"margin={args.margin} weight={args.margin_weight}; "
          f"head={'1536-dim query-BLIND (A2/A4 r2)' if blind else '3073-dim query-aware (A1)'}; "
          f"corpus={os.path.basename(args.labels)}")

    frozen_meta_path = os.path.join(ROOT, getattr(args, "frozen_meta", None) or "e0_a8_frozen_meta.json")
    frozen = json.load(open(frozen_meta_path))
    if not str(frozen.get("frozen_utc_placeholder", "")).startswith("FROZEN "):
        raise SystemExit(f"E0/A8: {os.path.basename(frozen_meta_path)} is NOT frozen — run "
                         f"`e0_a8_verdict.py --freeze --meta {os.path.basename(frozen_meta_path)}` first.")
    frozen_sha = sha256_bytes(json.dumps(frozen, sort_keys=True).encode())

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True).to(device).eval()
    ex_layer = base.config.num_hidden_layers
    hidden, labels = extract_all_hidden_states(base, _ChunkDataset(chunks, token_labels), ex_layer,
                                               batch_size=8, device=device)
    h_q = None if blind else extract_query_hidden(base, q_ids_list, ex_layer, device)
    del base
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    seeds = TRAINING_SEEDS if args.all_seeds else (args.seed,)
    # E0/A8: distinct ckpt/result STEM per arm so the HEADLINE_A8 (margin ON), BCE_ONLY_ABLATION (margin off,
    # same corpus), and the RT-2 CAPACITY_MATCHED_CONTROL (margin off, NEEDLE corpus) do NOT clobber one
    # another. --out-name is a plain prefix here (NOT a {seed} template — '_s{seed}' is appended). Default
    # 'a8_hardneg' keeps the original A8 filenames.
    stem = args.out_name or ("a8_blind" if blind else "a8_hardneg")
    if "{seed}" in stem:
        raise SystemExit("--target hard_negative: --out-name is a plain stem (e.g. a8_bceonly / a8_needlectrl); "
                         "do NOT include '{seed}' (it is appended automatically).")
    arm_label = {"a8_hardneg": "HEADLINE_A8", "a8_bceonly": "BCE_ONLY_ABLATION_RT6a",
                 "a8_needlectrl": "CAPACITY_MATCHED_CONTROL_RT2",
                 "a8_blind": "HEADLINE_A8_BLIND_r2",
                 "a8_blindctrl": "BLIND_NEEDLE_CONTROL_A2_r2"}.get(stem, stem)
    gate_seed, gate_n = 4242, (8 if args.smoke else 200)   # fixed held-out PG19 slice for the descriptive §A.4
    utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"

    val_f1_by_seed, out_paths = {}, {}
    for seed in seeds:
        torch.manual_seed(seed); py_random.seed(seed); np.random.seed(seed)
        scorer, best_f1 = train_query_selector(
            hidden, labels, h_q, hidden.shape[-1], num_epochs=(2 if args.smoke else args.epochs),
            lr=1e-3, pos_weight=pos_weight, device=device,
            span_bounds_by_chunk=sb, pairs_by_chunk=pairs, margin=args.margin, margin_weight=args.margin_weight,
            query_mode=("none" if blind else "query"))
        val_f1_by_seed[seed] = float(best_f1)
        ckpt = os.path.join(ROOT, "checkpoints", f"{stem}{'_smoke' if args.smoke else ''}_s{seed}.pt")
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(scorer.state_dict(), ckpt)
        if os.path.exists(CLEAN_CKPT) and sha256_file(ckpt) == sha256_file(CLEAN_CKPT):
            os.remove(ckpt); raise SystemExit("FATAL: A8 ckpt byte-identical to clean.pt (DEC15).")
        del scorer
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        # DESCRIPTIVE query-conditioned §A.4 gate (openly-supervised: Δρ provenance, gate-FAIL is NOT a kill).
        # M3b query-aware path (a1_gate_diagnostic pattern): a fresh held-out PG19 slice + scorer_query_mode='query';
        # NO miner-provenance cross-check (this corpus is not a mined-labels JSON). The --blind-head arm
        # (A2/A4 r2) is query-BLIND -> the M3a probe-free gate path (scorer_query_mode='none').
        gate_chunks = build_gate_slice(tok, gate_n, CHUNK_SIZE, gate_seed)
        gate_block = gate_trained_selector(ckpt, gate_chunks, tokenizer=tok, seed=gate_seed, span_len=64,
                                           device=device, dtype=dtype,
                                           scorer_query_mode=("none" if blind else "query"))
        max_rho = max(abs(float(v)) for v in gate_block["spearman_upper_ci"].values())
        # REV_2026-07-04 M2 (de-E0 provenance): --meta-key overrides the E0 key so an O12/other-experiment
        # artifact is NOT stamped as (and governed by) E0's frozen bars. Default (None) -> the E0 key, byte-
        # identical. When overridden, stamp frozen_meta_role to disclose the frozen meta is a MECHANICAL
        # freeze-gate check only (the experiment is governed by its own design note, not E0 bars).
        meta = {
            "key": (getattr(args, "meta_key", None) or "2026-06-30_05_e0-a8-sft-recovery"),
            "arm": arm_label, "seed": seed,
            "openly_supervised": True, "label_free_claim": False,
            "trained_selector_gate": gate_block, "trained_gate_pass": bool(gate_block.get("gate_pass")),
            "headline_seed": None, "mining_gate_pass": None, "headline_admissible": None,
            "target": "hard_negative", "margin": args.margin, "margin_weight": args.margin_weight,
            "query_mode": ("none" if blind else "query"), "blind_head": blind,
            "pos_weight": pos_weight, "realized_pos_rate": realized, "val_f1": float(best_f1),
            "n_chunks": n, "gate_seed": gate_seed, "gate_chunks": gate_n, "gate_max_abs_rho": round(max_rho, 4),
            "frozen_meta_sha": frozen_sha, "frozen_meta_file": os.path.basename(frozen_meta_path),
            "checkpoint": os.path.relpath(ckpt, ROOT),
            "base_model": BASE_MODEL_ID, "precision": PRECISION, "commit": commit, "utc": utc,
        }
        if getattr(args, "meta_key", None):   # REV_2026-07-04 M2: non-E0 experiment -> disclose provenance
            meta["frozen_meta_role"] = ("trainer_mechanical_check_only; this artifact is governed by its own "
                                        "design note (NOT the E0 frozen bars)")
            if getattr(args, "experiment", None):
                meta["experiment"] = args.experiment
            meta["w1_claim"] = False          # e.g. O12 external-validity: makes NO W1 claim (evidence firewall)
        assert_headline_admissible(meta)      # self-validate the openly-supervised branch (DEC20)
        res = os.path.join(ROOT, f"paper_results_{stem}_train{'_smoke' if args.smoke else ''}_s{seed}.json")
        json.dump({"_meta": meta}, open(res, "w"), indent=2)
        out_paths[seed] = res
        print(f"[E0/A8] seed={seed} val_f1={best_f1:.4f} descriptive-gate pass={gate_block.get('gate_pass')} "
              f"max|rho|={max_rho:.3f} -> {os.path.relpath(ckpt, ROOT)}")
    print(f"[E0/A8] DONE {len(seeds)} seed(s); val_f1={val_f1_by_seed}. §A.4 DESCRIPTIVE (openly-supervised, not a "
          f"kill). NEXT: eval battery -> e0_a8_verdict.py --results.")
    return out_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=str, required=True,
                    help="miner JSON from scripts/mine_downstream_labels.py")
    ap.add_argument("--target", type=str, default="downstream_delta",
                    choices=["downstream_delta", "tie", "hard_negative"],
                    help="label mode: 'downstream_delta' (A2 self-distillation Δ; reads span_deltas), "
                         "'tie' (O16 label-free long-range-dependency; reads span_ties), or 'hard_negative' "
                         "(E0/A8, DEC20: reads a evaluation/hard_negative_corpus.py JSON via "
                         "build_hard_negative_labels -> explicit gold/distractor labels + aligned margin pairs; "
                         "use with --query-head + --margin + --openly-supervised). The end-to-end main() routing "
                         "for this target is completed + validated at GPU-integration (the human-gated step); "
                         "the loss/pair/label mechanics (build_hard_negative_labels, contrastive_margin_loss, the "
                         "train_query_selector margin hook) are CPU-tested pre-GPU.")
    ap.add_argument("--seed", type=int, default=42,
                    help="single training seed; use --all-seeds to sweep 42/137/2024 (DEC15)")
    ap.add_argument("--all-seeds", action="store_true",
                    help="train all three headline seeds (42/137/2024) in one invocation")
    ap.add_argument("--top-p", type=float, default=0.05,
                    help="fraction of TOP-Delta spans per chunk marked positive (OPEN CHOICE — see report)")
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="BCE pos_weight OVERRIDE. Default (None) DERIVES it from the realized positive "
                         "token-rate r as (1-r)/r (~15 at 6.25%%); pass a float to override + log the override.")
    ap.add_argument("--blind-head", action="store_true",
                    help="A2/A4 (r2, haste_v2_aaai_strengthening_directions §3): with --target hard_negative, "
                         "train the 1536-dim query-BLIND head (query_mode='none') on the corpus instead of the "
                         "A1 query head — the A8-blind recovery arm / the A2 mv-confound diagnostic (blind head "
                         "on the needle corpus, --out-name a8_blindctrl). Ignores q_ids; same margin machinery.")
    ap.add_argument("--frozen-meta", type=str, default=None,
                    help="E0 pre-registration file the hard_negative trainer binds to (default "
                         "e0_a8_frozen_meta.json; the r2 re-run passes e0_a8_frozen_meta_r2.json). Must be "
                         "FROZEN (e0_a8_verdict.py --freeze --meta <file>) before training.")
    ap.add_argument("--query-head", action="store_true",
                    help="M3b / A1: train the QUERY-CONDITIONED head (query_mode='query', "
                         "s_i=MLP([h_i;⟨h_q,h_i⟩;h_q⊙h_i])) instead of the query-blind scorer. h_q is pooled "
                         "from the STORED per-chunk mining q_ids (T2-1). The A2 target (span_deltas) is "
                         "UNCHANGED — only the scorer ARCHITECTURE sees the query. Ckpt stem 'a1_query'.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--num-chunks", type=int, default=0,
                    help="cap chunks used from the miner JSON (0 = all)")
    ap.add_argument("--out-name", type=str, default=None,
                    help="checkpoint basename; default learned_token_scorer_downstream_s{seed}.pt")
    ap.add_argument("--smoke", action="store_true", help="tiny smoke: <=4 chunks, 2 epochs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--margin", type=float, default=None,
                    help="E0/A8 (RT-6a): contrastive margin s(gold)-s(matched_distractor) >= margin, added to the "
                         "BCE (target=hard_negative). None (default) => BCE-only (the BCE_ONLY_ABLATION arm). "
                         "PIN the value pre-GPU (e0_a8_frozen_meta.json corpus.margin_pinned).")
    ap.add_argument("--margin-weight", type=float, default=1.0,
                    help="E0/A8 (RT-6a): the BCE:margin combination weight (loss = BCE + margin_weight*margin_term). "
                         "PIN pre-GPU (e0_a8_frozen_meta.json loss_RT6a.combination_pinned).")
    ap.add_argument("--openly-supervised", action="store_true",
                    help="DEC20 / RT-3 (E0/A8): mark this an OPENLY-SUPERVISED leg (makes NO label-free claim). "
                         "The §A.4 disjointness gate is computed + stamped DESCRIPTIVELY (Δρ provenance) but is "
                         "NOT the admissibility kill (enforce_headline_admissible is a no-op). Stamps "
                         "_meta.openly_supervised=True + _meta.label_free_claim=False. INVALID for a label-free "
                         "target + REQUIRES --all-seeds (interlock). The label-free kill path is UNCHANGED without it.")
    ap.add_argument("--meta-key", type=str, default=None,
                    help="REV_2026-07-04 M2 (de-E0 provenance): override the stamped _meta.key so a non-E0 "
                         "experiment (e.g. O12 3B de-confound: 2026-07-04_o12-3b-deconfound) is NOT recorded "
                         "as / governed by E0's frozen bars. Also stamps _meta.frozen_meta_role (mechanical "
                         "freeze-gate only) + _meta.w1_claim=False. Default (None) => the E0 key, byte-identical.")
    ap.add_argument("--experiment", type=str, default=None,
                    help="REV_2026-07-04 M2: free-text experiment tag stamped into _meta.experiment when "
                         "--meta-key is set (e.g. O12_3b_deconfound). Provenance only.")
    args = ap.parse_args()
    assert_openly_supervised_ok(args.openly_supervised, args.target, args.all_seeds, smoke=args.smoke)  # DEC20/RT-3 interlock (D2-1/D2-3)
    if args.target == "hard_negative":            # E0/A8: openly-supervised leg -> the dedicated path (label-free flow untouched)
        run_hard_negative(args)
        return

    labels_path = args.labels if os.path.isabs(args.labels) else os.path.join(ROOT, args.labels)
    with open(labels_path) as f:
        mined = json.load(f)
    mined_meta = mined.get("_meta", {})
    per_chunk = mined.get("per_chunk", [])
    if not per_chunk:
        raise SystemExit(f"miner JSON has no per_chunk array: {labels_path}")

    # ── §A.4 fail-closed: the miner MUST have stamped a passing-or-failing gate block (DEC15). ──
    gate_arms = mined_meta.get("generic_headline_arms") or []
    if not gate_arms:
        raise SystemExit("§A.4: miner JSON _meta.generic_headline_arms missing — refusing to train a headline arm")
    assert_disjointness_gate(mined_meta)        # raises if malformed/inconsistent; gate_pass may be False
    gate_arm = gate_arms[0]
    gate_block = mined_meta["disjointness_gate"][gate_arm]
    print(f"[gate] arm={gate_arm} gate_pass={gate_block['gate_pass']} "
          f"max|rho_upper|={max(abs(v) for v in gate_block['spearman_upper_ci'].values()):.3f} "
          f"thr={gate_block['threshold']}")
    if not gate_block["gate_pass"]:
        print("[gate] WARNING: gate FAILED — this arm yields INDETERMINATE downstream (DEC15); "
              "training proceeds (stamp is honest) but it can NEVER support scoped/refuted/earned.")

    # ── R4-1(a) (round-3 panel): a HEADLINE-CLAIMABLE run MUST train ALL THREE seeds in ONE invocation. ──
    # A single-`--seed` invocation CANNOT freeze the median-headline-seed (DEC12) nor run the trained gate
    # on a frozen headline ckpt, so it is NON-headline by construction. A HEADLINE run therefore requires:
    #   miner gate_pass  AND  not --smoke  AND  --all-seeds (all of {42,137,2024} in this process).
    # If a headline run is "requested" (gate passed, not smoke) WITHOUT --all-seeds, we DOWNGRADE to a
    # non-headline run and LOG it — never a deferred-forever stub frozen on one seed.
    seeds = TRAINING_SEEDS if args.all_seeds else (args.seed,)
    mining_pass_stamp = bool(gate_block["gate_pass"])
    is_headline_run = mining_pass_stamp and not args.smoke and args.all_seeds
    if mining_pass_stamp and not args.smoke and not args.all_seeds:
        print("[headline] DOWNGRADE: miner gate passed but this is a single-`--seed` invocation — a "
              "headline-claimable run requires --all-seeds (train 42/137/2024 in ONE process) so the "
              "median-headline seed can be frozen and the trained gate run. Treating as NON-headline.")
    if is_headline_run and tuple(sorted(seeds)) != tuple(sorted(TRAINING_SEEDS)):
        # Defensive: --all-seeds must mean exactly the 3 pre-registered seeds.
        raise SystemExit(
            f"R4-1 FAIL-CLOSED: headline run must train exactly TRAINING_SEEDS={TRAINING_SEEDS}, "
            f"got {tuple(sorted(seeds))}")

    if args.num_chunks:
        per_chunk = per_chunk[:args.num_chunks]
    if args.smoke:
        per_chunk = per_chunk[:4]
        args.epochs = min(args.epochs, 2)

    labels_sha = sha256_file(labels_path)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # The mined per-span score key for this target ('span_deltas' for downstream_delta, 'span_ties' for O16 TIE).
    label_key = {"downstream_delta": "span_deltas", "tie": "span_ties"}[args.target]
    # Build per-token labels ONCE (label construction is seed-independent; only train init/shuffle is seeded).
    chunks, token_labels = build_labels(per_chunk, args.top_p, CHUNK_SIZE, label_key=label_key)
    realized = float(np.mean([np.mean(l) for l in token_labels]))
    print(f"[labels] {len(chunks)} chunks, top-p={args.top_p}, realized positive token-rate={realized:.5f}")

    # pos_weight DERIVED from the realized rate (REV_2026-06-27_02): default = (1-r)/r so the BCE
    # gradient balance matches the realized class balance instead of F21's mis-tuned 50.0. An explicit
    # --pos-weight overrides the derived value (logged as such).
    derived_pos_weight = derive_pos_weight(realized)
    if args.pos_weight is None:
        pos_weight = derived_pos_weight
        pos_weight_source = "derived_from_realized_rate"
        print(f"[pos_weight] DERIVED = (1-r)/r = {pos_weight:.3f}  (r={realized:.5f})")
    else:
        pos_weight = float(args.pos_weight)
        pos_weight_source = "cli_override"
        print(f"[pos_weight] OVERRIDE = {pos_weight:.3f}  (CLI; derived value would have been "
              f"{derived_pos_weight:.3f} at r={realized:.5f})")

    # ── FIX-4 (REV_2026-06-27_02 r2 MAJOR-4): a HEADLINE run MUST use the derived pos_weight. ──
    # A --pos-weight CLI override is debug-only; passing it for a headline run would un-pre-register the
    # BCE recipe (moving goalpost). FAIL CLOSED: a headline run with an override raises. The override is
    # allowed for non-headline/debug runs (failed mining gate or --smoke), where it is logged honestly.
    if is_headline_run and pos_weight_source != "derived_from_realized_rate":
        raise SystemExit(
            "FIX-4 FAIL-CLOSED: --pos-weight override is not allowed for a HEADLINE run (the miner gate "
            "passed and this is not --smoke). pos_weight MUST be derived_from_realized_rate so the BCE "
            "recipe stays pre-registered. Re-run without --pos-weight for the headline arm, or use "
            "--pos-weight only on a non-headline/debug run.")
    if pos_weight_source == "derived_from_realized_rate":
        print("[pos_weight] enforcement: derived_from_realized_rate (headline-admissible).")
    else:
        print(f"[pos_weight] enforcement: cli_override on a NON-headline run (is_headline_run="
              f"{is_headline_run}) — allowed, logged as non-headline.")

    # Features (SDPA, matching F21 clean.pt + eval-time _extract_hidden_states): extract ONCE, reuse per seed.
    print("[features] frozen SDPA final-layer hidden states ...")
    base_sdpa = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
    ).to(device)
    base_sdpa.eval()
    extraction_layer = base_sdpa.config.num_hidden_layers      # final layer (=28), F21 convention
    dataset = _ChunkDataset(chunks, token_labels)
    hidden, labels = extract_all_hidden_states(base_sdpa, dataset, extraction_layer, batch_size=8, device=device)
    # M3b / A1 (T2-1): pool h_q per chunk from the STORED mining q_ids (aligned to `chunks`/`hidden`), at the
    # SAME extraction layer, BEFORE base_sdpa is freed. None for the query-blind path (byte-identical training).
    h_q = None
    if args.query_head:
        q_ids_list = [rec.get("q_ids") for rec in per_chunk[:len(chunks)]]
        if any(q is None for q in q_ids_list):
            raise SystemExit("--query-head requires per-chunk q_ids in the miner JSON (re-mine --target "
                             "downstream_delta, which stores q_ids; a TIE/surprise gate-only JSON lacks them).")
        print(f"[A1] pooling h_q from stored q_ids for {len(q_ids_list)} chunks (extraction_layer={extraction_layer}) ...")
        h_q = extract_query_hidden(base_sdpa, q_ids_list, extraction_layer, device)
    del base_sdpa
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ── R5-2 atomic headline promotion: for a HEADLINE run, write every per-seed checkpoint + result JSON ──
    # to a TEMP (non-headline-marked) path first, run BOTH gates + the R5-1 admissibility validator, and only
    # then atomically PROMOTE the temp artifacts to their final headline paths. On ANY exception the temp
    # artifacts are removed (and the partial-promote, if any, undone is impossible since promote is the LAST
    # step and atomic), so a gate raise leaves NOTHING headline-claimable. A non-headline run writes its final
    # paths directly (it is not headline-claimable, so there is nothing to protect). `.headline_tmp` lives on
    # the same filesystem (under ROOT) so os.replace is atomic at promote time.
    def _final_ckpt(seed):
        # A user --out-name may be a per-seed TEMPLATE containing "{seed}"; substitute it so --all-seeds
        # doesn't collide all seeds on one literal path (the default already embeds the seed). Fail-closed:
        # in --all-seeds mode a non-None out_name MUST be per-seed-unique (contain "{seed}").
        if args.out_name:
            if args.all_seeds and "{seed}" not in args.out_name:
                raise SystemExit(f"--out-name {args.out_name!r} lacks '{{seed}}' but --all-seeds needs a "
                                 f"per-seed path; use a '{{seed}}' template or omit --out-name.")
            name = args.out_name.format(seed=seed)
        else:
            stem = "a1_query" if args.query_head else ("tie" if args.target == "tie" else "downstream")
            name = f"learned_token_scorer_{stem}_s{seed}.pt"
        return os.path.join(ROOT, "checkpoints", name)

    def _final_res(seed):
        stem = "a1_query" if args.query_head else ("tie" if args.target == "tie" else "downstream")
        return os.path.join(ROOT, f"{stem}_selector_train_s{seed}.json")

    # ── R6-2 (round-5 design panel): a headline rerun with --force must NOT be able to leave a STALE final ──
    # headline artifact. The exception cleanup below only removes the `.headline_tmp` temps; an OLD final
    # checkpoint/result from a prior run would SURVIVE if the current trained gate raises, so a stale (no
    # longer gate-validated) final headline artifact would remain on disk. We pick the SIMPLEST robust
    # option (disallow --force when final headline paths exist): for a headline run we FAIL CLOSED here —
    # BEFORE any temp execution — if any final headline path already exists, telling the user to remove
    # them first. This guarantees the attempted run cannot clobber-then-fail and leave a stale final, while
    # the temp->gate->atomic-promote contract still protects against half-written finals. NON-headline runs
    # keep the existing --force behavior (they write final paths directly and are not headline-claimable).
    assert_force_safe_for_headline(
        is_headline_run, args.force,
        [p for s in seeds for p in (_final_ckpt(s), _final_res(s))])

    temp_to_final = []                       # (temp_path, final_path) pairs to atomically promote on success

    val_f1_by_seed = {}                 # for the DEC12 headline-seed rule (REV methods-opus MAJOR-3)
    res_paths = {}                      # seed -> the path WE WRITE THIS RUN (temp for headline, final otherwise)
    ckpt_paths = {}                     # seed -> the checkpoint path WE WRITE THIS RUN (temp for headline)
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        py_random.seed(seed)
        np.random.seed(seed)

        final_save_path = _final_ckpt(seed)
        # Headline runs write to a temp ckpt; the trained gate scores THIS temp ckpt, and it is promoted to
        # final_save_path only after admissibility passes (R5-2). Non-headline writes final directly.
        save_path = (final_save_path + HEADLINE_TMP) if is_headline_run else final_save_path
        ckpt_paths[seed] = save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(final_save_path) and not args.force:
            raise SystemExit(f"checkpoint exists: {final_save_path} — pass --force to overwrite")
        if is_headline_run and os.path.exists(save_path):
            os.remove(save_path)         # stale temp from a prior aborted headline run

        print(f"[train] seed={seed} epochs={args.epochs} pos_weight={pos_weight:.3f} "
              f"{'(A1 query-head)' if args.query_head else '(query-blind)'} ...")
        if args.query_head:
            scorer, best_f1 = train_query_selector(hidden, labels, h_q, hidden.shape[-1],
                                                   num_epochs=args.epochs, lr=1e-3,
                                                   pos_weight=pos_weight, device=device)
        else:
            scorer, best_f1 = train_selector(hidden, labels, hidden.shape[-1],
                                             num_epochs=args.epochs, lr=1e-3,
                                             pos_weight=pos_weight, device=device)
        val_f1_by_seed[seed] = float(best_f1)

        # ── Defense-in-depth: FAST LOCALITY/RECENCY provenance check on the mined Δ (MAJOR-5; r2 MAJOR-3). ──
        # assert_disjointness_gate (above) only validates the BLOCK SHAPE. Here we recompute one Spearman
        # for EACH of the THREE model-forward-free anchors (proximity_to_probe, lexical_overlap_with_y,
        # recency_prior) on a ~200-span sample rebuilt from the mined per-chunk arrays and FAIL CLOSED if
        # any |rho| (point estimate) >= the hard max — catching a planted locality/recency gate block whose
        # stamped gate_pass disagrees with the actual mined Δ. The attention/needle anchors are NOT covered
        # here (they need a backbone forward = gate_trained_selector's job). Done once (seed-independent).
        if seed == seeds[0]:
            recheck = smoke_recheck_gate(per_chunk, n_spans=200, seed=args.seed, label_key=label_key)
            print(f"[gate-recheck] {recheck['spearman_point']}  "
                  f"(n_spans={recheck['n_spans']} from {recheck['n_chunks']} chunks)")

        # Fail-closed checkpoint identity (DEC15 / O11 §3(iv)): never byte-identical to needle clean.pt.
        sd = scorer.state_dict()
        buf = torch.save  # noqa (clarity)
        torch.save(sd, save_path)
        ckpt_sha = sha256_file(save_path)
        clean_sha = sha256_file(CLEAN_CKPT) if os.path.exists(CLEAN_CKPT) else None
        if clean_sha is not None and ckpt_sha == clean_sha:
            os.remove(save_path)
            raise SystemExit("FATAL: downstream checkpoint byte-identical to needle clean.pt — aborting (DEC15).")

        # Result JSON _meta carries the SAME gate block so verify_paper_artifact / assert_disjointness_gate
        # passes on this artifact too (the eval JSON later carries this training-JSON hash + gate_pass).
        # The recorded `checkpoint` is the FINAL path (where the promoted ckpt will live), not the temp path.
        results = {
            "checkpoint": os.path.relpath(final_save_path, ROOT),
            "checkpoint_sha256": ckpt_sha,
            "clean_ckpt_sha256": clean_sha,
            "target": ("tie (surprise_local - surprise_full, W-banded) top-p span BCE" if args.target == "tie"
                       else "downstream_delta (log p(y|span,q) - log p(y|emptyset,q)) top-p span BCE"),
            "labels_json": os.path.relpath(labels_path, ROOT),
            "labels_json_sha256": labels_sha,
            "training_seed": seed,
            "top_p": args.top_p,
            # pos_weight provenance (REV_2026-06-27_02): realized rate -> derived value -> used value.
            "realized_pos_rate": round(realized, 5),
            "derived_pos_weight": round(derived_pos_weight, 4),
            "pos_weight": round(pos_weight, 4),
            "pos_weight_source": pos_weight_source,
            "epochs": args.epochs,
            "num_chunks": len(chunks), "chunk_size": CHUNK_SIZE,
            "positive_token_rate_realized": round(realized, 5),
            "best_val_f1_during_training": round(float(best_f1), 4),
            "extraction_layer": extraction_layer, "hidden_dim": int(hidden.shape[-1]),
            "feature_extraction_backend": "sdpa (matches F21 clean.pt + eval-time _extract_hidden_states)",
            "base_model": BASE_MODEL_ID, "precision": PRECISION,
            "split": "PG19 train (mining) / validation (gate) — eval is test (F17 leak-free)",
            "_meta": {
                # The §A.4 stamp the verifier enforces (copied verbatim from the miner):
                "generic_headline_arms": mined_meta["generic_headline_arms"],
                "disjointness_gate": mined_meta["disjointness_gate"],
                # pos_weight provenance (also in _meta for the verifier path).
                "realized_pos_rate": round(realized, 5),
                "derived_pos_weight": round(derived_pos_weight, 4),
                "pos_weight_used": round(pos_weight, 4),
                "pos_weight_source": pos_weight_source,
                # Defense-in-depth gate re-check on mined Δ (None if not run for this seed).
                "gate_recheck": recheck if seed == seeds[0] else None,
                "training_json_covers": "full",         # the eval-JSON hash must cover this whole JSON
                "cli_args": vars(args),
                "git_commit": os.popen("git -C %s rev-parse --short HEAD 2>/dev/null" % ROOT).read().strip() or "unknown",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        }
        final_res_path = _final_res(seed)
        # Headline runs write the result JSON to a temp path too; promoted to final only after admissibility.
        res_path = (final_res_path + HEADLINE_TMP) if is_headline_run else final_res_path
        if os.path.exists(final_res_path) and not args.force:
            raise SystemExit(f"results JSON exists: {final_res_path} — pass --force to overwrite")
        if is_headline_run and os.path.exists(res_path):
            os.remove(res_path)           # stale temp from a prior aborted headline run
        res_paths[seed] = res_path
        if is_headline_run:
            temp_to_final.append((save_path, final_save_path))
            temp_to_final.append((res_path, final_res_path))
        results["_pending_headline_seed"] = None      # stamped below once all seeds are trained
        with open(res_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  saved {save_path}\n  sha256={ckpt_sha[:16]}  best_val_f1={best_f1:.3f}\n"
              f"  results -> {res_path}  ({time.time() - t0:.0f}s)")

    # ── DEC12 frozen-headline seed rule (REV_2026-06-27_02 methods-opus MAJOR-3). ──
    # The single checkpoint that runs the new-benchmark cells = MEDIAN best-val-F1 seed, ties ->
    # smallest seed. Archive all seeds' val-F1 and stamp _meta.headline_seed. With a single-seed
    # invocation we cannot pick a median across {42,137,2024} — we record the rule + this seed's
    # val-F1 so the cross-seed selection can run once all three result JSONs exist.
    if len(val_f1_by_seed) >= 1:
        from scripts.mine_downstream_labels import build_gate_slice, gate_slice_id
        # R5-2: wrap ALL temp-artifact mutation (headline-seed stamping + the trained gate + admissibility +
        # stamp + promote) in a try/except BaseException so ANY failure (gate raise, missing clean.pt,
        # provenance/slice/content mismatch, model-forward error, KeyboardInterrupt) removes the TEMP
        # (un-promoted, non-headline-claimable) artifacts and re-raises — leaving NOTHING headline-claimable on
        # disk. Promotion to the final headline paths is the LAST step, so a final headline path either does
        # not exist or is fully gate-validated.
        try:
          headline_seed, rule = select_headline_seed(val_f1_by_seed)
          archive = {str(s): round(f, 4) for s, f in sorted(val_f1_by_seed.items())}
          complete = set(val_f1_by_seed) >= set(TRAINING_SEEDS)
          for s, rp in res_paths.items():
            with open(rp) as f:
                payload = json.load(f)
            payload["_meta"]["val_f1_by_seed"] = archive
            payload["_meta"]["headline_seed_rule"] = rule
            # Only assert a definitive headline_seed once ALL three seeds are present; otherwise record
            # the provisional pick + a flag so a partial sweep can't silently freeze a wrong headline.
            payload["_meta"]["headline_seed"] = headline_seed if complete else None
            payload["_meta"]["headline_seed_provisional"] = headline_seed
            payload["_meta"]["headline_seed_complete"] = complete
            payload.pop("_pending_headline_seed", None)
            with open(rp, "w") as f:
                json.dump(payload, f, indent=2)
          if complete:
            print(f"[headline] DEC12 headline_seed = {headline_seed}  ({rule})  val_f1={archive}")
          else:
            print(f"[headline] provisional headline_seed = {headline_seed} (only seeds {sorted(val_f1_by_seed)} "
                  f"trained; need {TRAINING_SEEDS} for a frozen headline). Rule: {rule}")

          # ── FIX-1 (REV_2026-06-27_02 r2 BLOCKER-3): POST-TRAINING §A.4 gate on the FROZEN TRAINED ──
          # selector, BEFORE any headline-admissible artifact is stamped. The mining-Δ gate certifies the
          # LABEL; this certifies the TRAINED selector that drives retention. The arm is headline-admissible
          # ONLY IF mining_gate.gate_pass AND trained_selector_gate.gate_pass (the BOTH-gates conjunction).
          # We run it once, on the FROZEN headline checkpoint (the seed that runs the benchmark cells). A
          # headline run is ALWAYS complete (R4-1(a): --all-seeds is required for is_headline_run), so the
          # headline ckpt is frozen and the gate is never deferred-forever. It reuses the SAME slice the miner
          # gate scored (mine_downstream_labels.build_gate_slice).
          mining_pass = bool(gate_block["gate_pass"])
          trained_gate = None
          headline_admissible = False
          if is_headline_run:
            # R4-1(a) invariant: a headline run trained all 3 seeds, so the cross-seed selection is complete.
            assert complete, "R4-1: headline run must be cross-seed complete (all 3 seeds trained)"
            # Score the TEMP checkpoint the per-seed loop wrote for the headline seed (not yet promoted).
            hl_ckpt = ckpt_paths[headline_seed]
            # ── R4-3 (round-3 panel): read the miner provenance needed to reconstruct the IDENTICAL gate ──
            # slice EXPLICITLY from the mined JSON _meta; FAIL CLOSED (raise) for a headline run if ANY is
            # absent. NO headline_seed / len(per_chunk) / 64 silent-default fallback (those would let a
            # different slice be scored than the miner gate used). The miner now stamps these in _meta.
            _lb = os.path.basename(labels_path)
            miner_seed = int(require_miner_provenance(mined_meta, "miner_seed", _lb))
            gate_n = int(require_miner_provenance(mined_meta, "gate_chunks", _lb))
            gate_span = int(require_miner_provenance(mined_meta, "span_len", _lb))
            gate_split = require_miner_provenance(mined_meta, "gate_split", _lb)
            mined_slice_id = require_miner_provenance(mined_meta, "gate_slice_id", _lb)
            mined_slice_per_chunk = require_miner_provenance(mined_meta, "gate_slice_per_chunk", _lb)
            print(f"[trained-gate] scoring frozen headline ckpt {os.path.basename(hl_ckpt)} on the "
                  f"held-out PG19 {gate_split} slice (same slice the miner gate used; miner_seed={miner_seed}, "
                  f"gate_chunks={gate_n}, span={gate_span}) ...")
            gate_chunks = build_gate_slice(tokenizer, gate_n, CHUNK_SIZE, miner_seed)
            # The single GPU model-forward happens inside gate_trained_selector (-> _score_trained_selector_on_slice).
            # R4-2: pass the miner's per-chunk slice record so the gate ASSERTS its reconstructed
            # (plo,phi)+bounds match the miner's byte-for-byte (and the slice id matches); fail closed on drift.
            trained_gate = gate_trained_selector(hl_ckpt, gate_chunks, tokenizer=tokenizer,
                                                  seed=miner_seed, span_len=gate_span,
                                                  device=device, dtype=dtype,
                                                  miner_slice_per_chunk=mined_slice_per_chunk,
                                                  miner_slice_id=mined_slice_id,
                                                  scorer_query_mode=("query" if args.query_head else None))
            trained_pass = bool(trained_gate["gate_pass"])
            headline_admissible = mining_pass and trained_pass
            print(f"[trained-gate] gate_pass={trained_pass}  "
                  f"max|rho_upper|={max(abs(v) for v in trained_gate['spearman_upper_ci'].values()):.3f}")
            print(f"[trained-gate] BOTH-gates conjunction: mining={mining_pass} AND trained={trained_pass} "
                  f"-> headline_admissible={headline_admissible}")
          else:
            print("[trained-gate] skipped: NON-headline run (mining gate failed, --smoke, or not --all-seeds).")

          # (f)+(g) stamp the trained-selector gate ALONGSIDE the mining-Δ gate, plus the conjunction.
          # R4-4: shape-validate the trained block before stamping so a malformed block never reaches disk.
          if trained_gate is not None:
            assert_trained_gate_block(trained_gate)
          for s, rp in res_paths.items():
            with open(rp) as f:
                payload = json.load(f)
            payload["_meta"]["trained_selector_gate"] = trained_gate          # None unless headline
            payload["_meta"]["mining_gate_pass"] = mining_pass
            payload["_meta"]["trained_gate_pass"] = (bool(trained_gate["gate_pass"])
                                                     if trained_gate is not None else None)
            payload["_meta"]["headline_admissible"] = bool(headline_admissible)
            if args.openly_supervised:   # DEC20/RT-3: only stamped for the openly-supervised leg -> label-free artifacts stay byte-identical
                payload["_meta"]["openly_supervised"] = True
                payload["_meta"]["label_free_claim"] = False
            with open(rp, "w") as f:
                json.dump(payload, f, indent=2)

          # ── R4-1(b) (round-3 panel) FAIL-CLOSED: a headline run that is NOT admissible must RAISE — and ──
          # NO headline-claimable artifact (checkpoint or a results JSON marked headline) may survive. For a
          # headline run the per-seed loop wrote TEMP (non-headline-marked) artifacts; on a non-admissible
          # headline run we remove THOSE temps (the final headline paths were never written) and raise.
          artifact_paths = list(res_paths.values()) + [ckpt_paths[s] for s in res_paths]
          enforce_headline_admissible(is_headline_run, headline_admissible, mining_pass, trained_gate,
                                      artifact_paths=artifact_paths, openly_supervised=args.openly_supervised)

          # ── R5-1: BEFORE promoting, run the headline-admissibility validator on the EXACT _meta we just ──
          # stamped (the same check the verifier runs). For a headline run this RAISES unless the full chain
          # (headline_admissible ∧ mining_gate_pass ∧ trained_gate_pass ∧ shape-valid trained_selector_gate)
          # holds — so the trainer never promotes a headline artifact the verifier would later reject.
          if is_headline_run:
            for s, rp in res_paths.items():
                with open(rp) as f:
                    assert_headline_admissible(json.load(f).get("_meta", {}))

          # ── R5-2: ATOMIC PROMOTION. All gates + R5-1 passed -> atomically rename every temp artifact to its ──
          # final headline path. This is the LAST step: a final headline-claimable path either does not exist
          # (a gate raised earlier, temps removed below) or is the fully-validated artifact. No-op when there
          # are no temps (non-headline run wrote final paths directly).
          if temp_to_final:
            _atomic_promote(temp_to_final)
            print(f"[promote] R5-2: promoted {len(temp_to_final)} temp artifact(s) to their final headline "
                  f"paths after BOTH gates + R5-1 admissibility passed.")
        except BaseException:
          # R5-2 fail-closed: ANY failure leaves NOTHING headline-claimable. Promotion is the last statement
          # in the try, so if we reach here the final paths were not written; remove the temp artifacts and
          # re-raise. (enforce_headline_admissible may already have removed them; _remove_temp_artifacts is
          # idempotent.)
          _remove_temp_artifacts(temp_to_final)
          raise


if __name__ == "__main__":
    main()
