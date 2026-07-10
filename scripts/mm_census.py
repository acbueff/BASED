"""mm_census — M8-P1 AV attention census + the shared D2/D3/M3 G1 head-existence gate (CPU harness).

Implements, on per-(layer, head) decode-attention masses over context tokens
(attn[L][H][T] numpy arrays + token_modality[T] in {"a","v","t"} + optional gold span masks):
  - concentration_census: per-modality top-x% token-mass curves (x in {0.5,1,2,5,10,20,40}),
    per-layer summaries, and the P1 kill-condition evaluator
    ("audio top-5% of tokens < 50% of mass" -> kill=True; threshold marked DRAFT).
  - null_calibrated_token_scores + retrieval_head_fraction: MMRetHead-style null-question
    calibration (subtract the q_null="N/A" pass), per-head retrieval score
    S_h = mass-on-gold(q) - mass-on-gold(q_null), rho_0.5 = fraction of heads carrying 50% of
    total calibrated retrieval mass, and the sorted head list = the G1/D2/M3 consumable.
  - wrong_query_control: mass-on-gold delta between matched and wrong query + the
    query-conditioning verdict (delta ~ 0 -> content-salience artifact; the F36/O13 trap).
  - sink_analysis: persistent-high-attention AND low-value-norm token flags (the visual-sink
    pattern, ICLR'25 2503.03321), per-modality sink counts, calibrated(value-norm-weighted)-vs-raw
    top-token comparison. No audio-sink analysis exists in the literature — this is part of P1.
  - g1_head_existence_gate: gold-span ranking AUC (mm_common.auc_mann_whitney) for top heads +
    wrong-query AUC, against the pre-registered DRAFT bar:
    PASS iff AUC_gold >= 0.75 AND AUC_wrongq <= 0.55.
  - extract_attn_qwen_omni: GPU-gated extraction skeleton (Qwen2.5-Omni Thinker, eager two-pass).

Source docs:
  cache doc  research/cache_then_search_multimodal_longcontext_2026-07-10.md §2.4 (evidence base;
             sinks caveat; null-question calibration) + §4.6-P1 (census probe + kill condition);
  deep doc   research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md §3-D2.5 +
             §3-D3.5 (the shared G1 gate + wrong-query bar);
  M-doc      research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md §2.3.3
             (M3 shares the G1 gate).
ACTION_QUEUE: AQ-8 (M8-P1 AV attention census) + AQ-3 (MM-D2D3-G1 shared head-existence gate).

STATUS:
  COMPLETE            — concentration_census, null_calibrated_token_scores,
                        retrieval_head_fraction, wrong_query_control, sink_analysis,
                        g1_head_existence_gate, synthetic generators (CPU, selftested).
  SKELETON-GPU-GATED  — extract_attn_qwen_omni (dispatch steps in its docstring; raises
                        NotImplementedError; transformers imported lazily inside, never at top).
  TODO-AT-DISPATCH    — AudioMarathon span loading, AV-NIAH needle construction, per-token
                        value-norm capture, modality map from the TMRoPE interleave layout.

Selftest (CPU, deterministic):
  cd /home/andbu/Documents/autoresearch/BASED/scripts && \
  /home/andbu/miniconda3/envs/ml/bin/python mm_census.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mm_common import auc_mann_whitney, get_rng, run_selftests

# --------------------------------------------------------------- DRAFT thresholds (pre-registered
# sketches; freeze per protocol — git + chmod 444 + sha256 — before any GPU run).
TOP_PCTS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)  # top-x% grid, cache doc §4.6-P1(i)
KILL_TOP_PCT_DRAFT = 5.0        # P1 kill: audio top-5% of tokens ...
KILL_MASS_FRAC_DRAFT = 0.50     # ... carrying < 50% of mass -> near-uniform -> kill  [DRAFT]
G1_AUC_GOLD_MIN_DRAFT = 0.75    # deep doc §3-D2.5: gold-span ranking AUC >= 0.75      [DRAFT]
G1_AUC_WRONGQ_MAX_DRAFT = 0.55  # deep doc §3-D2.5: wrong-query AUC <= 0.55            [DRAFT]
ARTIFACT_DELTA_DRAFT = 0.05     # wrong-query mass-on-gold delta below this -> artifact [DRAFT]
ARTIFACT_REL_DRAFT = 0.25       # ... or delta < 25% of matched-query mass -> artifact  [DRAFT]
SINK_MASS_MULT_DRAFT = 5.0      # sink candidate: per-(l,h) mass > 5x uniform           [DRAFT]
SINK_PERSIST_FRAC_DRAFT = 0.8   # ... in >= 80% of (layer, head) pairs                  [DRAFT]
SINK_LOW_VNORM_FRAC_DRAFT = 0.25  # AND value norm < 25% of the median value norm       [DRAFT]

MODALITIES = ("a", "v", "t")  # audio / video / text token codes


# --------------------------------------------------------------------------- concentration census
def _top_pct_mass(mass: np.ndarray, pct: float) -> float:
    """Fraction of (renormalized) mass carried by the top pct% of this token slice."""
    m = np.asarray(mass, dtype=np.float64)
    tot = float(m.sum())
    if m.size == 0 or tot <= 0:
        return float("nan")
    k = max(1, int(math.ceil(pct / 100.0 * m.size)))
    return float(np.sort(m)[::-1][:k].sum() / tot)


def concentration_census(
    attn: np.ndarray,
    token_modality: Sequence[str],
    top_pcts: Sequence[float] = TOP_PCTS,
    kill_pct: float = KILL_TOP_PCT_DRAFT,
    kill_mass_frac: float = KILL_MASS_FRAC_DRAFT,
    kill_modality: str = "a",
) -> Dict:
    """Per-modality top-x% token-mass curves + per-layer summaries + the P1 kill evaluator.

    attn: [L, H, T] decode-attention mass over context tokens (each (l,h) row a distribution).
    Curves are computed on within-modality renormalized mass (mean over layers and heads), i.e.
    "top-x% of *audio* tokens carry y% of the *audio* mass" — cache doc §4.6-P1(i).
    Kill (DRAFT): kill_modality's aggregate top-`kill_pct`% mass < kill_mass_frac. NOTE: the full
    P1 kill also requires near-uniformity to persist under query conditioning — combine with
    wrong_query_control before declaring the kill.
    """
    a = np.asarray(attn, dtype=np.float64)
    assert a.ndim == 3, "attn must be [L, H, T]"
    L, _, T = a.shape
    mods = np.asarray(token_modality)
    assert mods.shape == (T,), "token_modality must be length T"
    agg = a.mean(axis=(0, 1))  # [T]
    per_modality: Dict[str, Dict] = {}
    for m in sorted(set(mods.tolist())):
        mask = mods == m
        per_modality[m] = {
            "n_tokens": int(mask.sum()),
            "top_pct_mass": {float(p): _top_pct_mass(agg[mask], p) for p in top_pcts},
            f"per_layer_top{kill_pct:g}pct": [
                _top_pct_mass(a[layer].mean(axis=0)[mask], kill_pct) for layer in range(L)
            ],
        }
    kill_val = per_modality.get(kill_modality, {}).get("top_pct_mass", {}).get(float(kill_pct))
    kill = bool(kill_val is not None and np.isfinite(kill_val) and kill_val < kill_mass_frac)
    return {
        "per_modality": per_modality,
        "kill": kill,
        "kill_modality": kill_modality,
        "kill_value_top_pct_mass": None if kill_val is None else float(kill_val),
        "kill_rule_DRAFT": (
            f"{kill_modality} top-{kill_pct:g}% of tokens < {kill_mass_frac:.0%} of mass "
            "(aggregate over layers/heads; DRAFT threshold, freeze before GPU run)"
        ),
        "note": "P1 full kill additionally requires persistence under query conditioning "
        "(pair with wrong_query_control).",
    }


# ------------------------------------------------------------------- null-question calibration
def null_calibrated_token_scores(attn_q: np.ndarray, attn_null: np.ndarray) -> np.ndarray:
    """Per-token calibrated mass: mean over leading dims of clip(attn_q - attn_null, 0).

    MMRetHead-style null-question calibration (cache doc §2.4): mass that persists under the
    null question q_null="N/A" is content/sink salience, not query-driven retrieval — subtract it.
    Accepts [T] or [..., T]; leading dims (heads / layers) are averaged after the subtraction.
    """
    q = np.asarray(attn_q, dtype=np.float64)
    n = np.asarray(attn_null, dtype=np.float64)
    assert q.shape == n.shape, "matched and null attention must share a shape"
    d = np.clip(q - n, 0.0, None)
    if d.ndim > 1:
        d = d.reshape(-1, d.shape[-1]).mean(axis=0)
    return d


def retrieval_head_fraction(
    attn_per_head: np.ndarray,
    gold_mask: np.ndarray,
    null_attn_per_head: np.ndarray,
) -> Dict:
    """Calibrated per-head retrieval scores, rho_0.5, and the sorted head list (G1/D2/M3 consumable).

    attn_per_head / null_attn_per_head: [n_heads, T] decode-attention distributions per head under
    the matched question and the null question q_null="N/A". gold_mask: bool [T].
    S_h = mass-on-gold(q) - mass-on-gold(q_null)  (MMRetHead null-question calibration, cache §2.4).
    rho_0.5 = (smallest k with top-k calibrated mass >= 50% of total) / n_heads, computed on
    S_h clipped at 0 (negative calibrated mass is anti-retrieval, not retrieval mass).
    Returns dict with keys: scores [n_heads], scores_clipped, sorted_heads (list[int], descending
    calibrated score — THE consumable format for query_keep/D2, D3 and M3), rho_half, n_heads_half.
    """
    a = np.asarray(attn_per_head, dtype=np.float64)
    n = np.asarray(null_attn_per_head, dtype=np.float64)
    g = np.asarray(gold_mask, dtype=bool)
    assert a.ndim == 2 and a.shape == n.shape and g.shape == (a.shape[1],)
    s = a[:, g].sum(axis=1) - n[:, g].sum(axis=1)  # [n_heads]
    s_pos = np.clip(s, 0.0, None)
    order = np.argsort(-s, kind="stable")
    total = float(s_pos.sum())
    if total > 0:
        cum = np.cumsum(s_pos[order])
        k = int(np.searchsorted(cum, 0.5 * total) + 1)
    else:
        k = 0
    return {
        "scores": s,
        "scores_clipped": s_pos,
        "sorted_heads": [int(h) for h in order],
        "rho_half": (k / a.shape[0]) if k else float("nan"),
        "n_heads_half": k,
        "n_heads": int(a.shape[0]),
        "total_calibrated_mass": total,
    }


# --------------------------------------------------------------------------- wrong-query control
def wrong_query_control(
    attn_q: np.ndarray,
    attn_qwrong: np.ndarray,
    gold_mask: np.ndarray,
    delta_min: float = ARTIFACT_DELTA_DRAFT,
    rel_min: float = ARTIFACT_REL_DRAFT,
) -> Dict:
    """Mass-on-gold delta between matched and wrong query + the query-conditioning verdict.

    delta = mass_on_gold(q_matched) - mass_on_gold(q_wrong). If delta ~ 0 the apparent retrieval
    signal is a CONTENT-SALIENCE ARTIFACT, not query conditioning — exactly the trap caught twice
    in the text program: F36 (the M5 Step-0 "query-aware" re-entry was content-driven and
    query-invariant: actual-wrong = +0.000) and O13 (the qattn selector proved genuinely
    query-dependent only because the wrong-query control KILLED the gain, +0.45/+0.47).
    The control is non-negotiable for any census positive (M-doc §2.3.3 failure mode (b)).
    Verdict (DRAFT): QUERY_CONDITIONED iff delta >= delta_min AND delta >= rel_min * mass(q).
    Accepts [T] or [..., T] attention (leading dims averaged).
    """

    def _flat(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x.reshape(-1, x.shape[-1]).mean(axis=0) if x.ndim > 1 else x

    q, w = _flat(attn_q), _flat(attn_qwrong)
    g = np.asarray(gold_mask, dtype=bool)
    assert q.shape == w.shape and g.shape == q.shape
    mass_q, mass_w = float(q[g].sum()), float(w[g].sum())
    delta = mass_q - mass_w
    rel = delta / mass_q if mass_q > 0 else float("nan")
    conditioned = delta >= delta_min and np.isfinite(rel) and rel >= rel_min
    return {
        "mass_gold_q": mass_q,
        "mass_gold_qwrong": mass_w,
        "delta": delta,
        "delta_rel": rel,
        "verdict": "QUERY_CONDITIONED" if conditioned else "CONTENT_SALIENCE_ARTIFACT",
        "thresholds_DRAFT": {"delta_min": delta_min, "rel_min": rel_min},
    }


# --------------------------------------------------------------------------------- sink analysis
def sink_analysis(
    attn: np.ndarray,
    value_norms: np.ndarray,
    token_modality: Optional[Sequence[str]] = None,
    mass_mult: float = SINK_MASS_MULT_DRAFT,
    persist_frac: float = SINK_PERSIST_FRAC_DRAFT,
    low_vnorm_frac: float = SINK_LOW_VNORM_FRAC_DRAFT,
    top_pct: float = 5.0,
) -> Dict:
    """Flag sink tokens: persistent high attention AND low value-norm-weighted contribution.

    The visual-sink pattern (cache doc §2.4 caveat 1, ICLR'25 2503.03321): sink tokens draw
    persistently high attention across (layer, head) pairs yet contribute little (massive
    activations in fixed dims, small value norms) — raw attention top-k wastes budget on them.
    Flag: per-(l,h) mass > mass_mult/T in >= persist_frac of (l,h) pairs AND
    value_norm < low_vnorm_frac * median(value_norm).  All thresholds DRAFT.
    Also reports the calibrated-vs-raw comparison: raw score = mean attention mass; calibrated
    score = mass * value_norm (value-norm weighting) — how many flagged sinks sit in each top-5%.
    (Null-question subtraction is the other calibration; see null_calibrated_token_scores.)
    """
    a = np.asarray(attn, dtype=np.float64)
    assert a.ndim == 3
    L, H, T = a.shape
    v = np.asarray(value_norms, dtype=np.float64)
    assert v.shape == (T,)
    persist = (a > mass_mult / T).reshape(L * H, T).mean(axis=0)  # [T]
    low_v = v < low_vnorm_frac * float(np.median(v))
    sink = (persist >= persist_frac) & low_v
    raw = a.mean(axis=(0, 1))
    calibrated = raw * v
    k = max(1, int(round(top_pct / 100.0 * T)))
    raw_top = set(np.argsort(-raw, kind="stable")[:k].tolist())
    cal_top = set(np.argsort(-calibrated, kind="stable")[:k].tolist())
    sink_ids = [int(i) for i in np.flatnonzero(sink)]
    per_mod: Dict[str, int] = {}
    if token_modality is not None:
        mods = np.asarray(token_modality)
        assert mods.shape == (T,)
        per_mod = {m: int(sink[mods == m].sum()) for m in sorted(set(mods.tolist()))}
    return {
        "sink_token_ids": sink_ids,
        "n_sinks": len(sink_ids),
        "per_modality_sink_counts": per_mod,
        "persist_frac_per_token": persist,
        "raw_top_sink_count": len(raw_top & set(sink_ids)),
        "calibrated_top_sink_count": len(cal_top & set(sink_ids)),
        "top_pct": top_pct,
        "thresholds_DRAFT": {
            "mass_mult": mass_mult, "persist_frac": persist_frac, "low_vnorm_frac": low_vnorm_frac
        },
    }


# -------------------------------------------------------------------------- G1 head-existence gate
def g1_head_existence_gate(
    span_scores_per_head: Sequence[np.ndarray],
    gold_span_masks: Sequence[np.ndarray],
    wrongq_span_scores_per_head: Sequence[np.ndarray],
    top_head_ids: Sequence[int],
    auc_gold_min: float = G1_AUC_GOLD_MIN_DRAFT,
    auc_wrongq_max: float = G1_AUC_WRONGQ_MAX_DRAFT,
) -> Dict:
    """The shared D2/D3/M3 G1 gate: do query-conditioned heads rank gold spans above chance?

    Per labelled item i: span_scores_per_head[i] is [n_heads, n_spans] (matched question),
    wrongq_span_scores_per_head[i] the same under a wrong/shuffled question,
    gold_span_masks[i] bool [n_spans]. Head scores are averaged over top_head_ids (the
    retrieval_head_fraction 'sorted_heads' prefix), then per-item gold-vs-rest AUC
    (mm_common.auc_mann_whitney) is averaged over items.
    Pre-registered DRAFT bar (deep doc §3-D2.5): PASS iff AUC_gold >= 0.75 AND AUC_wrongq <= 0.55.
    Both legs bind: high wrong-query AUC means the ranking is query-invariant content salience
    (the F36/O13 artifact) and fails the gate even with a high gold AUC.
    """
    heads = [int(h) for h in top_head_ids]
    assert heads, "top_head_ids must be non-empty"
    aucs_g: List[float] = []
    aucs_w: List[float] = []
    skipped = 0
    for s, gm, sw in zip(span_scores_per_head, gold_span_masks, wrongq_span_scores_per_head):
        s_a = np.asarray(s, dtype=np.float64)
        sw_a = np.asarray(sw, dtype=np.float64)
        g = np.asarray(gm, dtype=bool)
        assert s_a.ndim == 2 and sw_a.shape == s_a.shape and g.shape == (s_a.shape[1],)
        if g.sum() == 0 or (~g).sum() == 0:
            skipped += 1  # nervaluate-lesson: never score an item with an empty side
            continue
        sc, scw = s_a[heads].mean(axis=0), sw_a[heads].mean(axis=0)
        aucs_g.append(auc_mann_whitney(sc[g], sc[~g]))
        aucs_w.append(auc_mann_whitney(scw[g], scw[~g]))
    auc_gold = float(np.mean(aucs_g)) if aucs_g else float("nan")
    auc_wrongq = float(np.mean(aucs_w)) if aucs_w else float("nan")
    fail: List[str] = []
    if not (np.isfinite(auc_gold) and auc_gold >= auc_gold_min):
        fail.append(f"auc_gold {auc_gold:.3f} < {auc_gold_min}")
    if not (np.isfinite(auc_wrongq) and auc_wrongq <= auc_wrongq_max):
        fail.append(f"auc_wrongq {auc_wrongq:.3f} > {auc_wrongq_max}")
    return {
        "auc_gold": auc_gold,
        "auc_wrongq": auc_wrongq,
        "pass": not fail,
        "fail_reasons": fail,
        "bar_DRAFT": {"auc_gold_min": auc_gold_min, "auc_wrongq_max": auc_wrongq_max},
        "n_items": len(aucs_g),
        "n_items_skipped": skipped,
        "top_head_ids": heads,
    }


# ------------------------------------------------------------------------- synthetic generators
def synth_attn_stream(
    n_layers: int,
    n_heads: int,
    mod_sizes: Dict[str, int],
    mod_mass: Dict[str, float],
    concentrated: Dict[str, bool],
    seed: int = 0,
    hot_pct: float = 1.0,
    hot_mass_frac: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Synthetic decode-attention [L,H,T] + token_modality + per-modality hot-token masks.

    Per modality m: allocate mod_mass[m] of every (l,h) distribution; if concentrated[m], the top
    hot_pct% of that modality's tokens share hot_mass_frac of the modality mass (rest uniform),
    else the modality mass is uniform. Small seeded jitter breaks ties.
    """
    rng = get_rng(seed)
    order = sorted(mod_sizes)
    T = sum(mod_sizes[m] for m in order)
    mods = np.concatenate([np.full(mod_sizes[m], m) for m in order])
    a = np.zeros((n_layers, n_heads, T), dtype=np.float64)
    hot_masks: Dict[str, np.ndarray] = {}
    start = 0
    for m in order:
        n = mod_sizes[m]
        idx = np.arange(start, start + n)
        hot = np.zeros(T, dtype=bool)
        if concentrated[m]:
            n_hot = max(1, int(math.ceil(hot_pct / 100.0 * n)))
            hot_idx = idx[rng.choice(n, size=n_hot, replace=False)]
            hot[hot_idx] = True
            a[:, :, hot_idx] += mod_mass[m] * hot_mass_frac / n_hot
            cold = np.setdiff1d(idx, hot_idx)
            a[:, :, cold] += mod_mass[m] * (1 - hot_mass_frac) / max(len(cold), 1)
        else:
            a[:, :, idx] += mod_mass[m] / n
        hot_masks[m] = hot
        start += n
    a *= 1.0 + 0.01 * rng.random(a.shape)  # tie-breaking jitter
    a /= a.sum(axis=2, keepdims=True)
    return a, mods, hot_masks


# ----------------------------------------------------------------- GPU-gated extraction skeleton
def extract_attn_qwen_omni(
    item: Dict,
    model_id: str = "Qwen/Qwen2.5-Omni-3B",
    device: str = "cuda",
    null_question: str = "N/A",
    n_decode_steps: int = 1,
) -> Dict:
    """SKELETON-GPU-GATED — real decode-attention extraction for the census. NOT runnable here.

    House GPU gate applies: a GPU experiment is LIVE on this machine; dispatch only after human
    sign-off, and freeze the DRAFT thresholds above first (git + chmod 444 + sha256).

    Dispatch steps (AQ-8 / cache doc §4.6-P1):
      1. Lazy-import transformers INSIDE this function (never at module top). Load the Thinker
         ONLY — Qwen2_5OmniThinkerForConditionalGeneration; the Talker is never loaded.
      2. EAGER TWO-PASS REQUIRED (the O13 trap): with transformers sdpa/flash attention,
         output_attentions returns None (tf 5.5.4 sdpa -> None attentions). Pass 1: generate the
         answer with the fast kernel (sdpa) and record the decode positions. Pass 2: a single
         eager forward (attn_implementation="eager", output_attentions=True) over
         context+question+generated tokens; slice the decode-step rows -> attn[L][H][T] over
         context tokens (mean over the first n_decode_steps answer tokens); store CPU float16.
      3. Three question passes per item: matched q, null q_null="N/A" (MMRetHead calibration),
         and wrong-q (a question shuffled from another item). Context tokens are bit-identical
         across passes (causal prefix), so masses are directly comparable.
      4. Token metadata: modality per position from the Omni interleave layout (TMRoPE 2-second
         chunks, vision-first then audio per chunk; 25 temporal ids/s — cache doc §2.5); gold
         span masks from AudioMarathon span annotations and AV-NIAH needle positions;
         value norms ||v_t|| captured per token from the V projections for sink_analysis.
      5. Feed the arrays to concentration_census / retrieval_head_fraction / wrong_query_control
         / sink_analysis / g1_head_existence_gate; the census is reportable regardless of outcome.
    """
    raise NotImplementedError(
        "GPU-gated skeleton (AQ-8/P1 + AQ-3/G1). Requires human GPU sign-off; see docstring for "
        "the dispatch steps (Thinker-only load, eager two-pass attention capture, null-question "
        "and wrong-query passes, AudioMarathon spans + AV-NIAH targets)."
    )


# --------------------------------------------------------------------------------------- selftests
def _t_census_concentrated_vs_flat() -> None:
    sizes = {"a": 1000, "t": 400, "v": 600}
    mass = {"a": 0.5, "v": 0.3, "t": 0.2}
    # concentrated audio: top-1% of audio tokens ~ 90% of audio mass
    a, mods, _ = synth_attn_stream(4, 8, sizes, mass, {"a": True, "v": True, "t": False}, seed=0)
    r = concentration_census(a, mods)
    assert r["per_modality"]["a"]["top_pct_mass"][1.0] >= 0.85, r["per_modality"]["a"]
    assert r["kill"] is False
    # near-uniform audio (video still concentrated): kill fires on audio only
    a2, mods2, _ = synth_attn_stream(4, 8, sizes, mass, {"a": False, "v": True, "t": False}, seed=1)
    r2 = concentration_census(a2, mods2)
    assert r2["per_modality"]["a"]["top_pct_mass"][5.0] < 0.10
    assert r2["kill"] is True
    assert len(r2["per_modality"]["a"]["per_layer_top5pct"]) == 4


def _t_calibration_removes_sinks() -> None:
    rng = get_rng(2)
    T, n_heads = 200, 4
    sink_t, gold_t = 7, 50
    base = 1.0 + 0.01 * rng.random((n_heads, T))

    def _dist(hot: Dict[int, float]) -> np.ndarray:
        d = base.copy()
        for t, m in hot.items():
            d[:, t] = 0.0
        d *= (1.0 - sum(hot.values())) / d.sum(axis=1, keepdims=True)
        for t, m in hot.items():
            d[:, t] = m
        return d

    attn_q = _dist({sink_t: 0.30, gold_t: 0.25})
    attn_null = _dist({sink_t: 0.30, gold_t: 0.02})
    cal = null_calibrated_token_scores(attn_q, attn_null)
    raw = attn_q.mean(axis=0)
    assert raw[sink_t] > raw[gold_t]  # raw scoring ranks the sink above the gold token
    assert cal[gold_t] >= 5.0 * max(cal[sink_t], 1e-9), (cal[gold_t], cal[sink_t])
    assert cal[sink_t] < 0.02  # sink is ~0 after calibration


def _t_rho_half() -> None:
    rng = get_rng(3)
    n_heads, T = 32, 400
    gold = np.zeros(T, dtype=bool)
    gold[:20] = True
    attn = np.full((n_heads, T), (1.0 / T))
    null = np.full((n_heads, T), (1.0 / T))
    # heads 0-2: calibrated gold mass 0.2 each (0.6 total); other 29 heads: 0.4/29 each
    for h in range(n_heads):
        s_target = 0.2 if h < 3 else 0.4 / 29
        attn[h, :20] += s_target / 20
        attn[h] /= attn[h].sum()
        null[h] /= null[h].sum()
    # renormalization shaves a hair off the planted mass; scores stay ordered as designed
    r = retrieval_head_fraction(attn + 1e-6 * rng.random((n_heads, T)), gold, null)
    assert set(r["sorted_heads"][:3]) == {0, 1, 2}
    assert abs(r["n_heads_half"] - 3) <= 1, r["n_heads_half"]
    assert abs(r["rho_half"] - 3 / 32) <= 1 / 32, r["rho_half"]


def _t_wrong_query() -> None:
    rng = get_rng(4)
    T = 300
    gold = np.zeros(T, dtype=bool)
    gold[100:130] = True

    def _dist(gold_mass: float) -> np.ndarray:
        d = 0.9 + 0.2 * rng.random(T)
        d[gold] = 0.0
        d *= (1.0 - gold_mass) / d.sum()
        d[gold] = gold_mass / gold.sum()
        return d

    r = wrong_query_control(_dist(0.60), _dist(0.08), gold)
    assert r["verdict"] == "QUERY_CONDITIONED" and r["delta"] > 0.4, r
    same = _dist(0.55)
    r2 = wrong_query_control(same, same * (1.0 + 1e-4 * rng.random(T)), gold)
    assert abs(r2["delta"]) < 0.01 and r2["verdict"] == "CONTENT_SALIENCE_ARTIFACT", r2


def _t_g1_gate() -> None:
    rng = get_rng(5)
    n_items, n_heads, n_spans, n_gold = 20, 16, 20, 3
    top = [0, 1, 2]
    scores, wrong, golds = [], [], []
    for _ in range(n_items):
        g = np.zeros(n_spans, dtype=bool)
        g[rng.choice(n_spans, size=n_gold, replace=False)] = True
        s = rng.normal(0.0, 0.3, size=(n_heads, n_spans))
        s[top] += np.where(g, 2.0, 0.0)  # retrieval heads: gold high under matched q
        w = rng.normal(0.0, 0.3, size=(n_heads, n_spans))  # flat under wrong q
        scores.append(s), wrong.append(w), golds.append(g)
    r = g1_head_existence_gate(scores, golds, wrong, top)
    assert r["pass"] and r["auc_gold"] >= 0.95 and r["auc_wrongq"] <= 0.55, r
    # direction 1: permuted gold labels -> gold AUC collapses -> FAIL
    perm_golds = [g[rng.permutation(n_spans)] for g in golds]
    r_perm = g1_head_existence_gate(scores, perm_golds, wrong, top)
    assert not r_perm["pass"] and r_perm["auc_gold"] < 0.75, r_perm
    # direction 2: 'wrong-query' scores that still rank gold high (query-invariant salience) -> FAIL
    r_inv = g1_head_existence_gate(scores, golds, scores, top)
    assert not r_inv["pass"] and r_inv["auc_wrongq"] > 0.55, r_inv


def _t_sink_detect() -> None:
    rng = get_rng(6)
    L, H, T = 4, 8, 200
    mods = np.array(["a"] * 100 + ["v"] * 100)
    sinks, evid = [3, 150], [120, 121, 122]
    a = 1.0 + 0.05 * rng.random((L, H, T))
    for t in sinks + evid:
        a[:, :, t] = 30.0  # persistent high attention for both sinks and evidence
    a /= a.sum(axis=2, keepdims=True)
    v = np.ones(T)
    v[sinks] = 0.02  # sinks contribute nothing; evidence has normal value norms
    r = sink_analysis(a, v, token_modality=mods)
    assert set(r["sink_token_ids"]) == set(sinks), r["sink_token_ids"]
    assert not set(evid) & set(r["sink_token_ids"])
    assert r["per_modality_sink_counts"] == {"a": 1, "v": 1}
    # value-norm calibration demotes sinks out of the top-5% list
    assert r["raw_top_sink_count"] == len(sinks) and r["calibrated_top_sink_count"] == 0, r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftests(
            [
                ("n1_census_concentrated_vs_flat", _t_census_concentrated_vs_flat),
                ("n2_calibration_removes_sinks", _t_calibration_removes_sinks),
                ("n3_rho_half", _t_rho_half),
                ("n4_wrong_query", _t_wrong_query),
                ("n5_g1_gate", _t_g1_gate),
                ("n6_sink_detect", _t_sink_detect),
            ],
            "mm_census",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
