"""countledger_sft_eval — MM-D1-SFT CP-A/CP-B within-span read on the pinned 505 (CPU-first build).

Evaluates a trained Qwen2.5-VL-7B LoRA (base + adapters) at the FROZEN MF-6 config (12f_qwen,
PROMPT_STANDARD_COUNT verbatim, GREEDY do_sample=False) through the EXISTING decode path
(countledger_probe_gpu.make_extractor -> _records_from_text -> LEDGER-V), and rules the
PRE-REGISTERED CP-A first-LoRA kill.

CP-A (FROZEN 2026-07-11, HUMAN DECISION in agent_logs/MM-D1-SFT.md; thresholds are IMMUTABLE and
mirror research/countledger_sft_meta.json). CONTINUE iff ALL:
  (a) greedy within-span recall @ P>=0.90 >= 0.51   — recall AND the precision floor, where precision
      is the DECOY-INCLUDED pool (Fable's measured blocker: the within-span protocol shows only gold
      windows, so a gold-only precision is trivially high; zero-count decoys make it meaningful);
  (b) EC-Bench count Q (within-span question-level exact) >= 0.25;
  (c) LIFT held: paired wrong-input null within-span recall < 0.15.
Else KILL D1 (a complete, citable trained-negative). CP-A validity guards ON TOP:
  * CONTROL COVERAGE: the decoy AND null arms must be NON-EMPTY, else INVALID_INSTRUMENT (an empty
    control arm auto-passes its leg — Sol; a missing control is not a pass);
  * decoy false-emission >= 0.10 -> KILL (decoy red-flag / ambiguous-kill).
The SFT-MF-1b blind-floor control is a DIAGNOSTIC at CP-A (the blind recall 0.613 sits ABOVE the CP-A
recall gate 0.51, so a legitimate 0.51-0.61 CP-A pass need not beat it) and BINDS at CP-B bar-(i)
certification (recall >= 0.70 does beat 0.613) — see cpb_bari_verdict.

The paired wrong-input null reuses the FROZEN CP-0 assignment (research/cp0_null_assignment.json;
density-matched, whole-question-set label-excluded C2) run GREEDY with the trained model.

Peek budget (MF-4): the 505 is KILL-ONLY until CP-B; CP-A reads EXACTLY ONE pre-registered checkpoint
(the DEV-selected final adapter); a 2nd read is logged as adaptive exposure and does NOT earn a fresh
CONTINUE ('either passes' would be selection on the 505 — Sol). ALL selection (checkpoint, beta, data
mix) is DEV-only. This module NEVER selects on the 505.

STATUS:
  COMPLETE (CPU)     — cpa_metrics pooling (decoy-included precision), blind-floor control, decoy
                       red-flag, LIFT, the ordered cpa_verdict predicate, machine-exact decoy-window
                       construction from the pinned rows; selftests e1-e8.
  GPU-DISPATCH-GATED — run_within_span_505 / run_null_greedy / run_decoys / run_frozen_control (load
                       base+adapters, greedy extract via countledger_probe_gpu; reuse run_cell + the
                       frozen null assignment). Lazy imports; CPU --selftest touches no torch/model/505.

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python countledger_sft_eval.py --selftest
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC
import ledger_v as L
import countledger_sft as CS
from loong_common import norm_title as _norm

# ─────────────────────────── FROZEN CP-A thresholds (mirror the mini-config; IMMUTABLE) ──────────
T_CPA_RECALL = 0.51            # (a) within-span recall floor (closes >=1/3 of the frozen 0.42->0.70 gap)
T_CPA_PRECISION = 0.90         # (a) decoy-included within-span precision floor (bar-(i) precision)
T_CPA_Q = 0.25                 # (b) within-span count question-level exact floor
T_CPA_NULL_RECALL_MAX = 0.15   # (c) LIFT held: null within-span recall must stay BELOW this
T_DECOY_REDFLAG = 0.10         # SFT-MF-1a: decoy false-emission at/above this -> ambiguous-kill
COVERAGE_MIN = 0.80            # a control arm whose spans mostly failed to DECODE is not a valid control

# CP-A' (v2 hard-negative follow-up) FROZEN thresholds — Fable-ratified (design note mm_d1_sft_v2 §3).
# Passed to cpa_verdict via run_cpa's thresholds param; the frozen v1 T_CPA_* constants are NOT edited.
CPA_PRIME_THRESHOLDS = {"recall": 0.58, "precision": 0.90, "q": 0.40,
                        "null_recall_max": 0.15, "decoy_redflag": 0.15}

CONTINUE = "CONTINUE_TO_CPB"
KILL = "KILL_D1"
INVALID = "INVALID_INSTRUMENT"


# ─────────────────────────────────── CP-A metrics (CPU-real) ─────────────────────────────────────
def cpa_metrics(gold_preds: Sequence[Sequence[dict]], gold_n: Sequence[int],
                decoy_preds: Sequence[Sequence[dict]],
                null_preds: Sequence[Sequence[dict]], null_gold_n: Sequence[int],
                null_decode_frac: float = 1.0, decoy_decode_frac: float = 1.0) -> Dict[str, float]:
    """Pool the trained arm's extracted record lists into the CP-A legs.

    gold_preds/gold_n : per gold-span (the pinned-505 within-span read) — recall, q-level, ext/gold.
    decoy_preds       : per zero-count decoy window (gold_n == 0) — pooled with gold for PRECISION.
    null_preds/null_gold_n : per wrong-input null span, scored vs the ORIGINAL gold N — LIFT recall.
    *_decode_frac : fraction of that control arm's spans that actually DECODED (a non-empty-by-count
    but all-empty-by-decode control auto-passes its leg vacuously — pre-GPU review MAJOR).
    """
    gold = CS.within_span_pooled(gold_preds, gold_n)                       # gold-only recall/q/ext-gold
    pooled = CS.within_span_pooled(list(gold_preds) + list(decoy_preds),
                                   list(gold_n) + [0] * len(decoy_preds))  # DECOY-INCLUDED precision
    decoy_false = float(np.mean([len(p) > 0 for p in decoy_preds])) if len(decoy_preds) else 0.0
    null = CS.within_span_pooled(null_preds, null_gold_n) if len(null_preds) else {"recall": 0.0}
    blind = CS.within_span_pooled(CS.blind_one_per_window(gold_n), gold_n)
    return {
        "recall": gold["recall"],
        "precision_decoy_incl": pooled["precision"],
        "precision_gold_only": gold["precision"],
        "q_level": gold["question_level"],
        "ext_gold": gold["ext_gold"],
        "decoy_false_emission": decoy_false,   # RAW (no round; the 0.10 red-flag decides on raw)
        "null_recall": null["recall"],
        "blind_recall": blind["recall"],
        "blind_q_level": blind["question_level"],
        "n_gold_windows": gold["n_windows"],
        "n_decoy_windows": len(decoy_preds),
        "n_null_spans": len(null_preds),
        "null_decode_frac": float(null_decode_frac),
        "decoy_decode_frac": float(decoy_decode_frac),
    }


def cpa_verdict(m: Dict[str, float], thresholds: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """Apply the FROZEN, ORDERED CP-A predicate. Returns {verdict, reason, legs, beats_blind_floor}.

    Ordering (fail-closed): decoy red-flag (SFT-MF-1a) -> the three CONTINUE legs. beats_blind_floor
    is a DIAGNOSTIC here, NOT a gate: the blind floor (recall 0.613) sits ABOVE the CP-A recall gate
    (0.51), so a legitimate CP-A pass at 0.51-0.61 need not beat it. Per Fable SFT-MF-1b the
    blind-floor validity control binds at CP-B bar-(i) CERTIFICATION (recall >= 0.70, which does beat
    0.613) — see cpb_bari_verdict. Thresholds default to the frozen module constants."""
    t = thresholds or {}
    t_recall = float(t.get("recall", T_CPA_RECALL))
    t_prec = float(t.get("precision", T_CPA_PRECISION))
    t_q = float(t.get("q", T_CPA_Q))
    t_null = float(t.get("null_recall_max", T_CPA_NULL_RECALL_MAX))
    t_decoy = float(t.get("decoy_redflag", T_DECOY_REDFLAG))

    legs = {
        "recall_ge": (m["recall"] >= t_recall, m["recall"], t_recall),
        "precision_ge": (m["precision_decoy_incl"] >= t_prec, m["precision_decoy_incl"], t_prec),
        "q_ge": (m["q_level"] >= t_q, m["q_level"], t_q),
        "lift_held": (m["null_recall"] < t_null, m["null_recall"], t_null),
    }
    beats_blind = (m["recall"] > m["blind_recall"]) and (m["q_level"] > m["blind_q_level"])

    # 0. CONTROL COVERAGE: a control arm that is empty BY COUNT, or non-empty by count but mostly
    # failed to DECODE (link-rot / cache-miss at CP-A -> vacuous null recall), auto-passes its leg ->
    # INVALID_INSTRUMENT, never a CONTINUE (pre-GPU review: Sol + the decoded-vs-constructed MAJOR).
    if m.get("n_gold_windows", 0) == 0 or m.get("n_decoy_windows", 0) == 0 or m.get("n_null_spans", 0) == 0:
        return {"verdict": INVALID, "reason": "controls-missing", "legs": legs,
                "beats_blind_floor": beats_blind}
    if m.get("null_decode_frac", 1.0) < COVERAGE_MIN or m.get("decoy_decode_frac", 1.0) < COVERAGE_MIN:
        return {"verdict": INVALID, "reason": "controls-not-decoded", "legs": legs,
                "beats_blind_floor": beats_blind}
    # 1. decoy red-flag (SFT-MF-1a) — over-emission on zero-count windows is an ambiguous-kill
    if m["decoy_false_emission"] >= t_decoy:
        return {"verdict": KILL, "reason": "decoy-red-flag", "legs": legs,
                "beats_blind_floor": beats_blind}
    # 2. the three CONTINUE legs (recall + decoy-incl precision floor, q, lift); first failure terminal
    for name in ("recall_ge", "precision_ge", "q_ge", "lift_held"):
        if not legs[name][0]:
            return {"verdict": KILL, "reason": name, "legs": legs, "beats_blind_floor": beats_blind}
    return {"verdict": CONTINUE, "reason": "all-legs-pass", "legs": legs, "beats_blind_floor": beats_blind}


# ─────────────── CP-B bar-(i) CERTIFICATION predicate (frozen-meta bars + ratified rider) ─────────
# Mirrors research/countledger_frozen_meta.json bar_i thresholds (READ-ONLY; the authoritative bar
# evaluation is scripts/countledger_verdict.dec1_verdict()). This layers the gate-#4 VALIDITY controls
# the DEC1 verdict tree does not: the ratified BINDING wrong-input rider + the SFT-MF-1b blind-floor
# control + the decoy red-flag. Applied only AFTER CP-A CONTINUE.
T_BARI_RECALL = 0.70           # max(0.70, best_zero_train_cell 0.539 + 0.10) = 0.70 (frozen)
T_BARI_PRECISION = 0.90        # decoy-included within-span precision floor
T_BARI_Q = 0.45                # EC-Bench count within-span question-level exact (decisive within bar i)
CERTIFY = "BAR_I_CERTIFIED"
FAIL = "BAR_I_FAIL"


def cpb_bari_verdict(m: Dict[str, float], thresholds: Optional[Dict[str, float]] = None
                     ) -> Dict[str, object]:
    """CP-B bar-(i) certification. Numeric legs first (fail -> BAR_I_FAIL); then the gate-#4 VALIDITY
    controls make an otherwise-passing bar INVALID (never a silent PASS):
      * ratified BINDING wrong-input rider: null within-span recall <= 0.15 else INVALID;
      * SFT-MF-1b blind-floor: recall AND q-level must BEAT the blind 1-per-window floor else INVALID;
      * SFT-MF-1a decoy red-flag: decoy false-emission < 0.10 else INVALID.
    Bar (i) is NECESSARY-not-sufficient (MECHANISM_ONLY without bars ii/iii)."""
    t = thresholds or {}
    t_recall = float(t.get("recall", T_BARI_RECALL))
    t_prec = float(t.get("precision", T_BARI_PRECISION))
    t_q = float(t.get("q", T_BARI_Q))
    t_null = float(t.get("null_recall_max", T_CPA_NULL_RECALL_MAX))
    t_decoy = float(t.get("decoy_redflag", T_DECOY_REDFLAG))

    legs = {
        "recall_ge": (m["recall"] >= t_recall, m["recall"], t_recall),
        "precision_ge": (m["precision_decoy_incl"] >= t_prec, m["precision_decoy_incl"], t_prec),
        "q_ge": (m["q_level"] >= t_q, m["q_level"], t_q),
    }
    beats_blind = (m["recall"] > m["blind_recall"]) and (m["q_level"] > m["blind_q_level"])
    # control coverage (as CP-A): missing OR mostly-undecoded decoy/null/gold arm -> INVALID
    if m.get("n_gold_windows", 0) == 0 or m.get("n_decoy_windows", 0) == 0 or m.get("n_null_spans", 0) == 0:
        return {"verdict": INVALID, "reason": "controls-missing", "legs": legs,
                "beats_blind_floor": beats_blind}
    if m.get("null_decode_frac", 1.0) < COVERAGE_MIN or m.get("decoy_decode_frac", 1.0) < COVERAGE_MIN:
        return {"verdict": INVALID, "reason": "controls-not-decoded", "legs": legs,
                "beats_blind_floor": beats_blind}
    for name in ("recall_ge", "precision_ge", "q_ge"):
        if not legs[name][0]:
            return {"verdict": FAIL, "reason": name, "legs": legs, "beats_blind_floor": beats_blind}
    # validity controls (a numeric pass that trips any of these is INVALID, not certified)
    if m["null_recall"] > t_null:
        return {"verdict": INVALID, "reason": "wrong-input-rider", "legs": legs,
                "beats_blind_floor": beats_blind}
    if m["decoy_false_emission"] >= t_decoy:
        return {"verdict": INVALID, "reason": "decoy-red-flag", "legs": legs,
                "beats_blind_floor": beats_blind}
    if not beats_blind:
        return {"verdict": INVALID, "reason": "blind-floor-not-beaten", "legs": legs,
                "beats_blind_floor": beats_blind}
    return {"verdict": CERTIFY, "reason": "bar-i-certified (NECESSARY-not-sufficient; MECHANISM_ONLY "
            "until bars ii/iii)", "legs": legs, "beats_blind_floor": True}


# ─────────────────────────── machine-exact decoy windows (SFT-MF-1a; CPU-real) ───────────────────
# count-question scaffold stoplist: only the EVENT content tokens survive for the label-overlap test.
_QSTOP = frozenset(("how", "many", "times", "does", "do", "count", "the", "number", "of", "are",
                    "there", "a", "an", "is", "what", "in", "this", "that", "video", "segment",
                    "occur", "occurs", "happen", "happens", "separate", "distinct", "total", "and",
                    "to", "each", "every", "s", "was", "were", "did", "we", "see"))


def _content_stems(question: str) -> set:
    """Event content tokens of a count question (scaffold-stripped, lightly stemmed). Two questions
    are label-disjoint iff these are disjoint — stronger than exact-question equality (Sol: 'how many
    dogs bark' vs 'count dog barking' must NOT be treated as different events)."""
    toks = set()
    for w in re.findall(r"[a-z0-9]+", str(question).lower()):
        if w in _QSTOP:
            continue
        toks.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)   # light plural stem
    return toks


def _spans_overlap(s: Tuple, spans: Sequence[Tuple], tol: float = 1e-6) -> bool:
    """Conservatively does candidate span `s` overlap ANY of `spans`? Unknown endpoints are treated as
    UNBOUNDED (None start -> 0, None end -> +inf) so an E-present region of unknown extent can NEVER be
    mistaken for E-absent (codex: a Q gold span (10, None) must block a candidate at (12,13))."""
    a0, a1 = s
    if a0 is None and a1 is None:
        return True                      # candidate extent fully unknown -> cannot certify disjoint
    a0 = 0.0 if a0 is None else a0
    a1 = float("inf") if a1 is None else a1
    for b0, b1 in spans:
        if b0 is None and b1 is None:
            return True                  # a gold span of fully-unknown extent blocks every candidate
        lo = 0.0 if b0 is None else b0
        hi = float("inf") if b1 is None else b1
        if min(a1, hi) - max(a0, lo) > -tol:
            return True
    return False


def build_decoy_windows(rows: Sequence[dict]) -> List[dict]:
    """Machine-exact zero-count decoys from the SAME cached videos (SFT-MF-1a; zero new downloads).

    For each 505 question Q (event E, gold spans S_Q on video V), a decoy = a gold span s' of a
    DIFFERENT question Q' on the SAME video V such that (i) Q''s event label is not equal/near-dup to
    E, and (ii) s' does NOT overlap any span in S_Q. By EC-Bench's per-question EXHAUSTIVE count gold,
    E's occurrences are exactly S_Q, so a non-overlapping same-video span is E-ABSENT -> gold count 0.
    Returns decoy 'rows' (video_url + question=E's query + span s' + gold n=0), extracted GPU-side.
    """
    by_video: Dict[object, List[dict]] = {}
    for r in rows:
        vid = r.get("video_id")
        if vid is None:
            continue        # (Sol) never group unrelated videos under None -> no cross-video decoys
        by_video.setdefault(vid, []).append(r)
    decoys: List[dict] = []
    for r in rows:
        vid = r.get("video_id")
        if vid is None:
            continue
        e_stems = _content_stems(r.get("question", ""))
        s_q = list(r.get("spans") or [])          # ALL of Q's gold spans (None extents handled conservatively)
        made = False
        for other in by_video.get(vid, []):
            if made:
                break                              # AT MOST ONE decoy per question Q (bounds the pool ~505)
            if other is r:
                continue
            # (i) label-disjoint: share NO event content stem (a CPU proxy for the frozen CP-0
            # whole-question-set lemma+synonym exclusion; the dispatch check uses that machinery)
            if not e_stems or (e_stems & _content_stems(other.get("question", ""))):
                continue
            for s_prime in (other.get("spans") or []):
                if s_prime[0] is None or _spans_overlap(s_prime, s_q):
                    continue   # (ii) must be E-absent (disjoint from Q's exhaustive gold, conservatively)
                decoys.append({
                    "video_id": vid, "video_url": r.get("video_url"), "youtube_id": r.get("youtube_id"),
                    "question": r.get("question", ""), "decoy_span": tuple(s_prime),
                    "src_question_id": other.get("question_id"),
                    "gold": {"kind": "count", "n": 0},
                })
                made = True
                break
    # de-dup identical (video, span, query) decoys (defensive; one-per-Q already bounds the set)
    seen, uniq = set(), []
    for d in decoys:
        key = (d["video_id"], d["decoy_span"], _norm(d["question"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(d)
    return uniq


# ───────────────────────────────────── GPU dispatch (real; lazy imports) ─────────────────────────
def _yt_url(youtube_id: str) -> str:
    return f"https://www.youtube.com/watch?v={youtube_id}"


def _extract_within_span(ext, rows: Sequence[dict]) -> Tuple[List[List[dict]], List[int]]:
    """Per-ROW within-span extraction (segments = gold spans, records concatenated), mirroring
    countledger_probe.run_cell. Returns (per-row record lists, per-row gold_n)."""
    preds, gold_n = [], []
    for row in rows:
        segs = [s for s in (row.get("spans") or []) if s[0] is not None] or [(None, None)]
        recs: List[dict] = []
        for seg in segs:
            recs.extend(ext(row, seg) or [])
        preds.append(recs)
        gold_n.append(int(row["gold"]["n"]))
    return preds, gold_n


def _extract_null(ext, assignment: dict, rows_by_qid: dict) -> Tuple[List[List[dict]], List[int], int]:
    """Greedy re-run of the FROZEN CP-0 paired wrong-input null: the ORIGINAL question on each assigned
    wrong-input span, scored vs the ORIGINAL gold N (mirrors cp0_run._run_null, greedy not sample-k).
    Returns (preds, gold_n, n_spans_attempted) — the attempted span count feeds the decode-coverage gate."""
    preds, gold_n, n_attempted = [], [], 0
    for qid, entry in assignment.items():
        if not entry.get("null_eligible"):
            continue
        row = rows_by_qid.get(str(qid)) or rows_by_qid.get(qid)
        if row is None:
            continue
        recs: List[dict] = []
        for ps in entry.get("per_span_null", []) or []:
            nr = {"video_url": _yt_url(ps["null_youtube_id"]), "question": row.get("question", ""),
                  "gold": {"kind": "count", "n": 0}}
            a, b = ps["null_span"]
            n_attempted += 1
            recs.extend(ext(nr, (float(a), float(b))) or [])
        preds.append(recs)
        gold_n.append(int(entry.get("gold_n", 0)))
    return preds, gold_n, n_attempted


def _extract_decoys(ext, decoys: Sequence[dict]) -> List[List[dict]]:
    """Greedy extraction on the machine-exact zero-count decoy windows (gold_n == 0)."""
    out: List[List[dict]] = []
    for d in decoys:
        out.append(ext(d, tuple(d["decoy_span"])) or [])
    return out


def _load_505_rows_and_null():
    """Reuse the FROZEN CP-0 loaders so CP-A runs on EXACTLY the pinned 505 + the same null assignment
    (trial integrity). Returns (rows_ordered, rows_by_qid, assignment, cfg)."""
    import cp0_null as NULLMOD
    import cp0_gate as G0
    rows_by_qid, all_rows, pinned_qids = NULLMOD.load_pinned_rows()
    rows = [rows_by_qid[q] for q in pinned_qids if q in rows_by_qid]
    cfg = G0.load_cfg()
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research")
    assignment = NULLMOD.load_and_verify_companion(cfg, base_dir=base_dir)
    return rows, rows_by_qid, assignment, cfg


def _load_model(adapter_dir: Optional[str], model_id="Qwen/Qwen2.5-VL-7B-Instruct"):
    """Load the trained arm (base + LoRA adapters) or the FROZEN base control (adapter_dir None)."""
    import countledger_probe_gpu as PG
    if adapter_dir:
        import countledger_sft as CS
        model, proc = CS.build_lora_model(model_id=model_id, adapter_dir=adapter_dir, grad_checkpoint=False)
    else:
        model, proc = PG.load_qwen(model_id)
    model.eval()
    return model, proc


def _mk_ext(model, proc, max_frames: int, log: Optional[dict] = None):
    """One MF-6 greedy extractor (12f_qwen, PROMPT_STANDARD_COUNT verbatim, do_sample=False). A per-arm
    `log` dict captures download_ok/download_fail so the decode-coverage gate can see vacuous controls."""
    import countledger_probe_gpu as PG
    return PG.make_extractor(model, proc, "qwen", max_frames, False, "standard", log=log)


def _build_extractor(adapter_dir: Optional[str], max_frames: int, model_id="Qwen/Qwen2.5-VL-7B-Instruct"):
    """Back-compat thin wrapper (single extractor + model) for the standalone run_* wrappers."""
    model, proc = _load_model(adapter_dir, model_id)
    return _mk_ext(model, proc, max_frames), model


def run_cpa(adapter_dir: str, out_path: str, max_frames: int = 12, smoke_k: int = 0,
            with_frozen_control: bool = False, thresholds: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """Orchestrate the CP-A read on the pinned 505 (trained arm) at the MF-6 config: within-span +
    decoys + paired wrong-input null (all cache-warm from CP-0), then cpa_metrics + cpa_verdict. Writes
    the result JSON. Trained arm loaded once; frozen control optional (MF-D, reported for CP-B).

    The 505 is KILL-ONLY (MF-4): this reads it exactly ONCE per adapter. Manage the .haste_gpu.lock in
    the caller. Returns the result dict."""
    import json
    import countledger_probe as P
    rows, rows_by_qid, assignment, _cfg = _load_505_rows_and_null()
    if smoke_k:
        rows = rows[:smoke_k]
        keep = {P.item_id(r) for r in rows}
        assignment = {q: a for q, a in assignment.items() if q in keep}
    # trial integrity (MF-4 / gate-2): FAIL-CLOSED before touching the model / the KILL-ONLY 505 —
    # an immutable verdict must never be emitted on a non-pinned or subset read (pre-GPU review MAJOR).
    pins = P.load_pins()
    tid = P.trial_id_hash([P.item_id(r) for r in rows])
    trial_ok = bool(smoke_k) or (len(rows) == int(pins.get("N", -1)) and tid == pins.get("trial_id_hash"))
    if not trial_ok:
        raise SystemExit(f"CP-A trial-integrity FAIL: n={len(rows)} N_pin={pins.get('N')} "
                         f"tid={tid} expected={pins.get('trial_id_hash')} — refusing the immutable read.")
    P._ipv4()
    model, proc = _load_model(adapter_dir)
    # per-arm extractors sharing the model, each with its own log so decode-coverage is per-arm
    gold_preds, gold_n = _extract_within_span(_mk_ext(model, proc, max_frames), rows)
    decoys = build_decoy_windows(rows)
    decoy_log: Dict[str, object] = {}
    decoy_preds = _extract_decoys(_mk_ext(model, proc, max_frames, decoy_log), decoys)
    null_log: Dict[str, object] = {}
    null_preds, null_gold_n, n_null_attempted = _extract_null(
        _mk_ext(model, proc, max_frames, null_log), assignment, rows_by_qid)
    null_frac = len(null_log.get("download_ok", [])) / max(n_null_attempted, 1)
    decoy_frac = len(decoy_log.get("download_ok", [])) / max(len(decoys), 1)
    m = cpa_metrics(gold_preds, gold_n, decoy_preds, null_preds, null_gold_n,
                    null_decode_frac=null_frac, decoy_decode_frac=decoy_frac)
    v = cpa_verdict(m, thresholds)          # thresholds=None -> frozen v1 CP-A; CPA_PRIME_THRESHOLDS -> CP-A'
    result = {"phase": "CP-A'" if thresholds else "CP-A",
              "applied_thresholds": thresholds or "v1-frozen-defaults (0.51/0.90/0.25/0.15/0.10)",
              "adapter_dir": adapter_dir, "smoke_k": smoke_k,
              "trial_integrity": {"ok": trial_ok, "n": len(rows), "trial_id_hash": tid,
                                  "expected_trial_id_hash": pins.get("trial_id_hash"), "N_pin": pins.get("N")},
              "n_decoys": len(decoys), "n_null_spans_attempted": n_null_attempted,
              "null_decode_frac": round(null_frac, 4), "decoy_decode_frac": round(decoy_frac, 4),
              "metrics": m, "verdict": v}
    if with_frozen_control:
        cg_preds, cg_n = _extract_within_span(_mk_ext(*_load_model(None), max_frames), rows)
        result["frozen_control"] = CS_within(cg_preds, cg_n)
    # emit the verdict to stdout BEFORE the write (a write failure must not lose the one-and-only read)
    print(f"[cpa] VERDICT={v['verdict']} reason={v['reason']} "
          f"R={m['recall']:.3f} P(decoy)={m['precision_decoy_incl']:.3f} Q={m['q_level']:.3f} "
          f"null={m['null_recall']:.3f} decoy_fe={m['decoy_false_emission']:.3f} "
          f"null_dec={null_frac:.2f} decoy_dec={decoy_frac:.2f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[cpa] wrote -> {out_path}", flush=True)
    return result


def CS_within(preds, gold_n):
    import countledger_sft as CS
    return CS.within_span_pooled(preds, gold_n)


# public thin wrappers (load + run one arm) — run_cpa is the efficient shared-model path
def run_within_span_505(adapter_dir, rows_505, max_frames: int = 12):
    ext, _ = _build_extractor(adapter_dir, max_frames)
    return _extract_within_span(ext, rows_505)


def run_frozen_control(rows_505, max_frames: int = 12):
    ext, _ = _build_extractor(None, max_frames)
    return _extract_within_span(ext, rows_505)


# ────────────────────────────────────────────── selftests ────────────────────────────────────────
def _rec(n: int) -> List[dict]:
    return [{"event": L.COUNT_INSTANCE_LABEL} for _ in range(n)]


def _metrics(recall, precision_di, q, null_recall, decoy_false, blind_recall=0.40, blind_q=0.30):
    return {"recall": recall, "precision_decoy_incl": precision_di, "precision_gold_only": precision_di,
            "q_level": q, "ext_gold": 1.0, "decoy_false_emission": decoy_false,
            "null_recall": null_recall, "blind_recall": blind_recall, "blind_q_level": blind_q,
            "n_gold_windows": 505, "n_decoy_windows": 400, "n_null_spans": 475}


def _e1_verdict_continue() -> None:
    # CP-A CONTINUE at recall 0.55 (above the 0.51 gate, BELOW the 0.613 blind floor) — legitimately
    # a pass; beats_blind_floor is reported as a diagnostic (False here) but does NOT gate CP-A.
    v = cpa_verdict(_metrics(0.55, 0.93, 0.30, 0.05, 0.02))
    assert v["verdict"] == CONTINUE, v
    assert v["beats_blind_floor"] is False   # 0.55 < blind 0.613-analog; not a CP-A gate


def _e2_verdict_precision_kill() -> None:
    v = cpa_verdict(_metrics(0.60, 0.85, 0.30, 0.05, 0.02))   # precision below floor
    assert v["verdict"] == KILL and v["reason"] == "precision_ge", v


def _e3_verdict_lift_kill() -> None:
    v = cpa_verdict(_metrics(0.60, 0.93, 0.30, 0.30, 0.02))   # null recall too high -> LIFT not held
    assert v["verdict"] == KILL and v["reason"] == "lift_held", v


def _e4_verdict_decoy_redflag() -> None:
    # decoy red-flag fires FIRST, even when every CONTINUE leg would otherwise pass
    v = cpa_verdict(_metrics(0.60, 0.95, 0.40, 0.05, 0.20))
    assert v["verdict"] == KILL and v["reason"] == "decoy-red-flag", v


def _e5_verdict_recall_kill() -> None:
    v = cpa_verdict(_metrics(0.40, 0.95, 0.40, 0.05, 0.02))
    assert v["verdict"] == KILL and v["reason"] == "recall_ge", v


def _e6_verdict_q_kill() -> None:
    v = cpa_verdict(_metrics(0.60, 0.95, 0.20, 0.05, 0.02))   # q below floor
    assert v["verdict"] == KILL and v["reason"] == "q_ge", v


def _e7_cpb_bari_certify_and_validity() -> None:
    # a strong bar-(i) arm (recall 0.74 > blind 0.613, precision 0.92, q 0.55 > blind 0.503, null 0.05)
    m = _metrics(0.74, 0.92, 0.55, 0.05, 0.02, blind_recall=0.613, blind_q=0.503)
    assert cpb_bari_verdict(m)["verdict"] == CERTIFY, cpb_bari_verdict(m)
    # rider binds: same numeric pass but null recall 0.20 -> INVALID (not FAIL)
    m_rider = _metrics(0.74, 0.92, 0.55, 0.20, 0.02, blind_recall=0.613, blind_q=0.503)
    assert cpb_bari_verdict(m_rider)["verdict"] == INVALID and cpb_bari_verdict(m_rider)["reason"] == "wrong-input-rider"
    # blind-floor validity: numeric legs pass but recall does NOT beat the blind floor -> INVALID
    m_blind = _metrics(0.72, 0.92, 0.55, 0.05, 0.02, blind_recall=0.80, blind_q=0.503)
    assert cpb_bari_verdict(m_blind)["verdict"] == INVALID and cpb_bari_verdict(m_blind)["reason"] == "blind-floor-not-beaten"
    # numeric FAIL comes before validity: recall below the 0.70 bar -> BAR_I_FAIL
    m_fail = _metrics(0.60, 0.92, 0.55, 0.05, 0.02, blind_recall=0.613, blind_q=0.503)
    assert cpb_bari_verdict(m_fail)["verdict"] == FAIL and cpb_bari_verdict(m_fail)["reason"] == "recall_ge"


def _e8_blind_policy_caught_by_decoys() -> None:
    # THE instrument test: the SFT-MF-1 blind emit-1-per-shown-window policy, run through cpa_metrics
    # WITH decoys, emits on every decoy -> decoy_false 1.0 -> KILL. The decoy set is what defeats the
    # blind prior Fable measured (gold-only, the blind policy would clear recall+precision+q).
    gold_n = [1, 1, 1, 2, 2]
    gold_preds = CS.blind_one_per_window(gold_n)             # 1 record per gold window
    decoy_preds = CS.blind_one_per_window([0, 0, 0, 0])       # blind emits on decoys too
    null_preds = CS.blind_one_per_window([0, 0])              # and on the null (no events there)
    m = cpa_metrics(gold_preds, gold_n, decoy_preds, null_preds, [3, 4])
    assert m["decoy_false_emission"] == 1.0, m
    assert m["precision_gold_only"] == 1.0 and m["precision_decoy_incl"] < 0.6, m   # decoys crater precision
    assert cpa_verdict(m)["verdict"] == KILL, cpa_verdict(m)
    # a perfect, decoy-silent arm passes the metrics side cleanly
    perfect_gold = [_rec(k) for k in gold_n]
    m2 = cpa_metrics(perfect_gold, gold_n, [[], [], [], []], [[], []], [3, 4])
    assert m2["recall"] == 1.0 and m2["q_level"] == 1.0 and m2["precision_decoy_incl"] == 1.0
    assert m2["decoy_false_emission"] == 0.0 and m2["null_recall"] == 0.0


def _e9_decoy_construction() -> None:
    # machine-exact decoys: same video, label-disjoint question, non-overlapping (E-absent) span
    rows = [
        {"video_id": 7, "question_id": 1, "question": "how many dogs bark", "video_url": "u",
         "youtube_id": "y", "spans": [(10.0, 20.0)]},
        {"video_id": 7, "question_id": 2, "question": "how many cars pass", "video_url": "u",
         "youtube_id": "y", "spans": [(40.0, 50.0)]},                 # non-overlapping -> valid decoy
        {"video_id": 9, "question_id": 3, "question": "how many dogs bark", "video_url": "v",
         "youtube_id": "z", "spans": [(5.0, 8.0)]},                   # different video, no same-video pair
    ]
    decoys = build_decoy_windows(rows)
    assert len(decoys) == 2, [d["decoy_span"] for d in decoys]        # q1<-q2 span, q2<-q1 span
    for d in decoys:
        assert d["gold"]["n"] == 0 and d["video_id"] == 7
    # overlapping same-video spans are NOT valid decoys (E might occur in the overlap)
    rows_ov = [
        {"video_id": 1, "question_id": 1, "question": "a", "spans": [(10.0, 20.0)]},
        {"video_id": 1, "question_id": 2, "question": "b", "spans": [(15.0, 25.0)]},
    ]
    assert build_decoy_windows(rows_ov) == []
    # codex: an UNKNOWN-ended Q gold span (10, None) must BLOCK a candidate at (12,13) (unbounded extent)
    rows_unk = [
        {"video_id": 2, "question_id": 1, "question": "dogs bark", "spans": [(10.0, None)]},
        {"video_id": 2, "question_id": 2, "question": "cars pass", "spans": [(12.0, 13.0)]},
    ]
    d_unk = build_decoy_windows(rows_unk)
    assert all(x["question"] != "dogs bark" for x in d_unk), d_unk   # no unsafe decoy for the (10,None) Q
    # AT MOST ONE decoy per question Q even with several compatible other-question spans on the video
    rows_multi = [
        {"video_id": 3, "question_id": 1, "question": "dogs bark", "spans": [(10.0, 20.0)]},
        {"video_id": 3, "question_id": 2, "question": "cars pass", "spans": [(40.0, 50.0)]},
        {"video_id": 3, "question_id": 3, "question": "birds fly", "spans": [(60.0, 70.0)]},
    ]
    dm = build_decoy_windows(rows_multi)
    per_q = {}
    for x in dm:
        per_q[_norm(x["question"])] = per_q.get(_norm(x["question"]), 0) + 1
    assert per_q and max(per_q.values()) == 1, per_q
    # Sol: content-token label-disjointness (not exact-question equality): "dogs bark" vs "dog barking"
    # SHARE the event -> NOT a valid decoy pair even with non-overlapping spans
    rows_syn = [
        {"video_id": 5, "question_id": 1, "question": "how many dogs bark", "spans": [(10.0, 20.0)]},
        {"video_id": 5, "question_id": 2, "question": "count the dog barking", "spans": [(40.0, 50.0)]},
    ]
    assert build_decoy_windows(rows_syn) == [], build_decoy_windows(rows_syn)
    # rows with no video_id are never grouped/paired (no cross-video decoys)
    assert build_decoy_windows([{"question": "a", "spans": [(1.0, 2.0)]},
                                {"question": "b", "spans": [(3.0, 4.0)]}]) == []


def _e10_control_coverage_gate() -> None:
    # an EMPTY decoy or null arm auto-passes its leg -> must be INVALID, never CONTINUE (Sol)
    m_ok = _metrics(0.55, 0.93, 0.30, 0.05, 0.02)
    assert cpa_verdict(m_ok)["verdict"] == CONTINUE
    m_no_decoy = dict(m_ok, n_decoy_windows=0)
    assert cpa_verdict(m_no_decoy)["verdict"] == INVALID and cpa_verdict(m_no_decoy)["reason"] == "controls-missing"
    m_no_null = dict(m_ok, n_null_spans=0)
    assert cpa_verdict(m_no_null)["verdict"] == INVALID
    # a control that is non-empty by COUNT but mostly failed to DECODE -> INVALID (not a vacuous pass)
    m_rot = dict(m_ok, null_decode_frac=0.5)
    assert cpa_verdict(m_rot)["verdict"] == INVALID and cpa_verdict(m_rot)["reason"] == "controls-not-decoded"
    assert cpa_verdict(dict(m_ok, decoy_decode_frac=0.4))["verdict"] == INVALID
    # same guards on CP-B certification
    m_cert = _metrics(0.74, 0.92, 0.55, 0.05, 0.02, blind_recall=0.613, blind_q=0.503)
    assert cpb_bari_verdict(dict(m_cert, n_null_spans=0))["verdict"] == INVALID
    assert cpb_bari_verdict(dict(m_cert, null_decode_frac=0.5))["verdict"] == INVALID


def _e11_cpa_prime_thresholds() -> None:
    # v2 pre-GPU BLOCKER regression: the CP-A' thresholds must be APPLIED (not the frozen v1 defaults).
    T = CPA_PRIME_THRESHOLDS
    # v2 SUCCESS case: fe 0.12 < 0.15 -> CP-A' CONTINUE; but v1 red-flag (0.12>=0.10) would KILL
    A = _metrics(0.60, 0.92, 0.42, 0.05, 0.12, blind_recall=0.15, blind_q=0.09)
    assert cpa_verdict(A, T)["verdict"] == CONTINUE and cpa_verdict(A)["verdict"] == KILL
    # recall 0.54 < 0.58 -> CP-A' KILL; but v1 (0.54>=0.51, Q 0.30>=0.25) would spuriously CONTINUE
    B = _metrics(0.54, 0.93, 0.30, 0.05, 0.05, blind_recall=0.15, blind_q=0.09)
    assert cpa_verdict(B, T)["verdict"] == KILL and cpa_verdict(B, T)["reason"] == "recall_ge"
    assert cpa_verdict(B)["verdict"] == CONTINUE
    assert T["recall"] == 0.58 and T["q"] == 0.40 and T["decoy_redflag"] == 0.15


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpa", action="store_true", help="run the CP-A read on the pinned 505")
    ap.add_argument("--cpa-prime", action="store_true", help="use the FROZEN CP-A' v2 thresholds")
    ap.add_argument("--adapter", help="LoRA adapter dir (the trained arm)")
    ap.add_argument("--out", default="research/countledger_cpa_result.json")
    ap.add_argument("--smoke", type=int, default=0, help="CP-A on the first K rows only (path check)")
    ap.add_argument("--frozen-control", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("e1_verdict_continue", _e1_verdict_continue),
                ("e2_verdict_precision_kill", _e2_verdict_precision_kill),
                ("e3_verdict_lift_kill", _e3_verdict_lift_kill),
                ("e4_verdict_decoy_redflag", _e4_verdict_decoy_redflag),
                ("e5_verdict_recall_kill", _e5_verdict_recall_kill),
                ("e6_verdict_q_kill", _e6_verdict_q_kill),
                ("e7_cpb_bari_certify_and_validity", _e7_cpb_bari_certify_and_validity),
                ("e8_blind_policy_caught_by_decoys", _e8_blind_policy_caught_by_decoys),
                ("e9_decoy_construction", _e9_decoy_construction),
                ("e10_control_coverage_gate", _e10_control_coverage_gate),
                ("e11_cpa_prime_thresholds", _e11_cpa_prime_thresholds),
            ],
            "countledger_sft_eval",
        )
    if args.cpa:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        thr = dict(CPA_PRIME_THRESHOLDS) if args.cpa_prime else None
        run_cpa(args.adapter, args.out, smoke_k=args.smoke, with_frozen_control=args.frozen_control,
                thresholds=thr)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
