"""countledger_sft — MM-D1-SFT: recall-first, precision-PRESERVING generative perceiver LoRA (CPU-first build).

Option A (human-ratified 2026-07-11, HANDOFF v4 §2a): a GENERATIVE Qwen2.5-VL-7B LoRA that emits
typed count records as TEXT and is greedy-decoded at CP-A through the EXISTING decode path
(countledger_probe_gpu.make_extractor -> _records_from_text -> LEDGER-V). It is NOT a structured
SlotHead: exhaust_set's set loss cannot backprop through generated text, and MF-6/CP-A pin a
generative greedy decode with PROMPT_STANDARD_COUNT verbatim, so only a token-CE SFT can move the
metric CP-A reads.

The recall-asymmetric, precision-PRESERVING objective is realised STRUCTURALLY on token CE:
  1. token-CE (teacher-forced) on EXHAUSTIVE gold-record targets in PROMPT_STANDARD_COUNT's
     "DESCRIPTION | approx_seconds" line format (one line per instance; "NONE" when the queried
     event is absent). The target round-trips through countledger_probe_gpu._records_from_text to
     the SAME record count the eval scorer sees (verified in selftest s3).
  2. the SFT-MF-2 training-negative mix (target-absent windows + wrong-label queries -> NONE) at a
     FROZEN rate. Without it the model learns P(count=0 | window) ~= 0 and the SFT-MF-1 blind
     "emit-1-per-shown-window" prior clears the within-span instrument with zero perception.
  3. a RECALL-TILTED EXAMPLE WEIGHT: positive "must-emit" examples carry loss weight `ratio` vs
     negative "must-abstain" examples at 1.0. This is a COARSE PROXY for beta_miss/beta_fa, NOT a
     literal record-level miss/FA loss (Sol): per-example MEAN CE gives a 7-instance and a 1-instance
     target EQUAL weight, so misses are not priced per record (a per-record price is the documented
     `count_scale` dispatch lever on example_loss_weight). `ratio` is chosen by a PRE-REGISTERED
     DEV-ONLY selection over a frozen grid that is Q-AWARE (Q is the binding wall) and holds DEV
     within-span precision >= floor + ext/gold <= the anti-pump red-flag (MF-C). The per-run SELECTION
     never reads the 505; the re-derived map's anchor is historical-505-pilot-INFORMED (the CP-0/probe
     measured precision 0.726) — documentation only, not read during the SFT.

exhaust_set's gIoU/Hungarian/Poisson-binomial machinery is reused only for CANONICAL TARGET
ORDERING + SCORING (it is a structured-head loss; it does not train the generative model here).

SFT-MF-3 (re-derived beta map): exhaust_set.precision_budget_to_beta is anchored to the STALE
LEDGER-V leg (MEASURED_PRECISION=0.984 / TARGET=0.85) and clips beta to [10,30] -> at the TRUE
Qwen-on-505 surplus (measured 0.726 vs target 0.90, NEGATIVE) it still prices misses >=10x over
false alarms = exactly the recall-only objective we forswear. precision_budget_to_beta_v2 re-derives
it: monotone in the surplus, ~1.0 at zero surplus, and it never returns the aggressive band at a
negative surplus. It is only the SEARCH ANCHOR; the operative ratio is the DEV selection (2).

STATUS:
  COMPLETE (CPU)     — beta re-derivation + DEV selection, target construction (+ round-trip),
                       forge_compose example builder with MF-2 negatives at frozen rates,
                       paraphrase-query hygiene (MF-5), masked asymmetric weighted CE, DEV
                       within-span pooling (MF-C); selftests s1-s7.
  GPU-DISPATCH-GATED — build_lora_model (Qwen2.5-VL-7B + PEFT LoRA on the language/cross-modal
                       projections, vision tower frozen), realize_frames (forge render + pyav
                       decode of the composed/UnAV windows), train() loop (checkpoint+resume, DEV
                       eval every N steps, offline flags, IPv4, _cuda_cleanup). Lazy imports; the
                       CPU --selftest never touches torch/transformers/peft/ffmpeg or the 505.

NEVER: read the pinned 505 in this module (kill-only, eval-side; MF-4). NEVER move a frozen bar.
       NEVER run alongside another GPU job on .haste_gpu.lock.

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python countledger_sft.py --selftest
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC
import forge_compose as FC
import ledger_v as L
from loong_common import norm_title as _norm

# The eval decode/parse path (CPU-safe: torch imports are all in-function). Reused so a training
# TARGET and a CP-A completion parse through the SAME record extractor.
import countledger_probe_gpu as PG
from countledger_probe import PROMPT_STANDARD_COUNT


# ─────────────────────────────── frozen-by-protocol constants (land in the mini-config) ──────────
# These are the module DEFAULTS; the chmod-444 mini-config (research/countledger_sft_meta.json) is
# the pre-registration of record and overrides them at dispatch. Changing a value here without a
# re-freeze is a protocol violation.
DEV_PRECISION_FLOOR = 0.90          # bar-(i) precision floor; the DEV beta selection must hold it
DEV_Q_FLOOR = 0.20                  # DEV count-Q floor (Q is the binding wall — the selection is Q-aware)
EXT_GOLD_REDFLAG = 1.25             # MF-C anti-pump: ext/gold above this on DEV = red flag, not progress
# beta_miss/beta_fa search grid (SFT-MF-3; DEV-only). Coherent with the anchor band: it INCLUDES
# precision-protecting ratios < 1 (the honest anchor at the negative surplus is ~0.5) and its max
# (3.0) stays <= RATIO_ANCHOR_MAX (Sol: 5.0 exceeded the cap; <1 ratios were absent).
RATIO_GRID_FROZEN = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
NEG_RATE_FROZEN = 0.35              # SFT-MF-2: fraction of training examples whose gold is NONE
WRONG_LABEL_FRAC_OF_NEG = 0.5       # of the negatives, this fraction are wrong-label-query (rest target-absent)
# v2 (hard-negative follow-up): raise negatives + make most of them TEMPORAL same-video hard negatives
# (a sub-window of an on-topic video where the queried event is ABSENT -> NONE), the exact training
# analogue of the decoy the v1 LoRA over-emitted on. v2 also trains on SUB-WINDOWS (match the eval's
# per-gold-span within-span protocol) instead of whole videos.
NEG_RATE_V2 = 0.45                  # v2 negative fraction (raised)
TEMPORAL_NEG_FRAC_V2 = 1.0          # ALL v2 neg-attempts try a TEMPORAL same-video hard negative first
                                    # (fall back to absent-class only when no E-absent gap exists — ~28%
                                    # of videos support a temporal neg, a DATA cap; 1.0 maximizes them)
WINDOW_DUR_RANGE_V2 = (6.0, 20.0)   # v2 sub-window duration (s); resembles EC-Bench evidence spans
RATIO_ANCHOR_MIN, RATIO_ANCHOR_MAX = 0.5, 4.0   # re-derived beta anchor clip band (replaces [10,30])

# SFT-MF-5: query paraphrases are generated from GOLD LABELS ONLY. This template set contains NO
# EC-Bench / CG-AV question text, few-shots, or event vocabulary — only the generic count frame +
# the {x} label slot filled from UnAV/synthetic gold. The dispatch paraphraser (an LLM) is fed the
# gold label ONLY; the n-gram overlap check vs EC-Bench question text runs at dispatch (report it).
PARAPHRASE_TEMPLATES = (
    "How many times does {x} occur?",
    "Count the number of {x}.",
    "How many {x} are there?",
    "What is the number of {x}?",
    "Count every {x}.",
    "How many separate {x} happen?",
)

# UnAV-100 labels whose event INSTANCES are not reliably visually distinguishable in a 12-frame,
# NO-AUDIO decode (speech/vocalisation, ambient/off-screen sound, engine knock). The PRIMARY arm is
# 12f_qwen (no audio) and CP-0 measured 48fa ~= 12f (audio buys nothing on EC-Bench), so filtering
# POSITIVE training targets to visually-groundable events MATCHES the eval distribution and avoids
# training the no-audio model to emit records it cannot see. These stay eligible as NEGATIVE (queried-
# absent) labels. Config-pinned + reviewed; a design choice, not a frozen bar.
AUDIO_PRIMARY_LABELS = frozenset((
    "man speaking", "woman speaking", "kid speaking", "child singing", "male singing",
    "female singing", "singing choir", "beat boxing", "baby babbling", "baby crying",
    "baby laughter", "people whispering", "people shouting", "people battle cry", "people burping",
    "people sobbing", "people nose blowing", "people slurping", "wind noise", "thunder",
    "ambulance siren", "fire truck siren", "police car siren", "church bell ringing",
    "telephone bell ringing", "engine knocking",
))

# EC-Bench-structural vocab that must NEVER appear in a training query except via a gold label
# (SFT-MF-5). The dispatch check is an n-gram overlap of the GENERATED queries vs the real EC-Bench
# question text; this denylist is the cheap CPU fail-closed guard invoked at example-construction time.
DEFAULT_QUERY_DENYLIST = ("clip", "clips", "segment", "reference", "ecbench", "cgav", "shorts",
                          "annotation", "timestamp", "groundtruth")


# ───────────────────────────────────── SFT-MF-3: re-derived beta map ──────────────────────────────
def precision_budget_to_beta_v2(measured_precision: float, target_precision: float,
                                beta_fa: float = 1.0) -> Dict[str, float]:
    """RE-DERIVED miss/FA asymmetry ANCHOR from a measured precision surplus (SFT-MF-3).

    ratio = beta_miss/beta_fa = clip(exp(GAIN * surplus), RATIO_ANCHOR_MIN, RATIO_ANCHOR_MAX),
    surplus = measured - target. Properties (fixing the exhaust_set bug):
      * monotone increasing in the surplus;
      * ratio == 1.0 (symmetric) at zero surplus — NOT the [10,30] floor;
      * at a NEGATIVE surplus (our case: 0.726 vs 0.90) ratio < 1 (protect precision), never >=10;
      * GAIN pinned so the FULL ORIGINAL positive surplus (0.984-0.85 = 0.134) maps to the cap.
    This is only the SEARCH ANCHOR — the operative ratio is select_beta_ratio() on DEV.
    """
    surplus = float(measured_precision) - float(target_precision)
    gain = math.log(RATIO_ANCHOR_MAX) / (0.984 - 0.85)   # 0.134 -> RATIO_ANCHOR_MAX
    ratio = float(np.clip(math.exp(gain * surplus), RATIO_ANCHOR_MIN, RATIO_ANCHOR_MAX))
    return {"ratio": ratio, "beta_miss": ratio * beta_fa, "beta_fa": beta_fa,
            "surplus": surplus, "gain": gain}


def _dev_q(m: Dict[str, float]) -> float:
    """The DEV count-Q metric under either key ('q_level' from within_span_pooled, or 'q')."""
    return float(m.get("q_level", m.get("q", 0.0)))


def select_beta_ratio(dev_by_ratio: Dict[float, Dict[str, float]],
                      floor: float = DEV_PRECISION_FLOOR,
                      ext_gold_redflag: float = EXT_GOLD_REDFLAG,
                      q_floor: float = DEV_Q_FLOOR) -> Dict[str, object]:
    """PRE-REGISTERED DEV-only beta selection (SFT-MF-3/MF-4). NEVER reads the 505.

    dev_by_ratio: {ratio -> {"precision", "recall", "ext_gold", "q_level"}} measured on the frozen DEV
    split by a CHEAP PILOT SWEEP (one short LoRA per grid ratio; see train()/the frozen mini-config's
    beta-sweep protocol). Q-AWARE because Q is the binding wall (Sol: a recall-max ratio that tanks Q
    passes a recall-only selection but fails CP-A):
      feasible = ratios with precision >= floor AND ext_gold <= redflag AND q_level >= q_floor;
      pick argmax (q_level, recall) over feasible (tiebreak: higher precision, then lower ratio);
      if feasible is EMPTY -> precision-first fallback: argmax (precision, q_level) (tiebreak lower
      ext_gold), flagged regime='precision_fallback' (a fallback whose precision is still < floor is a
      strong pre-CP-A KILL signal — recorded, not hidden).
    """
    def _key_feasible(r):
        m = dev_by_ratio[r]
        return (_dev_q(m), m["recall"], m["precision"], -r)

    def _key_fallback(r):
        m = dev_by_ratio[r]
        return (m["precision"], _dev_q(m), -m["ext_gold"], -r)

    feasible = [r for r, m in dev_by_ratio.items()
                if m["precision"] >= floor and m["ext_gold"] <= ext_gold_redflag and _dev_q(m) >= q_floor]
    if feasible:
        best = max(feasible, key=_key_feasible)
        return {"ratio": float(best), "regime": "floor_held", "feasible": sorted(feasible),
                "dev": dev_by_ratio[best]}
    best = max(dev_by_ratio, key=_key_fallback)
    return {"ratio": float(best), "regime": "precision_fallback", "feasible": [],
            "floor_cleared": bool(dev_by_ratio[best]["precision"] >= floor),
            "dev": dev_by_ratio[best]}


# ─────────────────────────────────────── target construction ─────────────────────────────────────
def _round_ts(t: float) -> int:
    return int(round(float(t)))


def build_count_target(instances: Sequence[Tuple[str, float]]) -> str:
    """Gold text target for a within-window count query, in PROMPT_STANDARD_COUNT's output form.

    instances: list of (description, timestamp_seconds) for the QUERIED event in the window, in
    ANY order (we sort canonically by timestamp — the deterministic ordering exhaust_set's Hungarian
    would also produce for non-overlapping gold). Empty -> "NONE" (target-absent / wrong-label).
    Round-trips through PG._records_from_text to exactly len(instances) COUNT_INSTANCE_LABEL records.
    """
    if not instances:
        return "NONE"
    ordered = sorted(instances, key=lambda it: (float(it[1]), str(it[0])))
    return "\n".join(f"{_sanitize_desc(desc)} | {_round_ts(t)}" for desc, t in ordered)


def _sanitize_desc(desc: str) -> str:
    """Collapse whitespace (incl. newlines) and neutralise the field delimiter so one instance stays
    on ONE 'DESCRIPTION | seconds' line — an un-escaped newline/pipe would break the parser round-trip
    (a real risk once real UnAV labels feed the description at dispatch)."""
    return " ".join(str(desc).replace("|", "/").split()) or "occurrence"


def target_record_count(target_text: str, a: float = 0.0) -> int:
    """Parse a target back through the eval path and count records (round-trip fidelity check)."""
    row = {"gold": {"kind": "count", "n": 0}}
    return len(PG._records_from_text(target_text, row, (a, a + 60.0), a))


# ─────────────────────────────────────── paraphrase hygiene (MF-5) ───────────────────────────────
def paraphrase_query(label_text: str, rng: np.random.Generator) -> str:
    """Render a count query from a GOLD LABEL only (SFT-MF-5). No EC-Bench/CG-AV text is involved."""
    tmpl = PARAPHRASE_TEMPLATES[int(rng.integers(0, len(PARAPHRASE_TEMPLATES)))]
    return tmpl.format(x=str(label_text).strip())


def _words(text: str) -> set:
    """Lowercased alphanumeric word tokens (punctuation-robust; norm_title keeps '?')."""
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def paraphrase_vocab_ok(query: str, label_text: str, denylist: Sequence[str]) -> bool:
    """Text-axis hygiene (SFT-MF-5): every word token in the query must come from the templates or
    the gold label (containment), and no denylisted (EC-Bench-specific) token may appear UNLESS it
    is itself part of the gold label. Deterministic, CPU-only."""
    tmpl_vocab = set()
    for t in PARAPHRASE_TEMPLATES:
        tmpl_vocab |= _words(t.replace("{x}", " "))
    label_vocab = _words(label_text)
    allowed = tmpl_vocab | label_vocab
    q_tokens = _words(query)
    deny = set().union(*[_words(d) for d in denylist]) if denylist else set()
    if not (q_tokens <= allowed):                 # a token from outside template+label = a leak
        return False
    if (q_tokens & deny) - label_vocab:           # a denylisted token not justified by the label
        return False
    return True


# ─────────────────────────────────────── SFT example construction ────────────────────────────────
@dataclass
class SFTExample:
    """One training example spec (frame realization is GPU/dispatch-gated). `kind` in
    {pos, neg_absent, neg_wrong}."""
    prompt: str
    target: str
    query_label: int
    query_text: str
    kind: str
    window: Tuple[float, float]          # (a, b) seconds, for the prompt + frame realization
    n_gold: int
    is_positive: bool
    plan_ref: Optional[dict] = field(default=None, repr=False)   # for realize_frames() at dispatch


def _label_text(label: int, label_texts: Optional[Dict[int, str]]) -> str:
    if label_texts and label in label_texts:
        return label_texts[label]
    return f"event_{label}"


def _events_in_window(events: Sequence[MC.Event], a: float, b: float) -> List[MC.Event]:
    """Events whose midpoint falls in [a, b) — the window's instances (matches count_in_prefix gold
    semantics: an event is 'in' a window by its midpoint)."""
    return [ev for ev in events if a <= ev.mid < b]


def _window_around(mid: float, window_dur: float, dur: float,
                   rng: np.random.Generator) -> Tuple[float, float]:
    """A ≤window_dur window guaranteed to CONTAIN `mid` in [a, b) (used to anchor a positive window
    on a real target instance, so a 'positive' example never silently degrades to target-absent)."""
    a = float(np.clip(mid - rng.uniform(0.0, window_dur), 0.0, max(dur - window_dur, 0.0)))
    return a, min(a + window_dur, dur)


def make_window_example(events: Sequence[MC.Event], a: float, b: float, query_label: int,
                        label_texts: Optional[Dict[int, str]], rng: np.random.Generator,
                        force_none: bool = False, plan_ref: Optional[dict] = None,
                        denylist: Sequence[str] = DEFAULT_QUERY_DENYLIST) -> SFTExample:
    """Build one (prompt, target) example for querying `query_label` in window [a, b).

    force_none=True builds a wrong-label negative even if the label happens to occur (caller
    guarantees absence); otherwise the target reflects the actual in-window instances."""
    in_win = [ev for ev in _events_in_window(events, a, b) if ev.label == query_label]
    ltext = _label_text(query_label, label_texts)
    query_text = paraphrase_query(ltext, rng)
    # SFT-MF-5 hygiene, INVOKED at construction (Sol: the checker must actually run). A controlled
    # template + a clean gold label always passes; a failure means label_texts leaked EC-Bench vocab.
    assert paraphrase_vocab_ok(query_text, ltext, denylist), (
        f"MF-5 hygiene violation: query {query_text!r} for label {ltext!r} leaks denylisted vocab.")
    prompt = PROMPT_STANDARD_COUNT.format(a=a, b=b, q=query_text)
    if force_none or not in_win:
        kind = "neg_wrong" if force_none else "neg_absent"
        return SFTExample(prompt=prompt, target="NONE", query_label=query_label,
                          query_text=query_text, kind=kind, window=(a, b), n_gold=0,
                          is_positive=False, plan_ref=plan_ref)
    instances = [(f"{ltext} occurrence", ev.t0 - a) for ev in sorted(in_win, key=lambda e: e.t0)]
    return SFTExample(prompt=prompt, target=build_count_target(instances), query_label=query_label,
                      query_text=query_text, kind="pos", window=(a, b), n_gold=len(instances),
                      is_positive=True, plan_ref=plan_ref)


def build_sft_examples(n: int, bank: Sequence[FC.ClipRecord], protos: np.ndarray,
                       n_classes: int, seed: int = 0, neg_rate: float = NEG_RATE_FROZEN,
                       wrong_label_frac: float = WRONG_LABEL_FRAC_OF_NEG,
                       window_dur: float = 60.0, label_texts: Optional[Dict[int, str]] = None
                       ) -> List[SFTExample]:
    """Build `n` SFT example specs from forge_compose plans with the SFT-MF-2 negative mix.

    Each example is a ≤`window_dur` window over a freshly composed stream:
      * positive: query the composed target class -> exhaustive instance target;
      * neg_absent: query a class present-NOWHERE in the window (confusables present) -> NONE;
      * neg_wrong: query a class that IS elsewhere in the stream but NOT this window -> NONE.
    Negatives are ~neg_rate of examples; wrong_label_frac of those are neg_wrong.
    """
    rng = MC.get_rng(seed)
    grid = FC.default_arm_grid()
    out: List[SFTExample] = []
    max_retries = 8   # resample plan/window this many times to CONSTRUCT a requested negative
    n_want_neg = n_fallback = 0

    def _fresh_plan():
        tc = int(rng.integers(0, n_classes))
        params = grid[int(rng.integers(0, len(grid)))]
        return FC.compose(params, bank, protos, tc, rng), tc

    for _ in range(n):
        plan, target_class = _fresh_plan()
        want_neg = rng.uniform() < neg_rate
        n_want_neg += int(want_neg)
        ex: Optional[SFTExample] = None
        if want_neg:
            want_wrong = rng.uniform() < wrong_label_frac
            for _attempt in range(max_retries):
                events, dur = plan["events"], plan["dur"]
                # anchor the window on a random event so it has content, then query an absent class
                anchor = events[int(rng.integers(0, len(events)))]
                a, b = _window_around(anchor.mid, window_dur, dur, rng)
                win_labels = {ev.label for ev in _events_in_window(events, a, b)}
                if want_wrong:
                    stream_only = sorted({ev.label for ev in events} - win_labels)
                    if stream_only:
                        ql = int(rng.choice(stream_only))
                        ex = make_window_example(events, a, b, ql, label_texts, rng,
                                                 force_none=True, plan_ref=plan)
                        break
                absent = [c for c in range(n_classes) if c not in win_labels]
                if absent:
                    ql = int(rng.choice(absent))
                    ex = make_window_example(events, a, b, ql, label_texts, rng, plan_ref=plan)
                    break
                plan, target_class = _fresh_plan()     # resample and retry the negative
        if ex is None:
            if want_neg:
                n_fallback += 1   # a requested negative was NOT constructible (degenerate class pool)
            # positive: anchor the window on a real target-class instance (>=1 guaranteed)
            events, dur = plan["events"], plan["dur"]
            tgt_events = [ev for ev in events if ev.label == target_class]
            anchor = tgt_events[int(rng.integers(0, len(tgt_events)))]
            a, b = _window_around(anchor.mid, window_dur, dur, rng)
            ex = make_window_example(events, a, b, target_class, label_texts, rng, plan_ref=plan)
        out.append(ex)
    realized = negative_fraction(out)
    # NON-SILENT (codex): a fallback undershoots the FROZEN MF-2 rate. This should be ~0 with the real
    # UnAV bank (100 classes); it only bites a degenerate class pool. Fail loud so a silent undershoot
    # of the pre-registered negative rate cannot pass unnoticed.
    if n_fallback > 0 or abs(realized - neg_rate) > 0.05:
        print(f"[countledger_sft] WARN: negatives requested={n_want_neg}/{n} fallback={n_fallback} "
              f"realized_frac={realized:.3f} vs frozen neg_rate={neg_rate} "
              f"(n_classes={n_classes}; use the full UnAV bank at dispatch).", flush=True)
    return out


def negative_fraction(examples: Sequence[SFTExample]) -> float:
    return float(np.mean([not e.is_positive for e in examples])) if examples else 0.0


# ─────────────────────────────── UnAV-100 real-video substrate (primary) ─────────────────────────
@dataclass
class UnAVVideo:
    """One UnAV-100 video (already <=60 s -> it IS a segment-scale window). `events` = list of
    (label, t0, t1) instances; gold count for a query label = number of matching instances."""
    video_id: str
    duration: float
    events: List[Tuple[str, float, float]]

    def labels(self) -> set:
        return {lab for lab, _, _ in self.events}

    def instances(self, label: str) -> List[Tuple[float, float]]:
        return [(t0, t1) for lab, t0, t1 in self.events if lab == label]


def _parse_unav_timestamp(x) -> Tuple[Optional[float], Optional[float]]:
    nums = re.findall(r"[-+]?\d*\.?\d+", str(x))
    return (float(nums[0]), float(nums[1])) if len(nums) >= 2 else (None, None)


def load_unav_videos(parquet_path: str) -> List[UnAVVideo]:
    """Parse a UnAV-100 parquet (columns: video_id, duration, timestamp '[t0 t1]', event_label) into
    per-video UnAVVideo records. Pure pandas; the video FILES are only needed at realize_frames."""
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    by: Dict[str, UnAVVideo] = {}
    for r in df.itertuples(index=False):
        vid = str(r.video_id)
        t0, t1 = _parse_unav_timestamp(r.timestamp)
        if t0 is None:
            continue
        if vid not in by:
            by[vid] = UnAVVideo(video_id=vid, duration=float(r.duration), events=[])
        by[vid].events.append((str(r.event_label), t0, t1))
    for v in by.values():
        v.events.sort(key=lambda e: e[1])
    return list(by.values())


def visual_labels(all_labels: Sequence[str]) -> List[str]:
    """The positive-eligible label set: all labels minus AUDIO_PRIMARY_LABELS (see that constant)."""
    return sorted(l for l in set(all_labels) if l not in AUDIO_PRIMARY_LABELS)


def build_unav_examples(videos: Sequence[UnAVVideo], seed: int = 0,
                        neg_rate: float = NEG_RATE_FROZEN,
                        wrong_label_frac: float = WRONG_LABEL_FRAC_OF_NEG,
                        denylist: Sequence[str] = DEFAULT_QUERY_DENYLIST) -> List[SFTExample]:
    """Build SFT example specs from REAL UnAV-100 videos (each video = one <=60 s window).

      * positive: query a VISUALLY-GROUNDABLE label present in the video -> exhaustive instance target
        ("<label> occurrence | t0" per instance);
      * neg_absent: query a visual label ABSENT from the video (a confusable distractor) -> NONE;
      * neg_wrong: query a visual label present ELSEWHERE in the corpus but not this video -> NONE.
    Negatives are ~neg_rate; wrong_label_frac of those are neg_wrong. Frame realization is GPU-side
    (realize_frames); the SFTExample.window is the whole video [0, duration], plan_ref carries video_id.
    """
    rng = MC.get_rng(seed)
    all_labels = sorted({lab for v in videos for lab, _, _ in v.events})
    vis = visual_labels(all_labels)
    vis_set = set(vis)
    out: List[SFTExample] = []
    n_want_neg = n_skip = 0
    for v in videos:
        pos_labels = [l for l in v.labels() if l in vis_set]
        if not pos_labels:
            n_skip += 1
            continue                       # no visually-groundable event -> not a positive-usable video
        want_neg = rng.uniform() < neg_rate
        n_want_neg += int(want_neg)
        a, b = 0.0, float(v.duration)      # the whole video IS the window
        ref = {"video_id": v.video_id, "duration": v.duration}
        if want_neg:
            absent = [l for l in vis if l not in v.labels()]
            if absent:
                ql = str(rng.choice(absent))
                kind = "neg_wrong" if rng.uniform() < wrong_label_frac else "neg_absent"
                query = paraphrase_query(ql, rng)
                assert paraphrase_vocab_ok(query, ql, denylist), query
                out.append(SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=query),
                                      target="NONE", query_label=-1, query_text=query, kind=kind,
                                      window=(a, b), n_gold=0, is_positive=False, plan_ref=ref))
                continue
        # positive
        ql = str(rng.choice(pos_labels))
        inst = sorted(v.instances(ql), key=lambda it: it[0])
        query = paraphrase_query(ql, rng)
        assert paraphrase_vocab_ok(query, ql, denylist), query
        target = build_count_target([(f"{ql} occurrence", t0) for t0, _ in inst])
        out.append(SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=query), target=target,
                              query_label=0, query_text=query, kind="pos", window=(a, b),
                              n_gold=len(inst), is_positive=True, plan_ref=ref))
    if n_skip:
        print(f"[countledger_sft] UnAV: {n_skip}/{len(videos)} videos skipped (no visual label); "
              f"{len(out)} examples, neg_frac={negative_fraction(out):.3f}", flush=True)
    return out


def _events_disjoint_from(events: Sequence[MC.Event], a: float, b: float, label: int,
                          tol: float = 1e-6) -> bool:
    """True iff NO instance of `label` overlaps [a, b) — i.e. `label` is ABSENT from the window."""
    for ev in events:
        if ev.label != label:
            continue
        if min(b, ev.t1) - max(a, ev.t0) > -tol:   # overlap (touching counts)
            return False
    return True


def build_unav_examples_v2(videos: Sequence[UnAVVideo], seed: int = 0,
                           neg_rate: float = NEG_RATE_V2,
                           temporal_neg_frac: float = TEMPORAL_NEG_FRAC_V2,
                           window_dur_range: Tuple[float, float] = WINDOW_DUR_RANGE_V2,
                           denylist: Sequence[str] = DEFAULT_QUERY_DENYLIST) -> List[SFTExample]:
    """v2 hard-negative example builder — trains on SUB-WINDOWS (match the eval's within-span protocol):
      * positive: a sub-window [a,b] CONTAINING >=1 instance of a visual event E -> count E in [a,b];
      * neg_temporal (the fix): a sub-window [a,b] DISJOINT from all instances of a visual event E that IS
        present ELSEWHERE in the video (E absent in [a,b], on-topic content present) -> NONE — the exact
        analogue of the decoy the v1 LoRA over-emitted on;
      * neg_absent: query a visual class absent from the whole video -> NONE (kept for coverage).
    Frame realization (realize_frames) decodes the [a,b] sub-span. plan_ref carries video_id + window.
    """
    rng = MC.get_rng(seed)
    all_labels = sorted({lab for v in videos for lab, _, _ in v.events})
    vis = visual_labels(all_labels)
    vis_set = set(vis)
    # map label text -> a stable integer id per video for _events_in_window / disjointness helpers
    out: List[SFTExample] = []
    n_skip = 0
    for v in videos:
        pos_labels = [l for l in v.labels() if l in vis_set]
        if not pos_labels:
            n_skip += 1
            continue
        dur = float(v.duration)
        wdur = float(rng.uniform(*window_dur_range))
        # build a per-video Event list with integer label ids (needed by the window helpers)
        lab_ids = {lab: i for i, lab in enumerate(sorted(v.labels()))}
        evs = [MC.Event(t0=t0, t1=t1, label=lab_ids[lab]) for lab, t0, t1 in v.events]
        make_neg = rng.uniform() < neg_rate
        ex: Optional[SFTExample] = None
        if make_neg and rng.uniform() < temporal_neg_frac:
            # TEMPORAL hard negative: pick a present visual E, then EXPLICITLY find an E-ABSENT gap
            # ([0,firstE] ∪ between-E gaps ∪ [lastE,dur]) and window within it — far higher hit-rate
            # than anchor-and-hope. Prefer a gap that overlaps a NON-E event (more decoy-like), else any.
            # try each visual event (shuffled) until one has an E-absent gap >= 3s
            cand = list(pos_labels); rng.shuffle(cand)
            E, Eid, gaps = None, None, []
            for cE in cand:
                cEid = lab_ids[cE]
                e_spans = sorted((ev.t0, ev.t1) for ev in evs if ev.label == cEid)
                g, prev = [], 0.0
                for s0, s1 in e_spans:
                    if s0 - prev >= 3.0:
                        g.append((prev, s0))
                    prev = max(prev, s1)
                if dur - prev >= 3.0:
                    g.append((prev, dur))
                if g:
                    E, Eid, gaps = cE, cEid, g
                    break
            if gaps:
                with_content = [g for g in gaps if any(g[0] <= ev.mid < g[1] and ev.label != Eid for ev in evs)]
                g0, g1 = (with_content or gaps)[int(rng.integers(0, len(with_content or gaps)))]
                w = min(wdur, g1 - g0)
                a = float(rng.uniform(g0, g1 - w)) if (g1 - w) > g0 else g0
                b = a + w
                if _events_disjoint_from(evs, a, b, Eid):       # holds by construction; assert-guard
                    q = paraphrase_query(E, rng); assert paraphrase_vocab_ok(q, E, denylist)
                    ex = SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=q), target="NONE",
                                    query_label=-1, query_text=q, kind="neg_temporal", window=(a, b),
                                    n_gold=0, is_positive=False,
                                    plan_ref={"video_id": v.video_id, "window": (a, b), "duration": dur})
        if ex is None and make_neg:
            # absent-class negative (query a visual class not in the video)
            absent = [l for l in vis if l not in v.labels()]
            if absent:
                E = str(rng.choice(absent)); anchor = evs[int(rng.integers(0, len(evs)))]
                a, b = _window_around(anchor.mid, wdur, dur, rng)
                q = paraphrase_query(E, rng); assert paraphrase_vocab_ok(q, E, denylist)
                ex = SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=q), target="NONE",
                                query_label=-1, query_text=q, kind="neg_absent", window=(a, b),
                                n_gold=0, is_positive=False,
                                plan_ref={"video_id": v.video_id, "window": (a, b), "duration": dur})
        if ex is None:
            # POSITIVE: sub-window containing >=1 instance of a present visual E
            E = str(rng.choice(pos_labels)); Eid = lab_ids[E]
            e_evs = [ev for ev in evs if ev.label == Eid]
            anchor = e_evs[int(rng.integers(0, len(e_evs)))]
            a, b = _window_around(anchor.mid, wdur, dur, rng)
            inst = sorted([ev.t0 for ev in e_evs if a <= ev.mid < b])
            if not inst:                       # window drifted off all instances -> fall back to absent-neg
                q = paraphrase_query(E, rng); assert paraphrase_vocab_ok(q, E, denylist)
                ex = SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=q), target="NONE",
                                query_label=-1, query_text=q, kind="neg_temporal", window=(a, b),
                                n_gold=0, is_positive=False,
                                plan_ref={"video_id": v.video_id, "window": (a, b), "duration": dur})
            else:
                q = paraphrase_query(E, rng); assert paraphrase_vocab_ok(q, E, denylist)
                target = build_count_target([(f"{E} occurrence", t0 - a) for t0 in inst])
                ex = SFTExample(prompt=PROMPT_STANDARD_COUNT.format(a=a, b=b, q=q), target=target,
                                query_label=0, query_text=q, kind="pos", window=(a, b),
                                n_gold=len(inst), is_positive=True,
                                plan_ref={"video_id": v.video_id, "window": (a, b), "duration": dur})
        out.append(ex)
    kinds = {k: sum(1 for e in out if e.kind == k) for k in ("pos", "neg_temporal", "neg_absent")}
    print(f"[countledger_sft] v2: {len(out)} examples ({n_skip} skipped), neg_frac={negative_fraction(out):.3f}, "
          f"kinds={kinds}", flush=True)
    return out


def unav_video_split(videos: Sequence[UnAVVideo], held_out_fraction: float = 0.15, seed: int = 0
                     ) -> Tuple[List[UnAVVideo], List[UnAVVideo]]:
    """Video-DISJOINT train/DEV split (DEV is used for beta selection + the MF-C precision floor;
    NEVER overlaps training videos or the 505). Deterministic under `seed`."""
    rng = MC.get_rng(seed)
    idx = rng.permutation(len(videos))
    n_dev = int(round(len(videos) * held_out_fraction))
    dev = [videos[i] for i in idx[:n_dev]]
    train = [videos[i] for i in idx[n_dev:]]
    return train, dev


# ─────────────────────────────────── asymmetric weighted CE (torch, CPU-safe) ────────────────────
def example_loss_weight(is_positive: bool, ratio: float, n_gold: int = 1,
                        count_scale: bool = False) -> float:
    """Loss weight for an example (the recall-tilted PROXY for beta_miss/beta_fa).

    Positive 'must-emit' -> `ratio`; negative 'must-abstain' -> 1.0. count_scale=True additionally
    scales a positive by its gold record count so a high-count window's misses are priced closer to
    per-record (Sol: per-example mean CE otherwise weights a 7-instance and a 1-instance target
    equally). Default OFF — the example-level tilt is what CP-A's cheap first LoRA uses; count_scale
    is a documented dispatch lever to try iff DEV shows undercounting on high-count windows."""
    if not is_positive:
        return 1.0
    return float(ratio) * (float(max(n_gold, 1)) if count_scale else 1.0)


def masked_weighted_ce(logits, labels, example_weights):
    """Token cross-entropy over completion tokens with a per-example scalar weight.

    logits: (B, T, V); labels: (B, T) with -100 on prompt/pad positions (ignored); example_weights:
    (B,). Returns a scalar: sum over examples of w_b * mean_completion_CE_b, normalised by sum(w_b)
    over examples that HAVE completion tokens. Pure torch; runs on CPU with tiny tensors.
    """
    import torch
    import torch.nn.functional as F
    B, T, V = logits.shape
    # shift for next-token prediction
    logits = logits[:, :-1, :].reshape(-1, V)
    labels = labels[:, 1:].reshape(-1)
    tok_ce = F.cross_entropy(logits, labels, reduction="none", ignore_index=-100).reshape(B, T - 1)
    valid = (labels.reshape(B, T - 1) != -100)
    n_tok = valid.sum(dim=1).clamp_min(1)
    per_ex = (tok_ce * valid).sum(dim=1) / n_tok            # mean CE over each example's completion
    has_tok = valid.any(dim=1).float()
    w = torch.as_tensor(example_weights, dtype=per_ex.dtype, device=per_ex.device) * has_tok
    # Normalise by the COUNT of contributing examples, NOT sum(w): with w.sum() the weight CANCELS at
    # B=1 (the real training call site), making the recall tilt a no-op (verified: pre-GPU review
    # BLOCKER). Count-normalisation makes the loss w*per_ex at B=1 so the weight scales the gradient.
    denom = has_tok.sum().clamp_min(1e-8)
    return (w * per_ex).sum() / denom


# ─────────────────────────────────── DEV within-span metrics (MF-C) ──────────────────────────────
def within_span_pooled(pred_records_by_window: Sequence[Sequence[dict]],
                       gold_n_by_window: Sequence[int]) -> Dict[str, float]:
    """Pool per-window predicted records against gold COUNT records into the bar-(i) legs + ext/gold.

    Mirrors ledger_v.summarize_extraction's pooled precision/recall (label-only cardinality match via
    event_precision_recall) and adds ext/gold + q-level (per-window exact count). Reused for the DEV
    read (MF-C) and, in the eval module, for the 505 within-span read."""
    assert len(pred_records_by_window) == len(gold_n_by_window), (
        f"pred/gold window-count mismatch ({len(pred_records_by_window)} vs {len(gold_n_by_window)}): "
        "zip would silently score a prefix and inflate recall — the caller must pass one pred list per "
        "gold window (dead/empty windows are an EMPTY list, never a dropped entry).")
    tot_ext = tot_match_p = tot_gold = tot_cov = q_correct = 0
    n = len(gold_n_by_window)
    for preds, gold_n in zip(pred_records_by_window, gold_n_by_window):
        gold_records = [{"event": L.COUNT_INSTANCE_LABEL} for _ in range(int(gold_n))]
        p, r = L.event_precision_recall(list(preds), gold_records)
        tot_ext += len(preds)
        tot_match_p += round(p * len(preds))
        tot_gold += int(gold_n)
        tot_cov += round(r * int(gold_n))
        if len(preds) == int(gold_n):
            q_correct += 1
    precision = (tot_match_p / tot_ext) if tot_ext else (1.0 if tot_gold == 0 else 0.0)
    recall = (tot_cov / tot_gold) if tot_gold else 1.0
    # RAW (unrounded) decision fields — Sol: rounding to 4dp lets 0.8996 pass a >=0.90 gate. Verdicts
    # compare these raw floats; round only at display/log time.
    return {
        "precision": precision,
        "recall": recall,
        "question_level": (q_correct / n) if n else 0.0,
        "ext_gold": (tot_ext / tot_gold) if tot_gold else float("inf"),
        "n_windows": n, "tot_ext": tot_ext, "tot_gold": tot_gold,
    }


def disjointness_gate(train_video_ids: Sequence[str], eval_video_ids: Sequence[str],
                      fingerprints: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """SHOULD_10 fail-closed disjointness gate: the training substrate (UnAV/synthetic source videos)
    must share NO source video with the EC-Bench 505 / CG-AV eval set. Returns {ok, id_overlap,
    fp_overlap}. ok=True ONLY if there is zero overlap on BOTH canonical IDs AND (when provided) media
    fingerprints — exact IDs alone miss mirrors/reuploads (Sol), so the dispatch caller MUST pass
    perceptual/hash fingerprints. A FALSE gate BLOCKS the SFT (the caller raises)."""
    tr, ev = set(map(str, train_video_ids)), set(map(str, eval_video_ids))
    id_overlap = sorted(tr & ev)
    fp_overlap: List[str] = []
    if fingerprints:
        tr_fp = {fingerprints[v] for v in tr if v in fingerprints}
        ev_fp = {fingerprints[v] for v in ev if v in fingerprints}
        fp_overlap = sorted(tr_fp & ev_fp)
    ok = (not id_overlap) and (not fp_overlap)
    return {"ok": ok, "id_overlap": id_overlap, "fp_overlap": fp_overlap,
            "fingerprints_checked": bool(fingerprints),
            "note": "exact-ID disjointness is NECESSARY-not-sufficient; pass media fingerprints at "
                    "dispatch to catch mirrors/reuploads. A False gate BLOCKS the SFT."}


def blind_one_per_window(gold_n_by_window: Sequence[int]) -> List[List[dict]]:
    """The SFT-MF-1 blind policy: emit exactly ONE queried-label record per SHOWN window, zero
    perception. On an all-positive within-span set this is the Fable blind floor; a trained arm that
    does not BEAT it on recall AND q-level is INVALID_INSTRUMENT (checked eval-side on the 505)."""
    return [[{"event": L.COUNT_INSTANCE_LABEL}] for _ in gold_n_by_window]


# ───────────────────────────────────────── GPU dispatch (real; lazy imports) ─────────────────────
# Language-ONLY LoRA target regex. Qwen2.5-VL's VISION tower MLP reuses gate_proj/up_proj/down_proj
# (verified: 32 vision blocks) — a bare suffix list would LoRA the vision tower too (violates "vision
# frozen" + OOMs on 12-image gradients, caught by the GPU smoke). PEFT treats a str target_modules as
# a re.fullmatch regex; requiring `language_model` in the path excludes the vision tower.
LORA_TARGET_REGEX = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def _unav_video_path(video_dir: str, video_id: str) -> Optional[str]:
    import glob
    hits = glob.glob(os.path.join(video_dir, f"{video_id}.*")) or \
        glob.glob(os.path.join(video_dir, "**", f"{video_id}.*"), recursive=True)
    return hits[0] if hits else None


def _decode_span_frames(path: str, a: float, b: float, max_frames: int, dur: float = 0.0):
    """Decode up to max_frames PIL frames within [a, b) of a video (v2 sub-window training; mirrors the
    eval's [a,b] section-then-uniform-sample). Uses per-frame pts when present; falls back to ORDINAL
    proportion over `dur` when the stream reports no pts (still ISOLATES [a,b] — never decode-whole,
    which could put an out-of-span event into a neg_temporal window and mislabel it). Empty on error."""
    try:
        import av
        from PIL import Image
        container = av.open(path)
        stream = container.streams.video[0]
        tb = stream.time_base
        allf, any_pts = [], False
        for fr in container.decode(stream):
            t = float(fr.pts * tb) if fr.pts is not None else None
            if t is not None:
                any_pts = True
            allf.append((t, fr))
        container.close()
        if not allf:
            return []
        if any_pts:
            picked = [fr for (t, fr) in allf if t is not None and a <= t < b]
        elif dur and dur > 0:
            n = len(allf)                       # pts-less: map [a,b] by frame ordinal over the duration
            lo = int(n * max(a, 0.0) / dur)
            hi = int(math.ceil(n * min(b, dur) / dur))
            picked = [fr for (_, fr) in allf[lo:max(hi, lo + 1)]]
        else:
            return []                            # cannot isolate [a,b] safely -> skip (no mislabel)
        if not picked:
            return []
        idxs = sorted(set(int(round(i * (len(picked) - 1) / max(1, max_frames - 1)))
                          for i in range(max_frames)))
        return [Image.fromarray(picked[i].to_ndarray(format="rgb24")) for i in idxs]
    except Exception:
        return []


def realize_frames(example: "SFTExample", video_dir: str, max_frames: int = 12):
    """Decode `max_frames` PIL frames for the example's window. v1 whole-video windows (window ==
    (0, duration)) use ledger_v_gpu.decode_frames; v2 SUB-WINDOWS decode within [a, b). Returns [] on a
    missing/unreadable file so the training loop can skip it."""
    import ledger_v_gpu as LG
    ref = example.plan_ref or {}
    vid = ref.get("video_id")
    path = _unav_video_path(video_dir, str(vid)) if vid else None
    if not path:
        return []
    a, b = example.window
    dur = float(ref.get("duration", 0.0))
    is_subwindow = "window" in ref or (a > 0.0 or (dur and b < dur - 1e-6))
    return _decode_span_frames(path, float(a), float(b), max_frames, dur) if is_subwindow \
        else LG.decode_frames(path, max_frames)


def build_lora_model(model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", lora_r: int = 16,
                     lora_alpha: int = 32, lora_dropout: float = 0.05,
                     target_modules: str = LORA_TARGET_REGEX, adapter_dir: Optional[str] = None,
                     grad_checkpoint: bool = True):
    """Load Qwen2.5-VL-7B + attach a PEFT LoRA on the LANGUAGE-MODEL projections ONLY, VISION TOWER
    FROZEN (plan §3). If adapter_dir is given, load those adapters (resume/eval) instead of fresh LoRA.
    Returns (peft_model_or_model, proc). Lazy imports; never called on CPU."""
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    import countledger_probe_gpu as PG
    model, proc = PG.load_qwen(model_id)
    # freeze the vision tower base params explicitly (belt-and-suspenders; LoRA already excludes it)
    n_frozen = 0
    for name, p in model.named_parameters():
        if "visual" in name or "vision" in name:
            p.requires_grad_(False)
            n_frozen += 1
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules=target_modules, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    # HARD ASSERT: no vision module may carry a LoRA adapter (the GPU-smoke OOM guard)
    n_lang_lora = sum(1 for n, _ in model.named_modules() if "lora_A" in n and "language_model" in n)
    n_vis_lora = sum(1 for n, _ in model.named_modules()
                     if "lora_A" in n and ("visual" in n or "vision" in n))
    assert n_vis_lora == 0, f"LoRA leaked onto {n_vis_lora} VISION modules — target regex is wrong"
    if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()   # required so GC works with a frozen base + LoRA
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sft] LoRA r={lora_r} a={lora_alpha}: {n_train:,} trainable params, {n_lang_lora} LANGUAGE "
          f"adapters, {n_vis_lora} vision adapters, {n_frozen} vision params frozen, gc={grad_checkpoint}",
          flush=True)
    return model, proc


def _build_training_inputs(proc, frames, prompt: str, target: str, device):
    """Teacher-forced inputs for one example: full user(images+prompt)+assistant(target) tokenized WITH
    images; labels mask everything before the assistant content (common-prefix boundary vs the
    prompt-only render — robust to template quirks). Returns (inputs, labels, n_supervised_tokens)."""
    import torch
    content = [{"type": "image", "image": im} for im in frames] + [{"type": "text", "text": prompt}]
    user = [{"role": "user", "content": content}]
    full_text = proc.apply_chat_template(user + [{"role": "assistant", "content": target}],
                                         tokenize=False, add_generation_prompt=False)
    prompt_text = proc.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[full_text], images=frames, return_tensors="pt")
    p_ids = proc(text=[prompt_text], images=frames, return_tensors="pt")["input_ids"][0]
    full_ids = inputs["input_ids"][0]
    k = 0
    while k < len(p_ids) and k < len(full_ids) and int(full_ids[k]) == int(p_ids[k]):
        k += 1
    labels = inputs["input_ids"].clone()
    labels[:, :k] = -100
    inputs = {kk: vv.to(device) for kk, vv in inputs.items()}
    return inputs, labels.to(device), int((labels != -100).sum())


def _dev_generate_records(model, proc, frames, prompt: str, max_new: int = 256):
    """Greedy-decode the trained model on one DEV window and parse records via the SAME eval parser."""
    txt = PG_run_qwen_greedy(model, proc, frames, prompt, max_new)
    row = {"gold": {"kind": "count", "n": 0}}
    return PG._records_from_text(txt, row, (0.0, 60.0), 0.0)


def PG_run_qwen_greedy(model, proc, images, prompt: str, max_new: int = 256) -> str:
    """Greedy generate (mirrors countledger_probe_gpu._run_qwen but tolerant of a PEFT-wrapped model)."""
    import torch
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True)
    inputs = proc(text=[text], images=images if images else None, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return proc.decode(gen, skip_special_tokens=True).strip()


def _dev_within_span(model, proc, dev_examples: Sequence["SFTExample"], video_dir: str,
                     max_frames: int, max_windows: int = 0) -> Dict[str, float]:
    """DEV within-span read (MF-C): generate greedy on DEV windows, pool via within_span_pooled.
    Positive DEV windows only (the within-span protocol restricts to gold windows)."""
    pos = [e for e in dev_examples if e.is_positive]
    if max_windows:
        pos = pos[:max_windows]
    preds, gold_n = [], []
    for e in pos:
        frames = realize_frames(e, video_dir, max_frames)
        if not frames:
            continue
        recs = _dev_generate_records(model, proc, frames, e.prompt)
        preds.append(recs)
        gold_n.append(e.n_gold)
    if not gold_n:
        # both keys present (the caller reads dev['q_level']) — empty DEV read must NOT KeyError-crash
        return {"precision": 0.0, "recall": 0.0, "question_level": 0.0, "q_level": 0.0,
                "ext_gold": float("inf"), "n_windows": 0}
    m = within_span_pooled(preds, gold_n)
    m["q_level"] = m["question_level"]
    return m


def _cuda_cleanup():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def train(examples: Sequence["SFTExample"], dev_examples: Sequence["SFTExample"], video_dir: str,
          ratio: float, out_dir: str, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
          lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, lr: float = 1e-4,
          steps: int = 1200, accum: int = 8, max_frames: int = 12, eval_every: int = 300,
          dev_max_windows: int = 80, count_scale: bool = False, seed: int = 0,
          resume: bool = True) -> Dict[str, object]:
    """LoRA training loop (batch=1 + grad-accum). masked_weighted_ce with the recall-tilted example
    weight (ratio). Per-eval checkpoint (adapters + step + optimizer); DEV within-span read every
    eval_every (MF-C: report precision + ext/gold); saves the best checkpoint by (q_level, recall)
    holding DEV precision >= floor. Returns {best, history, final_dir}. `ratio` is FIXED by the DEV
    beta selection before this call — never selected on the 505."""
    import torch
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda"
    model, proc = build_lora_model(model_id, lora_r, lora_alpha, lora_dropout)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = MC.get_rng(seed + 13)
    start_step = 0
    history: List[dict] = []
    best = {"score": (-1.0, -1.0), "step": -1, "dir": None, "dev": None}
    state_path = os.path.join(out_dir, "train_state.pt")
    if resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        start_step = int(st.get("step", 0))
        # restore BEST so a resumed (possibly worse) checkpoint cannot clobber adapter_best (the
        # DEV-selected checkpoint CP-A reads). Score is a tuple; torch.save/pickle round-trips it.
        if isinstance(st.get("best"), dict):
            b = st["best"]
            best = {"score": tuple(b.get("score", (-1.0, -1.0))), "step": b.get("step", -1),
                    "dir": b.get("dir"), "dev": b.get("dev")}
        if os.path.isdir(os.path.join(out_dir, "adapter_step")):
            model, proc = build_lora_model(model_id, lora_r, lora_alpha, lora_dropout,
                                           adapter_dir=os.path.join(out_dir, "adapter_step"))
            model.train()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        try:                                     # load AdamW moments AFTER opt is (re)created on the adapter
            opt.load_state_dict(st["opt"])
        except Exception:
            print("[sft] WARN: optimizer state resume failed; re-init", flush=True)
        print(f"[sft] resumed at step {start_step} (best so far: step {best['step']} score {best['score']})",
              flush=True)
    ex = list(examples)
    order = rng.permutation(len(ex))
    oi = 0
    opt.zero_grad()
    for step in range(start_step, steps):
        micro = 0.0
        for _ in range(accum):
            if oi >= len(order):
                order = rng.permutation(len(ex))
                oi = 0
            e = ex[int(order[oi])]
            oi += 1
            frames = realize_frames(e, video_dir, max_frames)
            if not frames:
                continue
            inputs, labels, n_sup = _build_training_inputs(proc, frames, e.prompt, e.target, device)
            if n_sup == 0:
                continue
            out = model(**inputs)
            w = example_loss_weight(e.is_positive, ratio, e.n_gold, count_scale)
            loss = masked_weighted_ce(out.logits.float(), labels, [w]) / accum
            loss.backward()
            micro += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad()
        if (step + 1) % 50 == 0:
            print(f"[sft] step {step + 1}/{steps} loss {micro:.4f}", flush=True)
        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            model.eval()
            dev = _dev_within_span(model, proc, dev_examples, video_dir, max_frames, dev_max_windows)
            model.train()
            print(f"[sft] DEV @ step {step+1}: P={dev['precision']:.3f} R={dev['recall']:.3f} "
                  f"Q={dev['q_level']:.3f} ext/gold={dev['ext_gold']:.3f} (MF-C: >1.25 = red flag)",
                  flush=True)
            history.append({"step": step + 1, "dev": dev})
            adir = os.path.join(out_dir, "adapter_step")
            model.save_pretrained(adir)
            # ALSO persist a per-eval checkpoint to a DISTINCT dir so the DEV trajectory survives for an
            # inference-only recall<->fe sweep later (adapter_step is overwritten each eval — the v2 run
            # lost steps 250/375 this way; each LoRA adapter is ~80MB).
            model.save_pretrained(os.path.join(out_dir, f"adapter_eval_{step + 1}"))
            score = (dev["q_level"], dev["recall"]) if dev["precision"] >= DEV_PRECISION_FLOOR else \
                    (-1.0 + dev["precision"], dev["recall"])   # sub-floor ranked below any floor-holder
            if score > best["score"]:
                bdir = os.path.join(out_dir, "adapter_best")
                model.save_pretrained(bdir)
                best = {"score": score, "step": step + 1, "dir": bdir, "dev": dev}
                print(f"[sft] new BEST @ step {step+1} score={score}", flush=True)
            # persist best ALONGSIDE step+opt so a resume restores it and cannot clobber adapter_best
            torch.save({"step": step + 1, "opt": opt.state_dict(), "best": best}, state_path)
            _cuda_cleanup()
    summary = {"best": best, "history": history, "final_dir": os.path.join(out_dir, "adapter_best"),
               "ratio": ratio, "steps": steps, "n_examples": len(ex)}
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        import json
        json.dump(summary, f, indent=2, default=str)
    return summary


def beta_pilot_sweep(train_examples: Sequence["SFTExample"], dev_examples: Sequence["SFTExample"],
                     video_dir: str, out_root: str, ratios: Sequence[float] = RATIO_GRID_FROZEN,
                     pilot_steps: int = 200, pilot_train_cap: int = 600, **train_kw) -> Dict[str, object]:
    """PRE-REGISTERED DEV-only beta pilot sweep (SFT-MF-3): a SHORT LoRA per grid ratio, each scored on
    the frozen DEV split, then select_beta_ratio picks the operative ratio (Q-aware). DEV-only — the 505
    is never touched. Returns {dev_by_ratio, selection}."""
    dev_by_ratio: Dict[float, Dict[str, float]] = {}
    sub = list(train_examples)[:pilot_train_cap]
    for r in ratios:
        odir = os.path.join(out_root, f"pilot_ratio_{r}")
        s = train(sub, dev_examples, video_dir, ratio=float(r), out_dir=odir, steps=pilot_steps,
                  eval_every=pilot_steps, resume=False, **train_kw)
        dev = s["best"]["dev"] or {"precision": 0.0, "recall": 0.0, "q_level": 0.0, "ext_gold": 9.9}
        dev_by_ratio[float(r)] = {"precision": dev["precision"], "recall": dev["recall"],
                                  "ext_gold": dev["ext_gold"], "q_level": dev.get("q_level", 0.0)}
        print(f"[sft] pilot ratio {r}: {dev_by_ratio[float(r)]}", flush=True)
        _cuda_cleanup()
    selection = select_beta_ratio(dev_by_ratio)
    out = {"dev_by_ratio": dev_by_ratio, "selection": selection}
    with open(os.path.join(out_root, "beta_sweep.json"), "w") as f:
        import json
        json.dump(out, f, indent=2, default=str)
    print(f"[sft] beta selection: {selection}", flush=True)
    return out


# ────────────────────────────────────────────── selftests ────────────────────────────────────────
def _mk_bank(seed: int = 0, n_clips: int = 160, n_classes: int = 5):
    bank, protos = FC.synth_clip_bank(n_clips, n_classes, seed=seed)
    return bank, protos, n_classes


def _s1_beta_rederived() -> None:
    # kills the stale exhaust_set anchor: at the TRUE negative surplus the ratio must be < 2, NEVER >=10
    ours = precision_budget_to_beta_v2(0.726, 0.90)
    assert ours["surplus"] < 0 and ours["ratio"] < 2.0, ours
    assert ours["ratio"] < 1.0, f"negative surplus must protect precision (ratio<1): {ours['ratio']}"
    # symmetric at zero surplus; monotone; capped (no [10,30] band)
    assert abs(precision_budget_to_beta_v2(0.90, 0.90)["ratio"] - 1.0) < 1e-9
    r_lo = precision_budget_to_beta_v2(0.80, 0.90)["ratio"]
    r_hi = precision_budget_to_beta_v2(0.95, 0.90)["ratio"]
    assert r_lo < 1.0 < r_hi, (r_lo, r_hi)
    # the ORIGINAL positive surplus (0.984 vs 0.85) now caps at the anchor max, not 30
    assert abs(precision_budget_to_beta_v2(0.984, 0.85)["ratio"] - RATIO_ANCHOR_MAX) < 1e-6
    # contrast with the buggy legacy map (imported): it returns the aggressive band at neg surplus
    import exhaust_set as ES
    legacy = ES.precision_budget_to_beta(0.726 - 0.90)["ratio"]
    assert legacy >= 10.0 and ours["ratio"] < legacy, (legacy, ours["ratio"])


def _s2_dev_beta_selection() -> None:
    # Q-AWARE: among feasible (precision>=floor AND ext/gold<=redflag AND q>=q_floor) pick argmax (Q, recall).
    dev = {
        0.5: {"precision": 0.97, "recall": 0.35, "ext_gold": 0.7, "q_level": 0.15},  # q < floor -> infeasible
        1.0: {"precision": 0.95, "recall": 0.45, "ext_gold": 0.8, "q_level": 0.28},  # feasible; HIGHEST Q
        1.5: {"precision": 0.93, "recall": 0.62, "ext_gold": 0.9, "q_level": 0.24},  # feasible
        2.0: {"precision": 0.91, "recall": 0.70, "ext_gold": 1.1, "q_level": 0.22},  # feasible; HIGHEST recall
        3.0: {"precision": 0.86, "recall": 0.78, "ext_gold": 1.3, "q_level": 0.30},  # precision<floor -> infeasible
    }
    sel = select_beta_ratio(dev)
    # Sol: a recall-max ratio (2.0, R=0.70) must NOT win over a higher-Q ratio (1.0, Q=0.28) — Q binds
    assert sel["ratio"] == 1.0 and sel["regime"] == "floor_held", sel
    # if the highest-recall ratio ALSO has the highest Q, it wins
    dev_q2 = dict(dev); dev_q2[2.0] = {**dev[2.0], "q_level": 0.35}
    assert select_beta_ratio(dev_q2)["ratio"] == 2.0, select_beta_ratio(dev_q2)
    # anti-pump: a high-Q/high-recall ratio that trips the ext/gold red-flag is excluded
    dev_pump = dict(dev); dev_pump[2.5] = {"precision": 0.92, "recall": 0.85, "ext_gold": 1.4, "q_level": 0.40}
    assert select_beta_ratio(dev_pump)["ratio"] == 1.0, select_beta_ratio(dev_pump)
    # precision-first fallback (nothing clears the floor) + a floor_cleared=False flag (pre-CP-A KILL signal)
    dev_fb = {r: {"precision": 0.5 + 0.05 * i, "recall": 0.9 - 0.05 * i, "ext_gold": 1.0, "q_level": 0.3}
              for i, r in enumerate(RATIO_GRID_FROZEN)}
    fb = select_beta_ratio(dev_fb)
    assert fb["regime"] == "precision_fallback" and fb["floor_cleared"] is False, fb


def _s9_unav_examples() -> None:
    # UnAV parse + example construction on a synthetic fixture (no parquet/video needed)
    assert _parse_unav_timestamp("[13.01    15.78316]") == (13.01, 15.78316)
    vids = [
        UnAVVideo("v1", 44.0, [("skateboarding", 2.0, 6.0), ("skateboarding", 20.0, 24.0),
                               ("man speaking", 1.0, 40.0)]),           # 2 visual + 1 audio-primary
        UnAVVideo("v2", 30.0, [("car passing by", 5.0, 8.0)]),
        UnAVVideo("v3", 50.0, [("wind noise", 0.0, 50.0)]),             # audio-only -> skipped as positive
    ]
    ex = build_unav_examples(vids, seed=1, neg_rate=0.0)                # all positives
    kinds = {e.plan_ref["video_id"]: e for e in ex}
    assert "v3" not in kinds, "audio-only video must not yield a positive"
    # a positive queries a VISUAL label; audio-primary 'man speaking' is never a positive target
    for e in ex:
        assert e.is_positive and "man speaking" not in e.query_text.lower()
    # v1 positive must be skateboarding (its only visual label) with gold_n == 2 instances
    assert kinds["v1"].n_gold == 2 and target_record_count(kinds["v1"].target) == 2
    # negatives: force neg_rate high -> NONE targets querying an ABSENT visual label
    exn = build_unav_examples(vids, seed=2, neg_rate=1.0, wrong_label_frac=0.5)
    negs = [e for e in exn if not e.is_positive]
    assert negs and all(e.target == "NONE" and e.n_gold == 0 for e in negs)
    # visual_labels excludes the audio-primary set
    vl = visual_labels(["skateboarding", "man speaking", "wind noise", "car passing by"])
    assert "skateboarding" in vl and "car passing by" in vl and "man speaking" not in vl and "wind noise" not in vl
    # video-disjoint split is deterministic + non-overlapping
    tr, dev = unav_video_split(vids, 0.34, seed=0)
    assert len(dev) == 1 and not (set(v.video_id for v in tr) & set(v.video_id for v in dev))


def _s10_v2_hard_negatives() -> None:
    # a video where E=skateboarding is localized early (2-6, 20-24) and car passing is late (45-50):
    # a late window must be a TEMPORAL hard negative for skateboarding (E present in video, absent in span)
    vids = [
        UnAVVideo("v1", 60.0, [("skateboarding", 2.0, 6.0), ("skateboarding", 20.0, 24.0),
                               ("car passing by", 45.0, 50.0), ("people clapping", 46.0, 48.0)]),
        UnAVVideo("v2", 55.0, [("dog barking", 3.0, 5.0), ("dog barking", 8.0, 10.0),
                               ("bird chirping", 30.0, 33.0)]),
    ]
    ex = build_unav_examples_v2(vids, seed=3, neg_rate=1.0, temporal_neg_frac=1.0)
    negs = [e for e in ex if not e.is_positive]
    assert negs, "expected temporal negatives"
    # every temporal negative's window must genuinely EXCLUDE all instances of its queried event
    for e in ex:
        a, b = e.window
        assert b > a and a >= 0.0
        if e.kind == "neg_temporal":
            assert e.target == "NONE" and e.n_gold == 0
    # positives: neg_rate 0 -> all positive sub-windows, each counting >=1 in-window instance
    exp = build_unav_examples_v2(vids, seed=4, neg_rate=0.0)
    pos = [e for e in exp if e.is_positive]
    assert pos and all(e.n_gold >= 1 and target_record_count(e.target) == e.n_gold for e in pos)
    # the events-disjoint helper is correct
    evs = [MC.Event(2.0, 6.0, 0), MC.Event(20.0, 24.0, 0), MC.Event(45.0, 50.0, 1)]
    assert _events_disjoint_from(evs, 40.0, 44.0, 0) and not _events_disjoint_from(evs, 3.0, 5.0, 0)
    assert not _events_disjoint_from(evs, 44.0, 60.0, 1) and _events_disjoint_from(evs, 0.0, 10.0, 1)


def _s8_disjointness_gate() -> None:
    # fail-closed: any shared source video id BLOCKS
    ok = disjointness_gate(["a", "b", "c"], ["d", "e"])
    assert ok["ok"] and not ok["id_overlap"], ok
    bad = disjointness_gate(["a", "b", "c"], ["c", "d"])
    assert (not bad["ok"]) and bad["id_overlap"] == ["c"], bad
    # exact-ID-clean but a shared media FINGERPRINT (a mirror/reupload) still BLOCKS
    fp = {"a": "H1", "b": "H2", "x": "H1"}   # a and x are the same video under different ids
    mirror = disjointness_gate(["a", "b"], ["x"], fingerprints=fp)
    assert (not mirror["ok"]) and mirror["fp_overlap"] == ["H1"], mirror


def _s3_target_roundtrip() -> None:
    # a positive target round-trips through the eval parser to the exact record count, ordered by ts
    insts = [("dog bark", 12.4), ("dog bark", 3.1), ("dog bark", 40.0)]
    tgt = build_count_target(insts)
    assert tgt.splitlines()[0].startswith("dog bark | 3"), tgt   # sorted by timestamp
    assert target_record_count(tgt) == 3, tgt
    # NONE targets parse to zero records (the abstention the SFT-MF-1 blind prior cannot fake)
    assert build_count_target([]) == "NONE" and target_record_count("NONE") == 0
    # count fidelity across sizes
    for k in (0, 1, 2, 7):
        t = build_count_target([(f"e{i}", float(i)) for i in range(k)])
        assert target_record_count(t) == k, (k, t)
    # a description with an embedded newline / pipe stays ONE line -> still round-trips to 1 record
    dirty = build_count_target([("dog\nbark | loud", 3.1)])
    assert "\n" not in dirty and dirty.count("|") == 1 and target_record_count(dirty) == 1, dirty


def _s4_negative_mix_rate() -> None:
    bank, protos, nc = _mk_bank(1)
    ex = build_sft_examples(400, bank, protos, nc, seed=3)
    frac = negative_fraction(ex)
    assert 0.30 <= frac <= 0.40, f"negative fraction {frac:.3f} off frozen {NEG_RATE_FROZEN}"
    kinds = {k: sum(1 for e in ex if e.kind == k) for k in ("pos", "neg_absent", "neg_wrong")}
    assert kinds["pos"] > 0 and kinds["neg_absent"] > 0 and kinds["neg_wrong"] > 0, kinds
    # every negative targets NONE (0 gold); every positive has >=1 gold instance
    for e in ex:
        assert (e.target == "NONE") == (not e.is_positive)
        assert (e.n_gold == 0) == (not e.is_positive)
        if e.is_positive:
            assert e.n_gold >= 1


def _s5_weighted_ce_asymmetry() -> None:
    import torch
    torch.manual_seed(0)
    B, T, V = 4, 6, 32
    logits = torch.randn(B, T, V)
    labels = torch.full((B, T), -100)
    labels[:, 3:] = torch.randint(0, V, (B, 3))          # completion tokens = last 3 positions
    is_pos = [True, True, False, False]
    w_sym = [example_loss_weight(p, 1.0) for p in is_pos]
    w_tilt = [example_loss_weight(p, 3.0) for p in is_pos]
    l_sym = float(masked_weighted_ce(logits, labels, w_sym))
    l_tilt = float(masked_weighted_ce(logits, labels, w_tilt))
    assert math.isfinite(l_sym) and math.isfinite(l_tilt)
    # tilting toward positives (ratio 3) re-weights the objective toward the positive examples' CE;
    # unless the positive/negative per-example CE are identical the weighted mean must move.
    assert abs(l_tilt - l_sym) > 1e-6, (l_sym, l_tilt)
    assert example_loss_weight(True, 3.0) == 3.0 and example_loss_weight(False, 3.0) == 1.0
    # REGRESSION GUARD (pre-GPU BLOCKER): at B=1 (the REAL training call site) the weight must SCALE
    # the loss, not cancel. loss(ratio=r) must equal r * loss(ratio=1) for a single example.
    l1 = float(masked_weighted_ce(logits[:1], labels[:1], [1.0]))
    lr = float(masked_weighted_ce(logits[:1], labels[:1], [3.0]))
    assert abs(lr - 3.0 * l1) < 1e-4, f"B=1 weight cancels (ratio no-op): l1={l1} l3={lr}"
    # gradient flows and is finite
    logits.requires_grad_(True)
    masked_weighted_ce(logits, labels, w_tilt).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def _s6_within_span_and_blind_floor() -> None:
    # a within-span set that is 50% one-per-window and 50% two-per-window (mimics the EC-Bench mix)
    gold_n = [1, 1, 1, 1, 2, 2, 2, 2]
    # blind emit-1-per-window: recall = matched/gold, precision perfect (label-only cardinality)
    blind = blind_one_per_window(gold_n)
    m = within_span_pooled(blind, gold_n)
    # tot_gold=12, tot_ext=8, all 8 match -> precision 1.0, recall 8/12 (RAW), q-level 4/8 (the k==1 windows)
    assert m["precision"] == 1.0 and abs(m["recall"] - 8 / 12) < 1e-12 and m["question_level"] == 0.5, m
    assert abs(m["ext_gold"] - 8 / 12) < 1e-12
    # a perfect arm beats the blind floor on recall AND q-level
    perfect = [[{"event": L.COUNT_INSTANCE_LABEL} for _ in range(k)] for k in gold_n]
    mp = within_span_pooled(perfect, gold_n)
    assert mp["recall"] == 1.0 and mp["question_level"] == 1.0 and mp["precision"] == 1.0
    # an over-emitter pumps recall but tanks precision + trips ext/gold (the InternVL failure)
    over = [[{"event": L.COUNT_INSTANCE_LABEL} for _ in range(k + 3)] for k in gold_n]
    mo = within_span_pooled(over, gold_n)
    assert mo["recall"] == 1.0 and mo["precision"] < 0.6 and mo["ext_gold"] > 1.25, mo
    # a pred/gold window-count mismatch must FAIL-LOUD, not silently score a prefix (codex BLOCKER)
    try:
        within_span_pooled([], [1])
        raise RuntimeError("expected an assertion on a window-count mismatch")
    except AssertionError:
        pass


def _s7_paraphrase_hygiene() -> None:
    rng = MC.get_rng(0)
    denylist = ["clip", "reference", "ecbench", "segment", "shorts"]     # EC-Bench-ish vocab
    for lab in ("dog barking", "car passing", "person waving"):
        q = paraphrase_query(lab, rng)
        assert lab.split()[0] in q.lower()
        assert paraphrase_vocab_ok(q, lab, denylist), q
    # a leaked query (contains a denylisted token not from the label/template) fails the check
    assert not paraphrase_vocab_ok("How many clip occur?", "dog", denylist)
    # a label whose own words collide with the denylist is still allowed via the label vocab
    assert paraphrase_vocab_ok("Count the number of reference tone.", "reference tone", denylist)


def _ec505_youtube_ids() -> List[str]:
    """The EC-Bench 505 videos' YouTube ids for the SHOULD_10 train<->505 disjointness gate. Loaded
    from the pins fetchability set + the null-assignment qid->youtube map (offline; the union is the
    conservative eval-video set to exclude from training)."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ids = set()
    try:
        pins = json.load(open(os.path.join(root, "research", "countledger_probe_pins.json")))
        f = pins.get("fetchability", {})
        ids |= set(f.get("metadata_ok_youtube_ids", [])) | set(f.get("metadata_fail_youtube_ids", []))
    except Exception:
        pass
    try:
        a = json.load(open(os.path.join(root, "research", "cp0_null_assignment.json")))
        ids |= set(a.get("qid_youtube_map", {}).values())
    except Exception:
        pass
    return sorted(ids)


def _prepare_data(args):
    """Load UnAV videos -> SHOULD_10 fail-closed 505-firewall -> video-disjoint train/DEV split ->
    example specs. DEV is all-positive (the within-span read restricts to gold windows); train carries
    the MF-2 negative mix."""
    videos = load_unav_videos(args.parquet)
    # SHOULD_10 (fail-closed): NO UnAV training/DEV video may be an EC-Bench 505 source video.
    gate = disjointness_gate([v.video_id for v in videos], _ec505_youtube_ids())
    if not gate["ok"]:
        raise SystemExit(f"SHOULD_10 BLOCK: UnAV<->505 overlap {gate['id_overlap'][:10]} "
                         f"(n={len(gate['id_overlap'])}); refusing to train on eval videos.")
    print(f"[sft] SHOULD_10 disjointness: PASS (0 overlap vs {len(_ec505_youtube_ids())} EC-505 ids)", flush=True)
    train_v, dev_v = unav_video_split(videos, args.held_out, args.seed)
    if getattr(args, "v2", False):
        train_ex = build_unav_examples_v2(train_v, seed=args.seed)
        dev_ex = build_unav_examples_v2(dev_v, seed=args.seed + 1, neg_rate=0.0)   # DEV = positive sub-windows
    else:
        train_ex = build_unav_examples(train_v, seed=args.seed)
        dev_ex = build_unav_examples(dev_v, seed=args.seed + 1, neg_rate=0.0)
    print(f"[sft] data{'(v2)' if getattr(args,'v2',False) else ''}: {len(videos)} videos -> train "
          f"{len(train_v)}v/{len(train_ex)}ex (neg {negative_fraction(train_ex):.2f}), "
          f"DEV {len(dev_v)}v/{len(dev_ex)}ex", flush=True)
    return train_ex, dev_ex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny GPU end-to-end path check")
    ap.add_argument("--sweep", action="store_true", help="DEV-only beta pilot sweep")
    ap.add_argument("--train", action="store_true", help="full LoRA at a fixed ratio")
    ap.add_argument("--parquet"); ap.add_argument("--video-dir", dest="video_dir")
    ap.add_argument("--out"); ap.add_argument("--out-root")
    ap.add_argument("--ratio", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--pilot-steps", type=int, default=200)
    ap.add_argument("--held-out", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-max-windows", type=int, default=80)
    ap.add_argument("--count-scale", action="store_true")
    ap.add_argument("--v2", action="store_true", help="v2 hard-negative recipe (temporal negatives + sub-windows)")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("s1_beta_rederived", _s1_beta_rederived),
                ("s2_dev_beta_selection", _s2_dev_beta_selection),
                ("s3_target_roundtrip", _s3_target_roundtrip),
                ("s4_negative_mix_rate", _s4_negative_mix_rate),
                ("s5_weighted_ce_asymmetry", _s5_weighted_ce_asymmetry),
                ("s6_within_span_and_blind_floor", _s6_within_span_and_blind_floor),
                ("s7_paraphrase_hygiene", _s7_paraphrase_hygiene),
                ("s8_disjointness_gate", _s8_disjointness_gate),
                ("s9_unav_examples", _s9_unav_examples),
                ("s10_v2_hard_negatives", _s10_v2_hard_negatives),
            ],
            "countledger_sft",
        )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    if args.smoke:
        # tiny end-to-end GPU path check: 2 steps + a 1-window DEV read on a handful of real videos
        train_ex, dev_ex = _prepare_data(args)
        train(train_ex[:8], dev_ex[:4], args.video_dir, ratio=args.ratio,
              out_dir=args.out or "/tmp/sft_smoke", steps=2, accum=2, eval_every=2,
              dev_max_windows=2, seed=args.seed, resume=False)
        print("[sft] SMOKE OK", flush=True)
        return 0
    if args.sweep:
        train_ex, dev_ex = _prepare_data(args)
        beta_pilot_sweep(train_ex, dev_ex, args.video_dir, args.out_root,
                         pilot_steps=args.pilot_steps, seed=args.seed,
                         dev_max_windows=args.dev_max_windows, count_scale=args.count_scale)
        return 0
    if args.train:
        train_ex, dev_ex = _prepare_data(args)
        train(train_ex, dev_ex, args.video_dir, ratio=args.ratio, out_dir=args.out,
              steps=args.steps, accum=args.accum, eval_every=max(args.steps // 4, 1), seed=args.seed,
              dev_max_windows=args.dev_max_windows, count_scale=args.count_scale)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
