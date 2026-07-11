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
    denom = w.sum().clamp_min(1e-8)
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


# ───────────────────────────────────────── GPU dispatch (gated) ──────────────────────────────────
def build_lora_model(model_id: str, lora_r: int, lora_alpha: int, lora_dropout: float,
                     target_modules: Sequence[str]):
    """GPU-DISPATCH-GATED: load Qwen2.5-VL-7B + attach a PEFT LoRA on the language/cross-modal
    projections with the VISION TOWER FROZEN (plan §3). Lazy imports; never called on CPU.

    Dispatch steps (human GPU gate; NEVER alongside the .haste_gpu.lock job):
      1. countledger_probe_gpu.load_qwen(model_id) -> (model, proc), bf16, device_map=cuda.
      2. Freeze the vision tower: p.requires_grad_(False) for every name matching `visual.`/`vision`.
      3. peft.LoraConfig(r, alpha, dropout, target_modules=<language q/k/v/o + gate/up/down proj>,
         bias='none', task_type='CAUSAL_LM'); get_peft_model(model, cfg).
      4. Return (peft_model, proc). target_modules are pinned in the frozen mini-config (MF-6 arm =
         12f_qwen); the eval loads the SAME base + these adapters.
    """
    raise NotImplementedError(
        "GPU-dispatch-gated: Qwen2.5-VL-7B + LoRA (see docstring). CPU --selftest never calls this.")


def realize_frames(example: "SFTExample", max_frames: int):
    """GPU-DISPATCH-GATED: render the example's composed/UnAV window to media and decode `max_frames`
    frames (forge_compose.render_plan -> ffmpeg -> ledger_v_gpu.decode_frames), IPv4/offline. The
    synthetic bank carries no media, so this runs only against the real UnAV-100 clip bank wired via
    forge_compose.load_clip_bank at dispatch."""
    raise NotImplementedError(
        "GPU-dispatch-gated: forge render + pyav frame decode (see docstring). Needs the real bank.")


def train(*args, **kwargs):
    """GPU-DISPATCH-GATED: the LoRA training loop. Reuses countledger_probe_gpu's processor/decode
    plumbing + masked_weighted_ce here. Contract (pinned in the frozen mini-config before GPU):
      * offline flags (HF_DATASETS_OFFLINE=1, HF_HUB_OFFLINE=1), IPv4, POLITE threads, one GPU job.
      * per-step checkpoint+resume; DEV within-span read (within_span_pooled) every eval_every steps;
        report precision + ext/gold EVERY checkpoint (MF-C; ext/gold > 1.25 on DEV = red flag).
      * the beta ratio is fixed BEFORE training by select_beta_ratio() on the DEV split (MF-4);
        NEVER selected on the 505.
      * save ONLY the LoRA adapters + a run summary; the eval loads base+adapters at the MF-6 config.
    Implemented at GPU dispatch after the mini-config is frozen + cross-family reviewed."""
    raise NotImplementedError("GPU-dispatch-gated: LoRA training loop (see docstring + frozen config).")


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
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
            ],
            "countledger_sft",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
