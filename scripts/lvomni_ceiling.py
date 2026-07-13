"""lvomni_ceiling — the M8/LVOmniBench oracle-over-windows CEILING probe (BASED-MM lane A, AQ-8/AQ-9).

THE GATE (cheap-kill-first, BEFORE building the real AV-retrieval method): on LVOmniBench (275 videos,
10-90 min, 1,014 four-way MC QA, joint audio-visual; open models <35%, Gemini 3 Pro ~65%), is there
headroom that a query-conditioned audio-visual RETRIEVAL method could capture over the naive baselines?

WHY "oracle-over-windows" and not "oracle gold-span": LVOmniBench deliberately ships NO gold evidence
timestamps ("annotators minimize explicit timestamps ... no trivial shortcuts"). So the localizer ceiling
is the BEST-OF-K over a dense tiling of short windows: run the frozen reader (Qwen2.5-Omni-7B Thinker) on
each candidate window, and the oracle is correct if ANY window (or, for multi-time evidence, any small
window SET) yields the correct option. That upper-bounds what ANY localizer+reader could achieve without
gold spans.

ARMS (all Qwen2.5-Omni-7B, N~100 items, 4-way MC -> chance 0.25):
  uniform    : uniform-subsample the WHOLE video into the model's feasible AV window (full-context is
               INFEASIBLE at 10-90 min vs Omni's ~2-4 min/32K ceiling -> retrieval IS the panel).
  oracle_win : best-of-K over a dense window tiling (the localizer CEILING; + an oracle_pair variant for
               evidence dispersed across two times).
  text_ret   : BM25/dense retrieval over ASR-transcript + auto-captions -> top segments -> reader (the
               TEXTUALIZABLE panel; the O13 saturation check — if this captures the oracle gap, non-lexical
               AV retrieval adds nothing).
  [realized stage, deferred] video-SALMONN S (2510.11129) — the mandatory 7-8B incumbent (its
  prompt-dependent reader is FLAT + BYPASSES audio; A1) — and FLARE modality-complete retrieval baselines.

VERDICT (MECE; stratified by required_audio speech/music/sound — the audio-differentiated oracle-minus-text
gap on music/sound is the signal for the first-class query-conditioned AUDIO path, the A1 novelty):
  DEAD_READER_CEILING    : oracle_win - uniform < H  -> localizing evidence doesn't help the reader; no
                           retrieval method can win (the SCC/D1 reader wall, re-encountered in AV).
  TEXT_SATURATED         : text_ret - uniform >= S*(oracle_win - uniform)  -> lexical/ASR retrieval already
                           captures the gap; non-lexical AV retrieval has little to add (O13-style).
  GREENLIGHT_AV_RETRIEVAL: oracle_win - uniform >= H AND text captures < S of the gap (esp. a large
                           oracle-minus-text gap on music/sound items) -> headroom ONLY non-lexical AV
                           (audio-first) retrieval can capture -> BUILD the join-retriever, eval vs the
                           incumbent + FLARE baselines.
  INDETERMINATE          : middle band -> human.

CPU-real: the loader (schema-bound to LVOmniBench data.json; gated on the GATED dataset being present),
MC-answer parsing, per-window oracle aggregation, window tiling, the stratified verdict tree, controls.
GPU/data-gated: the Omni forward + ASR/caption + real retrieval (skeletons w/ dispatch docstrings).
`--selftest` touches NO torch/model/network/dataset.

NOTE (A1/A2, 2026-07-13): LVOmniBench (KD-TAO/LVOmniBench) is GATED on HF -> needs a human access request
before A5 can run. The schema below is paper-derived (4-way MC A/B/C/D; per-item required_audio in
{speech,music,sound}; 5 cats / 9 qtypes / difficulty; NO gold timestamps); `load_lvomnibench` is tolerant
with a loud schema-assert so it is a 1-line fix if the real data.json field names differ.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC

# ─────────────────────────── DRAFT ceiling-probe bars (freeze at A4; git+chmod444+sha256) ───────────
CHANCE = 0.25                 # 4-way MC
H_HEADROOM = 0.07             # oracle_win - uniform must exceed this to be "localization helps the reader"
S_SATURATION = 0.70           # text_ret capturing >= S of the (oracle-uniform) gap = text-saturated
LETTERS = ("A", "B", "C", "D")

DEAD = "DEAD_READER_CEILING"
TEXT_SAT = "TEXT_SATURATED"
GREEN = "GREENLIGHT_AV_RETRIEVAL"
INDET = "INDETERMINATE_HUMAN"

DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_DATA = "data/lvomnibench"


# ───────────────────────────────── LVOmniBench loader (CPU-real; data-gated) ────────────────────────
# Assumed data.json item schema (paper-derived; tolerant key lookup + a loud assert). One of the *_KEYS
# aliases must resolve for each required field, else SchemaError names exactly what to fix once access lands.
# Real LVOmniBench data.json fields (verified 2026-07-13): video_id, video_link, video_category,
# sub_category, duration ("MM:SS"), question, question_type, audio_type (Speech/Music/Sound), difficulty,
# answer (option TEXT), options (letter-PREFIXED, e.g. "A. Wife"), correct_option (the LETTER), question_id.
# correct_option (the letter) is preferred over answer (the text) as the gold; video file = videos/<video_id>.mp4.
_Q_KEYS = ("question", "question_text", "query", "instruction")
_OPT_KEYS = ("options", "candidates", "choices", "answer_options")
_ANS_KEYS = ("correct_option", "answer_letter", "correct_answer", "gt", "label", "answer")  # letter first
_VID_KEYS = ("video_id", "video", "vid", "video_name", "videoID")
_AUDIO_KEYS = ("audio_type", "required_audio", "required_audio_type", "audio", "modality_audio")
_TYPE_KEYS = ("question_type", "qtype", "type", "subclass", "sub_category")
_DIFF_KEYS = ("difficulty", "level", "hardness")
_DUR_KEYS = ("duration", "video_duration", "length")


def _parse_duration_s(v) -> Optional[float]:
    """'MM:SS' / 'HH:MM:SS' / seconds -> float seconds (None if unparseable)."""
    if v is None:
        return None
    s = str(v).strip()
    if re.fullmatch(r"[0-9.]+", s):
        return float(s)
    parts = s.split(":")
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] if nums else None


class SchemaError(RuntimeError):
    pass


def _first(d: dict, keys: Sequence[str], required: bool = True, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] not in (None, ""):
            return d[k]
    if required:
        raise SchemaError(f"none of {keys} present in item keys={list(d.keys()) if isinstance(d, dict) else type(d)}")
    return default


def _norm_answer_to_letter(ans, options: Sequence[str]) -> str:
    """Gold answer -> canonical letter. Accepts 'B', 'b', '(B)', an index 0..3/1..4, or the full option text."""
    s = str(ans).strip()
    m = re.search(r"[A-Da-d]", s)
    if len(s) <= 3 and m:
        return m.group().upper()
    if s.isdigit():
        i = int(s)
        i = i - 1 if i in (1, 2, 3, 4) else i          # tolerate 1-based
        if 0 <= i < len(options):
            return LETTERS[i]
    for i, opt in enumerate(options):                   # full-text match
        if str(opt).strip().lower() == s.lower() and i < 4:
            return LETTERS[i]
    if m:
        return m.group().upper()
    raise SchemaError(f"cannot map gold answer {ans!r} to a letter (options={options})")


def load_lvomnibench(data_dir: str = DEFAULT_DATA) -> List[dict]:
    """Load LVOmniBench items from data.json (+ video_id_mapping.json). DATA-GATED: raises if the gated
    dataset is not present. Returns normalized items {question, options[4], answer(letter), video_id,
    video_path, required_audio, qtype, difficulty}."""
    dj = os.path.join(data_dir, "data.json")
    if not os.path.exists(dj):
        raise FileNotFoundError(
            f"{dj} not found — LVOmniBench (KD-TAO/LVOmniBench) is GATED on HF; a human must request access "
            "at https://huggingface.co/datasets/KD-TAO/LVOmniBench, then snapshot_download it here (A2).")
    raw = json.load(open(dj, encoding="utf-8"))
    items_in = raw if isinstance(raw, list) else (raw.get("data") or raw.get("questions") or list(raw.values())[0])
    mapping = {}
    mp = os.path.join(data_dir, "video_id_mapping.json")
    if os.path.exists(mp):
        mapping = json.load(open(mp, encoding="utf-8"))
    out = []
    for it in items_in:
        opts = list(_first(it, _OPT_KEYS))
        if len(opts) < 2:
            raise SchemaError(f"expected >=2 MC options, got {opts}")
        vid = str(_first(it, _VID_KEYS))                          # e.g. "video_222" == the file stem
        # local file is videos/<video_id>.mp4; mapping is {youtube_id: video_id} (reverse) so we do NOT
        # index it by video_id — keep it only as a defensive fallback if the direct file is absent.
        fname = f"{vid}.mp4" if str(vid).startswith("video") else f"video_{vid}.mp4"
        out.append({
            "question": str(_first(it, _Q_KEYS)),
            "options": [str(o) for o in opts[:4]],                 # letter-prefixed ("A. Wife") kept verbatim
            "answer": _norm_answer_to_letter(_first(it, _ANS_KEYS), opts),   # from correct_option (letter)
            "video_id": vid,
            "video_path": os.path.join(data_dir, "videos", fname),
            "video_link": str(_first(it, ("video_link", "video_url", "url"), required=False, default="")),
            "duration_s": _parse_duration_s(_first(it, _DUR_KEYS, required=False, default=None)),
            "required_audio": str(_first(it, _AUDIO_KEYS, required=False, default="unknown")).lower(),
            "category": str(_first(it, ("video_category", "category"), required=False, default="unknown")),
            "qtype": str(_first(it, _TYPE_KEYS, required=False, default="unknown")),
            "difficulty": str(_first(it, _DIFF_KEYS, required=False, default="unknown")),
            "question_id": str(_first(it, ("question_id", "qid", "id"), required=False, default="")),
        })
    return out


# ───────────────────────────── MC answer parsing + scoring (CPU-real) ───────────────────────────────
def parse_mc_answer(text: str, options: Optional[Sequence[str]] = None) -> Optional[str]:
    """Extract the chosen letter A/B/C/D from a model completion. Handles 'The answer is (B)', 'B.',
    'Answer: C', a bare letter, or a verbatim option-text match. Returns None if unparseable."""
    t = (text or "").strip()
    if not t:
        return None
    pats = [r"answer\s*(?:is|:)?\s*\(?([A-D])\)?", r"\(([A-D])\)", r"\b([A-D])[.):]", r"^\s*([A-D])\b",
            r"option\s*\(?([A-D])\)?"]
    for p in pats:
        m = re.search(p, t, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    if options:                                          # fall back to verbatim option-text match
        low = t.lower()
        hits = [i for i, o in enumerate(options[:4]) if str(o).strip().lower() and str(o).strip().lower() in low]
        if len(hits) == 1:
            return LETTERS[hits[0]]
    m = re.search(r"\b([A-D])\b", t)                     # last resort: any standalone A-D
    return m.group(1).upper() if m else None


def mc_correct(pred_letter: Optional[str], gold_letter: str) -> bool:
    return pred_letter is not None and pred_letter.upper() == gold_letter.upper()


# ───────────────────────────── window tiling + oracle-over-windows (CPU-real) ────────────────────────
def tile_windows(duration_s: float, win_s: float, stride_s: float) -> List[Tuple[float, float]]:
    """Dense overlapping tiling of [0,duration] into <=win_s windows (the localizer grid). Always covers
    the tail. duration<=win_s -> a single full window."""
    if duration_s <= win_s:
        return [(0.0, float(duration_s))]
    wins, t = [], 0.0
    while t < duration_s:
        wins.append((round(t, 3), round(min(t + win_s, duration_s), 3)))
        if t + win_s >= duration_s:
            break
        t += stride_s
    return wins


def oracle_over_windows(per_window_correct: Sequence[bool]) -> bool:
    """Single-window localizer CEILING: correct if ANY tiled window yields the correct option."""
    return any(bool(x) for x in per_window_correct)


def oracle_pair_over_windows(per_window_correct: Sequence[bool]) -> bool:
    """Multi-time variant (evidence split across two windows). With per-window binary correctness this
    coincides with the single-window oracle; kept as an explicit hook for the SET-reader dispatch where a
    concatenated PAIR of windows can be correct although neither is alone."""
    return oracle_over_windows(per_window_correct)


def arm_accuracy(per_item_correct: Sequence[bool]) -> float:
    return float(np.mean([bool(x) for x in per_item_correct])) if len(per_item_correct) else float("nan")


def blind_majority_floor(items: Sequence[dict]) -> float:
    """The 'always pick the most-frequent letter' blind baseline the reader must beat (LVOmniBench answer
    dist is B-enriched -> ~0.283, above the 0.25 chance floor). Any arm at/below this is not reading."""
    import collections
    c = collections.Counter(it["answer"] for it in items)
    return (c.most_common(1)[0][1] / len(items)) if items else CHANCE


def select_ceiling_subset(items: Sequence[dict], per_stratum: int = 40, seed: int = 0,
                          strata_key: str = "required_audio") -> List[dict]:
    """DETERMINISTIC stratified subset for the cheap ceiling probe. Oversamples the rare non-speech strata
    (music 137 / sound 114 vs speech 763) so the audio-DIFFERENTIATED oracle-minus-text gap — the signal
    for the first-class query-conditioned AUDIO path (A1 novelty) — is estimable per stratum. Sorted by
    question_id then a seeded permutation, so the pinned subset is reproducible + freezable."""
    import collections
    by = collections.defaultdict(list)
    for it in items:
        by[it.get(strata_key, "unknown")].append(it)
    rng = MC.get_rng(seed)
    out = []
    for k in sorted(by):
        pool = sorted(by[k], key=lambda x: str(x.get("question_id", "")))
        take = min(per_stratum, len(pool))
        idx = sorted(rng.permutation(len(pool))[:take].tolist())
        out.extend(pool[i] for i in idx)
    return out


# ─────────────────────────────────── the MECE ceiling verdict (CPU-real) ────────────────────────────
def ceiling_verdict(m: Dict[str, float], bars: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """m needs: uniform, oracle_win, text_ret, blind_reader (accuracies), n. Optional:
    oracle_minus_text_nonspeech (music/sound-stratified oracle-minus-text gap — the audio-path signal).
    Ordered, fail-closed. `blind_reader` (question+options, NO video) is the closed-book confound control
    that bit SCC/D1: if the video adds < H over text priors, the 'headroom' is prior-answerable, not AV."""
    b = bars or {}
    H = float(b.get("H_headroom", H_HEADROOM))
    S = float(b.get("S_saturation", S_SATURATION))
    uni, ora, txt = float(m["uniform"]), float(m["oracle_win"]), float(m["text_ret"])
    blind = float(m.get("blind_reader", m.get("blind_majority", CHANCE)))
    gap = ora - uni
    legs = {"oracle_win": ora, "uniform": uni, "text_ret": txt, "blind_reader": blind,
            "oracle_minus_uniform": round(gap, 4), "oracle_minus_blind": round(ora - blind, 4),
            "text_capture_frac": round((txt - uni) / gap, 4) if gap > 1e-9 else None,
            "chance": CHANCE, "H": H, "S": S}
    # 0. instrument sanity: the oracle CEILING must clear chance (else the reader can't do the task / broken)
    if ora <= CHANCE + 0.02:
        return {"verdict": DEAD, "reason": f"oracle ceiling {ora:.3f} ~= chance {CHANCE} (reader cannot "
                "answer even with best-of-K windows)", "legs": legs}
    # 0b. closed-book confound: if the oracle ceiling barely beats the NO-VIDEO blind reader, the questions
    # are prior-answerable and no AV method can claim credit (the SCC/D1 closed-book discipline).
    if ora - blind < H:
        return {"verdict": DEAD, "reason": f"oracle {ora:.3f} - blind-reader(no-video) {blind:.3f} < H={H} "
                "(prior-answerable; the video adds too little for an AV method to claim credit)", "legs": legs}
    # 1. DEAD reader ceiling: localizing evidence into a short window does not help the reader
    if gap < H:
        return {"verdict": DEAD, "reason": f"oracle-uniform gap {gap:.3f} < H={H} (localization doesn't help "
                "the reader — the AV production/reader wall)", "legs": legs}
    # 2. TEXT-saturated: lexical/ASR retrieval already captures the gap -> non-lexical AV adds little (O13)
    if (txt - uni) >= S * gap:
        return {"verdict": TEXT_SAT, "reason": f"text retrieval captures {(txt-uni)/gap:.0%} of the "
                f"oracle gap (>= S={S}) — lexical/ASR saturates; non-lexical AV retrieval adds little", "legs": legs}
    # 3. GREENLIGHT: real headroom that text can't capture -> build the audio-first join retriever
    return {"verdict": GREEN, "reason": f"oracle-uniform gap {gap:.3f} >= H and text captures only "
            f"{(txt-uni)/gap:.0%} (< S) -> non-lexical AV (audio-first) retrieval headroom; BUILD the "
            "join-retriever, eval vs video-SALMONN S + FLARE baselines", "legs": legs}


# ───────────────────────────────────── GPU/data-gated dispatch (skeletons) ──────────────────────────
def _load_omni(model_id: str = DEFAULT_MODEL):
    """GPU: load the Qwen2.5-Omni-7B THINKER (understanding half; the Talker/speech head is not needed for
    MC QA). Lazy torch import; force IPv4. Returns (model, processor)."""
    raise NotImplementedError(
        "GPU dispatch: `from transformers import Qwen2_5OmniForConditionalGeneration, AutoProcessor`; load "
        f"{DEFAULT_MODEL} dtype=bf16 device_map=cuda attn=sdpa; use qwen_omni_utils.process_mm_info for the "
        "video+audio inputs; run the THINKER only (return_audio=False). Force IPv4 (see countledger_probe._ipv4).")


def run_omni_mc(model, proc, video_path: str, window: Tuple[float, float], question: str,
                options: Sequence[str]) -> Optional[str]:
    """GPU: run Omni on ONE [start,end] AV window with the question+4 options -> parsed letter. Dispatch:
    load the window's frames+audio via qwen_omni_utils (video_start/video_end), build the MC chat prompt
    (question + 'A. .. B. .. C. .. D. ..' + 'Answer with the letter.'), Thinker greedy generate,
    parse_mc_answer(text, options)."""
    raise NotImplementedError("GPU dispatch: see docstring; parse with parse_mc_answer().")


def uniform_subsample_arm(model, proc, item: dict, budget_s: float) -> Optional[str]:
    """GPU: feed the WHOLE video uniformly subsampled to the model's feasible AV budget (~2-4 min / 32K)."""
    raise NotImplementedError("GPU dispatch: uniform frame+audio subsample of the full video to budget_s.")


def oracle_windows_arm(model, proc, item: dict, win_s: float, stride_s: float,
                       duration_s: float) -> Dict[str, object]:
    """GPU: tile_windows -> run_omni_mc per window -> {per_window_correct, oracle_correct}. The CEILING."""
    raise NotImplementedError("GPU dispatch: tile_windows(duration,win_s,stride_s); run_omni_mc per window; "
                              "oracle_over_windows(per_window_correct).")


def blind_reader_arm(model, proc, item: dict) -> Optional[str]:
    """GPU: the closed-book control — reader on the question + 4 options with NO video/audio at all. If this
    ~= the oracle, the MC is prior-answerable and no AV method can claim credit (SCC/D1 closed-book leg)."""
    raise NotImplementedError("GPU dispatch: text-only chat (question + 'A..B..C..D..' + 'Answer with the "
                              "letter.'), Thinker greedy, parse_mc_answer. No video/audio in the prompt.")


def text_retrieval_arm(model, proc, item: dict, transcript_segments, budget_s: float, method: str = "bm25"
                       ) -> Optional[str]:
    """GPU+data: BM25/dense retrieve over ASR-transcript + auto-captions (per segment) using the
    question+options; feed the top segments' AV windows to the reader. The textualizable-panel arm."""
    raise NotImplementedError("GPU/data dispatch: ASR (whisper) + captions per segment -> BM25/dense rank by "
                              "question+options -> top-k segment windows -> reader -> parse_mc_answer.")


# ───────────────────────────────────────────── selftests ────────────────────────────────────────────
def _e1_parse_mc() -> None:
    assert parse_mc_answer("The answer is (B).") == "B"
    assert parse_mc_answer("C. Because ...") == "C"
    assert parse_mc_answer("Answer: d") == "D"
    assert parse_mc_answer("A") == "A"
    # verbatim option-text fallback (no letter present): matches the exact option string
    assert parse_mc_answer("The correct one is jazz music.",
                           options=["dog", "jazz music", "a car", "silence"]) == "B"
    # conservative: a partial/ambiguous mention that is NOT a verbatim option -> None (do not guess)
    assert parse_mc_answer("something about jazz", options=["dog", "jazz music", "a car", "silence"]) is None
    assert parse_mc_answer("") is None and parse_mc_answer("no verdict word here") is None


def _e2_mc_correct() -> None:
    assert mc_correct("B", "b") and not mc_correct("A", "B") and not mc_correct(None, "A")


def _e3_answer_to_letter() -> None:
    opts = ["red", "green", "blue", "yellow"]
    assert _norm_answer_to_letter("C", opts) == "C"
    assert _norm_answer_to_letter("(d)", opts) == "D"
    assert _norm_answer_to_letter(2, opts) == "B"        # 1-based index 2 -> B
    assert _norm_answer_to_letter("blue", opts) == "C"   # full-text


def _e4_tile_windows() -> None:
    assert tile_windows(100, 200, 100) == [(0.0, 100.0)]              # short video -> one window
    w = tile_windows(600, 120, 120)                                   # 10 min, 2-min non-overlap -> 5
    assert len(w) == 5 and w[0] == (0.0, 120.0) and w[-1][1] == 600.0
    w2 = tile_windows(300, 120, 60)                                   # overlap; tail covered
    assert w2[0] == (0.0, 120.0) and abs(w2[-1][1] - 300.0) < 1e-6 and all(b - a <= 120 + 1e-6 for a, b in w2)


def _e5_oracle_over_windows() -> None:
    assert oracle_over_windows([False, False, True, False]) is True
    assert oracle_over_windows([False, False]) is False
    assert abs(arm_accuracy([True, False, True, True]) - 0.75) < 1e-9


def _e6_verdict_dead_reader() -> None:
    v = ceiling_verdict({"uniform": 0.30, "oracle_win": 0.34, "text_ret": 0.31, "n": 100})   # gap 0.04 < H
    assert v["verdict"] == DEAD and "gap" in v["reason"], v
    v0 = ceiling_verdict({"uniform": 0.24, "oracle_win": 0.26, "text_ret": 0.25, "n": 100})  # oracle ~ chance
    assert v0["verdict"] == DEAD and "chance" in v0["reason"], v0


def _e7_verdict_text_saturated() -> None:
    # oracle gap 0.30; text captures 0.24/0.30 = 80% >= S -> text-saturated
    v = ceiling_verdict({"uniform": 0.30, "oracle_win": 0.60, "text_ret": 0.54, "n": 100})
    assert v["verdict"] == TEXT_SAT, v


def _e8_verdict_greenlight() -> None:
    # oracle gap 0.30; text captures only 0.06/0.30 = 20% < S -> non-lexical AV headroom
    v = ceiling_verdict({"uniform": 0.30, "oracle_win": 0.60, "text_ret": 0.36, "n": 100})
    assert v["verdict"] == GREEN, v


def _e9_loader_gated_and_schema() -> None:
    import tempfile
    # data-gated: absent data.json -> FileNotFoundError naming the gate
    try:
        load_lvomnibench(tempfile.mkdtemp())
        assert False, "expected FileNotFoundError for missing gated data.json"
    except FileNotFoundError as e:
        assert "GATED" in str(e)
    # schema binding on a fixture matching the REAL LVOmniBench data.json (verified 2026-07-13):
    # correct_option (letter) is gold, answer holds the option TEXT, options are letter-prefixed,
    # duration is "MM:SS", video file = videos/<video_id>.mp4, mapping is {youtube_id: video_id}.
    d = tempfile.mkdtemp()
    json.dump([{"video_id": "video_222", "video_link": "https://youtu.be/zcEPEQjHiI4",
                "video_category": "Diy & Cooking", "sub_category": "Cooking", "duration": "26:22",
                "question": "What is the relationship?", "question_type": "Human-Centric Understanding",
                "audio_type": "Speech", "difficulty": "High", "answer": "Mother",
                "options": ["A. Wife", "B. Friend", "C. Mother", "D. Colleague"],
                "correct_option": "C", "question_id": "0000"}],
              open(os.path.join(d, "data.json"), "w"))
    json.dump({"zcEPEQjHiI4": "video_222"}, open(os.path.join(d, "video_id_mapping.json"), "w"))
    items = load_lvomnibench(d)
    assert len(items) == 1, items
    it0 = items[0]
    assert it0["answer"] == "C", it0["answer"]                     # from correct_option, NOT the text "Mother"
    assert it0["required_audio"] == "speech" and abs(it0["duration_s"] - 1582.0) < 1e-6, it0
    assert it0["video_path"].endswith("videos/video_222.mp4"), it0["video_path"]
    assert it0["category"] == "Diy & Cooking" and it0["options"][2] == "C. Mother"
    # a missing required field -> a LOUD SchemaError (names the aliases to fix once real access lands)
    json.dump([{"q": "x", "options": ["a", "b"], "answer": "A", "video_id": "1"}],
              open(os.path.join(d, "data.json"), "w"))
    try:
        load_lvomnibench(d)
        assert False, "expected SchemaError for a missing question field"
    except SchemaError as e:
        assert "question" in str(e)


def _e11_verdict_prior_answerable() -> None:
    # oracle high (0.62) AND text shows a big non-lexical gap, BUT the NO-VIDEO blind reader is nearly as
    # high (0.58) -> prior-answerable closed-book confound -> DEAD, not GREENLIGHT.
    v = ceiling_verdict({"uniform": 0.40, "oracle_win": 0.62, "text_ret": 0.45, "blind_reader": 0.58, "n": 120})
    assert v["verdict"] == DEAD and "prior-answerable" in v["reason"], v
    # same numbers but a LOW blind reader (0.30) -> the video genuinely adds -> GREENLIGHT survives
    v2 = ceiling_verdict({"uniform": 0.40, "oracle_win": 0.62, "text_ret": 0.45, "blind_reader": 0.30, "n": 120})
    assert v2["verdict"] == GREEN, v2


def _e10_subset_and_blind() -> None:
    items = [{"question_id": f"{i:04d}", "answer": ("B" if i % 3 else "A"),
              "required_audio": ["speech", "music", "sound"][i % 3]} for i in range(90)]
    sub = select_ceiling_subset(items, per_stratum=10, seed=0)
    import collections
    by = collections.Counter(it["required_audio"] for it in sub)
    assert len(sub) == 30 and by == {"speech": 10, "music": 10, "sound": 10}, by
    # deterministic
    assert [it["question_id"] for it in sub] == [it["question_id"] for it in select_ceiling_subset(items, 10, 0)]
    # per_stratum larger than a pool -> take the whole pool, no error
    assert len(select_ceiling_subset(items, per_stratum=1000, seed=1)) == 90
    # blind floor = most-frequent-letter rate (B here: 60/90)
    assert abs(blind_majority_floor(items) - 60 / 90) < 1e-9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--inspect", action="store_true", help="load + summarize the (gated) dataset if present")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [("e1_parse_mc", _e1_parse_mc), ("e2_mc_correct", _e2_mc_correct),
             ("e3_answer_to_letter", _e3_answer_to_letter), ("e4_tile_windows", _e4_tile_windows),
             ("e5_oracle_over_windows", _e5_oracle_over_windows),
             ("e6_verdict_dead_reader", _e6_verdict_dead_reader),
             ("e7_verdict_text_saturated", _e7_verdict_text_saturated),
             ("e8_verdict_greenlight", _e8_verdict_greenlight),
             ("e9_loader_gated_and_schema", _e9_loader_gated_and_schema),
             ("e10_subset_and_blind", _e10_subset_and_blind),
             ("e11_verdict_prior_answerable", _e11_verdict_prior_answerable)],
            "lvomni_ceiling")
    if args.inspect:
        items = load_lvomnibench(args.data)
        import collections
        print(f"[lvomni] {len(items)} items")
        for k in ("required_audio", "qtype", "difficulty"):
            print(f"  by {k}:", dict(collections.Counter(it[k] for it in items)))
        print("  answer dist:", dict(collections.Counter(it["answer"] for it in items)))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
