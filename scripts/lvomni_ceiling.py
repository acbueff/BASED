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


# ── oracle definition (HARDENED per the codex bar-review BLOCK #1: best-of-K is multiplicity-inflated) ──
# P(any of K correct | guessing) = 1-(1-1/n_opt)^K -> K=10 gives 0.94 at 4-way. So "any window correct" is
# NOT a valid ceiling. The valid, REALIZABLE ceiling is confidence-routed single-window selection (pick the
# ONE window the reader is most confident on, score THAT answer) — one answer per item, no multiplicity. We
# also report the chance-ADJUSTED best-of-K (raw minus the permutation-null best-of-K) as a supplementary
# localizability measure, at a FIXED global window budget K (so video duration does not confound).
def oracle_confidence_routed(window_answers: Sequence[Optional[str]], window_confs: Sequence[float],
                             gold_letter: str) -> bool:
    """Pick the window with max reader confidence; score its answer. Ground-truth-INDEPENDENT selection ->
    no multiplicity inflation. Ties/empty -> first max. This is the primary, VALID localizer ceiling."""
    if not window_answers:
        return False
    j = int(np.argmax(np.asarray(window_confs, dtype=float))) if len(window_confs) == len(window_answers) else 0
    return mc_correct(window_answers[j], gold_letter)


def best_of_k_any(per_window_correct: Sequence[bool]) -> bool:
    """RAW best-of-K (any window correct). MULTIPLICITY-INFLATED — supplementary only, must be chance-adjusted
    via best_of_k_null_rate before any interpretation (never a decision quantity on its own)."""
    return any(bool(x) for x in per_window_correct)


def best_of_k_null_rate(K: int, n_options: int = 4) -> float:
    """Analytic multiplicity floor for best-of-K under per-window random guessing: 1-(1-1/n_opt)^K."""
    return 1.0 - (1.0 - 1.0 / n_options) ** max(1, int(K))


def arm_accuracy(per_item_correct: Sequence[bool]) -> float:
    return float(np.mean([bool(x) for x in per_item_correct])) if len(per_item_correct) else float("nan")


def paired_bootstrap_lb(a_correct: Sequence[bool], b_correct: Sequence[bool], alpha: float = 0.05,
                        B: int = 2000, seed: int = 0) -> Dict[str, float]:
    """One-sided lower bound of the PAIRED difference mean(a)-mean(b) (per-item, same items) by bootstrap
    over items. Returns {delta, lb (alpha-quantile), n}. The verdict gates on lb>0 (codex BLOCK #2), not the
    raw point delta which is noise-scale at N=120/40."""
    a = np.asarray(a_correct, dtype=float)
    b = np.asarray(b_correct, dtype=float)
    n = len(a)
    assert n == len(b) and n > 0, "paired arms must be aligned by item"
    d = a - b
    rng = MC.get_rng(seed)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return {"delta": float(d.mean()), "lb": float(np.percentile(boots, 100 * alpha)), "n": n}


def stratified_report(per_item_correct: Dict[str, Sequence[bool]], strata: Sequence[str],
                      weights: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """Per-arm accuracy BY stratum + a macro (unweighted stratum mean) AND a distribution-weighted pooled
    (default LVOmniBench 763:137:114 speech:music:sound) — codex BLOCK #4 oversample-weighting fix."""
    import collections
    w = weights or {"speech": 763.0, "music": 137.0, "sound": 114.0}
    tot = sum(w.values())
    out = {}
    for arm, corr in per_item_correct.items():
        by = collections.defaultdict(list)
        for c, s in zip(corr, strata):
            by[s].append(bool(c))
        per = {s: float(np.mean(v)) for s, v in by.items() if v}
        macro = float(np.mean(list(per.values()))) if per else float("nan")
        weighted = sum(w.get(s, 0.0) * a for s, a in per.items()) / tot if per else float("nan")
        out[arm] = {"by_stratum": per, "macro": macro, "weighted": weighted}
    return out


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
INDET_FLATAV = "INDETERMINATE_NEEDS_FLAT_AV_AND_INCUMBENT"


def ceiling_verdict(arms_correct: Dict[str, Sequence[bool]], strata: Optional[Sequence[str]] = None,
                    bars: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """HARDENED verdict (codex bar-review BLOCK folded). `arms_correct` = per-item BOOL vectors, aligned by
    item, for keys: uniform, oracle (confidence-routed single-window — the VALID ceiling), text_ret,
    blind_reader, and (required for GREENLIGHT) flat_av (non-relational AV retrieval). Gates on
    paired-bootstrap one-sided lower bounds (LB>0), NOT noise-scale point deltas; S has a denominator floor;
    GREENLIGHT additionally requires the oracle to beat a FLAT AV retriever (to justify the temporal-JOIN
    novelty). blind_reader is the SCC/D1 closed-book control. Ordered, fail-closed."""
    b = bars or {}
    H = float(b.get("H_headroom", H_HEADROOM))
    S = float(b.get("S_saturation", S_SATURATION))
    denom_floor = float(b.get("denom_floor", 0.12))
    Bb = int(b.get("bootstrap_B", 2000))

    def acc(k):
        return arm_accuracy(arms_correct[k])
    has_text = "text_ret" in arms_correct
    uni, ora, blind = acc("uniform"), acc("oracle"), acc("blind_reader")
    txt = acc("text_ret") if has_text else None
    lb_ou = paired_bootstrap_lb(arms_correct["oracle"], arms_correct["uniform"], B=Bb)
    lb_ob = paired_bootstrap_lb(arms_correct["oracle"], arms_correct["blind_reader"], B=Bb)
    gap = ora - uni
    legs = {"oracle": round(ora, 4), "uniform": round(uni, 4),
            "text_ret": (round(txt, 4) if has_text else None), "blind_reader": round(blind, 4),
            "oracle_minus_uniform": round(gap, 4), "lb95_oracle_minus_uniform": round(lb_ou["lb"], 4),
            "lb95_oracle_minus_blind": round(lb_ob["lb"], 4),
            "text_capture_frac": (round((txt - uni) / gap, 4) if (has_text and gap > 1e-9) else None),
            "chance": CHANCE, "H": H, "S": S, "denom_floor": denom_floor, "n": lb_ou["n"]}
    # 0. instrument sanity
    if ora <= CHANCE + 0.02:
        return {"verdict": DEAD, "reason": f"oracle ceiling {ora:.3f} ~= chance {CHANCE}", "legs": legs}
    # 0b. closed-book confound: oracle NOT significantly above the no-video blind reader (LB<=0) -> prior-answerable
    if lb_ob["lb"] <= 0.0:
        return {"verdict": DEAD, "reason": f"LB95(oracle-blind_reader)={lb_ob['lb']:.3f}<=0 (prior-answerable; "
                "the video does not significantly beat text priors)", "legs": legs}
    # 1. reader ceiling: oracle NOT significantly above uniform (LB<=0) OR point gap below H -> localization useless
    if lb_ou["lb"] <= 0.0 or gap < H:
        return {"verdict": DEAD, "reason": f"LB95(oracle-uniform)={lb_ou['lb']:.3f} or gap {gap:.3f}<H={H} "
                "(localizing evidence doesn't help the reader — the AV reader/production wall)", "legs": legs}
    # 2. denominator floor: the gap is real but too small to divide by -> inconclusive
    if gap < denom_floor:
        return {"verdict": INDET, "reason": f"oracle-uniform gap {gap:.3f} < denom_floor {denom_floor} "
                "(significant but too small to adjudicate text-saturation) — human/scale", "legs": legs}
    # 3. TEXT-saturated (only if the text arm ran): lexical/ASR captures >= S of the gap -> non-lexical AV
    # adds little (O13). If text_ret was NOT run (cheap-kill first pass), text-saturation is UNRESOLVED.
    if has_text and (txt - uni) >= S * gap:
        return {"verdict": TEXT_SAT, "reason": f"text captures {(txt-uni)/gap:.0%} (>= S={S}) of the oracle "
                "gap — lexical/ASR saturates; non-lexical AV retrieval adds little", "legs": legs}
    # 4. flat-AV / text novelty guard (codex E): GREENLIGHT requires the text arm to have run AND the oracle
    # to beat a FLAT (non-relational) AV retriever, else the O13-saturation + temporal-JOIN novelty are not
    # yet resolved -> run text-retrieval + flat-AV + a small incumbent check first.
    if (not has_text) or ("flat_av" not in arms_correct):
        need = [x for x, ok in (("text-retrieval", has_text), ("flat-AV", "flat_av" in arms_correct)) if not ok]
        return {"verdict": INDET_FLATAV, "reason": f"significant, large localization headroom (gap {gap:.3f}, "
                f"LB95 {lb_ou['lb']:.3f}) that survives the DEAD/prior-answerable checks — but need [{', '.join(need)}]"
                " + a small video-SALMONN S check to resolve O13-saturation + justify the temporal-JOIN novelty "
                "before GREENLIGHT", "legs": legs}
    lb_of = paired_bootstrap_lb(arms_correct["oracle"], arms_correct["flat_av"], B=Bb)
    legs["flat_av"] = round(acc("flat_av"), 4)
    legs["lb95_oracle_minus_flat_av"] = round(lb_of["lb"], 4)
    if lb_of["lb"] <= 0.0:
        return {"verdict": INDET_FLATAV, "reason": f"LB95(oracle-flat_av)={lb_of['lb']:.3f}<=0 — a flat "
                "non-relational AV retriever captures the headroom; the temporal-JOIN novelty is NOT justified "
                "(rescope/human)", "legs": legs}
    # 5. GREENLIGHT: significant non-text, non-flat-AV headroom -> build the audio-first relational join retriever
    return {"verdict": GREEN, "reason": f"LB95(oracle-uniform)={lb_ou['lb']:.3f}>0, gap {gap:.3f}>=H, text "
            f"captures {(txt-uni)/gap:.0%}(<S), LB95(oracle-flat_av)={lb_of['lb']:.3f}>0 -> non-lexical "
            "audio-first RELATIONAL-JOIN headroom; build + eval vs video-SALMONN S + FLARE baselines", "legs": legs}


# ───────────────────────────────────── GPU/data-gated dispatch (skeletons) ──────────────────────────
_OMNI_SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
             "perceiving auditory and visual inputs, as well as generating text and speech.")
_CLIP_DIR = os.environ.get("LVOMNI_CLIP_CACHE", os.path.join(DEFAULT_DATA, "_clips"))


def _load_omni(model_id: str = DEFAULT_MODEL):
    """GPU: load Qwen2.5-Omni-7B (bf16/cuda/sdpa). MC scoring uses the THINKER submodule forward (the
    understanding half — no Talker/speech). Lazy torch import; force IPv4 (the rig hangs on IPv6)."""
    import socket
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: ([x for x in _o(h, p, *a, **k) if x[0] == socket.AF_INET]
                                                or _o(h, p, *a, **k))
    # qwen_omni_utils decodes audio via audioread, which searches PATH for ffmpeg/avconv — the ml env's
    # ffmpeg is NOT on PATH under an absolute-python invocation (the GPU smoke caught this). Put it on PATH.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    proc = Qwen2_5OmniProcessor.from_pretrained(model_id)
    return model, proc


def _clip_window(video_path: str, a: float, b: float) -> str:
    """ffmpeg-clip [a,b] (re-encoded 360p/16kHz-mono so the short clip is seekable+small) to a cache."""
    import subprocess
    os.makedirs(_CLIP_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    out = os.path.join(_CLIP_DIR, f"{stem}_{int(a)}_{int(b)}.mp4")
    if os.path.exists(out) and os.path.getsize(out) > 1024:
        return out
    ff = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    cmd = [ff, "-y", "-ss", str(a), "-to", str(b), "-i", video_path, "-map", "0:v:0?", "-map", "0:a:0?",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-vf", "scale=-2:360",
           "-c:a", "aac", "-ac", "1", "-ar", "16000", out]
    try:
        subprocess.run(cmd, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        return video_path
    return out if os.path.exists(out) and os.path.getsize(out) > 1024 else video_path


def _frames_pil(video_path: str, a: float, b: float, max_frames: int, max_side: Optional[int] = None):
    """pyav seek-sampled frames over [a,b] (b<=a -> whole video) as PIL. thread_count=1 dodges the libswscale
    'Resource temporarily unavailable' error that breaks torchvision's (deprecated) video reader — the GPU
    smoke caught that; we bypass qwen's video backend and feed IMAGES + a separate audio track instead.
    max_side (if set) downscales each frame so max(H,W)<=max_side — REQUIRED for long-video arms: 64 native
    720p frames = ~76.8K tokens >> Omni's 32K context (the CG-Bench Phase-2 smoke caught this)."""
    import av
    from PIL import Image
    out = []
    try:
        c = av.open(video_path)
        s = c.streams.video[0]
        s.thread_type = "NONE"
        s.codec_context.thread_count = 1
        tb = float(s.time_base)
        dur = (b - a) if b > a else (float(s.duration) * tb if s.duration else 60.0)
        base = a if b > a else 0.0
        for i in range(max_frames):
            t = base + (i + 0.5) * dur / max_frames
            try:
                c.seek(int(t / tb), stream=s, backward=True)
                for fr in c.decode(s):
                    im = Image.fromarray(fr.to_ndarray(format="rgb24"))
                    if max_side and max(im.size) > max_side:
                        im.thumbnail((max_side, max_side))
                    out.append(im)
                    break
            except Exception:  # noqa: BLE001 — skip a bad seek, keep the rest
                continue
        c.close()
    except Exception:  # noqa: BLE001
        return []
    return out[:max_frames]


def _audio_wav(video_path: str, a: float, b: float) -> Optional[str]:
    """ffmpeg-extract [a,b] audio -> 16kHz mono wav (cached). None if the stream has no audio / fails."""
    import subprocess
    os.makedirs(_CLIP_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    out = os.path.join(_CLIP_DIR, f"{stem}_{int(a)}_{int(b)}_a.wav")
    if os.path.exists(out) and os.path.getsize(out) > 1024:
        return out
    ff = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    cmd = [ff, "-y"] + (["-ss", str(a), "-to", str(b)] if b > a else []) + \
          ["-i", video_path, "-vn", "-ac", "1", "-ar", "16000", out]
    try:
        subprocess.run(cmd, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        return None
    return out if os.path.exists(out) and os.path.getsize(out) > 1024 else None


def _mc_prompt(question: str, options: Sequence[str]) -> str:
    """LVOmniBench options are already letter-prefixed ('A. Wife') — do NOT double-prefix."""
    return (f"{question}\n" + "\n".join(str(o) for o in options)
            + "\nAnswer with ONLY the single letter (A, B, C, or D) of the correct option.")


def _letter_token_ids(proc):
    tok = proc.tokenizer
    ids = {}
    for L in LETTERS:
        cand = set()
        for form in (L, " " + L):
            e = tok.encode(form, add_special_tokens=False)
            if e:
                cand.add(e[0])
        ids[L] = sorted(cand)
    return ids


def _score_mc_letters(model, proc, conversation, letter_ids) -> Tuple[str, float]:
    """One THINKER forward; next-token logits restricted to the A/B/C/D token ids -> softmax over the four
    -> (letter, confidence=max normalized prob). No generation. Audio (when present) is a SEPARATE modality
    in the conversation, so use_audio_in_video=False (we feed images + audio, not a video track)."""
    import torch
    from qwen_omni_utils import process_mm_info
    text = proc.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = proc(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                  padding=True, use_audio_in_video=False)
    inputs = inputs.to(model.device)
    thinker = getattr(model, "thinker", model)
    with torch.no_grad():
        out = thinker(**inputs, use_audio_in_video=False)
    logits = out.logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    scores = {L: float(sum(float(probs[i]) for i in ids)) for L, ids in letter_ids.items()}
    tot = sum(scores.values()) or 1.0
    best = max(scores, key=scores.get)
    return best, scores[best] / tot


def run_omni_mc(model, proc, item: dict, window: Optional[Tuple[float, float]], use_audio: bool,
                fps: float, letter_ids, with_video: bool = True, max_frames: int = 16,
                log: Optional[dict] = None) -> Tuple[Optional[str], float]:
    """One MC scoring pass, bypassing qwen's (broken) video reader: pyav-extract FRAMES (as images) + an
    optional ffmpeg-extracted AUDIO wav (separate modality). with_video=False -> blind text-only reader;
    window=None -> whole video (frames seek-sampled across the whole thing). `fps` is unused here (kept for
    call-site compatibility; frame count is governed by max_frames)."""
    content = []
    if with_video:
        vpath = item["video_path"]
        if not os.path.exists(vpath):
            if log is not None:
                log.setdefault("missing_video", []).append(item.get("video_id"))
            return None, float("nan")
        a, b = window if window is not None else (0.0, 0.0)
        frames = _frames_pil(vpath, a, b, max_frames)
        if not frames:
            if log is not None:
                log.setdefault("errors", []).append(f"{item.get('video_id')}:no_frames")
            return None, float("nan")
        content.extend({"type": "image", "image": im} for im in frames)
        if use_audio and window is not None:                 # per-window audio (whole-video audio is infeasible)
            wav = _audio_wav(vpath, a, b)                     # ffmpeg -ss/-to seeks the window in the original
            if wav:
                content.append({"type": "audio", "audio": wav})
    content.append({"type": "text", "text": _mc_prompt(item["question"], item["options"])})
    conv = [{"role": "system", "content": [{"type": "text", "text": _OMNI_SYS}]},
            {"role": "user", "content": content}]
    try:
        return _score_mc_letters(model, proc, conv, letter_ids)
    except Exception as e:  # noqa: BLE001 — a dead/OOM item must not kill the run; caller logs it
        if log is not None:
            log.setdefault("errors", []).append(f"{item.get('video_id')}:{type(e).__name__}:{str(e)[:80]}")
        return None, float("nan")


def uniform_subsample_arm(model, proc, item: dict, letter_ids, max_frames: int = 64,
                          log: Optional[dict] = None) -> Tuple[Optional[str], float]:
    """Whole video, AV, uniformly subsampled to ~max_frames (fps=max_frames/duration) — the naive
    full-context-infeasible baseline (NO localization). v1 limitation (documented): leans on Omni's own
    long-video budgeting; the matched-budget 'see-everything-compressed' variant is the A5b refinement."""
    dur = float(item.get("duration_s") or 0.0) or 600.0
    fps = max(0.05, min(1.0, max_frames / dur))
    return run_omni_mc(model, proc, item, None, use_audio=True, fps=fps, letter_ids=letter_ids,
                       max_frames=max_frames, log=log)


def oracle_windows_arm(model, proc, item: dict, letter_ids, K: int = 8, win_s: float = 120.0,
                       fps: float = 1.0, win_frames: int = 16, log: Optional[dict] = None) -> Dict[str, object]:
    """HARDENED ceiling (codex #1): FIXED global budget of K windows uniformly spanning the video (K NOT
    duration-dependent). Per window -> (answer, confidence). Returns the VALID confidence-routed oracle
    (single-selection, no multiplicity) + supplementary best-of-K (chance-adjust with best_of_k_null_rate)."""
    dur = float(item.get("duration_s") or 0.0) or 600.0
    centers = [dur / 2.0] if dur <= win_s else [(i + 0.5) * dur / K for i in range(K)]
    answers, confs = [], []
    for c in centers:
        a, b = max(0.0, c - win_s / 2.0), min(dur, c + win_s / 2.0)
        ans, conf = run_omni_mc(model, proc, item, (a, b), use_audio=True, fps=fps, letter_ids=letter_ids,
                                max_frames=win_frames, log=log)
        answers.append(ans)
        confs.append(0.0 if conf != conf else conf)          # NaN (dead window) -> 0 confidence
    gold = item["answer"]
    return {"answers": answers, "confs": confs, "K": len(centers),
            "oracle_correct": oracle_confidence_routed(answers, confs, gold),
            "best_of_k_correct": best_of_k_any([mc_correct(a, gold) for a in answers])}


def blind_reader_arm(model, proc, item: dict, letter_ids, log: Optional[dict] = None
                     ) -> Tuple[Optional[str], float]:
    """Closed-book control: question + options, NO video/audio (SCC/D1 leg)."""
    return run_omni_mc(model, proc, item, None, use_audio=False, fps=1.0, letter_ids=letter_ids,
                       with_video=False, log=log)


def flat_av_arm(model, proc, item: dict, K: int) -> Optional[str]:
    """A5b GPU: FLAT (non-relational) AV retrieval control (codex #3/E) — retrieve top window(s) by
    audio+visual relevance (CLAP/SigLIP) to the query WITHOUT a temporal join, then read. GREENLIGHT requires
    the confidence-routed oracle to BEAT this. Built only if the cheap-kill core shows localization headroom."""
    raise NotImplementedError("A5b: audio+visual relevance retrieval (no temporal join) -> reader.")


def text_retrieval_arm(model, proc, item: dict, transcript_segments, budget_s: float, method: str = "bm25"
                       ) -> Optional[str]:
    """A5b GPU+data: BM25/dense over ASR/subs + captions -> top segment windows -> reader (the O13
    textualizable-panel arm; built only if the cheap-kill core shows localization headroom)."""
    raise NotImplementedError("A5b: ASR/subs + captions -> BM25/dense rank -> top windows -> reader.")


# ─────────────────────────────────────────── run driver (GPU) ───────────────────────────────────────
def run_ceiling(data_dir: str, out_json: str, K: int = 8, win_s: float = 120.0, uniform_frames: int = 64,
                oracle_fps: float = 1.0, smoke: int = 0, model_id: str = DEFAULT_MODEL, seed: int = 0,
                per_stratum: int = 40) -> Dict[str, object]:
    """A6: the cheap-kill core (uniform / oracle-K / blind). Honors the PINNED subset if present. Writes the
    stratified report + the hardened verdict. text_ret/flat_av are A5b (only if this shows headroom)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import torch
    items = load_lvomnibench(data_dir)
    sub = select_ceiling_subset(items, per_stratum=per_stratum, seed=seed)
    pin_path = os.path.join(data_dir, "_ceiling_subset_pin.json")
    if os.path.exists(pin_path):
        qids = set(json.load(open(pin_path)).get("question_ids", []))
        sub = [it for it in sub if it["question_id"] in qids] or sub    # freeze integrity: pinned items only
    if smoke:
        sub = [sub[i] for i in range(0, len(sub), max(1, len(sub) // smoke))][:smoke]  # spread across strata
    print(f"[lvomni] run: {len(sub)} items (K={K}, win_s={win_s}, uniform_frames={uniform_frames})", flush=True)
    model, proc = _load_omni(model_id)
    letter_ids = _letter_token_ids(proc)
    log: Dict[str, object] = {}
    rows = []
    for i, it in enumerate(sub):
        uni_ans, _ = uniform_subsample_arm(model, proc, it, letter_ids, max_frames=uniform_frames, log=log)
        blind_ans, _ = blind_reader_arm(model, proc, it, letter_ids, log=log)
        orc = oracle_windows_arm(model, proc, it, letter_ids, K=K, win_s=win_s, fps=oracle_fps, log=log)
        g = it["answer"]
        rows.append({"qid": it["question_id"], "audio": it["required_audio"], "gold": g,
                     "uniform": mc_correct(uni_ans, g), "blind": mc_correct(blind_ans, g),
                     "oracle": bool(orc["oracle_correct"]), "best_of_k": bool(orc["best_of_k_correct"])})
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()
            print(f"[lvomni] {i + 1}/{len(sub)} (errors={len(log.get('errors', []))})", flush=True)
    arms = {"uniform": [r["uniform"] for r in rows], "oracle": [r["oracle"] for r in rows],
            "blind_reader": [r["blind"] for r in rows]}
    strata = [r["audio"] for r in rows]
    verdict = ceiling_verdict(arms, strata)
    strat = stratified_report({**arms, "best_of_k": [r["best_of_k"] for r in rows]}, strata)
    result = {"probe": "lvomni_ceiling_cheap_kill_core", "n": len(rows), "smoke": smoke,
              "config": {"K": K, "win_s": win_s, "uniform_frames": uniform_frames, "oracle_fps": oracle_fps,
                         "model_id": model_id, "seed": seed, "per_stratum": per_stratum},
              "accuracies": {k: round(arm_accuracy(v), 4) for k, v in arms.items()},
              "best_of_k_acc": round(arm_accuracy([r["best_of_k"] for r in rows]), 4),
              "best_of_k_null": round(best_of_k_null_rate(K), 4),
              "blind_majority_floor": round(blind_majority_floor(sub), 4),
              "stratified": strat, "verdict": verdict, "log": {k: (len(v) if isinstance(v, list) else v)
                                                               for k, v in log.items()}, "rows": rows}
    print(f"[lvomni] VERDICT={verdict['verdict']} :: {verdict['reason']}", flush=True)
    print(f"[lvomni] acc: oracle={result['accuracies']['oracle']} uniform={result['accuracies']['uniform']} "
          f"blind={result['accuracies']['blind_reader']} | best_of_{K}={result['best_of_k_acc']} "
          f"(null {result['best_of_k_null']}) | blind_floor={result['blind_majority_floor']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[lvomni] wrote -> {out_json}", flush=True)
    return result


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


def _e5_best_of_k_and_accuracy() -> None:
    assert best_of_k_any([False, False, True, False]) is True
    assert best_of_k_any([False, False]) is False
    assert abs(arm_accuracy([True, False, True, True]) - 0.75) < 1e-9


def _pref(n: int, acc: float) -> List[bool]:
    """Nested prefix bool vector (first round(acc*n) True) — higher-acc arms DOMINATE lower ones item-wise,
    so paired-bootstrap LBs are clean/positive when accuracies differ (and exactly 0 when identical)."""
    k = round(acc * n)
    return [i < k for i in range(n)]


def _arms(n=120, **accs) -> Dict[str, List[bool]]:
    return {k: _pref(n, a) for k, a in accs.items()}


def _e6_verdict_dead_reader() -> None:
    # gap 0.05 < H (oracle clearly > blind so NOT prior-answerable) -> DEAD reader-ceiling
    v = ceiling_verdict(_arms(uniform=0.33, oracle=0.38, text_ret=0.34, blind_reader=0.20))
    assert v["verdict"] == DEAD and "reader" in v["reason"], v
    # oracle ~ chance -> DEAD instrument
    v0 = ceiling_verdict(_arms(uniform=0.24, oracle=0.26, text_ret=0.25, blind_reader=0.24))
    assert v0["verdict"] == DEAD and "chance" in v0["reason"], v0


def _e7_verdict_text_saturated() -> None:
    # gap 0.30; text captures 0.24/0.30 = 80% >= S -> text-saturated
    v = ceiling_verdict(_arms(uniform=0.30, oracle=0.60, text_ret=0.54, blind_reader=0.20))
    assert v["verdict"] == TEXT_SAT, v


def _e8_verdict_greenlight() -> None:
    # gap 0.30; text captures only 20% < S; flat_av 0.40 < oracle 0.60 -> GREENLIGHT (join headroom)
    v = ceiling_verdict(_arms(uniform=0.30, oracle=0.60, text_ret=0.36, blind_reader=0.20, flat_av=0.40))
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


def _e11_verdict_prior_answerable_and_flatav() -> None:
    # (a) oracle NOT significantly above the no-video blind reader (identical vectors -> LB=0) -> DEAD prior
    v = ceiling_verdict(_arms(uniform=0.40, oracle=0.58, text_ret=0.45, blind_reader=0.58))
    assert v["verdict"] == DEAD and "prior-answerable" in v["reason"], v
    # (b) real non-text headroom but NO flat_av arm supplied -> cannot GREENLIGHT (join novelty unjustified)
    v2 = ceiling_verdict(_arms(uniform=0.30, oracle=0.60, text_ret=0.36, blind_reader=0.20))
    assert v2["verdict"] == INDET_FLATAV and "flat-AV" in v2["reason"], v2
    # (c) a FLAT AV retriever (0.60) captures all the headroom -> oracle-flat_av LB<=0 -> not GREENLIGHT
    v3 = ceiling_verdict(_arms(uniform=0.30, oracle=0.60, text_ret=0.36, blind_reader=0.20, flat_av=0.60))
    assert v3["verdict"] == INDET_FLATAV and "flat" in v3["reason"], v3
    # (d) gap significant but below the denominator floor (0.10 < 0.12) -> INDETERMINATE (inconclusive)
    v4 = ceiling_verdict(_arms(uniform=0.30, oracle=0.40, text_ret=0.33, blind_reader=0.18))
    assert v4["verdict"] == INDET and "denom_floor" in v4["reason"], v4


def _e12_oracle_and_bootstrap() -> None:
    # confidence-routed oracle: picks the max-confidence window's answer (NOT best-of-K)
    assert oracle_confidence_routed(["A", "C", "B"], [0.1, 0.9, 0.3], "C") is True      # routes to window 1
    assert oracle_confidence_routed(["A", "C", "B"], [0.9, 0.1, 0.3], "C") is False     # routes to wrong window
    assert oracle_confidence_routed([], [], "A") is False
    # best-of-K multiplicity floor (codex #1): 1-(0.75)^K
    assert abs(best_of_k_null_rate(1) - 0.25) < 1e-9 and abs(best_of_k_null_rate(10) - (1 - 0.75 ** 10)) < 1e-9
    assert best_of_k_any([False, True, False]) is True and best_of_k_any([False]) is False
    # paired bootstrap LB: a strictly dominates b -> LB>0; identical -> LB==0
    n = 100
    lb_pos = paired_bootstrap_lb(_pref(n, 0.6), _pref(n, 0.3), B=500, seed=1)
    assert lb_pos["lb"] > 0 and abs(lb_pos["delta"] - 0.30) < 1e-9, lb_pos
    lb_zero = paired_bootstrap_lb(_pref(n, 0.5), _pref(n, 0.5), B=500, seed=1)
    assert lb_zero["lb"] == 0.0 and lb_zero["delta"] == 0.0, lb_zero
    # stratified report: macro vs distribution-weighted differ under oversampling
    strata = ["speech"] * 2 + ["music"] * 2 + ["sound"] * 2         # speech[T,T]=1.0 music[F,F]=0.0 sound[T,F]=0.5
    rep = stratified_report({"oracle": [True, True, False, False, True, False]}, strata)
    assert abs(rep["oracle"]["macro"] - (1.0 + 0.0 + 0.5) / 3) < 1e-9, rep
    assert rep["oracle"]["weighted"] != rep["oracle"]["macro"]      # weights speech more -> differs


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
    ap.add_argument("--run", action="store_true", help="GPU: run the cheap-kill core (uniform/oracle-K/blind)")
    ap.add_argument("--out", default="research/lvomni_ceiling_result.json")
    ap.add_argument("--smoke", type=int, default=0, help="run on K items spread across strata (path check)")
    ap.add_argument("--K", type=int, default=8, help="fixed global oracle window budget")
    ap.add_argument("--win-s", type=float, default=120.0)
    ap.add_argument("--uniform-frames", type=int, default=64)
    ap.add_argument("--oracle-fps", type=float, default=1.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [("e1_parse_mc", _e1_parse_mc), ("e2_mc_correct", _e2_mc_correct),
             ("e3_answer_to_letter", _e3_answer_to_letter), ("e4_tile_windows", _e4_tile_windows),
             ("e5_best_of_k_and_accuracy", _e5_best_of_k_and_accuracy),
             ("e6_verdict_dead_reader", _e6_verdict_dead_reader),
             ("e7_verdict_text_saturated", _e7_verdict_text_saturated),
             ("e8_verdict_greenlight", _e8_verdict_greenlight),
             ("e9_loader_gated_and_schema", _e9_loader_gated_and_schema),
             ("e10_subset_and_blind", _e10_subset_and_blind),
             ("e11_verdict_prior_answerable_and_flatav", _e11_verdict_prior_answerable_and_flatav),
             ("e12_oracle_and_bootstrap", _e12_oracle_and_bootstrap)],
            "lvomni_ceiling")
    if args.inspect:
        items = load_lvomnibench(args.data)
        import collections
        print(f"[lvomni] {len(items)} items")
        for k in ("required_audio", "qtype", "difficulty"):
            print(f"  by {k}:", dict(collections.Counter(it[k] for it in items)))
        print("  answer dist:", dict(collections.Counter(it["answer"] for it in items)))
        return 0
    if args.run:
        run_ceiling(args.data, args.out, K=args.K, win_s=args.win_s, uniform_frames=args.uniform_frames,
                    oracle_fps=args.oracle_fps, smoke=args.smoke, model_id=args.model)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
