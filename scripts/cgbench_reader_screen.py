"""cgbench_reader_screen — the READER-COMPETENCE screen (BASED-MM, post-LVOmniBench pivot).

WHY: LVOmniBench came back DEAD_READER_CEILING, but it is near-floor for a 7B reader EVEN BLIND, so it was
too hard to even detect a retrieval benefit — and it ships NO gold evidence timestamps, so its "oracle" was
only a confidence-routed proxy. Before building ANY AV-retrieval method, screen for the PRECONDITION every
dead cell (SCC/D1/LVOmniBench) arguably failed: is the ≤9B reader COMPETENT when handed the RIGHT evidence?

CG-Bench gives a TRUE oracle: per-question GOLD `clue_intervals` (seconds) over long videos (~10-46 min).
Three arms on Qwen2.5-Omni-7B (variable-length MC A..):
  gold_oracle : feed ONLY the gold clue-interval frames+audio (the true answer-bearing evidence).
  uniform     : whole video, visual frames subsampled (full-context infeasible -> retrieval IS the panel).
  blind       : question + choices, NO video/audio (closed-book prior).
VERDICT (reader-competence, NOT the ceiling-probe tree):
  READER_COMPETENT_CELL_VIABLE : gold_oracle is COMPETENT (>= T_COMPETENT absolute) AND LB95(gold-blind)>0
                                 AND LB95(gold-uniform)>0 -> the reader USES good evidence AND localization
                                 matters -> a cell where an AV retriever can win. BUILD the retriever.
  READER_WALL_CONFIRMED        : gold_oracle ~ blind OR ~ floor (LB95(gold-blind)<=0 or gold < T_COMPETENT)
                                 -> even PERFECT evidence doesn't lift the reader -> no retrieval method wins
                                 (the ≤9B reader wall, now with a gold oracle -> the strongest form).
  LOCALIZATION_IRRELEVANT      : gold_oracle competent AND > blind, but NOT > uniform (LB95(gold-uniform)<=0)
                                 -> the whole-video glance already suffices -> retrieval adds nothing here.
  INDETERMINATE                : middle -> human.

Reuses lvomni_ceiling primitives (frame/audio extraction, THINKER letter-scoring, paired-bootstrap,
stratified report). `--selftest` touches NO torch/model/network. GPU: `--run [--smoke K]`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC
import lvomni_ceiling as LV   # reuse: _load_omni,_frames_pil,_audio_wav,_score_mc_letters,mc_correct,
#                                       paired_bootstrap_lb, arm_accuracy, stratified_report, _OMNI_SYS

# ─────────────────────────── DRAFT screen bars (freeze at dispatch; git+chmod444+sha256) ────────────
T_COMPETENT = 0.55            # gold-oracle absolute floor to call the reader "competent given evidence"
H_USES_EVIDENCE = 0.10        # gold_oracle - blind must clear this (point) + LB95>0 (reader uses the clue)
LETTERS_MAX = "ABCDEFGH"      # CG-Bench choices are variable-length (up to ~7)
MAX_SIDE = 720                # faithful cap = CG-Bench's native 720p (no-op for 720p, downscales any higher).
#   The overflow was ONLY the uniform arm (64 native frames = ~76.8K > 32K). The earlier 420px cap ALSO
#   downscaled gold_oracle (16f, which fit natively) and DEGRADED it (0.683 native -> 0.466 @420p). So we
#   keep 720p and instead cap the uniform FRAME COUNT: gold 16f + uniform 20f @720p (~1175 tok/f) each
#   ~19-24K, both < 32K, SAME resolution -> a clean localization comparison (which frames, not how sharp).

VIABLE = "READER_COMPETENT_CELL_VIABLE"
WALL = "READER_WALL_CONFIRMED"
LOC_IRREL = "LOCALIZATION_IRRELEVANT"
NEEDS_P2 = "READER_COMPETENT_NEEDS_LOCALIZATION_CHECK"   # Phase-1 pass: gold>>blind; run Phase-2 uniform
INDET = "INDETERMINATE_HUMAN"

DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_DATA = "data/cgbench"


# ─────────────────────────────────── CG-Bench loader (CPU-real; data-gated) ─────────────────────────
def load_cgbench(data_dir: str = DEFAULT_DATA, split: str = "mini") -> List[dict]:
    """Load CG-Bench items. DATA-GATED (raises if the gated dataset annotation is absent). Real schema
    (verified 2026-07-13): qid, video_uid, question, answer(text), choices(list, VARIABLE len),
    right_answer(LETTER), clue_intervals([[s,e],...] seconds = GOLD evidence), domain, sub_category,
    duration(seconds)."""
    fn = os.path.join(data_dir, f"cgbench_{split}.json" if split != "full" else "cgbench.json")
    if not os.path.exists(fn):
        raise FileNotFoundError(f"{fn} not found — CG-Bench (CG-Bench/CG-Bench) is GATED on HF; request "
                                "access, then snapshot_download the annotation + subset videos.")
    raw = json.load(open(fn, encoding="utf-8"))
    items_in = raw if isinstance(raw, list) else (raw.get("data") or list(raw.values())[0])
    out = []
    for it in items_in:
        choices = list(it["choices"])
        vid = str(it["video_uid"])
        qid = str(it.get("qid", ""))
        out.append({
            "qid": qid,
            "video_id": vid,
            "video_path": os.path.join(data_dir, "cg_videos_720p", f"{vid}.mp4"),
            "clue_video_path": os.path.join(data_dir, "clue_videos", f"{qid}.mp4"),  # pre-cut gold segment
            "question": str(it["question"]),
            "choices": [str(c) for c in choices],
            "n_choices": len(choices),
            "answer": str(it["right_answer"]).strip().upper()[:1],   # gold LETTER
            "clue_intervals": [[float(a), float(b)] for a, b in (it.get("clue_intervals") or [])],
            "duration_s": float(it.get("duration", 0.0)),
            "domain": str(it.get("domain", "unknown")),
            "sub_category": str(it.get("sub_category", "unknown")),
        })
    return out


def _mc_prompt_var(question: str, choices: Sequence[str]) -> str:
    """Variable-length MC prompt with explicit letter-prefixed options."""
    letters = LETTERS_MAX[:len(choices)]
    opts = "\n".join(f"{L}. {c}" for L, c in zip(letters, choices))
    return (f"{question}\n{opts}\nAnswer with ONLY the single letter "
            f"({', '.join(letters[:-1])} or {letters[-1]}) of the correct option.")


# ───────────────────────────────── gold-evidence framing (CPU-real) ─────────────────────────────────
def frames_for_intervals(intervals: Sequence[Sequence[float]], max_frames: int) -> List[Tuple[float, float, int]]:
    """Distribute max_frames across the gold clue intervals proportional to their length (>=1 each).
    Returns [(a, b, n_frames_for_this_interval), ...]. Pure planning (no decode) -> CPU-testable."""
    ivs = [(float(a), float(b)) for a, b in intervals if b > a]
    if not ivs:
        return []
    total = sum(b - a for a, b in ivs) or 1.0
    plan, used = [], 0
    for i, (a, b) in enumerate(ivs):
        n = max(1, round(max_frames * (b - a) / total)) if i < len(ivs) - 1 else max(1, max_frames - used)
        plan.append((a, b, n))
        used += n
    return plan


# ─────────────────────────────────── the reader-competence verdict (CPU-real) ───────────────────────
def screen_verdict(arms_correct: Dict[str, Sequence[bool]], bars: Optional[Dict[str, float]] = None
                   ) -> Dict[str, object]:
    """arms_correct: per-item BOOL vectors (aligned) for gold_oracle, uniform, blind. Ordered, fail-closed.
    Gates on paired-bootstrap LB95 (not point deltas)."""
    b = bars or {}
    Tc = float(b.get("T_competent", T_COMPETENT))
    H = float(b.get("H_uses_evidence", H_USES_EVIDENCE))
    Bb = int(b.get("bootstrap_B", 2000))

    has_uniform = "uniform" in arms_correct
    def acc(k):
        return LV.arm_accuracy(arms_correct[k])
    gold, blind = acc("gold_oracle"), acc("blind")
    lb_gb = LV.paired_bootstrap_lb(arms_correct["gold_oracle"], arms_correct["blind"], B=Bb)
    legs = {"gold_oracle": round(gold, 4), "blind": round(blind, 4),
            "gold_minus_blind": round(gold - blind, 4), "lb95_gold_minus_blind": round(lb_gb["lb"], 4),
            "T_competent": Tc, "H_uses_evidence": H, "n": lb_gb["n"]}
    # 1. reader wall (Phase-1 decisive): even the GOLD oracle isn't competent, OR it doesn't beat the prior
    if gold < Tc or lb_gb["lb"] <= 0.0 or (gold - blind) < H:
        return {"verdict": WALL, "reason": f"gold-oracle {gold:.3f} < T_competent {Tc}, OR LB95(gold-blind)="
                f"{lb_gb['lb']:.3f}<=0 / gap {gold-blind:.3f}<H={H} — even PERFECT evidence doesn't lift the "
                "≤9B reader (the reader wall, gold-oracle form)", "legs": legs}
    # Phase-1 (no uniform arm): the reader IS competent + uses the clue -> proceed to Phase-2 for localization
    if not has_uniform:
        return {"verdict": NEEDS_P2, "reason": f"gold-oracle {gold:.3f}>=T_competent AND LB95(gold-blind)="
                f"{lb_gb['lb']:.3f}>0 — the ≤9B reader IS competent given gold evidence; run Phase-2 (uniform "
                "whole-video arm on full videos) to check whether localization/retrieval actually matters", "legs": legs}
    uni = acc("uniform")
    lb_gu = LV.paired_bootstrap_lb(arms_correct["gold_oracle"], arms_correct["uniform"], B=Bb)
    legs["uniform"] = round(uni, 4)
    legs["gold_minus_uniform"] = round(gold - uni, 4)
    legs["lb95_gold_minus_uniform"] = round(lb_gu["lb"], 4)
    # 2. localization irrelevant: reader competent + uses evidence, but the whole-video glance already suffices
    if lb_gu["lb"] <= 0.0:
        return {"verdict": LOC_IRREL, "reason": f"gold-oracle competent ({gold:.3f}) + beats blind, but "
                f"LB95(gold-uniform)={lb_gu['lb']:.3f}<=0 — the uniform whole-video glance already suffices; "
                "localization/retrieval adds nothing here", "legs": legs}
    # 3. VIABLE: competent + uses the clue + localization matters -> an AV retriever can win here
    return {"verdict": VIABLE, "reason": f"gold-oracle {gold:.3f}>=T_competent, LB95(gold-blind)="
            f"{lb_gb['lb']:.3f}>0, LB95(gold-uniform)={lb_gu['lb']:.3f}>0 — the ≤9B reader IS competent given "
            "the right evidence AND localization matters -> a cell where AV retrieval can win. Build.", "legs": legs}


# ───────────────────────────────────── GPU arms (reuse lvomni primitives) ───────────────────────────
def _letter_ids_upto(proc, n: int):
    tok = proc.tokenizer
    ids = {}
    for L in LETTERS_MAX[:n]:
        cand = set()
        for form in (L, " " + L):
            e = tok.encode(form, add_special_tokens=False)
            if e:
                cand.add(e[0])
        ids[L] = sorted(cand)
    return ids


def _score_item(model, proc, item: dict, frames, wav: Optional[str]) -> Tuple[Optional[str], float]:
    """Build a CG-Bench MC conversation (images [+ audio] + variable-choice prompt), score over the item's
    own choice letters via the THINKER (reuse LV._score_mc_letters)."""
    content = [{"type": "image", "image": im} for im in frames]
    if wav:
        content.append({"type": "audio", "audio": wav})
    content.append({"type": "text", "text": _mc_prompt_var(item["question"], item["choices"])})
    conv = [{"role": "system", "content": [{"type": "text", "text": LV._OMNI_SYS}]},
            {"role": "user", "content": content}]
    lid = _letter_ids_upto(proc, item["n_choices"])
    return LV._score_mc_letters(model, proc, conv, lid)


def gold_oracle_arm(model, proc, item: dict, max_frames: int = 16, log: Optional[dict] = None
                    ) -> Tuple[Optional[str], float]:
    """Feed ONLY the gold clue evidence (the true answer-bearing segment). PREFERS the pre-cut clue segment
    `clue_videos/{qid}.mp4` (whole = the gold evidence CG-Bench ships); falls back to clipping the
    clue_intervals from the full video if the segment is absent."""
    clue = item.get("clue_video_path", "")
    if os.path.exists(clue):
        frames = LV._frames_pil(clue, 0.0, 0.0, max_frames, max_side=MAX_SIDE)   # whole segment
        wav = LV._audio_wav(clue, 0.0, 0.0)
    else:
        vpath = item["video_path"]
        if not os.path.exists(vpath) or not item["clue_intervals"]:
            if log is not None:
                log.setdefault("skipped_gold", []).append(item["qid"])
            return None, float("nan")
        frames, wavs = [], []
        for a, b, nf in frames_for_intervals(item["clue_intervals"], max_frames):
            frames.extend(LV._frames_pil(vpath, a, b, nf, max_side=MAX_SIDE))
            w = LV._audio_wav(vpath, a, b)
            if w:
                wavs.append(w)
        wav = wavs[0] if wavs else None
    if not frames:
        if log is not None:
            log.setdefault("errors", []).append(f"{item['qid']}:no_gold_frames")
        return None, float("nan")
    try:
        return _score_item(model, proc, item, frames, wav)
    except Exception as e:  # noqa: BLE001
        if log is not None:
            log.setdefault("errors", []).append(f"{item['qid']}:{type(e).__name__}:{str(e)[:60]}")
        return None, float("nan")


def uniform_arm(model, proc, item: dict, max_frames: int = 20, log: Optional[dict] = None
                ) -> Tuple[Optional[str], float]:
    """Whole video, visual frames subsampled across the whole thing (no audio; v1). max_frames capped +
    MAX_SIDE downscale so the long-video glance fits Omni's 32K context (smoke-caught overflow)."""
    vpath = item["video_path"]
    if not os.path.exists(vpath):
        if log is not None:
            log.setdefault("missing_video", []).append(item["video_id"])
        return None, float("nan")
    frames = LV._frames_pil(vpath, 0.0, 0.0, max_frames, max_side=MAX_SIDE)
    if not frames:
        return None, float("nan")
    try:
        return _score_item(model, proc, item, frames, None)
    except Exception as e:  # noqa: BLE001
        if log is not None:
            log.setdefault("errors", []).append(f"{item['qid']}:{type(e).__name__}:{str(e)[:60]}")
        return None, float("nan")


def blind_arm(model, proc, item: dict, log: Optional[dict] = None) -> Tuple[Optional[str], float]:
    """Closed-book: question + choices, NO video/audio."""
    try:
        return _score_item(model, proc, item, [], None)
    except Exception as e:  # noqa: BLE001
        if log is not None:
            log.setdefault("errors", []).append(f"{item['qid']}:{type(e).__name__}:{str(e)[:60]}")
        return None, float("nan")


def blind_majority_floor(items: Sequence[dict]) -> float:
    import collections
    c = collections.Counter(it["answer"] for it in items)
    return (c.most_common(1)[0][1] / len(items)) if items else 0.0


def mean_chance(items: Sequence[dict]) -> float:
    return float(np.mean([1.0 / max(2, it["n_choices"]) for it in items])) if items else 0.25


# ─────────────────────────────────────────── run driver (GPU) ───────────────────────────────────────
def select_subset(items: Sequence[dict], n: int, seed: int = 0) -> List[dict]:
    """Deterministic subset among items with a gold clue interval AND a long-enough video (full infeasible),
    stratified by sub_category. Sorted by qid then seeded permutation."""
    import collections
    elig = [it for it in items if it["clue_intervals"] and it["duration_s"] >= 300.0]
    by = collections.defaultdict(list)
    for it in elig:
        by[it["sub_category"]].append(it)
    rng = MC.get_rng(seed)
    per = max(1, n // max(1, len(by)))
    out = []
    for k in sorted(by):
        pool = sorted(by[k], key=lambda x: x["qid"])
        idx = sorted(rng.permutation(len(pool))[:per].tolist())
        out.extend(pool[i] for i in idx)
    return out[:n]


def run_screen(data_dir: str, out_json: str, n: int = 120, split: str = "mini", smoke: int = 0,
               model_id: str = DEFAULT_MODEL, gold_frames: int = 16, uniform_frames: int = 20,
               seed: int = 0, phase: int = 1) -> Dict[str, object]:
    """phase=1 (cheap-kill): clue segments only -> gold_oracle vs blind (decisive reader-competence test).
    phase=2: + full videos + uniform arm (localization check) — only run if Phase-1 is not WALL."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import torch
    items = load_cgbench(data_dir, split=split)
    keyfile = "clue_video_path" if phase == 1 else "video_path"
    items = [it for it in items if os.path.exists(it[keyfile])]          # only items whose media is present
    sub = select_subset(items, n=n, seed=seed)
    if smoke:
        sub = [sub[i] for i in range(0, len(sub), max(1, len(sub) // smoke))][:smoke]
    print(f"[cgbench] Phase-{phase} screen: {len(sub)} items (gold_frames={gold_frames}, "
          f"uniform_frames={uniform_frames}); media-present pool={len(items)}", flush=True)
    model, proc = LV._load_omni(model_id)
    log: Dict[str, object] = {}
    rows = []
    for i, it in enumerate(sub):
        g, _ = gold_oracle_arm(model, proc, it, max_frames=gold_frames, log=log)
        bl, _ = blind_arm(model, proc, it, log=log)
        row = {"qid": it["qid"], "sub": it["sub_category"], "gold_ans": it["answer"],
               "n_choices": it["n_choices"], "gold_oracle": LV.mc_correct(g, it["answer"]),
               "blind": LV.mc_correct(bl, it["answer"])}
        if phase >= 2:
            u, _ = uniform_arm(model, proc, it, max_frames=uniform_frames, log=log)
            row["uniform"] = LV.mc_correct(u, it["answer"])
        rows.append(row)
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()
            print(f"[cgbench] {i + 1}/{len(sub)} (errors={len(log.get('errors', []))})", flush=True)
    arms = {"gold_oracle": [r["gold_oracle"] for r in rows], "blind": [r["blind"] for r in rows]}
    if phase >= 2:
        arms["uniform"] = [r["uniform"] for r in rows]
    verdict = screen_verdict(arms)
    subcats = sorted(set(r["sub"] for r in rows))
    strat = LV.stratified_report(arms, [r["sub"] for r in rows], weights={s: 1.0 for s in subcats} or None)
    result = {"probe": "cgbench_reader_competence_screen", "phase": phase, "n": len(rows), "smoke": smoke,
              "accuracies": {k: round(LV.arm_accuracy(v), 4) for k, v in arms.items()},
              "mean_chance": round(mean_chance(sub), 4), "blind_majority_floor": round(blind_majority_floor(sub), 4),
              "config": {"n": n, "split": split, "gold_frames": gold_frames, "uniform_frames": uniform_frames,
                         "model_id": model_id, "seed": seed},
              "stratified": strat, "verdict": verdict,
              "log": {k: (len(v) if isinstance(v, list) else v) for k, v in log.items()}, "rows": rows}
    print(f"[cgbench] VERDICT={verdict['verdict']} :: {verdict['reason']}", flush=True)
    acc = result["accuracies"]
    print(f"[cgbench] acc: " + " ".join(f"{k}={v}" for k, v in acc.items())
          + f" | chance={result['mean_chance']} floor={result['blind_majority_floor']} "
          f"| errors={result['log'].get('errors', 0)} skipped_gold={result['log'].get('skipped_gold', 0)}",
          flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[cgbench] wrote -> {out_json}", flush=True)
    return result


# ───────────────────────────────────────────── selftests ────────────────────────────────────────────
def _pref(n, acc):
    k = round(acc * n)
    return [i < k for i in range(n)]


def _arms(n=120, **a):
    return {k: _pref(n, v) for k, v in a.items()}


def _e1_prompt_var() -> None:
    p = _mc_prompt_var("What color?", ["red", "green", "blue"])
    assert "A. red" in p and "C. blue" in p and "A, B or C" in p, p
    p7 = _mc_prompt_var("q", list("abcdefg"))
    assert "G. g" in p7 and "A, B, C, D, E, F or G" in p7, p7


def _e2_frames_for_intervals() -> None:
    plan = frames_for_intervals([[0, 10], [100, 110]], 16)            # equal length -> ~8/8
    assert len(plan) == 2 and sum(n for _, _, n in plan) == 16, plan
    plan2 = frames_for_intervals([[0, 30], [100, 110]], 16)           # 3:1 length -> more to the first
    assert plan2[0][2] > plan2[1][2] and sum(n for _, _, n in plan2) == 16, plan2
    assert frames_for_intervals([], 16) == [] and frames_for_intervals([[5, 5]], 16) == []


def _e3_verdict_wall() -> None:
    # gold-oracle not competent (0.42 < 0.55) -> reader wall even with gold evidence
    v = screen_verdict(_arms(gold_oracle=0.42, uniform=0.35, blind=0.30))
    assert v["verdict"] == WALL, v
    # gold competent but doesn't beat blind (gap < H) -> wall (prior-answerable form)
    v2 = screen_verdict(_arms(gold_oracle=0.60, uniform=0.40, blind=0.56))
    assert v2["verdict"] == WALL, v2


def _e4_verdict_loc_irrelevant() -> None:
    # gold competent + beats blind, but uniform already matches gold (LB(gold-uniform)<=0)
    v = screen_verdict(_arms(gold_oracle=0.70, uniform=0.70, blind=0.30))
    assert v["verdict"] == LOC_IRREL, v


def _e5_verdict_viable() -> None:
    # gold competent (0.72) >> blind (0.30) AND >> uniform (0.45) -> a cell where retrieval can win
    v = screen_verdict(_arms(gold_oracle=0.72, uniform=0.45, blind=0.30))
    assert v["verdict"] == VIABLE, v


def _e8_verdict_phase1() -> None:
    # Phase-1 (no uniform arm): gold competent (0.70) >> blind (0.30) -> NEEDS_PHASE2 (not WALL)
    v = screen_verdict(_arms(gold_oracle=0.70, blind=0.30))
    assert v["verdict"] == NEEDS_P2 and "uniform" not in v["legs"], v
    # Phase-1 wall: gold not competent -> WALL even without a uniform arm
    v2 = screen_verdict(_arms(gold_oracle=0.40, blind=0.33))
    assert v2["verdict"] == WALL, v2


def _e6_loader_gated_and_schema() -> None:
    import tempfile
    try:
        load_cgbench(tempfile.mkdtemp())
        assert False, "expected FileNotFoundError for the gated annotation"
    except FileNotFoundError as e:
        assert "GATED" in str(e)
    d = tempfile.mkdtemp()
    json.dump([{"qid": 14, "video_uid": "abc", "question": "what color?",
                "answer": "White", "choices": ["Gray", "White", "Blue"], "right_answer": "B",
                "clue_intervals": [[8, 11]], "domain": "Art", "sub_category": "Entity Perception",
                "duration": 2741}], open(os.path.join(d, "cgbench_mini.json"), "w"))
    items = load_cgbench(d)
    it = items[0]
    assert it["answer"] == "B" and it["n_choices"] == 3 and it["clue_intervals"] == [[8.0, 11.0]]
    assert it["duration_s"] == 2741.0 and it["video_path"].endswith("cg_videos_720p/abc.mp4")


def _e7_subset_and_floors() -> None:
    items = [{"qid": str(i), "answer": ("B" if i % 2 else "A"), "n_choices": (4 if i % 2 else 7),
              "clue_intervals": [[1, 2]] if i % 5 else [], "duration_s": (600 if i % 3 else 100),
              "sub_category": ["Perception", "Reasoning"][i % 2]} for i in range(60)]
    sub = select_subset(items, n=20, seed=0)
    assert all(s["clue_intervals"] and s["duration_s"] >= 300 for s in sub), "subset must be clue+long only"
    assert sub == select_subset(items, 20, 0)                          # deterministic
    assert abs(mean_chance([{"n_choices": 4}, {"n_choices": 7}]) - (0.25 + 1 / 7) / 2) < 1e-9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default="research/cgbench_screen_result.json")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--split", default="mini")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--gold-frames", type=int, default=16)
    ap.add_argument("--uniform-frames", type=int, default=20)
    ap.add_argument("--phase", type=int, default=1, help="1=clue-only gold-vs-blind; 2=+uniform full-video")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [("e1_prompt_var", _e1_prompt_var), ("e2_frames_for_intervals", _e2_frames_for_intervals),
             ("e3_verdict_wall", _e3_verdict_wall), ("e4_verdict_loc_irrelevant", _e4_verdict_loc_irrelevant),
             ("e5_verdict_viable", _e5_verdict_viable), ("e6_loader_gated_and_schema", _e6_loader_gated_and_schema),
             ("e7_subset_and_floors", _e7_subset_and_floors), ("e8_verdict_phase1", _e8_verdict_phase1)],
            "cgbench_reader_screen")
    if args.run:
        run_screen(args.data, args.out, n=args.n, split=args.split, smoke=args.smoke, model_id=args.model,
                   gold_frames=args.gold_frames, uniform_frames=args.uniform_frames, phase=args.phase)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
