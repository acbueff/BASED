#!/usr/bin/env python
"""audio_screen — Lane B (C4 audio: query-conditioned audio span selection) viability screen.

CPU-PREP ONLY (2026-07-14). No GPU run, no audio download, no git commit happened from this module's build.
The pure selection/gate logic below is built + CPU-selftested so it is ready if the human overrides the KILL
recommendation this session reached. Read `research/MM_LANES/HANDOFF_B_audio.md` first.

═══════════════════════════════════════════════════════════════════════════════════════════════════════
DECISIVE PRE-CHECK #1 — HeadRouter (arXiv 2604.23717) IS already query-conditioned.
Read directly from the PDF (Section 3.3, Eq 15-17, Algorithm 1), not just the abstract:
  Q_h = H_text W_h^Q ,  K_h = H_audio W_h^K                                              (Eq 15)
  A_h[j,k] = softmax_k( Q_h^(j) K_h^(k)T / sqrt(d_k) )                                   (Eq 16)
  p_h[k]   = (1/N_t) sum_j A_h[j,k]                                                      (Eq 17)
H_text is the ACTUAL input's text tokens (the task instruction/question) embedded through layers 0..M-1 of
the SAME forward pass (Algorithm 1, steps 2-4: "Embed the text tokens" -> "Forward the full sequence through
layers 0 to M-1" -> "Compute ... text-to-audio probe scores"). p_h[k] is literally "attention from the
question to audio token k", i.e. exactly Lane B's proposed primitive ("score audio spans by the model's own
question->audio attention"). HeadRouter's own delta over FastV/DART (which already do decoder-attention-based
query-conditioned pruning, Eq 6) is (i) probing one layer earlier with no RoPE (avoids FastV's positional
bias) and (ii) a per-input semantic/uniform/acoustic head-weight ROUTER on top of that query-conditioned
score. There is no query-AGNOSTIC strawman left to beat in this family.
HeadRouter Table 1 (Qwen2.5-Omni-7B, the SAME reader Lane B was to use), AudioMarathon, vanilla=100%:
  retain 70% tok (30% pruned): HeadRouter avg = 103.0% of vanilla (best of {Random,FastV,DART,Frame,HeadRouter})
  retain 40% tok (60% pruned): HeadRouter avg =  97.6%
  retain 10% tok (90% pruned): HeadRouter avg =  83.1%   (still the best baseline at this ratio)
BUT the average-beats-vanilla headline is task-heterogeneous, not uniform: at 70% retention the SED column
(the one nominally "span-annotated" task) is 78.0 vs vanilla 78.4 (flat, -0.4) while SAR (Speaker Age
Recognition, a global non-span attribute task) jumps 21.4 -> 50.9 (+29.5, the real driver of the +3.0% avg).
So SED specifically shows NO evidence of being lossy-with-length under this incumbent (full ~= pruned ~=
oracle-ish across all 3 retention ratios: 78.0 / 78.7 / 72.8) — consistent with gate (b) failing on SED even
before gate (c) is asked.

DECISIVE PRE-CHECK #2 — AudioMarathon's released metadata (checked directly, metadata-only pull, NO audio
downloaded: `data/audiomarathon/DESED/{desed_sound_event_detection_task.json,concatenation_info.json}`,
~680KB total) does NOT cleanly support "span-annotated SED/SLUE" as HANDOFF_B_audio.md assumed:
  - SLUE/SER (`SLUE/dev/.../ner_questions.json`) is a COUNTING mcq ("how many named entities appear" over
    A/B/C/D counts) with NO location/timestamp field of any kind for any entity. Not span-annotated.
  - SED (DESED, 254 items): 232/254 (91%) are "single_file" -- ONE source recording, trimmed/padded to
    ~270-300s. Its `time_range` field is the event's position in the ORIGINAL untrimmed recording, and the
    (original_duration - final_duration) delta does NOT consistently equal the crop offset needed to project
    that position into the SERVED clip's own timeline (checked two examples: one where the arithmetic lines
    up by coincidence, one where it manifestly does not -- original 1048s, final 300s, event at [540,550]
    which would fall OUTSIDE a naive original[0:300] crop). The true crop offset is not exposed. -> the gold
    span within the served audio is NOT reliably reconstructable for this majority subset.
  - SED "concatenated" (22/254, 8.7%): a genuine multi-segment haystack (source_files list, each with its own
    final_duration -> a computable CUMULATIVE offset in the served clip via `segments_from_source_files`
    below). This part IS clean. But no per-segment event label is in the released JSON -- which segment is
    the gold (`correct_event`) one is NOT resolved without cross-referencing each segment filename back to
    the raw DESED per-clip weak labels (not done this session). So even the clean 22-item subset needs one
    more, not-yet-done, data-engineering step before an oracle arm exists.
Net: a genuine "~150-item span-annotated screen" is not directly buildable from what AudioMarathon ships;
at best ~22 items are close (needing the gold cross-ref), and 0 SLUE items qualify at all.

VERDICT (this session): KILL / do-not-download-audio / do-not-run-GPU. Both independent checks point the same
way -- the incumbent already does the proposed thing and already reports beating full-context on this exact
benchmark+model, AND the "span annotations" the plan assumed are much thinner than believed. See
`research/MM_LANES/CROSS_LANE_LOG.md` for the posted negative and the orchestrator's per-lane report for the
full writeup. This module remains as CPU-ready infrastructure in case of an override/rescope.

═══════════════════════════════════════════════════════════════════════════════════════════════════════
SCREEN ARMS (per item, matched duration budget b_i = duration of the oracle/gold segment(s), seconds):
  full      : the entire served audio clip.
  oracle    : only the gold segment(s) (reader-competence + ceiling instrument; requires `gold_idx` resolved).
  retrieval : rank segments by a proxy audio-text score (CLAP cosine to the question, cached) -> fill to b_i.
  random    : b_i seconds of randomly chosen segments (>=N_SEED_RANDOM seeds, averaged).

GATES (the shared reasoning-text trilemma pattern, ORCHESTRATION.md FINDING 1 / niah_screen.py):
  (a) reader-competent : mean(oracle score) >= 0.50 (else audio reader-wall at <=9B -> DEAD).
  (b) lossy             : LB95(oracle - full) >= +0.05 (else full-context isn't hurt -> no room -> DEAD).
  (c) non-saturating    : LB95(oracle - max(retrieval, random)) >= +0.05 (else a HeadRouter-class cheap panel
                          already recovers the oracle -> DEAD, consistent with pre-check #1).
ALL PASS -> LICENSE the qattn audio-span port (HANDOFF_B_audio.md Step 2). Any FAIL -> KILL, post negative.

Usage: `--selftest` (CPU, synthetic segments, no net/audio/real-metadata dependency) |
       `--pin [--n K]` (build a manifest from the local metadata-only JSON, NO audio download) |
       `--smoke K` / `--run` (GPU; NOT implemented as a callable path in this CPU-prep session -- see the
       orchestrator handoff for the exact commands to run once a reader/CLAP loader + gold cross-ref lands) |
       `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K          # paired_bootstrap_lb95 (pure, no torch at import time)
import mmlb_scoring             # parse_output (pure)

DATA = "data/audiomarathon"
DESED_META = os.path.join(DATA, "DESED", "desed_sound_event_detection_task.json")
PIN = "research/audio_screen_pinned_subset.json"
OUT = "research/audio_screen_results.jsonl"
N_SEED_RANDOM = 10
USER_TPL = ("You are given an audio recording. Answer the following multiple-choice question about it.\n"
            "Question: {question}\nChoices:\n{choices_block}\nWrite your answer in the following format:\n"
            "Answer: [A/B/C/D]")
SYS = "Answer:"


# ═══════════════════════════ PURE: segments, budget, selection (CPU-selftestable) ═══════════════════════════

def segments_from_source_files(source_files: List[Dict]) -> List[Dict]:
    """AudioMarathon `source_files` (concatenation metadata, in concatenation ORDER) -> segments in the
    FINAL served audio's own timeline, via cumulative offset (each segment's `final_duration` is its length
    as actually placed in the served file). `is_gold` is NOT set here -- see `mark_gold`."""
    segs, t = [], 0.0
    for i, sf in enumerate(source_files):
        dur = float(sf["final_duration"])
        segs.append({"idx": i, "start": t, "end": t + dur, "dur": dur,
                      "filename": sf.get("filename"), "is_gold": False})
        t += dur
    return segs


def mark_gold(segments: List[Dict], gold_idx: List[int]) -> List[Dict]:
    gold = set(gold_idx)
    for s in segments:
        s["is_gold"] = s["idx"] in gold
    return segments


def oracle_indices(segments: List[Dict]) -> List[int]:
    """Gold segment indices; falls back to segment 0 if gold is unresolved (keeps budget >= 1 segment)."""
    idx = [s["idx"] for s in segments if s.get("is_gold")]
    return idx if idx else [0]


def budget_sec(segments: List[Dict]) -> float:
    ora = oracle_indices(segments)
    return max(0.5, sum(segments[i]["dur"] for i in ora))


def fill_to_budget(order: List[int], segments: List[Dict], b_sec: float) -> List[int]:
    """Take segments in `order` until cumulative duration >= b_sec."""
    keep, tot = [], 0.0
    for i in order:
        keep.append(i); tot += segments[i]["dur"]
        if tot >= b_sec:
            break
    return sorted(keep)


def select_random(n: int, seed: int) -> List[int]:
    """A full random ORDER over segment indices (feed to `fill_to_budget` to get a budget-matched pick)."""
    rng = random.Random(seed)
    return rng.sample(range(n), n)


def render_selection(segments: List[Dict], keep_idx: List[int]) -> List[Tuple[float, float]]:
    """Pure: the ordered (start,end) crop windows (in the served clip's own timeline) an audio loader would
    crop+concatenate at GPU time. No audio decoding here."""
    keep = sorted(set(keep_idx))
    return [(segments[i]["start"], segments[i]["end"]) for i in keep]


def format_choices(choices: Dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted(choices.items()))


def render(item: Dict, keep_idx: List[int]) -> Tuple[List[Tuple[float, float]], str, str]:
    """Return (crop_windows, rendered_prompt, system_prefix) for a kept segment subset."""
    windows = render_selection(item["segments"], keep_idx)
    prompt = USER_TPL.format(question=item["question"], choices_block=format_choices(item["choices"]))
    return windows, prompt, SYS


# ═══════════════════════════ PURE: scoring ═══════════════════════════

def score_mcq(raw_output: str, answer_gt: str, choices: Optional[Dict[str, str]] = None) -> float:
    """Score an 'Answer: X' MCQ output against the gold letter; falls back to matching the CHOICE TEXT if the
    model wrote the label text instead of the letter."""
    parsed = mmlb_scoring.parse_output(raw_output, prefix="Answer:")
    pred = (parsed if parsed is not None else raw_output).strip()
    m = re.search(r"\b([A-D])\b", pred.upper())
    if m:
        return float(m.group(1) == answer_gt.upper())
    if choices:
        gt_text = choices.get(answer_gt.upper(), "")
        if gt_text and gt_text.lower() in pred.lower():
            return 1.0
    return 0.0


# ═══════════════════════════ PURE: gates + verdict (the trilemma) ═══════════════════════════

def gate_verdict(accs: Dict[str, Dict[str, List[float]]]) -> Dict:
    """accs[length_bucket][arm] = per-item scores, PAIRED across arms within a bucket (same items, same
    order). Pools all buckets for the ordered gates (a) reader / (b) lossy / (c) non-saturating."""
    import statistics as st

    def pool(arm):
        v = []
        for L in accs:
            v += accs[L].get(arm, [])
        return v

    ora, ful, ret, rnd = pool("oracle"), pool("full"), pool("retrieval"), pool("random")
    m_oracle = st.mean(ora) if ora else 0.0
    ga = m_oracle >= 0.50
    gb_c = K.paired_bootstrap_lb95(ora, ful) if ora and ful and len(ora) == len(ful) else {"lb95": -1.0, "delta": 0.0}
    gb = gb_c["lb95"] >= 0.05
    best = [max(a, b) for a, b in zip(ret, rnd)] if ret and rnd else (ret or rnd)
    gc_c = K.paired_bootstrap_lb95(ora, best) if ora and best and len(ora) == len(best) else {"lb95": -1.0, "delta": 0.0}
    gc = gc_c["lb95"] >= 0.05
    if ga and gb and gc:
        v, route = "LICENSE_AUDIO_SPAN_SELECTOR", "port qattn to audio spans (HANDOFF_B_audio.md Step 2)"
    elif not ga:
        v, route = "READER_WALL", "audio reader-wall at <=9B -> cell dead"
    elif not gb:
        v, route = "NOT_LOSSY", "full-context isn't hurt by length here -> no room for a selector -> cell dead"
    elif not gc:
        v, route = "PANEL_SATURATES", "retrieval/random already recover the oracle -> HeadRouter-class incumbent wins -> cell dead"
    else:
        v, route = "INDETERMINATE", "human"
    return {"verdict": v, "route": route, "m_oracle": m_oracle,
            "oracle_minus_full": gb_c, "gate_a_reader": ga, "gate_b_lossy": gb,
            "oracle_minus_bestpanel": gc_c, "gate_c_nonsat": gc}


# ═══════════════════════════ selftest (no net, no audio, no real-metadata dependency) ═══════════════════════════

def selftest():
    mmlb_scoring.selftest()
    # segments_from_source_files: cumulative offsets from final_duration, in order
    src = [{"final_duration": 10.0, "filename": "a"}, {"final_duration": 5.0, "filename": "b"},
           {"final_duration": 10.0, "filename": "c"}]
    segs = segments_from_source_files(src)
    assert [(s["start"], s["end"]) for s in segs] == [(0.0, 10.0), (10.0, 15.0), (15.0, 25.0)]
    segs = mark_gold(segs, [1])
    assert oracle_indices(segs) == [1]
    assert budget_sec(segs) == 5.0
    # unresolved gold -> falls back to segment 0 (keeps budget >= 1 segment, never crashes)
    segs_unresolved = segments_from_source_files(src)  # is_gold all False
    assert oracle_indices(segs_unresolved) == [0] and budget_sec(segs_unresolved) == 10.0
    # fill_to_budget takes segments in `order` until the duration budget is met
    assert fill_to_budget([2, 0, 1], segs, b_sec=12.0) == sorted([2, 0])   # 10 then +10>=12, stop
    assert fill_to_budget([0, 1, 2], segs, b_sec=100.0) == [0, 1, 2]       # budget > total -> keep all
    # select_random is a full permutation (seeded, reproducible) -> fill_to_budget consumes a prefix of it
    r1, r2 = select_random(10, seed=0), select_random(10, seed=0)
    assert r1 == r2 and sorted(r1) == list(range(10))
    # render_selection: ascending, deduped crop windows
    assert render_selection(segs, [1, 0]) == [(0.0, 10.0), (10.0, 15.0)]
    item = {"segments": segs, "question": "What sound event is present?",
            "choices": {"A": "Dog", "B": "Cat", "C": "Speech", "D": "Blender"}}
    windows, prompt, sysp = render(item, [1])
    assert windows == [(10.0, 15.0)] and "A. Dog" in prompt and sysp == "Answer:"
    # score_mcq: letter match, choice-text fallback, wrong answer
    assert score_mcq("Answer: C", "C") == 1.0
    assert score_mcq("Answer: D", "C") == 0.0
    assert score_mcq("Answer: I hear the dog barking clearly", "A",
                      {"A": "Dog", "B": "Cat", "C": "Speech", "D": "Blender"}) == 1.0
    assert score_mcq("Answer: nothing recognizable", "A", {"A": "Dog"}) == 0.0
    # gate_verdict: the 3-gate tree, all synthetic (aligned per-item across arms)
    accs_clear = {"L1": {"oracle": [1, 1, 1, 1], "full": [0, 0, 0, 0],
                          "retrieval": [0, 0, 0, 0], "random": [0, 0, 0, 0]}}
    gv = gate_verdict(accs_clear)
    assert gv["verdict"] == "LICENSE_AUDIO_SPAN_SELECTOR", gv
    accs_reader_wall = {"L1": {"oracle": [0, 0, 0, 0], "full": [0, 0, 0, 0],
                                "retrieval": [0, 0, 0, 0], "random": [0, 0, 0, 0]}}
    assert gate_verdict(accs_reader_wall)["verdict"] == "READER_WALL"
    accs_not_lossy = {"L1": {"oracle": [1, 1, 0, 0], "full": [1, 1, 0, 0],
                              "retrieval": [1, 1, 0, 0], "random": [1, 1, 0, 0]}}
    assert gate_verdict(accs_not_lossy)["verdict"] == "NOT_LOSSY"
    accs_saturates = {"L1": {"oracle": [1, 1, 1, 0], "full": [0, 0, 0, 0],
                              "retrieval": [1, 1, 1, 0], "random": [1, 1, 1, 0]}}
    assert gate_verdict(accs_saturates)["verdict"] == "PANEL_SATURATES"
    print("audio_screen selftest: OK (segments/offsets, budget fill, random perm, render, score_mcq, gate tree)")


# ═══════════════════════════ pin: build a manifest from LOCAL METADATA ONLY (no audio download) ═══════════════════════════

def pin(n: int = 150):
    """Sample up to n DESED SED task items from the metadata-only JSON already fetched (no audio bytes
    touched). Honestly tags whether each item's gold segment is resolved:
      - n_segments == 1 ("single_file", ~91% of SED): gold_idx=[0] trivially, but flagged NOT informative for
        gates (b)/(c) (oracle == full identically at the segment granularity we have -- the *true* sub-clip
        span is NOT reconstructable from the released fields, see the module docstring pre-check #2).
      - n_segments > 1 ("concatenated" haystack, ~9% of SED): the real selection-relevant regime, but
        gold_resolved=False until each segment filename is cross-referenced to the raw DESED weak labels
        (NOT done this session) -- these items are screen-eligible for oracle/retrieval/random ONLY after
        that cross-ref lands.
    """
    if not os.path.exists(DESED_META):
        raise FileNotFoundError(f"{DESED_META} missing -- fetch the metadata JSON first (no audio needed).")
    d = json.load(open(DESED_META))
    tasks = d["tasks"]
    rng = random.Random(0)
    chosen = rng.sample(tasks, min(n, len(tasks)))
    items = []
    for t in chosen:
        segs = segments_from_source_files(t["source_files"])
        n_seg = len(segs)
        gold_idx = [0] if n_seg == 1 else None
        items.append({
            "uid": f"sed_{t['uniq_id']}", "path": t["path"], "question": t["question"],
            "choices": t["choices"], "answer_gt": t["answer_gt"], "correct_event": t["correct_event"],
            "duration_seconds": t["duration_seconds"], "n_segments": n_seg,
            "gold_idx": gold_idx, "gold_resolved": gold_idx is not None,
            "informative_for_lossy_gate": n_seg > 1,   # single-segment items make oracle==full trivially
            "source_files": t["source_files"],
        })
    n_resolved = sum(1 for it in items if it["gold_resolved"])
    n_informative = sum(1 for it in items if it["informative_for_lossy_gate"])
    man = {"screen": "AudioMarathon-SED", "seed": 0, "n_items": len(items),
           "n_gold_resolved_trivially": n_resolved - n_informative,
           "n_multisegment_haystack": n_informative,
           "n_multisegment_gold_UNRESOLVED": n_informative,   # all multi-seg items still need the cross-ref
           "note": ("Only multisegment ('concatenated') items are a real haystack/selection test, and their "
                    "gold segment is UNRESOLVED without cross-referencing segment filenames to raw DESED "
                    "weak labels (not done this session). Single-segment items are reader-competence-only "
                    "reference points, not selection tests.")}
    json.dump({"manifest": man, "items": items}, open(PIN, "w"), indent=1)
    print(json.dumps(man, indent=2))
    print(f"[written] {PIN} ({len(items)} items; {n_informative} true multi-segment haystacks, "
          f"gold unresolved for all of them)")


def score_and_route(path: str = OUT):
    import collections
    rows = [json.loads(l) for l in open(path)]
    accs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, s in r["arms"].items():
            if s is not None:
                accs[r.get("length_bucket", "ALL")][arm].append(s)
    gv = gate_verdict({L: dict(d) for L, d in accs.items()})
    import statistics as st
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in accs for arm, v in accs[L].items() if v}
    summary = {"n": len(rows), "per_cell": per_cell, **gv}
    json.dump(summary, open("research/audio_screen_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.pin:
        pin(args.n); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        raise NotImplementedError(
            "GPU execute() is intentionally NOT implemented in this CPU-prep session (KILL recommended; see "
            "the module docstring + the orchestrator handoff report). If overridden: build execute() analogous "
            "to niah_screen.execute() -- load_reader (Qwen2.5-Omni-7B) + a CLAP retrieval scorer, crop+concat "
            "`render_selection` windows via soundfile/ffmpeg, then reader(...).")
    ap.error("pass --selftest | --pin | --score FILE  (--smoke/--run raise NotImplementedError by design)")


if __name__ == "__main__":
    main()
