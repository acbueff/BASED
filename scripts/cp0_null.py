#!/usr/bin/env python
"""CP-0 v2 wrong-input NULL assignment (Fable C2 + C6) — torch-free, CPU, offline.

Builds the deterministic 1:1 paired-null assignment the CP-0 runner uses to fetch the wrong-input control
spans, and writes it (plus the question_id<->youtube_id map + a coverage report) into the CP-0 config
artifact (`research/countledger_cp0_gate_meta.json`) BEFORE the chmod-444 freeze (C6 engineer_todo).

Per (pinned counting question q on video V, correct span-segment [a,b] of duration d), the null is a span
from a DIFFERENT video V' (C2):
  - LABEL EXCLUSION (C2a): V's *entire* EC-Bench question set (any task type) must share NO normalized
    content lemma with q's queried event E (E derived from the question text — EC-Bench has no explicit
    event-label field). Otherwise an honest perceiver would count V's own ~E events on the null and inflate
    null recall -> false-kill pressure.
  - DURATION match (C2b): |d'-d|/d <= 0.25 (soft); widen to the hard band d' in [0.5d, 2.0d] with a logged
    flag if the soft band is empty.
  - DENSITY match (C2b, REQUIRED): the null question's events-per-minute (n'/(total span-sec/60)) within a
    x2 factor of q's -> defeats an input-conditioned generic-activity transcriber a quiet null would miss.
  - deterministic (C2c): candidates sorted by (duration-diff, density-diff, null_qid, span_idx); first wins
    (seed recorded for provenance; the sort is total so the result is reproducible).
A question is null-eligible iff EVERY correct span-segment received a null (so the null arm mirrors the
correct arm's segment structure). Questions with no null after widening are kept in ABSOLUTE metrics and
DROPPED from LIFT (C2 no_candidate_handling), counted in the report.

Data (offline): EC-Bench via scripts/ecbench_data.load_ecbench_hf(split='train') (the HF build is cached
locally; NO network). Lemmas via nltk WordNetLemmatizer if available (offline WordNet present), else a
light suffix-strip fallback. The "normalized token/lemma overlap" of C2a is operationalized as a shared
content lemma after a count-scaffold stoplist; the stoplist is documented + flagged for review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from typing import Dict, List, Optional, Tuple

import ecbench_data as ED

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CP0_META = os.path.join(ROOT, "research", "countledger_cp0_gate_meta.json")
PINS = os.path.join(ROOT, "research", "countledger_probe_pins.json")
COMPANION = os.path.join(ROOT, "research", "cp0_null_assignment.json")  # the big table lives here (item 8)

# Count-scaffold + function words stripped before lemma overlap. Documented interpretation of C2a's
# "normalized token/lemma overlap" — flagged for the Opus-4.6 reviewer (tune conservatively: too aggressive
# shrinks the null pool, too lax lets E'~E leak into the null and inflate null recall).
_SCAFFOLD = frozenset("""
a an the of in on to at by for from with without into onto over under between within during through
how many much number count times time total appear appears appeared appearing occur occurs occurred
occurrence occurrences happen happens happened do does did is are was were be been being has have had
there their that this these those it its and or but not no yes what which who whom whose when where why
show shows showed shown scene scenes clip clips video segment part around approximately about seen see
""".split())
_NUM_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve".split())


def _lemmatizer():
    """Return a callable lemma(token)->str. Prefer nltk WordNet (offline); else a light suffix stripper."""
    try:
        from nltk.stem import WordNetLemmatizer
        wnl = WordNetLemmatizer()
        wnl.lemmatize("tests")  # touch WordNet now; raises here (not per-token) if data is missing

        def lemma(tok: str) -> str:
            return wnl.lemmatize(wnl.lemmatize(tok, pos="n"), pos="v")
        return lemma, "nltk-wordnet"
    except Exception:
        def lemma(tok: str) -> str:  # crude offline fallback
            for suf in ("ing", "ed", "es", "s"):
                if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                    return tok[: -len(suf)]
            return tok
        return lemma, "suffix-strip-fallback"


_LEMMA, LEMMA_BACKEND = _lemmatizer()
_LEMMA_CACHE: Dict[str, str] = {}


def _lem(tok: str) -> str:
    if tok not in _LEMMA_CACHE:
        _LEMMA_CACHE[tok] = _LEMMA(tok)
    return _LEMMA_CACHE[tok]


def event_lemmas(text: str) -> frozenset:
    """Content lemma set of a question (the queried-event proxy). Casefold -> alpha tokens -> drop scaffold
    /number words / len<3 -> lemmatize."""
    toks = re.findall(r"[a-z]+", str(text or "").casefold())
    out = set()
    for t in toks:
        if t in _SCAFFOLD or t in _NUM_WORDS or len(t) < 3:
            continue
        out.add(_lem(t))
    return frozenset(out)


# Curated near-duplicate groups (C2a MAJOR3): map obviously-synonymous EC-Bench event lemmas to a shared
# canonical so e.g. car~automobile~vehicle count as overlapping in the label-exclusion. Deliberately
# conservative (clear near-dups only). The RUNTIME BACKSTOP for residual semantic leakage is the
# null-anomaly gate (R~(1)>0.50 -> HUMAN) — this map reduces, not eliminates, E'~E leakage.
_SYNONYM_GROUPS_RAW = [
    ["car", "automobile", "vehicle", "truck", "suv", "van", "sedan", "taxi", "cab"],
    ["kid", "child", "children", "boy", "girl", "baby", "toddler"],
    ["person", "people", "man", "woman", "men", "women", "human", "pedestrian"],
    ["dog", "puppy"], ["cat", "kitten"],
    ["plane", "airplane", "aircraft", "jet", "airliner"],
    ["bike", "bicycle", "cyclist", "biker"],
    ["phone", "cellphone", "smartphone", "mobile"],
    ["dance", "dancer", "dancing"], ["jump", "jumping", "leap"],
    ["goal", "score"], ["kick", "kicking"], ["punch", "punching"],
]
_LEMMA_TO_GROUP: Dict[str, str] = {}
for _gi, _words in enumerate(_SYNONYM_GROUPS_RAW):
    for _w in _words:
        _LEMMA_TO_GROUP[_lem(_w)] = f"grp{_gi}"


def _canon(lemset: frozenset) -> frozenset:
    """Map each lemma to its synonym-group canonical (ungrouped lemmas map to themselves)."""
    return frozenset(_LEMMA_TO_GROUP.get(x, x) for x in lemset)


def labels_overlap(a: frozenset, b: frozenset) -> bool:
    """True iff the two event-lemma sets share a lemma OR a curated synonym group (near-dup aware)."""
    return bool(_canon(a) & _canon(b))


def span_durations(spans: List[Tuple[float, float]]) -> List[float]:
    return [float(e) - float(s) for (s, e) in spans if s is not None and e is not None]


def question_density(gold_n: int, spans: List[Tuple[float, float]]) -> Optional[float]:
    """events per minute = gold_n / (total span-seconds / 60). None if no positive total duration."""
    tot = sum(span_durations(spans))
    return (gold_n / (tot / 60.0)) if tot > 0 else None


def _density_ok(dq: Optional[float], dq2: Optional[float], factor: float) -> bool:
    """q2 density within x`factor` of q density. If either is undefined, treat as not-matched (conservative,
    so an undefined-density candidate is not silently accepted)."""
    if dq is None or dq2 is None or dq <= 0 or dq2 <= 0:
        return False
    r = dq2 / dq
    return (1.0 / factor) <= r <= factor


# ───────────────────────────── assignment ─────────────────────────────

def build_null_assignment(rows_by_qid: Dict[str, dict], all_rows: List[dict], pinned_qids: List[str],
                          tol: float, hard: List[float], density_factor: float, seed: int) -> dict:
    """Return {"assignment": {qid: {...}}, "qid_youtube_map": {qid: yid}, "report": {...}, "params": {...}}.

    `rows_by_qid`: pinned counting rows keyed by str(question_id) (must carry youtube_id, spans, gold, question).
    `all_rows`: ALL EC-Bench rows (both task types) — used to build each video's entire-question lemma set
                (C2a excludes on the whole set, not just the pinned/counting subset).
    """
    # per-video entire-question lemma set (all task types)
    video_lemmas: Dict[str, set] = {}
    for r in all_rows:
        yid = r.get("youtube_id")
        if yid is None:
            continue
        video_lemmas.setdefault(yid, set()).update(event_lemmas(r.get("question", "")))

    # candidate null spans = every counting row's spans (we score against the ORIGINAL gold, so the null's
    # own gold is irrelevant; only its video, span durations, and density matter).
    candidates = []  # (null_qid, null_yid, span_idx, dur, density)
    for r in all_rows:
        if str(r.get("task_type", "")).capitalize() != "Counting":
            continue
        yid = r.get("youtube_id")
        spans = r.get("spans") or []
        dens = question_density(r["gold"]["n"], spans)
        for si, (s, e) in enumerate(spans):
            if s is None or e is None:
                continue
            candidates.append((str(ED_item_id(r)), yid, si, float(e) - float(s), dens, (float(s), float(e))))

    assignment: Dict[str, dict] = {}
    qid_map: Dict[str, str] = {}
    n_full = n_partial = n_none = 0
    n_excl_hits = 0
    n_span_dropped = 0          # correct spans dropped for end=None (item 3)
    null_use: Dict[tuple, int] = {}   # (null_yid, a, b) -> assignment count (item 5 reuse report)
    for qid in pinned_qids:
        row = rows_by_qid.get(str(qid))
        if row is None:
            n_none += 1
            continue
        yid = row.get("youtube_id")
        qid_map[str(qid)] = yid
        E = event_lemmas(row.get("question", ""))
        dq = question_density(row["gold"]["n"], row.get("spans") or [])
        raw_spans = row.get("spans") or []
        # item 3: an end=None span would crash float(e); drop it (and log) instead of raising
        spans = [(float(s), float(e)) for (s, e) in raw_spans if s is not None and e is not None]
        n_span_dropped += sum(1 for (s, e) in raw_spans if s is None or e is None)
        # videos whose ENTIRE question set is label-disjoint from E (and != own video)
        excluded_ok = set()
        for vid, lems in video_lemmas.items():
            if vid == yid:
                continue
            if labels_overlap(E, lems):
                n_excl_hits += 1
                continue
            excluded_ok.add(vid)
        per_span = []
        for (a, b) in spans:
            d = b - a
            pool = [c for c in candidates
                    if c[1] in excluded_ok and _density_ok(dq, c[4], density_factor) and d > 0]
            soft = [c for c in pool if abs(c[3] - d) / d <= tol]
            widened = False
            use = soft
            if not use:
                use = [c for c in pool if hard[0] * d <= c[3] <= hard[1] * d]
                widened = bool(use)
            if not use:
                per_span.append(None)
                continue
            use.sort(key=lambda c: (abs(c[3] - d), abs((c[4] / dq) - 1.0) if (dq and c[4]) else 9e9,
                                    c[0], c[2]))
            c = use[0]
            key = (c[1], round(c[5][0], 3), round(c[5][1], 3))
            null_use[key] = null_use.get(key, 0) + 1
            per_span.append({"null_qid": c[0], "null_youtube_id": c[1], "null_span": [c[5][0], c[5][1]],
                             "null_dur": round(c[3], 3), "dur_ratio": round(c[3] / d, 3),
                             "density_ratio": round((c[4] / dq), 3) if (dq and c[4]) else None,
                             "widened_to_hard_band": widened})
        eligible = bool(per_span) and all(x is not None for x in per_span)
        got = sum(1 for x in per_span if x is not None)
        if eligible:
            n_full += 1
        elif got > 0:
            n_partial += 1
        else:
            n_none += 1
        assignment[str(qid)] = {
            "youtube_id": yid,
            "event_lemmas": sorted(E),
            "gold_n": row["gold"]["n"],
            "correct_spans": [[a, b] for (a, b) in spans],
            "null_eligible": eligible,
            "per_span_null": per_span,
        }
    # item 5: null-span reuse distribution (heavy many-to-one reuse biases the null; flag > 20x)
    reuse_counts = sorted(null_use.values(), reverse=True)
    reuse_max = reuse_counts[0] if reuse_counts else 0
    reuse_median = float(statistics.median(reuse_counts)) if reuse_counts else 0.0
    n_reused_gt20 = sum(1 for v in reuse_counts if v > 20)
    top_reused = [[k[0], k[1], k[2], v] for k, v in
                  sorted(null_use.items(), key=lambda kv: -kv[1])[:5]]
    return {
        "assignment": assignment,
        "qid_youtube_map": qid_map,
        "report": {"n_pinned": len(pinned_qids), "n_full_null": n_full, "n_partial_null": n_partial,
                   "n_no_null": n_none, "n_label_exclusion_hits": n_excl_hits,
                   "n_unique_videos": len(set(qid_map.values())), "lemma_backend": LEMMA_BACKEND,
                   "n_correct_spans_dropped_end_none": n_span_dropped,
                   "n_distinct_null_spans_used": len(null_use), "null_reuse_max": reuse_max,
                   "null_reuse_median": reuse_median, "n_null_spans_reused_gt20": n_reused_gt20,
                   "null_reuse_gt20_flag": n_reused_gt20 > 0, "top_reused_null_spans": top_reused},
        "params": {"duration_tol": tol, "duration_hard": hard, "density_factor": density_factor,
                   "seed": seed, "label_exclusion": "whole-question-set shared-content-lemma+synonyms",
                   "synonym_groups": len(_SYNONYM_GROUPS_RAW), "scaffold_stoplist_size": len(_SCAFFOLD)},
    }


def ED_item_id(row: dict) -> str:
    return str(row.get("question_id", row.get("video_id", "")))


# ───────────────────────────── config write (C6; never chmod) ─────────────────────────────

def _companion_blob(built: dict) -> str:
    """Deterministic serialization of the companion (sort_keys so the sha256 is reproducible at seed 0)."""
    payload = {
        "_note": "ENGINEER-BUILT (cp0_null.py --build --write, seed 0, deterministic) CP-0 v2 wrong-input "
                 "null assignment (Fable C2/C6). Companion to countledger_cp0_gate_meta.json; its sha256 is "
                 "pinned there. VERIFY label-exclusion + coverage + null-reuse before the chmod-444 freeze.",
        "params": built["params"], "report": built["report"],
        "qid_youtube_map": built["qid_youtube_map"], "assignment": built["assignment"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def write_to_config(cfg_path: str, built: dict, companion_path: str = COMPANION) -> str:
    """Write the big assignment table to a COMPANION file and record only report+params+companion_file+
    companion_sha256 in the config (item 8, freeze prep). Keeps the frozen pre-registration human-auditable.
    Content edits only — does NOT chmod. Returns the companion sha256."""
    blob = _companion_blob(built)
    with open(companion_path, "w", encoding="utf-8") as f:
        f.write(blob)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["c6_null_assignment"] = {
        "_note": "ENGINEER-BUILT (cp0_null.py) deterministic 1:1 wrong-input null assignment (Fable C2/C6). "
                 "The full qid<->youtube map + per-span assignment table live in the companion file (kept "
                 "out of this config so the frozen pre-registration stays human-auditable). VERIFY coverage "
                 "+ null-reuse before the chmod-444 freeze; the companion sha256 is pinned below.",
        "report": built["report"],
        "params": built["params"],
        "companion_file": os.path.relpath(companion_path, os.path.dirname(os.path.abspath(cfg_path))),
        "companion_sha256": sha,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return sha


_CFG_DIR = os.path.dirname(CP0_META)  # companion_file is stored relative to the config's directory


def companion_path_from_cfg(cfg: dict, base_dir: str = _CFG_DIR) -> Optional[str]:
    rel = (cfg.get("c6_null_assignment") or {}).get("companion_file")
    return os.path.join(base_dir, rel) if rel else None


def load_and_verify_companion(cfg: dict, base_dir: str = _CFG_DIR) -> dict:
    """Read the companion assignment file and VERIFY its sha256 against the config (fail-closed). Returns
    the `assignment` dict. cp0_run.py calls this before the GPU run so a tampered/regenerated companion
    can't silently drive a different null."""
    c6 = cfg.get("c6_null_assignment") or {}
    path = companion_path_from_cfg(cfg, base_dir)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"c6 companion file missing: {path!r} (run cp0_null.py --build --write)")
    with open(path, "rb") as f:
        raw = f.read()
    actual = hashlib.sha256(raw).hexdigest()
    expected = c6.get("companion_sha256")
    if expected and actual != expected:
        raise ValueError(f"STOP: c6 companion sha256 mismatch ({actual} != pinned {expected}).")
    return json.loads(raw.decode("utf-8"))["assignment"]


# ───────────────────────────── data loading (offline) ─────────────────────────────

def load_pinned_rows() -> Tuple[Dict[str, dict], List[dict], List[str]]:
    """Load EC-Bench train OFFLINE; return (pinned_counting_rows_by_qid, all_enriched_rows, pinned_qids)."""
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import countledger_probe as P
    P._ipv4()
    rows, _ = ED.load_ecbench_hf(split="train")            # both task types (for C2a whole-set exclusion)
    rows = [P.enrich_row_availability(r) for r in rows]     # adds youtube_id via the URL regex
    with open(PINS, encoding="utf-8") as f:
        pins = json.load(f)
    pinned_qids = [str(i) for i in pins["item_ids"]]
    counting_by_qid = {ED_item_id(r): r for r in rows if r.get("task_type") == "Counting"}
    pinned_rows = {q: counting_by_qid[q] for q in pinned_qids if q in counting_by_qid}
    return pinned_rows, rows, pinned_qids


# ───────────────────────────── self-test (fixture; no HF/nltk data required) ─────────────────────────────

def _mkrow(qid, yid, gold_n, spans, question):
    return {"question_id": qid, "youtube_id": yid, "task_type": "Counting",
            "gold": {"kind": "count", "n": gold_n}, "spans": spans, "question": question}


def _selftest() -> bool:
    # lemma extraction drops scaffold, keeps content
    E = event_lemmas("How many times do scenes of women eating appear?")
    # "women"->"woman", "eating"->"eat" under WordNet; scaffold ("many","scenes","times","appear") dropped
    assert ("woman" in E or "women" in E) and ("eat" in E or "eating" in E), E
    assert "many" not in E and "scene" not in E and "time" not in E, E
    assert labels_overlap(E, frozenset({"eat"})) or labels_overlap(E, frozenset({"eating"}))
    assert not labels_overlap(E, frozenset({"airplane", "runway"}))

    # duration/density helpers
    assert span_durations([(0.0, 4.0), (10.0, 11.0)]) == [4.0, 1.0]
    d = question_density(2, [(0.0, 4.0), (10.0, 11.0)])  # 2 / (5/60) = 24/min
    assert abs(d - 24.0) < 1e-6
    assert _density_ok(24.0, 30.0, 2.0) and not _density_ok(24.0, 60.0, 2.0)

    # assignment on a fixture: q1 on vidA (event "women eating"); vidB has an "eating" question (EXCLUDED);
    # vidC has only "airplane" questions (allowed) with a duration+density-matched span -> the null.
    q1 = _mkrow("1", "vidA", 2, [(0.0, 4.0), (10.0, 11.0)], "How many times do women eating appear?")
    all_rows = [
        q1,
        _mkrow("2", "vidB", 1, [(0.0, 4.0)], "How many times does a woman eat noodles?"),   # ~E -> exclude vidB
        _mkrow("3", "vidC", 2, [(100.0, 104.2), (200.0, 201.1)], "How many airplanes take off?"),  # allowed
        _mkrow("4", "vidC", 1, [(300.0, 304.0)], "How many airplanes land?"),                 # allowed, vidC
    ]
    rows_by_qid = {"1": q1}
    built = build_null_assignment(rows_by_qid, all_rows, ["1"], tol=0.25, hard=[0.5, 2.0],
                                  density_factor=2.0, seed=0)
    a1 = built["assignment"]["1"]
    assert a1["null_eligible"] is True, a1
    # both correct spans (dur 4.0 and 1.0) matched to vidC spans (4.2 and 1.1), NOT vidB (label-excluded)
    for ps in a1["per_span_null"]:
        assert ps is not None and ps["null_youtube_id"] == "vidC", ps
    assert built["report"]["n_full_null"] == 1 and built["report"]["n_label_exclusion_hits"] >= 1

    # determinism: identical inputs -> identical assignment
    built2 = build_null_assignment(rows_by_qid, all_rows, ["1"], 0.25, [0.5, 2.0], 2.0, 0)
    assert built2["assignment"] == built["assignment"]

    # no-candidate -> dropped from LIFT: a question whose only content lemma appears on every other video
    qX = _mkrow("9", "vidA", 1, [(0.0, 3.0)], "How many airplanes appear?")
    only_air = [qX, _mkrow("10", "vidC", 1, [(0.0, 3.0)], "How many airplanes land?")]  # vidC also ~airplane
    b2 = build_null_assignment({"9": qX}, only_air, ["9"], 0.25, [0.5, 2.0], 2.0, 0)
    assert b2["assignment"]["9"]["null_eligible"] is False and b2["report"]["n_no_null"] == 1

    # REGRESSION (item 3): an end=None span is DROPPED (not a crash) and counted
    qEnd = _mkrow("11", "vidA", 1, [(0.0, None), (5.0, 8.0)], "How many airplanes appear?")
    bEnd = build_null_assignment({"11": qEnd}, [qEnd, only_air[1]], ["11"], 0.25, [0.5, 2.0], 2.0, 0)
    assert bEnd["report"]["n_correct_spans_dropped_end_none"] == 1, bEnd["report"]
    assert bEnd["assignment"]["11"]["correct_spans"] == [[5.0, 8.0]], bEnd["assignment"]["11"]

    # item 6: near-dup synonym exclusion (car~automobile~vehicle, kid~child) — car != dog
    assert labels_overlap(event_lemmas("how many cars"), event_lemmas("how many automobiles pass"))
    assert labels_overlap(event_lemmas("how many cars"), event_lemmas("how many vehicles pass"))
    assert labels_overlap(event_lemmas("how many kids"), event_lemmas("how many children playing"))
    assert not labels_overlap(event_lemmas("how many cars"), event_lemmas("how many dogs bark"))

    # item 5: null-reuse report present (5 "car" questions forced onto one lone allowed null span)
    reusers = [_mkrow(f"r{i}", "vidR", 1, [(0.0, 3.0)], "how many cars pass") for i in range(5)]
    lone = _mkrow("solo", "vidS", 1, [(0.0, 3.0)], "how many dogs bark")  # only label-excludable null
    bre = build_null_assignment({r["question_id"]: r for r in reusers}, reusers + [lone],
                                [r["question_id"] for r in reusers], 0.25, [0.5, 2.0], 2.0, 0)
    assert bre["report"]["null_reuse_max"] == 5 and "top_reused_null_spans" in bre["report"], bre["report"]
    assert "null_reuse_median" in bre["report"] and "null_reuse_gt20_flag" in bre["report"]

    # item 8: companion write + fail-closed sha verify (temp files; no real config touched)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cfgp = os.path.join(td, "cfg.json")
        comp = os.path.join(td, "cp0_null_assignment.json")
        json.dump({"gate": "CP-0"}, open(cfgp, "w"))
        sha = write_to_config(cfgp, built, companion_path=comp)
        cfg2 = json.load(open(cfgp))
        assert "assignment" not in cfg2["c6_null_assignment"], "big table not externalized"
        assert cfg2["c6_null_assignment"]["companion_sha256"] == sha and os.path.isfile(comp)
        assert load_and_verify_companion(cfg2, base_dir=td) == built["assignment"]
        with open(comp, "a") as f:
            f.write(" ")  # tamper
        try:
            load_and_verify_companion(cfg2, base_dir=td)
            raise AssertionError("companion sha mismatch not caught")
        except ValueError:
            pass

    print(f"cp0_null self-test: PASS (lemma backend={LEMMA_BACKEND}; label-exclusion + synonyms + "
          f"duration/density match + deterministic 1:1 + drop-no-null + end=None-drop + reuse-report + "
          f"companion write/verify all verified)")
    return True


def main():
    ap = argparse.ArgumentParser(description="CP-0 v2 wrong-input null assignment builder (C2/C6).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true", help="load EC-Bench (offline) + build the assignment")
    ap.add_argument("--write", action="store_true", help="with --build: write c6_null_assignment into the config")
    ap.add_argument("--cfg", default=CP0_META)
    ap.add_argument("--out", help="with --build: also dump the built assignment JSON here")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if args.build:
        import cp0_gate as G0
        p = G0.cp0_params(G0.load_cfg(args.cfg))
        rows_by_qid, all_rows, pinned_qids = load_pinned_rows()
        built = build_null_assignment(rows_by_qid, all_rows, pinned_qids,
                                      tol=p["null_duration_tol"], hard=p["null_duration_hard"],
                                      density_factor=p["null_density_factor"], seed=p["seed"])
        print(json.dumps(built["report"], indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(built, f, ensure_ascii=False, indent=2)
            print(f"[cp0_null] wrote assignment dump -> {args.out}")
        if args.write:
            sha = write_to_config(args.cfg, built)
            print(f"[cp0_null] wrote companion {os.path.relpath(COMPANION, ROOT)} "
                  f"(sha256={sha}) + slim c6_null_assignment into {args.cfg} (NOT chmod'd)")
        sys.exit(0)
    ap.print_help(); sys.exit(2)


if __name__ == "__main__":
    main()
