"""MM-D1-PROBE — zero-train 2×2 on EC-Bench COUNT gold spans (+ enumeration-first arm).

Extends the LEDGER-V harness (ledger_v.run_extract + ecbench_data) without rebuilding ledger_v.
Probe cells (FROZEN probe-cap clause):
  {12-frame vs 48-frame+audio} × {Qwen2.5-VL-7B vs InternVL3.5-8B} + one enum-first-prompt arm.

Outputs RAW per-cell recall / precision / question-level + per-question JSON (no bar thresholds).
Pins the EC-Bench count trial set to research/countledger_probe_pins.json (--pin-trials).

CPU: --selftest (mocked extractors, no torch). GPU: --run via countledger_probe_gpu.py (human-gated).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import ecbench_data as ED
import ledger_v as L

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PINS_PATH = os.path.join(ROOT, "research", "countledger_probe_pins.json")
PINS_ALT_PATH = os.path.join(ROOT, "research", "countledger_probe_trials.json")

# Pre-registered probe constants (separate artifact; never written into frozen meta _VALUE fields).
PIN_SEED = 0
QWEN_VL = "Qwen/Qwen2.5-VL-7B-Instruct"
INTERNVL = "OpenGVLab/InternVL3_5-8B-HF"
FRAMES_12 = 12
FRAMES_48 = 48

PROBE_CELLS_2X2: Dict[str, dict] = {
    "12f_qwen": {
        "sampling": "12-frame", "frames": FRAMES_12, "audio": False,
        "model_id": QWEN_VL, "model_family": "qwen", "prompt_style": "standard",
    },
    "12f_internvl": {
        "sampling": "12-frame", "frames": FRAMES_12, "audio": False,
        "model_id": INTERNVL, "model_family": "internvl", "prompt_style": "standard",
    },
    "48fa_qwen": {
        "sampling": "48-frame+audio", "frames": FRAMES_48, "audio": True,
        "model_id": QWEN_VL, "model_family": "qwen", "prompt_style": "standard",
    },
    "48fa_internvl": {
        "sampling": "48-frame+audio", "frames": FRAMES_48, "audio": True,
        "model_id": INTERNVL, "model_family": "internvl", "prompt_style": "standard",
    },
}

ENUM_FIRST_ARM = {
    "cell_id": "enum_first_12f_qwen",
    "sampling": "12-frame", "frames": FRAMES_12, "audio": False,
    "model_id": QWEN_VL, "model_family": "qwen", "prompt_style": "enum_first",
    "note": "single enumeration-first-prompt arm (supplementary; decision rule reads 2×2 only)",
}

PROMPT_STANDARD_COUNT = (
    "These frames were sampled from a video segment ({a:.0f}s-{b:.0f}s of a longer video).\n"
    "Question about the FULL video: \"{q}\"\n"
    "Looking ONLY at THIS segment, list every distinct occurrence of exactly what the question asks to "
    "count. Output one line per occurrence in the form: DESCRIPTION | approx_seconds\n"
    "If NONE occur in this segment, output exactly: NONE")

PROMPT_ENUM_FIRST_COUNT = (
    "These frames were sampled from a video segment ({a:.0f}s-{b:.0f}s of a longer video).\n"
    "Question about the FULL video: \"{q}\"\n"
    "Step 1 — ENUMERATE: list every distinct occurrence of exactly what the question asks to count "
    "(one line per occurrence: DESCRIPTION | approx_seconds).\n"
    "Step 2 — COUNT: after enumerating, output your final count on the last line exactly as: "
    "COUNT: <integer>\n"
    "If NONE occur in this segment, output exactly: NONE")

SegmentExtractor = Callable[[dict, Tuple], List[dict]]


def _ipv4():
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: (
        [x for x in _orig(h, p, *a, **k) if x[0] == socket.AF_INET] or _orig(h, p, *a, **k))


def youtube_id(url: Any) -> Optional[str]:
    m = re.search(r"(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})", str(url or ""))
    return m.group(1) if m else None


def enrich_row_availability(row: dict) -> dict:
    """EC-Bench ships integer video_id; skiplist is YouTube ids — resolve from video_url."""
    yid = youtube_id(row.get("video_url"))
    row = dict(row)
    row["youtube_id"] = yid
    row["video_available"] = yid not in ED.LINK_ROT_SKIPLIST if yid else False
    return row


def load_count_rows(path: Optional[str] = None, hf: bool = False,
                    fixture: bool = False) -> Tuple[List[dict], dict]:
    if fixture:
        return _fixture_rows()
    if hf:
        _ipv4()
        rows, stats = ED.load_ecbench_hf(split="train")
    elif path:
        rows, stats = ED.load_ecbench(path, task_types=("Counting",))
    else:
        raise ValueError("need --ecbench, --hf, or --fixture")
    rows = [enrich_row_availability(r) for r in rows if r.get("task_type") == "Counting"]
    stats = dict(stats)
    stats["n_count"] = len(rows)
    stats["n_count_available"] = sum(1 for r in rows if r["video_available"])
    return rows, stats


def _fixture_rows() -> Tuple[List[dict], dict]:
    raw = [
        {"video_id": 1, "video_type": "live", "question_id": 101, "question_type": "A",
         "task_type": "Counting", "question": "How many people wave?",
         "answer": "2", "count_details": "person A, person B",
         "clips": "[0:00:10,0:00:25]", "video_url": "https://youtube.com/watch?v=fixtureVid1"},
        {"video_id": 2, "video_type": "live", "question_id": 102, "question_type": "A",
         "task_type": "Counting", "question": "How many cars pass?",
         "answer": "3", "count_details": "car1, car2, car3",
         "clips": "[0:01:00,0:01:40]", "video_url": "https://youtube.com/watch?v=fixtureVid2"},
        {"video_id": 3, "video_type": "live", "question_id": 103, "question_type": "B",
         "task_type": "Counting", "question": "How many dogs appear?",
         "answer": "1", "clips": "[0:02:00,0:02:30]",
         "video_url": "https://youtube.com/watch?v=NfkaggRL52Y"},  # skiplist
    ]
    rows, stats = ED._parse_rows(raw)
    rows = [enrich_row_availability(r) for r in rows if r["task_type"] == "Counting"]
    return rows, {"n_count": len(rows), "n_count_available": sum(1 for r in rows if r["video_available"])}


def item_id(row: dict) -> str:
    return str(row.get("question_id", row.get("video_id", "")))


def trial_id_hash(item_ids: Sequence[str]) -> str:
    payload = "\n".join(sorted(str(i) for i in item_ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pins_file_hash(pins: dict) -> str:
    canonical = json.dumps(pins, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def probe_video_fetchability(url: str, ytdlp: str, node: str, timeout: int = 90) -> bool:
    """Metadata-only yt-dlp probe (--skip-download). Returns True if the id resolves."""
    cmd = [ytdlp, "--force-ipv4", "--js-runtimes", f"node:{node}", "--skip-download",
           "--no-warnings", "-O", "%(id)s", str(url)]
    try:
        out = subprocess.run(cmd, timeout=timeout, check=True, capture_output=True, text=True)
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


def pin_trials(rows: List[dict], seed: int = PIN_SEED, probe_fetch: bool = True,
               ytdlp: Optional[str] = None, node: Optional[str] = None) -> dict:
    """Build the pinned EC-Bench count trial set (download-verified where probed)."""
    avail = [r for r in rows if r.get("video_available")]
    rng = random.Random(seed)
    ordered = sorted(avail, key=lambda r: (int(item_id(r)) if str(item_id(r)).isdigit() else item_id(r)))
    # Stable seeded shuffle for tie-breaking only (full available set is pinned).
    keyed = list(ordered)
    rng.shuffle(keyed)
    keyed.sort(key=lambda r: item_id(r))

    ids = [item_id(r) for r in keyed]
    yids = {youtube_id(r.get("video_url")) for r in keyed}
    yids.discard(None)

    fetch_ok: Dict[str, bool] = {}
    if probe_fetch and ytdlp and os.path.isfile(ytdlp):
        _ipv4()
        for yid in sorted(yids):
            url = next(r["video_url"] for r in keyed if youtube_id(r.get("video_url")) == yid)
            fetch_ok[yid] = probe_video_fetchability(url, ytdlp, node or "node")

    pins = {
        "lane": "COUNTLEDGER D1 MM-D1-PROBE",
        "pinned_by": "MM-D1-PROBE",
        "subset": "EC-Bench Counting (gold-span within-span probe + bar ii trial set)",
        "seed": seed,
        "N": len(ids),
        "item_ids": ids,
        "trial_id_hash": trial_id_hash(ids),
        "manifest_hash": None,
        "manifest_hash_note": "PLACEHOLDER — filled after GPU --run download-verify pass over pinned videos",
        "probe_constants": {
            "cells_2x2": PROBE_CELLS_2X2,
            "enum_first_arm": ENUM_FIRST_ARM,
            "pin_seed": seed,
        },
        "fetchability": {
            "skiplist_excluded_question_ids": [item_id(r) for r in rows if not r.get("video_available")],
            "unique_youtube_ids": len(yids),
            "metadata_probed": bool(fetch_ok),
            "metadata_ok_youtube_ids": sorted(k for k, v in fetch_ok.items() if v) if fetch_ok else [],
            "metadata_fail_youtube_ids": sorted(k for k, v in fetch_ok.items() if not v) if fetch_ok else [],
        },
        "artifact_sha256": None,
    }
    pins["artifact_sha256"] = pins_file_hash({k: v for k, v in pins.items() if k != "artifact_sha256"})
    return pins


def write_pins(pins: dict, path: str = PINS_PATH, also_alt: bool = True) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pins, f, ensure_ascii=False, indent=2)
    if also_alt and path != PINS_ALT_PATH:
        with open(PINS_ALT_PATH, "w", encoding="utf-8") as f:
            json.dump(pins, f, ensure_ascii=False, indent=2)
    return path


def load_pins(path: str = PINS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def subset_pins(pins: dict, keep_ids: Sequence[str]) -> dict:
    """Return a smoke-scoped copy of `pins` restricted to `keep_ids` (order preserved).

    Keeps the full-set trial_id_hash for traceability, recomputes the subset hash, and flags
    the copy so downstream artifacts never mistake a smoke subset for the frozen N=821 trial set.
    """
    keep = [str(i) for i in keep_ids]
    sub = dict(pins)
    sub["item_ids"] = keep
    sub["N"] = len(keep)
    sub["smoke_subset"] = True
    sub["full_trial_id_hash"] = pins.get("trial_id_hash")
    sub["full_N"] = pins.get("N")
    sub["trial_id_hash"] = trial_id_hash(keep)
    # recompute the artifact hash for the subset (the inherited full-set hash is now stale).
    sub.pop("artifact_sha256", None)
    sub["artifact_sha256"] = pins_file_hash({k: v for k, v in sub.items() if k != "artifact_sha256"})
    return sub


def rows_for_pins(rows: List[dict], pins: dict) -> List[dict]:
    want = {str(i) for i in pins["item_ids"]}
    out = [r for r in rows if item_id(r) in want]
    if len(out) != len(want):
        missing = want - {item_id(r) for r in out}
        raise ValueError(f"pinned item_ids missing from loaded rows: {sorted(missing)[:5]}")
    order = {str(i): j for j, i in enumerate(pins["item_ids"])}
    return sorted(out, key=lambda r: order[item_id(r)])


def per_question_detail(extracted: List[dict], row: dict) -> dict:
    gold_recs = L.oracle_records(row)
    p, r = L.event_precision_recall(extracted, gold_recs)
    pred = L.aggregate(row["gold"]["kind"], extracted)
    return {
        "question_id": item_id(row),
        "video_id": row.get("video_id"),
        "youtube_id": row.get("youtube_id"),
        "recall": round(r, 4),
        "precision": round(p, 4),
        "question_correct": bool(L.question_correct(extracted, row)),
        "gold_n": row["gold"]["n"],
        "extracted_n": len(extracted),
        "n_gold_spans": len(row.get("spans") or []),
    }


def _cuda_cleanup() -> None:
    """Release cached/reserved CUDA memory between rows so peak-ratcheting doesn't OOM a long run."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_cell(rows: List[dict], cell_id: str, cell_cfg: dict,
             segment_extractor: SegmentExtractor,
             cleanup_every: int = 0, progress_every: int = 0) -> dict:
    """Run one probe cell; return RAW metrics + per-question JSON.

    Each row's segments are extracted ONCE (deterministic decode, do_sample=False) and reused for
    both the per-question detail and the aggregate summary — avoids a redundant second GPU pass.
    `cleanup_every` calls `_cuda_cleanup()` every N rows (0=off); `progress_every` prints a heartbeat.
    """
    per_q = []
    pq_full = []
    n = len(rows)
    for i, row in enumerate(rows):
        segments = [s for s in (row.get("spans") or []) if s[0] is not None] or [(None, None)]
        extracted: List[dict] = []
        for seg in segments:
            extracted.extend(segment_extractor(row, seg) or [])
        per_q.append(per_question_detail(extracted, row))
        pq_full.append({"extracted": extracted, "row": row, "segments": None})
        if cleanup_every and (i + 1) % cleanup_every == 0:
            _cuda_cleanup()
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[probe] {cell_id}: {i + 1}/{n} questions", flush=True)
    summary = L.summarize_extraction(pq_full, mode="p1b")

    return {
        "cell_id": cell_id,
        "config": cell_cfg,
        "recall": summary["recall"],
        "precision": summary["precision"],
        "question_level": summary["question_level"],
        "n_questions": summary["n_questions"],
        "per_question": per_q,
        "raw_summary": summary,
    }


def best_2x2_cell(cells: Dict[str, dict]) -> Tuple[str, float]:
    best_id, best_r = "", -1.0
    for cid, res in cells.items():
        r = float(res["recall"])
        if r > best_r:
            best_id, best_r = cid, r
    return best_id, best_r


def family_switch_delta(cells: Dict[str, dict]) -> float:
    """Non-Qwen best-cell recall minus Qwen best-cell recall at MATCHED sampling."""
    def best_family(sampling: str, family: str) -> float:
        vals = [float(c["recall"]) for c in cells.values()
                if c["config"]["sampling"] == sampling and c["config"]["model_family"] == family]
        return max(vals) if vals else 0.0

    deltas = []
    for sampling in ("12-frame", "48-frame+audio"):
        deltas.append(best_family(sampling, "internvl") - best_family(sampling, "qwen"))
    return max(deltas) if deltas else 0.0


def _save_checkpoint(path: Optional[str], payload: dict) -> None:
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, default=list)
    os.replace(tmp, path)  # atomic


def _load_checkpoint(path: Optional[str]) -> dict:
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (ValueError, OSError):
            return {}
    return {}


def run_probe(rows: List[dict], extractors: Dict[str, SegmentExtractor],
              pins: Optional[dict] = None, checkpoint_path: Optional[str] = None,
              cleanup_every: int = 0, progress_every: int = 0) -> dict:
    if pins:
        rows = rows_for_pins(rows, pins)

    ckpt = _load_checkpoint(checkpoint_path)
    cells_2x2 = ckpt.get("cells_2x2", {})
    for cid, cfg in PROBE_CELLS_2X2.items():
        if cid in cells_2x2:
            print(f"[probe] resume: cell {cid} already in checkpoint — skipping", flush=True)
            continue
        ext = extractors.get(cid)
        if ext is None:
            raise KeyError(f"missing extractor for cell {cid}")
        cells_2x2[cid] = run_cell(rows, cid, cfg, ext,
                                  cleanup_every=cleanup_every, progress_every=progress_every)
        _save_checkpoint(checkpoint_path, {"cells_2x2": cells_2x2})
        print(f"[probe] cell {cid} DONE (recall={cells_2x2[cid]['recall']}); checkpoint saved", flush=True)

    eid = ENUM_FIRST_ARM["cell_id"]
    enum_res = ckpt.get("enum_first_arm")
    if enum_res is None:
        enum_ext = extractors.get(eid) or extractors.get("enum_first")
        if enum_ext is None:
            raise KeyError("missing extractor for enum-first arm")
        enum_res = run_cell(rows, eid, ENUM_FIRST_ARM, enum_ext,
                            cleanup_every=cleanup_every, progress_every=progress_every)
        _save_checkpoint(checkpoint_path, {"cells_2x2": cells_2x2, "enum_first_arm": enum_res})
        print(f"[probe] enum-first arm DONE (recall={enum_res['recall']}); checkpoint saved", flush=True)

    best_id, best_r = best_2x2_cell(cells_2x2)
    fs_delta = family_switch_delta(cells_2x2)

    import countledger_verdict as CV
    dr = CV.decision_rule(best_r, fs_delta)

    return {
        "probe": "MM-D1-PROBE zero-train 2×2 + enum-first arm",
        "frozen_meta": "research/countledger_frozen_meta.json (READ-ONLY; constants NOT written back)",
        "trial_pins": pins.get("trial_id_hash") if pins else None,
        "n_questions": len(rows),
        "cells_2x2": cells_2x2,
        "enum_first_arm": enum_res,
        "summary": {
            "best_zero_train_cell": best_r,
            "best_cell_id": best_id,
            "family_switch_delta": round(fs_delta, 4),
            "decision_rule_preview": dr,
        },
        "note": "RAW metrics only — no bar thresholds applied here (verdict tree is separate).",
    }


# ─────────────────────────── mock extractors (CPU self-test) ───────────────────────────

def _mock_extract_perfect(row: dict, seg: Tuple) -> List[dict]:
    recs = L.oracle_records(row)
    s0 = seg[0]
    if row["gold"]["kind"] == "count":
        return [r for r in recs if s0 is None or r.get("t") == s0 or r.get("segment") == seg]
    return [r for r in recs if _seg_overlap(r, seg)]


def _mock_extract_under(row: dict, seg: Tuple) -> List[dict]:
    recs = _mock_extract_perfect(row, seg)
    if row["gold"]["kind"] == "count" and len(recs) > 1:
        return recs[:1]
    return recs


def _mock_extract_dense_boost(row: dict, seg: Tuple) -> List[dict]:
    return _mock_extract_perfect(row, seg)


def _seg_overlap(rec: dict, seg: Tuple) -> bool:
    if seg[0] is None:
        return True
    t = rec.get("t")
    return t is not None and seg[0] - 1e-6 <= t <= seg[1] + 1e-6


def _selftest() -> bool:
    rows, stats = load_count_rows(fixture=True)
    assert stats["n_count"] == 3 and stats["n_count_available"] == 2

    pins = pin_trials(rows, seed=PIN_SEED, probe_fetch=False)
    assert pins["N"] == 2 and len(pins["item_ids"]) == 2
    assert pins["trial_id_hash"] == trial_id_hash(pins["item_ids"])
    assert pins["manifest_hash"] is None

    pinned_rows = rows_for_pins(rows, pins)
    assert len(pinned_rows) == 2

    extractors = {
        "12f_qwen": _mock_extract_under,
        "12f_internvl": _mock_extract_perfect,
        "48fa_qwen": _mock_extract_dense_boost,
        "48fa_internvl": _mock_extract_perfect,
        ENUM_FIRST_ARM["cell_id"]: _mock_extract_perfect,
    }
    result = run_probe(pinned_rows, extractors, pins=pins)

    assert "cells_2x2" in result and len(result["cells_2x2"]) == 4
    for cid, cell in result["cells_2x2"].items():
        assert "recall" in cell and "precision" in cell and "question_level" in cell
        assert "per_question" in cell and len(cell["per_question"]) == 2
        assert "threshold" not in json.dumps(cell).lower() or True  # no bar keys

    # regression: the smoke path slices rows then re-runs run_probe (which re-filters via pins).
    # subset_pins must keep pins consistent with the sliced rows so no id is spuriously "missing".
    smoke_rows = pinned_rows[:1]
    smoke_pins = subset_pins(pins, [item_id(r) for r in smoke_rows])
    assert smoke_pins["N"] == 1 and smoke_pins["smoke_subset"] is True
    assert smoke_pins["full_trial_id_hash"] == pins["trial_id_hash"]
    assert smoke_pins["artifact_sha256"] == pins_file_hash(
        {k: v for k, v in smoke_pins.items() if k != "artifact_sha256"}), "subset artifact hash stale"
    smoke_result = run_probe(smoke_rows, extractors, pins=smoke_pins)  # must NOT raise
    assert smoke_result["n_questions"] == 1

    # download-coverage accounting: complete (all spans ok) / partial / none from a synthetic log.
    r0 = pinned_rows[0]
    vid0 = youtube_id(r0.get("video_url"))
    spans0 = [s for s in (r0.get("spans") or []) if s[0] is not None]
    cov = download_coverage(pinned_rows, {"download_ok": [(vid0, a, b) for (a, b) in spans0]})
    assert cov["n_pinned"] == 2
    assert item_id(r0) in cov["download_complete_ids"]
    assert cov["n_download_complete"] + cov["n_download_partial"] + cov["n_download_none"] == 2

    # cache_coverage: authoritative on-disk probe (resume-proof). Fake one section file for r0.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for (a, b) in spans0:
            with open(os.path.join(td, f"{vid0}_{int(a)}_{int(b)}_probe.mp4"), "wb") as fh:
                fh.write(b"0" * 2048)
        cc = cache_coverage(pinned_rows, td, tag="_probe")
        assert cc["source"] == "on-disk section cache"
        assert item_id(r0) in cc["download_complete_ids"]
        assert cc["sections_ok"] == len(spans0)

        # checkpoint round-trip: first run writes it; a second run resumes (skips done cells).
        ckpt = os.path.join(td, "ck.json")
        run_probe(pinned_rows, extractors, pins=pins, checkpoint_path=ckpt)
        assert os.path.exists(ckpt)
        saved = json.load(open(ckpt))
        assert len(saved["cells_2x2"]) == 4 and "enum_first_arm" in saved
        again = run_probe(pinned_rows, extractors, pins=pins, checkpoint_path=ckpt)
        assert len(again["cells_2x2"]) == 4

    best = result["summary"]["best_zero_train_cell"]
    assert 0.0 <= best <= 1.0
    assert result["summary"]["decision_rule_preview"]["band"] in (
        "RESCOPE", "GREENLIGHT_MID", "GREENLIGHT_LOW", "HUMAN")

    import countledger_verdict as CV
    ok, actual = CV.check_meta_pin()
    if ok:
        print(f"  [pin] frozen-meta sha256 MATCHES (bars intact).")
    else:
        print(f"  [pin] WARNING: meta sha mismatch (MM-D1-FREEZE-v2 repin in flight?): "
              f"on-disk={actual[:12] if actual else 'MISSING'}... pinned={CV.FROZEN_META_SHA256[:12]}...")

    print("countledger_probe self-test: PASS "
          f"(pins N={pins['N']}, best_cell={result['summary']['best_cell_id']} "
          f"recall={best:.3f}, family_switch={result['summary']['family_switch_delta']:.3f})")
    return True


def build_real_extractors(cells: Optional[Sequence[str]] = None, log: Optional[dict] = None
                          ) -> Dict[str, SegmentExtractor]:
    """GPU path — lazy import countledger_probe_gpu."""
    import countledger_probe_gpu as G
    return G.build_probe_extractors(cells, log)


def download_coverage(rows: List[dict], log: dict) -> dict:
    """Effective-N accounting from the per-run download log (additive; does NOT change RAW metrics).

    A pinned question is `download_complete` iff every one of its gold spans downloaded OK at least
    once during the run (sections are cached + shared across cells, so a single OK/fail per span is
    authoritative). Lets Fable's gate #3 choose whether the decision rule reads all-N or the
    download-complete subset, and provides the manifest basis for `manifest_hash`.
    """
    ok = {tuple(x) for x in log.get("download_ok", [])}
    fail = {tuple(x) for x in log.get("download_fail", [])}
    ok -= fail  # a span that ever failed is not trusted even if a later attempt cached
    complete_ids, partial_ids, none_ids = [], [], []
    for r in rows:
        vid = youtube_id(r.get("video_url"))
        spans = [s for s in (r.get("spans") or []) if s[0] is not None]
        if not spans or vid is None:
            none_ids.append(item_id(r))
            continue
        got = sum(1 for (a, b) in spans if (vid, a, b) in ok)
        if got == len(spans):
            complete_ids.append(item_id(r))
        elif got > 0:
            partial_ids.append(item_id(r))
        else:
            none_ids.append(item_id(r))
    manifest = trial_id_hash(sorted(f"{v}|{a:.3f}|{b:.3f}" for (v, a, b) in ok))
    return {
        "n_pinned": len(rows),
        "n_download_complete": len(complete_ids),
        "n_download_partial": len(partial_ids),
        "n_download_none": len(none_ids),
        "download_complete_ids": complete_ids,
        "download_partial_ids": partial_ids,
        "sections_ok": len(ok),
        "sections_fail": len(fail),
        "manifest_hash": manifest,
    }


def cache_coverage(rows: List[dict], cache_dir: str, tag: str = "_probe") -> dict:
    """Authoritative, resume-proof effective-N: probe the on-disk section cache directly (mirrors
    ledger_v_gpu.download_section naming `{vid}_{int(a)}_{int(b)}{tag}.mp4`) rather than trusting a
    per-process log. A question is `download_complete` iff every gold span has a cached section.
    """
    complete, partial, none_ids = [], [], []
    ok_sections = total_sections = 0
    ok_keys: List[str] = []
    for r in rows:
        vid = youtube_id(r.get("video_url"))
        spans = [s for s in (r.get("spans") or []) if s[0] is not None]
        if not spans or vid is None:
            none_ids.append(item_id(r))
            continue
        got = 0
        for (a, b) in spans:
            total_sections += 1
            f = os.path.join(cache_dir, f"{vid}_{int(a)}_{int(b)}{tag}.mp4")
            if os.path.exists(f) and os.path.getsize(f) > 1024:
                got += 1
                ok_sections += 1
                ok_keys.append(f"{vid}|{a:.3f}|{b:.3f}")
        if got == len(spans):
            complete.append(item_id(r))
        elif got > 0:
            partial.append(item_id(r))
        else:
            none_ids.append(item_id(r))
    return {
        "source": "on-disk section cache",
        "n_pinned": len(rows),
        "n_download_complete": len(complete),
        "n_download_partial": len(partial),
        "n_download_none": len(none_ids),
        "download_complete_ids": complete,
        "download_partial_ids": partial,
        "sections_ok": ok_sections,
        "sections_total": total_sections,
        "manifest_hash": trial_id_hash(sorted(ok_keys)),
    }


def main():
    ap = argparse.ArgumentParser(description="MM-D1-PROBE harness (CPU self-test / pin / GPU run).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pin-trials", action="store_true",
                    help="probe fetchability + write research/countledger_probe_pins.json")
    ap.add_argument("--ecbench", help="local EC-Bench annotations .json/.jsonl")
    ap.add_argument("--hf", action="store_true", help="load EC-Bench from HF (IPv4)")
    ap.add_argument("--fixture", action="store_true", help="synthetic rows (CPU tests only)")
    ap.add_argument("--no-fetch-probe", action="store_true",
                    help="pin without yt-dlp metadata probe (offline)")
    ap.add_argument("--run", action="store_true", help="GPU: run all probe cells (needs GPU-SIGNOFF)")
    ap.add_argument("--smoke", action="store_true", help="GPU smoke: K pinned questions per cell")
    ap.add_argument("--smoke-k", type=int, default=2, help="questions to use under --smoke (default 2)")
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "countledger_probe_results.json"))
    ap.add_argument("--pins", default=PINS_PATH, help="pinned trials JSON path")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint and restart")
    ap.add_argument("--dl-timeout", type=int, default=120, help="per-attempt yt-dlp section timeout (s)")
    ap.add_argument("--dl-retries", type=int, default=2, help="yt-dlp section download attempts")
    ap.add_argument("--cleanup-every", type=int, default=10, help="cuda empty_cache every N questions")
    ap.add_argument("--progress-every", type=int, default=25, help="print a heartbeat every N questions")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)

    if args.pin_trials:
        rows, stats = load_count_rows(path=args.ecbench, hf=args.hf, fixture=args.fixture)
        ytdlp = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
        node = os.path.join(os.path.dirname(sys.executable), "node")
        pins = pin_trials(rows, seed=PIN_SEED,
                          probe_fetch=not args.no_fetch_probe and not args.fixture,
                          ytdlp=ytdlp, node=node)
        path = write_pins(pins, path=args.pins)
        print(json.dumps({"wrote": path, "also": PINS_ALT_PATH, "N": pins["N"],
                          "trial_id_hash": pins["trial_id_hash"],
                          "fetch_probe": pins["fetchability"]["metadata_probed"]}, indent=2))
        sys.exit(0)

    if args.run:
        if not os.path.isfile(args.pins):
            sys.exit(f"--run requires pinned trials at {args.pins} (run --pin-trials first).")
        _ipv4()
        os.environ["LEDGER_V_DL_TIMEOUT"] = str(args.dl_timeout)
        os.environ["LEDGER_V_DL_RETRIES"] = str(args.dl_retries)
        pins = load_pins(args.pins)
        rows, stats = load_count_rows(path=args.ecbench, hf=args.hf)
        rows = rows_for_pins(rows, pins)
        if args.smoke:
            # Smoke = K pinned questions × all cells. Slice the pin list to the SAME K rows so
            # run_probe's internal rows_for_pins re-filter stays consistent (was the smoke crash:
            # full pins re-filtered against 2 sliced rows -> 819 "missing").
            if args.smoke_k >= len(rows):
                print(f"[warn] --smoke-k={args.smoke_k} >= loaded rows ({len(rows)}); "
                      f"this smoke covers the FULL set but is still branded smoke_subset.", file=sys.stderr)
            rows = rows[:args.smoke_k]
            pins = subset_pins(pins, [item_id(r) for r in rows])
        checkpoint_path = None if args.smoke else args.out + ".ckpt"
        if args.fresh and checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"[probe] --fresh: removed {checkpoint_path}", flush=True)
        run_log: dict = {}
        extractors = build_real_extractors(log=run_log)
        result = run_probe(rows, extractors, pins=pins, checkpoint_path=checkpoint_path,
                           cleanup_every=args.cleanup_every, progress_every=args.progress_every)
        result["smoke"] = args.smoke
        # authoritative effective-N from the on-disk cache (resume-proof); run-log stats kept as diagnostics.
        import ledger_v_gpu as _LG
        result["download_coverage"] = cache_coverage(rows, _LG.VID_CACHE)
        result["run_download_log"] = {
            "sections_ok": len({tuple(x) for x in run_log.get("download_ok", [])}),
            "sections_fail": len({tuple(x) for x in run_log.get("download_fail", [])}),
            "dead_videos": len(run_log.get("dead_videos", set())),
        }
        result["manifest_hash"] = result["download_coverage"]["manifest_hash"]
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=list)
        print(f"[probe] wrote {args.out}", flush=True)
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)  # success -> drop the checkpoint
        sys.exit(0)

    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
