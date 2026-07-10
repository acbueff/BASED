#!/usr/bin/env python
"""CP-0 runner — sample-k over the pinned 505, persist per-segment k-sample records, score offline.

The GPU half of CP-0. Reuses the resilient MM-D1-PROBE harness (`countledger_probe`): pinned trial
loading, per-arm checkpoint+resume, `_cuda_cleanup` every N questions, per-video dead-skip via a shared
`log`, IPv4 forcing, fail-fast section downloads. Instead of the greedy 2x2 cells it runs the CP-0
sample-k arms (`countledger_probe_gpu.build_cp0_extractors`, Qwen only), persists the raw k-sample
records, and scores them with the torch-free `cp0_gate` to emit the KILL_D1/GREENLIGHT_TRAIN/
HUMAN_FABLE_LEAF verdict.

Config-driven: arms, base model, k, temperature, top_p, seed all come from
`research/countledger_cp0_gate_meta.json` — nothing is hardcoded.

CPU: `--selftest` (mock sample-k extractor, no torch). GPU: `--run` (human/orchestrator-gated; see the
GPU-RUN-CMD footer). This module builds + CPU-tests only; the orchestrator freezes the config and runs
the GPU job.

⚠️ The scored design is BLOCKED_PENDING_REDESIGN (config `blocker_2026_07_10`; label-only union is a
timestamp-diversity pump per the cross-family review). Do NOT run the GPU job until Fable adjudicates the
gold-timestamp-grounding + wrong-input-null redesign. This runner is the faithful CURRENT-spec harness.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

import cp0_gate as G0
import countledger_probe as P
import ledger_v as L  # torch-free: COUNT_INSTANCE_LABEL for the mock extractor

ROOT = P.ROOT
DEFAULT_OUT = os.path.join(ROOT, "research", "cp0_results.json")


# ─────────────────────────── record slimming + shape normalization ───────────────────────────

def _slim(rec: dict) -> dict:
    """Persist only what the offline scorer needs (t) plus event/span for auditing. Drops the tuple
    `segment` (redundant — position in the structure encodes it) to keep the blob JSON-lean."""
    return {"t": rec.get("t"), "event": rec.get("event"), "span": rec.get("span", "")}


def _normalize_klists(klists, k: int) -> List[list]:
    """Force exactly k record-lists for a segment (defensive: a fallback path could return fewer)."""
    klists = list(klists or [])
    if len(klists) < k:
        klists = klists + [[] for _ in range(k - len(klists))]
    elif len(klists) > k:
        klists = klists[:k]
    return klists


# ─────────────────────────── per-arm run loop (mirrors countledger_probe.run_cell) ───────────────────────────

def run_cp0_cell(rows: List[dict], arm_id: str, arm_cfg: dict, sampling_extractor: Callable,
                 k: int, cleanup_every: int = 0, progress_every: int = 0) -> dict:
    """Run ONE CP-0 arm over `rows`; persist per-segment k-sample records. Mirrors run_cell's loop, cuda
    cleanup cadence, and progress heartbeat, but stores the [k record-lists]-per-segment structure the
    offline scorer consumes (rather than a flat aggregate)."""
    questions = []
    n = len(rows)
    for i, row in enumerate(rows):
        segments = [s for s in (row.get("spans") or []) if s[0] is not None] or [(None, None)]
        seg_samples = []
        for seg in segments:
            klists = _normalize_klists(sampling_extractor(row, seg), k)
            seg_samples.append([[_slim(r) for r in (lst or [])] for lst in klists])
        questions.append({
            "question_id": P.item_id(row),
            "video_id": row.get("video_id"),
            "youtube_id": row.get("youtube_id"),
            "gold_n": row["gold"]["n"],
            "n_gold_spans": len(row.get("spans") or []),
            "segments": seg_samples,
        })
        if cleanup_every and (i + 1) % cleanup_every == 0:
            P._cuda_cleanup()
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[cp0] {arm_id}: {i + 1}/{n} questions", flush=True)
    return {"arm_id": arm_id, "config": arm_cfg, "k": k, "n_questions": len(questions),
            "questions": questions}


def run_cp0(rows: List[dict], extractors: Dict[str, Callable], arms: Dict[str, dict], k: int,
            checkpoint_path: Optional[str] = None, cleanup_every: int = 0,
            progress_every: int = 0) -> dict:
    """Run all CP-0 arms with per-arm checkpoint+resume. Returns {"arms": {arm_id: arm_data}}."""
    ckpt = P._load_checkpoint(checkpoint_path)
    arms_out = ckpt.get("arms", {})
    for arm_id, arm_cfg in arms.items():
        if arm_id in arms_out:
            print(f"[cp0] resume: arm {arm_id} already in checkpoint — skipping", flush=True)
            continue
        ext = extractors.get(arm_id)
        if ext is None:
            raise KeyError(f"missing sampling extractor for arm {arm_id!r}")
        arms_out[arm_id] = run_cp0_cell(rows, arm_id, arm_cfg, ext, k,
                                        cleanup_every=cleanup_every, progress_every=progress_every)
        P._save_checkpoint(checkpoint_path, {"arms": arms_out})
        print(f"[cp0] arm {arm_id} DONE ({arms_out[arm_id]['n_questions']} q); checkpoint saved", flush=True)
    return {"arms": arms_out}


def arms_from_cfg(cfg: dict) -> Dict[str, dict]:
    """The two Qwen arms to run, from config arms_run_both_kill_on_max (fail loudly if absent)."""
    return dict(G0._need(cfg, "arms_run_both_kill_on_max"))


# ─────────────────────────── mock sample-k extractor (CPU self-test; no torch) ───────────────────────────

def _mock_sampling_extractor(k: int) -> Callable:
    """A CPU mock returning k record-lists per segment (no download, no torch). Sample j emits a
    gold_n-sized set of temporally-spread count records with a small per-sample perturbation, so the
    union/vote frontiers are non-trivial and the pipeline exercises clustering + pooling end to end."""
    def ext(row: dict, seg: Tuple) -> List[List[dict]]:
        a = seg[0]
        base = 0.0 if a is None else float(a)
        gold_n = int(row["gold"]["n"])
        out = []
        for j in range(k):
            m = max(0, gold_n - (j % 2))  # even samples emit gold_n, odd samples one fewer
            recs = [{"segment": seg, "event": L.COUNT_INSTANCE_LABEL, "t": base + 5.0 * idx,
                     "span": f"mock s{j} i{idx}"} for idx in range(m)]
            out.append(recs)
        return out
    return ext


def _selftest() -> bool:
    cfg = G0.load_cfg()
    p = G0.cp0_params(cfg)
    k = p["k"]
    arms = arms_from_cfg(cfg)
    assert set(arms) == {"12f_qwen", "48fa_qwen"}, arms

    rows, stats = P.load_count_rows(fixture=True)
    rows = [r for r in rows if r["video_available"]]      # the pinned/available subset the real run uses
    assert len(rows) == 2, len(rows)

    extractors = {aid: _mock_sampling_extractor(k) for aid in arms}
    result = run_cp0(rows, extractors, arms, k)
    assert set(result["arms"]) == set(arms)
    for aid, arm in result["arms"].items():
        assert arm["k"] == k and arm["n_questions"] == 2
        for q in arm["questions"]:
            assert "gold_n" in q and "segments" in q
            for seg in q["segments"]:
                assert len(seg) == k, (aid, len(seg))            # exactly k sample-lists per segment
                for lst in seg:
                    for rec in lst:
                        assert set(rec) == {"t", "event", "span"}, rec  # slimmed
    # questions_from_arm round-trips into the scorer's shape
    qs = G0.questions_from_arm(result["arms"]["12f_qwen"])
    assert len(qs) == 2 and qs[0]["row"]["gold"]["kind"] == "count"

    # score the mock run end-to-end -> a valid verdict
    scored = G0.score_all(result, cfg)
    assert scored["verdict"]["verdict"] in (G0.KILL, G0.GREENLIGHT, G0.HUMAN)

    # checkpoint round-trip: first run writes, second resumes (skips both arms)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "cp0.ckpt")
        run_cp0(rows, extractors, arms, k, checkpoint_path=ckpt)
        assert os.path.exists(ckpt)
        saved = json.load(open(ckpt))
        assert set(saved["arms"]) == set(arms)
        again = run_cp0(rows, extractors, arms, k, checkpoint_path=ckpt)  # must skip, not recompute
        assert set(again["arms"]) == set(arms)

    print(f"cp0_run self-test: PASS (arms={sorted(arms)}, k={k}, "
          f"mock verdict={scored['verdict']['verdict']}, n_q=2/arm)")
    return True


# ─────────────────────────── GPU run (gated; orchestrator runs it) ───────────────────────────

def _run_gpu(args) -> None:
    """GPU entry: load cfg + pinned rows, build the Qwen sample-k arms, run, persist raw records, score."""
    import torch  # lazy — CPU selftest never touches torch

    cfg = G0.load_cfg(args.cfg)
    if cfg.get("status") not in (None, "DRAFT_PENDING_REVIEW_AND_FREEZE"):
        # Loud non-fatal guard: the config carries a blocking status (e.g. BLOCKED_PENDING_REDESIGN).
        print(f"[cp0] WARNING: CP-0 config status={cfg.get('status')!r} — this design may be blocked "
              f"pending redesign/adjudication. Proceeding only because --run was explicitly requested.",
              file=sys.stderr, flush=True)
    p = G0.cp0_params(cfg)
    arms = arms_from_cfg(cfg)
    base_model = G0._need(cfg, "base_model")

    if not os.path.isfile(args.pins):
        sys.exit(f"--run requires pinned trials at {args.pins} (run countledger_probe.py --pin-trials first).")
    P._ipv4()
    os.environ["LEDGER_V_DL_TIMEOUT"] = str(args.dl_timeout)
    os.environ["LEDGER_V_DL_RETRIES"] = str(args.dl_retries)
    torch.manual_seed(int(p["seed"]))  # config seed; per-sample determinism across resume not guaranteed

    pins = P.load_pins(args.pins)
    rows, _ = P.load_count_rows(path=args.ecbench, hf=args.hf)
    rows = P.rows_for_pins(rows, pins)
    if args.smoke:
        rows = rows[:args.smoke_k]
        pins = P.subset_pins(pins, [P.item_id(r) for r in rows])
        print(f"[cp0] SMOKE: {len(rows)} questions x {len(arms)} arms (branded smoke_subset)", flush=True)

    checkpoint_path = None if args.smoke else args.out + ".ckpt"
    if args.fresh and checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"[cp0] --fresh: removed {checkpoint_path}", flush=True)

    run_log: dict = {}
    import countledger_probe_gpu as G
    extractors = G.build_cp0_extractors(arms, base_model, p["k"], p["temperature"], p["top_p"], log=run_log)
    raw = run_cp0(rows, extractors, arms, p["k"], checkpoint_path=checkpoint_path,
                  cleanup_every=args.cleanup_every, progress_every=args.progress_every)

    # provenance + effective-N accounting (resume-proof on-disk cache probe, as in countledger_probe)
    import ledger_v_gpu as LG
    raw["trial_pins"] = {"trial_id_hash": pins.get("trial_id_hash"), "N": pins.get("N"),
                         "manifest_hash": pins.get("manifest_hash"), "smoke": bool(args.smoke)}
    raw["download_coverage"] = P.cache_coverage(rows, LG.VID_CACHE)
    raw["run_log"] = {
        "sections_ok": len({tuple(x) for x in run_log.get("download_ok", [])}),
        "sections_fail": len({tuple(x) for x in run_log.get("download_fail", [])}),
        "dead_videos": len(run_log.get("dead_videos", set())),
        "oom_fallback_segments": run_log.get("oom_fallback_segments", 0),
    }

    # persist RAW first (so a later scoring change can re-score without re-running the GPU job)
    raw_out = args.raw_out or (args.out + ".raw.json")
    os.makedirs(os.path.dirname(raw_out) or ".", exist_ok=True)
    with open(raw_out, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2, default=list)
    print(f"[cp0] wrote raw records -> {raw_out}", flush=True)

    # score offline (CPU, torch-free) + write the verdict
    gsi = None
    if args.greedy_silence and os.path.isfile(args.greedy_silence):
        with open(args.greedy_silence, encoding="utf-8") as f:
            gsi = set(json.load(f))
    scored = G0.score_all(raw, cfg, greedy_silence_ids=gsi)
    scored["trial_pins"] = raw["trial_pins"]
    scored["download_coverage"] = raw["download_coverage"]
    scored["run_log"] = raw["run_log"]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(scored, f, ensure_ascii=False, indent=2, default=str)
    print(f"[cp0] wrote scored results -> {args.out}  VERDICT={scored['verdict']['verdict']}", flush=True)

    if checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)  # success -> drop the checkpoint


def main():
    ap = argparse.ArgumentParser(description="CP-0 runner (CPU --selftest / GPU --run).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true", help="GPU: sample-k over the pinned trials (gated)")
    ap.add_argument("--smoke", action="store_true", help="GPU smoke: K pinned questions x both arms")
    ap.add_argument("--smoke-k", type=int, default=2, help="questions under --smoke (default 2)")
    ap.add_argument("--ecbench", help="local EC-Bench annotations .json/.jsonl")
    ap.add_argument("--hf", action="store_true", help="load EC-Bench from HF (IPv4)")
    ap.add_argument("--pins", default=P.PINS_PATH, help="pinned trials JSON")
    ap.add_argument("--cfg", default=G0.CP0_META, help="CP-0 config (loads all thresholds/params)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="scored results + verdict JSON")
    ap.add_argument("--raw-out", help="raw k-sample records JSON (default: <out>.raw.json)")
    ap.add_argument("--greedy-silence", metavar="IDS.json",
                    help="optional JSON list of question_ids the frozen greedy probe left silent")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint and restart")
    ap.add_argument("--dl-timeout", type=int, default=120, help="per-attempt yt-dlp section timeout (s)")
    ap.add_argument("--dl-retries", type=int, default=2, help="yt-dlp section download attempts")
    ap.add_argument("--cleanup-every", type=int, default=10, help="cuda empty_cache every N questions")
    ap.add_argument("--progress-every", type=int, default=25, help="heartbeat every N questions")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if args.run:
        _run_gpu(args)
        sys.exit(0)
    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()


# ─────────────────────────── GPU-RUN-CMD (orchestrator; DO NOT run here — GPU gate) ───────────────────────────
# Preconditions: pins exist (countledger_probe.py --pin-trials), CP-0 config reviewed + FROZEN (chmod 444
# + sha256) by the orchestrator, .haste_gpu.lock free (don't preempt HASTE-v3). ⚠️ Config is currently
# BLOCKED_PENDING_REDESIGN — resolve the Sol/Fable adjudication before running.
#
#   ML=/home/andbu/miniconda3/envs/ml/bin/python
#   cd /home/andbu/Documents/autoresearch/BASED
#
#   # 1) SMOKE — 2 pinned questions x both Qwen arms; verifies batched sampling + parse + offline score:
#   $ML scripts/cp0_run.py --run --smoke --smoke-k 2 --hf \
#       --pins research/countledger_probe_pins.json \
#       --out research/cp0_smoke.json
#
#   # 2) FULL — all 505 x both arms (~4-6 GPU-h; detached, checkpoint+resume, dead-skip):
#   nohup $ML scripts/cp0_run.py --run --hf \
#       --pins research/countledger_probe_pins.json \
#       --out research/cp0_results.json > research/cp0_run.log 2>&1 &
#
#   # 3) RE-SCORE ONLY (CPU; e.g. if kill thresholds change pre-freeze) — no GPU:
#   $ML scripts/cp0_gate.py --score research/cp0_results.json.raw.json --out research/cp0_results.json
#
# (Use --ecbench <path.json> instead of --hf for a local annotations file.)
