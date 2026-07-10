#!/usr/bin/env python
"""CP-0 v2 runner — correct-input + paired WRONG-INPUT null + wrong-query spot-check, scored offline.

The GPU half of CP-0 v2 (Fable BLESS-WITH-CHANGES). Reuses the resilient MM-D1-PROBE harness
(`countledger_probe`): per-question checkpoint+resume, `_cuda_cleanup` every N, per-video dead-skip via a
shared `log`, IPv4, fail-fast section downloads. Runs three passes with the SAME loaded Qwen model:
  1. CORRECT: sample-k on each pinned question's own gold spans (both arms).
  2. NULL (C2): sample-k on each null-eligible question's ASSIGNED wrong-input spans — a different,
     label-disjoint, duration+density-matched video span, SAME query, scored vs the ORIGINAL gold N
     (both arms). The assignment is read from the FROZEN config c6_null_assignment (built by cp0_null.py).
  3. WRONG-QUERY spot-check (C3, report-only): 48fa only, n=60 stratified, the correct clip queried with a
     label-excluded distant event; a contradiction (wrong-query recall ~ correct recall) -> HUMAN
     null-anomaly.
Persists correct+null per-question records, then scores with the torch-free `cp0_gate` (v2 predicate).

Config-driven (arms, base model, k, temp, top_p, seed, null params) — nothing hardcoded. CPU `--selftest`
uses a mock sample-k extractor (no torch). GPU `--run` is orchestrator-gated (see GPU-RUN-CMD footer);
this module builds + CPU-tests only and STOPS at the GPU gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

import cp0_gate as G0
import countledger_probe as P
import ledger_v as L  # torch-free: COUNT_INSTANCE_LABEL for the mock

ROOT = P.ROOT
DEFAULT_OUT = os.path.join(ROOT, "research", "cp0_v2_results.json")
SPOTCHECK_ARM = "48fa_qwen"


def _yt_url(youtube_id: str) -> str:
    return f"https://www.youtube.com/watch?v={youtube_id}"


def _slim(rec: dict) -> dict:
    return {"t": rec.get("t"), "event": rec.get("event"), "span": rec.get("span", "")}


def _norm_k(klists, k: int) -> List[list]:
    klists = list(klists or [])
    if len(klists) < k:
        klists += [[] for _ in range(k - len(klists))]
    return klists[:k]


def _correct_spans(row: dict) -> List[Tuple]:
    return [s for s in (row.get("spans") or []) if s[0] is not None] or [(None, None)]


def _duration_sec(row: dict) -> float:
    return float(sum((e - s) for (s, e) in (row.get("spans") or []) if s is not None))


def _persist_segments(seg_lists, k: int) -> List[List[List[dict]]]:
    """[per-segment k-record-lists] -> slimmed, exactly-k-wide."""
    return [[[_slim(r) for r in (lst or [])] for lst in _norm_k(seg, k)] for seg in seg_lists]


# ─────────────────────────── the three passes (per-question checkpointed) ───────────────────────────

def _run_correct(rows, arm_id, ext, k, ckpt, ckpt_path, cleanup_every, progress_every):
    done = ckpt["correct"].setdefault(arm_id, {})
    n = len(rows)
    for i, row in enumerate(rows):
        qid = P.item_id(row)
        if qid in done:
            continue
        segs = [ext(row, seg) for seg in _correct_spans(row)]
        done[qid] = _persist_segments(segs, k)
        if cleanup_every and (i + 1) % cleanup_every == 0:
            P._cuda_cleanup()
        if progress_every and (i + 1) % progress_every == 0:
            P._save_checkpoint(ckpt_path, ckpt)
            print(f"[cp0] {arm_id} correct: {i + 1}/{n}", flush=True)
    P._save_checkpoint(ckpt_path, ckpt)


def _run_null(rows_by_qid, assignment, arm_id, ext, k, ckpt, ckpt_path, cleanup_every, progress_every):
    done = ckpt["null"].setdefault(arm_id, {})
    elig = [q for q, a in assignment.items() if a.get("null_eligible") and str(q) in rows_by_qid]
    n = len(elig)
    for i, qid in enumerate(elig):
        if qid in done:
            continue
        row = rows_by_qid[qid]
        nsegs = []
        for span_null in assignment[qid]["per_span_null"]:
            # per span: same query on the assigned wrong-input video/span, scored vs the ORIGINAL gold
            null_row = {"video_url": _yt_url(span_null["null_youtube_id"]),
                        "question": row.get("question", ""), "gold": row["gold"]}
            a, b = span_null["null_span"]
            nsegs.append(ext(null_row, (float(a), float(b))))
        done[qid] = _persist_segments(nsegs, k)
        if cleanup_every and (i + 1) % cleanup_every == 0:
            P._cuda_cleanup()
        if progress_every and (i + 1) % progress_every == 0:
            P._save_checkpoint(ckpt_path, ckpt)
            print(f"[cp0] {arm_id} null: {i + 1}/{n}", flush=True)
    P._save_checkpoint(ckpt_path, ckpt)


def _run_spotcheck(rows_by_qid, spotcheck_queries, ext, k, ckpt, ckpt_path, cleanup_every, progress_every):
    """48fa only: run the CORRECT clip with a swapped, label-excluded distant query (report-only)."""
    done = ckpt["spotcheck"]
    ids = [q for q in spotcheck_queries if str(q) in rows_by_qid]
    n = len(ids)
    for i, qid in enumerate(ids):
        if qid in done:
            continue
        row = rows_by_qid[qid]
        swap_row = {"video_url": row.get("video_url"), "question": spotcheck_queries[qid], "gold": row["gold"]}
        segs = [ext(swap_row, seg) for seg in _correct_spans(row)]
        done[qid] = {"swapped_query": spotcheck_queries[qid], "gold_n": row["gold"]["n"],
                     "segments": _persist_segments(segs, k)}
        if cleanup_every and (i + 1) % cleanup_every == 0:
            P._cuda_cleanup()
        if progress_every and (i + 1) % progress_every == 0:
            P._save_checkpoint(ckpt_path, ckpt)
            print(f"[cp0] spotcheck: {i + 1}/{n}", flush=True)
    P._save_checkpoint(ckpt_path, ckpt)


def _assemble(rows, arms, k, ckpt) -> dict:
    arms_out = {}
    for arm_id in arms:
        corr = ckpt["correct"].get(arm_id, {})
        nul = ckpt["null"].get(arm_id, {})
        qs = []
        for row in rows:
            qid = P.item_id(row)
            qs.append({"question_id": qid, "youtube_id": row.get("youtube_id"),
                       "gold_n": row["gold"]["n"], "duration_sec": _duration_sec(row),
                       "segments": corr.get(qid, []), "null_segments": nul.get(qid)})
        arms_out[arm_id] = {"arm_id": arm_id, "k": k, "n_questions": len(qs), "questions": qs}
    return {"arms": arms_out, "spotcheck": ckpt.get("spotcheck", {})}


def run_cp0(rows, assignment, extractors, arms, k, checkpoint_path=None, cleanup_every=0,
            progress_every=0, spotcheck_queries=None) -> dict:
    """Run correct+null (both arms) + the 48fa wrong-query spot-check, with per-question checkpoint+resume."""
    ckpt = P._load_checkpoint(checkpoint_path) or {}
    for key in ("correct", "null", "spotcheck"):
        ckpt.setdefault(key, {})
    rows_by_qid = {P.item_id(r): r for r in rows}
    for arm_id in arms:
        ext = extractors[arm_id]
        _run_correct(rows, arm_id, ext, k, ckpt, checkpoint_path, cleanup_every, progress_every)
        _run_null(rows_by_qid, assignment, arm_id, ext, k, ckpt, checkpoint_path, cleanup_every, progress_every)
        print(f"[cp0] arm {arm_id} DONE (correct {len(ckpt['correct'].get(arm_id, {}))} / "
              f"null {len(ckpt['null'].get(arm_id, {}))})", flush=True)
    if spotcheck_queries and SPOTCHECK_ARM in extractors:
        _run_spotcheck(rows_by_qid, spotcheck_queries, extractors[SPOTCHECK_ARM], k, ckpt,
                       checkpoint_path, cleanup_every, progress_every)
    return _assemble(rows, arms, k, ckpt)


# ─────────────────────────── spot-check contradiction (report-only heuristic) ───────────────────────────

def spotcheck_contradicts(raw: dict, cfg: dict) -> bool:
    """report-only C3: contradiction if the swapped-query union recall (m=1) over the spot-check set is
    NOT clearly below the correct 48fa union recall on the same questions (>= correct - 0.10). The 0.10 is
    NOT a config key (the spot-check has no gate role beyond routing to HUMAN null-anomaly) — flagged.
    Returns False if no spot-check present."""
    spot = raw.get("spotcheck") or {}
    if not spot:
        return False
    p = G0.cp0_params(cfg)
    tau, kk = p["tau_seconds"], p["k"]
    corr_arm = (raw.get("arms") or {}).get(SPOTCHECK_ARM, {})
    corr_by_qid = {q["question_id"]: q for q in corr_arm.get("questions", [])}
    swap_pairs, corr_pairs = [], []
    for qid, s in spot.items():
        g = int(s["gold_n"])
        e_swap = sum(len(G0.cluster_segment(seg, tau, k_use=kk)) for seg in s["segments"])
        swap_pairs.append((e_swap, g))
        cq = corr_by_qid.get(qid)
        if cq and cq.get("segments"):
            e_corr = sum(len(G0.cluster_segment(seg, tau, k_use=kk)) for seg in cq["segments"])
            corr_pairs.append((e_corr, g))
    if not swap_pairs or not corr_pairs:
        return False
    return G0._pool(swap_pairs)["recall"] >= G0._pool(corr_pairs)["recall"] - 0.10


# ─────────────────────────── spot-check selection + swapped queries (deterministic) ───────────────────────────

def select_spotcheck(rows, n, all_qtext_by_qid, assignment) -> Dict[str, str]:
    """Deterministic stratified pick of n questions (sorted by gold_n, duration, qid; even stride) with a
    swapped query = the question text of the first null-assigned (label-excluded, distant) question."""
    ordered = sorted(rows, key=lambda r: (r["gold"]["n"], _duration_sec(r), str(P.item_id(r))))
    if not ordered:
        return {}
    stride = max(1, len(ordered) // max(1, n))
    out = {}
    for r in ordered[::stride][:n]:
        qid = P.item_id(r)
        a = assignment.get(qid)
        if not a or not a.get("per_span_null"):
            continue
        null_qid = next((ps["null_qid"] for ps in a["per_span_null"] if ps), None)
        swap = all_qtext_by_qid.get(str(null_qid))
        if swap:
            out[qid] = swap
    return out


# ─────────────────────────── mock sample-k extractor (CPU self-test; no torch) ───────────────────────────

def _mock_sampling_extractor(k: int, recall_frac: float = 1.0) -> Callable:
    """k record-lists per segment; emits ~recall_frac*gold_n temporally-spread count records (content-
    agnostic — used for both correct and null in the mock, which is exactly the pump a real null catches)."""
    def ext(row, seg):
        a = seg[0]
        base = 0.0 if a is None else float(a)
        gold_n = int(row["gold"]["n"])
        m = max(0, int(round(recall_frac * gold_n)))
        return [[{"segment": seg, "event": L.COUNT_INSTANCE_LABEL, "t": base + 5.0 * idx,
                  "span": f"mock{j}.{idx}"} for idx in range(m)] for j in range(k)]
    return ext


def _selftest() -> bool:
    cfg = G0.load_cfg()
    vpk = G0.verify_prose_keys(cfg)
    assert vpk["ok"], f"prose<->keys mismatch: {vpk['mismatches']}"
    p = G0.cp0_params(cfg)
    k = p["k"]
    arms = list(G0._need(cfg, "arms_run_both_kill_on_max"))
    assert set(arms) == {"12f_qwen", "48fa_qwen"}

    rows, _ = P.load_count_rows(fixture=True)
    rows = [r for r in rows if r["video_available"]]  # 2 rows
    assert len(rows) == 2
    ids = [P.item_id(r) for r in rows]
    # synthetic C6 assignment: each row null-eligible, 1 null span on the OTHER row's video
    assignment = {}
    for i, r in enumerate(rows):
        other = rows[1 - i]
        span = _correct_spans(r)[0]
        assignment[P.item_id(r)] = {
            "youtube_id": r.get("youtube_id"), "null_eligible": True,
            "per_span_null": [{"null_qid": P.item_id(other), "null_youtube_id": other.get("youtube_id"),
                               "null_span": [float(span[0]), float(span[1])]}]}
    extractors = {a: _mock_sampling_extractor(k) for a in arms}
    spot_queries = {ids[0]: "how many airplanes land"}

    result = run_cp0(rows, assignment, extractors, arms, k, spotcheck_queries=spot_queries)
    assert set(result["arms"]) == set(arms)
    for a in arms:
        arm = result["arms"][a]
        assert arm["n_questions"] == 2
        for q in arm["questions"]:
            assert q["null_segments"] is not None and len(q["null_segments"][0]) == k
            assert q["segments"] and len(q["segments"][0]) == k
            for lst in q["segments"][0]:
                for rec in lst:
                    assert set(rec) == {"t", "event", "span"}
    assert result["spotcheck"] and ids[0] in result["spotcheck"]

    # scores end-to-end (small B); content-agnostic mock -> swapped-query recall == correct -> contradiction
    contra = spotcheck_contradicts(result, cfg)
    assert contra is True
    scored = G0.score_all(result, cfg, spotcheck_contradicts=contra, B_boot=80)
    assert scored["verdict"]["verdict"] in (G0.KILL, G0.GREENLIGHT, G0.HUMAN)

    # checkpoint resume: rerun with a checkpoint file, second call recomputes nothing
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "cp0.ckpt")
        run_cp0(rows, assignment, extractors, arms, k, checkpoint_path=ck, spotcheck_queries=spot_queries)
        assert os.path.exists(ck)
        saved = json.load(open(ck))
        assert set(saved["correct"]) == set(arms) and set(saved["null"]) == set(arms)
        again = run_cp0(rows, assignment, extractors, arms, k, checkpoint_path=ck,
                        spotcheck_queries=spot_queries)
        assert set(again["arms"]) == set(arms)

    print(f"cp0_run v2 self-test: PASS (arms={sorted(arms)}, k={k}, correct+null+spotcheck passes, "
          f"resume ok, mock verdict={scored['verdict']['verdict']} reason={scored['verdict'].get('reason_code')})")
    return True


# ─────────────────────────── GPU run (gated; orchestrator runs it) ───────────────────────────

def _run_gpu(args) -> None:
    import torch  # lazy
    cfg = G0.load_cfg(args.cfg)
    vpk = G0.verify_prose_keys(cfg)
    if not vpk["ok"]:
        sys.exit(f"STOP: prose<->keys mismatch {vpk['mismatches']} — reconcile the config before running.")
    if "c6_null_assignment" not in cfg:
        sys.exit("STOP: config has no c6_null_assignment — run `cp0_null.py --build --write` first.")
    p = G0.cp0_params(cfg)
    arms = dict(G0._need(cfg, "arms_run_both_kill_on_max"))
    base_model = G0._need(cfg, "base_model")

    P._ipv4()
    os.environ["LEDGER_V_DL_TIMEOUT"] = str(args.dl_timeout)
    os.environ["LEDGER_V_DL_RETRIES"] = str(args.dl_retries)
    torch.manual_seed(int(p["seed"]))

    import cp0_null as NULLMOD
    # item 8: the big table lives in a companion file; load it with a fail-closed sha256 verify vs the config
    assignment = NULLMOD.load_and_verify_companion(cfg, base_dir=os.path.dirname(os.path.abspath(args.cfg)))
    rows_by_qid, all_rows, pinned_qids = NULLMOD.load_pinned_rows()
    rows = [rows_by_qid[q] for q in pinned_qids if q in rows_by_qid]
    if args.smoke:
        rows = rows[:args.smoke_k]
        keep = {P.item_id(r) for r in rows}
        assignment = {q: a for q, a in assignment.items() if q in keep}
        print(f"[cp0] SMOKE: {len(rows)} questions x {len(arms)} arms + null + spotcheck", flush=True)

    all_qtext = {NULLMOD.ED_item_id(r): r.get("question", "") for r in all_rows}
    spot_queries = select_spotcheck(rows, p["wrongq_spotcheck_n"], all_qtext, assignment)

    checkpoint_path = None if args.smoke else args.out + ".ckpt"
    if args.fresh and checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"[cp0] --fresh: removed {checkpoint_path}", flush=True)

    run_log: dict = {}
    import countledger_probe_gpu as G
    extractors = G.build_cp0_extractors(arms, base_model, p["k"], p["temperature"], p["top_p"], log=run_log)
    raw = run_cp0(rows, assignment, extractors, arms, p["k"], checkpoint_path=checkpoint_path,
                  cleanup_every=args.cleanup_every, progress_every=args.progress_every,
                  spotcheck_queries=spot_queries)

    import ledger_v_gpu as LG
    raw["trial_pins"] = {"trial_id_hash": cfg["trial_set"].get("trial_id_hash"),
                         "N": cfg["trial_set"].get("N"), "smoke": bool(args.smoke)}
    raw["download_coverage"] = P.cache_coverage(rows, LG.VID_CACHE)
    raw["run_log"] = {
        "sections_ok": len({tuple(x) for x in run_log.get("download_ok", [])}),
        "sections_fail": len({tuple(x) for x in run_log.get("download_fail", [])}),
        "dead_videos": len(run_log.get("dead_videos", set())),
        "oom_fallback_segments": run_log.get("oom_fallback_segments", 0),
    }
    raw_out = args.raw_out or (args.out + ".raw.json")
    os.makedirs(os.path.dirname(raw_out) or ".", exist_ok=True)
    with open(raw_out, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2, default=list)
    print(f"[cp0] wrote raw records -> {raw_out}", flush=True)

    contra = spotcheck_contradicts(raw, cfg)
    scored = G0.score_all(raw, cfg, spotcheck_contradicts=contra)
    scored["spotcheck_contradicts"] = contra
    scored["trial_pins"] = raw["trial_pins"]
    scored["download_coverage"] = raw["download_coverage"]
    scored["run_log"] = raw["run_log"]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(scored, f, ensure_ascii=False, indent=2, default=str)
    print(f"[cp0] wrote scored results -> {args.out}  VERDICT={scored['verdict']['verdict']} "
          f"reason={scored['verdict'].get('reason_code')}", flush=True)
    if checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)


def main():
    ap = argparse.ArgumentParser(description="CP-0 v2 runner (CPU --selftest / GPU --run).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true", help="GPU: correct + null + spotcheck over the pinned set")
    ap.add_argument("--smoke", action="store_true", help="GPU smoke: K pinned questions")
    ap.add_argument("--smoke-k", type=int, default=2)
    ap.add_argument("--pins", default=P.PINS_PATH)
    ap.add_argument("--cfg", default=G0.CP0_META)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--raw-out")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dl-timeout", type=int, default=120)
    ap.add_argument("--dl-retries", type=int, default=2)
    ap.add_argument("--cleanup-every", type=int, default=10)
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if args.run:
        _run_gpu(args)
        sys.exit(0)
    ap.print_help(); sys.exit(2)


if __name__ == "__main__":
    main()


# ─────────────────────────── GPU-RUN-CMD (orchestrator; DO NOT run here — GPU gate) ───────────────────────────
# ~9-12.5 GPU-h: correct k=8 both arms (~4-6) + null both arms (~4-6) + 48fa wrong-query spotcheck (~0.3).
# Preconditions: prose<->keys verified (cp0_gate.py --verify-keys), c6_null_assignment present (cp0_null.py
# --build --write) + config chmod-444 frozen + sha256 by the orchestrator, .haste_gpu.lock free (no
# HASTE-v3 preemption). All null spans sit on the same 93 cached videos -> zero new downloads (C6).
#
#   ML=/home/andbu/miniconda3/envs/ml/bin/python; cd /home/andbu/Documents/autoresearch/BASED
#
#   # 0) prove the config is runnable (CPU):
#   $ML scripts/cp0_gate.py --verify-keys
#
#   # 1) SMOKE — 2 pinned questions, both arms, + null + spotcheck (verifies batched sampling + null fetch):
#   HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $ML scripts/cp0_run.py --run --smoke --smoke-k 2 \
#       --out research/cp0_v2_smoke.json
#
#   # 2) FULL — 505 x both arms + null + spotcheck (~9-12.5 GPU-h; detached, checkpoint+resume, dead-skip):
#   HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 nohup $ML scripts/cp0_run.py --run \
#       --out research/cp0_v2_results.json > research/cp0_v2_run.log 2>&1 &
#
#   # 3) RE-SCORE ONLY (CPU; e.g. if a threshold changes pre-freeze) — no GPU:
#   $ML scripts/cp0_gate.py --score research/cp0_v2_results.json.raw.json --out research/cp0_v2_results.json
