"""LEDGER-V cheap-kill harness (LV-P01) — LV_P01 oracle -> LV_P01 eater(A5) -> LV_P1b (gold-span-restricted,
run FIRST) -> LV_P1a (read-once coverage), first-kill-stops.

Judge-free: scores with ledger_v.score_answer (exact-match count/enum), no external LLM judge. Runs ONLY the
arms LV-P01 needs — NOT the A1-A8 panel (that is LV1b). The A5 thinking-VLM eater is the ONLY panel arm run
here (the eater-check on minimal infra, per the DAG). Model calls are INJECTED so the arms are CPU-testable
with mocks; the real Qwen2.5-VL-7B extractor + Qwen3-VL-8B thinking eater load lazily in main() only under
--run (GPU).

ORDER (Fable-frozen): run LV_P1b (gold-span-restricted extraction) BEFORE anything heavier — it is the
~1-day falsifier and the likely death (counting-side false-positive compounding).

Usage:
  python eval_ledger_v_kills.py --selftest                          # CPU, no model, no data
  python eval_ledger_v_kills.py --run --smoke --ecbench <path>       # GPU smoke (2 items/arm)
  python eval_ledger_v_kills.py --run --ecbench <path> --published-comparator 0.1141 \
         --out results_ledger_v_lvp01.json                          # GPU (count subset comparator)
Force IPv4 on fenhabbanis; check .haste_gpu.lock (HASTE-v3) before any GPU run.
"""
from __future__ import annotations
import argparse
import json
import os
import socket
import sys

import ecbench_data as ED
import ledger_v as L
import ledger_v_verdict as V

EXTRACT_ID = os.environ.get("LEDGER_V_EXTRACT_VLM", L.EXTRACT_VLM)   # non-LVBench engine (contam rule)
EATER_ID = os.environ.get("LEDGER_V_EATER_VLM", L.EATER_VLM)         # A5 thinking eater (fairness: shared reader)


def _ipv4():
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: (
        [x for x in _orig(h, p, *a, **k) if x[0] == socket.AF_INET] or _orig(h, p, *a, **k))


# ─────────────────────────── self-test (CPU, no model, no data) ───────────────────────────

def _synthetic_rows():
    """Two in-scope rows. Q1 Counting: answer 2 with ONE gold span holding both instances (the ~48%
    bracket-count-wrong case). Q2 Enumeration: 3 distinct items across two spans."""
    r1 = {"video_id": "vidA", "task_type": "Counting", "question_type": "A",
          "question": "How many children appear in the kitchen scene?", "answer": "2",
          "count_details": "Boy, Girl", "clips": "[0:00:10,0:00:20]"}
    r2 = {"video_id": "vidB", "task_type": "Enumeration", "question_type": "C",
          "question": "List the tools the mechanic uses.", "answer": "wrench, hammer, drill",
          "clips": ["0:01:00,0:01:30", "0:05:00,0:05:20"]}
    rows, _ = ED._parse_rows([r1, r2])
    return rows


def _selftest():
    rows = _synthetic_rows()
    assert rows[0]["gold"] == {"kind": "count", "n": 2}
    assert rows[1]["gold"]["kind"] == "enum" and len(rows[1]["gold"]["items"]) == 3
    # parser-trap: Q1 has ONE clip but count 2 -> bracket-count is WRONG (VLM required)
    assert rows[0]["bracket_count_wrong"] is True
    assert L.bracket_count(rows[0]) == 1 and rows[0]["gold"]["n"] == 2

    # ── oracle: perfect gold-span-restricted records -> Python reproduces gold (the crux, 1.0) ──
    oacc, _ = L.run_oracle(rows)
    assert oacc == 1.0, f"oracle acc {oacc} != 1.0 (crux plumbing broken)"

    # ── eater mocks (A5) ──
    def eater_strong(row):
        return row["gold"]
    def eater_weak(row):
        return {"kind": "count", "n": 0} if row["gold"]["kind"] == "count" else "nothing"
    assert L.run_eater(rows, eater_strong)[0] == 1.0
    assert L.run_eater(rows, eater_weak)[0] == 0.0

    # ── extraction (P1b): a PERFECT within-span extractor reproduces the oracle records -> all legs 1.0 ──
    def extract_perfect(row, seg):
        recs = L.oracle_records(row)
        s0 = seg[0]
        return [r for r in recs if (s0 is None or r["t"] == s0)] if row["gold"]["kind"] != "enum" \
            else [r for r in recs if _in_span(r, seg)]
    p1b = L.run_extract(rows, extract_perfect, gold_span_restricted=True)
    assert p1b["precision"] == 1.0 and p1b["question_level"] == 1.0, p1b

    # ── a PHANTOM within-span instance (false positive) -> precision<1, count shifts, question WRONG ──
    def extract_phantom(row, seg):
        recs = list(extract_perfect(row, seg))
        if row["gold"]["kind"] == "count" and recs:
            recs.append({"segment": seg, "event": "phantom#x", "t": seg[0], "span": "ghost"})
        return recs
    p1b_fp = L.run_extract([rows[0]], extract_phantom, gold_span_restricted=True)
    assert p1b_fp["precision"] < 1.0 and p1b_fp["question_level"] == 0.0, p1b_fp

    # ── P1a coverage: read-once EXHAUSTIVE sweep covers the whole video (no gap) + localizes gold spans ──
    rows[1]["duration_sec"] = 400.0
    p1a = L.run_extract([rows[1]], extract_perfect, seg_len_sec=30.0, gold_span_restricted=False)
    assert p1a["mode"] == "p1a" and p1a["coverage_localization_ok_frac"] == 1.0, p1a
    segs = L.read_once_segments(400.0, 30.0)
    assert L.coverage_complete(segs, 400.0), "read-once sweep must exhaustively cover [0,duration]"

    # ── end-to-end verdict: strong-eater KILLs at LV_P01_eater; walled-eater + perfect legs SURVIVE ──
    res_kill = {"oracle_acc": oacc, "published_comparator": 0.1141,
                "eater_acc": L.run_eater(rows, eater_strong)[0], **_legs(p1b, p1b)}
    assert V.ledger_v_verdict(res_kill)["terminal"]["action"] == V.A_EATER_KILL
    res_surv = {"oracle_acc": oacc, "published_comparator": 0.1141,
                "eater_acc": L.run_eater(rows, eater_weak)[0], **_legs(p1b, p1a)}
    assert V.ledger_v_verdict(res_surv)["terminal"]["gate"] == "SURVIVED_TO_LV1b"

    # ── sparse-event stratum flag (Fable ledger-vs-A8 battleground) ──
    assert rows[0]["is_sparse"] is True                     # count 2 <= 2
    assert rows[1]["is_sparse"] is False                    # 3 items > 2
    print("eval_ledger_v_kills self-test: PASS "
          f"(oracle={oacc:.2f}, P1b p/q={p1b['precision']:.2f}/{p1b['question_level']:.2f}, "
          f"P1a recall/cov={p1a['recall']:.2f}/{p1a['coverage_localization_ok_frac']:.2f})")
    return True


def _in_span(rec, seg):
    if seg[0] is None:
        return True
    return rec.get("t") is not None and seg[0] - 1e-6 <= rec["t"] <= seg[1] + 1e-6


def _legs(p1b, p1a):
    """Map the two extraction summaries onto the verdict's P1 leg inputs."""
    return {"p1b_precision": p1b["precision"], "question_level": p1b["question_level"],
            "p1a_recall": p1a["recall"]}


# ─────────────────────────── main ───────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true", help="GPU: load the real VLMs and run the arms")
    ap.add_argument("--smoke", action="store_true", help="cap to 2 items/arm (GPU smoke)")
    ap.add_argument("--ecbench", help="path to EC-Bench annotations .json/.jsonl (or use --hf)")
    ap.add_argument("--hf", action="store_true", help="load from HF vai-org/EC-Bench")
    ap.add_argument("--task-type", choices=["Counting", "Enumeration"], default=None,
                    help="run ONE subset (each has its own published comparator: count 0.1141 / enum 0.1949)")
    ap.add_argument("--sparse-only", action="store_true", help="restrict to the sparse-event stratum (<=2/video)")
    ap.add_argument("--arms", nargs="+", default=["oracle", "eater", "p1b", "p1a"])
    ap.add_argument("--seg-len", type=float, default=30.0, help="read-once segment length (sec) for P1a")
    ap.add_argument("--published-comparator", type=float, default=None,
                    help="Qwen3-VL-8B on the matching subset (count=0.1141, enum=0.1949) for LV_P01 headroom")
    ap.add_argument("--out", default="results_ledger_v_lvp01.json")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if not args.run:
        print("nothing to do: pass --selftest (CPU) or --run (GPU). See GPU-RUN-CMD in agent_logs/LV1a.md.")
        sys.exit(2)

    if not (args.ecbench or args.hf):
        sys.exit("--run requires --ecbench <path> or --hf (EC-Bench annotations).")
    _ipv4()
    tts = [args.task_type] if args.task_type else list(ED.TASK_TYPES)
    if args.hf:
        rows, stats = ED.load_ecbench_hf()
        rows = [r for r in rows if r["task_type"] in tts]
        if args.sparse_only:
            rows = [r for r in rows if r["is_sparse"]]
    else:
        rows, stats = ED.load_ecbench(args.ecbench, task_types=tts, sparse_only=args.sparse_only)
    print(f"[load] EC-Bench in-scope N={stats['n_in_scope']} (sparse {stats['n_sparse']}) | "
          f"skiplist rows {stats['n_skiplist_rows']} vids {stats['skiplist_videos']}", flush=True)
    if args.smoke:
        rows = rows[:2]

    segment_extractor, vlm_thinking = L.build_real_arms(EXTRACT_ID, EATER_ID)  # raises until LV-P01 wires it
    result = {"extract_vlm": EXTRACT_ID, "eater_vlm": EATER_ID,
              "meta": "research/ledger_v_frozen_meta.json", "n_in_scope": stats["n_in_scope"],
              "n_sparse": stats["n_sparse"]}

    if "oracle" in args.arms:
        result["oracle_acc"], _ = L.run_oracle(rows)
    if "eater" in args.arms:
        result["eater_acc"], _ = L.run_eater(rows, vlm_thinking)
    if "p1b" in args.arms:      # RUN FIRST (Fable): gold-span-restricted within-span recognition
        s = L.run_extract(rows, segment_extractor, gold_span_restricted=True)
        result["p1b_precision"], result["question_level"] = s["precision"], s["question_level"]
        result["p1b"] = s
    if "p1a" in args.arms:      # read-once coverage recall (only after P1b clears)
        s = L.run_extract(rows, segment_extractor, seg_len_sec=args.seg_len, gold_span_restricted=False)
        result["p1a_recall"] = s["recall"]
        result["p1a"] = s

    if args.published_comparator is not None:
        result["published_comparator"] = args.published_comparator
        if {"oracle_acc", "eater_acc", "p1b_precision", "question_level", "p1a_recall"} <= set(result):
            result["verdict"] = V.ledger_v_verdict(result)

    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=list)
    print(f"[ledger-v] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
