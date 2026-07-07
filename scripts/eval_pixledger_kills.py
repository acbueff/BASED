"""PIXLEDGER cheap-kill harness (P-P01) — P0 oracle -> P0b EATER -> P1 SCC-gate, first-kill-stops.

Judge-free: scores with pixledger_core.numeric_match (numeric tolerance + normalized-string fallback), no
external LLM judge. Runs ONLY the three arms P-P01 needs — NOT the 6-arm panel, NOT the parser-only trap arm
(those are P1b). Charts/figures are EXCLUDED on load (pixledger_data scope).

Arms:
  oracle  — gold-region records -> Python cross-page aggregation -> answer (pure CPU, no model). UPPER BOUND.
  eater   — thinking-VLM-on-full (frozen config, no under-prompting): whole page-concatenated doc + question
            -> answer. P0b: within 5 pts of the oracle => KILL.
  verify  — the dual-channel (OCR literal x VLM binding) record GATE over the read-once page sweep: emits
            accepted typed records, then summarize_p1 -> precision/recall/yield/question-level + the
            error-correlation instrument. This is the modal death (SCC 0.78 wall under execution).

Model calls are INJECTED (channel/reader callables) so the arms are CPU-testable with mocks; the real 7-8B
VLM + OCR engine are loaded lazily in main() only under --run (GPU). PANEL FAIRNESS (frozen): the eater arm
AND every P1b panel arm share the SAME OCR engine and the SAME <=8-9B reader — enforced here by READER_ID/
OCR_ID being single knobs the whole program reads.

Usage:
  python eval_pixledger_kills.py --selftest                       # CPU, no model, no data
  python eval_pixledger_kills.py --run --smoke --longdocurl <p>   # GPU smoke (2 items/arm)
  python eval_pixledger_kills.py --run --longdocurl <p> --out results_pixledger_pp01.json
Force IPv4; hold the machine-global .haste_gpu.lock externally (check HASTE-v3 isn't holding it).
"""
from __future__ import annotations
import argparse
import json
import os
import socket
import sys
from statistics import mean

import pixledger_core as P
import pixledger_data as D
import pixledger_min_verdict as V

READER_ID = os.environ.get("PIXLEDGER_READER", "Qwen/Qwen2.5-VL-7B-Instruct")  # non-annotator VLM (contam rule)
OCR_ID = os.environ.get("PIXLEDGER_OCR", "PaddleOCR")                            # shared OCR engine (fairness rule)


def _ipv4():
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: (
        [x for x in _orig(h, p, *a, **k) if x[0] == socket.AF_INET] or _orig(h, p, *a, **k))


# ─────────────────────────── arm: P0 oracle (pure Python) ───────────────────────────

def run_oracle(rows, rel_tol=1e-2):
    """gold-region records -> Python aggregation -> answer, scored vs gold. No model. Returns
    (accuracy, per_item). Items with an undecidable op / no gold record score 0 (reported, not dropped)."""
    per = []
    for r in rows:
        pred, op = P.oracle_answer(r)
        ok = (pred is not None) and P.numeric_match(pred, r.get("answer"), rel_tol)
        per.append({"id": r.get("question", "")[:40], "op": op, "pred": pred,
                    "gold": r.get("answer"), "correct": bool(ok)})
    acc = mean(1.0 if p["correct"] else 0.0 for p in per) if per else 0.0
    return acc, per


# ─────────────────────────── arm: P0b EATER (thinking-VLM-on-full) ───────────────────────────

def run_eater(rows, vlm_full, rel_tol=1e-2):
    """thinking-VLM-on-full: vlm_full(row) -> answer string. Scored vs gold. `vlm_full` is injected
    (real model in main(); a mock in tests). Returns (accuracy, per_item)."""
    per = []
    for r in rows:
        ans = vlm_full(r)
        ok = P.numeric_match(ans, r.get("answer"), rel_tol)
        per.append({"id": r.get("question", "")[:40], "pred": ans, "gold": r.get("answer"),
                    "correct": bool(ok)})
    acc = mean(1.0 if p["correct"] else 0.0 for p in per) if per else 0.0
    return acc, per


# ─────────────────────────── arm: P1 dual-channel verify ───────────────────────────

def default_regions_of(row):
    """The read-once page-sweep candidate regions. In the real run the coverage guarantee visits every
    in-scope page and proposes candidate table cells; here we default to the gold regions (recall-fair) and
    the harness/tests may inject DECOY regions (region_text w/o a gold value) so precision is measured too.
    Each region: {"page","bbox","region_text","source"} (+ optional "_gold" for the gold value under it)."""
    regs = []
    for g in (row.get("gold_records") or []):
        regs.append({"page": g.get("page"), "bbox": g.get("bbox"), "source": g.get("source", "Table"),
                     "region_text": g.get("span", ""), "_gold": g})
    regs.extend(row.get("_decoy_regions", []))
    return regs


def run_verify(rows, ocr_channel, vlm_channel, regions_of=default_regions_of, rel_tol=1e-2):
    """The dual-channel record GATE over the page sweep. For each candidate region the OCR channel and the
    VLM channel INDEPENDENTLY emit a record; dual_channel_accept gates it (channels must agree AND the OCR
    span must be grounded in the region). Accepted records aggregate to the P1 legs.

    `ocr_channel(row, region) -> {"value","span"}`; `vlm_channel(row, region) -> {"key","value","page",...}`.
    Returns the summarize_p1 dict augmented with the raw per-question accepted-record lists (for audit)."""
    per_question = []
    for r in rows:
        accepted, attempted = [], 0
        for reg in regions_of(r):
            attempted += 1
            ocr = ocr_channel(r, reg)
            vlm = vlm_channel(r, reg)
            if P.dual_channel_accept(ocr, vlm, region_text=reg.get("region_text"), rel_tol=rel_tol):
                accepted.append(P.build_record(ocr, vlm))
        per_question.append({"accepted": accepted, "row": r, "attempted": attempted})
    summary = P.summarize_p1(per_question, rel_tol=rel_tol)
    summary["_per_question_counts"] = [{"k": len(pq["row"].get("gold_records") or []),
                                        "accepted": len(pq["accepted"]),
                                        "attempted": pq["attempted"]} for pq in per_question]
    return summary


# ─────────────────────────── real model channels (GPU only; lazily built) ───────────────────────────

def build_real_arms(reader_id=READER_ID):
    """Construct the real thinking-VLM-full reader + the OCR/VLM channels. GPU only (transformers+torch+an
    OCR engine); imported lazily so the CPU self-test never touches torch. Returns (vlm_full, ocr_channel,
    vlm_channel). NOTE: the concrete VLM/OCR prompt plumbing is finalized against the loaded model at P-P01
    run time — this is the injection point, kept thin on purpose (P1a builds the harness, P-P01 wires the
    model). Charts are already excluded on load, so the OCR literal channel always has a table cell to match."""
    _ipv4()
    import torch  # noqa: F401
    from transformers import AutoProcessor, AutoModelForVision2Seq  # noqa: F401
    raise NotImplementedError(
        "build_real_arms: wire the loaded VLM/OCR here at P-P01 (see GPU-RUN-CMD in agent_logs/P1a.md). "
        "vlm_full(row)->answer str; ocr_channel(row,region)->{'value','span'}; "
        "vlm_channel(row,region)->{'key','value','page','bbox','source'}. Keep READER_ID/OCR_ID shared "
        "with every P1b panel arm (fairness rule).")


# ─────────────────────────── self-test (CPU, no model, no data) ───────────────────────────

def _synthetic_rows():
    """Two in-scope cross-page numeric rows with gold regions on different pages. Q1: SUM (total) over two
    table cells on pages 3 and 7; Q2: DIFF (how much more) over two cells."""
    r1 = {"question": "What is the total revenue across the two divisions?", "answer": "300",
          "answer_format": "Integer", "task_tag": "Reasoning", "evidence_sources": ["Table"],
          "evidence_pages": [3, 7], "start_end_idx": [3, 7],
          "detailed_evidences": ["Division A revenue <box>(100,100,300,140)</box> 120",
                                  "Division B revenue <box>(100,100,300,140)</box> 180"]}
    r2 = {"question": "How much more did Q4 sales exceed Q1 sales?", "answer": "40",
          "answer_format": "Integer", "task_tag": "Reasoning", "evidence_sources": ["Table"],
          "evidence_pages": [2, 9], "start_end_idx": [2, 9],
          "detailed_evidences": ["Q1 sales <box>(50,50,200,90)</box> 60",
                                  "Q4 sales <box>(50,50,200,90)</box> 100"]}
    rows = []
    for r in (r1, r2):
        r["sources"] = D._sources_list(r["evidence_sources"])
        r["pages"] = D._pages_list(r["evidence_pages"])
        r["op"] = P.derive_op(r)
        r["gold_records"] = D._num_records_from_detailed(r["detailed_evidences"], r["pages"])
        r["is_in_scope"] = True
        rows.append(r)
    return rows


def _selftest():
    rows = _synthetic_rows()
    assert rows[0]["op"] == "SUM", rows[0]["op"]
    assert rows[1]["op"] == "DIFF", rows[1]["op"]
    assert all(len(r["gold_records"]) == 2 for r in rows), [len(r["gold_records"]) for r in rows]

    # ── oracle: perfect gold records -> Python reproduces the gold answer (the crux, ~1.0) ──
    oacc, _ = run_oracle(rows)
    assert oacc == 1.0, f"oracle acc {oacc} != 1.0 (crux plumbing broken)"

    # ── eater mocks ──
    def eater_strong(row):   # recovers the answer -> would KILL at P0b
        return str(row["answer"])
    def eater_weak(row):     # recall-walled full-context reader -> wrong
        return "0"
    assert run_eater(rows, eater_strong)[0] == 1.0
    assert run_eater(rows, eater_weak)[0] == 0.0

    # ── dual-channel verify: a PERFECT method (channels agree, spans grounded) -> all four legs = 1.0 ──
    def ocr_perfect(row, reg):
        g = reg.get("_gold") or {}
        return {"value": g.get("value"), "span": reg.get("region_text", "")}
    def vlm_perfect(row, reg):
        g = reg.get("_gold") or {}
        return {"key": g.get("key"), "value": g.get("value"), "page": g.get("page"),
                "bbox": g.get("bbox"), "source": "Table"}
    s = run_verify(rows, ocr_perfect, vlm_perfect)
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["yield"] == 1.0 and s["question_level"] == 1.0, s

    # ── channels DISAGREE on one region -> that record is REJECTED -> recall drops, question fails ──
    first_gold = rows[0]["gold_records"][0]          # default_regions_of carries this object as reg["_gold"]
    def vlm_disagree(row, reg):
        v = vlm_perfect(row, reg)
        if reg.get("_gold") is first_gold:           # corrupt the first region's VLM value
            v = {**v, "value": (v["value"] or 0) + 999}
        return v
    s2 = run_verify([rows[0]], ocr_perfect, vlm_disagree)
    assert s2["recall"] < 1.0 and s2["question_level"] == 0.0, s2   # abstention => question WRONG

    # ── a DECOY region the OCR misreads but both channels agree on (a false accept) -> precision < 1 ──
    row_fp = dict(rows[0])
    row_fp["_decoy_regions"] = [{"page": 99, "bbox": None, "source": "Table",
                                 "region_text": "spurious footer 4242", "_gold": None}]
    def ocr_fp(row, reg):
        if reg.get("_gold") is None:
            return {"value": 4242, "span": "spurious footer 4242"}   # grounded but WRONG record
        return ocr_perfect(row, reg)
    def vlm_fp(row, reg):
        if reg.get("_gold") is None:
            return {"key": "footer", "value": 4242, "page": 99, "bbox": None, "source": "Table"}
        return vlm_perfect(row, reg)
    s3 = run_verify([row_fp], ocr_fp, vlm_fp)
    assert s3["precision"] < 1.0, s3      # the accepted decoy record is not in gold -> precision hit

    # ── error-correlation instrument: independent-error prediction present + flag computable ──
    assert "question_level_independent_pred" in s and "errors_correlated" in s

    # ── end-to-end -> verdict: strong-eater run KILLs at P0b; walled-eater + perfect-verify SURVIVES ──
    res_kill = {"oracle_acc": oacc, "published_comparator": 0.55,
                "eater_acc": run_eater(rows, eater_strong)[0], **_p1keys(s)}
    assert V.pixledger_min_verdict(res_kill)["terminal"]["action"] == V.A_P0B_KILL
    res_surv = {"oracle_acc": oacc, "published_comparator": 0.55,
                "eater_acc": run_eater(rows, eater_weak)[0], **_p1keys(s)}
    assert V.pixledger_min_verdict(res_surv)["terminal"]["gate"] == "SURVIVED"

    # ── N-branch logic (Fable BLOCKER-C) ──
    assert D.choose_primary({"n_in_scope": 150})["pooled"] is False
    b = D.choose_primary({"n_in_scope": 40}, {"locating_cross_mp": 50, "docfinqa": 60})
    assert b["pooled"] is True and b["benchmark_fixed_effect"] is True and b["N"] == 150
    print("eval_pixledger_kills self-test: PASS "
          f"(oracle={oacc:.2f}, verify legs p/r/y/q="
          f"{s['precision']:.2f}/{s['recall']:.2f}/{s['yield']:.2f}/{s['question_level']:.2f})")
    return True


def _p1keys(s):
    return {k: s[k] for k in ("precision", "recall", "yield", "question_level")}


# ─────────────────────────── main ───────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true", help="GPU: load the real VLM/OCR and run the arms")
    ap.add_argument("--smoke", action="store_true", help="cap to 2 items/arm (GPU smoke)")
    ap.add_argument("--longdocurl", help="path to LongDocURL .json/.jsonl (PRIMARY oracle benchmark)")
    ap.add_argument("--mmlongbench", help="path to MMLongBench-Doc (headline; needs manual-label oracle)")
    ap.add_argument("--arms", nargs="+", default=["oracle", "eater", "verify"])
    ap.add_argument("--published-comparator", type=float, default=None,
                    help="max published working-scale end-task acc on the closest split (P0 headroom)")
    ap.add_argument("--out", default="results_pixledger_pp01.json")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    if not args.run:
        print("nothing to do: pass --selftest (CPU) or --run (GPU). See GPU-RUN-CMD in agent_logs/P1a.md.")
        sys.exit(2)

    if not args.longdocurl:
        sys.exit("--run requires --longdocurl <path> (the PRIMARY region-oracle benchmark).")
    rows, stats = D.load_longdocurl(args.longdocurl, in_scope_only=True)
    schema = D.verify_schema(rows, "longdocurl")
    branch = D.choose_primary(stats)
    print(f"[load] LongDocURL in-scope N={stats['n_in_scope']} | bbox_frame={stats['bbox_frame']} "
          f"({stats['bbox_frame_note']}) | primary={branch['primary']} N={branch['N']} "
          f"pooled={branch['pooled']}", flush=True)
    print(f"[schema] {schema}", flush=True)
    if stats["bbox_frame"] in ("pixel", "degenerate", "empty"):
        print(f"[WARN] bbox frame '{stats['bbox_frame']}' — verify render DPI before trusting citation "
              f"scores (Fable Q2).", flush=True)
    if args.smoke:
        rows = rows[:2]

    vlm_full, ocr_channel, vlm_channel = build_real_arms(READER_ID)   # raises until P-P01 wires the model
    result = {"reader": READER_ID, "ocr": OCR_ID, "meta": "research/pixledger_frozen_meta.json",
              "n_in_scope": stats["n_in_scope"], "primary_branch": branch, "bbox_frame": stats["bbox_frame"],
              "schema": schema}

    if "oracle" in args.arms:
        result["oracle_acc"], _ = run_oracle(rows)
    if "eater" in args.arms:
        result["eater_acc"], _ = run_eater(rows, vlm_full)
    if "verify" in args.arms:
        result.update(run_verify(rows, ocr_channel, vlm_channel))

    if args.published_comparator is not None:
        result["published_comparator"] = args.published_comparator
        if {"oracle_acc", "eater_acc", "precision"} <= set(result):
            result["verdict"] = V.pixledger_min_verdict(result)

    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[pixledger] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
