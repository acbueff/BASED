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
import re
import socket
import sys
from statistics import mean

import pixledger_core as P
import pixledger_data as D
import pixledger_docfinqa as DF
import pixledger_min_verdict as V

READER_ID = os.environ.get("PIXLEDGER_READER", "Qwen/Qwen2.5-VL-7B-Instruct")  # non-annotator VLM (contam rule)
OCR_ID = os.environ.get("PIXLEDGER_OCR", "PaddleOCR")                            # shared OCR engine (fairness rule)
# DocFinQA is long financial TEXT (no images) -> a text reader (non-annotator w.r.t. FinQA/DocFinQA gold).
DOCFINQA_READER = os.environ.get("PIXLEDGER_DOCFINQA_READER", "Qwen/Qwen2.5-7B-Instruct")
CHUNK_TOKENS = int(os.environ.get("PIXLEDGER_CHUNK_TOKENS", "6000"))     # read-once coverage-sweep window
CHUNK_OVERLAP = int(os.environ.get("PIXLEDGER_CHUNK_OVERLAP", "200"))
EATER_MAX_CTX = int(os.environ.get("PIXLEDGER_EATER_MAX_CTX", "120000")) # thinking-reader-on-"full" cap (<=9B)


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


# ═══════════════════════════ DocFinQA substrate arms (P-P01 re-run) ═══════════════════════════
# Human DEC 2026-07-07: DocFinQA-first cheap kill. Bars unchanged (substrate-independent). VISUAL dual-channel
# + pixel-citation product DESCOPED (no images) -> deferred to CiteVQA. On text the verify GATE degrades to
# single-channel SPAN-GROUNDING; gold_region_RECALL instantiates as gold-FACT recall.

def run_oracle_docfinqa(rows, rel_tol=1e-2):
    """P0 oracle: execute each gold program (perfect operands + gold op) -> answer, scored vs gold. Pure
    CPU/Python, no model. Returns (accuracy, per_item)."""
    per = []
    for r in rows:
        pred, op = DF.oracle_answer_docfinqa(r)
        ok = (pred is not None) and P.numeric_match(pred, r.get("answer"), rel_tol)
        per.append({"q": r.get("question", "")[:60], "pred": pred, "gold": r.get("answer"),
                    "correct": bool(ok)})
    acc = mean(1.0 if p["correct"] else 0.0 for p in per) if per else 0.0
    return acc, per


def run_eater_docfinqa(rows, reader, rel_tol=1e-2):
    """P0b EATER: thinking-reader-on-full. `reader(row) -> answer str`. DocFinQA docs are 26k-244k words ->
    full context does NOT fit a <=8-9B model (128k-token ceiling); the reader wires a FROZEN truncation and
    the harness REPORTS that full-context is infeasible (informative, per the P-P01 handoff). Injected."""
    per = []
    for r in rows:
        ans = reader(r)
        ok = P.numeric_match(ans, r.get("answer"), rel_tol)
        per.append({"q": r.get("question", "")[:60], "pred": ans, "gold": r.get("answer"),
                    "correct": bool(ok)})
    acc = mean(1.0 if p["correct"] else 0.0 for p in per) if per else 0.0
    return acc, per


def run_verify_docfinqa(rows, extractor, rel_tol=1e-2):
    """P1 SCC-gate on DocFinQA. `extractor(row) -> list[{key,value,span}]` performs the read-once,
    coverage-guaranteed chunk sweep and returns records that already passed the SINGLE-channel span-grounding
    gate (the value literal appears verbatim in its source chunk — the text-only descope of the OCRxVLM dual
    channel). Records aggregate to the four P1 legs (gold-FACT recall) + the error-correlation instrument via
    the SHARED summarizer with the DocFinQA value-matcher + program-re-execution question check."""
    per_question = []
    for r in rows:
        accepted = extractor(r)
        per_question.append({"accepted": accepted, "row": r, "attempted": len(accepted)})
    summary = DF.summarize_p1_docfinqa(per_question, rel_tol=rel_tol)
    summary["_per_question_counts"] = [{"k": pq["row"].get("n_operands", 0),
                                        "accepted": len(pq["accepted"])} for pq in per_question]
    return summary


def build_real_arms_docfinqa(reader_id=DOCFINQA_READER):
    """GPU: load the real <=8-9B TEXT reader and construct (eater, extractor) for DocFinQA. Imported lazily so
    the CPU self-test never touches torch. eater = thinking-reader on a FROZEN-truncated context (full is
    infeasible at <=9B). extractor = a question-conditioned, coverage-guaranteed chunk sweep with per-record
    span-grounding. NON-annotator reader (contamination rule). Returns (eater, extractor, feasibility)."""
    _ipv4()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(reader_id)
    model = AutoModelForCausalLM.from_pretrained(reader_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    def _gen(system, user, max_new=256):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=EATER_MAX_CTX).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def _chunks(context):
        ids = tok(context, add_special_tokens=False)["input_ids"]
        step = CHUNK_TOKENS - CHUNK_OVERLAP
        for i in range(0, len(ids), step):
            piece = ids[i:i + CHUNK_TOKENS]
            if piece:
                yield tok.decode(piece, skip_special_tokens=True)

    _num = P._NUM if hasattr(P, "_NUM") else None

    def extractor(row):
        q, ctx = row.get("question", ""), row.get("context", "")
        seen, accepted = set(), []
        sysmsg = ("You extract numeric facts from financial-report text. Given a QUESTION and a TEXT chunk, "
                  "output ONLY the specific numbers from the TEXT needed to answer the question, one per "
                  "line as `label: value`. Copy each value VERBATIM from the TEXT. If the chunk has none, "
                  "output NONE.")
        for chunk in _chunks(ctx):
            resp = _gen(sysmsg, f"QUESTION: {q}\n\nTEXT:\n{chunk}\n\nNumbers needed (label: value):", 200)
            for line in resp.splitlines():
                if ":" not in line:
                    continue
                label, _, valtxt = line.partition(":")
                val = P.parse_number(valtxt)
                if val is None:
                    continue
                span = valtxt.strip()
                if not P.span_verified(span, chunk):        # single-channel grounding gate (dual desc.)
                    # fall back: accept if the raw literal token is present verbatim in the chunk
                    lit = re.search(r"[-+]?\d[\d,]*\.?\d*", valtxt)
                    if not lit or lit.group() not in chunk:
                        continue
                    span = lit.group()
                sig = round(val, 6)
                if sig in seen:
                    continue
                seen.add(sig)
                accepted.append({"key": label.strip()[:60], "value": float(val), "span": span})
        return accepted

    def eater(row):
        q, ctx = row.get("question", ""), row.get("context", "")
        sysmsg = ("You are a financial analyst. Read the report excerpt and answer the question with a single "
                  "number (the final numeric answer only).")
        resp = _gen(sysmsg, f"REPORT:\n{ctx}\n\nQUESTION: {q}\n\nFinal numeric answer:", 512)
        return resp

    def within_window(row):
        """M2: do ALL gold operands appear verbatim inside the EATER's front-truncation window? An eater
        'miss' on an item whose evidence was truncated away is UNINFORMATIVE (false-survival direction)."""
        ids = tok(row.get("context", ""), add_special_tokens=False)["input_ids"][:EATER_MAX_CTX]
        win = tok.decode(ids, skip_special_tokens=True)
        for g in (row.get("gold_records") or []):
            if DF._count_verbatim(g["span"], g["value"], win) < 1:
                return False
        return True

    feasibility = {"full_context_fits": False, "eater_max_ctx_tokens": EATER_MAX_CTX,
                   "note": "DocFinQA docs are 26k-244k words (~1.3 tok/word) -> full context exceeds the "
                           "<=8-9B 128k-token ceiling; the EATER runs on a FROZEN front-truncation "
                           "(first EATER_MAX_CTX tokens). Full-context thinking-reader is INFEASIBLE at "
                           "working scale — reported per the P-P01 handoff, not silently ignored."}
    return eater, extractor, feasibility, within_window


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

    # ── DocFinQA substrate arms (human-DEC re-run; TEXT; visual dual-channel + citations DESCOPED) ──
    assert DF.assert_instantiation_frozen()             # Fable M3: operand matcher frozen strict
    _prog = "a = 5829\n b = 5735\n c = a - b\n answer = c"
    df_rows = [{"question": "net change in net revenue?", "answer": "94", "program": _prog,
                "op": "PROGRAM", "gold_records": DF.gold_operands(_prog), "n_operands": 2,
                "context": "net revenue was 5829 in 2015 and 5735 in 2014"},
               {"question": "sum of the two divisions?", "answer": "300",
                "program": "x = 120\n y = 180\n answer = x + y", "op": "PROGRAM",
                "gold_records": DF.gold_operands("x = 120\n y = 180\n answer = x + y"), "n_operands": 2,
                "context": "division A 120 and division B 180"}]
    # oracle: execute the gold program -> answer (the crux; ~1.0 given clean records)
    doacc, _ = run_oracle_docfinqa(df_rows)
    assert doacc == 1.0, f"docfinqa oracle {doacc} != 1.0"
    # a PERFECT extractor (finds every gold operand, grounded) -> all four legs 1.0
    def df_extract_perfect(row):
        return [{"key": g["key"], "value": g["value"], "span": g["span"]} for g in row["gold_records"]]
    sdf = run_verify_docfinqa(df_rows, df_extract_perfect)
    assert sdf["precision"] == 1.0 and sdf["recall"] == 1.0 and sdf["yield"] == 1.0 \
        and sdf["question_level"] == 1.0, sdf
    # a MISSING operand -> gold-FACT recall < 1 -> question WRONG (abstention=wrong)
    def df_extract_miss(row):
        return [{"key": g["key"], "value": g["value"], "span": g["span"]} for g in row["gold_records"][:1]]
    sdf2 = run_verify_docfinqa(df_rows, df_extract_miss)
    assert sdf2["recall"] < 1.0 and sdf2["question_level"] == 0.0, sdf2
    # a SPURIOUS accepted record -> precision < 1 (value-matched, not gold)
    def df_extract_fp(row):
        base = [{"key": g["key"], "value": g["value"], "span": g["span"]} for g in row["gold_records"]]
        return base + [{"key": "junk", "value": 4242.0, "span": "4242"}]
    sdf3 = run_verify_docfinqa(df_rows, df_extract_fp)
    assert sdf3["precision"] < 1.0, sdf3
    # value-based matching is KEY-agnostic (extractor keys need not equal gold program var names)
    def df_extract_relabel(row):
        return [{"key": "whatever_label", "value": g["value"], "span": g["span"]} for g in row["gold_records"]]
    assert run_verify_docfinqa(df_rows, df_extract_relabel)["question_level"] == 1.0
    # eater arm: a strong mock recovers the answer; a weak one does not
    assert run_eater_docfinqa(df_rows, lambda r: str(r["answer"]))[0] == 1.0
    assert run_eater_docfinqa(df_rows, lambda r: "0")[0] == 0.0
    # gold-cleanliness gate RAISES on an unfit (prose, non-executable) substrate
    try:
        DF.assert_gold_clean({"n_total": 100, "n_program": 100, "n_exec_ok": 10})
        raise AssertionError("assert_gold_clean should have raised on 0.10 exec rate")
    except AssertionError as e:
        assert "UNFIT" in str(e), e
    # ...and on the empty-program (dev) split
    try:
        DF.assert_gold_clean({"n_total": 780, "n_program": 4, "n_exec_ok": 4})
        raise AssertionError("assert_gold_clean should have raised on 0.005 program fraction")
    except AssertionError as e:
        assert "UNFIT" in str(e), e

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
    ap.add_argument("--docfinqa", help="path to DocFinQA test.json (human-DEC substrate re-run; text oracle)")
    ap.add_argument("--limit", type=int, default=None, help="cap in-scope N for the GPU legs (power >=120)")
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

    if args.docfinqa:
        return _run_docfinqa(args)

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


def _run_docfinqa(args):
    """The DocFinQA substrate ladder (P-P01 re-run): P0 oracle (CPU) -> P0b eater -> P1 SCC-gate. Bars are
    substrate-independent (pixledger_min_verdict). VISUAL dual-channel + pixel-citation DESCOPED (no images);
    gold_region_RECALL := gold-FACT recall. First-kill-stops is realized by the verdict tree on the results."""
    DF.assert_instantiation_frozen()                    # M3 fail-closed: operand matcher not relaxed (Fable)
    rows, stats = DF.load_docfinqa(args.docfinqa, in_scope_only=True)
    clean = DF.assert_gold_clean(stats)                 # anti-LongDocURL gate: raises if gold is prose/unfit
    branch = D.choose_primary(stats)                    # FROZEN N>=120-or-pool rule (shared)
    print(f"[load] DocFinQA in-scope N={stats['n_in_scope']} | program_frac={clean['program_fraction']} "
          f"exec_roundtrip={clean['exec_roundtrip_rate']} clean={clean['clean']} | "
          f"multi_operand={stats['n_multi_operand']} | ctx_words={stats['context_words_min']}-"
          f"{stats['context_words_max']} | primary N={branch['N']} pooled={branch['pooled']}", flush=True)
    if args.smoke:
        rows = rows[:2]
    elif args.limit:
        rows = rows[:args.limit]

    result = {"substrate": "docfinqa", "reader": DOCFINQA_READER, "meta": "research/pixledger_frozen_meta.json",
              "n_in_scope": stats["n_in_scope"], "n_evaluated": len(rows), "primary_branch": branch,
              "gold_cleanliness": clean, "k_hist": stats["k_hist"],
              "operand_rel_tol": DF.OPERAND_REL_TOL, "answer_rel_tol": DF.ANSWER_REL_TOL,
              "m1_gold_collision_rows": stats["m1_gold_collision_rows"],
              "m1_operand_all_verbatim_rows": stats["m1_operand_all_verbatim_rows"],
              "descope": "OCRxVLM visual verification + pixel-span citations DESCOPED (DocFinQA is text, no "
                         "images) -> deferred to CiteVQA if P1 survives; recall := gold-FACT recall. "
                         "A P1 SURVIVAL here is NECESSARY-NOT-SUFFICIENT (Fable): single-channel span-"
                         "grounding is strictly easier than the dual-channel-on-images gate.",
              "context_words": [stats["context_words_min"], stats["context_words_max"]]}

    # P0 oracle is pure CPU (execute gold programs) — always run it first (cheapest rung).
    if "oracle" in args.arms:
        result["oracle_acc"], _ = run_oracle_docfinqa(rows)
        print(f"[P0] oracle_acc={result['oracle_acc']:.4f} (gold-program -> Python)", flush=True)

    need_model = ("eater" in args.arms) or ("verify" in args.arms)
    if need_model:
        eater, extractor, feasibility, within_window = build_real_arms_docfinqa(DOCFINQA_READER)
        result["eater_feasibility"] = feasibility
        print(f"[feasibility] full_context_fits={feasibility['full_context_fits']}", flush=True)
        if "eater" in args.arms:
            eacc, eper = run_eater_docfinqa(rows, eater)
            result["eater_acc"] = eacc
            # M2 truncation confound: report the within-window subset + eater accuracy on it
            in_win = [within_window(r) for r in rows]
            result["m2_within_window_frac"] = round(mean(1.0 if w else 0.0 for w in in_win), 4) if rows else 0.0
            sub = [p for p, w in zip(eper, in_win) if w]
            result["m2_eater_acc_within_window"] = round(mean(1.0 if p["correct"] else 0.0 for p in sub), 4) \
                if sub else None
            print(f"[P0b] eater_acc={eacc:.4f} (truncated; full-context infeasible) | "
                  f"within_window={result['m2_within_window_frac']} "
                  f"eater_acc_within_window={result['m2_eater_acc_within_window']}", flush=True)
        if "verify" in args.arms:
            vsum = run_verify_docfinqa(rows, extractor)
            result.update({k: vsum[k] for k in vsum if not k.startswith("_")})
            result["_per_question_counts"] = vsum.get("_per_question_counts")
            print(f"[P1] precision={vsum['precision']:.3f} recall(fact)={vsum['recall']:.3f} "
                  f"yield={vsum['yield']:.3f} question_level={vsum['question_level']:.3f} "
                  f"mean_k={vsum['mean_k']} correlated={vsum['errors_correlated']}", flush=True)

    if args.published_comparator is not None:
        result["published_comparator"] = args.published_comparator
        if {"oracle_acc", "eater_acc", "precision"} <= set(result):
            result["verdict"] = V.pixledger_min_verdict(result)
            print(f"[verdict] {result['verdict']['terminal']}", flush=True)

    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[pixledger-docfinqa] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
