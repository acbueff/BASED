"""CPU self-tests for the PIXLEDGER cheap-kill harness: numeric parsing/matching, executable numeric
aggregators, the gold-region oracle round-trip (the crux), the dual-channel gate, the P1 metrics +
error-correlation instrument, the loaders/scoping (charts OUT, N-branch, bbox frame, schema check), and
the verdict tree (self-test + sha256 pin).

Run: cd scripts && python test_pixledger_cpu.py     (no pytest required; mirrors test_scc_cpu.py)
No GPU, no model, no downloaded data — every model call is mocked; loaders run on in-memory fixtures.
"""
from __future__ import annotations

import pixledger_core as P
import pixledger_data as D
import pixledger_min_verdict as V
import eval_pixledger_kills as E


# ─────────────────────────── numeric parsing + matching ───────────────────────────

def test_parse_number():
    assert P.parse_number("1,234.5") == 1234.5
    assert P.parse_number("$1.2 million") == 1.2e6
    assert P.parse_number("5%") == 5.0
    assert P.parse_number("no number") is None
    assert P.parse_number(42) == 42.0


def test_numeric_match():
    assert P.numeric_match("300", "300.0")
    assert P.numeric_match("301", "300", rel_tol=0.01)        # within 1%
    assert not P.numeric_match("330", "300", rel_tol=0.01)    # 10% off
    assert P.numeric_match("Division A", "division a")        # string fallback (COMPARE label answer)
    assert not P.numeric_match("Division A", "Division B")


def test_numeric_agree():
    assert P.numeric_agree("120", 120.5, rel_tol=0.01)
    assert not P.numeric_agree("120", "999")
    assert not P.numeric_agree(None, "120")


# ─────────────────────────── executable aggregators ───────────────────────────

def _recs(*pairs):
    return [{"page": i, "key": k, "value": v, "span": str(v)} for i, (k, v) in enumerate(pairs)]


def test_aggregate_ops():
    r = _recs(("a", 100), ("b", 180))
    assert P.aggregate_numeric("SUM", r) == 280
    assert P.aggregate_numeric("DIFF", r) == 80
    assert P.aggregate_numeric("MAX", r) == 180
    assert P.aggregate_numeric("MIN", r) == 100
    assert P.aggregate_numeric("MEAN", r) == 140
    assert P.aggregate_numeric("COUNT", r) == 2
    assert P.aggregate_numeric("COMPARE_MAX", r) == "b"       # argmax LABEL, not value
    assert P.aggregate_numeric("COMPARE_MIN", r) == "a"
    assert P.aggregate_numeric("LOOKUP", _recs(("x", 7))) == 7


def test_aggregate_key_filter():
    r = _recs(("rev", 100), ("cost", 40), ("rev", 200))
    assert P.aggregate_numeric("SUM", r, key="rev") == 300    # cross-page filter by key


def test_count_includes_valueless_records():
    # COUNT counts present records even when a value failed to parse (a present-but-unnumbered cell)
    r = [{"key": "a", "value": 1}, {"key": "b", "value": None}]
    assert P.aggregate_numeric("COUNT", r) == 2
    assert P.aggregate_numeric("SUM", r) == 1                 # SUM ignores the None value


def test_derive_op():
    assert P.derive_op({"question": "What is the total sales?", "answer_format": "Integer"}) == "SUM"
    assert P.derive_op({"question": "How many stores opened?", "answer_format": "Integer"}) == "COUNT"
    assert P.derive_op({"question": "What is the difference between Q1 and Q4?",
                        "answer_format": "Float"}) == "DIFF"
    assert P.derive_op({"question": "Which region had the highest revenue?",
                        "answer_format": "String"}) == "COMPARE_MAX"
    assert P.derive_op({"question": "What is the highest revenue?", "answer_format": "Float"}) == "MAX"
    # non-numeric, no cue -> undecidable -> None (excluded from scope, not swept)
    assert P.derive_op({"question": "Summarize the report.", "answer_format": "String"}) is None


# ─────────────────────────── oracle round-trip (the crux) ───────────────────────────

def test_oracle_roundtrip_sum():
    row = {"question": "total revenue?", "answer": "280", "answer_format": "Integer",
           "op": "SUM", "gold_records": _recs(("a", 100), ("b", 180))}
    pred, op = P.oracle_answer(row)
    assert op == "SUM" and P.numeric_match(pred, row["answer"])


def test_oracle_undecidable_returns_none():
    row = {"question": "summarize", "answer_format": "String", "op": None, "gold_records": []}
    pred, op = P.oracle_answer(row)
    assert pred is None and op is None


# ─────────────────────────── dual-channel gate ───────────────────────────

def test_span_verified():
    txt = "Division A revenue was 120 in the fiscal year"
    assert P.span_verified("Division A revenue was 120", txt)
    assert not P.span_verified("120", txt)          # too short (<6) -> not grounded
    assert not P.span_verified("fabricated text", txt)


def test_dual_channel_accept():
    txt = "Division A revenue 120"
    ocr = {"value": "120", "span": "Division A revenue 120"}
    vlm = {"key": "division a", "value": 120}
    assert P.dual_channel_accept(ocr, vlm, region_text=txt)            # agree + grounded -> accept
    assert not P.dual_channel_accept(ocr, {"value": 999}, region_text=txt)   # disagree -> reject
    assert not P.dual_channel_accept({"value": 120, "span": "nope short"}, vlm, region_text=txt)  # ungrounded


# ─────────────────────────── P1 metrics + error correlation ───────────────────────────

def test_record_pr_and_question_correct():
    gold = _recs(("a", 100), ("b", 180))
    row = {"answer": "280", "answer_format": "Integer", "op": "SUM", "gold_records": gold}
    acc_all = _recs(("a", 100), ("b", 180))
    p, r = P.record_pr(acc_all, gold)
    assert p == 1.0 and r == 1.0
    assert P.question_correct(acc_all, row) is True
    # one gold record missing -> recall<1 -> question WRONG (abstention=wrong)
    assert P.question_correct(_recs(("a", 100)), row) is False
    # a spurious accepted record -> precision<1 -> question WRONG
    assert P.question_correct(_recs(("a", 100), ("b", 180), ("junk", 5)), row) is False


def test_summarize_p1_correlation():
    gold = _recs(("a", 100), ("b", 180))
    row = {"answer": "280", "answer_format": "Integer", "op": "SUM", "gold_records": gold}
    # correlated: each question is wholly right or wholly wrong -> observed q-level > independent pred
    pq = [{"accepted": _recs(("a", 100), ("b", 180)), "row": row, "attempted": 2},   # all right
          {"accepted": _recs(("a", 1), ("b", 1)), "row": row, "attempted": 2}]        # all wrong
    s = P.summarize_p1(pq)
    assert s["question_level"] == 0.5 and s["mean_k"] == 2.0
    # per-record accuracy = 0.5 -> independent pred = 0.5^2 = 0.25 < observed 0.5 -> correlated flag True
    assert abs(s["question_level_independent_pred"] - 0.25) < 1e-9
    assert s["errors_correlated"] is True


# ─────────────────────────── loaders / scoping ───────────────────────────

def test_charts_excluded():
    assert D.is_table_text_only(["Table"]) is True
    assert D.is_table_text_only(["Text", "Table"]) is True
    assert D.is_table_text_only(["Chart"]) is False              # charts OUT (pre-registered)
    assert D.is_table_text_only(["Table", "Figure"]) is False    # any figure -> out
    assert D.is_table_text_only([]) is False


def test_sources_and_pages_parsing():
    assert D._sources_list("['Chart']") == ["Chart"]             # stringified list (HF viewer form)
    assert D._pages_list("[19, 20]") == [19, 20]
    assert D._pages_list([2, 9]) == [2, 9]


def test_bbox_frame_detection():
    assert D.detect_bbox_frame([(1, [0.1, 0.1, 0.5, 0.5])]) == "normalized_unit"
    assert D.detect_bbox_frame([(1, [100, 100, 300, 400])]) == "normalized_1000"
    assert D.detect_bbox_frame([(1, [100, 100, 3000, 400])]) == "pixel"
    assert D.detect_bbox_frame([(1, [300, 100, 100, 400])]) == "degenerate"   # x2<x1
    assert D.detect_bbox_frame([]) == "empty"


def test_parse_boxes():
    txt = "cell <box>(100, 200, 300, 400)</box> value 5"
    boxes = D.parse_boxes(txt)
    assert boxes == [(None, [100.0, 200.0, 300.0, 400.0])]


def test_longdocurl_loader_scoping():
    raw = [
        # in-scope: multi-page, table-only, SUM op, has gold numeric records
        {"question": "What is the total revenue?", "answer": "300", "answer_format": "Integer",
         "task_tag": "Reasoning", "subTask": ["Table_Reasoning"], "evidence_sources": ["Table"],
         "evidence_pages": [3, 7], "start_end_idx": [3, 7],
         "detailed_evidences": ["A <box>(10,10,50,50)</box> 120", "B <box>(10,10,50,50)</box> 180"]},
        # out: chart evidence
        {"question": "What is the total?", "answer": "5", "answer_format": "Integer",
         "task_tag": "Reasoning", "evidence_sources": ["Chart"], "evidence_pages": [1, 2],
         "detailed_evidences": ["x <box>(1,1,9,9)</box> 5"]},
        # out: single-page
        {"question": "What is the sum?", "answer": "5", "answer_format": "Integer",
         "task_tag": "Reasoning", "evidence_sources": ["Table"], "evidence_pages": [4],
         "detailed_evidences": ["y <box>(1,1,9,9)</box> 5"]},
    ]
    import json, tempfile, os
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(raw, f)
    try:
        rows, stats = D.load_longdocurl(path)
        assert stats["n_total"] == 3
        assert stats["n_in_scope"] == 1                       # only the first row
        assert stats["excluded_chart_figure"] == 1
        assert stats["excluded_single_page"] == 1
        assert stats["bbox_frame"] in ("normalized_1000", "normalized_unit")
        rep = D.verify_schema(rows, "longdocurl")
        assert rep["checked"] and rep["has_bbox"] is True
        in_scope = [r for r in rows if r["is_in_scope"]][0]
        assert in_scope["op"] == "SUM" and len(in_scope["gold_records"]) == 2
        pred, _ = P.oracle_answer(in_scope)
        assert P.numeric_match(pred, "300")                   # oracle reproduces gold on the loaded row
    finally:
        os.remove(path)


def test_mmlongbench_flags_manual_label():
    raw = [{"doc_id": "d.pdf", "question": "total across pages?", "answer": "9",
            "answer_format": "Int", "evidence_pages": "[19, 20]", "evidence_sources": "['Table']"}]
    import json, tempfile, os
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    try:
        rows, stats = D.load_mmlongbench(path)
        assert stats["needs_manual_label"] is True
        assert rows[0]["is_cross_page"] is True and rows[0]["needs_manual_label"] is True
        assert rows[0]["gold_records"] == []                  # no bbox -> no gold values shipped
        rep = D.verify_schema(rows, "mmlongbench")
        assert rep["has_bbox"] is False
    finally:
        os.remove(path)


def test_choose_primary_branch():
    assert D.choose_primary({"n_in_scope": 200})["pooled"] is False
    b = D.choose_primary({"n_in_scope": 30}, {"locating_cross_mp": 50, "docfinqa": 45})
    assert b["pooled"] is True and b["benchmark_fixed_effect"] is True and b["N"] == 125


# ─────────────────────────── DocFinQA substrate (human-DEC re-run) ───────────────────────────

import pixledger_docfinqa as DF


def test_docfinqa_execute_program():
    # a clean multi-step program executes to the answer (the P0 oracle crux)
    assert DF.execute_program("net_revenue_2015 = 5829\n net_revenue_2014 = 5735\n "
                              "chg = net_revenue_2015 - net_revenue_2014\n answer = chg") == 94.0
    # percentage program with a scaling '* 100'
    assert abs(DF.execute_program("a = 463\n b = 4612\n answer = a / b * 100") - 10.03903) < 1e-3
    # list reduction via safe builtins
    assert DF.execute_program("table_row = [619, 1782, 10527]\n answer = sum(table_row)") == 12928.0
    # PROSE (non-assignment) => not executable => None (the anti-LongDocURL guard)
    assert DF.execute_program("Page 48 shows the value was 126 plus 91 plus 95.") is None
    # a banned builtin is refused (restricted namespace)
    assert DF.execute_program("answer = __import__('os').getpid()") is None


def test_docfinqa_gold_operands_no_pollution():
    # operands = document literals only; VARIABLE-NAME digits (years 2015/2014) are NOT harvested
    ops = DF.gold_operands("net_revenue_2015 = 5829\n net_revenue_2014 = 5735\n "
                           "chg = net_revenue_2015 - net_revenue_2014\n answer = chg")
    vals = sorted(o["value"] for o in ops)
    assert vals == [5735.0, 5829.0], vals              # exactly the two document facts, no 2015/2014
    # scaling constant 100 and const_* are excluded from gold facts
    ops2 = DF.gold_operands("const_hundred = 100\n a = 463\n b = 4612\n answer = a / b * 100")
    assert sorted(o["value"] for o in ops2) == [463.0, 4612.0]
    # inline literals inside an expression RHS ARE captured
    ops3 = DF.gold_operands("change_2015 = 1136 - 1171\n answer = change_2015")
    assert sorted(o["value"] for o in ops3) == [1136.0, 1171.0]


def test_docfinqa_value_matcher_key_agnostic_and_strict():
    gold = [{"key": "net_revenue_2015", "value": 5829.0, "span": "5829"},
            {"key": "net_revenue_2014", "value": 5735.0, "span": "5735"}]
    # an extracted record matches on VALUE regardless of its (different) label (EXACT identity)
    assert DF.match_value({"key": "some_label", "value": 5829.0}, gold) is True
    assert DF.match_value({"key": "x", "value": 9999.0}, gold) is False
    # Fable BLOCKER-1: a within-1%-but-wrong value (5790 for 5829, an adjacent-row misread) must NOT match —
    # operand identity is exact-after-normalization, NOT the 1e-2 answer tolerance
    assert DF.match_value({"key": "x", "value": 5790.0}, gold) is False


def test_docfinqa_instantiation_frozen_guard():
    # Fable M3: the fail-closed guard passes at the frozen strict tolerance + program-execution check
    assert DF.assert_instantiation_frozen() is True
    assert DF.OPERAND_REL_TOL <= 1e-4
    # execute_with_extracted runs the gold program on the EXTRACTED numbers (BLOCKER-2)
    prog = "a = 5829\n b = 5735\n answer = a - b"
    row = {"program": prog, "answer": "94", "gold_records": DF.gold_operands(prog)}
    assert DF.execute_with_extracted(row, [{"value": 5829.0}, {"value": 5735.0}]) == 94.0
    assert DF.execute_with_extracted(row, [{"value": 5829.0}]) is None      # missing operand -> None


def test_docfinqa_question_correct_and_metrics():
    prog = "a = 120\n b = 180\n answer = a + b"
    row = {"question": "sum?", "answer": "300", "program": prog, "op": "PROGRAM",
           "gold_records": DF.gold_operands(prog), "n_operands": 2, "context": "A 120 B 180"}
    good = [{"key": "k1", "value": 120.0, "span": "120"}, {"key": "k2", "value": 180.0, "span": "180"}]
    assert DF.question_correct_docfinqa(good, row) is True
    assert DF.question_correct_docfinqa(good[:1], row) is False        # missing operand -> wrong
    assert DF.question_correct_docfinqa(good + [{"key": "j", "value": 7.0}], row) is False  # spurious -> wrong
    s = DF.summarize_p1_docfinqa([{"accepted": good, "row": row, "attempted": 2}])
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["question_level"] == 1.0
    assert "question_level_independent_pred" in s and "errors_correlated" in s   # shared instrument


def test_docfinqa_loader_and_cleanliness():
    import json, tempfile, os
    raw = [  # in-scope: clean executable 2-operand program
        {"Context": "net revenue was 5829 in 2015 and 5735 in 2014", "Question": "net change?",
         "Program": "a = 5829\n b = 5735\n answer = a - b", "Answer": "94"},
        # empty program -> excluded (the dev-split failure mode)
        {"Context": "some text", "Question": "q?", "Program": "", "Answer": "5"},
        # prose 'program' -> not executable -> excluded
        {"Context": "text", "Question": "q2?", "Program": "the answer is roughly 5 plus 6", "Answer": "11"},
    ]
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(raw, f)
    try:
        rows, stats = DF.load_docfinqa(path, in_scope_only=True)
        assert stats["n_total"] == 3 and stats["n_in_scope"] == 1
        assert stats["excluded_no_program"] == 1 and stats["excluded_not_executable"] == 1
        assert rows[0]["n_operands"] == 2 and rows[0]["program_executes"] is True
        pred, op = DF.oracle_answer_docfinqa(rows[0])
        assert op == "PROGRAM" and P.numeric_match(pred, "94")
        # the clean row DID execute (the prose row is correctly counted as an exec-fail)
        assert stats["n_exec_ok"] == 1 and stats["n_program"] == 2
        # cleanliness gate on a real-data-shaped stats dict (test-split rates) -> clean
        clean = DF.assert_gold_clean({"n_total": 922, "n_program": 684, "n_exec_ok": 682})
        assert clean["clean"] is True and clean["exec_roundtrip_rate"] > 0.99
    finally:
        os.remove(path)


def test_docfinqa_cleanliness_raises_on_unfit():
    # LongDocURL-style prose: programs present but do NOT execute to the answer -> UNFIT (raises)
    try:
        DF.assert_gold_clean({"n_total": 100, "n_program": 100, "n_exec_ok": 20})
        assert False, "should have raised"
    except AssertionError as e:
        assert "UNFIT" in str(e)
    # empty-program (dev) split -> UNFIT (raises)
    try:
        DF.assert_gold_clean({"n_total": 780, "n_program": 4, "n_exec_ok": 4})
        assert False, "should have raised"
    except AssertionError as e:
        assert "UNFIT" in str(e)


# ─────────────────────────── verdict tree + harness self-tests ───────────────────────────

def test_verdict_selftest():
    V._selftest(check_pin=False)     # branch coverage (pin checked separately below)


def test_verdict_meta_pin():
    ok, actual = V.check_meta_pin()
    if actual is None:
        return                        # frozen meta not present on this box -> skip (real box has it)
    assert ok, f"frozen-meta sha256 {actual} != pinned {V.FROZEN_META_SHA256} (a bar was mutated)"


def test_harness_selftest():
    assert E._selftest() is True


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            passed += 1
            print(f"  ok  {name}")
    print(f"\n{passed} PIXLEDGER CPU tests PASS")
