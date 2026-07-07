"""CPU self-tests for the LEDGER-V cheap-kill harness: the [H:MM:SS,H:MM:SS] span parser, gold parsing
(count int / enum set), the sparse-event stratum + link-rot skiplist, the executable count/enumerate
aggregators, the gold-span-restricted oracle round-trip (the crux), the parser-trap (bracket-count != gold),
read-once EXHAUSTIVE coverage, the P1b/P1a extraction metrics + false-positive-compounding instrument, and
the verdict tree (self-test + sha256 pin).

Run: cd scripts && python test_ledger_v_cpu.py     (no pytest required; mirrors test_pixledger_cpu.py)
No GPU, no model, no downloaded data — every model call is mocked; loaders run on in-memory fixtures.
"""
from __future__ import annotations

import ecbench_data as ED
import ledger_v as L
import ledger_v_verdict as V
import eval_ledger_v_kills as E


# ─────────────────────────── span parser ───────────────────────────

def test_hms_to_sec():
    assert ED._hms_to_sec("0:00:12") == 12
    assert ED._hms_to_sec("1:02:03") == 3723
    assert ED._hms_to_sec("02:30") == 150
    assert ED._hms_to_sec("45") == 45
    assert ED._hms_to_sec("") is None


def test_parse_span():
    assert ED.parse_span("[0:00:12,0:00:45]") == (12, 45)
    assert ED.parse_span("0:00:45,0:00:12") == (12, 45)      # normalized order
    assert ED.parse_span("12,45") == (12, 45)
    assert ED.parse_span("nope") is None


def test_parse_clips():
    assert ED.parse_clips("[0:01:00,0:01:30]") == [(60, 90)]
    assert ED.parse_clips(["0:01:00,0:01:30", "0:05:00,0:05:20"]) == [(60, 90), (300, 320)]
    assert ED.parse_clips("[[60,90],[300,320]]") == [(60, 90), (300, 320)]
    assert ED.parse_clips(None) == []


# ─────────────────────────── gold parsing + strata ───────────────────────────

def test_parse_gold_count_enum():
    assert ED.parse_gold({"task_type": "Counting", "answer": "4"}) == {"kind": "count", "n": 4}
    assert ED.parse_gold({"task_type": "Counting", "answer": 0}) == {"kind": "count", "n": 0}
    g = ED.parse_gold({"task_type": "Enumeration", "answer": "wrench, hammer, drill"})
    assert g["kind"] == "enum" and len(g["items"]) == 3


def test_parse_gold_rejects_out_of_scope():
    for bad in ({"task_type": "OpenQA", "answer": "x"},
                {"task_type": "Counting", "answer": "many"},
                {"task_type": "Enumeration", "answer": ""}):
        try:
            ED.parse_gold(bad); assert False, f"should reject {bad}"
        except ValueError:
            pass


def test_sparse_flag():
    assert ED.is_sparse({"kind": "count", "n": 2}) is True
    assert ED.is_sparse({"kind": "count", "n": 3}) is False
    assert ED.is_sparse({"kind": "enum", "items": frozenset({"a", "b"})}) is True
    assert ED.is_sparse({"kind": "enum", "items": frozenset({"a", "b", "c"})}) is False


def test_skiplist_and_ytdlp():
    for vid in ("Aiem1w_TvaA", "CgvJqGxzRfE", "NfkaggRL52Y", "S8vPx-u9p_A"):
        assert vid in ED.LINK_ROT_SKIPLIST
        assert ED.ytdlp_command(vid, "http://x", "/tmp") is None      # skiplisted -> no fetch
    cmd = ED.ytdlp_command("liveVid", "http://youtu.be/liveVid", "/data")
    assert cmd[0] == "yt-dlp" and "liveVid" in cmd[-1]


def test_loader_scoping_and_strata():
    raw = [
        {"video_id": "vidA", "task_type": "Counting", "question_type": "A", "answer": "2",
         "count_details": "Boy, Girl", "clips": "[0:00:10,0:00:20]", "question": "how many kids?"},
        {"video_id": "Aiem1w_TvaA", "task_type": "Enumeration", "question_type": "C",
         "answer": "cat, dog, bird, fish", "clips": ["0:01:00,0:01:30"], "question": "list animals"},
        {"video_id": "vidC", "task_type": "OpenQA", "answer": "blah"},   # dropped (out of scope)
    ]
    rows, stats = ED._parse_rows(raw)
    assert stats["n_total"] == 3 and stats["n_in_scope"] == 2 and stats["dropped_unparseable"] == 1
    assert stats["n_sparse"] == 1                                        # only the count-2 row is sparse
    assert stats["n_skiplist_rows"] == 1 and "Aiem1w_TvaA" in stats["skiplist_videos"]
    # the count-2, one-clip row: bracket-count is WRONG (a span holds both instances)
    a = [r for r in rows if r["video_id"] == "vidA"][0]
    assert a["bracket_count_wrong"] is True and a["n_gold_clips"] == 1 and a["gold"]["n"] == 2
    assert a["video_available"] is True
    b = [r for r in rows if r["video_id"] == "Aiem1w_TvaA"][0]
    assert b["video_available"] is False                                # skiplisted but KEPT + flagged


# ─────────────────────────── executable aggregators ───────────────────────────

def _erecs(*labels):
    return [{"segment": (0, 1), "event": e, "t": 0, "span": e} for e in labels]


def test_aggregate_count_enum():
    r = _erecs("a", "b", "a")
    assert L.aggregate_count(r) == 3                                    # COUNT is over records (multiplicity)
    assert L.aggregate_count(r, event_type="a") == 2                   # query-filtered count
    assert L.aggregate_enumerate(r) == frozenset({"a", "b"})           # ENUMERATE dedups labels


def test_score_answer():
    assert L.score_answer({"kind": "count", "n": 3}, {"kind": "count", "n": 3}) == 1.0
    assert L.score_answer({"kind": "count", "n": 2}, {"kind": "count", "n": 3}) == 0.0
    assert L.score_answer({"kind": "enum", "items": frozenset({"a", "b"})},
                          {"kind": "enum", "items": frozenset({"b", "a"})}) == 1.0
    assert L.score_answer({"kind": "enum", "items": frozenset({"a"})},
                          {"kind": "enum", "items": frozenset({"a", "b"})}) == 0.0


# ─────────────────────────── oracle round-trip (the crux) + parser-trap ───────────────────────────

def test_oracle_roundtrip_count_multi_instance_in_one_span():
    # answer 2, ONE clip holding both instances -> oracle records = 2 (per-instance), NOT 1 (bracket)
    row = ED._parse_rows([{"video_id": "v", "task_type": "Counting", "answer": "2",
                           "count_details": "Boy, Girl", "clips": "[0:00:10,0:00:20]",
                           "question": "how many kids?"}])[0][0]
    pred, recs = L.oracle_answer(row)
    assert pred == {"kind": "count", "n": 2} and len(recs) == 2
    assert L.score_answer(pred, row["gold"]) == 1.0
    # the parser-trap: bracket-count (1 clip) is WRONG -> within-span recognition needs the VLM
    assert L.bracket_count(row) == 1 != row["gold"]["n"]


def test_oracle_roundtrip_enum():
    row = ED._parse_rows([{"video_id": "v", "task_type": "Enumeration",
                           "answer": "wrench, hammer, drill",
                           "clips": ["0:01:00,0:01:30", "0:05:00,0:05:20"], "question": "tools?"}])[0][0]
    pred, recs = L.oracle_answer(row)
    assert L.score_answer(pred, row["gold"]) == 1.0 and len(recs) == 3


# ─────────────────────────── read-once exhaustive coverage ───────────────────────────

def test_read_once_coverage():
    segs = L.read_once_segments(100.0, 30.0)
    assert segs[-1][1] == 100.0                                        # last clamped to duration
    assert L.coverage_complete(segs, 100.0) is True                   # exhaustive, no gap
    # a GAP (the failure a query-driven probe silently commits) is detected
    assert L.coverage_complete([(0, 20), (40, 100)], 100.0) is False
    assert L.coverage_complete([(0, 100)], 100.0) is True


def test_span_covered():
    segs = L.read_once_segments(100.0, 30.0)
    assert L.span_covered((35, 45), segs) is True
    assert L.span_covered((None, None), segs) is True                 # no timing -> visited (optimistic)


# ─────────────────────────── extraction metrics + compounding instrument ───────────────────────────

def test_event_precision_recall_multiset():
    gold = _erecs("a", "b", "a")                                       # count 3, 'a' twice
    p, r = L.event_precision_recall(_erecs("a", "b", "a"), gold)
    assert p == 1.0 and r == 1.0
    # a phantom extra record -> precision drops, recall stays
    p2, r2 = L.event_precision_recall(_erecs("a", "b", "a", "ghost"), gold)
    assert p2 < 1.0 and r2 == 1.0
    # a missed instance -> recall drops
    p3, r3 = L.event_precision_recall(_erecs("a", "b"), gold)
    assert r3 < 1.0


def test_summarize_extraction_compounding():
    row = ED._parse_rows([{"video_id": "v", "task_type": "Counting", "answer": "2",
                           "count_details": "Boy, Girl", "clips": "[0:00:10,0:00:20]",
                           "question": "q"}])[0][0]
    perfect = L.oracle_records(row)
    phantom = perfect + [{"segment": (10, 20), "event": "ghost", "t": 10, "span": "x"}]
    pq = [{"extracted": perfect, "row": row, "segments": None},        # right
          {"extracted": phantom, "row": row, "segments": None}]         # phantom -> count 3, WRONG
    s = L.summarize_extraction(pq, mode="p1b")
    assert s["question_level"] == 0.5                                  # one of two questions correct
    assert s["precision"] < 1.0                                        # the phantom depresses pooled precision
    assert "question_level_independent_pred" in s and "errors_correlated" in s


def test_run_extract_p1a_coverage():
    row = ED._parse_rows([{"video_id": "v", "task_type": "Enumeration", "answer": "a, b",
                           "clips": ["0:01:00,0:01:30"], "question": "q"}])[0][0]
    row["duration_sec"] = 200.0
    def extractor(r, seg):                                             # perfect within visited segments
        return [rec for rec in L.oracle_records(r) if L.span_covered((rec["t"], rec["t"]), [seg])]
    s = L.run_extract([row], extractor, seg_len_sec=30.0, gold_span_restricted=False)
    assert s["mode"] == "p1a" and s["coverage_localization_ok_frac"] == 1.0 and s["recall"] == 1.0


# ─────────────────────────── verdict tree + harness self-tests ───────────────────────────

def test_verdict_selftest():
    V._selftest(check_pin=False)


def test_verdict_meta_pin():
    ok, actual = V.check_meta_pin()
    if actual is None:
        return
    assert ok, f"frozen-meta sha256 {actual} != pinned {V.FROZEN_META_SHA256} (a bar was mutated)"


def test_harness_selftest():
    assert E._selftest() is True


def _run_all():
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            passed += 1
            print(f"  ok  {name}")
    print(f"\n{passed} LEDGER-V CPU tests PASS")
    return passed


if __name__ == "__main__":
    _run_all()
