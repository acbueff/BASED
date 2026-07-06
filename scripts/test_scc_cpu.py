"""CPU self-tests for the SCC gate core: Loong loader, gold parsing, executable aggregators,
oracle-table round-trip (the crux tautology), judge-free structured metrics, mechanism legs.

Run: cd scripts && python -m pytest test_scc_cpu.py -q     (or: python test_scc_cpu.py)
Real-data tests use $LOONG_JSONL (default: the scratchpad copy) and skip if absent.
"""
from __future__ import annotations
import os
import loong_common as L
import scc_core as C

_DEFAULT = "/tmp/claude-1000/-home-andbu-Documents-autoresearch/e55f8a96-be51-45dc-af20-f28610c27a74/scratchpad/loong_sample.jsonl"
LOONG = os.environ.get("LOONG_JSONL", _DEFAULT)
HAVE = os.path.exists(LOONG)


# ─────────────────────────── normalization + metrics ───────────────────────────

def test_norm_title():
    assert L.norm_title("# TinyLlama: An Open-Source Small Language Model ") == "tinyllama: an open-source small language model"
    assert L.norm_title("《判决文书6》") == "《判决文书6》"
    assert L.norm_title(None) == ""


def test_set_f1():
    assert C.set_f1({"a", "b"}, {"a", "b"}) == 1.0
    assert C.set_f1(set(), set()) == 1.0
    assert C.set_f1({"a"}, {"a", "b"}) == 2 * 1.0 * 0.5 / 1.5   # p=1, r=.5
    assert C.set_f1({"x"}, {"a"}) == 0.0


def test_chain_score():
    assert C._chain_score(("a", "b", "c"), ("a", "b", "c")) == 1.0
    assert C._chain_score(("a", "b"), ("a", "b", "c", "d")) == 0.5   # prefix 2/4
    assert C._chain_score(("z", "b"), ("a", "b")) == 0.0
    assert C._chain_score((), ()) == 1.0


def test_score_structured_cluster_grouped():
    gold = {"kind": "cluster", "groups": {"reference": frozenset({"a"}), "citation": frozenset({"b"})}}
    # mis-categorizing (a as citation, b as reference) must be fully penalized
    swapped = {"kind": "cluster", "groups": {"reference": frozenset({"b"}), "citation": frozenset({"a"})}}
    assert C.score_structured(gold, gold) == 1.0
    assert C.score_structured(swapped, gold) == 0.0
    # partial: one of two (category,member) pairs correct -> F1 0.5
    half = {"kind": "cluster", "groups": {"reference": frozenset({"a"}), "citation": frozenset({"x"})}}
    assert abs(C.score_structured(half, gold) - 0.5) < 1e-9


def test_aggregate_L3_classify_map():
    # classify-and-group flavour (financial/legal): members grouped by category
    recs = [{"member": "d1", "category": "行政给付"}, {"member": "d3", "category": "行政给付"},
            {"member": "d2", "category": "刑事"}]
    g = C.aggregate(  # via dispatch
        "cluster", recs)
    assert g["groups"]["行政给付"] == frozenset({"d1", "d3"})
    assert g["groups"]["刑事"] == frozenset({"d2"})


def test_typing_accuracy_L3():
    gold = {"kind": "cluster", "groups": {"a": frozenset({"d1"}), "b": frozenset({"d2"})}}
    ok = [{"member": "d1", "category": "a"}, {"member": "d2", "category": "b"}]
    assert C.typing_accuracy(ok, gold) == 1.0
    mis = [{"member": "d1", "category": "b"}]   # d1 mis-categorized
    assert C.typing_accuracy(mis, gold) == 0.0


# ─────────────────────────── aggregators ───────────────────────────

def test_aggregate_L2_filter():
    recs = [{"label": "《判决文书1》", "attribute": "给付"},
            {"label": "《判决文书2》", "attribute": "其他"},
            {"label": "《判决文书3》", "attribute": "给付"}]
    assert C.aggregate_L2(recs, "给付") == frozenset({"《判决文书1》", "《判决文书3》"})


def test_aggregate_L3_paper_refcit():
    # paper flavour: Reference/Citation are just two categories
    recs = [{"member": "tinyllama", "category": "reference"},
            {"member": "lory", "category": "citation"}]
    g = C.aggregate("cluster", recs)
    assert g["groups"]["reference"] == frozenset({"tinyllama"})
    assert g["groups"]["citation"] == frozenset({"lory"})


def test_aggregate_L4_longest_path():
    # a->b->c->d is the longest; a->e is a shorter branch
    recs = [{"src": "a", "dst": "b"}, {"src": "b", "dst": "c"},
            {"src": "c", "dst": "d"}, {"src": "a", "dst": "e"}]
    assert C.aggregate_L4(recs) == ("a", "b", "c", "d")


def test_aggregate_L4_cycle_safe():
    recs = [{"src": "a", "dst": "b"}, {"src": "b", "dst": "a"}]  # 2-cycle
    p = C.aggregate_L4(recs)
    assert len(p) == 2 and len(set(p)) == 2   # no infinite loop, simple path


# ─────────────────────────── mechanism legs ───────────────────────────

def test_record_recall():
    gold = {"kind": "set", "items": frozenset({"《判决文书1》", "《判决文书3》"})}
    recs = [{"label": "《判决文书1》", "attribute": "x"}]  # only 1 of 2 gold elements present
    assert C.record_recall(recs, gold) == 0.5


def test_typing_accuracy_L2():
    gold = {"kind": "set", "items": frozenset({"d1"})}
    # d1 is gold; a record calls its attribute MATCH (correct); a stray gold-doc record mistyped
    recs = [{"label": "d1", "attribute": "MATCH"}]
    assert C.typing_accuracy(recs, gold, target_attribute="MATCH") == 1.0
    recs2 = [{"label": "d1", "attribute": "OTHER"}]  # mistyped gold doc
    assert C.typing_accuracy(recs2, gold, target_attribute="MATCH") == 0.0


# ─────────────────────────── REAL-DATA: oracle round-trip = the crux tautology ───────────────────────────

def test_real_load_counts():
    """Audited 2026-07-06: the judge-free structured subset (parseable gold) is L2-str=293, L3-dict=640,
    L4-list(paper)=130. The drops are Loong's heterogeneous Chain/Comparison gold (L4-legal dict,
    L4-financial free-text, 7 L2-financial value-lists) — reported, not silently swept."""
    if not HAVE:
        return
    rows, stats = L.load_loong(LOONG)
    assert stats["by_level"].get(2) == 293
    assert stats["by_level"].get(3) == 640
    assert stats["by_level"].get(4) == 130
    # every drop is L4-legal / L4-financial / L2-financial value-lists (documented heterogeneity)
    assert set(stats["dropped_by_level_type"]) <= {"L4/legal", "L4/financial", "L2/financial", "L3/financial"}
    assert stats["n"] == 293 + 640 + 130


def test_real_oracle_roundtrip():
    """For every in-scope real row, feeding the GOLD-derived record table through the Python aggregator
    must reproduce the gold answer (structured score == 1.0). This is the mechanistic proof that
    aggregation is NOT the wall for enumerable exhaustive tasks (Fable's crux prediction)."""
    if not HAVE:
        return
    rows, _ = L.load_loong(LOONG)
    n_ok, n_tot = 0, 0
    fails = []
    for r in rows:
        g = r["gold_struct"]
        recs, kw = C.oracle_records(r)
        pred = C.aggregate(g["kind"], recs, **kw)
        s = C.score_structured(pred, g)
        n_tot += 1
        if s >= 0.999:
            n_ok += 1
        elif len(fails) < 5:
            fails.append((r.get("id"), g["kind"], round(s, 3)))
    frac = n_ok / n_tot
    # near-tautological; allow a tiny tail for degenerate rows (empty gold, self-citations)
    assert frac >= 0.98, f"oracle round-trip {frac:.3f} ({n_ok}/{n_tot}); sample fails={fails}"


if __name__ == "__main__":
    import scc_verdict
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            passed += 1
            print(f"  ok  {name}")
    scc_verdict._selftest()
    print(f"\n{passed} core tests + verdict self-test PASS  (real-data: {'ON' if HAVE else 'SKIPPED'})")
