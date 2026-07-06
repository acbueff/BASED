"""SCC core: record schema, executable Python aggregators, oracle-table construction, judge-free
structured metrics, and the decomposed mechanism checks (record recall / typing accuracy).

BASED / SCC gate (scc_gate_frozen_meta.json). This module encodes the CRUX: aggregation over a typed
record table is a deterministic Python op, so if the oracle-table probe (perfect records -> Python ->
answer) reproduces the gold, the composition wall is bypassed and the residual is EXTRACTION (recall x
typing). Everything here is CPU-testable and self-tested; the streaming extraction that PRODUCES the
records is NOT built until the cheap-kill ladder is green (Fable red-team 2026-07-06).

Record schemas (task-typed):
  L2 Comparison: {"label": <positional doc label>, "attribute": <value>, "span": <verbatim str>}
                 aggregation = filter labels whose attribute == the query's target attribute.
  L3 Clustering: {"member": <doc label / paper title>, "category": <class / Reference|Citation>, "span": ...}
                 aggregation = group members by category (Python group-by). Uniform across domains.
  L4 Chain: {"src": <title>, "dst": <title>, "span": <verbatim str>}
                 a directed citation edge; L4 = longest path.

All titles/labels are compared under loong_common.norm_title.
"""
from __future__ import annotations
from loong_common import norm_title

# ─────────────────────────── aggregators (the crux mechanism) ───────────────────────────

def aggregate_L2(records, target_attribute):
    """Return the frozenset of doc labels whose typed attribute matches the query's target."""
    t = norm_title(target_attribute)
    return frozenset(norm_title(r["label"]) for r in records
                     if norm_title(r.get("attribute", "")) == t)


def aggregate_L3(records):
    """Group members by category (Python group-by). Returns {category: frozenset(members)}."""
    from collections import defaultdict
    groups = defaultdict(set)
    for r in records:
        c, m = norm_title(r.get("category", "")), norm_title(r.get("member", ""))
        if c and m:
            groups[c].add(m)
    return {c: frozenset(ms) for c, ms in groups.items()}


def aggregate_L4(records):
    """Longest directed path (by node count) over the citation edge graph. Returns a tuple of titles.
    Cycle-safe (tracks the current path); deterministic tie-break by sorted node order."""
    adj = {}
    nodes = set()
    for r in records:
        s, d = norm_title(r["src"]), norm_title(r["dst"])
        if not s or not d:
            continue
        adj.setdefault(s, set()).add(d)
        nodes.add(s); nodes.add(d)
    best = ()
    memo = {}

    def dfs(u, on_path):
        # longest simple path starting at u
        best_local = (u,)
        for v in sorted(adj.get(u, ())):
            if v in on_path:
                continue
            key = (v, frozenset(on_path | {u}))
            sub = memo.get(key)
            if sub is None:
                sub = dfs(v, on_path | {u})
                memo[key] = sub
            cand = (u,) + sub
            if (len(cand), cand) > (len(best_local), best_local):
                best_local = cand
        return best_local

    for n in sorted(nodes):
        p = dfs(n, frozenset())
        if (len(p), p) > (len(best), best):
            best = p
    return best


def aggregate(task_kind, records, **kw):
    """Dispatch by gold kind ('set'->L2, 'cluster'->L3, 'chain'->L4). Returns a pred struct comparable
    to a gold_struct via score_structured."""
    if task_kind == "set":
        return {"kind": "set", "items": aggregate_L2(records, kw["target_attribute"])}
    if task_kind == "cluster":
        return {"kind": "cluster", "groups": aggregate_L3(records)}
    if task_kind == "chain":
        return {"kind": "chain", "chain": aggregate_L4(records)}
    raise ValueError(f"unknown task_kind {task_kind}")


# ─────────────────────────── oracle-table construction (rung-2 probe) ───────────────────────────

def oracle_records(row, decoy_labels=None):
    """Build the PERFECT record table directly from a row's gold_struct (+ its doc universe), so the
    oracle-table probe measures ONLY the Python-aggregation+synthesis leg. For enumerable Loong tasks
    this is near-tautological -> confirms aggregation is not the wall."""
    g = row["gold_struct"]
    if g["kind"] == "set":
        recs = [{"label": lab, "attribute": "MATCH", "span": ""} for lab in g["items"]]
        for lab in (decoy_labels or []):
            if norm_title(lab) not in g["items"]:
                recs.append({"label": lab, "attribute": "OTHER", "span": ""})
        return recs, {"target_attribute": "MATCH"}
    if g["kind"] == "cluster":
        recs = [{"member": m, "category": cat, "span": ""}
                for cat, members in g["groups"].items() for m in members]
        return recs, {}
    if g["kind"] == "chain":
        ch = g["chain"]
        recs = [{"src": ch[i], "dst": ch[i + 1], "span": ""} for i in range(len(ch) - 1)]
        return recs, {}
    raise ValueError(g["kind"])


# ─────────────────────────── judge-free structured metrics (co-primary) ───────────────────────────

def _prf(pred: set, gold: set):
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def set_f1(pred: set, gold: set):
    return _prf(set(pred), set(gold))[2]


def _chain_score(pred: tuple, gold: tuple):
    """Ordered-chain score: exact match -> 1.0; else longest-common-PREFIX credit / len(gold)."""
    if tuple(pred) == tuple(gold):
        return 1.0
    if not gold:
        return 1.0 if not pred else 0.0
    k = 0
    for a, b in zip(pred, gold):
        if a == b:
            k += 1
        else:
            break
    return k / len(gold)


def score_structured(pred, gold):
    """The co-primary judge-free score in [0,1] for a single item. Requires matching kinds."""
    assert pred["kind"] == gold["kind"], (pred["kind"], gold["kind"])
    k = gold["kind"]
    if k == "set":
        return set_f1(pred["items"], gold["items"])
    if k == "cluster":
        gt = {(c, m) for c, ms in gold["groups"].items() for m in ms}
        pt = {(c, m) for c, ms in pred["groups"].items() for m in ms}
        return set_f1(pt, gt)
    if k == "chain":
        return _chain_score(pred["chain"], gold["chain"])
    raise ValueError(k)


# ─────────────────────────── decomposed mechanism checks (extraction smoke) ───────────────────────────

def _gold_elements(gold):
    k = gold["kind"]
    if k == "set":
        return set(gold["items"])
    if k == "cluster":
        return {m for ms in gold["groups"].values() for m in ms}
    if k == "chain":
        return set(gold["chain"])
    raise ValueError(k)


def _record_touches(rec, elem):
    if "label" in rec:
        return norm_title(rec["label"]) == elem
    if "member" in rec:
        return norm_title(rec["member"]) == elem
    return elem in (norm_title(rec.get("src", "")), norm_title(rec.get("dst", "")))


def record_recall(records, gold):
    """Fraction of gold answer elements with >=1 matching extracted record (Fable mechanism leg i)."""
    elems = _gold_elements(gold)
    if not elems:
        return 1.0
    hit = sum(1 for e in elems if any(_record_touches(r, e) for r in records))
    return hit / len(elems)


def typing_accuracy(records, gold, target_attribute=None):
    """On records that touch a gold element, does the typed field agree with gold (Fable leg ii)?
    L2:      predicted_match=(attribute==target) must equal true_match=(label in gold).
    L3:      member's assigned category must match its gold category (the typing hole Fable flagged).
    L4:      an edge must appear (same direction) among the gold chain edges."""
    k = gold["kind"]
    if k == "set":
        tgt = norm_title(target_attribute) if target_attribute is not None else "match"
        goldset = set(gold["items"])
        rel = [r for r in records if norm_title(r["label"]) in goldset]
        if not rel:
            return 0.0
        return sum(1 for r in rel if norm_title(r.get("attribute", "")) == tgt) / len(rel)
    if k == "cluster":
        # gold member -> category map (a member appears in exactly one gold category in these tasks)
        gold_cat = {m: c for c, ms in gold["groups"].items() for m in ms}
        rel = [r for r in records if norm_title(r.get("member", "")) in gold_cat]
        if not rel:
            return 0.0
        return sum(1 for r in rel
                   if norm_title(r.get("category", "")) == gold_cat[norm_title(r["member"])]) / len(rel)
    if k == "chain":
        gold_edges = {(gold["chain"][i], gold["chain"][i + 1]) for i in range(len(gold["chain"]) - 1)}
        elems = _gold_elements(gold)
        rel = [r for r in records if norm_title(r.get("src", "")) in elems or norm_title(r.get("dst", "")) in elems]
        if not rel:
            return 0.0
        return sum(1 for r in rel
                   if (norm_title(r.get("src", "")), norm_title(r.get("dst", ""))) in gold_edges) / len(rel)
    raise ValueError(k)
