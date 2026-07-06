"""Loong benchmark loader + gold-answer parsing + title normalization.

BASED / SCC gate. Loong = arXiv:2406.17419 (EMNLP 2024), repo MozerWang/Loong, data/loong.jsonl.
Schema (audited from source 2026-07-06): level, set, length, type, language, question, instruction,
prompt_template, doc(list of filenames), answer, shuffle_doc, id.

Exhaustive subtasks IN SCOPE (SCC's target family): L2 Comparison / L3 Clustering / L4 Chain.
L1 Spotlight (single-doc locating) is EXCLUDED (retrieval can win, not exhaustive).

Gold `answer` format (audited from real data):
  L2 Comparison  -> str, comma-separated doc labels e.g. '《判决文书6》，《判决文书8》'   -> SET of labels
  L3 Clustering  -> dict {'Reference':[...], 'Citation':[...]}                        -> two enumerable lists
  L4 Chain       -> list of titles (longest citation chain)                           -> ordered list

The official Loong scoring is LLM-judge ONLY. This module builds the JUDGE-FREE structured gold that
BASED's co-primary metric + the mechanism leg + the verdict tree run on (see scc_core.py).
"""
from __future__ import annotations
import json, re, os

LEVEL_NAME = {1: "Spotlight", 2: "Comparison", 3: "Clustering", 4: "Chain"}
EXHAUSTIVE_LEVELS = (2, 3, 4)

# comma variants seen in Loong gold (CJK fullwidth comma + ASCII)
_COMMA_SPLIT = re.compile(r"[,，、]")


def norm_title(s: str) -> str:
    """Normalize a doc title / paper title / positional label for set matching.
    Strips leading markdown header markers ('# '), surrounding whitespace, and collapses internal
    whitespace; casefolds. Positional labels like '《判决文书6》' are preserved modulo whitespace."""
    if s is None:
        return ""
    s = str(s)
    s = s.lstrip("#").strip()
    s = re.sub(r"\s+", " ", s)
    return s.casefold()


def parse_gold(row: dict):
    """Return structured, judge-free gold for a Loong row, keyed by level.
    L2 -> {'kind':'set',   'items': frozenset(labels)}
    L3 -> {'kind':'cluster','reference': frozenset, 'citation': frozenset}
    L4 -> {'kind':'chain',  'chain': tuple(titles)}   (order-significant)
    Raises ValueError on an unparseable/out-of-scope level."""
    lvl = int(row["level"])
    ans = row["answer"]
    if lvl == 2:
        if not isinstance(ans, str):
            raise ValueError(f"L2 answer expected str, got {type(ans).__name__}")
        items = frozenset(norm_title(x) for x in _COMMA_SPLIT.split(ans) if x.strip())
        return {"kind": "set", "items": items}
    if lvl == 3:
        # L3 Clustering is UNIFORMLY a {category -> [members]} map (audited 2026-07-06):
        #   paper        -> {'Reference':[titles], 'Citation':[titles]}  (a 2-category special case)
        #   financial/legal -> {'<class-name>':[doc labels], ...}        (classify-and-group)
        if not isinstance(ans, dict):
            raise ValueError(f"L3 answer expected dict, got {type(ans).__name__}")
        groups = {}
        for cat, members in ans.items():
            if not isinstance(members, list):
                raise ValueError(f"L3 category '{cat}' value is {type(members).__name__}, expected list")
            groups[norm_title(cat)] = frozenset(norm_title(m) for m in members if str(m).strip())
        if sum(len(v) for v in groups.values()) == 0:
            raise ValueError("L3 gold has no members in any category (degenerate)")
        return {"kind": "cluster", "groups": groups}
    if lvl == 4:
        if not isinstance(ans, list):
            raise ValueError(f"L4 answer expected list, got {type(ans).__name__}")
        return {"kind": "chain", "chain": tuple(norm_title(x) for x in ans if str(x).strip())}
    raise ValueError(f"level {lvl} ({LEVEL_NAME.get(lvl,'?')}) is out of SCC scope")


# The clean JUDGE-FREE structured-gold subset (audited 2026-07-06): parse_gold succeeds ONLY on these.
# Loong's Chain (L4) gold is HETEROGENEOUS by domain — only `paper` is a citation-chain list; L4-legal
# is a doc->ranking dict and L4-financial is free text (both need the LLM judge, not string-checking).
# L2-financial has 7 value-list answers (a compute-and-list flavor). NOT silently swept: load_loong
# reports every drop by (level, type) so the scoping stays explicit ("no silent caps").
STRUCTURED_SUBSET = {
    2: "str comma-list of doc labels (Comparison)",
    3: "dict {category->[members]} map (Clustering, all domains: paper=Reference/Citation, fin/legal=class map)",
    4: "list citation chain (Chain, `paper` domain only)",
}


def load_loong(path: str, levels=EXHAUSTIVE_LEVELS, langs=None, types=None):
    """Load Loong rows filtered to the in-scope exhaustive levels (default L2/L3/L4), keeping only rows
    with a parseable judge-free structured gold. Each kept row gains 'gold_struct'. The returned stats
    dict reports every drop by (level, type) + reason so the structured-metric scoping is transparent."""
    rows = []
    dropped = {}   # "level/type" -> count
    drop_reasons = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if int(r.get("level", 0)) not in levels:
                continue
            if langs and r.get("language") not in langs:
                continue
            if types and r.get("type") not in types:
                continue
            try:
                r["gold_struct"] = parse_gold(r)
            except (ValueError, KeyError) as e:
                key = f"L{r.get('level')}/{r.get('type')}"
                dropped[key] = dropped.get(key, 0) + 1
                drop_reasons.setdefault(key, str(e)[:80])
                continue
            rows.append(r)
    stats = {"n": len(rows), "skipped": sum(dropped.values()),
             "by_level": {}, "by_set": {}, "by_lang": {}, "by_type": {},
             "dropped_by_level_type": dropped, "drop_reasons": drop_reasons}
    for r in rows:
        for k, fld in (("by_level", "level"), ("by_set", "set"),
                       ("by_lang", "language"), ("by_type", "type")):
            stats[k][r.get(fld)] = stats[k].get(r.get(fld), 0) + 1
    return rows, stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="loong.jsonl")
    a = ap.parse_args()
    rows, stats = load_loong(a.path)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    for r in rows[:2]:
        print(LEVEL_NAME[int(r["level"])], "->", r["gold_struct"])
