"""Loong context assembly — faithful re-implementation of MozerWang/Loong src/utils/prompt.py
(get_content / get_doc_str / get_generate_prompt), verified against source 2026-07-06.

Wrapping per domain (verbatim from Loong):
  financial: file glob '*2024-{name}*.txt' (lvl!=4) / '*{name}*.txt' (lvl4); label '《{stem.split("-")[-1]}》'
  paper:     read .md; label = first line stripped of '#'; wrap '{title}\n{content}\n\n'
  legal:     legal.json[name] -> content(+result unless the special L4 instruction); label '《判决文书{idx+1}》'
             where idx = position in item['doc']  (=> the gold label maps to item['doc'][idx], NOT context order)

Loong shuffles the doc order with an UNSEEDED random.shuffle (lost-in-the-middle position only; labels are
fixed to item['doc'] order). We present in item['doc'] order (deterministic) — a documented simplification
that does NOT affect the gold->label mapping or the structured metric. Loong also DROPS docs that would
exceed max_length; we instead FILTER to instances that fully fit the reader window (clean full-context floor)
and record what was excluded.
"""
from __future__ import annotations
import glob
import json
import os
from pathlib import Path

_LEGAL_CACHE = {}


def _legal_json(doc_root, dtype="legal"):
    p = str(Path(doc_root) / dtype / "legal.json")
    if p not in _LEGAL_CACHE:
        with open(p) as f:
            _LEGAL_CACHE[p] = json.load(f)
    return _LEGAL_CACHE[p]


def doc_content(row, doc_name, idx, doc_root):
    """Return the wrapped content string for one doc, matching Loong's get_content."""
    dtype, dlevel = row["type"], int(row["level"])
    base = Path(doc_root) / dtype
    if dtype == "financial":
        pat = f"{base}/*2024-{doc_name}*.txt" if dlevel != 4 else f"{base}/*{doc_name}*.txt"
        hits = glob.glob(pat)
        if not hits:
            raise FileNotFoundError(pat)
        f = hits[0]
        with open(f) as fh:
            label = Path(f).stem.split("-")[-1]
            return f"《{label}》\n" + fh.read() + "\n\n"
    if dtype == "paper":
        with open(base / doc_name) as fh:
            content = fh.read()
        title = content.split("\n", 1)[0].strip("#").strip()
        return f"{title}\n" + content + "\n\n"
    if dtype == "legal":
        lj = _legal_json(doc_root)
        entry = lj[doc_name]
        special_l4 = dlevel == 4 and ("阅读以上判决文书，我将给你若干份判决结果：" in row.get("instruction", ""))
        content = entry["content"] if special_l4 else entry["content"] + entry["result"]
        return f"《判决文书{idx + 1}》\n" + content + "\n\n"
    raise ValueError(f"bad doc_type {dtype}")


def assemble_docs_str(row, doc_root):
    """Concatenate all docs for a row (item['doc'] order, deterministic)."""
    parts = [doc_content(row, dn, i, doc_root) for i, dn in enumerate(row["doc"])]
    return "".join(parts)


def build_prompt(row, doc_root, docs_str=None):
    """Fill the per-instance prompt_template ({question}/{instruction}/{docs}) as Loong does."""
    pt = row["prompt_template"].replace("{question}", row.get("question", "")) \
                              .replace("{instruction}", row.get("instruction", ""))
    if docs_str is None:
        docs_str = assemble_docs_str(row, doc_root)
    return pt.replace("{docs}", docs_str)


# ─────────────────────────── uniform per-task answer schema (Fable de-fang) ───────────────────────────

_L3_PAPER = ('Return ONLY a JSON object {"groups": {"Reference": [...], "Citation": [...]}} using exact paper '
             'titles as they appear. Reference = papers the target references; Citation = papers that cite '
             'the target. No other text.')
_L3_CLASSIFY = ('Return ONLY a JSON object {"groups": {"<category>": ["<doc label>", ...], ...}} assigning EVERY '
                'document to its category using the exact category names from the instruction and the exact '
                'document labels as they appear. No other text.')
SCHEMA_INSTRUCTION = {
    2: ('Return ONLY a JSON object of the form {"titles": ["<title-or-label>", ...]} listing EVERY document '
        'that satisfies the question. Use the exact document labels/titles as they appear. No other text.'),
    4: ('Return ONLY a JSON object {"chain": ["<title>", ...]} giving the ordered chain. Use exact titles. '
        'No other text.'),
}


def l3_schema_instruction(row):
    return _L3_PAPER if row.get("type") == "paper" else _L3_CLASSIFY


def scored_prompt(row, doc_root, docs_str=None, closed_book=False):
    """The reader prompt for an arm: Loong prompt + the uniform-JSON-schema instruction (so every arm is
    scored by the same judge-free structured metric and the panel is not penalized for chattiness)."""
    lvl = int(row["level"])
    schema = l3_schema_instruction(row) if lvl == 3 else SCHEMA_INSTRUCTION[lvl]
    if closed_book:
        base = (row["prompt_template"].replace("{question}", row.get("question", ""))
                .replace("{instruction}", row.get("instruction", "")).replace("{docs}", "[NO DOCUMENTS PROVIDED]"))
    else:
        base = build_prompt(row, doc_root, docs_str)
    return base + "\n\n" + schema
