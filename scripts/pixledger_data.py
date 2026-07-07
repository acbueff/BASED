"""PIXLEDGER doc loaders — LongDocURL (PRIMARY region-bbox oracle) + MMLongBench-Doc cross-page
(HEADLINE generalization; NO bbox -> flags the manual-label need) + the FROZEN N>=120-or-pool branch
+ the bbox coordinate-frame / render-DPI verification (Fable Q2) + on-load schema verification.

Schemas AUDITED FROM SOURCE 2026-07-07 (dataset viewers, not memory):
  LongDocURL (arXiv:2412.18424, ACL'25; HF dengchao/LongDocURL): per-item fields
    question, answer, question_type ('extract'|'summarize'|'count'|...), task_tag (['Understanding',
    'Reasoning','Locating']), subTask (list, e.g. ["Para_Title_Locating"]), evidence_pages (list of
    page indexes), evidence_sources (['Text','Layout','Figure','Table']), answer_format (['String',
    'Float','Integer','List','None']), detailed_evidences (intermediate results carrying bboxes as
    '<box>(x1, y1, x2, y2)</box>' + page refs), start_end_idx ([start_page,end_page]), images (0-indexed
    page-image paths), total_pages, pdf_path.
  MMLongBench-Doc (arXiv:2407.01523, NeurIPS'24 D&B; HF yubo2333/MMLongBench-Doc): per-item fields
    doc_id, doc_type, question, answer, evidence_pages (list, e.g. [19,20]), evidence_sources (['Chart']|
    ['Table']|['Pure-text (Plain-text)']|['Figure']|['Generalized-text (Layout)']), answer_format (Str|
    Int|Float|List|None). NO within-page bbox -> its P0 oracle needs a pre-registered MANUAL gold-value
    labeling step (flagged, not silently faked).

SCOPE (pre-registered, pixledger_frozen_meta.json): in = cross-page NUMERIC aggregation over TEXT-RENDERED
TABLES (+ supporting text). OUT = charts + pure figure/image evidence (the OCR literal channel has nothing
to match). CHART/FIGURE evidence rows are EXCLUDED from the in-scope subset and reported separately.
"""
from __future__ import annotations
import ast
import json
import re

import pixledger_core as P

# ─────────────────────────── evidence-source scoping (charts OUT) ───────────────────────────

# normalized source tokens that count as TEXT-RENDERED-TABLE-compatible (the OCR literal channel applies)
_TABLE_TEXT_SOURCES = {"table", "text", "pure-text (plain-text)", "pure-text", "plain-text",
                       "generalized-text (layout)", "layout", "generalized-text"}
_CHART_FIGURE_SOURCES = {"chart", "figure", "image"}


def _norm_source(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _sources_list(raw):
    """evidence_sources ships either as a real list or a stringified list ("['Chart']"). Return a list."""
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            v = ast.literal_eval(raw)
            return [str(x) for x in v] if isinstance(v, list) else [raw]
        except (ValueError, SyntaxError):
            return [raw]
    return []


def _pages_list(raw):
    """evidence_pages ships as a list or stringified list ("[19, 20]"). Return a list of ints."""
    if isinstance(raw, list):
        out = raw
    elif isinstance(raw, str):
        try:
            out = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out = re.findall(r"-?\d+", raw)
    else:
        out = []
    res = []
    for x in (out if isinstance(out, list) else [out]):
        try:
            res.append(int(x))
        except (ValueError, TypeError):
            pass
    return res


def is_table_text_only(sources):
    """True iff EVERY evidence source is table/text (no chart/figure) -> the dual-channel applies.
    An item with ANY chart/figure evidence is out of the pre-registered headline scope."""
    norm = [_norm_source(s) for s in sources]
    if not norm:
        return False
    if any(s in _CHART_FIGURE_SOURCES for s in norm):
        return False
    return all(s in _TABLE_TEXT_SOURCES for s in norm)


# ─────────────────────────── bbox parsing + coordinate-frame / DPI check (Fable Q2) ───────────────────────────

_BOX = re.compile(r"<box>\s*\(?\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)?\s*</box>")


def parse_boxes(detailed_evidences):
    """Extract every '<box>(x1,y1,x2,y2)</box>' from LongDocURL detailed_evidences (a list of dicts and/or
    strings). Returns a list of (page_or_None, [x1,y1,x2,y2]). Robust to the field being a str, a list of
    strings, or a list of {'evidence_content'/'content'/... : str, 'page'/'evidence_page': int} dicts."""
    out = []

    def scan(text, page):
        for m in _BOX.finditer(text or ""):
            out.append((page, [float(m.group(i)) for i in range(1, 5)]))

    items = detailed_evidences if isinstance(detailed_evidences, list) else [detailed_evidences]
    for it in items:
        if isinstance(it, dict):
            page = it.get("page") or it.get("evidence_page") or it.get("page_idx")
            blob = " ".join(str(v) for v in it.values())
            scan(blob, page)
        else:
            scan(str(it), None)
    return out


def detect_bbox_frame(boxes, tol=1e-6):
    """Fable Q2 — infer the bbox COORDINATE FRAME so a frame/DPI mismatch cannot silently corrupt the
    oracle AND the citation product. Returns one of:
      'normalized_unit'  all coords in [0,1]              (fractions of page W/H)
      'normalized_1000'  all coords in [0,1000], some >1  (Qwen/InternVL 0-1000 convention)
      'pixel'            some coord > 1000                 (absolute pixels -> MUST know render DPI to score)
      'empty'            no boxes
      'degenerate'       x2<=x1 or y2<=y1 present, or negative coords -> refuse to score
    P-P01 MUST assert the detected frame matches the render pipeline BEFORE scoring pixel-span citations."""
    if not boxes:
        return "empty"
    coords = [c for _, b in boxes for c in b]
    if any(c < -tol for c in coords):
        return "degenerate"
    for _, (x1, y1, x2, y2) in boxes:
        if x2 <= x1 + tol or y2 <= y1 + tol:
            return "degenerate"
    mx = max(coords)
    if mx <= 1.0 + tol:
        return "normalized_unit"
    if mx <= 1000.0 + tol:
        return "normalized_1000"
    return "pixel"


# ─────────────────────────── gold-record construction (for the P0 oracle) ───────────────────────────

def _num_records_from_detailed(detailed_evidences, pages):
    """Best-effort gold NUMERIC records from detailed_evidences: one record per box-or-line that carries a
    number. `key` is the nearest label-ish token; `value` the parsed number; `span` the raw text. Falls back
    to page-only records when no box is present. This is the annotation-optimistic gold table the oracle
    aggregates (an UPPER BOUND; P-P01 should spot-check a sample of these values vs the rendered page)."""
    recs = []
    items = detailed_evidences if isinstance(detailed_evidences, list) else [detailed_evidences]
    for it in items:
        if isinstance(it, dict):
            page = it.get("page") or it.get("evidence_page") or (pages[0] if pages else None)
            boxes = parse_boxes(it)
            text = " ".join(str(v) for v in it.values())
        else:
            page, text = (pages[0] if pages else None), str(it)
            boxes = parse_boxes(it)
        # strip the <box>(...)</box> tags BEFORE harvesting numbers so the bbox COORDINATES are never
        # mistaken for table VALUES (they are geometry, not data).
        text = _BOX.sub(" ", text)
        # harvest a number only at a non-alphanumeric boundary so label-embedded digits ("Q1","H2","FY24")
        # are NOT mistaken for data values; the preceding <=40 non-digit chars are the record's key.
        for m in re.finditer(r"([^\d\n]{0,40}?)(?<![A-Za-z0-9])([-+]?\d[\d,]*\.?\d*)", text):
            label, num = m.group(1), m.group(2)
            v = P.parse_number(num)
            if v is None:
                continue
            # span = the verbatim label+value literal (a contextful pixel-span CITATION, not a bare digit)
            span = re.sub(r"\s+", " ", m.group(0)).strip()
            recs.append({"page": page, "bbox": (boxes[0][1] if boxes else None),
                         "source": "Table", "key": P.norm_key(label) or None,
                         "value": v, "span": span})
    return recs


# ─────────────────────────── LongDocURL loader (PRIMARY oracle benchmark) ───────────────────────────

def load_longdocurl(path, in_scope_only=False):
    """Load LongDocURL (JSON list or JSONL). Each row gains:
        sources (list), pages (list[int]), is_multi_page (len(pages)>1 OR start_end_idx spans >1),
        is_cross_element (>=2 distinct evidence source types), table_text_only (charts excluded),
        op (derived aggregation tag or None), gold_records (numeric records for the oracle),
        is_in_scope (multi-page AND table/text-only AND numeric-derivable-op AND >=1 gold record).
    Returns (rows, stats). stats reports drops/scoping by (task_tag, answer_format) -> NO silent caps."""
    raw = _read_json_any(path)
    rows, stats = [], {"n_total": 0, "n_in_scope": 0, "by_task_tag": {}, "by_answer_format": {},
                       "excluded_chart_figure": 0, "excluded_single_page": 0,
                       "excluded_op_undecidable": 0, "excluded_no_gold_record": 0, "bbox_frames": {}}
    box_pool = []
    for r in raw:
        stats["n_total"] += 1
        _bump(stats["by_task_tag"], r.get("task_tag"))
        _bump(stats["by_answer_format"], r.get("answer_format"))
        r["sources"] = _sources_list(r.get("evidence_sources"))
        r["pages"] = _pages_list(r.get("evidence_pages"))
        se = r.get("start_end_idx") or []
        span_pages = (isinstance(se, (list, tuple)) and len(se) == 2 and int(se[1]) > int(se[0]))
        r["is_multi_page"] = (len(r["pages"]) > 1) or bool(span_pages)
        r["is_cross_element"] = len({_norm_source(s) for s in r["sources"]}) >= 2
        r["table_text_only"] = is_table_text_only(r["sources"])
        boxes = parse_boxes(r.get("detailed_evidences"))
        box_pool.extend(boxes)
        r["op"] = P.derive_op(r)
        r["gold_records"] = _num_records_from_detailed(r.get("detailed_evidences"), r["pages"])
        # scope decision (each exclusion is COUNTED)
        in_scope = True
        if not r["table_text_only"]:
            stats["excluded_chart_figure"] += 1; in_scope = False
        if not r["is_multi_page"]:
            stats["excluded_single_page"] += 1; in_scope = False
        if r["op"] is None:
            stats["excluded_op_undecidable"] += 1; in_scope = False
        if not r["gold_records"]:
            stats["excluded_no_gold_record"] += 1; in_scope = False
        r["is_in_scope"] = in_scope
        if in_scope:
            stats["n_in_scope"] += 1
        if in_scope or not in_scope_only:
            rows.append(r)
    frame = detect_bbox_frame(box_pool)
    stats["bbox_frame"] = frame
    stats["bbox_frame_note"] = _FRAME_NOTE.get(frame, "")
    if in_scope_only:
        rows = [r for r in rows if r["is_in_scope"]]
    return rows, stats


_FRAME_NOTE = {
    "normalized_unit": "coords in [0,1]; scale by rendered page W/H to get pixels.",
    "normalized_1000": "0-1000 convention (Qwen/InternVL); scale by W/1000, H/1000. VERIFY vs render DPI.",
    "pixel": "ABSOLUTE PIXELS -> the render DPI MUST match the annotation DPI or oracle+citations corrupt.",
    "degenerate": "DEGENERATE boxes (x2<=x1 / neg) -> DO NOT SCORE citations; investigate parsing.",
    "empty": "no boxes parsed -> LongDocURL detailed_evidences absent/renamed; schema check MUST fail.",
}


# ─────────────────────────── MMLongBench-Doc loader (HEADLINE generalization) ───────────────────────────

def load_mmlongbench(path, cross_page_only=True):
    """Load MMLongBench-Doc (JSON list or JSONL). NO within-page bbox -> every in-scope row is FLAGGED
    needs_manual_label=True (its P0 oracle requires the pre-registered manual gold-value labeling step;
    it is NOT the region oracle). Each row gains: pages, sources, is_cross_page (len(pages)>1),
    table_text_only, op, needs_manual_label. Returns (rows, stats)."""
    raw = _read_json_any(path)
    rows, stats = [], {"n_total": 0, "n_cross_page": 0, "n_cross_page_table_text": 0,
                       "by_answer_format": {}, "needs_manual_label": True,
                       "note": "no bbox in MMLongBench-Doc -> oracle needs a manual gold-value labeling step"}
    for r in raw:
        stats["n_total"] += 1
        _bump(stats["by_answer_format"], r.get("answer_format"))
        r["pages"] = _pages_list(r.get("evidence_pages"))
        r["sources"] = _sources_list(r.get("evidence_sources"))
        r["is_cross_page"] = len(r["pages"]) > 1
        r["table_text_only"] = is_table_text_only(r["sources"])
        r["op"] = P.derive_op(r)
        r["needs_manual_label"] = True          # no bbox -> gold values are not shipped
        r["gold_records"] = []                   # populated only after the manual-label step
        if r["is_cross_page"]:
            stats["n_cross_page"] += 1
            if r["table_text_only"]:
                stats["n_cross_page_table_text"] += 1
        if (not cross_page_only) or r["is_cross_page"]:
            rows.append(r)
    return rows, stats


# ─────────────────────────── the FROZEN N>=120-or-pool branch (Fable BLOCKER-C) ───────────────────────────

N_PRIMARY_MIN = 120


def choose_primary(longdocurl_stats, pool_counts=None):
    """The FROZEN power rule (measured at load, branch taken AUTOMATICALLY — no goalpost move):
      N_in_scope >= 120  -> primary = the LongDocURL multi-page table-numeric subset.
      N_in_scope <  120  -> primary = the POOL {LongDocURL numerical multi-page + LongDocURL Locating
                            cross-element multi-page + DocFinQA} with a benchmark FIXED-EFFECT in the McNemar.
    `pool_counts`: optional {'longdocurl_numeric_mp','locating_cross_mp','docfinqa'} for reporting the pooled N.
    Returns a dict describing the chosen primary + N + whether a benchmark fixed-effect is required."""
    n = longdocurl_stats.get("n_in_scope", 0)
    if n >= N_PRIMARY_MIN:
        return {"primary": "longdocurl_multipage_table_numeric", "N": n, "N_min": N_PRIMARY_MIN,
                "pooled": False, "benchmark_fixed_effect": False,
                "detail": f"N={n} >= {N_PRIMARY_MIN} -> subset is primary (no pooling)."}
    pool = pool_counts or {}
    pooled_N = n + int(pool.get("locating_cross_mp", 0)) + int(pool.get("docfinqa", 0))
    return {"primary": "pool_longdocurl+locating+docfinqa", "N": pooled_N, "N_min": N_PRIMARY_MIN,
            "subset_N": n, "pooled": True, "benchmark_fixed_effect": True,
            "detail": f"subset N={n} < {N_PRIMARY_MIN} -> POOL primary (benchmark fixed-effect required)."}


# ─────────────────────────── on-load schema verification (P1a_schema_verification) ───────────────────────────

_LDU_REQUIRED = ("question", "answer", "task_tag", "evidence_pages", "evidence_sources",
                 "answer_format", "detailed_evidences")
_MMLB_REQUIRED = ("doc_id", "question", "answer", "evidence_pages", "evidence_sources", "answer_format")


def verify_schema(rows, benchmark):
    """Assert the exact evidence-annotation schema on load. LongDocURL MUST carry detailed_evidences (the
    bbox source); MMLongBench-Doc MUST NOT (its absence is WHY the re-anchor happened). Returns a report;
    raises AssertionError on a hard schema violation so a renamed/missing field cannot silently degrade the
    oracle. Empty `rows` returns fields_seen={} (real-data-absent CPU runs check the logic on fixtures)."""
    fields = set()
    for r in rows:
        fields |= set(r.keys())
    rep = {"benchmark": benchmark, "n": len(rows), "fields_seen": sorted(fields)}
    if not rows:
        rep["checked"] = False
        return rep
    req = _LDU_REQUIRED if benchmark == "longdocurl" else _MMLB_REQUIRED
    missing = [f for f in req if f not in fields]
    assert not missing, f"{benchmark}: missing required fields {missing} (schema drift vs source audit)"
    if benchmark == "longdocurl":
        has_box = any(parse_boxes(r.get("detailed_evidences")) for r in rows)
        rep["has_bbox"] = has_box
        assert has_box, "longdocurl: detailed_evidences carry NO <box> — the region-oracle premise fails"
    else:
        rep["has_bbox"] = False    # expected: MMLongBench-Doc ships no bbox
    rep["checked"] = True
    return rep


# ─────────────────────────── io helpers ───────────────────────────

def _read_json_any(path):
    """Read a .json (list) or .jsonl file into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
            return data if isinstance(data, list) else data.get("data", [])
        out = []
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out


def _bump(d, k):
    d[str(k)] = d.get(str(k), 0) + 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--longdocurl", help="path to LongDocURL .json/.jsonl")
    ap.add_argument("--mmlongbench", help="path to MMLongBench-Doc .json/.jsonl")
    a = ap.parse_args()
    if a.longdocurl:
        rows, stats = load_longdocurl(a.longdocurl)
        print("[LongDocURL]", json.dumps(stats, ensure_ascii=False, indent=2))
        print("[schema]", verify_schema(rows, "longdocurl"))
        print("[primary-branch]", choose_primary(stats))
    if a.mmlongbench:
        rows, stats = load_mmlongbench(a.mmlongbench)
        print("[MMLongBench-Doc]", json.dumps(stats, ensure_ascii=False, indent=2))
        print("[schema]", verify_schema(rows, "mmlongbench"))
