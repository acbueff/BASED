"""PIXLEDGER core: numeric-record schema, deterministic Python cross-page aggregators, gold-region
oracle-table construction, the dual-channel (OCR x VLM) record GATE, and the judge-free P1 metrics
(precision / recall / yield / question-level + the pre-registered error-correlation instrument).

PIXLEDGER lane (pixledger_frozen_meta.json, FROZEN sha256 9962656b...). This module is the analogue of
scc_core.py for the DOCUMENT lane and REUSES scc_core primitives where the semantics coincide (set P/R via
scc_core._prf; the record->Python-aggregation crux pattern). Everything here is CPU-testable, torch-free,
and self-tested; the models that PRODUCE the records (OCR engine + 7-8B VLM) are mocked in the harness and
only loaded on GPU at P-P01.

The crux (mirrors SCC): cross-page numeric aggregation over a TYPED record table is a deterministic Python
op, so if the oracle-table probe (perfect gold-region records -> Python -> answer) reproduces the gold, the
composition wall is bypassed and the residual is EXTRACTION at 0.95 precision (the P1 SCC-gate, the modal
death). Scope is PRE-REGISTERED to text-rendered TABLES (+ supporting text); CHARTS/figures are excluded
(the OCR literal channel has nothing to match -> the dual-channel collapses to a single fallible perception).

PIXLEDGER numeric-record schema (one typed cell/fact per gold region):
  {"page": <int, 1-based JSON page>, "bbox": [x1,y1,x2,y2]|None, "source": "Table"|"Text"|...,
   "key": <row/column/entity label, str>, "value": <float|None>, "span": <verbatim OCR literal, str>}
aggregation = a deterministic op (SUM/DIFF/MAX/MIN/MEAN/COUNT/COMPARE/LOOKUP) over the value column,
optionally argmax-ing the `key` column (for "which X is largest" String answers).

All keys/labels are compared under scc_core-style casefold+whitespace normalization (norm_key).
"""
from __future__ import annotations
import re
from collections import defaultdict

import scc_core as C          # REUSE: _prf (set P/R/F1) + the record->aggregation crux discipline
from loong_common import norm_title as _norm  # REUSE: title/label normalization


# ─────────────────────────── normalization + numeric parsing ───────────────────────────

def norm_key(s) -> str:
    """Normalize a row/column/entity key for matching (casefold + collapse whitespace; drop trailing
    ':' and surrounding brackets). Reuses loong_common.norm_title for the whitespace/case discipline."""
    if s is None:
        return ""
    return _norm(str(s).strip().strip(":：").strip("《》[]()"))


_NUM = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d*\.?\d+")
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6,
          "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12}


def parse_number(s):
    """Extract the leading numeric value from a string, tolerating $, commas, %, and a magnitude word
    (million/billion/k). Percent is kept in its literal representation (5% -> 5.0) so pred and gold are
    compared on the SAME scale. Returns float or None if no number is present."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s).strip()
    m = _NUM.search(t.replace(",", "") if re.search(r"\d,\d{3}", t) else t)
    if not m:
        return None
    val = float(m.group().replace(",", ""))
    tail = t[m.end():].lower()
    for word, mult in _SCALE.items():
        if re.search(rf"\b{word}\b", tail) or (word in ("k", "m", "b") and tail[:1] == word):
            val *= mult
            break
    return val


def numeric_match(pred, gold, rel_tol=1e-2, abs_tol=1e-6):
    """True if pred and gold denote the same answer. Numeric path: relative OR absolute tolerance (so
    0 and small counts match cleanly). Falls back to normalized string equality when either side is not
    numeric (e.g. a COMPARE answer that is a row LABEL)."""
    pg, gg = parse_number(pred), parse_number(gold)
    if pg is not None and gg is not None:
        return abs(pg - gg) <= max(rel_tol * abs(gg), abs_tol)
    return norm_key(pred) == norm_key(gold) and norm_key(pred) != ""


def numeric_agree(a, b, rel_tol=1e-2, abs_tol=1e-6):
    """The two INDEPENDENT channels (OCR literal vs VLM binding) agree on a value (for the record gate)."""
    pa, pb = parse_number(a), parse_number(b)
    if pa is None or pb is None:
        return False
    return abs(pa - pb) <= max(rel_tol * abs(pb), abs_tol)


# ─────────────────────────── deterministic cross-page aggregators (the crux) ───────────────────────────

OPS = ("SUM", "MEAN", "MAX", "MIN", "DIFF", "COUNT", "COMPARE_MAX", "COMPARE_MIN", "LOOKUP")


def aggregate_numeric(op, records, key=None):
    """Apply a deterministic Python op to the value column of `records` (optionally filtered to `key`).
    Returns a scalar (float) for value ops, or a row LABEL (str) for COMPARE_* argmax ops. Cross-page is
    implicit: records may come from any page — Python does not care. Raises on an unknown op."""
    if op not in OPS:
        raise ValueError(f"unknown op {op!r} (known: {OPS})")
    recs = [r for r in records if r.get("value") is not None
            and (key is None or norm_key(r.get("key")) == norm_key(key))]
    vals = [float(r["value"]) for r in recs]
    if op == "COUNT":
        # COUNT is over records, not values -> count all matching records (a present record counts even
        # if its numeric value is None), so recompute the record set without the value filter.
        cnt = [r for r in records if key is None or norm_key(r.get("key")) == norm_key(key)]
        return float(len(cnt))
    if not vals:
        return None
    if op == "SUM":
        return sum(vals)
    if op == "MEAN":
        return sum(vals) / len(vals)
    if op == "MAX":
        return max(vals)
    if op == "MIN":
        return min(vals)
    if op == "DIFF":
        return max(vals) - min(vals)   # magnitude of the pairwise/extreme difference
    if op in ("COMPARE_MAX", "COMPARE_MIN"):
        pick = max if op == "COMPARE_MAX" else min
        best = pick(recs, key=lambda r: float(r["value"]))
        return best.get("key")
    if op == "LOOKUP":
        return vals[0]
    raise ValueError(op)   # unreachable


# ─────────────────────────── op derivation (best-effort; UNKNOWN -> out of scope) ───────────────────────────

_OP_CUES = [
    ("COUNT",       (r"\bhow many\b", r"\bnumber of\b", r"\bcount\b")),
    ("SUM",         (r"\btotal\b", r"\bsum\b", r"\bcombined\b", r"\baltogether\b", r"\bin total\b")),
    ("MEAN",        (r"\baverage\b", r"\bmean\b", r"\bper year on average\b")),
    ("DIFF",        (r"\bdifference\b", r"\bhow much (more|less|higher|lower)\b", r"\bincrease\b",
                     r"\bdecrease\b", r"\bchange\b", r"\bgap\b", r"\bmore than\b", r"\bless than\b")),
    ("MAXMIN_HI",   (r"\b(highest|largest|greatest|maximum|most|top)\b",)),
    ("MAXMIN_LO",   (r"\b(lowest|smallest|least|minimum|fewest)\b",)),
]


def derive_op(row):
    """Best-effort op tag from the question text + answer_format. Returns an op in OPS, or None if the
    question's aggregation is not confidently derivable (those items are reported and EXCLUDED from the
    in-scope numeric subset — never silently swept; the oracle is thus an honest UPPER BOUND over
    derivable-op items). answer_format decides value-op vs argmax-label for max/min questions."""
    q = (row.get("question") or "").lower()
    fmt = (row.get("answer_format") or "").lower()
    numeric_fmt = fmt in ("float", "integer", "int")
    for tag, pats in _OP_CUES:
        if any(re.search(p, q) for p in pats):
            if tag == "COUNT":
                return "COUNT"
            if tag in ("SUM", "MEAN", "DIFF"):
                return tag
            if tag == "MAXMIN_HI":
                return "MAX" if numeric_fmt else "COMPARE_MAX"
            if tag == "MAXMIN_LO":
                return "MIN" if numeric_fmt else "COMPARE_MIN"
    # single numeric fact with one evidence region -> a LOOKUP (still an executable, verifiable record)
    if numeric_fmt and len(row.get("evidence_pages") or []) >= 1:
        return "LOOKUP"
    return None


# ─────────────────────────── oracle-table construction (P0 probe) ───────────────────────────

def oracle_answer(row):
    """The P0 oracle: build the PERFECT record table from the row's gold regions, run the derived op in
    Python, and return the predicted answer. Measures ONLY the aggregation+synthesis leg (the crux). Returns
    (pred_answer, op) or (None, op) if op/records are insufficient. UPPER BOUND: gold regions are annotation-
    optimistic AND (LongDocURL) pipeline-extracted, so a P0 pass is a ceiling, not the decisive number (P3 is)."""
    op = row.get("op") or derive_op(row)
    recs = row.get("gold_records") or []
    if op is None or not recs:
        return None, op
    return aggregate_numeric(op, recs), op


# ─────────────────────────── the dual-channel (OCR x VLM) record GATE ───────────────────────────

def _norm_ws(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip("'\"“”‘’ .…")


def span_verified(span, region_text, min_len=6):
    """A verbatim OCR literal is grounded iff (normalized) it is a contiguous substring of the region's
    text. Empty/too-short spans do NOT verify (mirrors scc_extract._span_verified). This is the machine-
    verified PIXEL-SPAN citation check reduced to text; the geometric bbox check lives in pixledger_data."""
    s = _norm_ws(span)
    if len(s) < min_len:
        return False
    return s in _norm_ws(region_text)


def dual_channel_accept(ocr, vlm, region_text=None, rel_tol=1e-2):
    """Per-record ACCEPT/REJECT gate (the novel core): accept a typed record ONLY IF the two INDEPENDENT
    channels AGREE — the OCR literal value and the VLM-bound value must numerically agree AND (if region
    text is supplied) the OCR span must be grounded in the region. Disagreement -> REJECT (abstain).
    Returns True to accept. `ocr`/`vlm` are dicts with at least a "value"; vlm additionally carries "key"."""
    if not ocr or not vlm:
        return False
    if not numeric_agree(ocr.get("value"), vlm.get("value"), rel_tol):
        return False
    if region_text is not None and not span_verified(ocr.get("span", ""), region_text):
        return False
    return True


def build_record(ocr, vlm):
    """Fuse the two agreeing channels into one accepted typed record (VLM supplies the key/binding; OCR
    supplies the machine-verified literal + span). Call only after dual_channel_accept returned True."""
    return {"page": vlm.get("page", ocr.get("page")), "bbox": vlm.get("bbox"),
            "source": vlm.get("source", "Table"), "key": vlm.get("key"),
            "value": parse_number(ocr.get("value")), "span": ocr.get("span", "")}


# ─────────────────────────── judge-free P1 metrics (precision / recall / yield / question-level) ─────────

def _match_record(rec, gold_records, rel_tol):
    """A record is CORRECT iff some gold record shares its (normalized) key AND numerically-agreeing value.
    When keys are absent on both sides, fall back to value+page agreement."""
    for g in gold_records:
        k_ok = (norm_key(rec.get("key")) == norm_key(g.get("key"))) if (rec.get("key") or g.get("key")) \
            else (rec.get("page") == g.get("page"))
        if k_ok and numeric_agree(rec.get("value"), g.get("value"), rel_tol):
            return True
    return False


def record_pr(accepted, gold_records, rel_tol=1e-2, match_fn=None):
    """Per-record PRECISION and RECALL for one question (P1 legs). precision = correct accepted / accepted;
    recall = gold records covered by >=1 correct accepted / gold. Uses scc_core._prf on the matched sets so
    the set arithmetic is shared with the SCC lane. `match_fn(rec, gold_records, rel_tol)->bool` overrides
    the default (key+value) matcher — DocFinQA passes a VALUE-based matcher (its gold keys are program
    variable names an extractor cannot be expected to reproduce; the record IS its numeric operand value)."""
    mf = match_fn or _match_record
    if not accepted and not gold_records:
        return 1.0, 1.0
    correct = [r for r in accepted if mf(r, gold_records, rel_tol)]
    precision = (len(correct) / len(accepted)) if accepted else 0.0
    covered = sum(1 for g in gold_records
                  if any(mf(r, [g], rel_tol) for r in correct))
    recall = (covered / len(gold_records)) if gold_records else 1.0
    return precision, recall


def question_correct(accepted, row, rel_tol=1e-2, match_fn=None):
    """A question is CORRECT iff ALL its gold records are present (recall==1) AND correct (precision==1)
    AND the Python-aggregated answer over the accepted records matches gold (the decisive question-level
    gate, frozen >=0.80). Abstention/missing records => NOT correct (Fable BLOCKER-A: abstention=WRONG)."""
    gold_records = row.get("gold_records") or []
    op = row.get("op") or derive_op(row)
    p, r = record_pr(accepted, gold_records, rel_tol, match_fn=match_fn)
    if r < 1.0 - 1e-9 or p < 1.0 - 1e-9:
        return False
    if op is None:
        return False
    pred = aggregate_numeric(op, accepted)
    return numeric_match(pred, row.get("answer"), rel_tol)


def summarize_p1(per_question, rel_tol=1e-2, band=0.03, match_fn=None, qcorrect_fn=None):
    """Aggregate per-question extraction results into the four FROZEN P1 legs + the pre-registered
    error-correlation instrument.

    `match_fn(rec, gold_records, rel_tol)->bool` and `qcorrect_fn(accepted, row, rel_tol)->bool` override
    the default (key+value) matcher and the default question-level check. The DocFinQA substrate injects a
    VALUE-based matcher + a program-re-execution question check (gold keys = program var names; the gold
    "region" is the numeric operand). Defaults preserve the LongDocURL/region behaviour exactly.

    `per_question`: list of dicts {"accepted": [records], "row": row, "attempted": <int regions probed>}.
      - precision  = pooled correct accepted / all accepted        (>=0.95 claim-integrity gate)
      - recall     = pooled covered gold / all gold                 (>=0.90; Fable BLOCKER-2)
      - yield_     = questions that emitted >=1 accepted record / all questions   (>=0.70)
      - question_level = questions correct / all questions          (>=0.80 DECISIVE gate)
    Error-correlation (Fable red-team): at independent 0.95x0.90 per-record errors, question-level ~0.73
    at k=2 and ~0.63 at k=3 (BELOW 0.80) -> P1 passes ONLY if within-question errors CLUSTER. We report
    the OBSERVED question-level vs an INDEPENDENT-error prediction (pooled per-record accuracy ^ k),
    the mean k, and a flag for whether errors are correlated enough for the 0.80 gate to be reachable."""
    mf = match_fn or _match_record
    qf = qcorrect_fn or question_correct
    n = len(per_question)
    all_acc, all_gold_hit, tot_gold, tot_acc = 0, 0, 0, 0
    q_yield, q_correct, ks, per_rec_correct = 0, 0, [], []
    for pq in per_question:
        acc = pq["accepted"]; row = pq["row"]; gold = row.get("gold_records") or []
        correct = [r for r in acc if mf(r, gold, rel_tol)]
        tot_acc += len(acc); all_acc += len(correct)
        covered = sum(1 for g in gold if any(mf(r, [g], rel_tol) for r in correct))
        tot_gold += len(gold); all_gold_hit += covered
        ks.append(len(gold))
        for g in gold:                      # per-record correctness stream (for the independent-error model)
            per_rec_correct.append(1 if any(mf(r, [g], rel_tol) for r in correct) else 0)
        if len(acc) > 0:
            q_yield += 1
        if qf(acc, row, rel_tol):
            q_correct += 1
    precision = (all_acc / tot_acc) if tot_acc else (1.0 if tot_gold == 0 else 0.0)
    recall = (all_gold_hit / tot_gold) if tot_gold else 1.0
    yield_ = (q_yield / n) if n else 0.0
    question_level = (q_correct / n) if n else 0.0
    p_rec = (sum(per_rec_correct) / len(per_rec_correct)) if per_rec_correct else 0.0
    mean_k = (sum(ks) / len(ks)) if ks else 0.0
    # independent-error prediction: per question, prob(all k records correct) = p_rec ** k ; averaged
    independent_pred = (sum(p_rec ** k for k in ks) / len(ks)) if ks else 0.0
    return {
        "n_questions": n,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "yield": round(yield_, 4),
        "question_level": round(question_level, 4),
        "mean_k": round(mean_k, 3),
        "per_record_accuracy": round(p_rec, 4),
        "question_level_independent_pred": round(independent_pred, 4),
        # observed >> independent => errors cluster (a table read wholly-right/wholly-wrong): the ONLY
        # regime in which 0.95x0.90 per-record can co-hold with a >=0.80 question-level gate.
        "errors_correlated": bool(question_level > independent_pred + band),
    }
