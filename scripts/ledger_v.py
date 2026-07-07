"""LEDGER-V core + cheap-kill arms — the verified, coverage-guaranteed, executable EVENT LEDGER over long
video, reduced to CPU-testable machinery (LV1a). Mirrors scc_core.py / pixledger_core.py for the VIDEO lane.

The crux (identical mechanism to SCC/PIXLEDGER, now over video segments): enumeration/counting over a typed
EVENT-RECORD table is a deterministic Python op, so if the gold-span-restricted oracle probe (perfect
within-span instance records -> Python -> answer) reproduces the gold, the aggregation leg is not the wall
and the whole residual is the TWO-legged extraction:
  - P1b within-span RECOGNITION (per-event precision >= 0.90, question-level exact >= 0.45) — the LIKELY
    death (Fable): counting-side FALSE-POSITIVE compounding over 60+ segments shifts every count.
  - P1a coverage RECALL (read-once EXHAUSTIVE sweep, gold-event localization recall >= 0.90) — the
    anti-omission mechanism no query-driven probe (HPP/A8) or caption-RAG has.

count != #gold-clips in ~48% of counting items (a span is an evidence WINDOW), so the oracle is the
gold-span-RESTRICTED VLM + Python, NOT bracket-counting (# of clips) — within-span recognition REQUIRES the
perception engine (parser-trap check, pre-registered). The models that PRODUCE records (Qwen2.5-VL-7B for
extraction; Qwen3-VL-8B thinking for the A5 eater) are INJECTED callables here (mocked on CPU) and only
loaded on GPU at LV-P01.

Event-record schema (question-conditioned, open event):
  {"segment": <int seg idx OR (start,end) sec>, "event": <normalized instance/event label, str>,
   "t": <timestamp sec | None>, "span": <verbatim caption/description literal, str>}
aggregation:  COUNT   = number of instance records (matching the query event, if a filter is given)
              ENUMERATE = the set of distinct instance labels.
All event labels are compared under loong_common.norm_title (via ecbench_data._norm).
"""
from __future__ import annotations
from statistics import mean

import scc_core as C          # REUSE: _prf (set P/R/F1) + the record->aggregation crux discipline
from loong_common import norm_title as _norm
import ecbench_data as ED


# ─────────────────────────── deterministic aggregators (the crux) ───────────────────────────

def aggregate_count(records, event_type=None):
    """COUNT = number of instance records (each record = one recognized instance). Optionally filter to a
    query event_type (normalized label match). Cross-segment is implicit (Python does not care which
    segment produced a record). Returns an int."""
    if event_type is None:
        return len(records)
    t = _norm(event_type)
    return sum(1 for r in records if _norm(r.get("event", "")) == t)


def aggregate_enumerate(records):
    """ENUMERATE = the set of distinct (normalized) instance labels. Returns a frozenset."""
    return frozenset(_norm(r.get("event", "")) for r in records if _norm(r.get("event", "")))


def aggregate(gold_kind, records, event_type=None):
    """Dispatch by gold kind. Returns a pred struct comparable to a gold struct via score_answer."""
    if gold_kind == "count":
        return {"kind": "count", "n": aggregate_count(records, event_type)}
    if gold_kind == "enum":
        return {"kind": "enum", "items": aggregate_enumerate(records)}
    raise ValueError(f"unknown gold_kind {gold_kind!r}")


# ─────────────────────────── judge-free scoring (question-level exact) ───────────────────────────

def score_answer(pred, gold):
    """Question-level EXACT score in {0.0, 1.0} for a single item (EC-Bench is exact-match, no partial
    credit — the reason phantom records are fatal). Count: integer equality. Enum: set equality."""
    assert pred["kind"] == gold["kind"], (pred["kind"], gold["kind"])
    if gold["kind"] == "count":
        return 1.0 if int(pred["n"]) == int(gold["n"]) else 0.0
    return 1.0 if set(pred["items"]) == set(gold["items"]) else 0.0


def enum_set_f1(pred_items, gold_items):
    """Diagnostic (NOT the gate): set-F1 over enumeration items (reuses scc_core._prf)."""
    return C._prf(set(pred_items), set(gold_items))[2]


# ─────────────────────────── oracle-table construction (gold-span-restricted, LV_P01) ───────────────────────────

def oracle_records(row):
    """Build the PERFECT within-span instance-record table from a row's gold, so the oracle probe measures
    ONLY the Python aggregation+synthesis leg (the crux). This SIMULATES a perfect VLM run on the gold
    [start,end] windows — it is NOT bracket-counting (records are per-INSTANCE, and multiple instances may
    live in one span). Records are assigned to gold clips round-robin so a single span legitimately holds
    >1 instance (the ~48% case). Returns a list of event records."""
    gold = row["gold"]
    spans = row.get("spans") or [(None, None)]
    if gold["kind"] == "enum":
        labels = sorted(gold["items"])
    else:  # count: N indistinguishable instances (labelled from count_details if shipped, else generic)
        labels = _count_labels(row, gold["n"])
    recs = []
    for i, lab in enumerate(labels):
        st, en = spans[i % len(spans)]
        recs.append({"segment": (st, en), "event": lab,
                     "t": st, "span": row.get("question", "")[:0] or lab})
    return recs


# Canonical single label for a counted instance. COUNT aggregation is over the NUMBER of records (label is
# irrelevant to aggregate_count), so all counting instances share ONE normalized label. This makes the
# gold-span-restricted P1b precision/recall a true COUNT-CARDINALITY multiset match against a real VLM's
# instance records (whose free-text descriptions cannot string-match per-instance gold labels) — i.e. the
# false-positive-compounding metric (over-extraction -> precision<1; under-extraction -> recall<1). ENUMERATE
# is never applied to counting records, so a shared label is safe there too.
COUNT_INSTANCE_LABEL = "__count_instance__"


def _count_labels(row, n):
    """Instance labels for a counting item. COUNT is over the number of records, and a real VLM's per-instance
    descriptions never string-match per-instance gold labels, so every counting instance uses ONE canonical
    label (COUNT_INSTANCE_LABEL). This makes P1b precision/recall a count-cardinality multiset match (the
    intended false-positive-compounding instrument)."""
    return [COUNT_INSTANCE_LABEL for _ in range(max(n, 0))]


def oracle_answer(row):
    """The LV_P01 oracle: perfect gold-span-restricted records -> Python aggregate -> predicted answer struct.
    UPPER BOUND (localization solved + within-span recognition perfect); the true residual is measured by the
    extraction arm. Returns (pred_struct, records)."""
    recs = oracle_records(row)
    return aggregate(row["gold"]["kind"], recs), recs


# ─────────────────────────── the parser-trap: bracket-count is NOT the oracle ───────────────────────────

def bracket_count(row):
    """The NAIVE regex-over-annotation control: count = number of gold clips. Pre-registered to FAIL on the
    ~48% of counting items where a single evidence WINDOW holds multiple instances -> proves within-span
    recognition REQUIRES the VLM (the oracle is not Python-over-brackets). Returns an int."""
    return len(row.get("spans") or [])


# ─────────────────────────── read-once EXHAUSTIVE coverage (the anti-omission mechanism) ───────────────────────────

def read_once_segments(duration_sec, seg_len_sec, stride_sec=None):
    """Partition [0, duration] into non-overlapping covering segments visited EXACTLY ONCE — the coverage
    guarantee that a query-driven probe (HPP/A8) lacks. stride defaults to seg_len (a partition). Returns a
    list of (start,end) tuples covering [0,duration] with the last segment clamped to `duration`."""
    if duration_sec <= 0 or seg_len_sec <= 0:
        return []
    stride = stride_sec or seg_len_sec
    segs, t = [], 0.0
    while t < duration_sec - 1e-9:
        segs.append((t, min(t + seg_len_sec, duration_sec)))
        t += stride
    return segs


def coverage_complete(segments, duration_sec, tol=1e-6):
    """The read-once guarantee: `segments` (sorted) cover [0,duration] with NO gap (every second is read by
    >=1 segment). Returns True iff exhaustive. Overlap is allowed (a stride < seg_len re-reads a boundary);
    a GAP is the failure a query-driven probe silently commits on un-searched sparse events."""
    if duration_sec <= 0:
        return True
    segs = sorted(segments)
    if not segs or segs[0][0] > tol:
        return False
    reach = 0.0
    for st, en in segs:
        if st > reach + tol:        # a gap before this segment
            return False
        reach = max(reach, en)
    return reach >= duration_sec - tol


def span_covered(span, segments, tol=1e-6):
    """Does the read-once sweep VISIT a gold span (any overlap with >=1 segment)? Bounded localization
    check (Fable: sparse-event recall over gold spans is bounded -> the wall is P1b precision, not P1a)."""
    s0, s1 = span
    if s0 is None or s1 is None:
        return True   # no timing shipped -> treated as visited (annotation-optimistic)
    for st, en in segments:
        if min(en, s1) - max(st, s0) > -tol:   # overlap (touching counts)
            return True
    return False


# ─────────────────────────── judge-free extraction metrics (P1b precision + P1a recall + question-level) ─────

def _event_key(rec):
    return _norm(rec.get("event", ""))


def event_precision_recall(extracted, gold_records):
    """Per-event PRECISION and RECALL for ONE question, matching on normalized event label (with count
    multiplicity — a gold table of N instances needs N matching extracted records). Uses a multiset match:
      precision = (extracted records that match an unclaimed gold record) / extracted
      recall    = (gold records claimed by an extracted record) / gold
    Phantom (unmatched) extracted records DEPRESS precision; missed gold records depress recall."""
    if not extracted and not gold_records:
        return 1.0, 1.0
    from collections import Counter
    gold_ct = Counter(_event_key(g) for g in gold_records)
    matched = 0
    for r in extracted:
        k = _event_key(r)
        if gold_ct.get(k, 0) > 0:
            gold_ct[k] -= 1
            matched += 1
    precision = matched / len(extracted) if extracted else (1.0 if not gold_records else 0.0)
    recall = matched / len(gold_records) if gold_records else 1.0
    return precision, recall


def question_correct(extracted, row):
    """A question is CORRECT iff the Python-aggregated answer over the EXTRACTED records exactly matches gold
    (EC-Bench exact-match; abstention/phantom => wrong). This is the decisive question-level leg (>=0.45)."""
    pred = aggregate(row["gold"]["kind"], extracted)
    return score_answer(pred, row["gold"]) == 1.0


def summarize_extraction(per_question, mode="p1b"):
    """Aggregate per-question extraction into the FROZEN P1 legs + the counting-side false-positive
    compounding instrument (Fable's sharpest deflator).

    `per_question`: list of {"extracted": [records], "row": row, "segments": [(s,e)...] | None}.
      P1b (mode='p1b', gold-span-restricted): precision (>=0.90) + question_level (>=0.45).
      P1a (mode='p1a', full-video read-once): recall (>=0.90) localization + coverage_complete flag.
    Both modes compute all three legs; the ORDER/gate is enforced by ledger_v_verdict.py.

    Compounding instrument: with pooled per-record precision p over mean k records/question, the
    independent-error question-level prediction ~ p^k. If observed question_level >> p^k, extraction errors
    CLUSTER (the only regime where 0.90 precision co-holds with a >=0.45 question-level over long videos)."""
    n = len(per_question)
    tot_ext, tot_match_p, tot_gold, tot_cov = 0, 0, 0, 0
    q_correct, ks, covered_ok = 0, [], 0
    for pq in per_question:
        ext = pq["extracted"]; row = pq["row"]; gold_recs = oracle_records(row)
        p, r = event_precision_recall(ext, gold_recs)
        tot_ext += len(ext); tot_match_p += round(p * len(ext))
        tot_gold += len(gold_recs); tot_match_r = round(r * len(gold_recs)); tot_cov += tot_match_r
        ks.append(len(gold_recs))
        if question_correct(ext, row):
            q_correct += 1
        segs = pq.get("segments")
        if segs is not None:
            spans = row.get("spans") or []
            covered_ok += int(all(span_covered(s, segs) for s in spans)) if spans else 1
    precision = (tot_match_p / tot_ext) if tot_ext else (1.0 if tot_gold == 0 else 0.0)
    recall = (tot_cov / tot_gold) if tot_gold else 1.0
    question_level = (q_correct / n) if n else 0.0
    mean_k = (sum(ks) / len(ks)) if ks else 0.0
    independent_pred = (sum(precision ** k for k in ks) / len(ks)) if ks else 0.0
    return {
        "mode": mode,
        "n_questions": n,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "question_level": round(question_level, 4),
        "mean_k": round(mean_k, 3),
        "coverage_localization_ok_frac": round(covered_ok / n, 4) if n else 1.0,
        "question_level_independent_pred": round(independent_pred, 4),
        # observed >> independent => extraction errors CLUSTER per video (whole-video right/wrong) — the only
        # regime where 0.90 precision survives exact-match counting over 60+ segments (Fable compounding).
        "errors_correlated": bool(question_level > independent_pred + 0.03),
    }


# ─────────────────────────── arms (mockable; CPU-testable) ───────────────────────────

def run_oracle(rows):
    """LV_P01 oracle arm: perfect gold-span-restricted records -> Python -> answer, scored vs gold. Pure
    CPU, no model. Returns (accuracy, per_item). UPPER BOUND on the enum/count subset."""
    per = []
    for r in rows:
        pred, _ = oracle_answer(r)
        ok = score_answer(pred, r["gold"])
        per.append({"task": r.get("task_type"), "pred": pred, "gold": r["gold"], "correct": bool(ok)})
    acc = mean(p["correct"] for p in per) if per else 0.0
    return acc, per


def run_eater(rows, vlm_thinking):
    """A5 EATER arm (FROZEN config): Qwen3-VL-8B in THINKING mode over uniform-sampled frames + ASR/caption
    text, with the list-then-count DECOMPOSITION prompt ('enumerate every instance with its timestamp, then
    count'). `vlm_thinking(row) -> answer` is INJECTED (real model at LV-P01; a mock in tests). Scored vs
    gold. If the eater closes the oracle gap to within 10 pts, LEDGER-V has no residual (LV_P01_eater KILL)."""
    per = []
    for r in rows:
        raw = vlm_thinking(r)
        pred = _coerce_pred(raw, r["gold"]["kind"])
        ok = score_answer(pred, r["gold"])
        per.append({"task": r.get("task_type"), "pred": pred, "gold": r["gold"], "correct": bool(ok)})
    acc = mean(p["correct"] for p in per) if per else 0.0
    return acc, per


def _coerce_pred(raw, kind):
    """Coerce an injected arm's raw answer (a struct, an int, or a string) into a comparable pred struct."""
    if isinstance(raw, dict) and raw.get("kind") == kind:
        return raw
    if kind == "count":
        return {"kind": "count", "n": ED._parse_int(raw) or 0}
    return {"kind": "enum", "items": frozenset(ED._split_items(raw)) if not isinstance(raw, (set, frozenset))
            else frozenset(_norm(x) for x in raw)}


def run_extract(rows, segment_extractor, seg_len_sec=30.0, gold_span_restricted=True):
    """The LEDGER extraction arm — read-once coverage sweep + per-segment VLM record extraction -> P1 legs.

    `segment_extractor(row, segment) -> [event records]` is INJECTED (real 7-8B VLM at LV-P01; a mock in
    tests). gold_span_restricted=True => LV_P1b: sweep ONLY the gold [start,end] windows (isolates within-span
    recognition from localization). False => LV_P1a: read-once EXHAUSTIVE sweep of the FULL video (measures
    localization recall + emits the coverage-complete guarantee). Returns the summarize_extraction dict."""
    per_question = []
    for r in rows:
        if gold_span_restricted:
            segments = [s for s in (r.get("spans") or []) if s[0] is not None]
            if not segments:
                segments = [(None, None)]
        else:
            dur = r.get("duration_sec") or _infer_duration(r)
            segments = read_once_segments(dur, seg_len_sec)
        extracted = []
        for seg in segments:
            extracted.extend(segment_extractor(r, seg) or [])
        per_question.append({"extracted": extracted, "row": r,
                             "segments": None if gold_span_restricted else segments})
    return summarize_extraction(per_question, mode="p1b" if gold_span_restricted else "p1a")


def _infer_duration(row):
    """Best-effort video duration for the read-once sweep when not shipped: max gold-span end + a margin,
    else a default. LV-P01 uses the real decoded duration."""
    spans = [s for s in (row.get("spans") or []) if s[1] is not None]
    if spans:
        return max(e for _, e in spans) + 60.0
    return row.get("duration_sec", 300.0)


# ─────────────────────────── real model arms (GPU only; lazily built) ───────────────────────────

EXTRACT_VLM = "Qwen/Qwen2.5-VL-7B-Instruct"   # headline prefers a NON-LVBench-trained engine (contam rule)
EATER_VLM = "Qwen/Qwen3-VL-8B-Instruct"       # A5 thinking-mode eater (FROZEN eater_config)


def build_real_arms(extract_id=EXTRACT_VLM, eater_id=EATER_VLM):
    """Construct the real per-segment extractor (7-8B VLM over decoded frames + ASR) + the A5 thinking-VLM
    eater. GPU only (torch + transformers + a video decoder); imported lazily so the CPU self-test never
    touches torch. Returns (segment_extractor, vlm_thinking). Kept thin on purpose — LV1a builds the harness;
    LV-P01 wires the loaded model against the real prompt/frame plumbing (the injection point).

    PANEL FAIRNESS (LV-P01 -> LV-RUN): the eater AND every LV1b panel arm share the SAME <=8-9B reader and the
    SAME frame budget. CONTAMINATION RULE: report the extraction VLM's pretraining provenance; prefer a
    non-LVBench engine for the headline realized run."""
    import ledger_v_gpu as G          # lazy: torch/yt-dlp/ffmpeg only touched here (LV-P01 GPU path)
    log = build_real_arms._log         # optional diagnostics sink set by the runner
    return G.build_real_arms(extract_id, eater_id, log)


build_real_arms._log = None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="LEDGER-V core / arms (see eval + verdict for the full ladder).")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        import test_ledger_v_cpu as T
        T._run_all()
    else:
        print("ledger_v: import as a module, or run scripts/test_ledger_v_cpu.py (CPU) / "
              "eval via ledger_v.run_* arms. GPU wiring = build_real_arms (LV-P01).")
