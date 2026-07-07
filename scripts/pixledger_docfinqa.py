"""DocFinQA substrate for the PIXLEDGER cheap-kill probe (P-P01 re-run).

HUMAN DEC 2026-07-07 (Fable-recommended, DocFinQA-first / CiteVQA-second ladder): after P-P01's first attempt
died on SUBSTRATE UNFITNESS (LongDocURL `detailed_evidences` are PROSE reasoning traces, not region-typed
records -> the P0 oracle was UNMEASURABLE), the human chose DocFinQA (arXiv:2401.06915, ACL 2024, HF
kensho/DocFinQA) as the cheapest unblock: it ships a native gold FinQA-derived arithmetic PROGRAM per item =
a CLEAN, executable oracle with NO VLM needed to build gold. The kill bars are SUBSTRATE-INDEPENDENT and stay
put (research/pixledger_frozen_meta.json, chmod 444, sha256-pinned). DocFinQA is a listed `secondary` there.

SUBSTRATE FITNESS VALIDATED on the REAL test.json (2026-07-07, the P-P01/LV-P01 lesson — never trust the
oracle before inspecting the shipped data):
  - test split: 684/922 (74.2%) rows carry a non-empty gold Program; dev split ships ~0 (4/780) -> USE TEST.
  - the gold Program is a clean, all-`var = expr` executable (NOT prose): executing it reproduces the gold
    Answer for 683/684 = 0.9985 of program rows. This is the anti-LongDocURL check made machine-readable.
  - median gold-operand count k=3 (mean 2.93); 95.3% have k>=2 (genuine CROSS-fact aggregation);
    92.4% of gold operands appear verbatim in the 60k-226k-word Context (extractable in principle).

HONEST DESCOPE (recorded, NOT gamed away — deferred to CiteVQA if P1 survives): DocFinQA is long financial
TEXT with NO page images and NO bbox. Therefore the dual-channel OCR x VLM VISUAL verification and the
pixel-span-CITATION product are DESCOPED here (no images to verify against). On text the verification GATE
degrades to single-channel SPAN-GROUNDING (an extracted value must appear verbatim in its source chunk).
`gold_region_RECALL >= 0.90` instantiates as gold-FACT recall (did extraction capture every gold operand).
All other bars (precision>=0.95, yield>=0.70, question_level>=0.80, P0 +0.15 over the published comparator,
P0b eater-within-5pts -> KILL) apply UNCHANGED.

Record schema (one gold operand fact per document-sourced numeric literal in the program):
  {"key": <program variable/label, str>, "value": <float>, "span": <verbatim literal, str>}
The "aggregation" is the gold program itself (deterministic Python), executed over the operand values.
"""
from __future__ import annotations
import json
import re

import pixledger_core as P

# ─────────────────────────── safe program executor ───────────────────────────

# FinQA-enhanced DocFinQA programs are pure arithmetic over named variables + a few list reductions
# (table_row = [a,b,c]; sum/max/min/len). NO other builtins are exposed (restricted namespace).
_SAFE_BUILTINS = {"max": max, "min": min, "sum": sum, "len": len, "abs": abs, "round": round}
_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$")
# A DOCUMENT-fact numeric literal in an RHS: a number NOT embedded in an identifier. The negative
# look-behind/-ahead reject digits that are part of a variable name (e.g. the '2015'/'2014' inside
# `net_revenue_2015 - net_revenue_2014`) — the LongDocURL year-pollution trap, avoided here.
_NUMLIT = re.compile(r"(?<![\w.])[-+]?\d[\d,]*\.?\d*(?![\w.])")
# powers-of-ten / trivial SCALING constants used for %/unit conversion (const_100 in raw FinQA) — these are
# NOT document facts the extractor must find, so they are excluded from the gold-operand set.
_SCALING = {100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 1000000000.0, 10.0, 1.0}


def _strip_comment(s):
    return re.sub(r"#.*$", "", s)


def _norm_rhs(rhs):
    """Normalize a numeric-bearing RHS for eval: drop $, intra-number commas, and % signs."""
    rhs = re.sub(r"\$", "", rhs)
    rhs = re.sub(r"(?<=\d),(?=\d)", "", rhs)
    return re.sub(r"%", "", rhs)


def parse_program(prog):
    """Parse a gold program into ordered (var, rhs) assignment lines. Returns None if ANY non-blank line is
    not a `var = expr` assignment (i.e. the 'program' is prose / malformed) — the anti-LongDocURL guard."""
    lines = []
    for line in (prog or "").splitlines():
        line = _strip_comment(line).strip()
        if not line:
            continue
        m = _ASSIGN.match(line)
        if not m:
            return None
        lines.append((m.group(1), m.group(2).strip()))
    return lines or None


def execute_program(prog):
    """Execute the gold program line-by-line in a RESTRICTED namespace (no builtins beyond _SAFE_BUILTINS).
    Returns the value of `answer` (or the last assignment) as a float, or None if it does not parse/execute.
    This is the P0 oracle's deterministic aggregator: perfect operands + the gold op -> the answer."""
    lines = parse_program(prog)
    if lines is None:
        return None
    ns, last = {}, None
    for var, rhs in lines:
        try:
            val = eval(_norm_rhs(rhs), {"__builtins__": _SAFE_BUILTINS}, dict(ns))  # noqa: S307 restricted
        except Exception:
            return None
        ns[var] = val
        last = val
    out = ns.get("answer", last)
    try:
        return float(out)
    except (TypeError, ValueError):
        return None


def gold_operands(prog):
    """The DOCUMENT-sourced gold operand facts = every numeric literal in the program EXCEPT (a) literals
    assigned to a `const_*` variable and (b) trivial scaling constants (100/1000/1e6/... for %/unit
    conversion). Each operand is a typed record {key, value, span}. `key` = the variable the literal is (or
    contributes to). Duplicate values under the same key are de-duplicated (one gold fact per distinct
    (key,value)). This mirrors the gold-region table the P0 oracle aggregates, on a bbox-free substrate."""
    lines = parse_program(prog)
    if lines is None:
        return []
    recs, seen = [], set()
    for var, rhs in lines:
        if var.startswith("const"):
            continue
        for tok in _NUMLIT.findall(rhs):
            v = P.parse_number(tok)
            if v is None or v in _SCALING:
                continue
            sig = (P.norm_key(var), round(v, 6))
            if sig in seen:
                continue
            seen.add(sig)
            recs.append({"key": var, "value": float(v), "span": tok.strip()})
    return recs


# ─────────────────────────── DocFinQA value-based matching + question-level check ───────────────────────────
#
# FABLE INSTANTIATION-REVIEW FOLDS (2026-07-07, before GPU) — the matcher semantics ARE where gaming lives,
# so these are frozen invariants asserted in code (assert_instantiation_frozen + a CPU self-test), M3:
#   BLOCKER-1: operand IDENTITY is EXACT-after-normalization (OPERAND_REL_TOL=1e-4), NOT the 1e-2 answer
#              tolerance — a 1% window scores a wrong-year/adjacent-row misread (5790 for 5829) as correct,
#              laundering the modal extraction error. Loose tol is reserved for the final-ANSWER comparison.
#   BLOCKER-2: the question-level check SUBSTITUTES the extracted operand values into the gold program and
#              EXECUTES it (execute_with_extracted); the old code re-ran the GOLD program on its own gold
#              literals (vacuously true for every in-scope row) — extracted values never entered.
OPERAND_REL_TOL = 1e-4     # FROZEN (M3): operand identity is exact-after-normalization. Do NOT loosen.
ANSWER_REL_TOL = 1e-2      # final-answer comparison tolerance (rounding in the published gold answers)


def match_value(rec, gold_records, rel_tol=None):
    """DocFinQA record match: the extracted record's VALUE is EXACT-after-normalization-equal to some gold
    operand's value (OPERAND_REL_TOL, Fable BLOCKER-1 — NOT the loose answer tolerance). Key-agnostic on
    purpose: the gold key is a program variable name (`net_revenue_2015`) an extractor cannot be expected to
    reproduce; the gold fact IS the document number. `rel_tol` is IGNORED (frozen strict identity) so a
    caller threading the harness answer-tol cannot silently relax operand matching."""
    rv = rec.get("value")
    for g in gold_records:
        if P.numeric_agree(rv, g.get("value"), OPERAND_REL_TOL):
            return True
    return False


def _extracted_value_for(gold_value, accepted):
    """The extracted value that (exactly) matches this gold operand, or None. Used to substitute the model's
    numbers into the gold arithmetic (BLOCKER-2)."""
    for a in accepted:
        if P.numeric_agree(a.get("value"), gold_value, OPERAND_REL_TOL):
            return float(a.get("value"))
    return None


def execute_with_extracted(row, accepted):
    """BLOCKER-2: substitute the EXTRACTED operand values into the gold program and execute it. Each gold
    operand literal in the program is replaced by the extracted value that matched it (exact identity); if a
    gold operand has no matching extracted value the substitution fails (None). Returns the executed answer
    (float) or None. This is the deterministic-aggregation crux run on the METHOD's numbers, not the gold's."""
    prog = row.get("program") or ""
    lines = parse_program(prog)
    if lines is None:
        return None
    gold_vals = {round(g["value"], 6) for g in (row.get("gold_records") or [])}
    out_lines = []
    for var, rhs in lines:
        if var.startswith("const"):
            out_lines.append(f"{var} = {_norm_rhs(rhs)}")
            continue

        def _sub(m):
            v = P.parse_number(m.group())
            if v is None or v in _SCALING or round(v, 6) not in gold_vals:
                return m.group()                       # keep scaling constants / non-operand literals as-is
            ev = _extracted_value_for(v, accepted)
            return repr(ev) if ev is not None else "None"

        out_lines.append(f"{var} = {_NUMLIT.sub(_sub, _norm_rhs(rhs))}")
    ns, last = {}, None
    for line in out_lines:
        m = _ASSIGN.match(line)
        try:
            val = eval(m.group(2).strip(), {"__builtins__": _SAFE_BUILTINS}, dict(ns))  # noqa: S307 restricted
        except Exception:
            return None
        ns[m.group(1)] = val
        last = val
    out = ns.get("answer", last)
    try:
        return float(out)
    except (TypeError, ValueError):
        return None


def question_correct_docfinqa(accepted, row, rel_tol=ANSWER_REL_TOL, match_fn=match_value):
    """A DocFinQA question is CORRECT iff EVERY gold operand is present (recall==1, EXACT identity) AND no
    accepted record is spurious (precision==1) AND substituting the EXTRACTED operand values into the gold
    program reproduces the gold answer (execute_with_extracted, Fable BLOCKER-2). Abstention / a missing
    operand => WRONG (Fable BLOCKER-A)."""
    gold_records = row.get("gold_records") or []
    p, r = P.record_pr(accepted, gold_records, OPERAND_REL_TOL, match_fn=match_fn)
    if r < 1.0 - 1e-9 or p < 1.0 - 1e-9:
        return False
    pred = execute_with_extracted(row, accepted)
    return pred is not None and P.numeric_match(pred, row.get("answer"), rel_tol)


def assert_instantiation_frozen():
    """M3 fail-closed guard: the FROZEN matcher invariants live in this (writable) file, so a run agent could
    game a survival by loosening them. Called at the top of the GPU run + in the CPU self-test — refuses to
    proceed if operand matching was relaxed away from exact-after-normalization identity."""
    assert OPERAND_REL_TOL <= 1e-4, f"OPERAND_REL_TOL relaxed to {OPERAND_REL_TOL} (Fable BLOCKER-1 defeated)"
    _prog = "a = 105\n b = 205\n answer = a - b"         # gold answer -100 (105/205 are non-scaling operands)
    _row = {"program": _prog, "answer": "-100", "gold_records": gold_operands(_prog)}
    assert sorted(g["value"] for g in _row["gold_records"]) == [105.0, 205.0]
    good = [{"value": 105.0}, {"value": 205.0}]
    assert question_correct_docfinqa(good, _row) is True, "frozen check: correct operands must pass"
    # BLOCKER-1: a within-1%-but-wrong operand (105.5 for 105) is NOT credited as identity -> recall<1 -> WRONG
    near = [{"value": 105.5}, {"value": 205.0}]
    assert question_correct_docfinqa(near, _row) is False, "BLOCKER-1 defeated: 1% window credited a misread"
    # BLOCKER-2: the program is EXECUTED on the EXTRACTED values (not the gold literals) — a missing operand
    # makes the substituted program non-executable (None), proving extracted values drive the aggregation.
    assert execute_with_extracted(_row, good) == -100.0, "extracted values must drive execution"
    assert execute_with_extracted(_row, [{"value": 105.0}]) is None, "BLOCKER-2 defeated: gold literals reused"
    return True


def _bijective_qcorrect(accepted, row, rel_tol=ANSWER_REL_TOL):
    """M1 sensitivity: a STRICTER one-to-one variant of the question check — each gold operand must be
    covered by a DISTINCT accepted record (no single extraction covering two same-valued gold operands, no
    duplicate extraction double-counting). Used only to bound collision/non-bijection inflation, never as the
    primary metric."""
    gold = row.get("gold_records") or []
    pool = list(accepted)
    used = [False] * len(pool)
    for g in gold:
        hit = -1
        for i, a in enumerate(pool):
            if not used[i] and P.numeric_agree(a.get("value"), g.get("value"), OPERAND_REL_TOL):
                hit = i; break
        if hit < 0:
            return False
        used[hit] = True
    # precision side: every accepted record must have matched some gold (no spurious) — reuse strict matcher
    if any(not match_value(a, gold) for a in accepted):
        return False
    pred = execute_with_extracted(row, accepted)
    return pred is not None and P.numeric_match(pred, row.get("answer"), rel_tol)


def summarize_p1_docfinqa(per_question, rel_tol=ANSWER_REL_TOL, band=0.03):
    """P1 legs + error-correlation instrument on DocFinQA, wiring the STRICT value matcher + program-execution
    question check into the SHARED pixledger_core.summarize_p1 (so precision/recall/yield/question_level and
    the correlated-error instrument are computed by exactly the same code as the LongDocURL/SCC path).
    Adds the M1 collision/ubiquity instrument: `question_level_bijective` (a one-to-one sensitivity re-score)
    + gold-internal value-collision counts. Pre-registered rule: if a P1 leg passes but observed − bijective
    question_level exceeds the pass margin, the leg is INDETERMINATE (collision-inflated), not a pass."""
    s = P.summarize_p1(per_question, rel_tol=rel_tol, band=band,
                       match_fn=match_value, qcorrect_fn=question_correct_docfinqa)
    n = len(per_question)
    q_bij = sum(1 for pq in per_question if _bijective_qcorrect(pq["accepted"], pq["row"], rel_tol))
    # gold-internal collisions: rows where two gold operands share a value (non-bijective credit risk)
    n_collision_rows = 0
    ubiquity = []
    for pq in per_question:
        gr = pq["row"].get("gold_records") or []
        vals = [round(g["value"], 6) for g in gr]
        if len(set(vals)) < len(vals):
            n_collision_rows += 1
        ubiquity.extend(pq["row"].get("_operand_ubiquity", []))
    s["question_level_bijective"] = round((q_bij / n) if n else 0.0, 4)
    s["m1_collision_rows"] = n_collision_rows
    s["m1_collision_frac"] = round((n_collision_rows / n) if n else 0.0, 4)
    if ubiquity:
        s["m1_operand_ubiquity_mean"] = round(sum(ubiquity) / len(ubiquity), 3)
        s["m1_operand_ubiquity_max"] = max(ubiquity)
    s["m1_note"] = ("INDETERMINATE (not a pass) for any leg whose (question_level − question_level_bijective) "
                    "exceeds its pass margin — collision/non-bijection inflation, Fable M1.")
    return s


# ─────────────────────────── loader ───────────────────────────

def load_docfinqa(path, in_scope_only=False, min_operands=1):
    """Load DocFinQA (kensho/DocFinQA test.json — a JSON list of {Context, Question, Program, Answer}).
    Each row gains: question, answer, context, program, gold_records (operand facts), op='PROGRAM',
    n_operands (k), program_executes (bool), oracle_pred, is_in_scope. in_scope = non-empty executable gold
    program with >= min_operands distinct document operands. Returns (rows, stats); every exclusion counted."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = raw.get("data", [])
    rows, stats = [], {"n_total": 0, "n_program": 0, "n_in_scope": 0, "n_exec_ok": 0,
                       "excluded_no_program": 0, "excluded_not_executable": 0,
                       "excluded_too_few_operands": 0, "k_hist": {},
                       "n_multi_operand": 0, "context_words_min": None, "context_words_max": None,
                       "m1_gold_collision_rows": 0,           # rows w/ two gold operands sharing a value
                       "m1_operand_all_verbatim_rows": 0}     # rows where every gold operand appears in ctx
    for r in raw:
        stats["n_total"] += 1
        prog = str(r.get("Program") or "").strip()
        ctx = r.get("Context") or ""
        row = {"question": r.get("Question") or "", "answer": r.get("Answer"),
               "context": ctx, "program": prog, "op": "PROGRAM"}
        wc = len(ctx.split())
        stats["context_words_min"] = wc if stats["context_words_min"] is None else min(stats["context_words_min"], wc)
        stats["context_words_max"] = wc if stats["context_words_max"] is None else max(stats["context_words_max"], wc)
        in_scope = True
        if not prog:
            stats["excluded_no_program"] += 1; in_scope = False
        else:
            stats["n_program"] += 1
        recs = gold_operands(prog) if prog else []
        row["gold_records"] = recs
        row["n_operands"] = len(recs)
        pred = execute_program(prog) if prog else None
        row["oracle_pred"] = pred
        exec_ok = pred is not None and P.numeric_match(pred, row["answer"], rel_tol=1e-2)
        row["program_executes"] = bool(exec_ok)
        if prog and exec_ok:
            stats["n_exec_ok"] += 1
        if prog and not exec_ok:
            stats["excluded_not_executable"] += 1; in_scope = False
        if prog and len(recs) < min_operands:
            stats["excluded_too_few_operands"] += 1; in_scope = False
        row["is_in_scope"] = in_scope
        if in_scope:
            stats["n_in_scope"] += 1
            _bump(stats["k_hist"], len(recs))
            if len(recs) >= 2:
                stats["n_multi_operand"] += 1
            # M1 instrument: gold-internal value collisions + per-operand verbatim ubiquity in the Context
            vals = [round(g["value"], 6) for g in recs]
            if len(set(vals)) < len(vals):
                stats["m1_gold_collision_rows"] += 1
            row["_operand_ubiquity"] = [_count_verbatim(g["span"], g["value"], ctx) for g in recs]
            if recs and all(c >= 1 for c in row["_operand_ubiquity"]):
                stats["m1_operand_all_verbatim_rows"] += 1
        if in_scope or not in_scope_only:
            rows.append(row)
    if in_scope_only:
        rows = [r for r in rows if r["is_in_scope"]]
    return rows, stats


# ─────────────────────────── gold-cleanliness assertion (the anti-LongDocURL gate) ───────────────────────────

CLEANLINESS_MIN_EXEC = 0.85          # gold programs must execute to the gold answer at >= this rate
CLEANLINESS_MIN_PROGRAM_FRAC = 0.30  # a usable fraction of the loaded rows must carry a gold program


def assert_gold_clean(stats, min_exec=CLEANLINESS_MIN_EXEC, min_prog_frac=CLEANLINESS_MIN_PROGRAM_FRAC):
    """The machine-readable substrate-fitness gate that LongDocURL FAILED. Returns a report dict; raises
    AssertionError if the gold is NOT clean (so a RUN agent cannot silently probe an unfit substrate):
      (1) a usable fraction of rows carry a non-empty gold program (not the empty-Program dev split), AND
      (2) the gold programs are STRUCTURED + EXECUTABLE (execute to the gold answer at >= min_exec) — i.e.
          facts + program, NOT prose reasoning traces. LongDocURL's prose would fail (2) outright."""
    n_total = max(stats.get("n_total", 0), 1)
    n_prog = stats.get("n_program", 0)
    prog_frac = n_prog / n_total
    exec_rate = (stats.get("n_exec_ok", 0) / n_prog) if n_prog else 0.0
    rep = {"program_fraction": round(prog_frac, 4), "exec_roundtrip_rate": round(exec_rate, 4),
           "n_program": n_prog, "n_total": n_total, "min_exec": min_exec, "min_prog_frac": min_prog_frac}
    rep["clean"] = bool(prog_frac >= min_prog_frac and exec_rate >= min_exec)
    assert prog_frac >= min_prog_frac, (
        f"DocFinQA gold UNFIT: only {prog_frac:.3f} of rows carry a gold program (< {min_prog_frac}); "
        f"use the TEST split (dev ships empty programs).")
    assert exec_rate >= min_exec, (
        f"DocFinQA gold UNFIT: gold programs execute to the gold answer at only {exec_rate:.3f} "
        f"(< {min_exec}) -> not clean facts+program (the LongDocURL prose-trace failure mode).")
    return rep


# ─────────────────────────── P0 oracle ───────────────────────────

def oracle_answer_docfinqa(row):
    """P0 oracle: execute the gold program (perfect operands + gold op) -> answer. Returns (pred, 'PROGRAM')
    or (None, 'PROGRAM'). UPPER BOUND: measures ONLY the deterministic-aggregation leg; a pass means the
    composition wall is bypassed given clean records and the residual is EXTRACTION (the P1 SCC-gate)."""
    return execute_program(row.get("program")), "PROGRAM"


def _count_verbatim(span, value, context):
    """M1 ubiquity: how many times this gold operand appears verbatim in the Context. Counts the literal
    span token and a comma-grouped variant (financial tables print 5,829 for 5829). A high count means recall
    for that operand is 'trivial' (the number is everywhere); reported so a near-bar recall pass can be
    stress-tested."""
    tok = str(span).strip().lstrip("+")
    variants = {tok}
    try:
        iv = int(value)
        if float(iv) == float(value):
            variants.add(f"{iv:,}")
            variants.add(str(iv))
    except (ValueError, TypeError, OverflowError):
        pass
    return sum(context.count(v) for v in variants if v)


def _bump(d, k):
    d[str(k)] = d.get(str(k), 0) + 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--docfinqa", required=True, help="path to DocFinQA test.json")
    a = ap.parse_args()
    rows, stats = load_docfinqa(a.docfinqa, in_scope_only=True)
    print("[stats]", json.dumps(stats, ensure_ascii=False, indent=2))
    print("[cleanliness]", assert_gold_clean(stats))
    print("[example]", {k: rows[0][k] for k in ("question", "answer", "program", "n_operands")})
