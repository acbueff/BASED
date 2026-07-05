"""E0/A8 de-id / KPR-rename capacity control + the on-corpus-query probe (D6, RT-8 / T2-8a).

The capacity control (the §A.4-replacement, DEC20) proves query-conditioned DISCRIMINATION, not eval-family
TEMPLATE MEMORIZATION. Two transforms + a floor-precondition + the query-distribution-shift probe. torch-free
(pure text/trial transforms) -> CPU-testable; the eval-script wiring (eval_ruler_official / eval_lveval /
eval_m3b_a1) is applied at GPU-integration (the hooks are named in the docstrings below).

RT-8c (the load-bearing correction): the EXISTING eval_m3b_a1._deid strips only the query {key}, leaving the
needle TEMPLATE intact — so a head can pass by recognizing the magic-number SENTENCE SHAPE. `deid_needle`
below strips BOTH the key AND the carrier-sentence template (a generic, differently-shaped carrier), so
neither key-matching NOR template-matching survives.

RT-8a (the floor precondition): the de-id drop is INTERPRETABLE only on a cell whose base (non-de-id) EM
clears a floor; on a floored cell the drop is 0 by entailment (F35 NON-DIAGNOSTIC), NOT a PASS.
"""
import re


# ── de-id transform for a NIAH / vt needle cell (RT-8c: strip the key AND the template) ──────────────
def deid_query(query_text, key):
    """Strip the {key} (e.g. a city) from the query -> a generic query. Mirrors the eval_m3b_a1._deid
    query rewrite, but returned as a pure function. (Hook: eval_m3b_a1._deid L58 / a new _vt_deid.)
    Word-bounded (D6-2) so a key does not corrupt superstrings."""
    return re.sub(r"\b" + re.escape(key) + r"\b", "the marked location", query_text, flags=re.IGNORECASE)


def deid_needle(needle_text, key, value, generic_carrier="Noted at the marked location: {value}."):
    """RT-8c: replace the TEMPLATED needle (e.g. 'The special magic {key} number is {value}.') with a
    GENERIC, differently-shaped carrier that (a) drops the {key} and (b) does NOT reuse the original
    template sentence structure -> a head cannot pass by key-matching OR by recognizing the needle
    sentence shape. Returns (deid_needle_text, ok) where ok=False if the value did not survive (fail-closed:
    a de-id that loses the answer is invalid)."""
    out = generic_carrier.format(value=value)
    ok = (str(value) in out) and (key.lower() not in out.lower())
    return out, ok


def deid_mk_carrier(key, value, generic_carrier="Filed under the {key} marker: {value}."):
    """Tier-B (haste_v2_aaai_strengthening_directions §4): mk_niah de-id carrier. Strips the
    'special magic … number' TEMPLATE but KEEPS the {key} — with multiple identically-templated needles the
    key is the only disambiguator, so an mk de-id that dropped it would make retrieval ill-defined (the old
    s_niah-only restriction). Disclose: key-matching survives BY TASK NECESSITY; what is tested is
    template-shape memorization. Returns (text, ok); ok=False (fail-closed, D6-3) if the value did not
    survive or the original template phrase leaked through."""
    out = generic_carrier.format(key=key, value=value)
    ok = (str(value) in out) and ("special magic" not in out.lower())
    return out, ok


def deid_mk_query(key):
    """The mk de-id query paired with deid_mk_carrier: identifies the needle by {key} (task necessity)
    without the 'special magic … number' template. Continuation-shaped (ends 'is: ') like the original."""
    return (f"What value is filed under the {key} marker? "
            f"The value filed under the {key} marker is: ")


def deid_mv_query():
    """The mv de-id query paired with deid_needle carriers (one shared key -> the key CAN be stripped, as in
    s_niah): all values sit at 'the marked location'. Mirrors the original mv two-part list-shaped query.
    SUPERSEDED for the r2 Tier-B mv arm by deid_mv_query_keep (see below); kept for back-compat."""
    return ("What are all the values noted at the marked location? "
            "List them separated by commas: ")


def deid_mv_query_keep(key):
    """r2 Tier-B FIX (REV_2026-07-03_tierb-result__fable): KEY-KEEPING mv de-id list query, paired with the
    deid_mk_carrier ('Filed under the {key} marker: {value}.'). The prior key-STRIPPING mv de-id made all
    values identical generic carriers, destroying the value<->key association and COLLAPSING the full-context
    ceiling (confounding the cell: mv full 0.27->0.07 / 0.23->0.08). Keeping the {key} preserves the
    association (as mk already does by task necessity) while still stripping the 'special magic … number'
    TEMPLATE shape. Continuation/list-shaped like the original mv query."""
    return (f"What are all the values filed under the {key} marker? "
            f"List them separated by commas: ")


def kpr_rename(context, answers, answer_keywords, entity, replacement):
    """LV-Eval KPR-rename de-id (RT-8): substitute the gold `entity` -> `replacement` in the context, the
    answers, AND the answer_keywords (so KPR is scored against the renamed key). A head that memorized the
    eval entity collapses; one that reads context holds. Returns (new_context, new_answers, new_keywords).
    (Hook: a new eval_lveval._lveval_deid + a --deid-mode flag gating make_records.) Word-bounded (D6-2):
    renaming 'Bonn' must NOT rewrite 'Bonnet'."""
    def sub(s):
        return re.sub(r"\b" + re.escape(entity) + r"\b", replacement, s, flags=re.IGNORECASE)
    new_ctx = sub(context)
    new_ans = [sub(a) for a in answers]
    new_kw = [sub(k) for k in answer_keywords]
    return new_ctx, new_ans, new_kw


# ── the floor precondition (RT-8a) + the ternary de-id axis (delegates to the frozen thresholds) ─────
def floor_precondition_ok(base_em, floor):
    """The de-id drop on a cell is INTERPRETABLE only if the base (non-de-id) selection-driven EM clears
    `floor` (e.g. the F31/no_context floor). On a floored cell the drop is entailed 0 -> non-diagnostic."""
    return base_em > floor


def deid_cell(base_em, deid_ci_lo, deid_ci_hi, floor, delta_deid, valid=True):
    """Package one de-id cell for the verdict's per-cell reduction (e0_a8_verdict.deid_reduce): returns
    {ci_lo, ci_hi, above_floor, valid}. above_floor=False -> excluded (non-diagnostic, RT-8a). `valid`
    (D6-3) is the AND over that cell's needles of deid_needle's `ok` flag — a cell whose de-id LOST the
    answer is INVALID (a broken de-id yields a spurious ~full drop -> a false MEMORIZATION), so deid_reduce
    excludes valid=False cells too."""
    return {"ci_lo": deid_ci_lo, "ci_hi": deid_ci_hi,
            "above_floor": floor_precondition_ok(base_em, floor), "valid": bool(valid)}


# ── the on-corpus-query probe (T2-8a disambiguator: WALL_DEEPER vs INDETERMINATE_TRANSFER) ───────────
def make_on_corpus_query_probe(trial, corpus_query_ids):
    """T2-8a: build a probe variant of a NIAH/vt trial whose QUERY is drawn from the CORPUS distribution
    (the A8 training queries) instead of the eval template — so evaluating A8 on it isolates a train->eval
    query-distribution SHIFT (probe PASSES -> INDETERMINATE_TRANSFER) from a genuine wall (probe FAILS ->
    WALL_DEEPER). Returns a shallow-copied trial with query_ids/probe_ids overridden. (Hook: threads into
    eval_selector_swap.eval_niah_with_diagnostics via h_q_override / probe_ids.)"""
    if not corpus_query_ids:
        raise ValueError("on-corpus-query probe requires a non-empty corpus_query_ids (the A8-distribution query)")
    t = dict(trial)
    t["query_ids"] = list(corpus_query_ids)
    t["probe_ids"] = list(corpus_query_ids)
    t["_probe"] = "on_corpus_query_T2_8a"
    return t


# ── the RULER-vt needle-blind FLOOR ARM (the W1-kill cell's achievable-floor baseline) ───────────────
def vt_needle_blind_query(query_text, var_names):
    """The vt needle-blind floor arm: strip ALL variable names (V1,V2,…) from the query so the selector is
    query-BLIND on vt (the floor the A8 WIN must beat). Returns the de-identified vt query. (Hook: a
    query-blind arm in eval_ruler_official generate_vt / eval_niah_with_diagnostics.)"""
    q = query_text
    for v in var_names:
        q = re.sub(r"\b" + re.escape(v) + r"\b", "the target variable", q)
    return q
