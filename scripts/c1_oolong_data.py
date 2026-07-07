#!/usr/bin/env python
"""C1-TTT data loaders — OOLONG-synth (primary) + MuSiQue-2hop (O13 adversarial no-harm control).

Schema AUDITED FROM SOURCE 2026-07-07 (github.com/abertsch72/oolong @ main, src/eval/eval_script_batched.py
+ eval_helpers.py — the API-only harness; we reuse ONLY its data schema + scorer, NOT its LiteLLM loop, per
c1_ttt_frozen_meta.json.benchmark.data_VERIFIED_in_T0):

  OOLONG-synth  HF `oolongbench/oolong-synth`, split "test". Per-example fields:
    id                              unique
    context_window_id               groups examples that SHARE one long context (many Q per window)
    dataset                         source aggregation dataset name (per-chunk-atomic origin)
    context_window_text             THE long context (official system content; the '--labels' variant is
    context_window_text_with_labels   the SAME context with per-chunk atomic labels -> the oracle-span source
    context_len                     token count (official filter field)
    answer_type                     'ANSWER_TYPE.NUMERIC' | 'ANSWER_TYPE.DATE' | ... (governs scoring)
    answer                          stringified list e.g. "['foo']" or "[datetime.date(2020, 1, 1)]"
    question                        the query

  Official synth scoring (ported VERBATIM below as `score_oolong`): gold = ast.literal_eval(answer)[0]
  (or a parsed date); parse the model output after the last ':'; str-EM, with 0.75**|d| partial credit for
  NUMERIC and date-equality for DATE. We reproduce it EXACTLY so our arms are comparable to the paper.

  MuSiQue-2hop  HF `dgslibisey/MuSiQue`, split "validation" — the O13 items (reused per the meta's
  adversarial_control). Loader mirrors scripts/r3_recall_prepilot.load_musique_2hop (answerable, 2-hop,
  is_supporting gold flags). Scored by substring-EM (HELMET/O13 convention), NOT the OOLONG scorer.

CPU-testable: every parse/score/select function is pure (no model, no CUDA, no network). The `datasets`
imports are LAZY and inside the loaders, so `import c1_oolong_data` works on a network-free CPU box; the
loaders raise a clear error only when actually CALLED without `datasets`/connectivity. See test_c1_ttt.py.
"""
from __future__ import annotations
import ast
import json
import os
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
# OOLONG-synth: PURE parse + score (ported from oolong/src/eval/eval_helpers.py)
# ══════════════════════════════════════════════════════════════════════════════

# The synth answer_type strings — CORRECTED against the LIVE HF card (oolongbench/oolong-synth[test],
# re-audited 2026-07-07 by T-P01: the T1a-frozen tuple named STRING/CATEGORICAL/BOOLEAN, which DO NOT
# occur in the released data; the actual types are the six below). The scorer branches only on NUMERIC
# (0.75**|d| partial credit) and DATE (dateutil equality); LABEL/COMPARISON/USER/MONTH_YEAR all fall to
# the str-EM + frequency-phrase path, which is the faithful behaviour (verified vs the source scorer).
# This is a HARNESS fix (scripts/), NOT a frozen-meta/bar change.
OOLONG_ANSWER_TYPES = ("ANSWER_TYPE.NUMERIC", "ANSWER_TYPE.DATE", "ANSWER_TYPE.LABEL",
                       "ANSWER_TYPE.COMPARISON", "ANSWER_TYPE.USER", "ANSWER_TYPE.MONTH_YEAR")
OOLONG_FREQUENCY_PHRASES = ("more common", "less common", "same frequency")
OOLONG_HF_ID = "oolongbench/oolong-synth"
OOLONG_CONTEXT_FIELD = "context_window_text"
OOLONG_CONTEXT_LABELS_FIELD = "context_window_text_with_labels"   # oracle-span supervision source
OOLONG_REQUIRED_FIELDS = ("id", "context_window_id", "dataset", OOLONG_CONTEXT_FIELD,
                          "context_len", "answer_type", "answer", "question")


def parse_oolong_gold(answer: str):
    """Extract the gold value from the stringified `answer` field, VERBATIM per synth_process_response:
    gold = ast.literal_eval(answer)[0], except a 'datetime' answer is parsed as a date."""
    if "datetime" in answer:
        return datetime.strptime(answer, "[datetime.date(%Y, %m, %d)]")
    return ast.literal_eval(answer)[0]


def oolong_parse_prediction(output: str):
    """Port of synth_attempt_answer_parse: return (candidate_answer, parse_confidence). Take the text
    after the last ':', strip bold/brackets, normalize the three frequency phrases."""
    parse_confidence = "low"
    if ":" not in output:
        if len(output) < 20:
            return output, parse_confidence
        return output.split()[-1] if output.split() else output, parse_confidence
    candidate = output.split(":")[-1].strip().replace("*", "").replace("[", "").replace("]", "")
    parse_confidence = "med"
    if any(k in output for k in ("User:", "Answer:", "Date:", "Label")):
        parse_confidence = "high"
    if len(candidate) < 20:
        parse_confidence = "vhigh"
    else:
        for phrase in OOLONG_FREQUENCY_PHRASES:
            if phrase in candidate:
                candidate = phrase
                break
    return candidate, parse_confidence


def score_oolong(output: str, datapoint: dict) -> float:
    """Official synth score for one (model output, datapoint). Reproduces synth_process_response EXACTLY:
    str-EM (1.0), frequency-phrase containment, 0.75**|gold-pred| partial credit for NUMERIC, date-equality
    for DATE. Returns a float in [0, 1]. Accepts the raw HF datapoint (`answer`) OR a normalized C1 trial
    (`answer_raw`)."""
    gold = parse_oolong_gold(datapoint.get("answer", datapoint.get("answer_raw")))
    trimmed, _ = oolong_parse_prediction(output)
    if str(trimmed) == str(gold):
        return 1.0
    if str(trimmed) in OOLONG_FREQUENCY_PHRASES and str(trimmed) in str(gold):
        return 1.0
    if datapoint["answer_type"] == "ANSWER_TYPE.NUMERIC":
        try:
            return float(0.75 ** (abs(int(gold) - int(trimmed))))
        except Exception:
            return 0.0
    if datapoint["answer_type"] == "ANSWER_TYPE.DATE":
        try:
            import dateutil.parser
            return 1.0 if dateutil.parser.parse(str(trimmed)) == gold else 0.0
        except Exception:
            return 0.0
    return 0.0


def assert_oolong_schema(example: dict):
    """Fail-closed on-load schema check (P1a discipline): every required field present and answer_type
    recognized. A drift in the live HF card trips this loudly instead of scoring garbage."""
    missing = [f for f in OOLONG_REQUIRED_FIELDS if f not in example]
    if missing:
        raise AssertionError(f"OOLONG-synth schema drift: missing fields {missing}; "
                             f"present={sorted(example.keys())}. Re-audit {OOLONG_HF_ID} before T-P01.")
    at = example["answer_type"]
    if at not in OOLONG_ANSWER_TYPES:
        raise AssertionError(f"OOLONG-synth unknown answer_type {at!r} (known={OOLONG_ANSWER_TYPES}); "
                             f"extend OOLONG_ANSWER_TYPES + score_oolong before trusting the score.")


def to_oolong_trial(example: dict, with_labels: bool = False) -> dict:
    """Normalize one HF example to a C1 trial. `with_labels=True` uses the labeled context (oracle-span
    supervision source). The gold is kept BOTH raw (for the scorer) and parsed (for logging)."""
    assert_oolong_schema(example)
    ctx_field = OOLONG_CONTEXT_LABELS_FIELD if with_labels else OOLONG_CONTEXT_FIELD
    ctx = example.get(ctx_field, example[OOLONG_CONTEXT_FIELD])
    return {
        "id": example["id"], "context_window_id": example["context_window_id"],
        "src_dataset": example["dataset"], "context": ctx,
        "context_len": example["context_len"], "answer_type": example["answer_type"],
        "answer_raw": example["answer"], "gold": str(parse_oolong_gold(example["answer"])),
        "question": example["question"], "task": "oolong_synth",
    }


# ══════════════════════════════════════════════════════════════════════════════
# OOLONG-synth: LAZY loader (network; pre-drawn logged ids)
# ══════════════════════════════════════════════════════════════════════════════

def load_oolong_synth(max_examples=100, min_ctx=1, max_ctx=131072, seed=42,
                      pre_drawn_ids=None, with_labels=False, _hf_test_split=None):
    """Load n pre-drawn OOLONG-synth trials, filtered to (min_ctx, max_ctx] context_len. Determinism:
    sort by (context_window_id, id), filter, then take the first `max_examples` (or exactly `pre_drawn_ids`
    if given) — so the item set is REPRODUCIBLE and LOGGABLE before any GPU run (controls[4]).

    `_hf_test_split` lets tests inject an in-memory list of examples (bypasses `datasets`)."""
    if _hf_test_split is not None:
        rows = list(_hf_test_split)
    else:                                   # lazy import: keeps `import c1_oolong_data` network-free
        import socket
        _o = socket.getaddrinfo
        socket.getaddrinfo = lambda h, p, *a, **k: (
            [x for x in _o(h, p, *a, **k) if x[0] == socket.AF_INET] or _o(h, p, *a, **k))  # force IPv4
        from datasets import load_dataset
        rows = list(load_dataset(OOLONG_HF_ID)["test"])

    rows = [r for r in rows if min_ctx < int(r["context_len"]) <= max_ctx]
    rows.sort(key=lambda r: (str(r["context_window_id"]), str(r["id"])))
    if pre_drawn_ids is not None:
        by_id = {str(r["id"]): r for r in rows}
        chosen = [by_id[i] for i in pre_drawn_ids if i in by_id]
    else:
        chosen = rows[:max_examples]
    trials = [to_oolong_trial(r, with_labels=with_labels) for r in chosen]
    drawn_ids = [t["id"] for t in trials]
    stats = {"n": len(trials), "n_pool": len(rows), "min_ctx": min_ctx, "max_ctx": max_ctx,
             "by_src": {}, "by_answer_type": {}}
    for t in trials:
        stats["by_src"][t["src_dataset"]] = stats["by_src"].get(t["src_dataset"], 0) + 1
        stats["by_answer_type"][t["answer_type"]] = stats["by_answer_type"].get(t["answer_type"], 0) + 1
    return trials, drawn_ids, stats


# ══════════════════════════════════════════════════════════════════════════════
# MuSiQue-2hop: the O13 adversarial no-harm control (retrieval SATURATES here)
# ══════════════════════════════════════════════════════════════════════════════

MUSIQUE_HF_ID = "dgslibisey/MuSiQue"


def musique_example_to_trial(ex: dict) -> dict:
    """Normalize one MuSiQue example (mirrors r3_recall_prepilot.load_musique_2hop). Keeps the ordered
    supporting-paragraph gold flags + the hop-1 bridge answer (the O13 D1 arm reused it)."""
    paras = ex["paragraphs"]
    passages = [f"{p.get('title','')}. {p.get('paragraph_text','')}".strip() for p in paras]
    gold_flags = [bool(p.get("is_supporting")) for p in paras]
    answers = [ex["answer"]] + list(ex.get("answer_aliases", []))
    qd = ex.get("question_decomposition", [])
    return {
        "id": ex.get("id"), "question": ex["question"], "answers": [a for a in answers if a],
        # `context` = concatenated passages so the shared panel arms (which read t['context']) have a
        # uniform interface across both benchmarks; T-P01 may pad to ~16K with PG19 filler (O13 recipe)
        # and hand the select arms passage-aware chunks instead of re-chunking the concatenation.
        "context": "\n".join(passages),
        "passages": passages, "gold_flags": gold_flags,
        "gold_indices": [i for i, g in enumerate(gold_flags) if g],
        "gold_bridge": (qd[0].get("answer", "") if qd else ""),
        "n_hops": 2, "task": "musique_2hop",
    }


def is_musique_2hop_answerable(ex: dict) -> bool:
    """The O13 filter: answerable AND exactly 2 decomposition hops."""
    return bool(ex.get("answerable")) and len(ex.get("question_decomposition", [])) == 2


def load_musique_o13(max_examples=100, seed=42, pre_drawn_ids=None, _hf_val_split=None):
    """Load n pre-drawn answerable 2-hop MuSiQue trials (the O13 items). Deterministic order by id.
    `_hf_val_split` injects an in-memory list for tests."""
    if _hf_val_split is not None:
        rows = list(_hf_val_split)
    else:
        import socket
        _o = socket.getaddrinfo
        socket.getaddrinfo = lambda h, p, *a, **k: (
            [x for x in _o(h, p, *a, **k) if x[0] == socket.AF_INET] or _o(h, p, *a, **k))
        from datasets import load_dataset
        rows = list(load_dataset(MUSIQUE_HF_ID, split="validation"))
    rows = [r for r in rows if is_musique_2hop_answerable(r)]
    rows.sort(key=lambda r: str(r.get("id")))
    if pre_drawn_ids is not None:
        by_id = {str(r.get("id")): r for r in rows}
        chosen = [by_id[i] for i in pre_drawn_ids if i in by_id]
    else:
        chosen = rows[:max_examples]
    trials = [musique_example_to_trial(r) for r in chosen]
    drawn_ids = [str(t["id"]) for t in trials]
    return trials, drawn_ids, {"n": len(trials), "n_pool": len(rows)}


def substring_em(pred: str, answers) -> float:
    """HELMET/O13 substring exact-match (the MuSiQue scorer): 1.0 iff any gold answer is a
    case-insensitive substring of the prediction. Reuses eval_helmet_pilot.substring_em semantics."""
    p = (pred or "").lower()
    return 1.0 if any(str(a).strip().lower() in p for a in answers if str(a).strip()) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# pre-draw logging (controls[4]: pre-drawn, logged ids BEFORE any run)
# ══════════════════════════════════════════════════════════════════════════════

def log_drawn_ids(path, oolong_ids, musique_ids, meta_extra=None):
    """Write the pre-drawn item ids + draw parameters to a JSON manifest so T-P01 runs the EXACT
    logged set (no cherry-picking). No-clobber."""
    if os.path.exists(path):
        raise SystemExit(f"draw manifest exists: {path} — no-clobber (a re-draw would break pre-registration)")
    payload = {"oolong_synth_ids": list(oolong_ids), "musique_o13_ids": list(musique_ids),
               "n_oolong": len(oolong_ids), "n_musique": len(musique_ids)}
    if meta_extra:
        payload.update(meta_extra)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="C1-TTT loaders (OOLONG-synth + MuSiQue-O13)")
    ap.add_argument("--draw", action="store_true", help="draw + log the pre-registered item ids (network)")
    ap.add_argument("--n-oolong", type=int, default=100)
    ap.add_argument("--n-musique", type=int, default=100)
    ap.add_argument("--min-ctx", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manifest", type=str, default="c1_ttt_drawn_ids.json")
    args = ap.parse_args()
    if args.draw:
        ot, oids, os_ = load_oolong_synth(args.n_oolong, args.min_ctx, args.max_ctx, args.seed)
        mt, mids, ms = load_musique_o13(args.n_musique, args.seed)
        print(f"OOLONG-synth: {os_}")
        print(f"MuSiQue-O13 : {ms}")
        payload = log_drawn_ids(args.manifest, oids, mids,
                                {"seed": args.seed, "min_ctx": args.min_ctx, "max_ctx": args.max_ctx,
                                 "oolong_by_src": os_["by_src"], "oolong_by_answer_type": os_["by_answer_type"]})
        print(f"wrote manifest -> {args.manifest} ({payload['n_oolong']} OOLONG + {payload['n_musique']} MuSiQue)")
    else:
        ap.error("pass --draw (network) to draw the pre-registered ids; loaders are library functions")
