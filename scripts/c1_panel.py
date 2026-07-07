#!/usr/bin/env python
"""C1-TTT — the composed PANEL arms + the paired-significance readout + verdict-input assembly.

The panel qTTT must beat (meta.panel_to_beat, honoring the DEC1 hard rule): BM25, BGE-dense, bge-reranker
(full strength — the arm that ATE D1/SCC), IRCoT (generous budget), full-context, and the FLOP-matched
thinking eater. Every non-full arm reduces to the SAME shape: score the context chunks -> select into a
budget -> read. So the arms differ ONLY in the SCORER (and IRCoT/thinking in the read); the select+read path
is shared (the O13 discipline: selection is the only thing that differs).

BM25 is FULLY CPU (lexical) — its scorer needs no model. Dense/reranker/IRCoT/thinking scorers + all readers
are GPU; they are INJECTED as callables (`score_fn`, `read_fn`) so the orchestration is CPU-testable with
mocks. The actual GPU wiring (bge embed, bge-reranker, Qwen3-8B read/think, IRCoT loop) is done by the T-P01
eval driver — this module supplies the arm taxonomy, the shared select+read, the pure BM25, and the readout.

Readout is PURE (torch-free, numpy-free): exact McNemar (binarized) + a seeded paired bootstrap (continuous
partial-credit, OOLONG-appropriate), panel-max, and assemble_verdict_input -> the dict c1_ttt_verdict eats.
"""
from __future__ import annotations
import math
import re
from collections import Counter

# ── the composed panel (meta.panel_to_beat). qTTT must clear max(PANEL)+0.05 on OOLONG. ──
PANEL_ARMS = ("bm25", "dense", "reranker", "ircot", "full", "thinking")
EATER_ARM = "thinking"          # the FLOP-matched thinking arm — qTTT MUST beat this (meta.T_P01_cheap_kill)
SELECT_ARMS = ("bm25", "dense", "reranker", "ircot")   # score-select-read arms (share the select+read path)
DEFAULT_CHUNK_CHARS = 2000      # OOLONG context chunking (T-P01 may switch to token-based; documented)
DEFAULT_BUDGET_CHUNKS = 8       # selected chunks read per select-arm (a budget knob, logged in the meta)


# ══════════════════════════════════════════════════════════════════════════════
# Context chunking + PURE BM25 (no model)
# ══════════════════════════════════════════════════════════════════════════════

def chunk_context(context: str, chunk_chars=DEFAULT_CHUNK_CHARS):
    """Split a long OOLONG context into fixed-size char chunks (passages). Simple + deterministic; T-P01
    can swap to a token-based splitter that respects the atomic-chunk boundaries — the readout is agnostic."""
    context = context or ""
    return [context[i:i + chunk_chars] for i in range(0, len(context), chunk_chars)] or [""]


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _toks(s):
    return _TOKEN_RE.findall((s or "").lower())


def bm25_scores(query, passages, k1=1.5, b=0.75):
    """Pure Okapi-BM25 score of each passage against the query (lexical; no model). Returns a score list
    aligned to passages. Standard k1/b; IDF floored at 0. CPU — the BM25 arm's scorer runs anywhere."""
    docs = [_toks(p) for p in passages]
    N = len(docs)
    avgdl = (sum(len(d) for d in docs) / N) if N else 0.0
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    q = _toks(query)
    scores = []
    for d in docs:
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = max(0.0, math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0))
            denom = tf[t] + k1 * (1 - b + b * (dl / avgdl if avgdl else 0.0))
            s += idf * (tf[t] * (k1 + 1)) / (denom or 1.0)
        scores.append(s)
    return scores


def select_by_score(scores, budget_chunks=DEFAULT_BUDGET_CHUNKS):
    """Top-`budget_chunks` passage indices by score (desc; tie-break ascending index), returned in ASCENDING
    DOCUMENT ORDER (the O13 select_passages_by_score convention). Pure."""
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return sorted(order[:budget_chunks])


# ══════════════════════════════════════════════════════════════════════════════
# Arm runners (GPU calls INJECTED as callables -> CPU-testable orchestration)
# ══════════════════════════════════════════════════════════════════════════════

def run_select_arm(trials, score_fn, read_fn, score_arm, budget_chunks=DEFAULT_BUDGET_CHUNKS,
                   chunk_chars=DEFAULT_CHUNK_CHARS):
    """Shared score->select->read path for bm25/dense/reranker/ircot. `score_fn(query, passages, arm)`
    returns a per-passage score list (bm25 uses the pure scorer; dense/reranker inject a model). `read_fn(
    context_text, question)` returns the model's answer string (GPU; mockable). Returns per-trial records."""
    recs = []
    for t in trials:
        passages = chunk_context(t["context"], chunk_chars)
        scores = score_fn(t["question"], passages, score_arm)
        chosen = select_by_score(scores, budget_chunks)
        sel_text = "\n".join(passages[i] for i in chosen)
        pred = read_fn(sel_text, t["question"])
        recs.append({"id": t.get("id"), "pred": pred, "selected": chosen, "arm": score_arm})
    return recs


def run_full_arm(trials, read_fn):
    """Full-context read (no selection). read_fn sees the whole context."""
    return [{"id": t.get("id"), "pred": read_fn(t["context"], t["question"]), "arm": "full"}
            for t in trials]


def run_thinking_arm(trials, think_read_fn, n_steps=32, k=128):
    """The FLOP-matched thinking EATER: read the full context with EXACTLY T_think=2*N*k reasoning tokens
    (compute-matched to the TTT budget). `think_read_fn(context, question, think_tokens)` is injected."""
    tt = 2 * n_steps * k
    return [{"id": t.get("id"), "pred": think_read_fn(t["context"], t["question"], tt),
             "arm": "thinking", "think_tokens": tt} for t in trials]


# ══════════════════════════════════════════════════════════════════════════════
# Scoring a run to per-item scores (uses the injected task scorer)
# ══════════════════════════════════════════════════════════════════════════════

def score_run(recs, trials, scorer):
    """Map arm records -> per-item scores using `scorer(pred, trial)` (score_oolong or substring_em bound to
    the trial). Aligns by id; returns (mean, [per-item scores] in trial order)."""
    by_id = {r.get("id"): r for r in recs}
    per = []
    for t in trials:
        r = by_id.get(t.get("id"))
        per.append(float(scorer(r["pred"], t)) if r else 0.0)
    return (sum(per) / len(per) if per else 0.0), per


# ══════════════════════════════════════════════════════════════════════════════
# PAIRED significance (PURE) — McNemar (binarized) + seeded bootstrap (continuous)
# ══════════════════════════════════════════════════════════════════════════════

def mcnemar_exact(a_scores, b_scores, correct_threshold=1.0):
    """Two-sided exact McNemar on paired BINARIZED correctness (score >= threshold => correct). Returns
    (p_value, b_discordant, c_discordant). b = a-correct & b-wrong; c = a-wrong & b-correct. Exact binomial
    on n=b+c discordant pairs at prob 0.5. Pure (math.comb)."""
    if len(a_scores) != len(b_scores):
        raise ValueError("mcnemar_exact needs paired equal-length score lists")
    b = c = 0
    for sa, sb in zip(a_scores, b_scores):
        ca, cb = (sa >= correct_threshold), (sb >= correct_threshold)
        if ca and not cb:
            b += 1
        elif cb and not ca:
            c += 1
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail), b, c


def paired_bootstrap_p(a_scores, b_scores, n_boot=10000, seed=0):
    """Seeded paired bootstrap p for H0: mean(a-b) <= 0 (one-sided, a > b). Resamples the per-item paired
    differences. Pure python (random). Appropriate for OOLONG's continuous partial-credit scores where a
    binary McNemar loses information. Returns (p_one_sided, mean_delta)."""
    import random
    if len(a_scores) != len(b_scores):
        raise ValueError("paired_bootstrap_p needs paired equal-length score lists")
    diffs = [sa - sb for sa, sb in zip(a_scores, b_scores)]
    n = len(diffs)
    if n == 0:
        return 1.0, 0.0
    obs = sum(diffs) / n
    rng = random.Random(seed)
    # center the diffs at 0 to simulate the null, count how often a resample mean >= obs
    centered = [d - obs for d in diffs]
    ge = 0
    for _ in range(n_boot):
        m = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if m >= obs:
            ge += 1
    return (ge + 1) / (n_boot + 1), obs


def panel_max(arm_means: dict, arms=PANEL_ARMS):
    """max over the composed panel arms present in arm_means. Missing arms are skipped (T-P01 asserts all
    six ran before trusting the max)."""
    present = {a: arm_means[a] for a in arms if a in arm_means}
    if not present:
        raise ValueError("no panel arms present")
    return max(present.values()), max(present, key=present.get), present


# ══════════════════════════════════════════════════════════════════════════════
# Verdict-input assembly -> the dict c1_ttt_verdict.c1_ttt_verdict() consumes
# ══════════════════════════════════════════════════════════════════════════════

def assemble_verdict_input(oolong, musique, free_checks):
    """Build the c1_ttt_verdict input from computed run summaries.

    `oolong` / `musique`: dicts with
        panel_means : {arm: mean}         (the six PANEL_ARMS)
        qttt        : ([per-item scores], mean)
        wrongq      : ([per-item scores], mean)   (OOLONG only; MuSiQue may omit)
        oracle_span : ([per-item scores], mean)   (OOLONG only)
        thinking    : mean                          (the eater; also in panel_means['thinking'])
    `free_checks`: {panel_ceiling_oolong?, ease_evidence_minus_query, replication_gap}
        panel_ceiling_oolong defaults to max(oolong panel) if not overridden.

    The OOLONG McNemar p is computed here (binarized exact) between the qTTT arm and the max-panel arm's
    per-item scores; the bootstrap p on the continuous scores is ALSO reported for the record."""
    o_max, o_arm, _ = panel_max(oolong["panel_means"])
    m_max, _, _ = panel_max(musique["panel_means"])
    q_scores, q_mean = oolong["qttt"]
    # paired significance: need the max-panel arm's per-item scores; caller provides them keyed by arm
    max_panel_scores = oolong.get("panel_per_item", {}).get(o_arm)
    if max_panel_scores is not None:
        mp_p, _, _ = mcnemar_exact(q_scores, max_panel_scores)
        boot_p, _ = paired_bootstrap_p(q_scores, max_panel_scores)
    else:
        mp_p, boot_p = 1.0, 1.0          # no per-item scores -> fail-safe non-significant (won't pass OOL)
    vinput = {
        "panel_ceiling_oolong": free_checks.get("panel_ceiling_oolong", o_max),
        "ease_evidence_minus_query": free_checks["ease_evidence_minus_query"],
        "replication_gap": free_checks["replication_gap"],
        "qttt_oolong": q_mean,
        "thinking_oolong": oolong["panel_means"].get("thinking", oolong.get("thinking")),
        "max_panel_oolong": o_max,
        "mcnemar_p_oolong": mp_p if max_panel_scores is not None else 1.0,
        "wrongq_oolong": oolong["wrongq"][1],
        "qttt_musique": musique["qttt"][1],
        "max_panel_musique": m_max,
        "oracle_span_oolong": oolong["oracle_span"][1],
    }
    report = {"oolong_max_panel_arm": o_arm, "oolong_bootstrap_p": boot_p,
              "flop_matched_thinking_is_eater": True}
    return vinput, report


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="C1 panel taxonomy / readout (no GPU)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if args.show:
        print(json.dumps({"panel_arms": PANEL_ARMS, "eater": EATER_ARM, "select_arms": SELECT_ARMS,
                          "chunk_chars": DEFAULT_CHUNK_CHARS, "budget_chunks": DEFAULT_BUDGET_CHUNKS}, indent=2))
    else:
        ap.error("pass --show")
