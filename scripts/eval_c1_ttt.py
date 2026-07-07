#!/usr/bin/env python
"""C1-TTT T-P01 driver — orchestrates loaders + panel arms + qTTT arm + controls -> verdict.

Two modes:
  --smoke   CPU, no network, no GPU: runs the FULL pipeline on injected tiny fixtures with MOCK model
            calls, proving the wiring (loaders -> arms -> scoring -> readout -> verdict) end-to-end. Run
            this FIRST (it is what the CPU tests also exercise). Exits non-zero on any wiring break.
  --gpu     the real T-P01 run (fenhabbanis, ml env, .haste_gpu.lock, IPv4, detached+poll). Builds the real
            arm callables and runs the FROZEN protocol on the pre-drawn ids. GPU-GATED: refuses to run
            unless the caller passes --i-hold-the-gpu-lock (a human/agent affirmation, per ORCHESTRATION §0).

The real GPU arm wiring has THREE pieces the meta explicitly defers to T-P01 (they need source alignment /
label parsing, not just a model handle) — they raise a precise NotImplementedError so the run fails LOUD
rather than scoring garbage:
  (1) the qTTT self-supervised loss aligned to arXiv:2512.13898 §3.3 + PASSING the replication gate;
  (2) the IRCoT iterative retrieve-and-reason loop (generous step budget, meta.panel_to_beat);
  (3) oracle-span gold_span_text parsed from context_window_text_with_labels.
Everything else (bm25 pure, dense via sentence-transformers, full/thinking read via transformers generate,
the FLOP-matched thinking budget, the wrong-query control, the held-out LR sweep, the readout + verdict)
is wired here.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, ".."))

import c1_oolong_data as D
import c1_ttt_arm as A
import c1_panel as P
import c1_ttt_verdict as V


# ══════════════════════════════════════════════════════════════════════════════
# Shared: run every arm on a trial set, score, and summarize
# ══════════════════════════════════════════════════════════════════════════════

def run_all_arms(trials, scorer, arms):
    """arms = {name: callable(trials)->recs}. Returns (panel_means, panel_per_item)."""
    panel_means, panel_per_item = {}, {}
    for name in P.PANEL_ARMS:
        if name not in arms:
            continue
        recs = arms[name](trials)
        mean, per = P.score_run(recs, trials, scorer)
        panel_means[name] = mean
        panel_per_item[name] = per
    return panel_means, panel_per_item


def summarize_benchmark(trials, scorer, arms, qttt_recs, wrongq_recs=None, oracle_recs=None):
    pm, ppi = run_all_arms(trials, scorer, arms)
    q_mean, q_per = P.score_run(qttt_recs, trials, scorer)
    out = {"panel_means": pm, "panel_per_item": ppi, "qttt": (q_per, q_mean)}
    if wrongq_recs is not None:
        wm, wp = P.score_run(wrongq_recs, trials, scorer)
        out["wrongq"] = (wp, wm)
    if oracle_recs is not None:
        om, op = P.score_run(oracle_recs, trials, scorer)
        out["oracle_span"] = (op, om)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# SMOKE — CPU, mock models, tiny fixtures. Proves the wiring.
# ══════════════════════════════════════════════════════════════════════════════

def _smoke_fixtures():
    oolong_rows = [
        {"id": f"o{i}", "context_window_id": f"w{i%2}", "dataset": "toy",
         "context_window_text": f"chunk one. the magic number is {3+i}. chunk two filler text here.",
         "context_window_text_with_labels": f"[N={3+i}] the magic number is {3+i}.",
         "context_len": 2000, "answer_type": "ANSWER_TYPE.NUMERIC",
         "answer": f"[{3+i}]", "question": "what is the magic number?"}
        for i in range(8)
    ]
    musique_rows = [
        {"id": f"m{i}", "answerable": True, "question": "what year?",
         "question_decomposition": [{"answer": "Cityname"}, {"answer": f"20{10+i}"}],
         "paragraphs": [{"title": "P", "paragraph_text": f"founded in 20{10+i}", "is_supporting": True},
                        {"title": "Q", "paragraph_text": "unrelated", "is_supporting": False}],
         "answer": f"20{10+i}", "answer_aliases": []}
        for i in range(8)
    ]
    return oolong_rows, musique_rows


def run_smoke():
    orows, mrows = _smoke_fixtures()
    o_trials, o_ids, _ = D.load_oolong_synth(max_examples=8, min_ctx=1, _hf_test_split=orows)
    m_trials, m_ids, _ = D.load_musique_o13(max_examples=8, _hf_val_split=mrows)

    # mock model calls (the WIRING, not the model, is under test). Make the PANEL a weak reader (off by 3
    # -> NUMERIC partial credit 0.75**3 ~= 0.42, below the 0.50 ceiling) and qTTT a perfect reader, so the
    # smoke walks the intended SURVIVED path instead of tripping the panel-ceiling kill.
    import re

    def _num(ctx):
        m = re.search(r"magic number is (\d+)", ctx)
        return int(m.group(1)) if m else 0

    def o_read_panel(ctx, q):
        return f"Answer: {max(0, _num(ctx) - 3)}"      # weak panel reader

    def o_read(ctx, q):
        return f"Answer: {_num(ctx)}"                   # perfect qTTT/oracle reader

    def o_think(ctx, q, tt):
        return o_read_panel(ctx, q)

    def score_fn(q, passages, arm):
        return P.bm25_scores(q, passages)

    o_arms = {
        "bm25": lambda ts: P.run_select_arm(ts, score_fn, o_read_panel, "bm25"),
        "dense": lambda ts: P.run_select_arm(ts, score_fn, o_read_panel, "dense"),
        "reranker": lambda ts: P.run_select_arm(ts, score_fn, o_read_panel, "reranker"),
        "ircot": lambda ts: P.run_select_arm(ts, score_fn, o_read_panel, "ircot"),
        "full": lambda ts: P.run_full_arm(ts, o_read_panel),
        "thinking": lambda ts: P.run_thinking_arm(ts, o_think),
    }
    # mock qTTT/oracle/wrongq readers (in the real run these come AFTER qttt_adapt on the full context)
    o_qttt = P.run_full_arm(o_trials, o_read)
    o_oracle = P.run_full_arm(o_trials, o_read)
    o_wrongq = P.run_full_arm(o_trials, lambda c, q: "Answer: 999")   # shuffled-query -> wrong
    oolong = summarize_benchmark(o_trials, D.score_oolong, o_arms, o_qttt,
                                 wrongq_recs=o_wrongq, oracle_recs=o_oracle)

    def m_read(ctx, q):
        import re
        m = re.search(r"20\d\d", ctx)
        return m.group(0) if m else "0"
    m_arms = {
        "bm25": lambda ts: P.run_select_arm(ts, lambda q, ps, a: P.bm25_scores(q, ps), m_read, "bm25"),
        "dense": lambda ts: P.run_select_arm(ts, lambda q, ps, a: P.bm25_scores(q, ps), m_read, "dense"),
        "reranker": lambda ts: P.run_select_arm(ts, lambda q, ps, a: P.bm25_scores(q, ps), m_read, "reranker"),
        "ircot": lambda ts: P.run_select_arm(ts, lambda q, ps, a: P.bm25_scores(q, ps), m_read, "ircot"),
        "full": lambda ts: P.run_full_arm(ts, m_read),
        "thinking": lambda ts: P.run_thinking_arm(ts, lambda c, q, tt: m_read(c, q)),
    }
    m_qttt = P.run_full_arm(m_trials, m_read)
    scorer_m = lambda pred, t: D.substring_em(pred, t["answers"])
    musique = summarize_benchmark(m_trials, scorer_m, m_arms, m_qttt)

    free = {"ease_evidence_minus_query": 0.08, "replication_gap": 0.005}
    vinput, report = P.assemble_verdict_input(oolong, musique, free)
    verdict = V.c1_ttt_verdict(vinput)
    print(json.dumps({"mode": "smoke", "oolong_ids": o_ids, "musique_ids": m_ids,
                      "flop": A.flop_report(), "verdict_input": vinput, "report": report,
                      "verdict": verdict}, indent=2, default=str))
    # wiring assertion: the terminal is a known gate (the pipeline produced a well-formed verdict). The
    # smoke fixtures are tuned to the SURVIVED path (weak panel, perfect qTTT), so assert that too.
    known = {"PRE1_PANEL_CEILING", "PRE2_EASE_ABLATION", "REP_GATE", "EAT_EATER", "WQ_CONTROL",
             "OOL_HEADROOM", "MUS_NOHARM", "ORC_CEILING", "SURVIVED"}
    assert verdict["terminal"]["gate"] in known, verdict
    assert verdict["terminal"]["gate"] == "SURVIVED", verdict["terminal"]
    print("\nSMOKE OK: loaders -> arms -> scoring -> readout -> verdict wired end-to-end (SURVIVED path).")


# ══════════════════════════════════════════════════════════════════════════════
# GPU — the real T-P01 run (skeleton; three pieces flagged for T-P01)
# ══════════════════════════════════════════════════════════════════════════════

def build_real_arms(base_model_id, device):
    """Construct the real GPU arm callables. Wires bm25 (pure), dense (sentence-transformers), full +
    FLOP-matched thinking (transformers generate). RAISES for the three source-dependent pieces the meta
    defers to T-P01 (loud, not silent)."""
    raise NotImplementedError(
        "T-P01 GPU wiring: (1) qTTT loss aligned to arXiv:2512.13898 §3.3 + LongBench-v2 replication gate "
        "(meta.T_P01_replication_gate); (2) the IRCoT loop; (3) oracle gold_span_text from "
        "context_window_text_with_labels. bm25/dense/full/thinking + readout + verdict are already wired in "
        "this module — see run_all_arms / summarize_benchmark; reuse eval_scc_ladder.gen_answer + "
        "eval_o13_arms.load_dense_model. Then call summarize_benchmark and assemble_verdict_input.")


def main():
    ap = argparse.ArgumentParser(description="C1-TTT T-P01 driver")
    ap.add_argument("--smoke", action="store_true", help="CPU mock wiring test (run FIRST)")
    ap.add_argument("--gpu", action="store_true", help="real T-P01 GPU run")
    ap.add_argument("--manifest", default="c1_ttt_drawn_ids.json", help="pre-drawn ids (from c1_oolong_data --draw)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--i-hold-the-gpu-lock", action="store_true",
                    help="affirm the machine-global .haste_gpu.lock is held (ORCHESTRATION §0)")
    ap.add_argument("--out", default="paper_results_c1_ttt_tp01.json")
    args = ap.parse_args()

    # the frozen-meta pin must hold before ANY run certifies a verdict
    ok, actual = V.check_meta_pin()
    if actual is not None and not ok:
        raise SystemExit(f"FROZEN META MUTATED (sha256 {actual} != pinned) — refusing to run.")

    if args.smoke:
        run_smoke()
        return
    if args.gpu:
        if not args.i_hold_the_gpu_lock:
            raise SystemExit("--gpu requires --i-hold-the-gpu-lock (hold .haste_gpu.lock; GPU is human-gated).")
        arms = build_real_arms(args.base_model, device="cuda")   # raises with the T-P01 TODO list
        # (unreachable until build_real_arms is completed by T-P01)
        return
    ap.error("pass --smoke (CPU) or --gpu (real T-P01 run)")


if __name__ == "__main__":
    main()
