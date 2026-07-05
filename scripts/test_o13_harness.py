#!/usr/bin/env python3
"""CPU self-test for scripts/eval_o13_arms.py — pure selection/aggregation/readout logic, NO GPU.

Covers the shared scored hard-fill (MAJOR-3), oracle score vectors + gold-only, the passage aggregator,
gold-recall, cell-B single-variable rewrite (fail-closed), and the crux/R1/control readout verdict tree.
The GPU scorers are asserted importable but never invoked.

Run: /home/andbu/miniconda3/envs/ml/bin/python scripts/test_o13_harness.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_o13_arms as O
from test_o12_harness import FakeTokenizer


def test_shared_hardfill_matches_bm25_semantics():
    """select_passages_by_score must reproduce select_bm25's hard-fill: exactly-256, doc order, tie-break."""
    tok = FakeTokenizer()
    passages = [" ".join(f"a{p}w{j}" for j in range(120)) for p in range(3)]  # 122 tok each
    # all-equal score -> ascending index; P0,P1 full (244), P2 truncated to 12 => 256
    sel, chosen = O.select_passages_by_score(passages, np.zeros(3), tok, budget=256)
    assert len(sel) == 256 and chosen == [0, 1, 2]
    p0 = tok.encode("Passage 1: " + passages[0]); p1 = tok.encode("Passage 2: " + passages[1])
    p2 = tok.encode("Passage 3: " + passages[2])
    assert sel == p0 + p1 + p2[:256 - len(p0) - len(p1)], "doc-order presentation"
    # a higher score on a LATER passage must still be presented in ascending doc order
    sv = np.array([0.0, 0.0, 9.0])                 # P2 ranks first
    budget = len(p2) + len(p0)
    sel2, chosen2 = O.select_passages_by_score(passages, sv, tok, budget=budget)
    assert chosen2 == [0, 2] and sel2 == p0 + p2, "chosen {0,2} in ascending doc order"
    print("  ok  test_shared_hardfill_matches_bm25_semantics")


def test_oracle_score_vec_and_gold_only():
    v = O.oracle_score_vec(6, gold_idx=3)
    assert np.isinf(v[3]) and v[3] > 0, "gold = +inf"
    # neighbors decrease with document distance from gold
    assert v[2] == -1 and v[4] == -1 and v[1] == -2 and v[5] == -2 and v[0] == -3
    tok = FakeTokenizer()
    passages = ["alpha beta", "the gold answer here", "gamma delta"]
    sel, chosen = O.gold_only_ids(passages, gold_idx=1, tokenizer=tok, budget=256)
    assert chosen == [1] and sel == tok.encode("Passage 2: the gold answer here")
    assert len(sel) <= 256
    # oracle_256 picks gold FIRST then nearest neighbors, doc order
    sv = O.oracle_score_vec(3, gold_idx=1)
    sel_o, chosen_o = O.select_passages_by_score(passages, sv, tok, budget=256)
    assert 1 in chosen_o and chosen_o == sorted(chosen_o)
    print("  ok  test_oracle_score_vec_and_gold_only")


def test_passage_aggregator_mean_top8():
    # 3 passages worth of token scores; verify mean-of-top-k per span, empty-span guard
    scores = torch.tensor([1., 2., 3., 4., 5., 0., 0., 9., 9., 9.])
    spans = [[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]]
    ps = O.passage_scores_from_token_scores(scores, spans, topk_agg=8)
    assert abs(ps[0] - np.mean([5, 4, 3, 2, 1])) < 1e-6      # all 5 (top-8 caps at 5)
    assert abs(ps[1] - 0.0) < 1e-6
    assert abs(ps[2] - 9.0) < 1e-6
    assert O.passage_scores_from_token_scores(scores, [[]], 8)[0] == -1e9, "empty span guard"
    print("  ok  test_passage_aggregator_mean_top8")


def test_answer_in_ids():
    tok = FakeTokenizer()
    sel = tok.encode("the capital is Paris today")
    assert O.answer_in_ids(sel, ["paris"], tok) is True
    assert O.answer_in_ids(sel, ["london"], tok) is False
    print("  ok  test_answer_in_ids")


def test_cellB_single_variable_rewrite():
    tok = FakeTokenizer()
    trials = [{"instruction": "I", "passages": ["filler one", "GOLD orig q Napoleon", "filler two"],
               "question": "who", "answers": ["Napoleon"], "gold_idx": 1, "ctx_len": 1024}]
    rewrite = {"0": "Passage-natural: the emperor was Napoleon indeed."}
    out = O.apply_cellB_gold_rewrite(trials, rewrite)
    assert out[0]["passages"][1] == rewrite["0"], "only gold_idx replaced"
    assert out[0]["passages"][0] == "filler one" and out[0]["passages"][2] == "filler two", "filler intact"
    assert out[0]["question"] == "who" and out[0]["answers"] == ["Napoleon"] and out[0]["gold_idx"] == 1
    assert trials[0]["passages"][1] == "GOLD orig q Napoleon", "cell A trial NOT mutated (deep copy)"
    # fail-closed: answer must survive the rewrite
    try:
        O.apply_cellB_gold_rewrite(trials, {"0": "no answer token here"})
        assert False, "should raise when answer not in rewrite"
    except AssertionError as e:
        assert "answer not in rewritten gold" in str(e)
    # fail-closed: missing rewrite
    try:
        O.apply_cellB_gold_rewrite(trials, {})
        assert False
    except SystemExit:
        pass
    print("  ok  test_cellB_single_variable_rewrite")


def _synthetic_cell(arm_means, gold_recall=None, bm25_gold_rate=None, n=200, seed=0):
    """Build a results dict whose per-trial binary scores have the requested cell mean (deterministic)."""
    rng = np.random.default_rng(seed)
    R = {}
    for arm, m in arm_means.items():
        k = int(round(m * n))
        sc = [1.0] * k + [0.0] * (n - k)
        rng.shuffle(sc)
        cell = {"mean": float(np.mean(sc)), "n": n, "scores": sc}
        if gold_recall and arm in gold_recall:
            gk = int(round(gold_recall[arm] * n))
            ais = [True] * gk + [False] * (n - gk); cell["answer_in_selection"] = ais
        if bm25_gold_rate is not None and arm == "bm25_256":
            gk = int(round(bm25_gold_rate * n))
            cell["selected_passage_indices"] = [[0] if i < gk else [1] for i in range(n)]
            cell["gold_idx"] = [0] * n
        R[arm] = {"per_ctx": {"16k": cell}}
    return {"results": R}


def _meta():
    return {"bars": {"crux_headroom": 0.15, "r1_headroom": 0.10, "r1_noninferiority": -0.05,
                     "scope_bm25_gold_selected": 0.8}}


def test_readout_crux_GO():
    # cell B: oracle 0.80 vs retrieval max 0.40 -> +0.40 >> 0.15, ci_lo>0, full>=0.5 -> PROGRAM GO
    A = _synthetic_cell({"full": 0.9, "bm25_256": 0.85, "dense_256": 0.8,
                         "oracle_256": 0.9, "oracle_gold_only_256": 0.88})
    B = _synthetic_cell({"full": 0.7, "bm25_256": 0.40, "dense_256": 0.35,
                         "oracle_256": 0.80, "oracle_gold_only_256": 0.82})
    v = O.compute_o13_readout({"A": A, "B": B}, _meta())["per_ctx"]["16k"]
    assert v["crux"]["PROGRAM"] == "GO", v["crux"]["PROGRAM"]
    assert v["crux"]["B"]["oracle_win"] == "oracle_gold_only_256"   # max of the two ceilings
    print("  ok  test_readout_crux_GO")


def test_readout_crux_STOP_and_scope():
    # all cells: oracle ~= retrieval (headroom ~0) -> STOP; bm25 hugs gold on B AND B2 -> SCOPED
    A = _synthetic_cell({"full": 0.9, "bm25_256": 0.66, "dense_256": 0.6,
                         "oracle_256": 0.66, "oracle_gold_only_256": 0.67})
    B = _synthetic_cell({"full": 0.7, "bm25_256": 0.64, "dense_256": 0.6,
                         "oracle_256": 0.65, "oracle_gold_only_256": 0.66}, bm25_gold_rate=0.9)
    B2 = _synthetic_cell({"full": 0.6, "bm25_256": 0.55, "dense_256": 0.58,
                          "oracle_256": 0.60, "oracle_gold_only_256": 0.60}, bm25_gold_rate=0.85)
    v = O.compute_o13_readout({"A": A, "B": B, "B2": B2}, _meta())["per_ctx"]["16k"]
    assert v["crux"]["PROGRAM"] == "NO_GO_STOP", v["crux"]["PROGRAM"]
    assert v["crux"]["scope_note"] and "SCOPED" in v["crux"]["scope_note"]
    print("  ok  test_readout_crux_STOP_and_scope")


def test_readout_nondiagnostic_cell_ignored():
    # cell B2 floors full (<0.5) -> NON-diagnostic -> excluded from crux; B alone drives verdict
    A = _synthetic_cell({"full": 0.9, "bm25_256": 0.66, "dense_256": 0.6,
                         "oracle_256": 0.66, "oracle_gold_only_256": 0.67})
    B = _synthetic_cell({"full": 0.7, "bm25_256": 0.64, "dense_256": 0.6,
                         "oracle_256": 0.65, "oracle_gold_only_256": 0.66}, bm25_gold_rate=0.9)
    B2 = _synthetic_cell({"full": 0.10, "bm25_256": 0.05, "dense_256": 0.05,
                          "oracle_256": 0.75, "oracle_gold_only_256": 0.75})   # full floored
    v = O.compute_o13_readout({"A": A, "B": B, "B2": B2}, _meta())["per_ctx"]["16k"]
    assert v["crux"]["B2"]["diagnostic"] is False, "B2 with full<0.5 must be non-diagnostic"
    assert v["crux"]["B2"]["GO"] is False, "a non-diagnostic cell cannot GO even with high oracle"
    assert v["crux"]["PROGRAM"] == "NO_GO_STOP", v["crux"]["PROGRAM"]
    print("  ok  test_readout_nondiagnostic_cell_ignored")


def test_readout_R1_and_control():
    # cell B: qattn 0.60 beats retrieval 0.40 by +0.20 (GO); wrongq 0.42 (~retrieval) -> control KILLS
    A = _synthetic_cell({"full": 0.9, "bm25_256": 0.85, "dense_256": 0.8, "oracle_256": 0.9,
                         "oracle_gold_only_256": 0.9, "qattn_256": 0.84, "qlik_256": 0.80,
                         "qattn_256_wrongq": 0.83})
    B = _synthetic_cell({"full": 0.7, "bm25_256": 0.40, "dense_256": 0.35, "oracle_256": 0.85,
                         "oracle_gold_only_256": 0.85, "qattn_256": 0.60, "qlik_256": 0.50,
                         "qattn_256_wrongq": 0.42},
                        gold_recall={"qattn_256": 0.9, "qattn_256_wrongq": 0.45}, seed=1)
    v = O.compute_o13_readout({"A": A, "B": B}, _meta())["per_ctx"]["16k"]
    assert v["r1"]["B"]["winning_arm"] == "qattn_256" and v["r1"]["B"]["n_candidates"] == 2
    assert v["r1"]["B"]["GO"] is True, v["r1"]["B"]
    assert v["r1"]["R1_GO"] is True
    assert v["control"]["B"]["wrongq_arm"] == "qattn_256_wrongq"
    assert v["control"]["B"]["KILLS_GAIN"] is True, v["control"]["B"]
    print("  ok  test_readout_R1_and_control")


def test_gpu_scorers_importable_not_invoked():
    for name in ("score_context_qattn", "score_passages_qlik", "score_context_pmi",
                 "run_oracle", "run_dense", "run_qattn", "run_qlik", "run_pmi",
                 "load_retrieval_heads", "load_dense_model", "dense_passage_scores", "_nll_per_token"):
        assert callable(getattr(O, name)), f"{name} must be importable"
    assert O.BUDGET == 256 and O.TOPK_AGG == 8
    assert O.R1_GO_CANDIDATES == ["qattn_256", "qlik_256"]
    assert O.WRONGQ_OF["qattn_256"] == "qattn_256_wrongq"
    assert O.BGE_MODEL_ID == "BAAI/bge-base-en-v1.5"
    print("  ok  test_gpu_scorers_importable_not_invoked")


def main():
    print("O13 harness CPU self-test (no GPU, no model):")
    tests = [test_shared_hardfill_matches_bm25_semantics, test_oracle_score_vec_and_gold_only,
             test_passage_aggregator_mean_top8, test_answer_in_ids, test_cellB_single_variable_rewrite,
             test_readout_crux_GO, test_readout_crux_STOP_and_scope, test_readout_nondiagnostic_cell_ignored,
             test_readout_R1_and_control, test_gpu_scorers_importable_not_invoked]
    for t in tests:
        t()
    print(f"\nALL {len(tests)} O13 CPU self-tests PASSED.")


if __name__ == "__main__":
    main()
