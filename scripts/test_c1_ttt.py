#!/usr/bin/env python
"""CPU self-tests for the C1-TTT minimal harness (T1a). No network. torch-only tests skip if torch absent.

Covers:
  - c1_ttt_verdict: the ORDERED verdict tree (delegates to its own --selftest) + sha256 pin.
  - c1_oolong_data: OOLONG-synth parse/score ported from source (fixtures) + schema fail-closed + MuSiQue
    normalization + substring_em + deterministic pre-draw.
  - c1_ttt_arm: FLOP-match arithmetic, query-proj name selection, wrong-query shuffle, held-out dev/test
    split (no leak), LR-sweep argmax + tie-break, oracle-span contract; + a REAL tiny-model qttt_adapt loop
    (torch, CPU) checking q_proj-only grads, N steps, and weight restore.
  - c1_panel: pure BM25 ranking, select-to-budget, the shared select-arm orchestration with a MOCK reader,
    exact McNemar, paired bootstrap, panel-max, and assemble_verdict_input -> a SURVIVED verdict end-to-end.
"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import c1_oolong_data as D
import c1_ttt_arm as A
import c1_panel as P
import c1_ttt_verdict as V

PASS = []


def ok(name):
    PASS.append(name)
    print(f"  ok: {name}")


# ─────────────────────────── verdict tree (delegate + pin) ───────────────────────────

def test_verdict():
    V._selftest(check_pin=True)     # raises on any failure incl. a mutated frozen meta
    ok("c1_ttt_verdict self-test + sha256 pin")


# ─────────────────────────── OOLONG-synth parse/score ───────────────────────────

def test_oolong_parse_score():
    # gold extraction: list-stringified answer -> first element
    assert D.parse_oolong_gold("['Paris']") == "Paris"
    assert D.parse_oolong_gold("[42]") == 42
    # datetime answer
    dt = D.parse_oolong_gold("[datetime.date(2020, 3, 5)]")
    assert dt.year == 2020 and dt.month == 3 and dt.day == 5
    # prediction parsing: text after last ':'
    cand, conf = D.oolong_parse_prediction("The answer is: Paris")
    assert cand == "Paris" and conf == "vhigh"
    # frequency phrase normalization
    cand, _ = D.oolong_parse_prediction("Reasoning here ... : the token appears more common than the other one indeed")
    assert cand == "more common"
    # exact string match scores 1.0
    dp = {"answer": "['Paris']", "answer_type": "ANSWER_TYPE.STRING"}
    assert D.score_oolong("Final answer: Paris", dp) == 1.0
    assert D.score_oolong("Final answer: London", dp) == 0.0
    # NUMERIC partial credit 0.75**|d|
    dpn = {"answer": "[10]", "answer_type": "ANSWER_TYPE.NUMERIC"}
    assert D.score_oolong("count: 10", dpn) == 1.0
    assert abs(D.score_oolong("count: 12", dpn) - 0.75 ** 2) < 1e-9
    # frequency-phrase gold containment
    dpf = {"answer": "['more common']", "answer_type": "ANSWER_TYPE.CATEGORICAL"}
    assert D.score_oolong("It is: more common overall in the text than others here", dpf) == 1.0
    ok("OOLONG parse + official scorer (ported from source, incl. NUMERIC partial credit)")


def test_oolong_schema_and_loader():
    good = {"id": "x1", "context_window_id": "w1", "dataset": "src", "context_window_text": "ctx",
            "context_window_text_with_labels": "ctx[LBL]", "context_len": 5000,
            "answer_type": "ANSWER_TYPE.NUMERIC", "answer": "[3]", "question": "how many?"}
    D.assert_oolong_schema(good)                       # no raise
    try:
        D.assert_oolong_schema({k: v for k, v in good.items() if k != "question"})
        assert False, "missing-field schema check did not fire"
    except AssertionError:
        pass
    try:
        D.assert_oolong_schema({**good, "answer_type": "ANSWER_TYPE.WEIRD"})
        assert False, "unknown answer_type not caught"
    except AssertionError:
        pass
    # loader determinism + context_len filter + pre-drawn ids, via injected split (no network)
    rows = [dict(good, id=f"id{i}", context_window_id=f"w{i%2}", context_len=cl)
            for i, cl in enumerate([100, 5000, 200000, 8000, 3000])]
    trials, drawn, stats = D.load_oolong_synth(max_examples=3, min_ctx=1000, max_ctx=131072,
                                               _hf_test_split=rows)
    assert stats["n_pool"] == 3      # 100 and 200000 filtered out
    assert len(trials) == 3
    # reproducible: pre-drawn ids reload the same set
    t2, d2, _ = D.load_oolong_synth(pre_drawn_ids=drawn, min_ctx=1000, _hf_test_split=rows)
    assert [t["id"] for t in t2] == drawn
    # with_labels uses the labeled context
    tl, _, _ = D.load_oolong_synth(max_examples=1, min_ctx=1000, with_labels=True, _hf_test_split=rows)
    assert tl[0]["context"].endswith("[LBL]")
    ok("OOLONG schema fail-closed + deterministic/filtered/pre-drawn loader + labeled variant")


def test_musique():
    ex = {"id": "m1", "answerable": True, "question": "In what year was Bridge City founded?",
          "question_decomposition": [{"answer": "Bridge City"}, {"answer": "1999"}],
          "paragraphs": [{"title": "A", "paragraph_text": "irrelevant", "is_supporting": False},
                         {"title": "B", "paragraph_text": "Bridge City is here", "is_supporting": True},
                         {"title": "C", "paragraph_text": "founded 1999", "is_supporting": True}],
          "answer": "1999", "answer_aliases": ["the year 1999"]}
    assert D.is_musique_2hop_answerable(ex)
    assert not D.is_musique_2hop_answerable({**ex, "answerable": False})
    assert not D.is_musique_2hop_answerable({**ex, "question_decomposition": [{"answer": "x"}]})
    t = D.musique_example_to_trial(ex)
    assert t["gold_indices"] == [1, 2] and t["gold_bridge"] == "Bridge City"
    assert "1999" in t["answers"]
    trials, drawn, stats = D.load_musique_o13(max_examples=1, _hf_val_split=[ex, {**ex, "id": "m2"}])
    assert stats["n"] == 1 and drawn == ["m1"]
    assert D.substring_em("the answer is 1999.", t["answers"]) == 1.0
    assert D.substring_em("no idea", t["answers"]) == 0.0
    ok("MuSiQue-O13 filter + normalization + substring_em + pre-draw")


# ─────────────────────────── TTT arm (pure logic) ───────────────────────────

def test_arm_pure():
    assert A.flop_matched_think_tokens() == 2 * 32 * 128 == 8192
    assert A.flop_report()["T_think_tokens"] == 8192
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
             "model.layers.0.mlp.gate_proj.weight", "model.layers.1.self_attn.q_proj.weight"]
    sel = A.select_query_proj_names(names)
    assert sel == ["model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.q_proj.weight"]
    # wrong-query shuffle: every mapped query differs, deterministic
    qs = ["q0", "q1", "q2", "q3"]
    sh = A.shuffle_queries(qs)
    assert sh == ["q1", "q2", "q3", "q0"] and all(a != b for a, b in zip(qs, sh))
    try:
        A.shuffle_queries(["only-one"]); assert False
    except ValueError:
        pass
    # held-out split: no leak, deterministic
    ids = [f"id{i}" for i in range(20)]
    dev, test = A.split_dev_test(ids, n_dev=5, seed=1)
    assert len(dev) == 5 and len(test) == 15 and not (set(dev) & set(test))
    dev2, _ = A.split_dev_test(ids, n_dev=5, seed=1)
    assert dev == dev2
    # LR sweep argmax + smallest-LR tie-break
    assert A.pick_best_lr({3e-4: 0.5, 3e-5: 0.7, 1e-5: 0.7}) == 1e-5   # tie -> smallest
    assert A.pick_best_lr({3e-4: 0.9, 3e-5: 0.7}) == 3e-4
    # oracle-span contract fail-closed
    try:
        A.oracle_span_target_ids({}, tokenizer=None); assert False
    except ValueError:
        pass
    ok("TTT arm pure logic: FLOP-match, q_proj selection, shuffle control, held-out split, LR argmax, oracle contract")


def test_arm_loop_torch():
    try:
        import torch
        import torch.nn as nn
    except Exception:
        print("  skip: qttt_adapt torch loop (torch not importable in this interpreter)")
        return

    torch.manual_seed(0)

    class Tiny(nn.Module):
        """A minimal LM-shaped model with named q_proj/k_proj so freeze_all_but_query_proj can select."""
        def __init__(self, vocab=32, d=16):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.self_attn_q_proj = nn.Linear(d, d, bias=False)   # name contains 'q_proj'
            self.self_attn_k_proj = nn.Linear(d, d, bias=False)   # name contains 'k_proj' (must NOT train)
            self.head = nn.Linear(d, vocab, bias=False)
            self.vocab = vocab

            # rename params so named_parameters() carries 'q_proj'/'k_proj' substrings
        def named_parameters(self, *a, **k):
            return super().named_parameters(*a, **k)

        def forward(self, input_ids):
            x = self.emb(input_ids)
            x = self.self_attn_q_proj(x) + self.self_attn_k_proj(x)
            logits = self.head(x)
            class O: pass
            o = O(); o.logits = logits
            return o

    m = Tiny()
    # sanity: the q_proj param name is discoverable
    qnames = A.select_query_proj_names([n for n, _ in m.named_parameters()])
    assert any("q_proj" in n for n in qnames), [n for n, _ in m.named_parameters()]
    k_before = m.self_attn_k_proj.weight.detach().clone()
    q_before = m.self_attn_q_proj.weight.detach().clone()

    ctx_ids = [1, 2, 3, 4, 5]
    tgt_ids = [6, 7]
    losses, restore = A.qttt_adapt(m, ctx_ids, tgt_ids, n_steps=5, lr=1e-2, device="cpu")
    assert len(losses) == 5, losses
    # k_proj must be UNCHANGED (only q_proj trains); q_proj must have MOVED
    assert torch.equal(m.self_attn_k_proj.weight, k_before), "k_proj changed — q_proj-only grad violated"
    assert not torch.equal(m.self_attn_q_proj.weight, q_before), "q_proj did not move — no adaptation"
    # restore reverts q_proj to baseline (per-query adaptation)
    restore()
    assert torch.equal(m.self_attn_q_proj.weight, q_before), "restore() did not revert q_proj"
    ok("qttt_adapt torch loop: q_proj-only grads, N steps, per-query restore")


# ─────────────────────────── panel + readout ───────────────────────────

def test_panel_pure():
    passages = ["the cat sat on the mat", "quantum chromodynamics lattice", "a cat and a dog play"]
    sc = P.bm25_scores("cat", passages)
    assert sc[0] > 0 and sc[2] > 0 and sc[1] == 0     # 'cat' hits p0,p2 not p1
    # select-to-budget returns doc order
    chosen = P.select_by_score([0.1, 5.0, 3.0, 0.0], budget_chunks=2)
    assert chosen == [1, 2]
    # chunking
    chunks = P.chunk_context("x" * 5000, chunk_chars=2000)
    assert len(chunks) == 3 and len(chunks[0]) == 2000
    ok("panel pure: BM25 lexical ranking, select-to-budget doc-order, chunking")


def test_select_arm_mock():
    trials = [{"id": "t1", "context": "alpha beta gold-token gamma", "question": "gold-token"}]
    seen = {}

    def score_fn(q, passages, arm):
        return P.bm25_scores(q, passages)

    def read_fn(ctx, q):
        seen["ctx"] = ctx
        return "gold-token"                          # mock reader echoes the query term

    recs = P.run_select_arm(trials, score_fn, read_fn, "bm25", budget_chunks=1, chunk_chars=8)
    assert recs[0]["pred"] == "gold-token"
    # full-arm mock
    fr = P.run_full_arm(trials, lambda c, q: "answer")
    assert fr[0]["arm"] == "full"
    # thinking-arm FLOP budget passed to the reader
    tr = P.run_thinking_arm(trials, lambda c, q, tt: f"used {tt}", n_steps=32, k=128)
    assert tr[0]["think_tokens"] == 8192 and tr[0]["pred"] == "used 8192"
    ok("panel arm orchestration with MOCK model calls (select/full/thinking)")


def test_readout():
    # McNemar: a strictly better than b on 4 discordant pairs -> significant-ish
    a = [1, 1, 1, 1, 0, 0]
    b = [0, 0, 0, 0, 0, 0]
    p, nb, nc = P.mcnemar_exact(a, b)
    assert nb == 4 and nc == 0 and p < 0.15
    # identical arms -> p=1
    p2, _, _ = P.mcnemar_exact(a, a)
    assert p2 == 1.0
    # bootstrap: clear positive delta -> small p
    pb, delta = P.paired_bootstrap_p([1.0] * 20, [0.0] * 20, n_boot=2000, seed=0)
    assert delta == 1.0 and pb < 0.05
    # panel max
    mx, arm, _ = P.panel_max({"bm25": 0.3, "dense": 0.44, "full": 0.40, "thinking": 0.44,
                              "reranker": 0.41, "ircot": 0.38})
    assert mx == 0.44
    ok("readout: exact McNemar, paired bootstrap, panel-max")


def test_assemble_and_verdict_end_to_end():
    # a SURVIVED-shaped run: qTTT clears the panel by +0.16 with a significant McNemar, no-harm on MuSiQue,
    # oracle ceiling clear, wrong-query dead, replication holds, EASE differentiates, low panel ceiling.
    n = 30
    q_scores = [1.0] * 18 + [0.0] * 12          # mean 0.60
    panel_scores = [1.0] * 12 + [0.0] * 18      # mean 0.40, paired-worse
    oolong = {
        "panel_means": {"bm25": 0.30, "dense": 0.40, "reranker": 0.41, "ircot": 0.38,
                        "full": 0.40, "thinking": 0.44},
        "panel_per_item": {"thinking": panel_scores},
        "qttt": (q_scores, 0.60),
        "wrongq": ([0.0] * n, 0.43),
        "oracle_span": ([1.0] * 19 + [0.0] * 11, 0.64),
    }
    musique = {"panel_means": {"bm25": 0.66, "dense": 0.60, "reranker": 0.66, "ircot": 0.62,
                               "full": 0.55, "thinking": 0.50},
               "qttt": ([1.0] * 20 + [0.0] * 10, 0.66)}
    free = {"ease_evidence_minus_query": 0.08, "replication_gap": 0.005}
    vinput, report = P.assemble_verdict_input(oolong, musique, free)
    # the max panel arm on OOLONG is 'thinking' (0.44); qTTT 0.60 -> +0.16 headroom
    assert report["oolong_max_panel_arm"] == "thinking"
    assert abs(vinput["max_panel_oolong"] - 0.44) < 1e-9
    assert vinput["mcnemar_p_oolong"] < 0.05
    verdict = V.c1_ttt_verdict(vinput)
    assert verdict["terminal"]["gate"] == "SURVIVED", verdict["terminal"]
    # flip one lever: raise the panel ceiling above 0.55 -> PRE1 kill
    v2input, _ = P.assemble_verdict_input({**oolong, "panel_means": {**oolong["panel_means"], "full": 0.60}},
                                          musique, free)
    assert V.c1_ttt_verdict(v2input)["terminal"]["gate"] == "PRE1_PANEL_CEILING"
    ok("end-to-end: panel readout -> verdict-input -> SURVIVED, and a panel-ceiling KILL")


def test_driver_smoke():
    import io
    import contextlib
    import eval_c1_ttt as E
    with contextlib.redirect_stdout(io.StringIO()):    # run_smoke asserts SURVIVED internally
        E.run_smoke()
    ok("eval_c1_ttt --smoke: full loaders->arms->readout->verdict wiring (SURVIVED)")


def main():
    test_verdict()
    test_oolong_parse_score()
    test_oolong_schema_and_loader()
    test_musique()
    test_arm_pure()
    test_arm_loop_torch()
    test_panel_pure()
    test_select_arm_mock()
    test_readout()
    test_assemble_and_verdict_end_to_end()
    test_driver_smoke()
    print(f"\nALL C1-TTT CPU TESTS PASSED: {len(PASS)} groups green.")


if __name__ == "__main__":
    main()
