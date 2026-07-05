#!/usr/bin/env python3
"""CPU self-test for scripts/eval_o12_matched_budget.py — pure logic, NO GPU / NO model.

Exercises the selection + assembly + trial-schema logic that the O12 matched-budget harness
depends on, with a fake word-level tokenizer and (for haste_sel) a fake model/scorer on CPU.
The GPU arm runners are asserted importable but NEVER invoked.

Run:
    /home/andbu/miniconda3/envs/ml/bin/python scripts/test_o12_harness.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_o12_matched_budget as H


# ── fakes ─────────────────────────────────────────────────────────────────────

class FakeTokenizer:
    """Word-level tokenizer: token count == number of whitespace-split words. Deterministic
    id assignment so encode/decode round-trip and token counts are controllable in tests."""
    def __init__(self):
        self.vocab = {}
        self.inv = {}
        self.next_id = 10
        self.eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = self.next_id
                self.inv[self.next_id] = w
                self.next_id += 1
            ids.append(self.vocab[w])
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.inv.get(i, "?") for i in ids)


class FakeModel:
    """Returns deterministic hidden states; shape (1, C, 4). Never touches CUDA."""
    def __call__(self, input_ids, output_hidden_states=False):
        B, C = input_ids.shape
        hs = torch.zeros(1, C, 4)
        return SimpleNamespace(hidden_states=[hs])


class FakeScorer:
    """Per-chunk score = local position (arange). So the last token of each full chunk scores
    highest — a controllable, deterministic pattern for the global-top-k test."""
    def __call__(self, hidden_states):
        B, C, D = hidden_states.shape
        return torch.arange(C, dtype=torch.float).reshape(1, C)


# ── tests ──────────────────────────────────────────────────────────────────────

def test_assembler():
    tok = FakeTokenizer()
    instr = H.INSTRUCTION
    question = "who wrote hamlet"
    sel = [111, 222, 333]
    got = H.assemble(instr, sel, question, tok)
    expected = (tok.encode(instr + "\n\n", add_special_tokens=False)
                + sel
                + tok.encode(f"\nQuestion: {question}\nAnswer:", add_special_tokens=False))
    assert got == expected, "assembler must be instr_ids + selected + question_ids"
    # selected ids appear contiguously, un-reordered, between instr and question.
    n_instr = len(tok.encode(instr + "\n\n", add_special_tokens=False))
    assert got[n_instr:n_instr + len(sel)] == sel
    # noctx_0: empty selection => instr + question only.
    got0 = H.assemble(instr, [], question, tok)
    assert got0 == expected[:n_instr] + expected[n_instr + len(sel):]
    print("  ok  test_assembler")


def test_truncation():
    ctx = list(range(1000, 1000 + 500))          # 500 tokens
    sel = H.select_truncation(ctx, budget=256)
    assert len(sel) == 256
    assert sel == ctx[-256:], "truncation must be the LAST budget tokens"
    # shorter-than-budget context => take all.
    short = list(range(50))
    assert H.select_truncation(short, budget=256) == short
    print("  ok  test_truncation")


def test_contiguous_runs():
    assert H.count_contiguous_runs([]) == 0
    assert H.count_contiguous_runs([5]) == 1
    assert H.count_contiguous_runs([1, 2, 3]) == 1
    assert H.count_contiguous_runs([1, 2, 3, 7, 8, 10]) == 3
    assert H.count_contiguous_runs([0, 2, 4, 6]) == 4
    print("  ok  test_contiguous_runs")


def test_topk_positions():
    scores = torch.tensor([0.1, 0.9, 0.5, 0.9, 0.2])
    assert H.topk_positions(scores, 2) == [1, 3], "top-2 by score, sorted ascending"
    assert H.topk_positions(scores, 0) == []
    assert H.topk_positions(torch.zeros(0), 5) == []
    # k > len => all positions, sorted.
    assert H.topk_positions(scores, 99) == [0, 1, 2, 3, 4]
    print("  ok  test_topk_positions")


def test_bm25_exactly_256():
    tok = FakeTokenizer()
    # 3 passages of 120 words each: "Passage i: " adds 2 tokens => 122 tokens each = 366 > 256.
    # No query overlap => all-tie => ascending index order [0,1,2]; passages 0,1 full (244),
    # passage 2 truncated to 12 => exactly 256.
    passages = [" ".join(f"a{p}w{j}" for j in range(120)) for p in range(3)]
    question = "zzz nomatch query"
    sel = H.select_bm25(passages, question, tok, budget=256)
    assert len(sel) == 256, f"hard-fill must be exactly 256, got {len(sel)}"
    # document-order presentation: sel == encode(P1) + encode(P2) + encode(P3)[:12].
    p0 = tok.encode(f"Passage 1: {passages[0]}", add_special_tokens=False)
    p1 = tok.encode(f"Passage 2: {passages[1]}", add_special_tokens=False)
    p2 = tok.encode(f"Passage 3: {passages[2]}", add_special_tokens=False)
    expected = p0 + p1 + p2[:256 - len(p0) - len(p1)]
    assert sel == expected, "bm25 must present chosen passages in ASCENDING document order"
    print("  ok  test_bm25_exactly_256")


def test_bm25_context_smaller_than_budget():
    tok = FakeTokenizer()
    # 2 tiny passages: "Passage i: w w w w w" = 7 tokens each => 14 < 256, take all.
    passages = ["w w w w w", "x x x x x"]
    sel = H.select_bm25(passages, "no match", tok, budget=256)
    p0 = tok.encode("Passage 1: w w w w w", add_special_tokens=False)
    p1 = tok.encode("Passage 2: x x x x x", add_special_tokens=False)
    assert sel == p0 + p1, "context < budget => take all passages in doc order"
    assert len(sel) == 14
    print("  ok  test_bm25_context_smaller_than_budget")


def test_bm25_docorder_and_tiebreak():
    tok = FakeTokenizer()
    # Query term "zeta" appears in only passages 1 (tf=1) and 3 (tf=2) out of 5 (<half => IDF>0),
    # so BM25 ranks [3, 1, ...] (idx3 first, OUT of document order). Set budget = len(P2)+len(P4)
    # so exactly {1,3} are chosen. Output MUST be re-sorted to ascending doc order (P2 then P4),
    # proving the higher-ranked LATER-index passage is placed AFTER the lower-index one.
    passages = [
        "alpha alpha alpha",             # idx0 no match
        "zeta beta beta beta",           # idx1 match tf=1
        "gamma gamma gamma",             # idx2 no match
        "zeta zeta delta delta delta",   # idx3 match tf=2 (ranks FIRST)
        "omega omega omega",             # idx4 no match
    ]
    question = "zeta"
    p1 = tok.encode("Passage 2: zeta beta beta beta", add_special_tokens=False)
    p3 = tok.encode("Passage 4: zeta zeta delta delta delta", add_special_tokens=False)
    budget = len(p1) + len(p3)
    sel = H.select_bm25(passages, question, tok, budget=budget)
    assert sel == p1 + p3, "chosen {1,3} presented in ascending doc order (P2 then P4)"
    assert len(sel) == budget

    # tie-break determinism: all-tie (no query terms) => lowest indices, reproducible.
    tie_passages = [" ".join(f"w{i}_{j}" for j in range(30)) for i in range(5)]
    a = H.select_bm25(tie_passages, "nomatchquery", tok, budget=100)
    b = H.select_bm25(tie_passages, "nomatchquery", tok, budget=100)
    assert a == b, "bm25 selection must be deterministic on ties"
    # lowest-index passages chosen first: sel must START with Passage 1's tokens.
    first = tok.encode(f"Passage 1: {tie_passages[0]}", add_special_tokens=False)
    assert a[:len(first)] == first, "tie-break must prefer ASCENDING passage index"
    print("  ok  test_bm25_docorder_and_tiebreak")


def test_structured_trial_schema():
    rng = np.random.default_rng(0)
    tqa = [{"question": f"q{i} question text", "answers": [f"ans{i}"],
            "primary_answer": f"ans{i}"} for i in range(5)]
    filler = ["filler text block " * 200, "another filler passage " * 200]
    trials = H.generate_structured_rag_tqa_trials(tqa, filler, rng, ctx_len=1024, n=5)
    assert len(trials) == 5
    required = {"instruction", "passages", "question", "answers", "ctx_len", "gold_idx"}
    for t in trials:
        assert required.issubset(t.keys()), f"missing fields: {required - set(t.keys())}"
        assert isinstance(t["passages"], list) and len(t["passages"]) >= 1
        assert t["instruction"] == H.INSTRUCTION
        assert t["ctx_len"] == 1024
        # gold_idx points to the gold passage (verbatim-contains the question).
        gold = t["passages"][t["gold_idx"]]
        assert t["question"] in gold, "gold_idx must locate the gold passage"
        assert gold.startswith("According to established sources"), "gold-template leakage"
        # each passage is a RAW string WITHOUT the numbering prefix.
        assert not gold.startswith("Passage "), "passages stored WITHOUT 'Passage i:' prefix"
    print("  ok  test_structured_trial_schema")


def test_context_stream_numbering():
    passages = ["first passage", "second passage", "third"]
    txt = H.context_stream_text(passages)
    assert txt == "Passage 1: first passage\n\nPassage 2: second passage\n\nPassage 3: third"
    print("  ok  test_context_stream_numbering")


def test_haste_selection_logic_with_fakes():
    """select_haste_positions end-to-end on CPU with a fake model+scorer (no CUDA).

    Context 250 tokens, chunk_size=100 => chunks [100,100,50] (LAST partial INCLUDED — the
    full-context-candidacy fix). FakeScorer scores = local arange, so global scores are
    [0..99, 0..99, 0..49]. The two 99s (global pos 99 and 199) are the top-2 => sorted
    [99,199], 2 contiguous runs."""
    ctx = list(range(1000, 1250))   # 250 distinct token ids
    scores = H.score_context_positions(FakeModel(), FakeScorer(), ctx,
                                       device="cpu", chunk_size=100)
    assert scores.numel() == 250, "must score EVERY token incl. the last partial chunk"
    assert scores[249].item() == 49.0 and scores[99].item() == 99.0

    pos, n_runs = H.select_haste_positions(FakeModel(), FakeScorer(), ctx,
                                           budget=2, device="cpu", chunk_size=100)
    assert pos == [99, 199], f"global top-2 positions, sorted; got {pos}"
    assert n_runs == 2
    # budget larger than context => all positions, single run.
    pos_all, runs_all = H.select_haste_positions(FakeModel(), FakeScorer(), ctx,
                                                 budget=9999, device="cpu", chunk_size=100)
    assert pos_all == list(range(250)) and runs_all == 1
    print("  ok  test_haste_selection_logic_with_fakes")


def test_gpu_arms_importable_not_invoked():
    """GPU arm runners exist and are callable, but are NEVER invoked in this self-test."""
    for name in ("run_noctx_0", "run_truncation_256", "run_bm25_256", "run_haste_sel_256",
                 "run_haste_passage_256", "run_kv_evict_256", "run_full", "run_haste_256",
                 "prune_kv", "select_haste_passage", "load_scorer"):
        assert callable(getattr(H, name)), f"{name} must be importable/callable"
    # constants match the frozen spec.
    assert H.BUDGET == 256
    assert H.KV_BUDGET == 192 and H.KV_WINDOW == 64
    assert H.KV_BUDGET + H.KV_WINDOW == 256, "kv slots must be 256, NOT 320"
    assert H.CHUNK_SIZE == 2048 and H.MAX_GEN == 32
    assert set(H.BLOCK_A) == {"noctx_0", "truncation_256", "bm25_256", "haste_sel_256", "haste_passage_256"}
    assert set(H.BLOCK_B) == {"kv_evict_256", "haste_256", "full"}
    print("  ok  test_gpu_arms_importable_not_invoked")


def main():
    print("O12 harness CPU self-test (no GPU, no model):")
    tests = [
        test_assembler,
        test_truncation,
        test_contiguous_runs,
        test_topk_positions,
        test_bm25_exactly_256,
        test_bm25_context_smaller_than_budget,
        test_bm25_docorder_and_tiebreak,
        test_structured_trial_schema,
        test_context_stream_numbering,
        test_haste_selection_logic_with_fakes,
        test_gpu_arms_importable_not_invoked,
    ]
    for t in tests:
        t()
    print(f"\nALL {len(tests)} CPU self-tests PASSED.")


if __name__ == "__main__":
    main()
