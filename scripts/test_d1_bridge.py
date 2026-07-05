#!/usr/bin/env python3
"""CPU self-test for scripts/d1_bridge_selector.py — pure bridge/selection logic, NO GPU/model.
Run: /home/andbu/miniconda3/envs/ml/bin/python scripts/test_d1_bridge.py
"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d1_bridge_selector as D
from test_o12_harness import FakeTokenizer


def build_ctx(passages, tok):
    """Construct ctx_ids + per-passage token-index spans manually (FakeTokenizer isn't callable, so we
    can't use the real _passage_token_spans; two_pass_bridge takes ctx_ids/spans as args anyway)."""
    ctx_ids, spans = [], []
    for i, p in enumerate(passages):
        ids = tok.encode(f"Passage {i + 1}: {p}", add_special_tokens=False)
        spans.append(list(range(len(ctx_ids), len(ctx_ids) + len(ids))))
        ctx_ids.extend(ids)
    return ctx_ids, spans


def test_top_window():
    # scores over 10 ctx positions; a passage span = positions [2..9]; best L=3 window = the 3 with max sum.
    # unique max: [4,5,6]=9+8+7=24 (vs [3,4,5]=1+9+8=18, [5,6,7]=8+7+0=15).
    scores = torch.tensor([0., 0., 1., 1., 9., 8., 7., 0., 0., 0.])
    span = [2, 3, 4, 5, 6, 7, 8, 9]
    win = D.top_window(scores, span, L=3)
    assert win == [4, 5, 6], win
    # span shorter than L -> whole span
    assert D.top_window(scores, [2, 3], L=8) == [2, 3]
    print("  ok  test_top_window")


def test_boost_score_vec():
    v = D.boost_score_vec(6, {1, 4})
    assert np.isinf(v[1]) and np.isinf(v[4])
    assert v[0] == -1 and v[2] == -1 and v[3] == -1 and v[5] == -1   # dist-1 to nearest boosted
    # a passage equidistant is min-distance to ANY boosted
    v2 = D.boost_score_vec(6, {0})
    assert v2[3] == -3 and v2[5] == -5
    print("  ok  test_boost_score_vec")


def test_pick_hop2():
    ps = [0.9, 0.1, 0.8, 0.7]
    assert D.pick_hop2(ps, hop1_idx=0) == 2, "top non-hop1"
    assert D.pick_hop2(ps, hop1_idx=2) == 0
    # degenerate: only one passage
    assert D.pick_hop2([0.5], hop1_idx=0) == 0
    print("  ok  test_pick_hop2")


def test_answer_hop_and_allgolds():
    assert D.answer_hop_hit([1, 3, 5], [3]) == 1.0
    assert D.answer_hop_hit([1, 5], [3]) == 0.0
    assert D.all_golds_recall([1, 3], [1, 3]) == 1.0
    assert D.all_golds_recall([1], [1, 3]) == 0.5
    print("  ok  test_answer_hop_and_allgolds")


def test_two_pass_bridge_end_to_end_with_fake_scorer():
    """Controlled two-pass: pass-1 (question) points at passage 0 and puts mass on its bridge token;
    pass-2 (question ⊕ bridge) points at passage 2 (the answer hop). Verify hop1=0, hop2=2, bridge extracted."""
    tok = FakeTokenizer()
    passages = ["alpha BRIDGEWORD beta gamma", "delta epsilon zeta", "the answer is Napoleon here now"]
    # build ctx_ids + spans the way _passage_token_spans would (numbered stream)
    ctx_ids, spans = build_ctx(passages, tok)

    # fake scorer: if the rendered query contains BRIDGEWORD -> mass on passage 2; else -> mass on passage 0
    #   within passage 0, put the peak on the 'BRIDGEWORD' token so top_window extracts it.
    bridgeword_id = tok.vocab.get("BRIDGEWORD")
    def scorer(q_render_ids):
        q_text = tok.decode(q_render_ids)
        s = torch.zeros(len(ctx_ids))
        if "BRIDGEWORD" in q_text:                    # pass 2: after bridge is appended
            for j in spans[2]:
                s[j] = 5.0
        else:                                         # pass 1: point at passage 0, peak on BRIDGEWORD
            for j in spans[0]:
                s[j] = 1.0
                if ctx_ids[j] == bridgeword_id:
                    s[j] = 9.0
        return s

    out = D.two_pass_bridge(passages, "who", tok, ctx_ids, spans, scorer, bridge_L=1)
    assert out["hop1"] == 0, f"hop1 should be passage 0, got {out['hop1']}"
    assert "BRIDGEWORD" in out["bridge_str"], f"bridge should extract BRIDGEWORD, got {out['bridge_str']!r}"
    assert out["hop2"] == 2, f"hop2 (answer hop) should be passage 2, got {out['hop2']}"
    assert set(out["chosen_indices"]) >= {0, 2} or 2 in out["chosen_indices"], "selection includes the answer hop"
    # answer-hop hit: answer_gold = [2]
    assert D.answer_hop_hit(out["chosen_indices"], [2]) == 1.0
    print("  ok  test_two_pass_bridge_end_to_end_with_fake_scorer")


def test_wrong_bridge_changes_hop2():
    """With a WRONG bridge (not BRIDGEWORD), pass-2 does not point at passage 2 -> hop2 != 2 (the control)."""
    tok = FakeTokenizer()
    passages = ["alpha BRIDGEWORD beta", "delta epsilon", "the answer Napoleon"]
    ctx_ids, spans = build_ctx(passages, tok)
    def scorer(q_render_ids):
        q_text = tok.decode(q_render_ids); s = torch.zeros(len(ctx_ids))
        if "BRIDGEWORD" in q_text:
            for j in spans[2]: s[j] = 5.0
        else:
            for j in spans[0]: s[j] = 1.0
        return s
    # wrong bridge = "NONSENSE" (not BRIDGEWORD) -> pass2 query has no BRIDGEWORD -> scorer stays on passage 0
    out = D.two_pass_bridge(passages, "who", tok, ctx_ids, spans, scorer, bridge_L=1, bridge_override="NONSENSE")
    assert out["hop2"] != 2, "wrong bridge must NOT surface the answer hop (control works)"
    print("  ok  test_wrong_bridge_changes_hop2")


def main():
    print("D1 bridge-selector CPU self-test (no GPU/model):")
    tests = [test_top_window, test_boost_score_vec, test_pick_hop2, test_answer_hop_and_allgolds,
             test_two_pass_bridge_end_to_end_with_fake_scorer, test_wrong_bridge_changes_hop2]
    for t in tests:
        t()
    print(f"\nALL {len(tests)} D1 CPU self-tests PASSED.")


if __name__ == "__main__":
    main()
