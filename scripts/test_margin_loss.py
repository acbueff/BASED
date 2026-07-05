#!/usr/bin/env python
"""CPU test for the E0/A8 contrastive margin loss + hard-negative label builder (RT-6a). NO GPU.

Covers cpu_tests_required_pre_GPU: "margin loss: gradient sign on a synthetic (gold>distractor) pair;
aligned-pair schema round-trips miner->loader->loss." Also a tiny CPU end-to-end train_query_selector
run with the margin ON (the head is a small MLP -> no base model). Run: `python scripts/test_margin_loss.py`.
"""
import os, sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.train_downstream_selector import (
    contrastive_margin_loss, span_scores_from_tokens, build_hard_negative_labels, train_query_selector,
)

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def raises(fn, exc=Exception):
    try:
        fn(); return False
    except exc:
        return True
    except Exception:
        return False


# 1) contrastive_margin_loss — satisfied pair is 0, violated pair is positive
ss = torch.tensor([2.0, 0.0, 1.0])   # span 0 = gold-ish high, span 1 = low
check("margin: satisfied pair (gold-distr >= margin) -> 0",
      float(contrastive_margin_loss(ss, [(0, 1)], margin=0.5)) == 0.0)
check("margin: violated pair (gold-distr < margin) -> positive",
      float(contrastive_margin_loss(ss, [(0, 1)], margin=3.0)) > 0.0)
check("margin: no pairs -> 0", float(contrastive_margin_loss(ss, [], margin=0.5)) == 0.0)

# 2) gradient sign — a violated pair pushes s[gold] UP and s[distractor] DOWN
s = torch.tensor([0.0, 0.0], requires_grad=True)
loss = contrastive_margin_loss(s, [(0, 1)], margin=1.0)   # margin - (0-0) = 1 > 0 -> violated
loss.backward()
check("margin gradient: d/ds[gold] < 0 (ascends gold), d/ds[distractor] > 0 (descends distractor)",
      s.grad[0].item() < 0 and s.grad[1].item() > 0)

# 3) span_scores_from_tokens — mean-pool over bounds, differentiable
tok = torch.tensor([1.0, 3.0, 10.0, 20.0], requires_grad=True)
sp = span_scores_from_tokens(tok, [(0, 2), (2, 4)])
check("span_scores_from_tokens: mean-pools each span", torch.allclose(sp, torch.tensor([2.0, 15.0])))
sp.sum().backward()
check("span_scores_from_tokens: differentiable (grad flows to tokens)", tok.grad is not None)

# 4) build_hard_negative_labels — round-trip a synthetic corpus
corpus = [{
    "chunk_ids": list(range(20)),
    "span_bounds": [[0, 5], [5, 10], [10, 15], [15, 20]],
    "gold_span_idx": [1],           # span 1 is the gold needle
    "distractor_span_idx": [2],     # span 2 is the matched CFI distractor
    "pairs": [[1, 2]],              # aligned (gold, distractor)
    "construction": "CFI",
}]
chunks, labels, sb, pairs, qids = build_hard_negative_labels(corpus, chunk_size=20)
check("build_hard_negative_labels: chunk count", len(chunks) == 1 and len(labels) == 1)
check("build_hard_negative_labels: gold span tokens = 1.0", labels[0][5:10] == [1.0] * 5)
check("build_hard_negative_labels: non-gold tokens (incl. distractor) = 0.0",
      labels[0][0:5] == [0.0] * 5 and labels[0][10:15] == [0.0] * 5)
check("build_hard_negative_labels: pairs round-trip", pairs[0] == [(1, 2)] and sb[0][1] == (5, 10))
check("build_hard_negative_labels: out-of-range pair fails closed",
      raises(lambda: build_hard_negative_labels(
          [{"chunk_ids": list(range(20)), "span_bounds": [[0, 10], [10, 20]],
            "gold_span_idx": [0], "pairs": [[0, 9]]}], 20), ValueError))

# 5) tiny CPU end-to-end train_query_selector WITH the margin on (small MLP head, no base model)
torch.manual_seed(0)
N, C, D = 6, 12, 8
hidden = torch.randn(N, C, D)
h_q = torch.randn(N, 1, D)
# labels: span 1 (tokens 4:8) positive in every chunk
lab = torch.zeros(N, C); lab[:, 4:8] = 1.0
sbc = [[(0, 4), (4, 8), (8, 12)] for _ in range(N)]
prc = [[(1, 2)] for _ in range(N)]   # gold span 1 vs distractor span 2
sc_margin, f1_m = train_query_selector(hidden, lab, h_q, D, num_epochs=2, device="cpu",
                                       span_bounds_by_chunk=sbc, pairs_by_chunk=prc,
                                       margin=0.25, margin_weight=0.5)
check("train_query_selector runs on CPU with the margin ON", sc_margin is not None)
sc_bce, f1_b = train_query_selector(hidden, lab, h_q, D, num_epochs=2, device="cpu", margin=None)
check("train_query_selector runs BCE-only (margin=None, the BCE_ONLY_ABLATION path)", sc_bce is not None)

# 6) D3-1 fail-closed: a gold / pair-referenced span truncated away by chunk_size RAISES (no phantom margin)
check("build_hard_negative_labels fails closed on a gold span past chunk_size (D3-1)",
      raises(lambda: build_hard_negative_labels(
          [{"chunk_ids": list(range(30)), "span_bounds": [[0, 5], [25, 30]],
            "gold_span_idx": [1], "pairs": []}], chunk_size=10), ValueError))
check("build_hard_negative_labels fails closed on a pair-referenced distractor past chunk_size (D3-1)",
      raises(lambda: build_hard_negative_labels(
          [{"chunk_ids": list(range(30)), "span_bounds": [[0, 5], [25, 30]],
            "gold_span_idx": [0], "pairs": [[0, 1]]}], chunk_size=10), ValueError))
check("build_hard_negative_labels OK when all gold/pair spans fit within chunk_size",
      build_hard_negative_labels(
          [{"chunk_ids": list(range(30)), "span_bounds": [[0, 5], [5, 9]],
            "gold_span_idx": [0], "pairs": [[0, 1]]}], chunk_size=10)[0] is not None)

print(f"\nPASS {n_pass}/{n_pass} margin-loss / hard-negative (RT-6a) CPU tests.")
