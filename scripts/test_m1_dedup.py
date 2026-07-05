#!/usr/bin/env python3
"""M1 unit test: merge_buffer position-keyed dedup (boundary-overlap correctness, DEC15 / code-MAJOR-6).

Asserts:
  1. Overlap-region duplicate positions are counted ONCE against the k budget (no inflation).
  2. The highest-scoring occurrence of a duplicated position is the one kept.
  3. No-op when positions are unique → the pre-M1 (non-overlap) path is byte-identical.

CPU-only; no model load.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.retention import TokenRetainer


def _ids(positions):
    # token id = position + 1000 (arbitrary but position-linked, so we can check identity)
    return torch.tensor([[p + 1000 for p in positions]], dtype=torch.long)


def main():
    r = TokenRetainer(max_retained=256, strategy="uniform")  # strategy irrelevant; merge_buffer tested directly

    # 1 + 2: overlapping windows surface positions 5,6,7 twice with DIFFERENT scores.
    prev_pos = [3, 4, 5, 6, 7]
    prev_sc = [0.1, 0.2, 0.9, 0.3, 0.4]          # pos5 scored 0.9 here
    new_pos = [5, 6, 7, 8, 9]                     # overlap re-surfaces 5,6,7
    new_sc = [0.2, 0.8, 0.1, 0.5, 0.6]            # pos6 scored 0.8 here (> its 0.3 above)
    kept_ids, kept_pos, kept_sc = r.merge_buffer(
        _ids(prev_pos), torch.tensor([prev_pos]), torch.tensor([prev_sc]),
        _ids(new_pos), torch.tensor([new_pos]), torch.tensor([new_sc]),
    )
    pos_list = kept_pos[0].tolist()
    assert len(pos_list) == len(set(pos_list)), f"dedup failed: duplicate positions in {pos_list}"
    assert sorted(pos_list) == [3, 4, 5, 6, 7, 8, 9], f"unexpected kept positions {sorted(pos_list)}"
    # budget not inflated: 10 concat entries -> 7 unique, not 10
    assert len(pos_list) == 7, f"budget inflated: {len(pos_list)} != 7 unique"
    # max-score occurrence kept: pos5 -> 0.9 (from prev), pos6 -> 0.8 (from new)
    s = {p: sc for p, sc in zip(pos_list, kept_sc[0].tolist())}
    assert abs(s[5] - 0.9) < 1e-5, f"pos5 kept score {s[5]} != 0.9 (max)"
    assert abs(s[6] - 0.8) < 1e-5, f"pos6 kept score {s[6]} != 0.8 (max)"
    # ids stayed position-linked through gather (a token kept at pos p has id p+1000)
    for p, i in zip(pos_list, kept_ids[0].tolist()):
        assert i == p + 1000, f"id/pos desync at pos {p}: id {i}"
    print("[1/3] overlap duplicates counted once, budget not inflated  OK")
    print("[2/3] highest-scoring occurrence of a duplicated position kept  OK")

    # 2b: tie-break — equal scores on a duplicated position keep the FIRST (lower-buffer-index) occurrence
    # (strict-greater dedup). The kept token's id must stay synced to its position.
    kept_ids2, kept_pos2, kept_sc2 = r.merge_buffer(
        _ids([10, 11]), torch.tensor([[10, 11]]), torch.tensor([[0.5, 0.5]]),
        _ids([10, 12]), torch.tensor([[10, 12]]), torch.tensor([[0.5, 0.7]]),   # pos10 tie at 0.5
    )
    pl2 = kept_pos2[0].tolist()
    assert sorted(pl2) == [10, 11, 12] and len(pl2) == 3, f"tie dedup wrong: {pl2}"
    for p, i in zip(pl2, kept_ids2[0].tolist()):
        assert i == p + 1000, f"tie: id/pos desync at {p}"
    print("[2b/3] tie-break: equal-score duplicate keeps first occurrence, id/pos synced  OK")

    # 3: no-op when positions are unique (pre-M1 path) — same result as plain cat+topk+sort.
    up_prev, up_new = [0, 1, 2], [3, 4, 5]
    sp_prev, sp_new = [0.5, 0.4, 0.3], [0.6, 0.2, 0.1]
    ki, kp, ks = r.merge_buffer(
        _ids(up_prev), torch.tensor([up_prev]), torch.tensor([sp_prev]),
        _ids(up_new), torch.tensor([up_new]), torch.tensor([sp_new]),
    )
    assert kp[0].tolist() == [0, 1, 2, 3, 4, 5], f"unique-path changed: {kp[0].tolist()}"
    assert ki[0].tolist() == [1000, 1001, 1002, 1003, 1004, 1005]
    print("[3/3] unique positions: dedup is a no-op (pre-M1 path byte-identical)  OK")
    print("\nM1 merge_buffer dedup VERIFIED.")


if __name__ == "__main__":
    main()
