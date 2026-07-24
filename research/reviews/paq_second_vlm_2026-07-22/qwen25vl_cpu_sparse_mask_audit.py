#!/usr/bin/env python
"""CPU sparse-mask audit for the Qwen2.5-VL-7B second reader (2026-07-23).

Closes the SAME residual codex flagged for both InternVL and Qwen2.5-VL: the all-true identity audit proves the
mask *machinery* is faithful, but not that a SPARSE block->column selection maps to exactly the right KV columns.
This audit validates the pure mapping primitives (shared verbatim with the sealed 8B + InternVL) on Qwen2.5-VL
geometry (img_tok=151655, contiguous per-page image runs, NO tiling -> strictly simpler than InternVL).

Run: /home/andbu/miniconda3/envs/ml/bin/python research/reviews/paq_second_vlm_2026-07-22/qwen25vl_cpu_sparse_mask_audit.py
Result 2026-07-23: ALL ASSERTIONS PASS -> block->column mapping is EXACT on Qwen2.5-VL geometry.
"""
import sys, hashlib
sys.path.insert(0, 'scripts')
import paqc_spike as C
import c1_selector as C1
IMG = 151655; BLOCK = 64


def build_layout(page_tok_counts):
    ids = [1001, 1002, 1003]                       # BOS/system scaffold (non-visual)
    for n in page_tok_counts:
        ids += [2000, 2001] + [IMG] * n            # page-label text + contiguous image run
    return ids + [3000, 3001, 3002]                # trailing template (causal suffix)


def audit(page_counts):
    ids = build_layout(page_counts)
    runs = C1.image_token_runs(ids, IMG); ctx_end = runs[-1][1]
    assert [e - s for s, e in runs] == list(page_counts)          # runs recovered exactly
    blocks = C.stripe_blocks(runs, BLOCK)
    assert sum(b["ntok"] for b in blocks) == sum(page_counts)     # MECE over visual toks
    for b in blocks:
        s, e = runs[b["page"]]
        assert min(b["positions"]) >= s and max(b["positions"]) < e and all(ids[j] == IMG for j in b["positions"])
    # ALL_BLOCKS -> allow == [True]*ctx_end  (the all-true == native equivalence path)
    assert C.allowed_from_blocks(ctx_end, runs, blocks, list(range(len(blocks)))) == [True] * ctx_end
    vis_pos = {j for s, e in runs for j in range(s, e)}
    # EMPTY sel -> every visual col masked, scaffold kept
    allow_none = C.allowed_from_blocks(ctx_end, runs, blocks, [])
    assert all(allow_none[j] == (j not in vis_pos) for j in range(ctx_end))
    # SPARSE proper subset -> True exactly on (non-visual) U (selected block positions)
    nb = len(blocks)
    sel = sorted({int(hashlib.md5(str((page_counts, i)).encode()).hexdigest(), 16) % nb for i in range(max(1, nb // 3))})
    if len(sel) == nb and nb > 1:
        sel = sel[:-1]
    allow = C.allowed_from_blocks(ctx_end, runs, blocks, sel)
    sel_pos = {j for bi in sel for j in blocks[bi]["positions"]}
    assert all(allow[j] == ((j not in vis_pos) or (j in sel_pos)) for j in range(ctx_end))
    n_false = sum(1 for j in range(ctx_end) if not allow[j])
    if nb > 1:
        assert n_false > 0
    selb = C.select_blocks([1.0] * nb, blocks, r=0.05)
    frac = sum(blocks[i]["ntok"] for i in selb) / sum(page_counts)
    return nb, n_false, round(frac, 4)


if __name__ == "__main__":
    print("=== CPU SPARSE-MASK AUDIT (Qwen2.5-VL geometry, img_tok=151655) ===")
    for pc in [(500, 500, 500), (2508,) * 9, (64,), (500, 64, 499, 500), (2744, 2744, 2744, 1152), (1,)]:
        nb, nf, frac = audit(pc)
        print(f"  pages={str(pc)[:38]:38s} blocks={nb:4d} sparse_masked_cols={nf:6d} budget_frac@5%={frac}")
    print("ALL ASSERTIONS PASSED -> block->column mapping is EXACT on Qwen2.5-VL geometry")
