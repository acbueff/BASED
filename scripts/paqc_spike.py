#!/usr/bin/env python
"""paqc_spike — PAQ-C / E2 "PAQ-KV" DECISIVE cheap identity spike (path C).

Design: research/design_notes/paqc_e2_paqkv_design_2026-07-16.md (esp. §1 mechanism + §4 spike + round-2
review addendum). Orchestrator FROZE the mechanism as the RESTRICTED-ATTENTION MASK (NOT gathering): keep the
full retained context KV; restrict the query+generated tokens to attend ONLY to
  {selected context token-blocks} u {always-keep spans} u {question/generated (causal)}.
Positions are UNCHANGED (the model computes them normally over the full cache) -> sidesteps the M-RoPE /
rope_delta / gather-position risk entirely. Gathering is a separate later efficiency claim, OUT of scope.

TEST A (HARD GO/NO-GO): with keep=100% the restricted decode MUST reproduce vanilla generate(do_sample=False)
  token-for-token on >=3 (doc,query) pairs across both cells (+ first-step logits within tol). If A can't be
  made to pass -> that IS the go/no-go failure; report + STOP.
TEST B (tiny DIRECTION, only if A passes): <=3 docs/cell; per query score 64-tok blocks by the reader's
  question->context attention (eager preview over the full-doc cache), select top-5%, restricted-decode, score
  vs CACHED full / retrieval_fresh / oracle for the EXACT queries; + paqkv_stale + wrongq controls.

Backends: model loaded sdpa (matches the cached `full` arm + memory-safe 64K prefill). Restricted decode uses
sdpa with a custom 4D ADDITIVE mask (create_causal_mask early-exits 4D masks; eager_attention/sdpa apply it).
The TEST-B question PREVIEW toggles to eager ONLY for that tiny question-forward (to read attention weights via
per-layer hooks), then toggles back — the 64K prefill NEVER runs eager.

Usage: `--selftest` (CPU, no torch-heavy) | `--gpu-smoke` (1 doc, TEST A only) |
       `--testA [--docs-per-cell 3] [--max-new 48]` | `--testB [--docs-per-cell 3] [--max-new 128]` | `--run`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import socket
import statistics as st
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C1
import qselect_kv as Q
import mmlb_scoring

CONFIRM_PIN = "research/paq_confirm_pin.json"
CACHED_RESULTS = "research/paq_results.jsonl"
GEN_MAX_NEW = 128
BLOCK = 64
R = 0.05
OUT_A = "research/paqc_spike_testA.json"
OUT_B = "research/paqc_spike_testB.json"


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE — block partitions (stripe/tile), page units, always-keep, selection, mask (CPU-selftestable)
# Blocks are POSITION-SET based (a block = {"page","ntok","positions":[ctx idx...]}) so the tile geometry
# (non-contiguous 8x8 grid tiles) and the contiguous 64-tok stripe share one selection/mask path.
# ════════════════════════════════════════════════════════════════════════════════════════════════

def stripe_blocks(runs: List[Tuple[int, int]], block: int = BLOCK) -> List[Dict]:
    """64-token CONTIGUOUS stripe partition (~1.5-2 raster rows/block). Page-ALIGNED; MECE over the runs."""
    blocks = []
    for pg, (s, e) in enumerate(runs):
        bs = s
        while bs < e:
            be = min(bs + block, e)
            blocks.append({"page": pg, "ntok": be - bs, "positions": list(range(bs, be))})
            bs = be
    return blocks


def tile_blocks(runs: List[Tuple[int, int]], grid_dims: List[Tuple[int, int]], tile: int = 8) -> List[Dict]:
    """FIX-3: grid-aware 2-D tiles. Each page's visual tokens are row-major over a (rows x cols) merged-patch
    grid (grid_dims[p]=(rows,cols)); a tile = a tile x tile sub-grid = up to 64 tokens, NON-contiguous in the
    flat stream (`tile` rows of `tile` consecutive tokens). Page-ALIGNED; MECE. Falls back to a contiguous
    64-tok stripe for any page whose (rows*cols) != run length (grid mismatch guard)."""
    blocks = []
    for pg, (s, e) in enumerate(runs):
        n = e - s
        rows, cols = grid_dims[pg]
        if rows * cols != n:                         # grid mismatch -> safe contiguous fallback for this page
            bs = s
            while bs < e:
                be = min(bs + tile * tile, e)
                blocks.append({"page": pg, "ntok": be - bs, "positions": list(range(bs, be))})
                bs = be
            continue
        for tr in range(0, rows, tile):
            for tc in range(0, cols, tile):
                pos = [s + r * cols + c for r in range(tr, min(tr + tile, rows))
                       for c in range(tc, min(tc + tile, cols))]
                blocks.append({"page": pg, "ntok": len(pos), "positions": pos})
    return blocks


def always_keep_ctx(ctx_end: int, runs: List[Tuple[int, int]]) -> List[bool]:
    """Boolean over context positions [0,ctx_end): True = ALWAYS-KEEP (non-visual scaffold: BOS/system/
    template/page-labels/separators), False = visual (in the block budget pool). Spike accounting (FIX-4):
    the whole non-visual scaffold is free (tiny vs the visual tokens); only visual blocks compete for budget."""
    keep = [True] * ctx_end
    for (s, e) in runs:
        for j in range(s, min(e, ctx_end)):
            keep[j] = False
    return keep


def block_scores_from_tokens(tok_scores: List[float], blocks: List[Dict]) -> List[float]:
    """Per-block score = MEAN of the block's per-token question->context attention (paq mean-agg readout)."""
    out = []
    for b in blocks:
        seg = [tok_scores[j] for j in b["positions"]]
        out.append(sum(seg) / len(seg) if seg else float("-inf"))
    return out


def select_blocks(bscores: List[float], blocks: List[Dict], r: float = R) -> List[int]:
    """Top blocks by score until cumulative VISUAL tokens >= r * total visual tokens (nominal token budget)."""
    return Q.select_budget(bscores, [b["ntok"] for b in blocks], r)


def allowed_from_blocks(ctx_end: int, runs: List[Tuple[int, int]], blocks: List[Dict],
                        selected: Sequence[int]) -> List[bool]:
    """Boolean over [0,ctx_end): True iff a query/generated token may attend to this context position =
    (always-keep scaffold) OR (in a SELECTED block's position set)."""
    allowed = always_keep_ctx(ctx_end, runs)
    for bi in set(selected):
        for j in blocks[bi]["positions"]:
            allowed[j] = True
    return allowed


# page-granularity units (page_attend granularity-isolation arm)
def page_scores_from_tokens(tok_scores: List[float], runs: List[Tuple[int, int]]) -> List[float]:
    return [(sum(tok_scores[s:e]) / (e - s)) if e > s else float("-inf") for (s, e) in runs]


def select_pages(pscores: List[float], runs: List[Tuple[int, int]], r: float = R) -> List[int]:
    return Q.select_budget(pscores, [e - s for (s, e) in runs], r)


def allowed_from_pages(ctx_end: int, runs: List[Tuple[int, int]], selected_pages: Sequence[int]) -> List[bool]:
    allowed = always_keep_ctx(ctx_end, runs)
    for p in set(selected_pages):
        s, e = runs[p]
        for j in range(s, min(e, ctx_end)):
            allowed[j] = True
    return allowed


def allowed_matrix(allowed_ctx: List[bool], q_global: List[int], kv_len: int, ctx_end: int) -> List[List[bool]]:
    """Reference (pure) boolean attend-matrix [q][kv]: context cols gated by allowed_ctx; suffix/generated cols
    causal (kv<=query global position). GPU builds the same thing as a torch additive mask."""
    return [[(bool(allowed_ctx[j]) if j < ctx_end else j <= gp) for j in range(kv_len)] for gp in q_global]


def wrongq_partner(qi: int, gold_sets: List[set]) -> int:
    """FIX-2 deterministic wrong-query partner: first index j!=qi with gold DISJOINT from qi's gold; else
    (qi+1) % nq (still a different same-doc question)."""
    nq = len(gold_sets)
    gi = gold_sets[qi]
    for j in range(nq):
        if j != qi and not (gi & gold_sets[j]):
            return j
    return (qi + 1) % nq if nq > 1 else qi


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (pure)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    C1.selftest()
    mmlb_scoring.selftest()
    Q.selftest()
    runs = [(2, 70), (72, 100)]                      # page0: 68 visual toks; page1: 28 toks
    # STRIPE partition (MECE, page-aligned, none crosses a page)
    blocks = stripe_blocks(runs, block=64)
    assert [b["ntok"] for b in blocks] == [64, 4, 28], blocks
    assert sum(b["ntok"] for b in blocks) == (70 - 2) + (100 - 72)
    assert [b["page"] for b in blocks] == [0, 0, 1]
    assert all(max(b["positions"]) < runs[b["page"]][1] and min(b["positions"]) >= runs[b["page"]][0] for b in blocks)
    # TILE partition: page0 as 8x(68/8) grid... use a clean grid: page0 rows=4 cols=17 (=68); page1 rows=4 cols=7 (=28)
    grid = [(4, 17), (4, 7)]
    tb = tile_blocks(runs, grid, tile=8)
    # page0: rows 0..3 (1 tile-row), cols 0..16 -> tiles at tc=0,8,16 -> 3 tiles (8*4=32, 8*4=32, 1*4=4)=68 ok
    p0 = [b for b in tb if b["page"] == 0]; p1 = [b for b in tb if b["page"] == 1]
    assert sum(b["ntok"] for b in tb) == 68 + 28
    assert all(sorted(set(b["positions"])) == sorted(b["positions"]) for b in tb)    # no dup positions
    allpos = [j for b in tb for j in b["positions"]]
    assert sorted(allpos) == list(range(2, 70)) + list(range(72, 100))               # MECE tiles == runs
    # first tile of page0 = rows0..3,cols0..7 -> positions 2 + r*17 + c
    assert set(p0[0]["positions"]) == {2 + r * 17 + c for r in range(4) for c in range(8)}
    # grid-mismatch fallback -> contiguous
    tb_fb = tile_blocks([(0, 10)], [(3, 3)], tile=8)     # 3*3=9 != 10 -> fallback contiguous 64-chunks
    assert [j for b in tb_fb for j in b["positions"]] == list(range(0, 10))
    # always-keep + block scoring/selection over positions
    ak = always_keep_ctx(100, runs)
    assert ak[0] and not ak[2] and ak[70] and not ak[72]
    tok = [0.0] * 100
    for j in range(72, 100):
        tok[j] = 1.0
    bs = block_scores_from_tokens(tok, blocks)
    assert bs[2] == 1.0 and bs[0] == 0.0
    sel = select_blocks(bs, blocks, r=0.30)          # ~28 of 96 visual toks -> the hot page1 block
    assert 2 in sel, (sel, bs)
    allowed = allowed_from_blocks(100, runs, blocks, sel)
    assert allowed[0] and allowed[72] and allowed[99] and not allowed[2] and not allowed[40]
    # page arm
    ps = page_scores_from_tokens(tok, runs)
    assert ps[1] == 1.0 and ps[0] == 0.0
    selp = select_pages(ps, runs, r=0.30)
    assert 1 in selp
    ap = allowed_from_pages(100, runs, selp)
    assert ap[72] and ap[99] and not ap[2]           # whole page1 kept, page0 dropped
    # allowed_matrix: 100% keep == pure causal
    M = allowed_matrix([True] * 100, q_global=[100, 101], kv_len=102, ctx_end=100)
    assert all(M[0][:101]) and not M[0][101] and all(M[1][:102])
    Mr = allowed_matrix(allowed, q_global=[100], kv_len=101, ctx_end=100)
    assert Mr[0][0] and Mr[0][72] and not Mr[0][2] and Mr[0][100]
    # wrongq partner: disjoint-gold preference then fallback
    assert wrongq_partner(0, [{1}, {1}, {5}]) == 2           # q0 gold {1}; first disjoint is q2 {5}
    assert wrongq_partner(0, [{1}, {1, 2}]) == 1             # no disjoint -> (0+1)%2 = 1
    # ── SCORER ROUTING (Sol #1: prove --scorer v1 actually applies V1, and differs from V0) ──
    import torch as _t
    nL, H, Sq, k = 36, 32, 2, 12
    layers = []
    for li in range(nL):
        ah = _t.zeros(H, Sq, k)
        ah[:, :, 0] = 1.0                                    # every head/layer points at token 0 (the diffuse mass)
        if li == EXPERT_LAYER:
            ah[EXPERT_HEAD, :, :] = 0.0; ah[EXPERT_HEAD, :, 7] = 1.0   # L21.H18 alone points at token 7
            ah[11, :, :] = 0.0; ah[11, :, 9] = 1.0                     # L21.H11 points at token 9 (for V2)
        layers.append(ah)
    def _reduce(scorer):
        acc, n = None, 0
        for li, ah in enumerate(layers):
            c = _scorer_layer_contrib(ah, li, scorer, k)
            if c is None:
                continue
            acc = c.clone() if acc is None else acc + c; n += 1
        return (acc / n), n
    v0, n0 = _reduce("v0"); v1, n1 = _reduce("v1"); v2, n2 = _reduce("v2")
    assert n0 == nL and n1 == 1 and n2 == 1, (n0, n1, n2)            # v0 all layers; v1/v2 only the expert layer
    assert int(v0.argmax()) == 0, v0                                # diffuse -> token 0 dominates
    assert int(v1.argmax()) == 7, v1                                # V1 = L21.H18 -> token 7 (DIFFERS from V0)
    assert int(v0.argmax()) != int(v1.argmax())                     # the head swap changes the ranking
    assert v2[7] > 0 and v2[9] > 0                                  # V2 {18,11} spreads mass over tokens 7 and 9
    print("paqc_spike selftest: OK (stripe+tile partitions MECE/page-aligned, page units, always-keep, "
          "block/page select, allowed-mask 100%==causal, wrongq-partner, scorer-routing v0!=v1 applies L21.H18)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def load_model_sdpa():
    """Qwen3-VL-8B sdpa (matches the cached `full` arm + memory-safe 64K prefill). Returns (model, proc)."""
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    return model, proc


def _split_interleave(text: str, image_paths: List[str], per_img_px: int) -> List[Dict]:
    """VERBATIM from kg1_screen.load_reader.reader.split_interleave (reproduce the cached full-arm token stream)."""
    parts = re.split(r"(<image>)", text)
    content, k = [], 0
    for c in parts:
        if c == "<image>":
            content.append({"type": "image", "image": image_paths[k], "max_pixels": per_img_px}); k += 1
        elif c:
            content.append({"type": "text", "text": c})
    assert k == len(image_paths), f"image count mismatch {k} vs {len(image_paths)}"
    return content


def build_full_inputs(proc, model, item, keep_pages, target_tokens):
    """Build the EXACT inputs the cached `full`/read arm produced (kg1_screen reader math): docqa template,
    per-image pixel cap = per_img_tokens*28*28 with per_img_tokens = max(64, 0.8*target // n_img)."""
    txt, imgs, q, sysp = K.render_context(item, keep_pages)
    n_img = max(1, len(imgs))
    per_img_tokens = max(64, int(0.8 * target_tokens) // n_img)
    per_img_px = per_img_tokens * 28 * 28
    content = _split_interleave(txt, imgs, per_img_px)
    messages = [{"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": sysp}]}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                      continue_final_message=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    return inputs, sysp


def full_positions(model, inputs, image_token_id):
    """3D M-RoPE positions for the FULL sequence via the model's own get_rope_index (positions unchanged by our
    restriction). Returns full_pos (3,1,T)."""
    import torch
    ids = inputs["input_ids"]
    igt = inputs.get("image_grid_thw")
    mmtt = inputs.get("mm_token_type_ids")
    if mmtt is None:
        mmtt = (ids == image_token_id).long()       # image=1, text=0 (matches get_rope_index semantics)
    attn = inputs.get("attention_mask")
    if attn is None:
        attn = torch.ones_like(ids)
    pos, _delta = model.model.get_rope_index(ids, mmtt, image_grid_thw=igt, attention_mask=attn)
    return pos                                       # (3, 1, T)


def _add_mask(allowed_bool, dtype, device):
    """torch additive mask from a boolean allow-tensor: 0 where allowed, finfo.min where not. Shape preserved."""
    import torch
    neg = torch.finfo(dtype).min
    return torch.where(allowed_bool, torch.zeros((), dtype=dtype, device=device),
                       torch.full((), neg, dtype=dtype, device=device))


def prefill_context(model, inputs, full_pos, ctx_end):
    """Prefill context [0,ctx_end) ONCE under sdpa with the full images -> retained KV cache (DynamicCache)."""
    import torch
    ids = inputs["input_ids"][:, :ctx_end]
    ctx_pos = full_pos[:, :, :ctx_end].contiguous()
    with torch.no_grad():
        # logits_to_keep=1: prefill logits are DISCARDED (only past_key_values is consumed) — skipping the
        # full-sequence lm_head removes the dominant T x vocab peak-memory spike (~41 GiB bf16 at 135K ctx).
        # Output-identical: the KV cache is upstream of the logits head.
        out = model(input_ids=ids, pixel_values=inputs["pixel_values"], image_grid_thw=inputs.get("image_grid_thw"),
                    position_ids=ctx_pos, attention_mask=None, use_cache=True, logits_to_keep=1)
    return out.past_key_values


def restricted_decode(model, proc, inputs, past, full_pos, ctx_end, allowed_ctx, eos_set,
                      max_new=GEN_MAX_NEW, capture_first_logits=False):
    """Forward the question suffix + greedy-decode over the RETAINED cache with a custom 4D additive mask.
    Context columns gated by allowed_ctx; suffix/generated columns causal. Positions from full_pos (text
    continuation). Cache is cropped back to ctx_end before returning (reusable for the next query)."""
    import torch
    dev = model.device; dtype = model.dtype
    allowed_t = torch.tensor(allowed_ctx, dtype=torch.bool, device=dev)      # (ctx_end,)
    suffix_ids = inputs["input_ids"][:, ctx_end:]                            # (1,S)
    S = suffix_ids.shape[1]
    suffix_pos = full_pos[:, :, ctx_end:].contiguous()                       # (3,1,S)
    # ── suffix forward: q rows @ [ctx_end..ctx_end+S), kv = [context | suffix] ──
    ctx_block = allowed_t.view(1, 1, 1, ctx_end).expand(1, 1, S, ctx_end)    # same ctx gate for every q row
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=dev)).view(1, 1, S, S)
    allow4d = torch.cat([ctx_block, causal], dim=-1)                         # (1,1,S,ctx_end+S)
    mask = _add_mask(allow4d, dtype, dev)
    try:
        with torch.no_grad():
            out = model(input_ids=suffix_ids, position_ids=suffix_pos, attention_mask=mask,
                        past_key_values=past, use_cache=True)
        logits = out.logits[0, -1].float()
        first_logits = logits.detach().clone() if capture_first_logits else None
        tok = int(logits.argmax())
        gen = [tok]
        cur_len = ctx_end + S
        # next generated position = text continuation (all 3 M-RoPE dims equal for text)
        pos3 = (full_pos[:, :, ctx_end + S - 1] + 1).view(3, 1, 1).contiguous()
        while len(gen) < max_new and tok not in eos_set:
            kv_len = cur_len + 1
            tail = torch.ones(kv_len - ctx_end, dtype=torch.bool, device=dev)    # suffix+gen+self all causal-allowed
            row = torch.cat([allowed_t, tail]).view(1, 1, 1, kv_len)
            m1 = _add_mask(row, dtype, dev)
            with torch.no_grad():
                out = model(input_ids=torch.tensor([[tok]], device=dev), position_ids=pos3,
                            attention_mask=m1, past_key_values=past, use_cache=True)
            cur_len += 1
            tok = int(out.logits[0, -1].float().argmax())
            gen.append(tok)
            pos3 = pos3 + 1
    finally:
        past.crop(ctx_end)                     # restore for reuse EVEN on OOM/exception (else a decode-OOM
                                               # leaves partial appended KV -> contaminates the next query)
    text = proc.decode(gen, skip_special_tokens=True)
    return {"text": text, "gen_ids": gen, "first_logits": first_logits}


def eos_ids(model):
    e = model.generation_config.eos_token_id
    if e is None:
        return set()
    return set(e) if isinstance(e, (list, tuple)) else {int(e)}


def grid_dims_from_inputs(inputs, merge: int = 2) -> List[Tuple[int, int]]:
    """Per-page merged-token grid (rows,cols) from image_grid_thw (t,h,w in patch units). tokens = t*(h/m)*(w/m),
    row-major; rows=h/m, cols=w/m (t=1 for images)."""
    igt = inputs["image_grid_thw"]
    dims = []
    for row in igt.tolist():
        t, h, w = row
        dims.append((int(t) * int(h) // merge, int(w) // merge))
    return dims


# ── question-preview: eager-only question->context attention over the full-doc cache -> per-token scores ──
# ── SCORER VARIANTS for the block-selection preview (ONLY the scoring signal changes; block/select/mask/budget
#    all stay identical). V1 head L21.H18 was OFF-BENCHMARK SELECTED: on MP-DocVQA dev (disjoint from our
#    benchmarks) H690 = 21*nH+18 (nH=32) was the FULL external-dev recall optimum. It is NOT a per-fold consensus
#    (per-fold winners were [746,708,690,655]; 690 won 1/4 folds). V2's SET {18,11} was picked on OUR benchmark
#    gold -> DEV-derived -> DIAGNOSTIC only, cannot authorize anything. ──
EXPERT_LAYER = 21
EXPERT_HEAD = 18                                          # V1: off-benchmark-selected head (full external-dev optimum)
EXPERT_HEAD_SET = [18, 11]                                # V2: layer-21 head set (benchmark-derived; diagnostic)
SCORERS = ("v0", "v1", "v2")


def _scorer_layer_contrib(ah, li, scorer, ctx_end):
    """Per-token contribution of ONE decoder layer's question->context attention `ah` (H, Sq, k) under `scorer`.
    Pure (CPU-testable): v0 -> mean over ALL heads + q-rows (every layer contributes); v1/v2 -> ONLY the expert
    layer contributes (mean over the expert head(s) + q-rows), else None. Returns a (<=ctx_end,) tensor or None."""
    if scorer == "v0":
        return ah.mean(dim=0).mean(dim=0)[:ctx_end]
    if li != EXPERT_LAYER:
        return None
    heads = [EXPERT_HEAD] if scorer == "v1" else EXPERT_HEAD_SET
    return ah[heads].mean(dim=0).mean(dim=0)[:ctx_end]


def preview_tok_scores(model, proc, past, ctx_end, full_pos, question, scorer="v0"):
    """Toggle to eager, forward '\\n\\nQuestion: '+question over the retained cache, capture question->context
    attention, reduce to a PER-TOKEN score over [0,ctx_end). Crop the cache back. Toggle to sdpa.
    scorer:
      v0 (default, UNCHANGED): mean over ALL heads + query rows, averaged over ALL layers (the diffuse baseline).
      v1 (PRIMARY): layer-21 head-18 ONLY, mean over query rows (a single sharp transfer-validated retrieval head).
      v2 (secondary/diagnostic): layer-21 heads {18,11} mean, mean over query rows.
    Only the reduction changes; the block/page/stripe derivation downstream is identical for every scorer."""
    import torch
    assert scorer in SCORERS, scorer
    mods = _find_decoder_attn_local(model)
    cap = {"acc": None, "n": 0, "on": False}

    def mk(li):
        def hook(module, inp, out):
            if not cap["on"]:
                return
            a = None
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(o) and o.dim() == 4:
                    a = o; break
            if a is None:
                return
            c = _scorer_layer_contrib(a[0].float(), li, scorer, ctx_end)  # (<=ctx_end,) or None
            if c is None:
                return                                                   # non-expert layer under v1/v2
            s = c.cpu()
            cap["acc"] = s if cap["acc"] is None else cap["acc"] + s
            cap["n"] += 1
        return hook

    model.set_attn_implementation("eager")
    handles = [m.register_forward_hook(mk(li)) for li, (_, m) in enumerate(mods)]
    try:
        q_ids = proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
        Sq = len(q_ids)
        base = full_pos[:, :, ctx_end].view(3, 1, 1)                          # next text position after context
        prev_pos = (base + torch.arange(Sq, device=model.device).view(1, 1, Sq)).contiguous()
        cap["acc"] = None; cap["n"] = 0; cap["on"] = True
        with torch.no_grad():
            model(input_ids=torch.tensor([q_ids], device=model.device), position_ids=prev_pos,
                  attention_mask=None, past_key_values=past, use_cache=True)
        cap["on"] = False
    finally:
        for h in handles:
            h.remove()
        past.crop(ctx_end)
        model.set_attn_implementation("sdpa")
    return (cap["acc"] / cap["n"]).tolist() if (cap["acc"] is not None and cap["n"]) else [0.0] * ctx_end


def _find_decoder_attn_local(model):
    import paq as P
    return P._find_decoder_attn(model)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# TEST A — hard identity go/no-go
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _load_docs(docs_per_cell):
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    return {c: by[c][:docs_per_cell] for c in sorted(by)}


def _item_for_query(doc, q):
    return {"task": "docqa", "orig_id": doc["doc_name"], "doc_name": doc["doc_name"],
            "question": q["question"], "answer": q["answer"], "answer_format": q.get("answer_format"),
            "gold": {"gold_page_indices": q["gold_page_indices"]},
            "context_spec": {"page_images": doc["page_images"], "n_pages": doc["n_pages"]}}


def test_A(docs_per_cell=3, queries_per_doc=1, max_new=48, smoke=False):
    import torch
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = eos_ids(model)
    by_cell = _load_docs(1 if smoke else docs_per_cell)
    rows = []
    kv_bytes_per_tok = 36 * 2 * 8 * 128 * 2                                   # layers*2*kv_heads*hd*bf16
    for cell, docs in by_cell.items():
        for doc in docs:
            for q in doc["queries"][:queries_per_doc]:
                item = _item_for_query(doc, q)
                t0 = time.time()
                inputs, sysp = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                T = inputs["input_ids"].shape[1]
                ids = inputs["input_ids"][0].tolist()
                runs = C1.image_token_runs(ids, img_tok)
                assert len(runs) == doc["n_pages"], f"runs {len(runs)} != pages {doc['n_pages']}"
                ctx_end = runs[-1][1]
                full_pos = full_positions(model, inputs, img_tok)
                # vanilla reference (sdpa greedy generate)
                with torch.no_grad():
                    gv = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                        pad_token_id=proc.tokenizer.pad_token_id)
                van_ids = gv[0, T:].tolist()
                # reference full-context next-token logits (single forward)
                with torch.no_grad():
                    ref_logits = model(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                       image_grid_thw=inputs.get("image_grid_thw"), position_ids=full_pos,
                                       attention_mask=None, use_cache=False).logits[0, -1].float()
                # restricted-100% decode (allowed_ctx all True)
                past = prefill_context(model, inputs, full_pos, ctx_end)
                allow_all = [True] * ctx_end
                res = restricted_decode(model, proc, inputs, past, full_pos, ctx_end, allow_all, eset,
                                        max_new=max_new, capture_first_logits=True)
                del past; torch.cuda.empty_cache()
                # compare
                rgen = res["gen_ids"]
                L = min(len(van_ids), len(rgen))
                match = [van_ids[i] == rgen[i] for i in range(L)]
                exact = all(match) and len(van_ids) == len(rgen)
                first_div = next((i for i, m in enumerate(match) if not m), L if exact else L)
                logit_absdiff = float((res["first_logits"] - ref_logits).abs().max())
                logit_argmax_same = int(res["first_logits"].argmax()) == int(ref_logits.argmax())
                row = {"cell": cell, "doc": doc["doc_name"], "qid": q["id"], "n_pages": doc["n_pages"],
                       "T": T, "ctx_end": ctx_end, "n_van": len(van_ids), "n_res": len(rgen),
                       "token_exact_match": bool(exact), "matched_prefix": first_div,
                       "first_logit_maxabsdiff": logit_absdiff, "first_logit_argmax_same": logit_argmax_same,
                       "van_text": proc.decode(van_ids, skip_special_tokens=True)[:120],
                       "res_text": res["text"][:120],
                       "kv_gib": round(kv_bytes_per_tok * ctx_end / 2**30, 2),
                       "sec": round(time.time() - t0, 1)}
                rows.append(row)
                print(f"  [A] {cell}/{doc['doc_name'][:14]:14s} {q['id']:14s} pages={doc['n_pages']:3d} "
                      f"T={T} ctx={ctx_end} EXACT={exact} pref={first_div}/{L} "
                      f"logitΔ={logit_absdiff:.4f} argmax_same={logit_argmax_same} kv={row['kv_gib']}GiB {row['sec']}s",
                      flush=True)
    del model; torch.cuda.empty_cache()
    n_exact = sum(r["token_exact_match"] for r in rows)
    n_argmax = sum(r["first_logit_argmax_same"] for r in rows)
    verdict = "PASS" if (len(rows) >= 3 and n_exact == len(rows)) else (
        "PARTIAL" if n_argmax == len(rows) else "FAIL")
    out = {"verdict": verdict, "n_pairs": len(rows), "n_token_exact": n_exact, "n_argmax_same": n_argmax,
           "max_first_logit_absdiff": max((r["first_logit_maxabsdiff"] for r in rows), default=None),
           "rows": rows, "meta": {"max_new": max_new, "block": BLOCK, "backend": "sdpa", "smoke": smoke}}
    json.dump(out, open(OUT_A, "w"), indent=2)
    print("=" * 96)
    print(f"TEST A VERDICT: {verdict}  ({n_exact}/{len(rows)} token-exact; {n_argmax}/{len(rows)} argmax-same; "
          f"max first-logit |Δ|={out['max_first_logit_absdiff']})")
    print(f"[written] {OUT_A}")
    print("=" * 96)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# TEST B — tiny direction check (only meaningful if TEST A passed)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _cached_baselines():
    """Per (cell,doc,qi) cached full / oracle / retrieval_fresh @ b=0.05 from paq_results.jsonl."""
    base = {}
    for l in open(CACHED_RESULTS):
        r = json.loads(l)
        key = (r["cell"], r["doc_name"], r["qi"])
        base[key] = {"full": r["single"].get("full"), "oracle": r["single"].get("oracle"),
                     "retrieval_fresh": r["by_b"].get("0.05", {}).get("acc", {}).get("retrieval_fresh"),
                     "paq": r["by_b"].get("0.05", {}).get("acc", {}).get("paq")}
    return base


def test_B(docs_per_cell=2, max_new=GEN_MAX_NEW, r=R, queries_per_doc=4):
    import torch
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = eos_ids(model)
    by_cell = _load_docs(docs_per_cell)
    cached = _cached_baselines()
    rows = []
    for cell, docs in by_cell.items():
        for doc in docs:
            queries = doc["queries"][:queries_per_doc]
            # prefill context ONCE for this doc (from the first query's inputs; assert prefix stability)
            first_item = _item_for_query(doc, queries[0])
            inputs0, _ = build_full_inputs(proc, model, first_item, list(range(doc["n_pages"])), doc["target_tokens"])
            ids0 = inputs0["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids0, img_tok); ctx_end = runs[-1][1]
            blocks = stripe_blocks(runs, BLOCK)
            full_pos0 = full_positions(model, inputs0, img_tok)
            past = prefill_context(model, inputs0, full_pos0, ctx_end)
            perq_selected = []
            t0 = time.time()
            for qi, q in enumerate(queries):
                item = _item_for_query(doc, q)
                inputs, _ = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                idsq = inputs["input_ids"][0].tolist()
                runsq = C1.image_token_runs(idsq, img_tok)
                ce = runsq[-1][1]
                assert idsq[:ctx_end] == ids0[:ctx_end] and ce == ctx_end, \
                    "context prefix not query-stable -> cannot reuse prefill"
                full_pos = full_positions(model, inputs, img_tok)
                # preview -> block scores -> select top-r blocks
                toks_qi = preview_tok_scores(model, proc, past, ctx_end, full_pos, q["question"])
                bscores = block_scores_from_tokens(toks_qi, blocks)
                sel = select_blocks(bscores, blocks, r)
                perq_selected.append(sel)
                allowed = allowed_from_blocks(ctx_end, runs, blocks, sel)
                paqkv = restricted_decode(model, proc, inputs, past, full_pos, ctx_end, allowed, eset, max_new)
                a_paqkv = mmlb_scoring.score_item("docqa", paqkv["text"], item)
                # within-spike full (keep=100%, same sdpa restricted path) = the honest same-backend ceiling
                full_sp = restricted_decode(model, proc, inputs, past, full_pos, ctx_end, [True] * ctx_end, eset, max_new)
                a_full_sp = mmlb_scoring.score_item("docqa", full_sp["text"], item)
                # realized token accounting
                vis_tot = sum(b["ntok"] for b in blocks)
                vis_sel = sum(blocks[i]["ntok"] for i in sel)
                key = (cell, doc["doc_name"], qi)
                cb = cached.get(key, {})
                row = {"cell": cell, "doc": doc["doc_name"], "qi": qi, "qid": q["id"], "n_pages": doc["n_pages"],
                       "n_blocks": len(blocks), "n_sel_blocks": len(sel), "ctx_end": ctx_end,
                       "vis_tokens": vis_tot, "vis_sel_tokens": vis_sel,
                       "realized_frac_of_ctx": round((vis_sel + (ctx_end - vis_tot)) / ctx_end, 4),
                       "paqkv": a_paqkv, "full_spike": a_full_sp,
                       "cached_full": cb.get("full"), "cached_rf": cb.get("retrieval_fresh"),
                       "cached_oracle": cb.get("oracle"), "cached_paq": cb.get("paq"),
                       "gold": q["gold_page_indices"]}
                rows.append(row)
                print(f"  [B] {cell}/{doc['doc_name'][:12]:12s} q{qi} {q['id']:12s} sel={len(sel)}/{len(blocks)}blk "
                      f"paqkv={a_paqkv:.2f} full_spike={a_full_sp:.2f} | cached full={cb.get('full')} "
                      f"rf={cb.get('retrieval_fresh')} ora={cb.get('oracle')}", flush=True)
            # wrongq control: one per doc (shuffle q0's question) + stale control (commit q0 blocks)
            q0 = doc["queries"][0]; item0 = _item_for_query(doc, q0)
            inp0, _ = build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
            fp0 = full_positions(model, inp0, img_tok)
            toks = q0["question"].split(); random.Random(0).shuffle(toks)
            wq_toks = preview_tok_scores(model, proc, past, ctx_end, fp0, " ".join(toks))
            wq_sel = select_blocks(block_scores_from_tokens(wq_toks, blocks), blocks, r)
            wq_allowed = allowed_from_blocks(ctx_end, runs, blocks, wq_sel)
            wq = restricted_decode(model, proc, inp0, past, fp0, ctx_end, wq_allowed, eset, max_new)
            stale_sel = list(perq_selected[0]) if perq_selected else []
            stale_allowed = allowed_from_blocks(ctx_end, runs, blocks, stale_sel)
            stale = restricted_decode(model, proc, inp0, past, fp0, ctx_end, stale_allowed, eset, max_new)
            jac = len(set(wq_sel) & set(perq_selected[0])) / max(1, len(set(wq_sel) | set(perq_selected[0])))
            ctrl = {"cell": cell, "doc": doc["doc_name"], "control": True,
                    "wrongq_acc": mmlb_scoring.score_item("docqa", wq["text"], item0),
                    "paqkv_q0_acc": rows[[i for i, x in enumerate(rows) if x["doc"] == doc["doc_name"] and x["qi"] == 0][0]]["paqkv"],
                    "stale_q0_acc": mmlb_scoring.score_item("docqa", stale["text"], item0),
                    "wrongq_vs_realq_block_jaccard": round(jac, 3), "sec_doc": round(time.time() - t0, 1)}
            rows.append(ctrl)
            print(f"  [B-ctrl] {cell}/{doc['doc_name'][:12]:12s} wrongq={ctrl['wrongq_acc']:.2f} "
                  f"stale_q0={ctrl['stale_q0_acc']:.2f} wq/realq blk-jaccard={jac:.2f} ({ctrl['sec_doc']}s/doc)", flush=True)
            del past; torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()
    _summarize_B(rows, r)
    return rows


def _summarize_B(rows, r):
    qrows = [x for x in rows if not x.get("control")]
    out = {"n_q": len(qrows), "r": r, "by_cell": {}, "rows": rows}
    for cell in sorted({x["cell"] for x in qrows}):
        cr = [x for x in qrows if x["cell"] == cell]
        def m(k, src=cr):
            vals = [x[k] for x in src if x.get(k) is not None]
            return round(st.mean(vals), 4) if vals else None
        out["by_cell"][cell] = {
            "n": len(cr), "paqkv": m("paqkv"), "full_spike": m("full_spike"),
            "cached_full": m("cached_full"), "cached_rf": m("cached_rf"), "cached_oracle": m("cached_oracle"),
            "cached_paq": m("cached_paq"),
            "mean_realized_frac_of_ctx": m("realized_frac_of_ctx"),
            "paqkv_minus_fullspike": round((m("paqkv") or 0) - (m("full_spike") or 0), 4),
            "paqkv_minus_cached_rf": round((m("paqkv") or 0) - (m("cached_rf") or 0), 4) if m("cached_rf") is not None else None,
            "paqkv_minus_cached_full": round((m("paqkv") or 0) - (m("cached_full") or 0), 4) if m("cached_full") is not None else None,
        }
    json.dump(out, open(OUT_B, "w"), indent=2)
    print("=" * 96)
    print(f"TEST B DIRECTION (n={len(qrows)} q, r={r}) — TINY sanity, NOT the screen")
    for cell, s in out["by_cell"].items():
        print(f"  {cell:<11} paqkv={s['paqkv']} full_spike={s['full_spike']} | cached full={s['cached_full']} "
              f"rf={s['cached_rf']} ora={s['cached_oracle']}  | paqkv-fullspike={s['paqkv_minus_fullspike']} "
              f"paqkv-rf={s['paqkv_minus_cached_rf']} realized≈{s['mean_realized_frac_of_ctx']}")
    print(f"[written] {OUT_B}")
    print("=" * 96)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# FIX 1 — identity-audit KILL-GATE: is any argmax change MASK-SPECIFIC (vs native-causal, same cache)?
# EAGER both paths so the ONLY variable is my 4D all-true additive mask vs create_causal_mask's native mask.
# If they ever disagree on argmax -> the mask machinery is unsound -> KILL. If identical -> PASS (testA's
# greedy divergences are then attributable to generate's own is_causal-fastpath kernel, mask-INDEPENDENT).
# ════════════════════════════════════════════════════════════════════════════════════════════════

OUT_AUDIT = "research/paqc_identity_audit.json"


def _teacher_forced_logits(model, inputs, past, full_pos, ctx_end, van_ids, use_4d_mask):
    """EAGER teacher-forced forward of (suffix ++ van_ids) over the cropped context cache. If use_4d_mask:
    inject the all-true 4D additive mask (context all-allowed + causal); else attention_mask=None (native
    causal). Returns logits (S+G, V) on cpu float. Cache cropped back to ctx_end."""
    import torch
    dev = model.device; dtype = model.dtype
    suffix_ids = inputs["input_ids"][:, ctx_end:]
    S = suffix_ids.shape[1]; G = len(van_ids)
    van_t = torch.tensor([van_ids], device=dev)
    tf_ids = torch.cat([suffix_ids, van_t], dim=1)                       # (1, S+G)
    lastpos = int(full_pos[0, 0, inputs["input_ids"].shape[1] - 1])
    gen_pos = torch.tensor([[lastpos + 1 + i for i in range(G)]], device=dev).view(1, 1, G).expand(3, 1, G)
    tf_pos = torch.cat([full_pos[:, :, ctx_end:], gen_pos], dim=-1).contiguous()
    N = S + G
    if use_4d_mask:
        ctxblk = torch.ones(ctx_end, dtype=torch.bool, device=dev).view(1, 1, 1, ctx_end).expand(1, 1, N, ctx_end)
        causal = torch.tril(torch.ones(N, N, dtype=torch.bool, device=dev)).view(1, 1, N, N)
        am = _add_mask(torch.cat([ctxblk, causal], dim=-1), dtype, dev)
    else:
        am = None
    with torch.no_grad():
        out = model(input_ids=tf_ids, position_ids=tf_pos, attention_mask=am,
                    past_key_values=past, use_cache=True)
    past.crop(ctx_end)
    return out.logits[0].float().cpu(), S, G


def identity_audit(docs_per_cell=3):
    import torch
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id
    by_cell = _load_docs(docs_per_cell)
    pairs = []
    for cell, docs in by_cell.items():
        for doc in docs:
            pairs.append((cell, doc, doc["queries"][0]))            # q0 of each of the first-3 docs/cell (incl 226)
    rows = []
    mask_specific_total = 0
    for cell, doc, q in pairs:
        item = _item_for_query(doc, q)
        inputs, _ = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
        T = inputs["input_ids"].shape[1]
        ids = inputs["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); ctx_end = runs[-1][1]
        full_pos = full_positions(model, inputs, img_tok)
        with torch.no_grad():
            gv = model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                pad_token_id=proc.tokenizer.pad_token_id)
        van = gv[0, T:].tolist()
        G = len(van)
        past = prefill_context(model, inputs, full_pos, ctx_end)
        model.set_attn_implementation("eager")
        try:
            lm, S, _ = _teacher_forced_logits(model, inputs, past, full_pos, ctx_end, van, use_4d_mask=True)
            lu, _, _ = _teacher_forced_logits(model, inputs, past, full_pos, ctx_end, van, use_4d_mask=False)
        finally:
            model.set_attn_implementation("sdpa")
            del past; torch.cuda.empty_cache()
        positions = []
        n_mask_specific = 0; n_greedy_neartie = 0
        for i in range(G):
            ml = lm[S - 1 + i]; ul = lu[S - 1 + i]
            m_arg = int(ml.argmax()); u_arg = int(ul.argmax())
            top2 = torch.topk(ml, 2).values
            margin = float(top2[0] - top2[1])
            mask_specific = (m_arg != u_arg)
            neartie = (m_arg != van[i])
            if mask_specific:
                n_mask_specific += 1
            if neartie:
                n_greedy_neartie += 1
            positions.append({"i": i, "masked_argmax": m_arg, "unmasked_argmax": u_arg, "van_tok": van[i],
                              "mask_specific": mask_specific, "top2_margin": round(margin, 4),
                              "masked_vs_unmasked_maxabsdiff": round(float((ml - ul).abs().max()), 4)})
        mask_specific_total += n_mask_specific
        rows.append({"cell": cell, "doc": doc["doc_name"], "qid": q["id"], "T": T, "ctx_end": ctx_end, "G": G,
                     "n_mask_specific": n_mask_specific, "n_greedy_neartie_vs_van": n_greedy_neartie,
                     "max_masked_vs_unmasked_absdiff": max((p["masked_vs_unmasked_maxabsdiff"] for p in positions), default=0.0),
                     "positions": positions})
        print(f"  [audit] {cell}/{doc['doc_name'][:14]:14s} {q['id']:14s} G={G} mask_specific={n_mask_specific} "
              f"max|masked-unmasked|={rows[-1]['max_masked_vs_unmasked_absdiff']} "
              f"greedy-neartie(vs van)={n_greedy_neartie}", flush=True)
    del model; torch.cuda.empty_cache()
    verdict = "PASS" if mask_specific_total == 0 else "KILL"
    out = {"verdict": verdict, "n_pairs": len(rows), "mask_specific_argmax_changes_TOTAL": mask_specific_total,
           "criterion": "KILL iff any position where all-true-4D-mask argmax != native-causal argmax (EAGER, same "
                        "cache/positions). PASS => the 4D-mask machinery is identical to native causal; testA "
                        "greedy divergences are generate's is_causal-fastpath kernel (mask-independent).",
           "rows": rows}
    json.dump(out, open(OUT_AUDIT, "w"), indent=2)
    print("=" * 96)
    print(f"FIX-1 IDENTITY AUDIT: {verdict}  (mask-specific argmax changes = {mask_specific_total} across "
          f"{len(rows)} pairs; max |masked-unmasked| logit diff = "
          f"{max((r['max_masked_vs_unmasked_absdiff'] for r in rows), default=0.0)})")
    print(f"[written] {OUT_AUDIT}")
    print("=" * 96)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# FIXES 2-5 — the 30-doc/cell DEV SCREEN (frozen gates, proper stale/wrongq controls, stripe+tile,
# nominal-5% accounting + peak-mem, doc-cluster bootstrap paired vs CACHED full/oracle/retrieval_fresh).
# ════════════════════════════════════════════════════════════════════════════════════════════════

import paq as P                                                        # cluster_lb95 (doc-cluster bootstrap)

SCREEN_META = "research/paqc_screen_frozen_meta.json"
SCREEN_OUT = "research/paqc_screen_results.jsonl"
SCREEN_VERDICT = "research/paqc_screen_verdict.json"
SCREEN_DOCS = 30
TOPUP_OUT = "research/paqc_topup_results.jsonl"          # longdocurl 80-doc DEV top-up (paqkv@5% only)
TOPUP_VERDICT = "research/paqc_topup_verdict.json"
BUDGETS = [0.025, 0.05, 0.10]
TILE = 8
RANDOM_SEED = 0


def freeze_screen_meta():
    """FIX-5: freeze the DEV-screen population + arms + geometry + GATES before the run; chmod 444."""
    import hashlib, stat
    if os.path.exists(SCREEN_META):
        return json.load(open(SCREEN_META))
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    dev = {c: [d["doc_name"] for d in by[c][:SCREEN_DOCS]] for c in sorted(by)}
    nq = {c: sum(len(d["queries"]) for d in by[c][:SCREEN_DOCS]) for c in sorted(by)}
    meta = {
        "name": "PAQ-C/E2 PAQ-KV DEV screen (30 docs/cell, DEV-ONLY subset of paq_confirm_pin.json)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pin": CONFIRM_PIN,
        "pin_sha256": hashlib.sha256(open(CONFIRM_PIN, "rb").read()).hexdigest(),
        "sealed_set_UNTOUCHED": "research/paqb_fresh_pin.json (DISJOINT from DEV; NOT read/used here)",
        "dev_docs_per_cell": SCREEN_DOCS, "dev_docs": dev, "dev_n_queries": nq,
        "backend": {"prefill+decode": "sdpa", "preview": "eager toggle", "block": BLOCK, "tile": f"{TILE}x{TILE}",
                    "spatial_merge": 2},
        "accounting": "NOMINAL-5% decode-attention budget (NOT matched-token): '5%' = 5% of the doc's OWN visual "
                      "tokens; non-visual scaffold is free; realized tokens + realized fraction reported per doc.",
        "budgets": BUDGETS, "primary_r": R, "random_seed": RANDOM_SEED,
        "arms": ["paqkv_stripe@{2.5,5,10}%", "paqkv_tile@5%", "paqkv_stale@5% (q0 blocks on q1..; q0 excluded)",
                 "random_block@5% (seed 0)", "wrongq@5% (disjoint-gold partner q's blocks, decode true q; "
                 "contrast on cached-full-answerable only)", "page_attend@5% (granularity isolation)"],
        "baselines": "CACHED retrieval_fresh/full/oracle from research/paq_results.jsonl (NO new ColQwen2 runs)",
        "bootstrap": "paq.cluster_lb95 (doc-cluster, equal-cell, 10k, seed 0); LB95 = 2.5th pct two-sided 95% CI",
        "coverage": "100% on the 30 DEV docs/cell; a missing paqkv row -> method 0 / baseline 1 in-cluster",
        "GATES_frozen": {
            "G_A_ceiling_transfer": "per-cell mean(paqkv@5%) >= mean(cached full) - 0.02",
            "G_B_pooled_trajectory": "pooled cluster_LB95(paqkv@5% - retrieval_fresh) > 0",
            "G_B_long_mandate_guard": "longdocurl point(paqkv@5% - full) >= 0 AND point(paqkv@5% - rf) >= +0.02",
            "G_C_mechanism": "cluster_LB95(paqkv@5% - random_block) > 0 AND cluster_LB95(paqkv@5% - wrongq | "
                             "cached-full-answerable) > 0 AND pooled point(paqkv@5%) >= point(page_attend@5%)",
            "G_D_budget_curve": "per-cell mean(paqkv@2.5%) <= mean(@5%) <= mean(@10%) (monotone toward full)",
            "STOP_rule": "any G_A / G_B / G_B_long fail -> STOP (negative-result section, not a submission). "
                         "failed G_C mechanism controls also forbid any future sealed-set eval.",
        },
    }
    json.dump(meta, open(SCREEN_META, "w"), indent=2)
    os.chmod(SCREEN_META, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)   # 444 frozen
    print(f"[frozen] {SCREEN_META} (chmod 444)")
    return meta


def _screen_done(path):
    done = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
                done.add((r["cell"], r["doc"], r["qi"]))
            except Exception:
                pass
    return done


def _write_skip_rows(out_f, cell, doc, done, cached, reason, ctx_end=None):
    """CRASH-FIX (2026-07-16): an OOM-skipped doc must be VISIBLE and COUNTED, per the frozen coverage rule
    ('a missing paqkv row -> method 0 / baseline 1 in-cluster'). One explicit skip row per not-yet-done query:
    no paqkv_* keys (score_screen adversarially imputes paqkv_0.05=0), cached baselines KEPT. No silent loss."""
    dn = doc["doc_name"]
    for qi, q in enumerate(doc["queries"]):
        if (cell, dn, qi) in done:
            continue
        cb = cached.get((cell, dn, qi), {})
        rec = {"cell": cell, "doc": dn, "qi": qi, "qid": q["id"], "n_pages": doc["n_pages"],
               "ctx_end": ctx_end, "skip": reason,
               "full": cb.get("full"), "oracle": cb.get("oracle"), "rf": cb.get("retrieval_fresh"),
               "gold": q["gold_page_indices"]}
        out_f.write(json.dumps(rec) + "\n")
    out_f.flush()


def run_screen(docs_per_cell=SCREEN_DOCS, max_new=GEN_MAX_NEW, cells=None, paqkv_only=False,
               out_path=SCREEN_OUT, do_score=True, scorer="v0", cell_docs=None):
    """cells: restrict to a subset of cells (e.g. ['longdocurl']) for a per-cell top-up. paqkv_only: score ONLY
    the paqkv@5% (R) arm (the paqkv_0.05 decode is byte-identical to the full-arm run; the control arms are just
    skipped) — for the pre-frozen per-cell LB95(paqkv@5% - rf) bar. out_path/do_score let a top-up write to a
    SEPARATE file and skip clobbering the frozen 30-doc SCREEN_VERDICT. scorer: block-selection signal
    (v0 diffuse all-head / v1 L21.H18 / v2 layer-21 set) — ONLY the preview scoring changes."""
    import torch
    meta = freeze_screen_meta()
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = eos_ids(model)
    cached = _cached_baselines()
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    done = _screen_done(out_path)
    out_f = open(out_path, "a")
    torch.cuda.reset_peak_memory_stats()
    peak_gib = 0.0
    for cell in sorted(by):
        if cells is not None and cell not in cells:
            continue
        lim = (cell_docs or {}).get(cell, docs_per_cell)     # per-cell doc counts (e.g. long=80, mmlo=30)
        for doc in by[cell][:lim]:
            dn = doc["doc_name"]; nq = len(doc["queries"])
            if all((cell, dn, qi) in done for qi in range(nq)):
                print(f"  [screen] skip done {cell}/{dn[:16]} ({nq} q)", flush=True); continue
            t0 = time.time()
            torch.cuda.empty_cache()                     # CRASH-FIX: defragment between docs (covers all paths)
            # prefill ONCE
            item0 = _item_for_query(doc, doc["queries"][0])
            inp0, _ = build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
            ids0 = inp0["input_ids"][0].tolist(); runs = C1.image_token_runs(ids0, img_tok); ctx_end = runs[-1][1]
            gdims = grid_dims_from_inputs(inp0)
            stripe = stripe_blocks(runs, BLOCK); tiles = tile_blocks(runs, gdims, TILE)
            fp0 = full_positions(model, inp0, img_tok)
            try:
                past = prefill_context(model, inp0, fp0, ctx_end)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [screen] PREFILL-OOM {cell}/{dn[:16]} -> skip doc (RECORDED)", flush=True)
                _write_skip_rows(out_f, cell, doc, done, cached, "prefill-oom", ctx_end)
                continue
            # Phase 1: previews -> per-query selections (CRASH-FIX: OOM here was UNCAUGHT -> killed the run;
            # now guarded like prefill, with the skip RECORDED)
            perq = []                                                   # list of dicts per query
            gold_sets = [set(q["gold_page_indices"]) for q in doc["queries"]]
            inps = []
            try:
                for qi, q in enumerate(doc["queries"]):
                    item = _item_for_query(doc, q)
                    inputs, _ = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                    assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                    fp = full_positions(model, inputs, img_tok)
                    inputs.pop("pixel_values", None)           # decode reuses `past`; free per-query image tensors
                    inps.append((item, inputs, fp))
                    ts = preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer=scorer)
                    sb = block_scores_from_tokens(ts, stripe); tb = block_scores_from_tokens(ts, tiles)
                    ps = page_scores_from_tokens(ts, runs)
                    perq.append({
                        "stripe": {b: select_blocks(sb, stripe, b) for b in BUDGETS},
                        "tile5": select_blocks(tb, tiles, R),
                        "page5": select_pages(ps, runs, R),
                    })
            except torch.cuda.OutOfMemoryError:
                del past; torch.cuda.empty_cache()
                print(f"  [screen] PHASE1-OOM {cell}/{dn[:16]} -> skip doc (RECORDED)", flush=True)
                _write_skip_rows(out_f, cell, doc, done, cached, "phase1-oom", ctx_end)
                continue
            vis_tot = sum(b["ntok"] for b in stripe)
            rng = random.Random(RANDOM_SEED)
            rand_scores = [rng.random() for _ in stripe]
            rand_sel = select_blocks(rand_scores, stripe, R)
            # Phase 2: decodes
            for qi, q in enumerate(doc["queries"]):
                if (cell, dn, qi) in done:
                    continue
                item, inputs, fp = inps[qi]

                def dec(allowed):
                    return mmlb_scoring.score_item(
                        "docqa", restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, max_new)["text"], item)

                try:
                    acc = {}
                    if paqkv_only:                          # top-up: ONLY the paqkv@5% (R) arm for the LB95 bar
                        acc["paqkv_0.05"] = dec(allowed_from_blocks(ctx_end, runs, stripe, perq[qi]["stripe"][R]))
                    else:
                        for b in BUDGETS:
                            acc[f"paqkv_{b}"] = dec(allowed_from_blocks(ctx_end, runs, stripe, perq[qi]["stripe"][b]))
                        acc["tile_5"] = dec(allowed_from_blocks(ctx_end, runs, tiles, perq[qi]["tile5"]))
                        acc["page_5"] = dec(allowed_from_pages(ctx_end, runs, perq[qi]["page5"]))
                        acc["random_5"] = dec(allowed_from_blocks(ctx_end, runs, stripe, rand_sel))
                        pj = wrongq_partner(qi, gold_sets)
                        acc["wrongq_5"] = dec(allowed_from_blocks(ctx_end, runs, stripe, perq[pj]["stripe"][R]))
                        acc["stale_5"] = (dec(allowed_from_blocks(ctx_end, runs, stripe, perq[0]["stripe"][R]))
                                          if qi >= 1 else None)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f"  [screen] DECODE-OOM {cell}/{dn[:14]} q{qi}", flush=True)
                    acc = {"OOM": True}
                sel5 = perq[qi]["stripe"][R]
                vis_sel = sum(stripe[i]["ntok"] for i in sel5)
                cb = cached.get((cell, dn, qi), {})
                rec = {"cell": cell, "doc": dn, "qi": qi, "qid": q["id"], "n_pages": doc["n_pages"],
                       "scorer": scorer, "ctx_end": ctx_end, "vis_tokens": vis_tot, "vis_sel_5": vis_sel,
                       "realized_frac_5": round((vis_sel + (ctx_end - vis_tot)) / ctx_end, 4),
                       "wrongq_partner_qi": wrongq_partner(qi, gold_sets),
                       "full": cb.get("full"), "oracle": cb.get("oracle"), "rf": cb.get("retrieval_fresh"),
                       "gold": q["gold_page_indices"], **acc}
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            peak_gib = max(peak_gib, torch.cuda.max_memory_allocated() / 2**30)
            del past; torch.cuda.empty_cache()
            print(f"  [screen] {cell}/{dn[:16]:16s} nq={nq} ctx={ctx_end} peak={peak_gib:.1f}GiB {time.time()-t0:.0f}s", flush=True)
    out_f.close()
    del model; torch.cuda.empty_cache()
    if do_score:
        score_screen(peak_gib=peak_gib)
    return peak_gib


def score_screen(path=SCREEN_OUT, peak_gib=None):
    rows_all = [json.loads(l) for l in open(path)]
    dedup = {}
    for r in rows_all:
        dedup[(r["cell"], r["doc"], r["qi"])] = r                       # keep LAST (resume-safe)
    rows = list(dedup.values())
    cells = sorted({r["cell"] for r in rows})

    def present(r, k):
        return (k in r) and (r[k] is not None)

    # adversarial impute: missing paqkv -> 0 (method), baselines kept
    for r in rows:
        if not present(r, "paqkv_0.05"):
            r["paqkv_0.05"] = 0.0
        for k in ("full", "rf", "oracle"):
            if not present(r, k):
                r[k] = 0.0

    def mean(rs, k):
        v = [x[k] for x in rs if present(x, k)]
        return round(sum(v) / len(v), 4) if v else None

    def clb(rs, a, b):
        rr = [{"cell": x["cell"], "doc_name": x["doc"], a: x.get(a, 0.0) or 0.0, b: x.get(b, 0.0) or 0.0}
              for x in rs if present(x, a) or present(x, b)]
        return P.cluster_lb95(rr, a, b)

    summary = {"n_q": len(rows), "peak_gib": round(peak_gib, 2) if peak_gib else None, "by_cell": {}, "gates": {}}
    for c in cells:
        rc = [r for r in rows if r["cell"] == c]
        summary["by_cell"][c] = {
            "n": len(rc), "paqkv_5": mean(rc, "paqkv_0.05"), "paqkv_25": mean(rc, "paqkv_0.025"),
            "paqkv_10": mean(rc, "paqkv_0.1"), "full": mean(rc, "full"), "rf": mean(rc, "rf"),
            "oracle": mean(rc, "oracle"), "tile_5": mean(rc, "tile_5"), "page_5": mean(rc, "page_5"),
            "random_5": mean(rc, "random_5"), "wrongq_5": mean(rc, "wrongq_5"), "stale_5": mean([x for x in rc if x.get("qi", 0) >= 1], "stale_5"),
            "mean_realized_frac_5": mean(rc, "realized_frac_5"),
        }
    # gates
    ga = {c: (summary["by_cell"][c]["paqkv_5"] >= summary["by_cell"][c]["full"] - 0.02) for c in cells}
    gb = clb(rows, "paqkv_0.05", "rf")
    ldu = [r for r in rows if r["cell"] == "longdocurl"]
    gbl_full = round(mean(ldu, "paqkv_0.05") - mean(ldu, "full"), 4)
    gbl_rf = round(mean(ldu, "paqkv_0.05") - mean(ldu, "rf"), 4)
    g_bl = (gbl_full >= 0) and (gbl_rf >= 0.02)
    gc_rand = clb(rows, "paqkv_0.05", "random_5")
    ans = [r for r in rows if present(r, "full") and r["full"] > 0]     # cached-full-answerable subset
    gc_wrongq = clb(ans, "paqkv_0.05", "wrongq_5")
    paqkv_pool = round(sum(summary["by_cell"][c]["paqkv_5"] for c in cells) / len(cells), 4)
    page_pool = round(sum(summary["by_cell"][c]["page_5"] for c in cells) / len(cells), 4)
    gc = (gc_rand["lb95"] > 0) and (gc_wrongq["lb95"] > 0) and (paqkv_pool >= page_pool)
    gd = {c: (summary["by_cell"][c]["paqkv_25"] <= summary["by_cell"][c]["paqkv_5"] <= summary["by_cell"][c]["paqkv_10"])
          for c in cells}
    summary["gates"] = {
        "G_A_ceiling_transfer": {"pass": all(ga.values()), "per_cell": ga},
        "G_B_pooled_trajectory": {"pass": gb["lb95"] > 0, "LB95_paqkv_minus_rf": gb},
        "G_B_long_mandate_guard": {"pass": g_bl, "point_paqkv_minus_full": gbl_full, "point_paqkv_minus_rf": gbl_rf},
        "G_C_mechanism": {"pass": gc, "LB95_paqkv_minus_random": gc_rand, "LB95_paqkv_minus_wrongq_answerable": gc_wrongq,
                          "paqkv_pooled": paqkv_pool, "page_attend_pooled": page_pool, "n_answerable": len(ans)},
        "G_D_budget_curve": {"pass": all(gd.values()), "per_cell": gd},
    }
    stop = not (summary["gates"]["G_A_ceiling_transfer"]["pass"] and summary["gates"]["G_B_pooled_trajectory"]["pass"]
                and summary["gates"]["G_B_long_mandate_guard"]["pass"])
    summary["stripe_vs_tile_5"] = {c: {"stripe": summary["by_cell"][c]["paqkv_5"], "tile": summary["by_cell"][c]["tile_5"]}
                                   for c in cells}
    summary["VERDICT"] = "STOP" if stop else ("ALL_GATES_PASS" if all(
        summary["gates"][g]["pass"] for g in summary["gates"]) else "G_A_B_BLONG_PASS_but_G_C_or_D_fail")
    json.dump(summary, open(SCREEN_VERDICT, "w"), indent=2)
    print("=" * 100)
    print(f"PAQ-C DEV SCREEN VERDICT: {summary['VERDICT']}  (n={len(rows)} q, peak={summary['peak_gib']} GiB)")
    for c in cells:
        s = summary["by_cell"][c]
        print(f"  {c:<11} paqkv@5={s['paqkv_5']} (2.5={s['paqkv_25']},10={s['paqkv_10']}) full={s['full']} rf={s['rf']} "
              f"ora={s['oracle']} | tile={s['tile_5']} page={s['page_5']} rand={s['random_5']} wrongq={s['wrongq_5']} "
              f"stale={s['stale_5']} realized≈{s['mean_realized_frac_5']}")
    for g, v in summary["gates"].items():
        print(f"  {g}: {'PASS' if v['pass'] else 'FAIL'}  {({k: v[k] for k in v if k != 'pass'})}")
    print(f"[written] {SCREEN_VERDICT}")
    print("=" * 100)
    return summary


# ════════════════════════════════════════════════════════════════════════════════════════════════
# driver
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _lock():
    if os.path.exists(".haste_gpu.lock"):
        print(f"[lock] .haste_gpu.lock present: {open('.haste_gpu.lock').read().strip()} (single-owner assumed)")
        return False
    open(".haste_gpu.lock", "w").write(f"paqc_spike {os.getpid()} {time.time()}\n")
    return True


def smoke_largest(k=1):
    """FIX-4: GPU-smoke the LARGEST DEV docs (by n_pages) FIRST — prefill + preview + one restricted decode +
    peak-mem — to confirm the biggest cache fits before the full run."""
    import torch
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    biggest = []
    for c in sorted(by):
        biggest += sorted(by[c][:SCREEN_DOCS], key=lambda d: -d["n_pages"])[:k]
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id; eset = eos_ids(model)
    torch.cuda.reset_peak_memory_stats()
    for doc in biggest:
        item = _item_for_query(doc, doc["queries"][0])
        inputs, _ = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
        ids = inputs["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); ctx_end = runs[-1][1]
        gdims = grid_dims_from_inputs(inputs); stripe = stripe_blocks(runs, BLOCK); tiles = tile_blocks(runs, gdims, TILE)
        fp = full_positions(model, inputs, img_tok)
        t0 = time.time(); past = prefill_context(model, inputs, fp, ctx_end)
        ts = preview_tok_scores(model, proc, past, ctx_end, fp, doc["queries"][0]["question"])
        sel = select_blocks(block_scores_from_tokens(ts, stripe), stripe, R)
        _ = restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed_from_blocks(ctx_end, runs, stripe, sel), eset, 32)
        peak = torch.cuda.max_memory_allocated() / 2**30
        kv = 36 * 2 * 8 * 128 * 2 * ctx_end / 2**30
        print(f"  [smoke-largest] {doc['cell']}/{doc['doc_name'][:14]:14s} pages={doc['n_pages']} ctx={ctx_end} "
              f"kv={kv:.1f}GiB peak={peak:.1f}GiB n_tiles={len(tiles)} n_stripe={len(stripe)} {time.time()-t0:.0f}s", flush=True)
        del past; torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()
    print(f"[smoke-largest] peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB — fits 96GB: "
          f"{'YES' if peak < 90 else 'CHECK'}")


def run_topup(cell="longdocurl", docs_per_cell=80, scorer="v0"):
    """Pre-frozen-bar DEV TOP-UP: score paqkv@5% on ALL `cell` docs of the 80-doc confirm pin (reusing the 30
    already-scored screen rows), then the per-cell doc-cluster LB95(paqkv@5% - rf) at full power. The frozen
    30-doc SCREEN_OUT/SCREEN_VERDICT are LEFT INTACT; the top-up writes its own files. Sealed fresh pin UNTOUCHED.
    Imputation matches the frozen screen (missing paqkv/rf -> 0). V0-ONLY: it reuses V0 frozen-screen rows, so a
    non-v0 scorer here would silently mix scorers -> use run_scorer_bar() for variants."""
    assert scorer == "v0", "run_topup reuses V0 frozen-screen rows; for V1/V2 use run_scorer_bar()"
    # 1) SEED the top-up file with the `cell` rows already scored in the frozen screen (so resume skips them and
    #    they enter the 80-doc LB95 with their full-arm paqkv_0.05/rf).
    seeded = 0
    if not os.path.exists(TOPUP_OUT):
        dedup = {}
        if os.path.exists(SCREEN_OUT):
            for l in open(SCREEN_OUT):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("cell") == cell:
                    dedup[(r["cell"], r["doc"], r["qi"])] = r
        with open(TOPUP_OUT, "w") as f:
            for r in dedup.values():
                f.write(json.dumps(r) + "\n"); seeded += 1
    print(f"[topup] seeded {seeded} frozen-screen {cell} rows into {TOPUP_OUT}", flush=True)
    # 2) score the remaining `cell` docs (paqkv@5% only), resume-safe, no clobber of the frozen screen verdict.
    peak = run_screen(docs_per_cell=docs_per_cell, max_new=GEN_MAX_NEW, cells=[cell], paqkv_only=True,
                      out_path=TOPUP_OUT, do_score=False, scorer=scorer)
    # 3) per-cell LB95(paqkv@5% - rf) at full power (frozen-screen imputation + paq.cluster_lb95 10k seed 0).
    dedup = {}
    for l in open(TOPUP_OUT):
        r = json.loads(l); dedup[(r["cell"], r["doc"], r["qi"])] = r
    rows = [r for r in dedup.values() if r.get("cell") == cell]
    for r in rows:
        if r.get("paqkv_0.05") is None:
            r["paqkv_0.05"] = 0.0
        if r.get("rf") is None:
            r["rf"] = 0.0
    rr = [{"cell": r["cell"], "doc_name": r["doc"], "paqkv_0.05": r["paqkv_0.05"], "rf": r["rf"]} for r in rows]
    lb = P.cluster_lb95(rr, "paqkv_0.05", "rf")
    n_docs = len({r["doc"] for r in rows})
    n_skip = sum(1 for r in rows if r.get("skip"))
    go = lb["lb95"] > 0
    verdict = {"cell": cell, "n_docs": n_docs, "n_q": len(rows), "n_skip_rows": n_skip,
               "peak_gib": round(peak, 2) if peak else None,
               "paqkv5_mean": round(sum(r["paqkv_0.05"] for r in rows) / len(rows), 4),
               "rf_mean": round(sum(r["rf"] for r in rows) / len(rows), 4),
               "LB95_paqkv5_minus_rf": lb,
               "PRE_FROZEN_BAR": "per-cell doc-cluster LB95(paqkv@5% - rf) > 0 -> GO to one-touch; <=0 -> HOLD",
               "GO": go, "CALL": "GO" if go else "HOLD",
               "note": "frozen 30-doc SCREEN_OUT/VERDICT untouched; sealed fresh pin UNTOUCHED; paqkv@5% arm "
                       "byte-identical to the frozen screen (control arms skipped for economy)."}
    json.dump(verdict, open(TOPUP_VERDICT, "w"), indent=1)
    print(json.dumps({k: verdict[k] for k in ("cell", "n_docs", "n_q", "n_skip_rows", "paqkv5_mean", "rf_mean",
                                              "LB95_paqkv5_minus_rf", "GO", "CALL")}, indent=1))
    print(f"[topup] wrote {TOPUP_VERDICT}")
    return verdict


SCORER_SMOKE = "research/paqc_scorer_smoke.json"
SCORER_FILES = {"v1": "research/paqc_scorer_v1_results.jsonl", "v2": "research/paqc_scorer_v2_results.jsonl"}
SCORER_VERDICT = "research/paqc_scorer_verdict.json"
BAR_CELL_DOCS = {"longdocurl": 80, "mmlongdoc": 30}      # longdocurl 80 confirm docs; mmlongdoc 30 frozen-screen docs
POWER_MATCH_NDRAW = 73                                    # non-razor: match the smaller sealed set (73 long docs)


def _cluster_lb95_ndraw(rows, a, b, ndraw, n_boot=10000, seed=0):
    """Single-cell doc-cluster paired bootstrap drawing `ndraw` docs/replicate (power-matched to a smaller n).
    rows: dicts with 'doc_name' and 0/1 acc at a,b. LB95 = 2.5th pct of the mean per-query (a-b)."""
    import random as _r
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc_name"]].append(r[a] - r[b])
    docs = list(by_doc)

    def dmean(sample):
        vals = [d for doc in sample for d in by_doc[doc]]
        return (sum(vals) / len(vals)) if vals else 0.0
    point = dmean(docs)
    rng = _r.Random(seed); dist = []
    for _ in range(n_boot):
        samp = [docs[rng.randrange(len(docs))] for _ in range(ndraw)]
        dist.append(dmean(samp))
    dist.sort()
    return {"delta": point, "lb95": dist[int(0.025 * n_boot)], "ub95": dist[int(0.975 * n_boot)],
            "ndraw": ndraw, "n_docs": len(docs), "n_q": len(rows)}


def _load_variant_rows(path):
    dd = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
            except Exception:
                continue
            dd[(r["cell"], r["doc"], r["qid"])] = r          # dedup, keep last (resume-safe)
    return dd


def run_scorer_bar():
    """DEV BAR (Sol-adjusted): run V1 + V2 (paqkv@5% only) on longdocurl (80 confirm docs) + mmlongdoc (30
    frozen-screen docs), cached rf/full (NO new ColQwen2). Aborts BEFORE GPU if any scored query lacks cached rf
    (Sol #2: never impute a missing baseline). Then computes the sharpened verdict."""
    cached = _cached_baselines()
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    missing = []                                             # Sol #2: complete cached rf REQUIRED or ABORT
    for cell, nd in BAR_CELL_DOCS.items():
        for doc in by[cell][:nd]:
            for qi, q in enumerate(doc["queries"]):
                if cached.get((cell, doc["doc_name"], qi), {}).get("retrieval_fresh") is None:
                    missing.append((cell, doc["doc_name"], q["id"]))
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} scored queries lack a cached rf (ColQwen2) baseline; never impute "
                         f"a missing baseline to 0. Missing (cell,doc,qid): {missing[:25]}"
                         f"{' ...' if len(missing) > 25 else ''}")
    print(f"[bar] cached rf complete for all {sum(len(by[c][:n]) for c, n in BAR_CELL_DOCS.items())} docs; running V1,V2", flush=True)
    for scorer in ("v1", "v2"):
        run_screen(paqkv_only=True, out_path=SCORER_FILES[scorer], do_score=False, scorer=scorer,
                   cells=list(BAR_CELL_DOCS), cell_docs=BAR_CELL_DOCS)
    return score_scorer_bar()


def score_scorer_bar():
    """Sharpened GO bar (Sol #3): V1 is the SOLE GO-eligible primary; V2 diagnostic-only. GO iff ALL of:
    (a) both-cell LB95(V1-rf)>0; (b) longdocurl LB95(V1-V0)>0; (c) 73-doc power-matched longdocurl LB95(V1-rf)>0.
    Method-only imputation (paqkv missing->0, ACTUAL rf retained); missing rf is a hard error (should not occur)."""
    v0 = {k: v for k, v in _load_variant_rows(TOPUP_OUT).items() if k[0] == "longdocurl"}
    v0.update({k: v for k, v in _load_variant_rows(SCREEN_OUT).items() if k[0] == "mmlongdoc"})
    V = {"v1": _load_variant_rows(SCORER_FILES["v1"]), "v2": _load_variant_rows(SCORER_FILES["v2"])}

    def prep(dd, name):
        for k, r in dd.items():
            if r.get("paqkv_0.05") is None:
                r["paqkv_0.05"] = 0.0                        # method failure -> 0 (Sol #2: only the METHOD imputes)
            assert r.get("rf") is not None, f"{name}: missing cached rf at {k} (must have aborted pre-run)"
        return dd
    prep(v0, "v0"); prep(V["v1"], "v1"); prep(V["v2"], "v2")

    def percell_lb_vs_rf(dd, cell):
        rows = [{"cell": cell, "doc_name": k[1], "m": r["paqkv_0.05"], "rf": r["rf"]} for k, r in dd.items() if k[0] == cell]
        return P.cluster_lb95(rows, "m", "rf") if rows else None

    def mean_acc(dd, cell, key="paqkv_0.05"):
        vs = [r[key] for k, r in dd.items() if k[0] == cell]
        return round(sum(vs) / len(vs), 4) if vs else None

    # per-cell LB95(variant - rf), all variants both cells
    percell = {}
    for name, dd in (("v0", v0), ("v1", V["v1"]), ("v2", V["v2"])):
        percell[name] = {c: percell_lb_vs_rf(dd, c) for c in BAR_CELL_DOCS}
    means = {name: {c: {"paqkv": mean_acc(dd, c), "rf": mean_acc(dd, c, "rf")} for c in BAR_CELL_DOCS}
             for name, dd in (("v0", v0), ("v1", V["v1"]), ("v2", V["v2"]))}

    # alignment: V1 (doc,qid) set must equal V0's per cell (Sol #3: pair on identical (doc,qid))
    align = {}
    for c in BAR_CELL_DOCS:
        kv1 = {k for k in V["v1"] if k[0] == c}
        kv0 = {k for k in v0 if k[0] == c}
        align[c] = {"v1_n": len(kv1), "v0_n": len(kv0), "aligned": kv1 == kv0,
                    "v1_minus_v0": sorted(list(kv1 - kv0))[:10], "v0_minus_v1": sorted(list(kv0 - kv1))[:10]}
        assert kv1 == kv0, f"{c}: V1/V0 (doc,qid) mismatch (v1 {len(kv1)} vs v0 {len(kv0)}) -> cannot pair; {align[c]}"

    # (b) longdocurl paired LB95(V1 - V0)
    lkeys = [k for k in V["v1"] if k[0] == "longdocurl"]
    paired = [{"cell": "longdocurl", "doc_name": k[1], "v1": V["v1"][k]["paqkv_0.05"], "v0": v0[k]["paqkv_0.05"]} for k in lkeys]
    lb_v1_v0 = P.cluster_lb95(paired, "v1", "v0")
    # (c) 73-doc power-matched longdocurl LB95(V1 - rf)
    long_v1_rf = [{"doc_name": k[1], "m": V["v1"][k]["paqkv_0.05"], "rf": V["v1"][k]["rf"]} for k in lkeys]
    lb73 = _cluster_lb95_ndraw(long_v1_rf, "m", "rf", POWER_MATCH_NDRAW)

    a = (percell["v1"]["longdocurl"]["lb95"] > 0) and (percell["v1"]["mmlongdoc"]["lb95"] > 0)
    b = lb_v1_v0["lb95"] > 0
    c = lb73["lb95"] > 0
    GO = bool(a and b and c)
    verdict = {
        "bar": "V1 SOLE primary (V2 diagnostic-only). GO iff (a) both-cell LB95(V1-rf)>0 AND (b) longdocurl "
               "LB95(V1-V0)>0 AND (c) 73-doc power-matched longdocurl LB95(V1-rf)>0.",
        "means": means, "percell_LB95_variant_minus_rf": percell, "alignment": align,
        "longdocurl_LB95_V1_minus_V0": lb_v1_v0, "longdocurl_73doc_LB95_V1_minus_rf": lb73,
        "conditions": {"a_both_cell_V1_gt_rf": a, "b_long_V1_gt_V0": b, "c_long_73doc_V1_gt_rf": c},
        "GO": GO, "CALL": "GO" if GO else "NO-GO",
        "V2_note": "DIAGNOSTIC ONLY (benchmark-derived head set) — cannot authorize GO.",
        "sealed_UNTOUCHED": "research/paqb_fresh_pin.json not read/used",
    }
    json.dump(verdict, open(SCORER_VERDICT, "w"), indent=1)
    print(json.dumps({"CALL": verdict["CALL"], "conditions": verdict["conditions"],
                      "V1_percell_minus_rf": {c: round(percell["v1"][c]["lb95"], 4) for c in BAR_CELL_DOCS},
                      "long_V1_minus_V0_lb95": round(lb_v1_v0["lb95"], 4),
                      "long_73doc_V1_minus_rf_lb95": round(lb73["lb95"], 4),
                      "V2_percell_minus_rf": {c: round(percell["v2"][c]["lb95"], 4) for c in BAR_CELL_DOCS}}, indent=1))
    print(f"[bar] wrote {SCORER_VERDICT}")
    return verdict


def smoke_scorer(docs_per_cell=3, max_new=GEN_MAX_NEW, decode_per_doc=2):
    """GPU SMOKE (2-3 longdocurl docs): confirm V1 (L21.H18) runs, 0 OOM, and its selected 5% STRIPE blocks DIFFER
    from V0's (sanity that the head swap changes selection). Decodes a couple queries per doc for a taste of the
    paqkv accuracy under each scorer. Does NOT run the DEV bar. Uses ONE prefill/doc reused across v0/v1
    (preview + restricted_decode both crop the cache back to ctx_end)."""
    import torch
    model, proc = load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = eos_ids(model)
    cached = _cached_baselines()
    pin = json.load(open(CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    docs = by["longdocurl"][:docs_per_cell]
    torch.cuda.reset_peak_memory_stats()
    rows, n_oom = [], 0
    for doc in docs:
        dn = doc["doc_name"]
        torch.cuda.empty_cache()
        item0 = _item_for_query(doc, doc["queries"][0])
        inp0, _ = build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
        ids0 = inp0["input_ids"][0].tolist(); runs = C1.image_token_runs(ids0, img_tok); ctx_end = runs[-1][1]
        stripe = stripe_blocks(runs, BLOCK)
        fp0 = full_positions(model, inp0, img_tok)
        try:
            past = prefill_context(model, inp0, fp0, ctx_end)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); n_oom += 1; print(f"  [smoke] PREFILL-OOM {dn[:16]}", flush=True); continue
        for qi, q in enumerate(doc["queries"][:decode_per_doc]):
            item = _item_for_query(doc, q)
            inputs, _ = build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
            fp = full_positions(model, inputs, img_tok); inputs.pop("pixel_values", None)
            sels = {}
            try:
                for sc in ("v0", "v1"):
                    ts = preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer=sc)
                    sels[sc] = set(select_blocks(block_scores_from_tokens(ts, stripe), stripe, R))
                acc = {}
                for sc in ("v0", "v1"):
                    allowed = allowed_from_blocks(ctx_end, runs, stripe, sorted(sels[sc]))
                    acc[sc] = mmlb_scoring.score_item(
                        "docqa", restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, max_new)["text"], item)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); n_oom += 1; print(f"  [smoke] DECODE/PREVIEW-OOM {dn[:14]} q{qi}", flush=True); continue
            inter = len(sels["v0"] & sels["v1"]); union = len(sels["v0"] | sels["v1"]) or 1
            cb = cached.get(("longdocurl", dn, qi), {})
            rec = {"doc": dn, "qi": qi, "ctx_end": ctx_end, "n_blocks": len(stripe),
                   "n_sel_v0": len(sels["v0"]), "n_sel_v1": len(sels["v1"]),
                   "sel_overlap": inter, "sel_jaccard": round(inter / union, 3),
                   "sel_differs": sels["v0"] != sels["v1"],
                   "paqkv_v0": acc["v0"], "paqkv_v1": acc["v1"], "rf": cb.get("retrieval_fresh"),
                   "gold": q["gold_page_indices"]}
            rows.append(rec)
            print(f"  [smoke] {dn[:16]} q{qi} ctx={ctx_end} jaccard={rec['sel_jaccard']} differs={rec['sel_differs']} "
                  f"paqkv v0={acc['v0']:.2f} v1={acc['v1']:.2f} rf={cb.get('retrieval_fresh')}", flush=True)
        del past; torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    n = len(rows) or 1
    summary = {"n_docs": len(docs), "n_q": len(rows), "n_oom": n_oom, "peak_gib": round(peak, 2),
               "mean_sel_jaccard_v0_v1": round(sum(r["sel_jaccard"] for r in rows) / n, 3),
               "n_q_selection_differs": sum(1 for r in rows if r["sel_differs"]),
               "paqkv_v0_mean": round(sum(r["paqkv_v0"] for r in rows) / n, 3),
               "paqkv_v1_mean": round(sum(r["paqkv_v1"] for r in rows) / n, 3),
               "rows": rows,
               "NOTE": "SMOKE only (2-3 docs) — NOT the DEV bar; no statistical claim. Confirms V1 runs/0-OOM and "
                       "the head swap changes block selection."}
    json.dump(summary, open(SCORER_SMOKE, "w"), indent=1)
    del model; torch.cuda.empty_cache()
    print(json.dumps({k: summary[k] for k in ("n_docs", "n_q", "n_oom", "peak_gib", "mean_sel_jaccard_v0_v1",
                                              "n_q_selection_differs", "paqkv_v0_mean", "paqkv_v1_mean")}, indent=1))
    print(f"[smoke] wrote {SCORER_SMOKE}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gpu-smoke", action="store_true", dest="gpu_smoke")
    ap.add_argument("--smoke-largest", action="store_true", dest="smoke_largest")
    ap.add_argument("--identity-audit", action="store_true", dest="identity_audit")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--topup", action="store_true", help="longdocurl 80-doc DEV top-up (paqkv@5% bar)")
    ap.add_argument("--smoke-scorer", action="store_true", dest="smoke_scorer", help="GPU smoke V0 vs V1 scorer")
    ap.add_argument("--dev-bar", action="store_true", dest="dev_bar", help="run V1+V2 DEV bar (both cells) + verdict")
    ap.add_argument("--score-bar", action="store_true", dest="score_bar", help="recompute the DEV-bar verdict (CPU)")
    ap.add_argument("--scorer", default="v0", choices=list(SCORERS), help="block-selection scorer variant")
    ap.add_argument("--score-screen", action="store_true", dest="score_screen")
    ap.add_argument("--testA", action="store_true")
    ap.add_argument("--testB", action="store_true")
    ap.add_argument("--run", action="store_true", help="TEST A then (if PASS) TEST B")
    ap.add_argument("--docs-per-cell", type=int, default=3, dest="docs_per_cell")
    ap.add_argument("--max-new", type=int, default=48, dest="max_new")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score_screen:
        score_screen(); return
    if args.score_bar:
        score_scorer_bar(); return
    made = _lock()
    try:
        if args.gpu_smoke:
            test_A(docs_per_cell=1, queries_per_doc=1, max_new=args.max_new, smoke=True); return
        if args.smoke_largest:
            smoke_largest(); return
        if args.identity_audit:
            identity_audit(docs_per_cell=args.docs_per_cell); return
        if args.screen:
            run_screen(scorer=args.scorer); return          # Sol #1: thread --scorer (was dead-wired -> silent V0)
        if args.topup:
            run_topup(); return
        if args.dev_bar:
            run_scorer_bar(); return
        if args.smoke_scorer:
            smoke_scorer(docs_per_cell=args.docs_per_cell if args.docs_per_cell > 1 else 3); return
        if args.testA:
            test_A(docs_per_cell=args.docs_per_cell, max_new=args.max_new); return
        if args.testB:
            test_B(docs_per_cell=args.docs_per_cell, max_new=GEN_MAX_NEW); return
        if args.run:
            a = test_A(docs_per_cell=args.docs_per_cell, max_new=args.max_new)
            if a["verdict"] == "PASS":
                test_B(docs_per_cell=min(3, args.docs_per_cell), max_new=GEN_MAX_NEW)
            else:
                print(f"[run] TEST A did not PASS ({a['verdict']}) — skipping TEST B per go/no-go.")
            return
        ap.error("pass --selftest | --gpu-smoke | --smoke-largest | --identity-audit | --screen | --topup | "
                 "--dev-bar | --score-bar | --smoke-scorer | --score-screen | --testA | --testB | --run")
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


if __name__ == "__main__":
    main()
