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
# PURE — block partition, always-keep, selection, allowed-mask construction (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def block_partition(runs: List[Tuple[int, int]], block: int = BLOCK) -> List[Dict]:
    """Partition each page's image-token run [s,e) into <=block-token blocks (page-ALIGNED; a block never
    crosses a page). Returns blocks in document order: {start,end,page,ntok}. MECE over the union of runs."""
    blocks = []
    for pg, (s, e) in enumerate(runs):
        bs = s
        while bs < e:
            be = min(bs + block, e)
            blocks.append({"start": bs, "end": be, "page": pg, "ntok": be - bs})
            bs = be
    return blocks


def always_keep_ctx(ctx_end: int, runs: List[Tuple[int, int]]) -> List[bool]:
    """Boolean over context positions [0,ctx_end): True = ALWAYS-KEEP (non-visual scaffold: BOS/system/
    template/page-labels/separators), False = visual (in the block budget pool). Spike accounting: the whole
    non-visual context is free scaffold (tiny vs ~52K visual tokens); only visual blocks compete for budget."""
    keep = [True] * ctx_end
    for (s, e) in runs:
        for j in range(s, min(e, ctx_end)):
            keep[j] = False
    return keep


def block_scores_from_tokens(tok_scores: List[float], blocks: List[Dict]) -> List[float]:
    """Per-block score = MEAN of the block's per-token question->context attention (paq mean-agg readout)."""
    out = []
    for b in blocks:
        seg = tok_scores[b["start"]:b["end"]]
        out.append(sum(seg) / len(seg) if seg else float("-inf"))
    return out


def select_blocks(bscores: List[float], blocks: List[Dict], r: float = R) -> List[int]:
    """Top blocks by score until cumulative VISUAL tokens >= r * total visual tokens (matched token budget)."""
    btoks = [b["ntok"] for b in blocks]
    return Q.select_budget(bscores, btoks, r)


def allowed_ctx_positions(ctx_end: int, runs: List[Tuple[int, int]], blocks: List[Dict],
                          selected: Sequence[int]) -> List[bool]:
    """Boolean over [0,ctx_end): True iff a query/generated token may attend to this context position =
    (always-keep scaffold) OR (inside a SELECTED visual block)."""
    allowed = always_keep_ctx(ctx_end, runs)
    sset = set(selected)
    for bi in sset:
        b = blocks[bi]
        for j in range(b["start"], b["end"]):
            allowed[j] = True
    return allowed


def allowed_matrix(allowed_ctx: List[bool], q_global: List[int], kv_len: int, ctx_end: int) -> List[List[bool]]:
    """Reference (pure) boolean attend-matrix [q][kv] for a set of query rows at absolute positions q_global
    over a kv cache of length kv_len. Context columns (<ctx_end) gated by allowed_ctx; suffix/generated columns
    (>=ctx_end) gated causally (kv<=query global position). GPU builds the same thing as a torch additive mask."""
    M = []
    for gp in q_global:
        row = []
        for j in range(kv_len):
            if j < ctx_end:
                row.append(bool(allowed_ctx[j]))
            else:
                row.append(j <= gp)
        M.append(row)
    return M


def paqkv_stale_blocks(perq_selected: List[List[int]]) -> List[int]:
    """Isolation control: commit the FIRST query's selected blocks, reuse for all queries of the doc."""
    return list(perq_selected[0]) if perq_selected else []


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (pure)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    C1.selftest()
    mmlb_scoring.selftest()
    Q.selftest()
    # image-token runs -> block partition (MECE, page-aligned, none crosses a page)
    runs = [(2, 70), (72, 100)]                      # page0: 68 visual toks; page1: 28 toks
    blocks = block_partition(runs, block=64)
    assert [b["ntok"] for b in blocks] == [64, 4, 28], blocks   # page0 -> 64+4, page1 -> 28
    assert sum(b["ntok"] for b in blocks) == (70 - 2) + (100 - 72)
    assert all(b["end"] <= runs[b["page"]][1] and b["start"] >= runs[b["page"]][0] for b in blocks)  # no crossing
    assert [b["page"] for b in blocks] == [0, 0, 1]
    # always-keep: non-visual positions are free scaffold
    ak = always_keep_ctx(100, runs)
    assert ak[0] and ak[1] and not ak[2] and not ak[69] and ak[70] and ak[71] and not ak[72]
    assert sum(ak) == 100 - ((70 - 2) + (100 - 72))
    # block scoring + selection (budget pool = visual tokens only)
    tok = [0.0] * 100
    for j in range(72, 100):
        tok[j] = 1.0                                 # page1 block hot
    bs = block_scores_from_tokens(tok, blocks)
    assert bs[2] == 1.0 and bs[0] == 0.0
    sel = select_blocks(bs, blocks, r=0.30)          # 30% of 96 visual toks = ~28 -> the hot 28-tok block
    assert 2 in sel, (sel, bs)
    # allowed positions: scaffold + selected block True; unselected visual False
    allowed = allowed_ctx_positions(100, runs, blocks, sel)
    assert allowed[0] and allowed[72] and allowed[99]
    assert not allowed[2] and not allowed[40]        # page0 visual, not selected
    # allowed_matrix: 100% keep == pure causal; restricted drops unselected context cols
    ctx_end = 100
    allow_all = [True] * ctx_end
    M = allowed_matrix(allow_all, q_global=[100, 101], kv_len=102, ctx_end=ctx_end)
    assert all(M[0][:101]) and not M[0][101]         # row @100 attends [0..100], not 101 (causal)
    assert all(M[1][:102])                           # row @101 attends everything
    Mr = allowed_matrix(allowed, q_global=[100], kv_len=101, ctx_end=ctx_end)
    assert Mr[0][0] and Mr[0][72] and not Mr[0][2] and Mr[0][100]   # ctx gated, self (causal) kept
    # stale = first query's blocks
    assert paqkv_stale_blocks([[1, 2], [3, 4], [0]]) == [1, 2]
    print("paqc_spike selftest: OK (block partition MECE/page-aligned, always-keep, block-select, "
          "allowed-mask 100%==causal + restricted, stale)")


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
        out = model(input_ids=ids, pixel_values=inputs["pixel_values"], image_grid_thw=inputs.get("image_grid_thw"),
                    position_ids=ctx_pos, attention_mask=None, use_cache=True)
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
    ones_tail = None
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
    past.crop(ctx_end)                                                       # restore for reuse
    text = proc.decode(gen, skip_special_tokens=True)
    return {"text": text, "gen_ids": gen, "first_logits": first_logits}


def eos_ids(model):
    e = model.generation_config.eos_token_id
    if e is None:
        return set()
    return set(e) if isinstance(e, (list, tuple)) else {int(e)}


# ── TEST-B question-preview: eager-only question->context attention over the full-doc cache ──
def preview_block_scores(model, proc, past, ctx_end, runs, blocks, full_pos, question):
    """Toggle to eager, forward '\\n\\nQuestion: '+question over the retained cache, capture per-layer
    question->context mean attention (mean over heads + question rows), sum over layers -> per-token score ->
    per-block MEAN. Crop the cache back. Toggle to sdpa. Returns block_scores (len=len(blocks))."""
    import torch
    mods = _find_decoder_attn_local(model)
    cap = {"acc": None, "on": False}

    def mk():
        def hook(module, inp, out):
            if not cap["on"]:
                return
            a = None
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(o) and o.dim() == 4:
                    a = o; break
            if a is None:
                return
            s = a[0].float().mean(dim=0).mean(dim=0)[:ctx_end].cpu()          # (ctx_end,) mean heads+q-rows
            cap["acc"] = s if cap["acc"] is None else cap["acc"] + s
        return hook

    model.set_attn_implementation("eager")
    handles = [m.register_forward_hook(mk()) for _, m in mods]
    try:
        q_ids = proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
        Sq = len(q_ids)
        base = full_pos[:, :, ctx_end].view(3, 1, 1)                          # next text position after context
        prev_pos = (base + torch.arange(Sq, device=model.device).view(1, 1, Sq)).contiguous()
        cap["acc"] = None; cap["on"] = True
        with torch.no_grad():
            model(input_ids=torch.tensor([q_ids], device=model.device), position_ids=prev_pos,
                  attention_mask=None, past_key_values=past, use_cache=True)
        cap["on"] = False
    finally:
        for h in handles:
            h.remove()
        past.crop(ctx_end)
        model.set_attn_implementation("sdpa")
    tok_scores = (cap["acc"] / len(mods)).tolist() if cap["acc"] is not None else [0.0] * ctx_end
    return block_scores_from_tokens(tok_scores, blocks)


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
            blocks = block_partition(runs, BLOCK)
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
                bscores = preview_block_scores(model, proc, past, ctx_end, runs, blocks, full_pos, q["question"])
                sel = select_blocks(bscores, blocks, r)
                perq_selected.append(sel)
                allowed = allowed_ctx_positions(ctx_end, runs, blocks, sel)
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
            wq_scores = preview_block_scores(model, proc, past, ctx_end, runs, blocks, fp0, " ".join(toks))
            wq_sel = select_blocks(wq_scores, blocks, r)
            wq_allowed = allowed_ctx_positions(ctx_end, runs, blocks, wq_sel)
            wq = restricted_decode(model, proc, inp0, past, fp0, ctx_end, wq_allowed, eset, max_new)
            stale_sel = paqkv_stale_blocks(perq_selected)
            stale_allowed = allowed_ctx_positions(ctx_end, runs, blocks, stale_sel)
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
# driver
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _lock():
    if os.path.exists(".haste_gpu.lock"):
        print(f"[lock] .haste_gpu.lock present: {open('.haste_gpu.lock').read().strip()} (single-owner assumed)")
        return False
    open(".haste_gpu.lock", "w").write(f"paqc_spike {os.getpid()} {time.time()}\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gpu-smoke", action="store_true", dest="gpu_smoke")
    ap.add_argument("--testA", action="store_true")
    ap.add_argument("--testB", action="store_true")
    ap.add_argument("--run", action="store_true", help="TEST A then (if PASS) TEST B")
    ap.add_argument("--docs-per-cell", type=int, default=3, dest="docs_per_cell")
    ap.add_argument("--max-new", type=int, default=48, dest="max_new")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    made = _lock()
    try:
        if args.gpu_smoke:
            test_A(docs_per_cell=1, queries_per_doc=1, max_new=args.max_new, smoke=True); return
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
        ap.error("pass --selftest | --gpu-smoke | --testA | --testB | --run")
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


if __name__ == "__main__":
    main()
