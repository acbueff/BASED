#!/usr/bin/env python
"""c1_selector — C1 (QSELECT): training-free query-conditioned page selector for Qwen3-VL docQA.

Port of the O13 `score_context_qattn` (the program's one live positive) text->vision + Qwen2.5->Qwen3-VL.
Plan: research/design_notes/c1_build_plan_2026-07-13.md.

MECHANISM (eager two-pass, validated by probe_qattn_vl):
  1. COARSE render: pre-resize each page to ~PAGE_TOKENS visual tokens (per-content max_pixels is IGNORED by
     Qwen3VLProcessor, so we resize PIL images), interleave, processor -> input_ids + pixel_values.
     Coarse res keeps the biggest longdocurl item (~85 pages) ~<15K tokens -> single-forward eager prefill
     fits (no chunking; the O13 chunking-with-pixel_values problem is sidestepped).
  2. Pass-1 prefill (output_attentions=False) -> KV cache; Pass-2 question preview (output_attentions=True)
     -> attn (1, H, n_q, n_ctx+n_q). EAGER (sdpa returns None attentions in tf-5.5.4).
  3. per-context-token score = mean over heads (ALL heads v1; mined retrieval heads = refinement) of
     mean-over-question-rows of question->context attention. per-PAGE score = mean (or max) over that page's
     image-token span (spans = runs of image_token_id, validated to map 1:1 to pages in document order).
  4. select top-b pages -> read at FULL res (reuse kg1_screen.render_context + reader).

CHEAP-KILL (this file's --feasibility): qattn gold-recall@b on longdocurl vs CLIP's 0.10-0.20. If qattn also
~0.10 -> C1 can't find the page -> dead. If high -> query-conditioned selection works -> proceed to read-eval.
MANDATORY control: wrong/shuffled question must KILL the gold-recall lift (F35/F36).

Usage: `--selftest` | `--feasibility [--n K] [--heads PATH]` (GPU scorer only, no read).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K

PAGE_TOKENS_COARSE = 128          # max visual tokens/page for SCORING (not reading)
TARGET_TOTAL_TOKENS = 3500        # cap total scoring context so single-forward EAGER prefill fits (~2GB)
PIN = "research/kg1_pinned_subset.json"


# ───────────────────────── PURE (CPU-selftestable) ─────────────────────────

def image_token_runs(input_ids: List[int], image_token_id: int) -> List[Tuple[int, int]]:
    """Contiguous [start,end) runs of image_token_id in input_ids -> one run per page, document order."""
    runs, s = [], None
    for i, t in enumerate(input_ids):
        if t == image_token_id and s is None:
            s = i
        elif t != image_token_id and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(input_ids)))
    return runs


def per_page_scores(token_scores: List[float], runs: List[Tuple[int, int]], agg: str = "mean") -> List[float]:
    """Aggregate per-context-token scores into per-page scores over each page's image-token run."""
    out = []
    for (a, b) in runs:
        span = token_scores[a:b]
        if not span:
            out.append(float("-inf")); continue
        out.append(sum(span) / len(span) if agg == "mean" else max(span))
    return out


def topb_pages(page_scores: List[float], b: int) -> List[int]:
    return sorted(sorted(range(len(page_scores)), key=lambda i: (-page_scores[i], i))[:b])


def gold_recall_at_b(selected_pages: List[int], gold_pages: List[int]) -> float:
    if not gold_pages:
        return 1.0
    return float(any(g in set(selected_pages) for g in gold_pages))


def selftest():
    ids = [5, 999, 999, 7, 999, 999, 999, 8, 999]      # image_token_id = 999
    runs = image_token_runs(ids, 999)
    assert runs == [(1, 3), (4, 7), (8, 9)], runs        # 3 pages
    ts = [0, 0.2, 0.4, 0, 0.9, 0.8, 0.7, 0, 0.1]         # per-token scores
    ps = per_page_scores(ts, runs, "mean")
    assert abs(ps[0] - 0.3) < 1e-9 and abs(ps[1] - 0.8) < 1e-9 and abs(ps[2] - 0.1) < 1e-9, ps
    assert topb_pages(ps, 1) == [1] and topb_pages(ps, 2) == [0, 1]   # page 1 highest, then 0
    assert gold_recall_at_b([1], [1, 2]) == 1.0 and gold_recall_at_b([0], [1, 2]) == 0.0
    assert per_page_scores([1, 2], [(0, 0)], "mean")[0] == float("-inf")  # empty run guard
    print("c1_selector selftest: OK (image-token runs, per-page agg, top-b, gold-recall)")


# ───────────────────────── GPU ─────────────────────────

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def load_scorer(heads_path: Optional[str] = None, page_tokens: int = PAGE_TOKENS_COARSE):
    """Load Qwen3-VL EAGER for two-pass attention scoring. Returns score_pages(item, question)->page_scores."""
    _ipv4()
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from PIL import Image
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    img_tok = model.config.image_token_id

    heads_by_layer = None
    if heads_path and os.path.exists(heads_path):
        d = json.load(open(heads_path))
        heads_by_layer = {}
        for h in d["retrieval_heads"]:
            heads_by_layer.setdefault(int(h["layer"]), []).append(int(h["head"]))

    def coarse_image(path, page_tokens_i):
        # longest side so grid ~ sqrt(page_tokens*4)*28 px (merge=2 => tokens = (h/28*w/28)/4)
        side = int((page_tokens_i * 4) ** 0.5) * 28
        im = Image.open(path).convert("RGB")
        w, h = im.size
        scale = side / max(w, h)
        if scale < 1.0:
            im = im.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.LANCZOS)
        return im

    @torch.no_grad()
    def score_pages(page_paths: List[str], question: str):
        """Return per-page qattn scores. ADAPTIVE coarse res: cap total context ~TARGET_TOTAL so the single
        eager prefill fits (fewer tokens/page for many-page items)."""
        n = len(page_paths)
        page_tokens_i = max(32, min(page_tokens, TARGET_TOTAL_TOKENS // max(1, n)))
        imgs = [coarse_image(os.path.join(K.IMAGE_ROOT, p), page_tokens_i) for p in page_paths]
        content, texts = [], []
        for i, im in enumerate(imgs):
            content.append({"type": "text", "text": f"Document page {i}: "})
            content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": "\n"})
        msgs = [{"role": "user", "content": content}]
        enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                       return_dict=True, return_tensors="pt").to(model.device)
        ids = enc["input_ids"][0].tolist()
        runs = image_token_runs(ids, img_tok)
        assert len(runs) == len(page_paths), f"runs {len(runs)} != pages {len(page_paths)}"
        n_ctx = len(ids)
        # single-forward prefill (coarse res keeps n_ctx small); fall back handled by memory if needed
        out1 = model(**enc, use_cache=True, output_attentions=False)
        past = out1.past_key_values
        q_ids = proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
        q = torch.tensor([q_ids], device=model.device)
        out2 = model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=True)
        attn = out2.attentions
        acc = torch.zeros(n_ctx, dtype=torch.float32, device=model.device)
        nh = 0
        layers = heads_by_layer.items() if heads_by_layer else [(L, list(range(attn[L].shape[1]))) for L in range(len(attn))]
        for layer, heads in layers:
            a = attn[layer]
            for head in heads:
                acc += a[0, head, :, :n_ctx].float().mean(dim=0)
                nh += 1
        tok_scores = (acc / max(nh, 1)).tolist()
        return per_page_scores(tok_scores, runs, "mean")

    return score_pages


def feasibility(n: int, heads_path: Optional[str]):
    """C1 cheap-kill: qattn gold-recall@b on longdocurl (+ wrong-q control). Scorer only, no read."""
    import random
    pin = json.load(open(PIN))
    items = [it for it in pin["items"] if it["dataset"] == "longdocurl"]
    if n:
        items = items[:n]
    import torch
    score_pages = load_scorer(heads_path)
    rows = []
    for it in items:
        pages = it["context_spec"]["page_images"]
        gold = it["gold"]["gold_page_indices"]
        b = max(1, len(gold))
        try:
            ps = score_pages(pages, it["question"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  {it['uid'][:34]:34s} pages={len(pages):3d} SKIPPED (OOM)", flush=True)
            continue
        sel = topb_pages(ps, b)
        rec = gold_recall_at_b(sel, gold)
        # wrong-q control: shuffled question tokens
        toks = it["question"].split(); random.Random(0).shuffle(toks)
        ps_wq = score_pages(pages, " ".join(toks))
        rec_wq = gold_recall_at_b(topb_pages(ps_wq, b), gold)
        # gold rank (position of best gold page in the full ranking)
        order = sorted(range(len(ps)), key=lambda i: (-ps[i], i))
        gold_rank = min((order.index(g) for g in gold), default=-1)
        rows.append({"uid": it["uid"], "n_pages": len(pages), "b": b, "gold": gold,
                     "recall": rec, "recall_wrongq": rec_wq, "gold_rank": gold_rank})
        print(f"  {it['uid'][:34]:34s} pages={len(pages):3d} b={b} gold_rank={gold_rank:3d} "
              f"recall={rec:.0f} wrongq={rec_wq:.0f}", flush=True)
    import statistics as st
    R = st.mean(r["recall"] for r in rows); Rw = st.mean(r["recall_wrongq"] for r in rows)
    out = {"n": len(rows), "qattn_gold_recall": R, "wrongq_gold_recall": Rw,
           "clip_baseline_recall": "0.10-0.20 (KG1)", "rows": rows}
    json.dump(out, open("research/c1_feasibility.json", "w"), indent=2)
    print(f"\n=== C1 FEASIBILITY: qattn gold-recall@b = {R:.2f} | wrong-q = {Rw:.2f} | CLIP(KG1) = 0.10-0.20")
    print("[written] research/c1_feasibility.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--feasibility", action="store_true")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--heads", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.feasibility:
        feasibility(args.n, args.heads); return
    ap.error("pass --selftest | --feasibility")


if __name__ == "__main__":
    main()
