#!/usr/bin/env python
"""c1_colpali_arm — add the ColPali (ColQwen2) strong-retriever arm to the C1 read-eval, then re-score.

Mandate-critical: a doc-QA selection METHOD must beat a STRONG page retriever, not just CLIP. ColPali/ColQwen2
is the SOTA visual-document retriever (late-interaction MaxSim over page-patch embeddings). This adds a
`colpali` arm at MATCHED budget b to the frozen read-eval and folds it into the truncation-defense panel.

TWO PHASES (memory-safe — never co-resident with the reader):
  A. ColQwen2 SCORER → per item: MaxSim(query-tokens x page-patch embeds) → per-page scores → JSON.
     Also records colpali gold-recall@b (vs qattn's, for the diagnostic). Free the retriever.
  B. Reuse the SDPA reader (kg1_screen) → per item, select top-b colpali pages → read FULL-res → score →
     MERGE a `colpali` key into research/c1_read_eval_results.jsonl (in place).

Then c1_read_eval.score_and_route re-runs with colpali now in the panel's max(...).

Usage: `--selftest` | `--score-only` (Phase A only) | `--run` (A+B+merge+rescore).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C
import c1_read_eval as RE
import mmlb_scoring

MODEL_ID = "vidore/colqwen2-v1.0"
SCORES_OUT = "research/c1_colpali_scores.json"
RESULTS = RE.OUT  # research/c1_read_eval_results.jsonl


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── PURE (CPU-selftestable): merge + selection ──
def merge_colpali(rows: List[Dict], scores: Dict[str, List[float]], reads: Dict[str, float]) -> List[Dict]:
    """Add a `colpali` arm score to each row from precomputed reads (uid->acc). Pure; no GPU."""
    for r in rows:
        if r["uid"] in reads:
            r["arms"]["colpali"] = reads[r["uid"]]
            r["gold_recall_colpali"] = scores.get("_recall", {}).get(r["uid"])
    return rows


def selftest():
    rows = [{"uid": "a", "arms": {"c1_qattn": 1.0, "full": 1.0}},
            {"uid": "b", "arms": {"c1_qattn": 0.0, "full": 0.0}}]
    sc = {"_recall": {"a": 1.0, "b": 0.0}}
    merged = merge_colpali(rows, sc, {"a": 1.0, "b": 0.0})
    assert merged[0]["arms"]["colpali"] == 1.0 and merged[1]["arms"]["colpali"] == 0.0
    assert merged[0]["gold_recall_colpali"] == 1.0
    # endpoint now gates on colpali
    import collections
    pa = collections.defaultdict(list)
    for r in merged:
        for k, v in r["arms"].items():
            pa[k].append(v)
    ep = RE.primary_endpoint(dict(pa))
    assert "colpali" in ep["panel_accs"], ep
    print("c1_colpali_arm selftest: OK (merge, gold-recall attach, colpali in panel)")


# ── Phase A: ColQwen2 scorer ──
def phase_a_colpali_scores(items):
    _ipv4()
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from PIL import Image
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    model = ColQwen2.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    proc = ColQwen2Processor.from_pretrained(MODEL_ID)

    scores: Dict[str, List[float]] = {}
    recall: Dict[str, float] = {}

    @torch.no_grad()
    def score_item(pages, question):
        imgs = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in pages]
        # embed pages in batches (patch multivectors)
        page_embs = []
        BS = 8
        for i in range(0, len(imgs), BS):
            bi = proc.process_images(imgs[i:i + BS]).to(model.device)
            page_embs.extend(list(model(**bi).float().cpu()))
        bq = proc.process_queries([question]).to(model.device)
        qe = model(**bq).float().cpu()  # (1, qtok, d)
        s = proc.score_multi_vector(qe, page_embs)  # (1, n)
        return s[0].tolist()

    for i, it in enumerate(items):
        pages = it["context_spec"]["page_images"]
        gold = it["gold"]["gold_page_indices"]
        b = max(1, len(gold))
        try:
            ps = score_item(pages, it["question"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [colpali-A] {it['uid'][:34]:34s} SKIPPED (OOM)", flush=True); continue
        scores[it["uid"]] = ps
        sel = K.select_topb(ps, b)
        recall[it["uid"]] = C.gold_recall_at_b(sel, gold)
        print(f"  [colpali-A] {it['uid'][:34]:34s} b={b} recall={recall[it['uid']]:.0f}", flush=True)
    scores["_recall"] = recall
    json.dump(scores, open(SCORES_OUT, "w"))
    del model
    torch.cuda.empty_cache()
    R = sum(recall.values()) / max(1, len(recall))
    print(f"[colpali-A] gold-recall@b = {R:.3f} over {len(recall)} items -> {SCORES_OUT}", flush=True)
    return scores


# ── Phase B: read colpali-selected pages, merge ──
def phase_b_read_merge(items, scores):
    import torch
    reader, _ = K.load_reader()
    reads: Dict[str, float] = {}
    item_by_uid = {it["uid"]: it for it in items}
    for uid, it in item_by_uid.items():
        if uid not in scores or uid == "_recall":
            continue
        pages = it["context_spec"]["page_images"]
        gold = it["gold"]["gold_page_indices"]
        b = max(1, len(gold))
        keep = K.select_topb(scores[uid], b)
        txt, imgs, q, sysp = K.render_context(it, keep)
        o = reader(txt, imgs, q, sysp, it["target_tokens"])
        acc = mmlb_scoring.score_item("docqa", o["output"], it)
        reads[uid] = acc
        print(f"  [colpali-B] {uid[:30]:30s} colpali={acc:.2f}", flush=True)
    del reader
    torch.cuda.empty_cache()
    return reads


def execute(score_only=False):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"c1_colpali {os.getpid()} {time.time()}\n"); made = True
    else:
        made = False
    try:
        items = RE.longdocurl_items()
        print(f"[colpali] {len(items)} items | PHASE A (ColQwen2 MaxSim) ...", flush=True)
        scores = phase_a_colpali_scores(items)
        if score_only:
            return
        print("[colpali] PHASE B (read colpali-selected) ...", flush=True)
        reads = phase_b_read_merge(items, scores)
        # merge into results + rescore
        rows = [json.loads(l) for l in open(RESULTS)]
        rows = merge_colpali(rows, scores, reads)
        with open(RESULTS, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[colpali] merged colpali into {RESULTS}; re-scoring ...", flush=True)
        RE.score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score_only or args.run:
        execute(score_only=args.score_only); return
    ap.error("pass --selftest | --score-only | --run")


if __name__ == "__main__":
    main()
