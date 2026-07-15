#!/usr/bin/env python
"""paq_retrieval_arms — the DECISIVE deployable query-conditioned RETRIEVAL baseline for PAQ (AAAI #1 threat).

INCREMENTAL merge (reuses the 903 confirmatory rows; adds ONLY the 3 retrieval arms — no re-run of paq/family):
  retrieval_fresh [RESELECT] : ColQwen2 (SOTA visual-doc retriever, late-interaction MaxSim) re-ranks the doc's
                               pages PER QUERY, keep top-b, reread full-res + answer.
  retrieval_stale [STALE]    : ColQwen2 ranking COMMITTED ONCE from a min-max-normalized mean over the first
                               M=min(3,k) queries (the retrieval analogue of paq_stale), reused for all k.
  clip_fresh      [RESELECT] : CLIP text->page-image re-rank per query (cheaper secondary retriever).
These are DEPLOYABLE non-oracle comparators (unlike gold_frequency_static). PAQ vs each is reported (not gated)
by paq.score_and_route (paq.RETRIEVAL_ARMS). If PAQ does not clearly beat retrieval_fresh, the paper REFRAMES
as a multi-query-regime study, not a superior router (per the review).

Two phases, memory-safe (retrievers freed before the reader — the c1_colpali_arm pattern):
  A. ColQwen2 + CLIP page scores per (doc,query) [+ ColQwen2 stale aggregate per doc]. Pages embedded once/doc.
  B. SDPA reader (kg1): per existing row, per budget, top-b by each retrieval score -> reread -> docqa score;
     ADD the arm to the row; MIGRATE best_static -> gold_frequency_static (v4 key). Rewrite results; rescore.

Usage: `--selftest` (CPU) | `--score-only` (Phase A -> JSON) | `--run [--budgets 0.05]` (A+B+merge+rescore).
       Reads the pin the results were produced from (research/paq_confirm_pin.json). GPU; orchestrator runs it.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import paq as P
import qselect_kv as Q
import mmlb_scoring

COLQWEN_ID = "vidore/colqwen2-v1.0"
PIN = P.CONFIRM_PIN
RESULTS = P.OUT
SCORES_OUT = "research/paq_retrieval_scores.json"


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── PURE (CPU-selftestable) ──
def retrieval_stale_scores(perq_scores: List[List[float]], m: int = P.STALE_M) -> List[float]:
    """Retrieval-STALE: min-max-normalize each of the first m=min(m,k) queries' page-score vectors, then mean —
    the SAME commit-once aggregate policy as paq_stale/snapkv_stale, applied to the ColQwen2 ranking."""
    take = [P.minmax(s) for s in perq_scores[:max(1, min(m, len(perq_scores)))]]
    n = len(take[0])
    return [sum(s[i] for s in take) / len(take) for i in range(n)]


def migrate_key(row: Dict) -> Dict:
    """v4 relabel: best_static -> gold_frequency_static inside a results row's acc / gold_recall (idempotent)."""
    for b, br in row.get("by_b", {}).items():
        for sub in ("acc", "realized_tokens", "gold_recall"):
            d = br.get(sub) or {}
            if "best_static" in d and "gold_frequency_static" not in d:
                d["gold_frequency_static"] = d.pop("best_static")
    return row


def add_arm(row: Dict, b: str, arm: str, score: float) -> None:
    row["by_b"][b]["acc"][arm] = score


def selftest():
    # stale aggregate: normalize before averaging so no query dominates
    assert retrieval_stale_scores([[10.0, 0.0, 0.0], [0.0, 1.0, 0.0]], m=3) == [0.5, 0.5, 0.0]
    assert retrieval_stale_scores([[9.0, 1.0, 0.0]]) == P.minmax([9.0, 1.0, 0.0])
    # migrate is idempotent + renames in every sub-dict
    row = {"by_b": {"0.05": {"acc": {"paq": 1, "best_static": 0}, "gold_recall": {"best_static": 0.5}}}}
    migrate_key(row); migrate_key(row)
    assert row["by_b"]["0.05"]["acc"]["gold_frequency_static"] == 0 and "best_static" not in row["by_b"]["0.05"]["acc"]
    assert row["by_b"]["0.05"]["gold_recall"]["gold_frequency_static"] == 0.5
    # selection reuses paq.select_budget (top-b by retrieval score at matched page budget)
    assert Q.select_budget([0.1, 0.9, 0.5, 0.2], [1, 1, 1, 1], 0.5) == [1, 2]
    print("paq_retrieval_arms selftest: OK (stale aggregate, key migration, matched-budget selection)")


# ── GPU Phase A: ColQwen2 + CLIP page scores ──
def phase_a(pin, budgets):
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from PIL import Image
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    cq = ColQwen2.from_pretrained(COLQWEN_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    cqp = ColQwen2Processor.from_pretrained(COLQWEN_ID)
    clip = K.load_retrievers()["docqa"]                    # CLIP text->page-image scorer (per item)

    perq: Dict[str, Dict[str, List[float]]] = {}           # "cell|doc|qi" -> {retrieval_fresh, clip_fresh}
    stale: Dict[str, List[float]] = {}                     # "cell|doc" -> retrieval_stale

    @torch.no_grad()
    def colqwen_page_embeds(page_paths):
        imgs = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in page_paths]
        embs = []
        for i in range(0, len(imgs), 8):
            bi = cqp.process_images(imgs[i:i + 8]).to(cq.device)
            embs.extend(list(cq(**bi).float().cpu()))
        return embs

    @torch.no_grad()
    def colqwen_query(question, page_embs):
        bq = cqp.process_queries([question]).to(cq.device)
        qe = cq(**bq).float().cpu()
        return cqp.score_multi_vector(qe, page_embs)[0].tolist()

    for d in pin["docs"]:
        pages = d["page_images"]; cell = d["cell"]; dn = d["doc_name"]
        try:
            pe = colqwen_page_embeds(pages)                # embed the doc's pages ONCE
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [A] {cell}/{dn[:24]} colqwen-OOM skip", flush=True); continue
        cq_perq = []
        for qi, q in enumerate(d["queries"]):
            cqs = colqwen_query(q["question"], pe)
            item = {"task": "docqa", "question": q["question"],
                    "context_spec": {"page_images": pages, "n_pages": len(pages)}}
            cls = clip(item)                                # CLIP page scores for this query
            perq[f"{cell}|{dn}|{qi}"] = {"retrieval_fresh": cqs, "clip_fresh": cls}
            cq_perq.append(cqs)
        stale[f"{cell}|{dn}"] = retrieval_stale_scores(cq_perq)   # commit-once (first M) ColQwen2 aggregate
        print(f"  [A] {cell}/{dn[:22]:22s} pages={len(pages)} q={len(d['queries'])} scored", flush=True)
    del cq; torch.cuda.empty_cache()
    out = {"perq": perq, "stale": stale, "budgets": budgets}
    json.dump(out, open(SCORES_OUT, "w"))
    print(f"[A] wrote {SCORES_OUT} ({len(perq)} query-scores, {len(stale)} doc-stale)", flush=True)
    return out


# ── GPU Phase B: read retrieval-selected pages, merge into results, rescore ──
def phase_b(pin, scores, budgets):
    import torch
    reader, _ = K.load_reader()
    docmeta = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}
    rows = [migrate_key(json.loads(l)) for l in open(RESULTS)]
    perq, stale = scores["perq"], scores["stale"]

    def read(item, keep):
        txt, imgs, q, sysp = K.render_context(item, keep or [0])
        return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)

    for r in rows:
        if r["cell"] == "counting":
            continue
        d = docmeta.get((r["cell"], r["doc_name"]))
        key = f"{r['cell']}|{r['doc_name']}|{r['qi']}"
        if d is None or key not in perq:
            continue
        pages = d["page_images"]; n = len(pages); ptoks = [1] * n
        qq = d["queries"][r["qi"]]
        item = {"task": "docqa", "orig_id": r["doc_name"], "doc_name": r["doc_name"],
                "question": qq["question"], "answer": qq["answer"], "answer_format": qq["answer_format"],
                "gold": {"gold_page_indices": qq["gold_page_indices"]},
                "context_spec": {"page_images": pages, "n_pages": n}, "target_tokens": d["target_tokens"]}
        arm_scores = {"retrieval_fresh": perq[key]["retrieval_fresh"], "clip_fresh": perq[key]["clip_fresh"],
                      "retrieval_stale": stale.get(f"{r['cell']}|{r['doc_name']}")}
        for b in budgets:
            bs = f"{b}"
            if bs not in r["by_b"]:
                continue
            for arm, sc in arm_scores.items():
                if sc is None or r["by_b"][bs]["acc"].get(arm) is not None:
                    continue
                keep = Q.select_budget(sc, ptoks, b)
                try:
                    add_arm(r, bs, arm, read(item, keep))
                    r["by_b"][bs].setdefault("gold_recall", {})[arm] = Q.needle_cov(keep, qq["gold_page_indices"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); add_arm(r, bs, arm, None)
        g = r["by_b"].get(f"{P.GATE_R}", {}).get("acc", {})
        print(f"  [B] {r['cell'][:4]}/{r['doc_name'][:16]:16s} q{r['qi']} paq={g.get('paq')} "
              f"rf={g.get('retrieval_fresh')} rs={g.get('retrieval_stale')} clip={g.get('clip_fresh')}", flush=True)
    with open(RESULTS, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    del reader; torch.cuda.empty_cache()
    print(f"[B] merged retrieval arms into {RESULTS}; rescoring ...", flush=True)
    P.score_and_route(pin_path=PIN)


def execute(score_only, budgets):
    made = False
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"paq_retrieval {os.getpid()} {time.time()}\n"); made = True
    else:
        print("[warn] .haste_gpu.lock present — another GPU job? proceeding (single-owner assumed).")
    try:
        pin = json.load(open(PIN))
        print(f"[paq_retrieval] pin={PIN} budgets={budgets} | PHASE A (ColQwen2 + CLIP) ...", flush=True)
        scores = phase_a(pin, budgets)
        if score_only:
            return
        print("[paq_retrieval] PHASE B (read retrieval-selected pages + merge + rescore) ...", flush=True)
        phase_b(pin, scores, budgets)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--score-only", action="store_true", dest="score_only")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--budgets", default=",".join(str(b) for b in P.BUDGETS),
                    help="comma-separated page budgets to add retrieval arms at (default 2.5/5/10%%; "
                         "pass 0.05 for the decisive b=5%% fast pass)")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score_only or args.run:
        budgets = [float(x) for x in args.budgets.split(",")]
        execute(args.score_only, budgets); return
    ap.error("pass --selftest | --score-only | --run [--budgets ...]")


if __name__ == "__main__":
    main()
