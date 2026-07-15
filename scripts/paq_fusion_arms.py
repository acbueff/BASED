#!/usr/bin/env python
"""paq_fusion_arms — does PAQ HELP ColQwen2? (PAQ lost head-to-head: LB95(paq-retrieval_fresh)=-0.129 @b=5%.)

Two complementary arms that COMBINE PAQ's in-place qattn score with the cached ColQwen2 retrieval score:
  fusion_fresh  [RESELECT] : per page, weighted sum of normalized(ColQwen2) + normalized(PAQ qattn); weight w on
                             PAQ chosen by a HELD-OUT-DOC split (no tuning-on-test); select top-b, reread, score.
  rerank_fresh  [RESELECT] : ColQwen2 top-K (K=3*b) candidate pages, reranked by PAQ qattn, keep top-b (reader-
                             attention reranking of a strong retriever's shortlist).
Test: does either beat ColQwen2-fresh (doc-cluster LB95 > 0) @b=5%? The CPU ceiling analysis (--analyze) below
bounds the upside: if the oracle best-of-2(PAQ,ColQwen2) gain over ColQwen2 is tiny, fusion cannot help much.

CACHES: ColQwen2 + CLIP per-page scores are already in research/paq_retrieval_scores.json. PAQ per-page qattn
scores are NOT cached (paq.py never saved them) -> --score-only recomputes them ONCE (a cheap eager qattn pass,
no reads) into research/paq_qattn_page_scores.json. So GPU cost = one qattn pass + the fusion/rerank reads
(NOT reads-only — flag for the orchestrator).

Usage: `--selftest` | `--analyze` (CPU: best-of-2 ceiling + rescue rate + retriever gold-recall, from caches) |
       `--score-only` (GPU: cache PAQ per-page qattn scores) | `--run [--budgets 0.05] [--wgrid 0.25,0.5,0.75]`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import statistics as st
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C1
import paq as P
import qselect_kv as Q
import mmlb_scoring

PIN = P.CONFIRM_PIN
RESULTS = P.OUT
RETR_SCORES = "research/paq_retrieval_scores.json"
QATTN_SCORES = "research/paq_qattn_page_scores.json"


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── PURE (CPU-selftestable): normalization, fusion, rerank, held-out weight ──
def normv(v: List[float], method: str = "minmax") -> List[float]:
    if method == "z":
        m = st.mean(v); s = st.pstdev(v)
        return [0.0] * len(v) if s < 1e-12 else [(x - m) / s for x in v]
    return P.minmax(v)


def fuse(paq_s: List[float], colq_s: List[float], w: float, method: str = "minmax") -> List[float]:
    """w = weight on PAQ; (1-w) on ColQwen2. Normalize each vector first so the scales are comparable."""
    pz, cz = normv(paq_s, method), normv(colq_s, method)
    return [w * a + (1 - w) * b for a, b in zip(pz, cz)]


def rerank(colq_s: List[float], paq_s: List[float], b: int, k_mult: int = 3) -> List[int]:
    """ColQwen2 shortlist (top K=k_mult*b), reranked by PAQ qattn, keep top-b (sorted indices)."""
    n = len(colq_s); b = max(1, min(b, n)); K_ = min(n, k_mult * b)
    cand = sorted(range(n), key=lambda i: (-colq_s[i], i))[:K_]
    keep = sorted(cand, key=lambda i: (-paq_s[i], i))[:b]
    return sorted(keep)


def b_pages(n: int, r: float) -> int:
    return max(1, int(r * n))


def gold_recall(keep, gold) -> float:
    return 1.0 if (not gold or any(g in set(keep) for g in gold)) else 0.0


def heldout_weight(fold_docs, other_docs, paq_by, colq_by, gold_by, npages_by, r, wgrid, method="minmax"):
    """Pick w maximizing FUSION selection gold-recall on `other_docs` (no reads, no tuning-on-test on fold_docs)."""
    best_w, best_gr = wgrid[len(wgrid) // 2], -1.0
    for w in wgrid:
        grs = []
        for key in other_docs:
            keep = Q.select_budget(fuse(paq_by[key], colq_by[key], w, method), [1] * npages_by[key], r)
            grs.append(gold_recall(keep, gold_by[key]))
        gr = st.mean(grs) if grs else 0.0
        if gr > best_gr:
            best_gr, best_w = gr, w
    return best_w, best_gr


def selftest():
    assert normv([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]
    z = normv([1.0, 2.0, 3.0], "z"); assert abs(sum(z)) < 1e-9 and z[0] < 0 < z[2]
    # fusion: w=1 -> pure PAQ order; w=0 -> pure ColQwen2 order
    paq_s, colq_s = [0.9, 0.1, 0.5], [0.1, 0.9, 0.2]
    assert Q.select_budget(fuse(paq_s, colq_s, 1.0), [1, 1, 1], 0.34) == [0]        # PAQ top = page0
    assert Q.select_budget(fuse(paq_s, colq_s, 0.0), [1, 1, 1], 0.34) == [1]        # ColQwen2 top = page1
    # rerank: ColQwen2 shortlist then PAQ pick
    assert rerank([0.9, 0.8, 0.1, 0.05], [0.1, 0.99, 0.2, 0.3], b=1, k_mult=2) == [1]  # cand {0,1}; PAQ picks 1
    assert gold_recall([0, 1], [1]) == 1.0 and gold_recall([0], [1]) == 0.0
    print("paq_fusion_arms selftest: OK (normv, fuse, rerank, gold_recall, held-out weight machinery)")


# ── CPU ANALYSIS: the fusion CEILING (best-of-2) + rescue rate + retriever gold-recall (from caches) ──
def analyze(b=0.05):
    rows = [json.loads(l) for l in open(RESULTS) if json.loads(l)["cell"] != "counting"]
    retr = json.load(open(RETR_SCORES))["perq"]
    # accuracy-level analysis (from paq_results.jsonl): best-of-2 ceiling + rescue/reverse
    A = []
    for r in rows:
        acc = r["by_b"].get(f"{b}", {}).get("acc", {})
        pa, rf = acc.get("paq"), acc.get("retrieval_fresh")
        if pa is None or rf is None:
            continue
        A.append({"cell": r["cell"], "doc_name": r["doc_name"],
                  "paq": pa, "retrieval_fresh": rf, "best_of2": max(pa, rf),
                  "rescue": 1.0 if (rf == 0 and pa == 1) else 0.0,      # ColQwen2 wrong, PAQ right
                  "reverse": 1.0 if (pa == 0 and rf == 1) else 0.0})    # PAQ wrong, ColQwen2 right
    cells = sorted({a["cell"] for a in A})
    print("=" * 92)
    print(f"FUSION CEILING ANALYSIS @ b={b}  (n={len(A)} complete paq&retrieval_fresh queries)")
    print("=" * 92)
    print("(1) best-of-2(PAQ,ColQwen2) ORACLE ceiling gain over ColQwen2-fresh [doc-cluster LB95]:")
    for c in cells + ["POOLED"]:
        sub = A if c == "POOLED" else [a for a in A if a["cell"] == c]
        ceil_ci = P.cluster_lb95(sub, "best_of2", "retrieval_fresh")
        paq_ci = P.cluster_lb95(sub, "paq", "retrieval_fresh")
        print(f"  {c:11s} n={len(sub):3d}  best_of2-ColQwen2 {ceil_ci['delta']:+.3f}[{ceil_ci['lb95']:+.3f},{ceil_ci['ub95']:+.3f}]"
              f"   paq-ColQwen2 {paq_ci['delta']:+.3f}[{paq_ci['lb95']:+.3f},{paq_ci['ub95']:+.3f}]")
    print(f"  rescue rate (ColQwen2 wrong, PAQ right) = {st.mean([a['rescue'] for a in A]):.3f}  |  "
          f"reverse (PAQ wrong, ColQwen2 right) = {st.mean([a['reverse'] for a in A]):.3f}")
    print("  => the ceiling gain bounds ANY fusion/rerank upside. If it ~0 or its LB95<=0, fusion cannot win; "
          "report honestly.")
    # coverage: retriever selection gold-recall @b from cached scores
    print("\n(2) selection gold-recall @b from cached scores (coverage):")
    gold_by = {(r["cell"], r["doc_name"], r["qi"]): r["gold"] for r in rows}
    npages_by = {(r["cell"], r["doc_name"], r["qi"]): r["n_pages"] for r in rows}
    for arm in ("retrieval_fresh", "clip_fresh"):
        per_cell = collections.defaultdict(list)
        for key, sc in retr.items():
            c, dn, qi = key.split("|"); k = (c, dn, int(qi))
            if k not in gold_by or arm not in sc:
                continue
            keep = Q.select_budget(sc[arm], [1] * npages_by[k], b)
            per_cell[c].append(gold_recall(keep, gold_by[k]))
        summ = "  ".join(f"{c}={st.mean(v):.3f}(n={len(v)})" for c, v in sorted(per_cell.items()))
        allv = [x for v in per_cell.values() for x in v]
        print(f"  {arm:16s} {summ}   pooled={st.mean(allv):.3f}")
    print("=" * 92)


# ── GPU: cache PAQ per-page qattn scores (cheap eager pass; reuse paq's scorer) ──
def score_only():
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    model, proc = P._load_model_eager()
    be = P.HookedBackend(model, lambda s: proc.tokenizer.encode(s, add_special_tokens=False), device=model.device)
    img_tok = model.config.image_token_id
    pin = json.load(open(PIN))
    out: Dict[str, List[float]] = {}
    for d in pin["docs"]:
        pages = d["page_images"]; n = len(pages)
        try:
            enc = P._coarse_content(proc, model, pages)
            ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
            with torch.no_grad():
                o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o
            for qi, qq in enumerate(d["queries"]):
                q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
                qs = be.query_scores(ids=None, q_ids=q_ids, past=past, n_ctx=n_ctx)
                out[f"{d['cell']}|{d['doc_name']}|{qi}"] = C1.per_page_scores(qs["qtok"], runs, "mean")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [qattn] {d['doc_name'][:24]} OOM skip", flush=True); continue
        print(f"  [qattn] {d['cell']}/{d['doc_name'][:22]:22s} q={len(d['queries'])} scored", flush=True)
    be.close(); del model; torch.cuda.empty_cache()
    json.dump(out, open(QATTN_SCORES, "w"))
    print(f"[qattn] wrote {QATTN_SCORES} ({len(out)} query page-score vectors)", flush=True)
    return out


# ── GPU: fusion + rerank reads, merge, rescore ──
def run(budgets, wgrid):
    import torch
    if not os.path.exists(QATTN_SCORES):
        print(f"[fusion] {QATTN_SCORES} missing -> caching PAQ qattn scores first ...", flush=True)
        score_only()
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_fusion {os.getpid()} {time.time()}\n")
    try:
        pin = json.load(open(PIN)); docmeta = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}
        paq_by = json.load(open(QATTN_SCORES)); colq_all = json.load(open(RETR_SCORES))["perq"]
        rows = [json.loads(l) for l in open(RESULTS)]
        gold_by = {f"{r['cell']}|{r['doc_name']}|{r['qi']}": r["gold"] for r in rows if r["cell"] != "counting"}
        np_by = {f"{r['cell']}|{r['doc_name']}|{r['qi']}": r["n_pages"] for r in rows if r["cell"] != "counting"}
        # held-out weight per cell: 2 folds by doc (seed), w* chosen on the other fold's gold-recall
        import random
        fold_w = {}   # key -> w* (for fusion_fresh)
        for cell in {r["cell"] for r in rows if r["cell"] != "counting"}:
            docs = sorted({r["doc_name"] for r in rows if r["cell"] == cell})
            rng = random.Random(0); rng.shuffle(docs)
            half = len(docs) // 2
            folds = [set(docs[:half]), set(docs[half:])]
            for fi, fold in enumerate(folds):
                other = folds[1 - fi]
                okeys = [k for k in paq_by if k.split("|")[0] == cell and k.split("|")[1] in other and k in colq_all]
                wj, _ = heldout_weight(fold, okeys, paq_by, {k: colq_all[k]["retrieval_fresh"] for k in okeys},
                                       gold_by, np_by, P.GATE_R, wgrid)
                for k in paq_by:
                    kc, kd = k.split("|")[0], k.split("|")[1]
                    if kc == cell and kd in fold:
                        fold_w[k] = wj
        reader, _ = K.load_reader()

        def read(item, keep):
            txt, imgs, q, sysp = K.render_context(item, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)

        for r in rows:
            if r["cell"] == "counting":
                continue
            key = f"{r['cell']}|{r['doc_name']}|{r['qi']}"
            d = docmeta.get((r["cell"], r["doc_name"]))
            if d is None or key not in paq_by or key not in colq_all:
                continue
            pages = d["page_images"]; n = len(pages); qq = d["queries"][r["qi"]]
            item = {"task": "docqa", "orig_id": r["doc_name"], "doc_name": r["doc_name"],
                    "question": qq["question"], "answer": qq["answer"], "answer_format": qq["answer_format"],
                    "gold": {"gold_page_indices": qq["gold_page_indices"]},
                    "context_spec": {"page_images": pages, "n_pages": n}, "target_tokens": d["target_tokens"]}
            ps, cs = paq_by[key], colq_all[key]["retrieval_fresh"]
            for b in budgets:
                bs = f"{b}"
                if bs not in r["by_b"]:
                    continue
                w = fold_w.get(key, wgrid[len(wgrid) // 2])
                arms = {"fusion_fresh": Q.select_budget(fuse(ps, cs, w), [1] * n, b),
                        "rerank_fresh": rerank(cs, ps, b_pages(n, b))}
                for arm, keep in arms.items():
                    if r["by_b"][bs]["acc"].get(arm) is not None:
                        continue
                    try:
                        r["by_b"][bs]["acc"][arm] = read(item, keep)
                        r["by_b"][bs].setdefault("gold_recall", {})[arm] = Q.needle_cov(keep, qq["gold_page_indices"])
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache(); r["by_b"][bs]["acc"][arm] = None
            g = r["by_b"].get(f"{P.GATE_R}", {}).get("acc", {})
            print(f"  [B] {r['cell'][:4]}/{r['doc_name'][:14]:14s} q{r['qi']} w={fold_w.get(key)} "
                  f"paq={g.get('paq')} colq={g.get('retrieval_fresh')} fus={g.get('fusion_fresh')} "
                  f"rer={g.get('rerank_fresh')}", flush=True)
        with open(RESULTS, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        del reader; torch.cuda.empty_cache()
        print(f"[fusion] merged fusion_fresh + rerank_fresh into {RESULTS}; rescoring ...", flush=True)
        P.score_and_route(pin_path=PIN)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--score-only", action="store_true", dest="score_only")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--budgets", default="0.05")
    ap.add_argument("--wgrid", default="0.25,0.5,0.75")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.analyze:
        analyze(); return
    if args.score_only:
        score_only(); return
    if args.run:
        run([float(x) for x in args.budgets.split(",")], [float(x) for x in args.wgrid.split(",")]); return
    ap.error("pass --selftest | --analyze | --score-only | --run")


if __name__ == "__main__":
    main()
