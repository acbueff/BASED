#!/usr/bin/env python
"""Re-score ColQwen2 page retrieval on mmlongdoc with the FIXED loader (custom_text_proj LoRA applied),
and compare gold-page recall@5% + selection overlap vs the cached BROKEN scores. Cheap Phase-A signal
(scoring only, NO read) to gauge how much the loader defect changed retrieval before a full read re-score.
Writes a NEW file (does NOT touch the cached paq_retrieval_scores.json)."""
import os, sys, json, argparse, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colqwen_loader_fix import load_colqwen_fixed          # forces IPv4 + online + XET off on import
import kg1_screen as K
import paq as P
import qselect_kv as Q
from PIL import Image
import torch

OUT = "research/paq_colqwen_fixed_scores.json"
BROKEN = "research/paq_retrieval_scores.json"
BUDGET = 0.05


def main(limit=None):
    pin = json.load(open(P.CONFIRM_PIN))
    docs = [d for d in pin["docs"] if d["cell"] == "mmlongdoc"]
    if limit:
        docs = docs[:limit]
    cq, cqp = load_colqwen_fixed()

    @torch.no_grad()
    def embeds(page_paths):
        imgs = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in page_paths]
        out = []
        for i in range(0, len(imgs), 8):
            bi = cqp.process_images(imgs[i:i + 8]).to(cq.device)
            out.extend(list(cq(**bi).float().cpu()))
        return out

    @torch.no_grad()
    def qscore(question, pe):
        bq = cqp.process_queries([question]).to(cq.device)
        qe = cq(**bq).float().cpu()
        return cqp.score_multi_vector(qe, pe)[0].tolist()

    perq = {}
    for di, d in enumerate(docs):
        pages, dn = d["page_images"], d["doc_name"]
        try:
            pe = embeds(pages)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  colqwen-OOM skip {dn}", flush=True); continue
        for qi, q in enumerate(d["queries"]):
            perq[f"mmlongdoc|{dn}|{qi}"] = {"retrieval_fresh": qscore(q["question"], pe),
                                            "gold": q["gold_page_indices"], "n_pages": len(pages)}
        print(f"  [{di+1}/{len(docs)}] {dn[:22]:22s} pages={len(pages)} q={len(d['queries'])} scored", flush=True)
    json.dump({"perq": perq}, open(OUT, "w"))
    print(f"[wrote] {OUT} ({len(perq)} query-scores)", flush=True)

    # CPU compare vs cached BROKEN scores
    broken = json.load(open(BROKEN))["perq"]
    fr, br, ov = [], [], []
    for k, v in perq.items():
        n = v["n_pages"]; keep_f = Q.select_budget(v["retrieval_fresh"], [1] * n, BUDGET)
        fr.append(Q.needle_cov(keep_f, v["gold"]))
        if k in broken:
            keep_b = Q.select_budget(broken[k]["retrieval_fresh"], [1] * n, BUDGET)
            br.append(Q.needle_cov(keep_b, v["gold"]))
            ov.append(len(set(keep_f) & set(keep_b)) / max(1, len(set(keep_f) | set(keep_b))))
    print("=" * 80)
    print(f"n={len(fr)} paired={len(br)}")
    print(f"  FIXED  gold-recall@5% = {st.mean(fr):.4f}")
    print(f"  BROKEN gold-recall@5% = {st.mean(br):.4f}   (cached comparator behind the headline)")
    print(f"  delta (fixed - broken) = {st.mean(fr) - st.mean(br):+.4f}")
    print(f"  mean top-5% Jaccard(fixed, broken) = {st.mean(ov):.4f}  (1.0 = identical selection)")
    print(f"  fraction of queries with DIFFERENT top-5% selection = {sum(1 for x in ov if x < 0.999)/len(ov):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    main(limit=a.limit or None)
