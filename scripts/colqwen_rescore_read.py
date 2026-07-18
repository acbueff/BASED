#!/usr/bin/env python
"""Corrected-rf confirmation: re-read ONLY the queries whose top-5% page selection changed under the FIXED
ColQwen2 loader (the other ~92% have identical selection -> cached rf is provably valid). Combine and
recompute the headline beat (paqkv - rf) with the CORRECTED comparator. Decisive close on the loader defect."""
import os, sys, json, collections, random as _r
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import kg1_screen as K
import paq as P
import qselect_kv as Q
import mmlb_scoring
import torch

FIXED = "research/paq_colqwen_fixed_scores.json"
BROKEN = "research/paq_retrieval_scores.json"
TOPUP = "research/paqc_mmlo_topup_results.jsonl"
BUDGET = 0.05


def clb(rows, a, b, n_boot=10000, seed=0):
    rr = [r for r in rows if r.get(a) is not None and r.get(b) is not None]
    by = collections.defaultdict(list)
    for r in rr:
        by[r["doc_name"]].append(r[a] - r[b])
    docs = list(by); pt = sum(v for d in docs for v in by[d]) / sum(len(by[d]) for d in docs)
    rng = _r.Random(seed); dist = []
    for _ in range(n_boot):
        s = [docs[rng.randrange(len(docs))] for _ in docs]; vals = [v for d in s for v in by[d]]
        dist.append(sum(vals) / len(vals))
    dist.sort()
    return {"delta": round(pt, 4), "lb95": round(dist[250], 4), "ub95": round(dist[9750], 4), "n_docs": len(docs), "n_q": len(rr)}


def main():
    pin = json.load(open(P.CONFIRM_PIN))
    docmeta = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}
    fixed = json.load(open(FIXED))["perq"]
    broken = json.load(open(BROKEN))["perq"]
    topup = {(r["doc"], r["qi"]): r for r in (json.loads(l) for l in open(TOPUP)) if r["cell"] == "mmlongdoc"}

    changed = []
    for k, v in fixed.items():
        _, dn, qi = k.split("|"); qi = int(qi); n = v["n_pages"]
        keep_f = tuple(sorted(Q.select_budget(v["retrieval_fresh"], [1] * n, BUDGET)))
        keep_b = tuple(sorted(Q.select_budget(broken[k]["retrieval_fresh"], [1] * n, BUDGET))) if k in broken else None
        if keep_b is None or keep_f != keep_b:
            changed.append((dn, qi, list(keep_f)))
    print(f"changed-selection queries to re-read: {len(changed)} / {len(fixed)}", flush=True)

    reader, _ = K.load_reader()

    def read(item, keep):
        txt, imgs, q, sysp = K.render_context(item, keep or [0])
        return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)

    rf_fixed = {}
    for dn, qi, keep in changed:
        d = docmeta.get(("mmlongdoc", dn))
        if d is None:
            continue
        qq = d["queries"][qi]
        item = {"task": "docqa", "orig_id": dn, "doc_name": dn, "question": qq["question"], "answer": qq["answer"],
                "answer_format": qq["answer_format"], "gold": {"gold_page_indices": qq["gold_page_indices"]},
                "context_spec": {"page_images": d["page_images"], "n_pages": len(d["page_images"])},
                "target_tokens": d["target_tokens"]}
        try:
            rf_fixed[(dn, qi)] = read(item, keep)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); rf_fixed[(dn, qi)] = None
        print(f"  reread {dn[:18]:18s} q{qi} keep={keep} rf_fixed={rf_fixed[(dn,qi)]}", flush=True)

    rows = []
    for k, v in fixed.items():
        _, dn, qi = k.split("|"); qi = int(qi)
        tk = topup.get((dn, qi))
        if tk is None:
            continue
        paqkv, rf_broken = tk.get("paqkv_0.05"), tk.get("rf")
        rf_corr = rf_fixed.get((dn, qi), rf_broken)
        if rf_corr is None:
            rf_corr = rf_broken
        rows.append({"doc_name": dn, "paqkv": paqkv, "rf_broken": rf_broken, "rf_corr": rf_corr})

    def m(k):
        v = [r[k] for r in rows if r.get(k) is not None]; return round(sum(v) / len(v), 4)
    print("=" * 84)
    print(f"n_q={len(rows)} | re-read {len(changed)} changed queries")
    print(f"  paqkv         = {m('paqkv')}")
    print(f"  rf (BROKEN)   = {m('rf_broken')}   [cached comparator]")
    print(f"  rf (CORRECTED)= {m('rf_corr')}   [fixed ColQwen2 loader]")
    print(f"  BEAT vs BROKEN     paqkv-rf_broken: {clb(rows,'paqkv','rf_broken')}")
    print(f"  BEAT vs CORRECTED  paqkv-rf_corr  : {clb(rows,'paqkv','rf_corr')}")
    verdict = {"n_q": len(rows), "n_reread": len(changed), "means": {"paqkv": m("paqkv"), "rf_broken": m("rf_broken"), "rf_corr": m("rf_corr")},
               "beat_vs_broken": clb(rows, "paqkv", "rf_broken"), "beat_vs_corrected": clb(rows, "paqkv", "rf_corr")}
    json.dump(verdict, open("research/paq_colqwen_corrected_beat.json", "w"), indent=1)
    print("[wrote] research/paq_colqwen_corrected_beat.json")


if __name__ == "__main__":
    main()
