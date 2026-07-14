#!/usr/bin/env python
"""niah_reason — qattn query-conditioned SELECTION on MM-NIAH reasoning-text (the all-3-conditions cell).

Profile (n=15) cleared all mandate conditions: LOSSY (full 0.73@8K→0.20@128K), reader-competent (oracle 0.60),
RETRIEVAL-RESISTANT at fair budget (BM25 0.33, gap +0.27 — non-lexical needle). THE cell where a
query-conditioned selector reading the model's INTERNAL relevance can beat both full AND lexical retrieval.

METHOD: qattn text-chunk scorer (from niah_coverage; eager two-pass, per-chunk MAX-agg) → select top-b
chunks (b covers the single non-lexical needle) → read → answer (sub_em). DEFINED baseline family it must
beat: {full-context, BM25@matched-budget, random@budget}; oracle = ceiling; wrong-q = query-driven control.
GATE (methods win): LB95(qattn − max(full, bm25)) > 0 paired bootstrap. If win → multimodal + cross-family +
n≥500. If lose → rescope (best selector vs the compression/retrieval family) or next idea. NO boundary.

Usage: `--selftest` | `--pin [--n K]` | `--smoke K` | `--run [--topk K]` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import niah_coverage as NC
import mmlb_scoring

DATA = "data/mmlongbench/mmlb_data/NIAH"
PIN = "research/niah_reason_pin.json"
OUT = "research/niah_reason_results.jsonl"
TOPK = 4  # keep top-k chunks by qattn (covers the single reasoning needle + a little context)


def files():
    out = {}
    for L in ("K8", "K32", "K64", "K128"):
        g = glob.glob(os.path.join(DATA, f"reasoning-text_test_{L}_dep*.jsonl"))
        if g:
            out[L.replace("K", "") + "K"] = os.path.basename(g[0])
    return out


def score_reason(raw, answer):
    ans = answer if isinstance(answer, list) else [answer]
    return mmlb_scoring.score_vrag(raw, [str(a) for a in ans])


def attach(rec):
    imgs = rec.get("image_list", []); ii = 0
    for c in rec["ctxs"]:
        if c.get("type") == "image":
            c["image"] = imgs[ii] if ii < len(imgs) else None; ii += 1
    return rec


def endpoint(per_arm, method="qattn", panel=("full", "bm25", "random")):
    m = per_arm[method]
    present = [p for p in panel if p in per_arm and per_arm[p]]
    lbs = {p: K.paired_bootstrap_lb95(m, per_arm[p]) for p in present}
    best = max(present, key=lambda p: sum(per_arm[p]) / len(per_arm[p]))
    return {"qattn_acc": sum(m) / len(m),
            "panel_accs": {p: sum(per_arm[p]) / len(per_arm[p]) for p in present},
            "best_panel": best, "vs_best": lbs[best],
            "min_lb95": min(lbs[p]["lb95"] for p in present),
            "WIN": min(lbs[p]["lb95"] for p in present) > 0}


def selftest():
    assert score_reason("Answer: a bulb", ["a bulb"]) == 1.0
    assert score_reason("Answer: nothing", ["a bulb"]) == 0.0
    pa = {"qattn": [1, 1, 1, 1], "full": [0, 0, 0, 0], "bm25": [0, 0, 0, 0], "random": [0, 0, 0, 0]}
    assert endpoint(pa)["WIN"]
    pa2 = dict(pa); pa2["bm25"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["WIN"]
    print("niah_reason selftest: OK (sub_em score, endpoint)")


def pin(n_per_cell=38):
    import hashlib
    F = files()
    recs = {L: {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, f))} for L, f in F.items()}
    common = set.intersection(*[set(recs[L]) for L in F])
    chosen = random.Random(0).sample(sorted(common), min(n_per_cell, len(common)))
    items = [{"uid": f"nr_{L}_{i}", "orig_id": i, "length_bucket": L, "target_tokens": N.LENGTHS[L]}
             for i in chosen for L in F]
    man = {"screen": "MM-NIAH-reason-text", "seed": 0, "n_items": len(items), "n_per_cell": len(chosen),
           "files": F, "source_sha256": {f: hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest()[:16] for f in F.values()}}
    json.dump({"manifest": man, "items": items}, open(PIN, "w"), indent=1)
    print(json.dumps(man, indent=2)); print(f"[written] {PIN} ({len(items)} items)")


def _load(L, _id):
    F = files()
    for line in open(os.path.join(DATA, F[L])):
        r = json.loads(line)
        if r["id"] == _id:
            return r
    raise KeyError(_id)


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"niah_reason {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        import torch
        pin_d = json.load(open(PIN)); items = pin_d["items"]
        if args.smoke:
            by = {}
            for it in items:
                by.setdefault(it["length_bucket"], []).append(it)
            items = sum(([by[L][i] for i in range(min(args.smoke, len(by[L])))] for L in by), [])
        score_fn, _ = NC.load_text_qattn()          # eager qattn text-chunk scorer
        sel = {}
        for it in items:
            r = _load(it["length_bucket"], it["orig_id"]); ctxs = r["ctxs"]; texts = [c["text"] for c in ctxs]
            needle = [i for i, c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]
            try:
                s = score_fn(texts, r["question"]); top = NC.topb_pages(s, args.topk)
                dq = items[(items.index(it) + 7) % len(items)]
                s_wq = score_fn(texts, _load(dq["length_bucket"], dq["orig_id"])["question"]); top_wq = NC.topb_pages(s_wq, args.topk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [A] {it['uid']} OOM", flush=True); continue
            sel[it["uid"]] = {"top": top, "top_wq": top_wq, "needle": needle,
                              "rec": NC.needle_coverage(top, needle)}
            print(f"  [A] {it['uid'][:22]:22s} qattn-needle-recall@{args.topk}={sel[it['uid']]['rec']:.0f}", flush=True)
        del score_fn; torch.cuda.empty_cache()
        reader, _ = K.load_reader()
        out_f = open(OUT, "w")
        for it in items:
            if it["uid"] not in sel:
                continue
            r = attach(_load(it["length_bucket"], it["orig_id"])); ctxs = r["ctxs"]; n = len(ctxs)
            s = sel[it["uid"]]; needle = s["needle"]
            bm = N.bm25_scores(ctxs, r["question"]); order = sorted(range(n), key=lambda i: -bm[i])
            btok = max(1, N.token_len(ctxs, needle)); rng = random.Random(0)
            arms = {"qattn": s["top"], "qattn_wq": s["top_wq"], "full": list(range(n)),
                    "oracle": needle or [order[0]],
                    "bm25": N.fill_to_budget(order, ctxs, btok),
                    "random": N.fill_to_budget(rng.sample(range(n), n), ctxs, btok)}
            rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "answer": r["answer"],
                   "qattn_needle_recall": s["rec"], "arms": {}}
            for arm, keep in arms.items():
                try:
                    txt, im, q, sysp = N.render(ctxs, keep, r["question"])
                    o = reader(txt, im, q, sysp, it["target_tokens"])
                    rec["arms"][arm] = score_reason(o["output"], r["answer"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["arms"][arm] = None
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            a = rec["arms"]
            print(f"  [B] {it['uid'][:20]:20s} qattn={a['qattn']} full={a['full']} bm25={a['bm25']} "
                  f"ora={a['oracle']} rnd={a['random']} wq={a['qattn_wq']} rec={s['rec']:.0f}", flush=True)
        out_f.close()
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def score_and_route(path=OUT):
    import collections, statistics as st
    rows = [json.loads(l) for l in open(path)]
    pa = collections.defaultdict(list)
    for r in rows:
        for arm, sc in r["arms"].items():
            if sc is not None:
                pa[arm].append(sc)
    ep = endpoint(dict(pa))
    wq = K.paired_bootstrap_lb95(pa["qattn"], pa["qattn_wq"]) if pa.get("qattn_wq") else {"lb95": None}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, sc in r["arms"].items():
            if sc is not None:
                by[r["length_bucket"]][arm].append(sc)
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in by for arm, v in by[L].items() if v}
    mean_rec = st.mean(r["qattn_needle_recall"] for r in rows)
    verdict = "QATTN_WINS" if (ep["WIN"] and (wq["lb95"] or 0) > 0) else ("QUERY_CTRL_FAIL" if ep["WIN"] else "NO_WIN_RESCOPE")
    summary = {"n": len(rows), "verdict": verdict, "qattn_needle_recall": mean_rec, "endpoint": ep,
               "qattn_minus_wrongq": wq, "per_cell": per_cell,
               "note": "text cheap-kill; WIN -> multimodal + cross-family + n>=500; NO_WIN -> rescope/next, NO boundary"}
    json.dump(summary, open("research/niah_reason_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--n", type=int, default=38)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.pin:
        pin(args.n); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        execute(args); return
    ap.error("pass --selftest | --pin | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
