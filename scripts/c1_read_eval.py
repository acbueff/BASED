#!/usr/bin/env python
"""c1_read_eval — the C1 READ-eval: do C1-selected pages make Qwen3-VL ANSWER better than the panel?

The method claim (mandate): C1 (top-b pages by query-conditioned qattn) → the reader ANSWERS better than the
panel at MATCHED budget b=|gold|. Feasibility already showed qattn finds the gold page (recall 0.57-0.72 vs
CLIP 0.10-0.20, query-driven p<=0.008). This tests ANSWER accuracy. Plan/handoff:
HANDOFF_PROMPT_2026-07-14_C1_READ_EVAL.md.

TWO PHASES (memory-safe — never co-resident big models):
  A. eager qattn SCORER → per item: top-b page selection by the REAL question + by a DIFFERENT question
     (the strong query-driven control). Save selections; free the scorer.
  B. SDPA reader (kg1_screen) + CLIP → per item, per arm: select pages → read FULL-res → score (mmlb docqa).
     Arms @ budget b: full / oracle / c1_qattn / c1_qattn_diffq / clip / random(seeds) / trunc_det.

Primary endpoint (truncation-defense): acc(c1_qattn) − max(full, best-trunc, random, clip [, colpali]),
paired-bootstrap LB95>0. Query-driven control: acc(c1_qattn) − acc(c1_qattn_diffq) LB95>0.

Usage: `--selftest` | `--smoke K` | `--run` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C
import mmlb_scoring

PIN = "research/kg1_pinned_subset.json"
N_SEED = 5
OUT = "research/c1_read_eval_results.jsonl"


def longdocurl_items(smoke=0):
    pin = json.load(open(PIN))
    items = [it for it in pin["items"] if it["dataset"] == "longdocurl"]
    if smoke:
        # a few of each length
        by = {}
        for it in items:
            by.setdefault(it["length_bucket"], []).append(it)
        items = by["64K"][:smoke] + by["128K"][:smoke]
    return items


def donor_question(items, i):
    """A genuinely DIFFERENT DOCUMENT's question (deterministic) — the strong query-driven control.

    BUGFIX 2026-07-14: the pin holds 20 unique docs x 2 length buckets (items 0-19 = 64K, 20-39 = the SAME
    20 docs @128K). The old offset `len//2 = 20` mapped every item to its OWN 128K/64K twin -> an IDENTICAL
    question -> the diffq control was vacuous (c1_qattn == c1_qattn_diffq by construction). Pick the first
    item whose orig_id differs from item i's, so the donor is a different document/question.
    """
    n = len(items)
    orig = items[i]["orig_id"]
    j = (i + 7) % n
    while items[j]["orig_id"] == orig:
        j = (j + 1) % n
    return items[j]["question"]


# ── PURE: endpoint + controls (CPU-selftestable) ──
def primary_endpoint(per_arm: Dict[str, List[float]], method="c1_qattn",
                     panel=("full", "trunc_det", "random", "clip", "colpali")) -> Dict:
    """acc(method) − max over available panel arms; paired-bootstrap LB95 vs the SINGLE best panel arm (maxT
    conservative: also report min LB95 across all panel arms)."""
    m = per_arm[method]
    present = [p for p in panel if p in per_arm]
    best = max(present, key=lambda p: sum(per_arm[p]) / len(per_arm[p]))
    lbs = {p: K.paired_bootstrap_lb95(m, per_arm[p]) for p in present}
    return {
        "method": method, "method_acc": sum(m) / len(m),
        "panel_accs": {p: sum(per_arm[p]) / len(per_arm[p]) for p in present},
        "best_panel": best, "vs_best_panel": lbs[best],
        "min_lb95_over_panel": min(lbs[p]["lb95"] for p in present),
        "all_panel_lb95": {p: lbs[p]["lb95"] for p in present},
        "WIN": lbs[best]["lb95"] > 0 and min(lbs[p]["lb95"] for p in present) > 0,
    }


def query_driven_control(per_arm: Dict[str, List[float]]) -> Dict:
    c = K.paired_bootstrap_lb95(per_arm["c1_qattn"], per_arm["c1_qattn_diffq"])
    return {"c1_qattn_acc": sum(per_arm["c1_qattn"]) / len(per_arm["c1_qattn"]),
            "c1_qattn_diffq_acc": sum(per_arm["c1_qattn_diffq"]) / len(per_arm["c1_qattn_diffq"]),
            "qattn_minus_diffq": c, "query_driven": c["lb95"] > 0}


def selftest():
    pa = {"c1_qattn": [1, 1, 1, 1], "c1_qattn_diffq": [0, 0, 0, 0], "full": [0, 0, 0, 0],
          "trunc_det": [0, 0, 0, 0], "random": [0, 0, 0, 0], "clip": [0, 0, 0, 0]}
    ep = primary_endpoint(pa)
    assert ep["WIN"] and ep["method_acc"] == 1.0, ep
    qd = query_driven_control(pa)
    assert qd["query_driven"], qd
    pa2 = dict(pa); pa2["full"] = [1, 1, 1, 1]
    assert not primary_endpoint(pa2)["WIN"], "should not win when full matches"
    # colpali optional in panel
    pa3 = dict(pa); pa3["colpali"] = [1, 1, 1, 1]
    assert not primary_endpoint(pa3)["WIN"], "colpali in panel must gate the win"
    print("c1_read_eval selftest: OK (endpoint WIN/lose, query-driven control, colpali gating)")


# ── GPU driver ──
def phase_a_score(items, smoke=0):
    """Eager qattn scorer → {uid: {"c1_qattn": [pages], "c1_qattn_diffq": [pages], "gold_recall":..}}."""
    import torch
    scorer = C.load_scorer()
    sel = {}
    for i, it in enumerate(items):
        pages = it["context_spec"]["page_images"]
        gold = it["gold"]["gold_page_indices"]
        b = max(1, len(gold))
        try:
            ps = scorer(pages, it["question"])
            topb = C.topb_pages(ps, b)
            dq = donor_question(items, i)
            assert dq.strip() != it["question"].strip(), f"donor==real for {it['uid']} (control would be vacuous)"
            ps_d = scorer(pages, dq)
            topb_d = C.topb_pages(ps_d, b)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [A] {it['uid'][:34]:34s} SKIPPED (OOM)", flush=True); continue
        sel[it["uid"]] = {"c1_qattn": topb, "c1_qattn_diffq": topb_d, "b": b,
                          "gold_recall": C.gold_recall_at_b(topb, gold),
                          "diffq_recall": C.gold_recall_at_b(topb_d, gold)}
        print(f"  [A] {it['uid'][:34]:34s} b={b} qattn_rec={sel[it['uid']]['gold_recall']:.0f} "
              f"diffq_rec={sel[it['uid']]['diffq_recall']:.0f}", flush=True)
    del scorer
    torch.cuda.empty_cache()
    return sel


def phase_b_read(items, sel, smoke=0):
    """SDPA reader + CLIP → per item, per arm: read selected pages → score."""
    reader, _ = K.load_reader()
    retr = K.load_retrievers()
    out_f = open(OUT, "w")
    for it in items:
        if it["uid"] not in sel:
            continue
        pages = it["context_spec"]["page_images"]
        n = len(pages); gold = it["gold"]["gold_page_indices"]; b = sel[it["uid"]]["b"]
        tt = it["target_tokens"]
        clip_scores = retr["docqa"](it)
        arms_pages = {
            "full": list(range(n)),
            "oracle": gold,
            "c1_qattn": sel[it["uid"]]["c1_qattn"],
            "c1_qattn_diffq": sel[it["uid"]]["c1_qattn_diffq"],
            "clip": K.select_topb(clip_scores, b),
            "trunc_det": list(range(b)),
        }
        rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "b": b, "n_pages": n,
               "gold_recall_qattn": sel[it["uid"]]["gold_recall"], "arms": {}}
        for arm, keep in arms_pages.items():
            txt, imgs, q, sysp = K.render_context(it, keep)
            o = reader(txt, imgs, q, sysp, tt)
            rec["arms"][arm] = mmlb_scoring.score_item("docqa", o["output"], it)
        # random over seeds
        rs = []
        for s in range(N_SEED):
            keep = K.select_random(n, b, seed=s)
            txt, imgs, q, sysp = K.render_context(it, keep)
            o = reader(txt, imgs, q, sysp, tt)
            rs.append(mmlb_scoring.score_item("docqa", o["output"], it))
        rec["arms"]["random"] = sum(rs) / len(rs)
        out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        a = rec["arms"]
        print(f"  [B] {it['uid'][:30]:30s} c1={a['c1_qattn']:.2f} diffq={a['c1_qattn_diffq']:.2f} "
              f"full={a['full']:.2f} clip={a['clip']:.2f} oracle={a['oracle']:.2f} rand={a['random']:.2f}", flush=True)
    out_f.close()


def score_and_route(path=OUT):
    import collections
    rows = [json.loads(l) for l in open(path)]
    per_arm = collections.defaultdict(list)
    for r in rows:
        for arm, s in r["arms"].items():
            per_arm[arm].append(s)
    ep = primary_endpoint(dict(per_arm))
    qd = query_driven_control(dict(per_arm))
    verdict = "C1_WINS" if (ep["WIN"] and qd["query_driven"]) else (
        "SATURATED" if not ep["WIN"] else "QUERY_CONTROL_FAIL")
    summary = {"n": len(rows), "verdict": verdict, "primary_endpoint": ep, "query_driven_control": qd,
               "note": "n=40 longdocurl SCREEN-scale; ColPali arm + cross-family review + >=500 confirmatory still required"}
    json.dump(summary, open("research/c1_read_eval_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"c1_read_eval {os.getpid()} {time.time()}\n"); made = True
    else:
        made = False
    try:
        items = longdocurl_items(smoke=args.smoke)
        print(f"[c1-read] {len(items)} items | PHASE A (qattn scoring) ...", flush=True)
        sel = phase_a_score(items, args.smoke)
        print(f"[c1-read] PHASE B (read {len(sel)} scored items) ...", flush=True)
        phase_b_read(items, sel, args.smoke)
        print("[c1-read] scoring + verdict ...", flush=True)
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        execute(args); return
    ap.error("pass --selftest | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
