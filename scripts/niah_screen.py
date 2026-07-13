#!/usr/bin/env python
"""niah_screen — the MM-NIAH counting-text screen (BASED-MM pivot, Fable-recommended 2026-07-14).

The intersection regime the program never tested: DISPERSED multi-instance COUNTING over an interleaved
image-text haystack. Full-context is provably lossy (MM-NIAH: 67.6→6.8 @1K→64K counting) AND retrieval
structurally can't saturate (counting needs ALL needles; fixed-k omits) — the only cell passing both filters.
This screen tests whether that holds for native-long Qwen3-VL-8B, via ORDERED gates:

  G0 reader-competent : full-context @8K >= 0.40 (else counting is a reader wall at <=9B -> cell DEAD).
  G1 lossy            : LB95(oracle - full @64K+128K) >= +8 (else native-long base de-lossified it -> DEAD).
  G2 non-saturating   : LB95(oracle - max(retrieval, random)) >= +5 (else O13-saturated -> DEAD).
  ALL PASS -> LICENSE: build the qattn COVERAGE-mode selector (+ qTTT-port arm) here.
  G0/G1 FAIL -> the ~7-9B boundary is complete across all four regime classes -> verdict A to the human.

Task: count-text. Metric: soft_acc (sum(extracted)==sum(answer)). Context = "\n\n".join(ctx["text"]) with
image-type ctxs carrying a literal "<image>" (image_list matches). Oracle = positive_ctxs (needle chunks,
text-only). Retrieval = BM25 over text ctxs vs the question. Random = random ctxs. Matched budget = oracle
token count (b_tok); retrieval/random fill to b_tok (also a generous 4x variant reported).

Usage: `--selftest` | `--pin [--n K]` (CPU) | `--smoke K` | `--run` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import mmlb_scoring

DATA = "data/mmlongbench/mmlb_data/NIAH"
IMAGE_ROOT = "data/mmlongbench/mmlb_image"
FILES = {"8K": "counting-text_test_K8_dep3.jsonl", "32K": "counting-text_test_K32_dep3.jsonl",
         "64K": "counting-text_test_K64_dep3.jsonl", "128K": "counting-text_test_K128_dep3.jsonl"}
LENGTHS = {"8K": 8192, "32K": 32768, "64K": 65536, "128K": 131072}
PIN = "research/niah_pinned_subset.json"
OUT = "research/niah_screen_results.jsonl"
USER_TPL = ("You are given interleaved text and images. Please answer the question based on the given text "
            "and images. Write your answer in the following format:\nAnswer: [answer]\n\n{context}\n\n"
            "Question: {question}")
SYS = "Answer:"


# ── PURE: rendering + selection + gates (CPU-selftestable) ──
def render(ctxs: List[Dict], keep: List[int], question: str) -> Tuple[str, List[str], str, str]:
    """Render a subset of ctxs. Image-type ctxs carry '<image>'; collect their images in order so the
    <image> count matches image_list."""
    keep = sorted(set(keep))
    text = "\n\n".join(ctxs[i]["text"] for i in keep)
    imgs = [os.path.join(IMAGE_ROOT, ctxs[i]["image"]) for i in keep
            if ctxs[i].get("type") == "image" and ctxs[i].get("image")]
    ctx_text = USER_TPL.format(context=text, question=question)
    assert ctx_text.count("<image>") == len(imgs), (ctx_text.count("<image>"), len(imgs))
    return ctx_text, imgs, question, SYS


def token_len(ctxs, keep, approx=True):
    return sum(int(ctxs[i].get("len", len(ctxs[i]["text"].split()))) for i in keep)


def fill_to_budget(order: List[int], ctxs, b_tok: int) -> List[int]:
    """Take ctxs in `order` until cumulative token len >= b_tok."""
    keep, tot = [], 0
    for i in order:
        keep.append(i); tot += int(ctxs[i].get("len", 1))
        if tot >= b_tok:
            break
    return sorted(keep)


def bm25_scores(ctxs, question):
    from rank_bm25 import BM25Okapi
    toks = [re.findall(r"\w+", c["text"].lower()) for c in ctxs]
    bm = BM25Okapi(toks)
    return bm.get_scores(re.findall(r"\w+", question.lower())).tolist()


def gate_verdict(accs: Dict[str, Dict[str, List[float]]]) -> Dict:
    """accs[length][arm] = per-item scores. Apply ordered gates G0/G1/G2."""
    import statistics as st
    full8 = st.mean(accs.get("8K", {}).get("full", [0])) if accs.get("8K", {}).get("full") else 0.0
    # pool 64K+128K for G1/G2
    def pool(arm):
        v = []
        for L in ("64K", "128K"):
            v += accs.get(L, {}).get(arm, [])
        return v
    ora, ful, ret, rnd = pool("oracle"), pool("full"), pool("retrieval"), pool("random")
    g0 = full8 >= 0.40
    g1c = K.paired_bootstrap_lb95(ora, ful) if ora and ful else {"lb95": -1, "delta": 0}
    g1 = g1c["lb95"] >= 0.08
    # oracle vs max(retrieval,random) per item
    best = [max(a, b) for a, b in zip(ret, rnd)] if ret and rnd else (ret or rnd)
    g2c = K.paired_bootstrap_lb95(ora, best) if ora and best else {"lb95": -1, "delta": 0}
    g2 = g2c["lb95"] >= 0.05
    if g0 and g1 and g2:
        v, route = "LICENSE_COVERAGE_SELECTOR", "build qattn coverage-mode selector (+ qTTT-port) here"
    elif not g0:
        v, route = "READER_WALL", "counting is a reader wall at <=9B -> cell dead"
    elif not g1:
        v, route = "NOT_LOSSY", "native-long base de-lossified counting -> cell dead"
    elif not g2:
        v, route = "RETRIEVAL_SATURATES", "retrieval recovers the count -> O13 -> cell dead"
    else:
        v, route = "INDETERMINATE", "human"
    return {"verdict": v, "route": route, "full_8k": full8, "gate_G0_reader": g0,
            "oracle_minus_full_64_128": g1c, "gate_G1_lossy": g1,
            "oracle_minus_bestpanel": g2c, "gate_G2_nonsat": g2}


def selftest():
    mmlb_scoring.selftest()
    ctxs = [{"type": "text", "text": "penguin counted 1 key", "len": 5},
            {"type": "image", "text": "<image>", "image": "a.png", "len": 100},
            {"type": "text", "text": "distractor", "len": 3},
            {"type": "image", "text": "<image>", "image": "b.png", "len": 80}]
    t, imgs, q, s = render(ctxs, [0, 1, 3], "count keys")
    assert t.count("<image>") == len(imgs) == 2, (t.count("<image>"), len(imgs))
    t2, imgs2, _, _ = render(ctxs, [0, 2], "q")            # text-only oracle -> 0 images
    assert imgs2 == [] and t2.count("<image>") == 0
    assert fill_to_budget([0, 2, 1, 3], ctxs, b_tok=6) == sorted([0, 2])   # 5 then +3>=6
    # gates
    accs = {"8K": {"full": [1, 1, 0, 1]},
            "64K": {"oracle": [1, 1, 1, 1], "full": [0, 0, 0, 0], "retrieval": [0, 0, 0, 0], "random": [0, 0, 0, 0]},
            "128K": {"oracle": [1, 1, 1, 1], "full": [0, 0, 0, 0], "retrieval": [0, 0, 0, 0], "random": [0, 0, 0, 0]}}
    gv = gate_verdict(accs)
    assert gv["verdict"] == "LICENSE_COVERAGE_SELECTOR", gv
    accs2 = dict(accs); accs2["8K"] = {"full": [0, 0, 0, 0]}
    assert gate_verdict(accs2)["verdict"] == "READER_WALL"
    print("niah_screen selftest: OK (render <image> match, budget fill, gate tree)")


# ── pinning ──
def pin(n_per_cell=38):
    """~150 counting-text items across {8K,32K,64K,128K}, seed 0. ids stable across buckets -> pin common ids."""
    import hashlib
    recs = {L: {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, f))}
            for L, f in FILES.items()}
    common = set.intersection(*[set(recs[L]) for L in FILES])
    rng = random.Random(0)
    chosen = rng.sample(sorted(common), min(n_per_cell, len(common)))
    items = []
    for _id in chosen:
        for L in FILES:
            r = recs[L][_id]
            items.append({"uid": f"nc_{L}_{_id}", "orig_id": _id, "task": "niah_count", "length_bucket": L,
                          "target_tokens": LENGTHS[L], "question": r["question"], "answer": r["answer"],
                          "n_ctxs": len(r["ctxs"]), "n_images": len(r.get("image_list", [])),
                          "n_needles": len(r["positive_ctxs"])})
    man = {"screen": "MM-NIAH-count-text", "seed": 0, "n_items": len(items),
           "n_per_cell": len(chosen), "lengths": LENGTHS,
           "source_sha256": {f: hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest()[:16] for f in FILES.values()}}
    json.dump({"manifest": man, "items": items}, open(PIN, "w"), indent=1)
    print(json.dumps(man, indent=2)); print(f"[written] {PIN} ({len(items)} items)")


# ── GPU driver ──
def _load_raw(L, _id):
    for line in open(os.path.join(DATA, FILES[L])):
        r = json.loads(line)
        if r["id"] == _id:
            return r
    raise KeyError(_id)


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"niah_screen {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        import torch
        pin_d = json.load(open(PIN))
        items = pin_d["items"]
        if args.smoke:
            by = {}
            for it in items:
                by.setdefault(it["length_bucket"], []).append(it)
            items = sum(([by[L][i] for i in range(min(args.smoke, len(by[L])))] for L in FILES), [])
        reader, _ = K.load_reader()
        out_f = open(OUT, "w")
        for it in items:
            r = _load_raw(it["length_bucket"], it["orig_id"])
            ctxs = r["ctxs"]
            # attach image paths to image-type ctxs (in order of image_list)
            imgs = r.get("image_list", [])
            ii = 0
            for c in ctxs:
                if c.get("type") == "image":
                    c["image"] = imgs[ii] if ii < len(imgs) else None; ii += 1
            n = len(ctxs)
            # needles are inserted as SUBSTRINGS into haystack ctxs (not standalone) -> substring match
            needle_idx = [i for i, c in enumerate(ctxs)
                          if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]
            b_tok = max(1, token_len(ctxs, needle_idx))
            bm = bm25_scores(ctxs, it["question"])
            order_bm = sorted(range(n), key=lambda i: (-bm[i], i))
            rng = random.Random(0)
            arms = {
                "full": list(range(n)),
                "oracle": needle_idx if needle_idx else [int(order_bm[0])],
                "retrieval": fill_to_budget(order_bm, ctxs, b_tok),
                "random": fill_to_budget(rng.sample(range(n), n), ctxs, b_tok),
            }
            rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "answer": it["answer"],
                   "n_ctxs": n, "n_needles": len(needle_idx), "arms": {}}
            for arm, keep in arms.items():
                try:
                    txt, im, q, sysp = render(ctxs, keep, it["question"])
                    o = reader(txt, im, q, sysp, it["target_tokens"])
                    rec["arms"][arm] = mmlb_scoring.score_count(o["output"], it["answer"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["arms"][arm] = None
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            a = rec["arms"]
            print(f"  {it['uid'][:26]:26s} nd={rec['n_needles']} full={a['full']} ora={a['oracle']} "
                  f"ret={a['retrieval']} rnd={a['random']}", flush=True)
        out_f.close()
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def score_and_route(path=OUT):
    import collections
    rows = [json.loads(l) for l in open(path)]
    accs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, s in r["arms"].items():
            if s is not None:
                accs[r["length_bucket"]][arm].append(s)
    gv = gate_verdict({L: dict(d) for L, d in accs.items()})
    import statistics as st
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in accs for arm, v in accs[L].items() if v}
    summary = {"n": len(rows), "per_cell": per_cell, **gv}
    json.dump(summary, open("research/niah_screen_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--n", type=int, default=38)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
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
