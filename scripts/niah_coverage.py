#!/usr/bin/env python
"""niah_coverage — C1 COVERAGE-mode selector for MM-NIAH counting (the LICENSED method).

Screen LICENSED this regime (oracle .87-.92 >> full .11-.58 >> retrieval .05-.63). The method: score each
TEXT chunk by query-conditioned qattn (question->chunk attention at retrieval heads, EAGER two-pass with
CHUNKED growing-cache prefill — text-only, so no pixel_values complication), then keep ALL chunks above an
adaptive threshold (COVERAGE, not top-b: counting needs EVERY needle), read the kept text chunks -> count.

WIN test: acc(coverage) − max(full, retrieval@budget, random@budget), paired-bootstrap LB95>0, at the
method's REALIZED token budget. Controls: wrong-question (shuffled/donor) must collapse coverage's needle
recall + accuracy. Also report needle-coverage (fraction of gold needle chunks kept).

Baselines are text-chunk selection (retrieval=BM25, random) at the method's budget; full = everything
(text+images, the benchmark). Oracle = needle chunks (ceiling).

Usage: `--selftest` | `--smoke K` | `--run [--thresh T]` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import mmlb_scoring

OUT = "research/niah_coverage_results.jsonl"
DEFAULT_THRESH = 2.0            # keep chunks with score > mean + THRESH*std (adaptive coverage)
MIN_KEEP, MAX_KEEP_FRAC = 3, 0.25


# ── PURE: coverage selection + endpoint (CPU-selftestable) ──
def coverage_select(chunk_scores: List[float], thresh: float = DEFAULT_THRESH) -> List[int]:
    """Keep all chunks with score > mean + thresh*std; floor MIN_KEEP (highest), cap MAX_KEEP_FRAC."""
    import statistics as st
    n = len(chunk_scores)
    if n == 0:
        return []
    mu = st.mean(chunk_scores)
    sd = st.pstdev(chunk_scores) or 1e-9
    kept = [i for i, s in enumerate(chunk_scores) if s > mu + thresh * sd]
    order = sorted(range(n), key=lambda i: (-chunk_scores[i], i))
    if len(kept) < MIN_KEEP:
        kept = order[:MIN_KEEP]
    cap = max(MIN_KEEP, int(MAX_KEEP_FRAC * n))
    if len(kept) > cap:
        kept = order[:cap]
    return sorted(kept)


def needle_coverage(kept: List[int], needle_idx: List[int]) -> float:
    if not needle_idx:
        return 1.0
    return sum(1 for g in needle_idx if g in set(kept)) / len(needle_idx)


def endpoint(per_arm: Dict[str, List[float]], method="coverage",
             panel=("full", "retrieval", "random")) -> Dict:
    m = per_arm[method]
    present = [p for p in panel if p in per_arm and per_arm[p]]
    lbs = {p: K.paired_bootstrap_lb95(m, per_arm[p]) for p in present}
    best = max(present, key=lambda p: sum(per_arm[p]) / len(per_arm[p]))
    return {"method_acc": sum(m) / len(m),
            "panel_accs": {p: sum(per_arm[p]) / len(per_arm[p]) for p in present},
            "best_panel": best, "vs_best": lbs[best],
            "min_lb95": min(lbs[p]["lb95"] for p in present),
            "WIN": min(lbs[p]["lb95"] for p in present) > 0}


def selftest():
    sc = [0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.95, 0.1]        # 2 clear outliers (idx 3,6)
    k = coverage_select(sc, thresh=1.5)
    assert 3 in k and 6 in k, k
    assert needle_coverage([3, 6], [3, 6]) == 1.0 and needle_coverage([3], [3, 6]) == 0.5
    assert coverage_select([0.5] * 10, thresh=2.0) == [0, 1, 2]  # flat -> floor MIN_KEEP by index
    pa = {"coverage": [1, 1, 1, 1], "full": [0, 0, 0, 0], "retrieval": [0, 0, 0, 0], "random": [0, 0, 0, 0]}
    assert endpoint(pa)["WIN"]
    pa2 = dict(pa); pa2["full"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["WIN"]
    print("niah_coverage selftest: OK (coverage threshold+floor+cap, needle-coverage, endpoint)")


# ── GPU: qattn text-chunk scorer (chunked prefill) ──
def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def load_text_qattn(chunk_size=512):
    """Eager Qwen3-VL text-chunk qattn scorer via CHUNKED growing-cache prefill (text-only; no pixel_values)."""
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    tok = proc.tokenizer

    @torch.no_grad()
    def score_text_chunks(chunk_texts: List[str], question: str) -> List[float]:
        # tokenize chunks, track token spans; drop image markers (text-needle counting)
        ids, spans = [], []
        for t in chunk_texts:
            t = t.replace("<image>", " ")
            cids = tok.encode(t, add_special_tokens=False) or tok.encode(" ", add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(cids))); ids.extend(cids)
        n_ctx = len(ids)
        past = None
        for c in range(0, n_ctx, chunk_size):
            chunk = torch.tensor([ids[c:c + chunk_size]], device=model.device)
            out = model(input_ids=chunk, past_key_values=past, use_cache=True, output_attentions=False)
            past = out.past_key_values
        q_ids = tok.encode("\n\nQuestion: " + question, add_special_tokens=False)
        q = torch.tensor([q_ids], device=model.device)
        out = model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=True)
        acc = torch.zeros(n_ctx, dtype=torch.float32, device=model.device); nh = 0
        for a in out.attentions:                      # all layers/heads (head-agnostic v1)
            acc += a[0, :, :, :n_ctx].float().mean(dim=(0, 1)); nh += 1
        ts = (acc / max(nh, 1)).tolist()
        # per-chunk = MAX over its tokens (a ~12-tok needle inside a ~488-tok chunk -> mean washes it out;
        # max captures the needle token's peak question->context attention).
        return [max(ts[a:b]) if b > a else 0.0 for (a, b) in spans]

    return score_text_chunks, tok


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"niah_coverage {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        import torch
        pin = json.load(open(N.PIN)); items = pin["items"]
        if args.smoke:
            by = {}
            for it in items:
                by.setdefault(it["length_bucket"], []).append(it)
            items = sum(([by[L][i] for i in range(min(args.smoke, len(by[L])))] for L in N.FILES), [])
        # Phase A: qattn text-chunk scoring (real + wrong-q)
        score_fn, _ = load_text_qattn()
        sel = {}
        for it in items:
            r = N._load_raw(it["length_bucket"], it["orig_id"])
            ctxs = r["ctxs"]; texts = [c["text"] for c in ctxs]
            needle = [i for i, c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]
            try:
                s = score_fn(texts, it["question"])
                keep = coverage_select(s, args.thresh)
                # wrong-q: a different item's question
                dq = items[(items.index(it) + 7) % len(items)]["question"]
                s_wq = score_fn(texts, dq); keep_wq = coverage_select(s_wq, args.thresh)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [A] {it['uid'][:24]} OOM-skip", flush=True); continue
            sel[it["uid"]] = {"keep": keep, "keep_wq": keep_wq, "needle": needle,
                              "cov": needle_coverage(keep, needle), "cov_wq": needle_coverage(keep_wq, needle),
                              "n_keep": len(keep), "n_ctxs": len(ctxs)}
            print(f"  [A] {it['uid'][:24]:24s} nkeep={len(keep):3d}/{len(ctxs):4d} cov={sel[it['uid']]['cov']:.2f} "
                  f"cov_wq={sel[it['uid']]['cov_wq']:.2f}", flush=True)
        del score_fn; torch.cuda.empty_cache()
        # Phase B: read (sdpa) coverage / full / retrieval@budget / random@budget / oracle / coverage_wq
        reader, _ = K.load_reader()
        out_f = open(OUT, "w")
        for it in items:
            if it["uid"] not in sel:
                continue
            r = N._load_raw(it["length_bucket"], it["orig_id"]); ctxs = r["ctxs"]
            imgs = r.get("image_list", []); ii = 0
            for c in ctxs:
                if c.get("type") == "image":
                    c["image"] = imgs[ii] if ii < len(imgs) else None; ii += 1
            n = len(ctxs); s = sel[it["uid"]]; keep = s["keep"]; b_tok = max(1, N.token_len(ctxs, keep))
            bm = N.bm25_scores(ctxs, it["question"]); order_bm = sorted(range(n), key=lambda i: (-bm[i], i))
            rng = random.Random(0)
            arms = {"coverage": keep, "coverage_wq": s["keep_wq"], "full": list(range(n)),
                    "oracle": s["needle"] or [order_bm[0]],
                    "retrieval": N.fill_to_budget(order_bm, ctxs, b_tok),
                    "random": N.fill_to_budget(rng.sample(range(n), n), ctxs, b_tok)}
            rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "answer": it["answer"],
                   "n_keep": s["n_keep"], "coverage": s["cov"], "coverage_wq": s["cov_wq"], "arms": {}}
            for arm, kp in arms.items():
                try:
                    txt, im, q, sysp = N.render(ctxs, kp, it["question"])
                    o = reader(txt, im, q, sysp, it["target_tokens"])
                    rec["arms"][arm] = mmlb_scoring.score_count(o["output"], it["answer"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["arms"][arm] = None
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            a = rec["arms"]
            print(f"  [B] {it['uid'][:22]:22s} cov={a['coverage']} full={a['full']} ret={a['retrieval']} "
                  f"rnd={a['random']} ora={a['oracle']} cov_wq={a['coverage_wq']} needle-cov={s['cov']:.2f}", flush=True)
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
    wq = K.paired_bootstrap_lb95(pa["coverage"], pa["coverage_wq"]) if pa.get("coverage_wq") else {"lb95": None}
    by_len = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, sc in r["arms"].items():
            if sc is not None:
                by_len[r["length_bucket"]][arm].append(sc)
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in by_len for arm, v in by_len[L].items() if v}
    mean_cov = st.mean(r["coverage"] for r in rows)
    verdict = "METHOD_WINS" if (ep["WIN"] and (wq["lb95"] or 0) > 0) else ("QUERY_CONTROL_FAIL" if ep["WIN"] else "NO_WIN")
    summary = {"n": len(rows), "verdict": verdict, "mean_needle_coverage": mean_cov,
               "endpoint": ep, "coverage_minus_wrongq": wq, "per_cell": per_cell,
               "note": "n<=152 SCREEN-scale; if WINS -> cross-family review + >=500 confirmatory"}
    json.dump(summary, open("research/niah_coverage_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--thresh", type=float, default=DEFAULT_THRESH)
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
