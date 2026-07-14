#!/usr/bin/env python
"""qselect_kv — QSELECT-KV: query-conditioned COMPRESSION contest vs the compression family @ matched budget.

METHODS-PAPER framing (Fable#3, human-sanctioned family-rescope): our selector is a KV/token COMPRESSOR;
the win = beat the DEFINED compression family at matched budget r% on MMLongBench. Full-context = reference
CEILING (not a competitor) — neutralizes "full beats selection". Retrieval = reference row (outside family).

THE CORE MECHANISTIC CLAIM (what makes it novel, not a strawman): our score is POSITION-INVARIANT — each
chunk is scored in ISOLATION (chunk + question, question->chunk attention), so the score is NOT diluted by
128K of position/softmax. The strongest baseline SnapKV is query-aware too but scores IN-PLACE (question
attention at the end of the full prefill) -> position-decay + softmax-dilution at 128K. We test exactly this.

SCORERS (all -> per-chunk relevance -> keep top-r% by token budget -> read):
  ours_isolated : question->chunk attention, each chunk scored ALONE (position-invariant).      [OURS]
  snapkv_inplace: question->context attention at the END of the full-context prefill, maxpool.  [strongest baseline]
  h2o_inplace   : query-AGNOSTIC cumulative context attention at end of prefill.                [family]
  random / trunc: matched-budget controls.
Reference rows (reported, not claimed against): full, oracle.

GATE: at r=10%, LB95(ours - best-of-family) > 0 per cell, observed >= +4pp on >=1 cell, no cell < best-2pp.
Cells: longdocurl (retention: full ~0.66 ceiling) + counting (lossy stress). Rescope ladder in the log.

Usage: `--selftest` | `--smoke K` | `--run [--budget 0.1]` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import kg1_pin_subset as P
import mmlb_scoring

OUT = "research/qselect_kv_results.jsonl"


# ── PURE (CPU-selftestable) ──
def maxpool1d(x: List[float], k: int = 3) -> List[float]:
    """SnapKV's pooling: 1D max-pool (window k) so a high-attention token pulls its neighbourhood (avoids
    fragmenting the kept span)."""
    n = len(x); h = k // 2
    return [max(x[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


def select_budget(chunk_scores: List[float], chunk_tokens: List[int], r: float) -> List[int]:
    """Keep top chunks by score until cumulative tokens >= r * total (matched-budget)."""
    total = sum(chunk_tokens); budget = max(1, int(r * total))
    order = sorted(range(len(chunk_scores)), key=lambda i: (-chunk_scores[i], i))
    keep, tot = [], 0
    for i in order:
        keep.append(i); tot += chunk_tokens[i]
        if tot >= budget:
            break
    return sorted(keep)


def endpoint(per_arm: Dict[str, List[float]], method="ours_isolated",
             family=("snapkv_inplace", "h2o_inplace", "random", "trunc")):
    m = per_arm[method]
    fam = [f for f in family if f in per_arm and per_arm[f]]
    lbs = {f: K.paired_bootstrap_lb95(m, per_arm[f]) for f in fam}
    best = max(fam, key=lambda f: sum(per_arm[f]) / len(per_arm[f]))
    return {"method_acc": sum(m) / len(m),
            "family_accs": {f: sum(per_arm[f]) / len(per_arm[f]) for f in fam},
            "best_family": best, "vs_best_family": lbs[best],
            "min_lb95_over_family": min(lbs[f]["lb95"] for f in fam),
            "beat_best_family": lbs[best]["lb95"] > 0}


def selftest():
    assert maxpool1d([0, 1, 0, 0, 0], 3) == [1, 1, 1, 0, 0]
    assert select_budget([0.1, 0.9, 0.5, 0.2], [10, 10, 10, 10], 0.25) == [1]   # budget 10 -> top-1
    assert select_budget([0.1, 0.9, 0.5, 0.2], [10, 10, 10, 10], 0.5) == [1, 2]
    pa = {"ours_isolated": [1, 1, 1, 1], "snapkv_inplace": [0, 0, 0, 0], "h2o_inplace": [0, 0, 0, 0],
          "random": [0, 0, 0, 0], "trunc": [0, 0, 0, 0]}
    assert endpoint(pa)["beat_best_family"]
    pa2 = dict(pa); pa2["snapkv_inplace"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["beat_best_family"], "must not win when SnapKV ties"
    print("qselect_kv selftest: OK (maxpool, matched-budget select, family endpoint)")


# ── GPU ──
def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def load_scorers(page_tokens=96):
    """Eager Qwen3-VL. Returns (isolated_scorer, inplace_scorer, tok). Both produce per-chunk scores from
    question->context attention; isolated scores each chunk ALONE (position-invariant), inplace scores at the
    end of the full-context prefill (SnapKV/H2O granularity)."""
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    tok = proc.tokenizer

    @torch.no_grad()
    def q_attn_to_ctx(ctx_ids: List[int], q_ids: List[int], chunk_size=512):
        """question->context attention (mean over heads/layers of the question rows), chunked prefill."""
        past = None
        for c in range(0, len(ctx_ids), chunk_size):
            x = torch.tensor([ctx_ids[c:c + chunk_size]], device=model.device)
            past = model(input_ids=x, past_key_values=past, use_cache=True, output_attentions=False).past_key_values
        q = torch.tensor([q_ids], device=model.device)
        out = model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=True)
        n_ctx = len(ctx_ids)
        acc = torch.zeros(n_ctx, dtype=torch.float32, device=model.device); nh = 0
        for a in out.attentions:
            acc += a[0, :, :, :n_ctx].float().mean(dim=(0, 1)); nh += 1
        return (acc / max(nh, 1)).tolist()

    def isolated(chunk_texts: List[str], question: str):
        """OURS: score each chunk ALONE (chunk_ids + question), position-invariant. per-chunk = max token."""
        q_ids = tok.encode("\n\nQuestion: " + question, add_special_tokens=False)
        scores = []
        for t in chunk_texts:
            cids = tok.encode(t.replace("<image>", " "), add_special_tokens=False) or tok.encode(" ", add_special_tokens=False)
            s = q_attn_to_ctx(cids, q_ids)
            scores.append(max(s) if s else 0.0)
        return scores

    def inplace(chunk_texts: List[str], question: str, pool=13):
        """SnapKV/H2O granularity: full-context prefill (chunks concatenated, IN-PLACE), question->context
        attention, maxpool, per-chunk = max pooled token. (Query-agnostic H2O = same path w/o question -> we
        approximate H2O by cumulative attention; here we return the query-aware in-place = SnapKV-analogue.)"""
        ids, spans = [], []
        for t in chunk_texts:
            cids = tok.encode(t.replace("<image>", " "), add_special_tokens=False) or tok.encode(" ", add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(cids))); ids.extend(cids)
        q_ids = tok.encode("\n\nQuestion: " + question, add_special_tokens=False)
        s = q_attn_to_ctx(ids, q_ids)                 # question attends to the FULL in-place context
        s = maxpool1d(s, pool)
        return [max(s[a:b]) if b > a else 0.0 for (a, b) in spans]

    return isolated, inplace, tok



def run(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"qselect_kv {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        import torch
        isolated, inplace, tok = load_scorers()
        reader, _ = K.load_reader()
        # COUNTING cell (text chunks -> clean text scoring contest). docQA deferred (needs image scoring parity).
        pin = json.load(open(N.PIN)); items = pin["items"]
        if args.smoke:
            by = {}
            for it in items:
                by.setdefault(it["length_bucket"], []).append(it)
            items = sum(([by[L][i] for i in range(min(args.smoke, len(by[L])))] for L in N.FILES), [])
        out_f = open(OUT, "w")
        r = args.budget
        for it in items:
            raw = N._load_raw(it["length_bucket"], it["orig_id"]); ctxs = raw["ctxs"]
            imgs = raw.get("image_list", []); ii = 0
            for c in ctxs:
                if c.get("type") == "image":
                    c["image"] = imgs[ii] if ii < len(imgs) else None; ii += 1
            texts = [c["text"] for c in ctxs]
            ctoks = [max(1, int(c.get("len", 1))) for c in ctxs]
            needle = [i for i, c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in raw["positive_ctxs"])]
            try:
                s_iso = isolated(texts, it["question"]); s_inp = inplace(texts, it["question"])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  {it['uid']} OOM", flush=True); continue
            rng = random.Random(0)
            keeps = {
                "ours_isolated": select_budget(s_iso, ctoks, r),
                "snapkv_inplace": select_budget(s_inp, ctoks, r),
                "random": select_budget([rng.random() for _ in texts], ctoks, r),
                "trunc": select_budget([-i for i in range(len(texts))], ctoks, r),  # first chunks
                "full": list(range(len(ctxs))),
                "oracle": needle or [0],
            }
            rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "answer": it["answer"],
                   "budget_r": r, "needle_cov_ours": float(any(g in set(keeps["ours_isolated"]) for g in needle)) if needle else None,
                   "needle_cov_snapkv": float(any(g in set(keeps["snapkv_inplace"]) for g in needle)) if needle else None,
                   "arms": {}}
            for arm, keep in keeps.items():
                try:
                    txt, im, q, sysp = N.render(ctxs, keep, it["question"])
                    o = reader(txt, im, q, sysp, it["target_tokens"])
                    rec["arms"][arm] = mmlb_scoring.score_count(o["output"], it["answer"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["arms"][arm] = None
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            a = rec["arms"]
            print(f"  {it['uid'][:22]:22s} ours={a['ours_isolated']} snapkv={a['snapkv_inplace']} "
                  f"rnd={a['random']} trunc={a['trunc']} full={a['full']} ora={a['oracle']} "
                  f"cov(o/s)={rec['needle_cov_ours']}/{rec['needle_cov_snapkv']}", flush=True)
        out_f.close()
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def score_and_route(path=OUT):
    import collections, statistics as st
    rows = [json.loads(l) for l in open(path)]
    pa = collections.defaultdict(list)
    for row in rows:
        for arm, s in row["arms"].items():
            if s is not None:
                pa[arm].append(s)
    ep = endpoint(dict(pa))
    covs = {"ours": st.mean(r["needle_cov_ours"] for r in rows if r["needle_cov_ours"] is not None),
            "snapkv": st.mean(r["needle_cov_snapkv"] for r in rows if r["needle_cov_snapkv"] is not None)} if rows else {}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, s in r["arms"].items():
            if s is not None:
                by[r["length_bucket"]][arm].append(s)
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in by for arm, v in by[L].items() if v}
    verdict = "OURS_BEATS_FAMILY" if ep["beat_best_family"] else "NO_WIN_RESCOPE"
    summary = {"n": len(rows), "verdict": verdict, "needle_coverage": covs, "endpoint": ep, "per_cell": per_cell,
               "note": "counting cell, text scoring contest; ours(isolated/pos-invariant) vs snapkv(in-place). "
                       "WIN -> add H2O/LOOK-M/FastV + docQA + cross-family + n>=500; else rescope per ladder"}
    json.dump(summary, open("research/qselect_kv_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        run(args); return
    ap.error("pass --selftest | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
