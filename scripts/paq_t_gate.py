#!/usr/bin/env python
"""paq_t_gate — PAQ-T ZERO-SHOT recall gate (NO training/LoRA). Cheap-gate-first for the human's PAQ-T bet.

QUESTION: does (a) HIGHER-resolution question->page attention + (b) an EXPERT (layer,head) chosen by held-out-doc
CV close most of the zero-shot page-recall gap to ColQwen2 (fraction recall@b ~ 0.664/0.536 cached; the human's
reference 0.694/0.555)? If PAQ-T's held-out expert-head recall is within ~10pt of ColQwen2 -> VIABLE (LoRA
calibration might then flip the sign; CAPS: zero-shot best head ~= ColPali, LoRA ~+8). If still >~10pt below ->
PAQ-T DEAD, no LoRA.

SCORE-ONLY (no page reads / no reads-eval). Two changes vs current PAQ scoring:
  (a) higher tokens/page (default 256, was ~70; adaptive cap total via --target-total; watch OOM);
  (b) capture PER-(LAYER,HEAD) question->page attention (NOT mean-aggregated) -> a per-page score for every
      (layer,head); reduced IN-HOOK to recall@b per (layer,head) so peak memory = one layer's attention.

EXPERT-HEAD held-out CV (NO selection-on-test): per cell, split docs into 2 folds; pick the (layer,head) with
max gold-recall@b on the TRAIN fold, evaluate on the HELD-OUT fold; swap; pool held-out recalls. Also reports
(i) high-res MEAN-agg recall (isolates the resolution bump) and (ii) the cached current-coarse mean-agg recall
(baseline), so the gain is attributable to resolution vs expert-head. recall@b := fraction of gold pages in
top-b (= Q.needle_cov), b = round(0.05*n_pages); ColQwen2 recomputed the SAME way from cached scores.

Usage: `--selftest` | `--score [--smoke K] [--page-tokens 256] [--target-total 16000]` (GPU, writes recall JSON) |
       `--gate` (CPU, held-out CV + verdict) | `--run` (score+gate). Reuses paq.py eager hooks; frozen reader unused.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import socket
import statistics as st
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C1
import paq as P
import qselect_kv as Q

PIN = P.CONFIRM_PIN
RESULTS = P.OUT
RETR_SCORES = "research/paq_retrieval_scores.json"
SCORES_OUT = "research/paq_t_gate_scores.json"
COLQWEN_REF = {"longdocurl": 0.694, "mmlongdoc": 0.555}   # human's reference ColQwen2 recall@b


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── PURE (CPU-selftestable) ──
def b_pages(n: int, r: float = 0.05) -> int:
    return max(1, round(r * n))


def recall_at_b(scores: List[float], gold: List[int], n: int, r: float = 0.05) -> float:
    """Fraction of gold pages in the top-b by score (== Q.needle_cov of the top-b keep set)."""
    keep = Q.select_budget(scores, [1] * n, r)
    return Q.needle_cov(keep, gold) if gold else 1.0


def expert_head_cv(rows: List[Dict], seed: int = 0) -> Dict:
    """Held-out-doc CV per cell (2 folds): pick the (L,h) with max mean recall on the TRAIN fold, evaluate on
    the HELD-OUT fold; swap; pool held-out recalls. rows carry cell, doc_name, rec_lh={"L_h": recall}, meanagg."""
    by_cell = collections.defaultdict(list)
    for r in rows:
        by_cell[r["cell"]].append(r)
    out = {"per_cell": {}, "picked_heads": {}}
    cell_means = []
    for cell, crows in sorted(by_cell.items()):
        docs = sorted({r["doc_name"] for r in crows})
        rng = random.Random(seed); rng.shuffle(docs)
        half = len(docs) // 2
        folds = [set(docs[:half]), set(docs[half:])]
        heldout, picks = [], []
        for fi, fold in enumerate(folds):
            train = [r for r in crows if r["doc_name"] in folds[1 - fi]]
            test = [r for r in crows if r["doc_name"] in fold]
            if not train or not test:
                continue
            heads = list(train[0]["rec_lh"].keys())
            best = max(heads, key=lambda h: st.mean([r["rec_lh"][h] for r in train]))
            picks.append(best)
            heldout += [r["rec_lh"][best] for r in test]
        m = st.mean(heldout) if heldout else 0.0
        out["per_cell"][cell] = {"heldout_expert_recall": m, "n_q": len(heldout)}
        out["picked_heads"][cell] = picks
        cell_means.append(m)
    allq = []
    for cell, crows in by_cell.items():
        # micro pool: recompute held-out per query is already in per_cell; for micro use weighted by n_q
        pass
    micro = st.mean([r for cell in by_cell for r in [out["per_cell"][cell]["heldout_expert_recall"]]
                     for _ in range(out["per_cell"][cell]["n_q"])]) if rows else 0.0
    out["pooled_micro"] = micro
    out["pooled_equal_cell"] = st.mean(cell_means) if cell_means else 0.0
    return out


def selftest():
    assert b_pages(46) == 2 and b_pages(10) == 1 and b_pages(50) == 2
    assert recall_at_b([0.1, 0.9, 0.5], [1], 3, 0.34) == 1.0        # top-1 = page1 = gold
    assert recall_at_b([0.9, 0.1, 0.5], [1], 3, 0.34) == 0.0
    # expert-head CV: head "27_5" is globally best -> CV picks it -> held-out reflects its true recall; a head
    # that only spikes on specific docs must NOT inflate the held-out estimate.
    rows = []
    for d in range(8):
        for qi in range(3):
            good = 1.0 if (d % 1 == 0) else 0.0
            rows.append({"cell": "c1", "doc_name": f"d{d}", "meanagg": 0.4,
                         "rec_lh": {"27_5": 0.7, "3_1": 0.2, "spike": (1.0 if d < 2 else 0.0)}})
    cv = expert_head_cv(rows)
    assert all(p == "27_5" for ps in cv["picked_heads"].values() for p in ps), cv["picked_heads"]
    assert abs(cv["per_cell"]["c1"]["heldout_expert_recall"] - 0.7) < 1e-9
    print("paq_t_gate selftest: OK (b_pages round, recall@b, held-out expert-head CV no-selection-on-test)")


# ── GPU: high-res per-(layer,head) question->page recall capture ──
def score(smoke, page_tokens, target_total, r=0.05):
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_t_gate {os.getpid()} {time.time()}\n")
    try:
        model, proc = P._load_model_eager()
        img_tok = model.config.image_token_id
        mods = P._find_decoder_attn(model)                 # [(name, module)] in layer order
        nL = len(mods)
        cap = {"runs": None, "npages": 0, "mode": "off", "scores": {}}   # scores[layer] = (H, npages) cpu tensor

        def mk(li):
            def hook(module, inp, out):
                if cap["mode"] != "qt":
                    return
                a = None
                for o in (out if isinstance(out, (tuple, list)) else (out,)):
                    if torch.is_tensor(o) and o.dim() == 4:
                        a = o; break
                if a is None:
                    return
                qm = a[0].float().mean(dim=1)               # (H, k) mean over question rows
                runs = cap["runs"]
                pg = torch.stack([qm[:, s:e].mean(dim=1) for (s, e) in runs], dim=1)  # (H, npages)
                cap["scores"][li] = pg.cpu()
            return hook
        handles = [m.register_forward_hook(mk(i)) for i, (_, m) in enumerate(mods)]

        pin = json.load(open(PIN))
        docs = pin["docs"]
        if smoke:
            by = collections.defaultdict(list)
            for d in docs:
                by[d["cell"]].append(d)
            docs = sum(([by[c][i] for i in range(min(smoke, len(by[c])))] for c in sorted(by)), [])
        rows = []
        H = None
        for d in docs:
            pages = d["page_images"]; n = len(pages)
            try:
                enc = P._coarse_content(proc, model, pages, page_tokens=page_tokens, target_total=target_total)
                ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
                assert len(runs) == n, f"runs {len(runs)} != pages {n}"
                with torch.no_grad():
                    o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  {d['doc_name'][:24]} prefill-OOM skip", flush=True); continue
            cap["runs"] = runs; cap["npages"] = n
            for qi, qq in enumerate(d["queries"]):
                q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
                cap["scores"] = {}; cap["mode"] = "qt"
                try:
                    with torch.no_grad():
                        model(input_ids=torch.tensor([q_ids], device=model.device),
                              past_key_values=past, use_cache=True, output_attentions=False)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); cap["mode"] = "off"; past.crop(n_ctx)
                    print(f"  {d['doc_name']} q{qi} qOOM", flush=True); continue
                cap["mode"] = "off"
                past.crop(n_ctx)   # KV-CACHE FIX (transformers 5.x mutates DynamicCache in place): undo the
                #                    in-place question append so query qi+1 sees ONLY [context + its own question]
                gold = qq["gold_page_indices"]
                rec_lh = {}
                meanacc = torch.zeros(n)
                for li, pg in cap["scores"].items():        # pg: (H, npages)
                    H = pg.shape[0]
                    meanacc += pg.mean(dim=0)                # accumulate for the mean-agg-over-all-heads baseline
                    for h in range(H):
                        rec_lh[f"{li}_{h}"] = recall_at_b(pg[h].tolist(), gold, n, r)
                meanagg = recall_at_b((meanacc / max(1, len(cap["scores"]))).tolist(), gold, n, r)
                rows.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n,
                             "gold": gold, "rec_lh": rec_lh, "meanagg": meanagg})
            print(f"  {d['cell']}/{d['doc_name'][:20]:20s} n={n} q={len(d['queries'])} scored (pt={page_tokens})", flush=True)
        for h in handles:
            h.remove()
        del model; torch.cuda.empty_cache()
        meta = {"page_tokens": page_tokens, "target_total": target_total, "r": r, "n_heads": H, "n_layers": nL,
                "rows": rows}
        json.dump(meta, open(SCORES_OUT, "w"))
        print(f"[score] wrote {SCORES_OUT} ({len(rows)} queries, layers={nL} heads={H}, pt={page_tokens})", flush=True)
        return meta
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ── CPU: held-out CV + baselines + ColQwen2 comparison -> VERDICT ──
def gate():
    meta = json.load(open(SCORES_OUT)); rows = meta["rows"]; r = meta.get("r", 0.05)
    cells = sorted({x["cell"] for x in rows})
    # PAQ-T expert-head held-out CV
    cv = expert_head_cv(rows)
    # high-res mean-agg recall (isolates the resolution bump)
    hires_mean = {c: st.mean([x["meanagg"] for x in rows if x["cell"] == c]) for c in cells}
    # current-coarse mean-agg recall (baseline) from cached paq_results.jsonl
    cache = [json.loads(l) for l in open(RESULTS) if json.loads(l)["cell"] != "counting"]
    coarse = collections.defaultdict(list)
    for x in cache:
        v = x["by_b"].get("0.05", {}).get("gold_recall", {}).get("paq")
        if v is not None:
            coarse[x["cell"]].append(v)
    coarse_mean = {c: st.mean(v) for c, v in coarse.items()}
    # ColQwen2 recall@b recomputed the SAME way from cached scores (apples-to-apples)
    retr = json.load(open(RETR_SCORES))["perq"]
    goldn = {(x["cell"], x["doc_name"], x["qi"]): (x["gold"], x["n_pages"]) for x in cache}
    colq = collections.defaultdict(list)
    for key, sc in retr.items():
        c, dn, qi = key.split("|"); k = (c, dn, int(qi))
        if k in goldn and "retrieval_fresh" in sc:
            gold, n = goldn[k]
            colq[c].append(recall_at_b(sc["retrieval_fresh"], gold, n, r))
    colq_mean = {c: st.mean(v) for c, v in colq.items()}
    # global best (L,h) diagnostic (selection-on-all -> optimistic; NOT the gate)
    heads = rows[0]["rec_lh"].keys()
    glob = {c: max(heads, key=lambda h: st.mean([x["rec_lh"][h] for x in rows if x["cell"] == c])) for c in cells}

    print("=" * 96)
    print(f"PAQ-T ZERO-SHOT RECALL GATE  (recall@b, b=round({r}*n); page_tokens={meta['page_tokens']}, "
          f"layers={meta['n_layers']} heads={meta['n_heads']}, n={len(rows)})")
    print("=" * 96)
    hdr = f"  {'cell':<12}{'coarse-mean':>13}{'hires-mean':>12}{'expert-HELDOUT':>16}{'ColQwen2':>10}{'ColQ-ref':>10}{'gap(pt)':>9}"
    print(hdr)
    verdicts = {}
    for c in cells:
        exp = cv["per_cell"][c]["heldout_expert_recall"]
        cq = colq_mean.get(c, 0.0)
        gap = 100 * (cq - exp)
        verdicts[c] = gap
        print(f"  {c:<12}{coarse_mean.get(c, 0):>13.3f}{hires_mean.get(c, 0):>12.3f}{exp:>16.3f}"
              f"{cq:>10.3f}{COLQWEN_REF.get(c, float('nan')):>10.3f}{gap:>9.1f}")
    exp_pool = cv["pooled_equal_cell"]
    cq_pool = st.mean(list(colq_mean.values())) if colq_mean else 0.0
    gap_pool = 100 * (cq_pool - exp_pool)
    print(f"  {'POOLED(eqcell)':<12}{st.mean(list(coarse_mean.values())):>13.3f}{st.mean(list(hires_mean.values())):>12.3f}"
          f"{exp_pool:>16.3f}{cq_pool:>10.3f}{'':>10}{gap_pool:>9.1f}")
    print(f"\n  picked expert heads (layer_head) per fold: {cv['picked_heads']}")
    print(f"  global-best head per cell (diagnostic, selection-on-all): {glob}")
    worst_gap = max(verdicts.values()) if verdicts else 99
    verdict = "PAQ_T_VIABLE" if worst_gap <= 10.0 else "PAQ_T_DEAD"
    print(f"\n  VERDICT: {verdict}  (worst per-cell gap to ColQwen2 = {worst_gap:.1f} pt; VIABLE if <= ~10pt)")
    print("  Attribution: expert-HELDOUT vs hires-mean = expert-head gain; hires-mean vs coarse-mean = resolution gain.")
    print(f"  If VIABLE -> LoRA calibration may flip the sign (CAPS ~+8). If DEAD -> no LoRA.")
    print("=" * 96)
    out = {"verdict": verdict, "worst_gap_pt": worst_gap, "cv": cv, "hires_mean": hires_mean,
           "coarse_mean": coarse_mean, "colqwen2_recall_inharness": colq_mean, "colqwen2_ref": COLQWEN_REF,
           "global_best_head": glob, "meta": {k: meta[k] for k in ("page_tokens", "target_total", "r", "n_heads", "n_layers")}}
    json.dump(out, open("research/paq_t_gate_verdict.json", "w"), indent=2)
    print("[written] research/paq_t_gate_verdict.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--page-tokens", type=int, default=256, dest="page_tokens")
    ap.add_argument("--target-total", type=int, default=16000, dest="target_total")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score or args.run:
        score(args.smoke, args.page_tokens, args.target_total)
        if args.run and not args.smoke:
            gate()
        return
    if args.gate:
        gate(); return
    ap.error("pass --selftest | --score [--smoke K] | --gate | --run")


if __name__ == "__main__":
    main()
