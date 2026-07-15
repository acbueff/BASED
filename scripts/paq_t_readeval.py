#!/usr/bin/env python
"""paq_t_readeval — PAQ-T ACCURACY read-eval. Does the RECALL parity found by paq_t_gate (VIABLE: a CV-selected
expert (layer,head) reaches ColQwen2's page-selection recall) translate into ANSWER-ACCURACY non-inferiority vs a
deployable SOTA retriever (ColQwen2-fresh)?

CLAIM SCOPE (folded from cross-family build review, Sol MAJOR-5): this is NOT "zero-shot". The expert head is
selected by held-out-DOC CV on the SAME benchmarks' gold page-recall (cross-fitted -> no row-level leakage, but
BENCHMARK-SUPERVISED model selection). A positive here is cross-validated/exploratory; a fully clean test would
select heads on OFF-benchmark dev docs and evaluate on untouched docs (CAPS-style). We report it as such.

DESIGN (no re-selection, no selection-on-test):
  * Uses the FROZEN expert heads from paq_t_gate_verdict.json, PINNED to the recall gate's OWN scored doc->fold
    universe (paq_t_gate_scores.json). fold_head_map ASSERTS the head recomputed on each train fold == the frozen
    pick, so any doc-set drift is caught, not silently tolerated (review BLOCKER-2). Each query is READ with the
    head trained on the DISJOINT fold.
  * KV-CACHE FIX (review BLOCKER-1): transformers 5.x mutates the retained DynamicCache in place; every question
    preview is followed by past.crop(n_ctx) so query qi sees ONLY [context + its own question] (no q0..q_{i-1}
    pollution). Same fix applied to paq_t_gate.py; the recall gate is REGENERATED clean before this runs.
  * Compares PAIRED, complete-case, vs the CACHED retrieval_fresh (ColQwen2) answer accuracy in paq_results.jsonl
    (SAME sdpa reader, render, budget as paq_retrieval_arms.py -> ONLY the top-b pages differ). Doc-cluster
    bootstrap = paq.cluster_lb95.

PREDECLARED BARS (freeze BEFORE the GPU run; b=0.05, where PAQ lost to ColQwen2 by ~10pt):
  Power floors: BOTH cells {longdocurl,mmlongdoc} present, each >= Q_FLOOR queries and D_FLOOR docs, else
    INSUFFICIENT_POWER (review BLOCKER-3).
  Primary GATE (Sol non-inferiority bar (a)): PAQ_T_ACC_NONINFERIOR iff BOTH cells LB95(paq_t - retrieval_fresh)
    > -0.03 (doc-cluster, two-sided-95% lower bound). BEATS iff pooled(eq-cell) AND both per-cell LB95 > 0.
    Else PAQ_T_ACC_INFERIOR (recall parity does NOT buy accuracy -> below-page E2/PAQ-KV).
  Missingness (review BLOCKER-4): per-cell n_missing vs the pin universe + an ADVERSARIAL per-cell worst-case
    delta (missing imputed paq_t=0/retrieval=1). A positive verdict is annotated FRAGILE if worst-case flips it.
  Diagnostic arm paq_t_hiresmean (hires mean over ALL layers, matching the recall gate) isolates the expert-head
    accuracy lever.

PHASES (paq.run pattern; eager scorer freed before sdpa reader; .haste_gpu.lock):
  A --score : GPU eager scorer, hires prefill (tt=6000, pt=256) + crop-per-query -> raw page scores for the union
     of frozen picked heads + all-layer mean-agg. -> research/paq_t_readeval_scores.json
  B --read  : GPU sdpa reader; gate-pinned fold->head; top-b select + K.render_context + mmlb_scoring. Per-row
     flush + fingerprint-guarded RESUME (rejects stale/smoke rows). -> research/paq_t_readeval_acc.jsonl
     (--smoke writes to a SEPARATE .smoke file so it can NEVER contaminate the full run, review BLOCKER-2.)
  C --verdict : CPU paired complete-case; per-cell+pooled cluster_lb95; power floors; missingness sensitivity;
     attribution; provenance. -> research/paq_t_readeval_verdict.json

Usage: --selftest | --score [--smoke K] | --read [--smoke K] | --verdict | --run
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import statistics as st
import sys
import time
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import kg1_screen as K
import mmlb_scoring
import paq as P
import paq_t_gate as G
import qselect_kv as Q

PIN = P.CONFIRM_PIN
RESULTS = P.OUT
GATE_VERDICT = "research/paq_t_gate_verdict.json"
GATE_SCORES = "research/paq_t_gate_scores.json"
SCORES_OUT = "research/paq_t_readeval_scores.json"
ACC_OUT = "research/paq_t_readeval_acc.jsonl"
ACC_META = "research/paq_t_readeval_acc.meta.json"
VERDICT_OUT = "research/paq_t_readeval_verdict.json"

B_STAR = 0.05
FOLD_SEED = 0
NONINF_MARGIN = -0.03
EXPECTED_CELLS = ("longdocurl", "mmlongdoc")
Q_FLOOR = 150          # per-cell paired-query floor (expected ~430); below -> INSUFFICIENT_POWER
D_FLOOR = 15           # per-cell doc floor (expected ~38)


# ── PURE (CPU-selftestable) ──
def load_picked_heads(path: str = GATE_VERDICT) -> Dict[str, List[str]]:
    return json.load(open(path))["cv"]["picked_heads"]


def candidate_heads(picked: Dict[str, List[str]]) -> Set[Tuple[int, int]]:
    return {(int(h.split("_")[0]), int(h.split("_")[1])) for hs in picked.values() for h in hs}


def _split(docs_scored: List[str], seed: int) -> List[Set[str]]:
    docs = sorted(set(docs_scored))
    rng = random.Random(seed); rng.shuffle(docs)
    half = len(docs) // 2
    return [set(docs[:half]), set(docs[half:])]


def fold_head_map(gate_rows: List[Dict], picked: Dict[str, List[str]], seed: int = FOLD_SEED,
                  assert_picks: bool = True) -> Dict[Tuple[str, str], str]:
    """PINNED to the recall gate's OWN scored doc universe (gate_rows carry cell, doc_name, rec_lh). Reproduces
    expert_head_cv's seed split; fold0 docs -> picked[cell][0] (trained on fold1). If assert_picks, RECOMPUTES the
    best head on each train fold from gate rec_lh and asserts == the frozen pick (catches drift). Returns
    {(cell,doc): head}."""
    by_cell = collections.defaultdict(list)
    for r in gate_rows:
        by_cell[r["cell"]].append(r)
    out: Dict[Tuple[str, str], str] = {}
    for cell, crows in by_cell.items():
        heads = picked.get(cell)
        if not heads or len(heads) < 2:
            continue
        docs = sorted({r["doc_name"] for r in crows})
        folds = _split(docs, seed)
        for fi, fold in enumerate(folds):
            if assert_picks:
                train = [r for r in crows if r["doc_name"] in folds[1 - fi]]
                if train:
                    hh = list(train[0]["rec_lh"].keys())
                    best = max(hh, key=lambda h: st.mean([r["rec_lh"][h] for r in train]))
                    assert best == heads[fi], (
                        f"fold-drift: cell={cell} fold{fi} recomputed best={best} != frozen {heads[fi]}")
            for dn in fold:
                out[(cell, dn)] = heads[fi]
    return out


def scores_fingerprint(meta: Dict) -> str:
    """Identity of a Phase-A scores file: picked heads + fold seed + hires config + sorted query keys."""
    keys = sorted(f"{r['cell']}|{r['doc_name']}|{r['qi']}" for r in meta["rows"])
    payload = json.dumps({"picked_heads": meta.get("picked_heads"), "fold_seed": meta.get("fold_seed"),
                          "target_total": meta.get("target_total"), "page_tokens": meta.get("page_tokens"),
                          "b": meta.get("b"), "keys": keys}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def classify(percell_lb95: Dict[str, float], pooled_lb95: float, n_q: Dict[str, int], n_docs: Dict[str, int],
             margin: float = NONINF_MARGIN) -> str:
    """Pre-registered verdict tree with power floors + BOTH-cell enforcement."""
    if set(percell_lb95) != set(EXPECTED_CELLS):
        return "INSUFFICIENT_POWER_MISSING_CELL"
    if any(n_q.get(c, 0) < Q_FLOOR or n_docs.get(c, 0) < D_FLOOR for c in EXPECTED_CELLS):
        return "INSUFFICIENT_POWER"
    noninf = all(percell_lb95[c] > margin for c in EXPECTED_CELLS)
    beats = pooled_lb95 > 0 and all(percell_lb95[c] > 0 for c in EXPECTED_CELLS)
    if beats:
        return "PAQ_T_ACC_BEATS"
    if noninf:
        return "PAQ_T_ACC_NONINFERIOR"
    return "PAQ_T_ACC_INFERIOR"


def selftest():
    picked = {"longdocurl": ["21_10", "18_15"], "mmlongdoc": ["20_15", "21_10"]}
    assert candidate_heads(picked) == {(21, 10), (18, 15), (20, 15)}
    # deterministic split
    assert _split(["d0", "d1", "d2", "d3"], 0) == _split(["d3", "d1", "d0", "d2"], 0)
    # fold_head_map disjoint assignment + pick assertion on synthetic gate rows
    grows = []
    for d in range(8):
        f_is_A = d < 4                                   # docs d0..d3 = fold-ish A
        for qi in range(3):
            grows.append({"cell": "c", "doc_name": f"d{d}",
                          "rec_lh": {"hA": 0.9, "hB": 0.1}})   # hA globally best -> both folds pick hA
    fm = fold_head_map(grows, {"c": ["hA", "hA"]})
    assert len(fm) == 8 and set(fm.values()) == {"hA"}
    try:
        fold_head_map(grows, {"c": ["hB", "hA"]})        # frozen pick hB disagrees with recomputed hA -> assert
        raise AssertionError("expected fold-drift assertion")
    except AssertionError as e:
        assert "fold-drift" in str(e), e
    # verdict tree: floors + both cells
    ok_q = {"longdocurl": 400, "mmlongdoc": 400}; ok_d = {"longdocurl": 38, "mmlongdoc": 38}
    assert classify({"longdocurl": 0.01, "mmlongdoc": 0.02}, 0.015, ok_q, ok_d) == "PAQ_T_ACC_BEATS"
    assert classify({"longdocurl": -0.01, "mmlongdoc": 0.02}, 0.005, ok_q, ok_d) == "PAQ_T_ACC_NONINFERIOR"
    assert classify({"longdocurl": -0.01, "mmlongdoc": 0.02}, -0.001, ok_q, ok_d) == "PAQ_T_ACC_NONINFERIOR"
    assert classify({"longdocurl": -0.05, "mmlongdoc": 0.02}, 0.0, ok_q, ok_d) == "PAQ_T_ACC_INFERIOR"
    assert classify({"longdocurl": 0.01}, 0.01, ok_q, ok_d) == "INSUFFICIENT_POWER_MISSING_CELL"
    assert classify({"longdocurl": 0.01, "mmlongdoc": 0.02}, 0.01, {"longdocurl": 10, "mmlongdoc": 400}, ok_d) == "INSUFFICIENT_POWER"
    assert Q.select_budget([0.1, 0.9, 0.5, 0.2], [1, 1, 1, 1], 0.5) == [1, 2]
    # real-file consistency (if present): fold map builds + asserts against the frozen gate
    if os.path.exists(GATE_SCORES) and os.path.exists(GATE_VERDICT):
        gm = json.load(open(GATE_SCORES))
        fm = fold_head_map(gm["rows"], load_picked_heads())
        assert fm, "empty gate fold map"
    print("paq_t_readeval selftest: OK (heads, split, fold-map assert, verdict floors/both-cells/tree)")


# ── GPU Phase A: hires per-(layer,head) raw page scores + all-layer mean-agg (crop-per-query) ──
def score(smoke: int, page_tokens: int = 256, target_total: int = 6000):
    G._ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    picked = load_picked_heads()
    cands = candidate_heads(picked)
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_t_readeval {os.getpid()} {time.time()}\n")
    try:
        model, proc = P._load_model_eager()
        img_tok = model.config.image_token_id
        mods = P._find_decoder_attn(model)
        nL = len(mods)
        cap = {"runs": None, "mode": "off", "scores": {}}          # scores[layer] = (H,npages) cpu (ALL layers)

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
                qm = a[0].float().mean(dim=1)
                cap["scores"][li] = torch.stack([qm[:, s:e].mean(dim=1) for (s, e) in cap["runs"]], dim=1).cpu()
            return hook
        handles = [m.register_forward_hook(mk(i)) for i, (_, m) in enumerate(mods)]

        pin = json.load(open(PIN))
        docs = pin["docs"]
        if smoke:
            by = collections.defaultdict(list)
            for d in docs:
                by[d["cell"]].append(d)
            docs = sum(([by[c][i] for i in range(min(smoke, len(by[c])))] for c in sorted(by)), [])
        rows: List[Dict] = []
        for d in docs:
            pages = d["page_images"]; n = len(pages)
            try:
                enc = P._coarse_content(proc, model, pages, page_tokens=page_tokens, target_total=target_total)
                ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
                assert len(runs) == n, f"runs {len(runs)} != pages {n}"
                with torch.no_grad():
                    o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [A] {d['doc_name'][:24]} prefill-OOM skip", flush=True); continue
            cap["runs"] = runs
            for qi, qq in enumerate(d["queries"]):
                q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
                cap["scores"] = {}; cap["mode"] = "qt"
                try:
                    with torch.no_grad():
                        model(input_ids=torch.tensor([q_ids], device=model.device),
                              past_key_values=past, use_cache=True, output_attentions=False)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); cap["mode"] = "off"; past.crop(n_ctx)
                    print(f"  [A] {d['doc_name']} q{qi} qOOM", flush=True); continue
                cap["mode"] = "off"
                past.crop(n_ctx)                                   # KV-CACHE FIX: undo the in-place question append
                if not cap["scores"]:
                    continue
                meanacc = None
                for li, pg in cap["scores"].items():               # mean over ALL layers (matches recall gate)
                    m = pg.mean(dim=0); meanacc = m if meanacc is None else meanacc + m
                meanagg = (meanacc / max(1, len(cap["scores"]))).tolist()
                raw = {f"{L}_{h}": cap["scores"][L][h].tolist() for (L, h) in cands if L in cap["scores"]}
                rows.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n,
                             "gold": qq["gold_page_indices"], "raw": raw, "meanagg": meanagg})
            print(f"  [A] {d['cell']}/{d['doc_name'][:20]:20s} n={n} q={len(d['queries'])} scored (pt={page_tokens})", flush=True)
        for hd in handles:
            hd.remove()
        del model; torch.cuda.empty_cache()
        out = {"page_tokens": page_tokens, "target_total": target_total, "b": B_STAR, "crop_fix": True,
               "picked_heads": picked, "fold_seed": FOLD_SEED, "n_layers": nL, "rows": rows}
        json.dump(out, open(SCORES_OUT, "w"))
        print(f"[A] wrote {SCORES_OUT} ({len(rows)} q, crop_fix=True, cands={sorted(f'{L}_{h}' for L,h in cands)})", flush=True)
        return out
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ── GPU Phase B: read top-b pages per arm, docqa-score. Fingerprint-guarded resume; smoke isolated. ──
def read(smoke: int = 0):
    import torch
    meta = json.load(open(SCORES_OUT)); srows = meta["rows"]; b = meta.get("b", B_STAR)
    fp = scores_fingerprint(meta)
    fmap = fold_head_map(json.load(open(GATE_SCORES))["rows"], meta["picked_heads"],
                         seed=meta.get("fold_seed", FOLD_SEED))
    pin = json.load(open(PIN))
    docmeta = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}

    acc_path = ACC_OUT + (".smoke" if smoke else "")            # smoke NEVER writes to the full-run file
    done: Set[Tuple[str, str, int]] = set()
    if not smoke and os.path.exists(ACC_META):
        prev = json.load(open(ACC_META))
        if prev.get("fingerprint") != fp:
            raise SystemExit(f"[read] STALE {ACC_OUT}: fingerprint {prev.get('fingerprint')} != {fp}. "
                             f"Remove {ACC_OUT}+{ACC_META} to rerun clean.")
    if os.path.exists(acc_path):
        for l in open(acc_path):
            try:
                r = json.loads(l)
                if r.get("fp") == fp:
                    done.add((r["cell"], r["doc_name"], r["qi"]))
            except Exception:
                pass
    if smoke:
        by = collections.defaultdict(list)
        for r in srows:
            by[r["cell"]].append(r)
        srows = sum(([by[c][i] for i in range(min(smoke, len(by[c])))] for c in sorted(by)), [])

    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_t_readeval-read {os.getpid()} {time.time()}\n")
    try:
        if not smoke:
            json.dump({"fingerprint": fp, "scores": SCORES_OUT}, open(ACC_META, "w"))
        reader, _ = K.load_reader()
        out_f = open(acc_path, "a")

        def do_read(item, keep):
            txt, imgs, q, sysp = K.render_context(item, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)

        for s in srows:
            key = (s["cell"], s["doc_name"], s["qi"])
            if key in done:
                continue
            d = docmeta.get((s["cell"], s["doc_name"]))
            head = fmap.get((s["cell"], s["doc_name"]))
            if d is None or head is None:                          # not in the gate's leak-free fold universe
                continue
            n = s["n_pages"]; ptoks = [1] * n
            qq = d["queries"][s["qi"]]
            item = {"task": "docqa", "orig_id": s["doc_name"], "doc_name": s["doc_name"],
                    "question": qq["question"], "answer": qq["answer"], "answer_format": qq["answer_format"],
                    "gold": {"gold_page_indices": qq["gold_page_indices"]},
                    "context_spec": {"page_images": d["page_images"], "n_pages": n},
                    "target_tokens": d["target_tokens"]}
            rec = {"cell": s["cell"], "doc_name": s["doc_name"], "qi": s["qi"], "n_pages": n, "fp": fp,
                   "gold": qq["gold_page_indices"], "head_used": head,
                   "paq_t": None, "paq_t_hiresmean": None, "keep_paq_t": None, "keep_meanagg": None}
            hs = s["raw"].get(head)
            if hs is not None:
                keep = Q.select_budget(hs, ptoks, b); rec["keep_paq_t"] = keep
                try:
                    rec["paq_t"] = do_read(item, keep)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f"  [B] {s['doc_name'][:18]} q{s['qi']} paq_t OOM", flush=True)
            mm = s.get("meanagg")
            if mm is not None:
                keepm = Q.select_budget(mm, ptoks, b); rec["keep_meanagg"] = keepm
                try:
                    rec["paq_t_hiresmean"] = do_read(item, keepm)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f"  [B] {s['doc_name'][:18]} q{s['qi']} meanagg OOM", flush=True)
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            print(f"  [B] {s['cell'][:4]}/{s['doc_name'][:16]:16s} q{s['qi']} head={head} "
                  f"paq_t={rec['paq_t']} hiresmean={rec['paq_t_hiresmean']}", flush=True)
        out_f.close()
        del reader; torch.cuda.empty_cache()
        print(f"[B] wrote/updated {acc_path} (fp={fp})", flush=True)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ── CPU Phase C: paired verdict ──
def _cl(rows, a, b):
    r2 = [x for x in rows if x.get(a) is not None and x.get(b) is not None]
    return P.cluster_lb95(r2, a, b) if r2 else None


def verdict():
    meta = json.load(open(SCORES_OUT)); fp = scores_fingerprint(meta)
    arows = [json.loads(l) for l in open(ACC_OUT)]
    stale = [r for r in arows if r.get("fp") != fp]
    if stale:
        print(f"[verdict] WARNING: dropping {len(stale)} acc rows with mismatched fingerprint")
    A = {(r["cell"], r["doc_name"], r["qi"]): r for r in arows if r.get("fp") == fp}
    res = [json.loads(l) for l in open(RESULTS)]
    res = [r for r in res if r["cell"] != "counting"]
    bs = f"{B_STAR}"
    pin = json.load(open(PIN))
    pin_q_per_cell = collections.Counter()
    for d in pin["docs"]:
        pin_q_per_cell[d["cell"]] += len(d["queries"])

    paired: List[Dict] = []
    for r in res:
        k = (r["cell"], r["doc_name"], r["qi"])
        acc = r["by_b"].get(bs, {}).get("acc", {})
        rf = acc.get("retrieval_fresh")
        a = A.get(k)
        if a is None or a.get("paq_t") is None or rf is None:
            continue
        paired.append({"cell": r["cell"], "doc_name": r["doc_name"],
                       "paq_t": a["paq_t"], "paq_t_hiresmean": a.get("paq_t_hiresmean"),
                       "retrieval_fresh": rf, "paq": acc.get("paq"),
                       "oracle": r.get("single", {}).get("oracle"), "full": r.get("single", {}).get("full")})
    cells = sorted({p["cell"] for p in paired})
    n_q = {c: sum(1 for p in paired if p["cell"] == c) for c in cells}
    n_docs = {c: len({p["doc_name"] for p in paired if p["cell"] == c}) for c in cells}
    accmean = lambda key: {c: (st.mean([p[key] for p in paired if p["cell"] == c and p[key] is not None])
                               if any(p["cell"] == c and p[key] is not None for p in paired) else None) for c in cells}

    pooled = _cl(paired, "paq_t", "retrieval_fresh")
    percell = {c: _cl([p for p in paired if p["cell"] == c], "paq_t", "retrieval_fresh") for c in cells}
    percell_lb = {c: percell[c]["lb95"] for c in cells if percell[c]}
    vd = classify(percell_lb, pooled["lb95"] if pooled else -1.0, n_q, n_docs)

    # per-cell missingness + adversarial worst-case point delta (missing imputed paq_t=0/retrieval=1)
    miss = {}
    for c in cells:
        pc = [p for p in paired if p["cell"] == c]
        base_sum = sum(p["paq_t"] - p["retrieval_fresh"] for p in pc)
        n_missing = pin_q_per_cell.get(c, 0) - len(pc)
        denom = len(pc) + max(0, n_missing)
        miss[c] = {"n_paired": len(pc), "pin_universe": pin_q_per_cell.get(c, 0), "n_missing": n_missing,
                   "point_delta": (base_sum / len(pc)) if pc else 0.0,
                   "worstcase_delta": ((base_sum - max(0, n_missing)) / denom) if denom else 0.0,
                   "bestcase_delta": ((base_sum + max(0, n_missing)) / denom) if denom else 0.0}
    ni_fragile = vd in ("PAQ_T_ACC_NONINFERIOR", "PAQ_T_ACC_BEATS") and any(
        miss[c]["worstcase_delta"] <= NONINF_MARGIN for c in EXPECTED_CELLS if c in miss)

    secondary = {
        "paq_t_vs_paq": _cl(paired, "paq_t", "paq"),
        "paq_t_vs_oracle": _cl(paired, "paq_t", "oracle"),
        "paq_t_vs_full": _cl(paired, "paq_t", "full"),
        "retrieval_fresh_vs_paq": _cl(paired, "retrieval_fresh", "paq"),
        "paq_t_vs_hiresmean": _cl(paired, "paq_t", "paq_t_hiresmean"),
        "hiresmean_vs_retrieval_fresh": _cl(paired, "paq_t_hiresmean", "retrieval_fresh"),
    }
    provenance = {"pin": PIN, "results": RESULTS, "scores_fp": fp, "gate_verdict": GATE_VERDICT,
                  "crop_fix": meta.get("crop_fix"), "n_stale_acc_dropped": len(stale),
                  "claim_scope": "cross-validated benchmark-supervised head selection (held-out doc CV; NOT zero-shot / off-benchmark dev)"}
    out = {
        "verdict": vd, "b": B_STAR, "margin": NONINF_MARGIN, "ni_fragile_to_missingness": ni_fragile,
        "power_floors": {"Q_FLOOR": Q_FLOOR, "D_FLOOR": D_FLOOR, "n_q": n_q, "n_docs": n_docs},
        "acc_means": {k: accmean(k) for k in ("paq_t", "retrieval_fresh", "paq", "paq_t_hiresmean", "oracle", "full")},
        "PRIMARY_paq_t_minus_retrieval_fresh": {"pooled_equalcell": pooled, "per_cell": percell},
        "secondary": secondary, "missingness": miss, "provenance": provenance,
        "picked_heads": load_picked_heads(),
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=2)

    print("=" * 104)
    print(f"PAQ-T ACCURACY READ-EVAL  (b={B_STAR}, paired complete-case, doc-cluster LB95; crop_fix={meta.get('crop_fix')})")
    print(f"  CLAIM SCOPE: cross-validated BENCHMARK-SUPERVISED head selection (NOT zero-shot).")
    print("=" * 104)
    print(f"  {'cell':<12}{'n_q':>6}{'paq_t':>9}{'ColQwen2':>10}{'delta':>9}{'LB95':>9}{'UB95':>9}{'paq':>8}{'oracle':>8}{'full':>8}")
    for c in cells:
        pc = percell[c]
        print(f"  {c:<12}{n_q[c]:>6}{accmean('paq_t')[c] or 0:>9.3f}{accmean('retrieval_fresh')[c] or 0:>10.3f}"
              f"{(pc['delta'] if pc else 0):>9.3f}{(pc['lb95'] if pc else 0):>9.3f}{(pc['ub95'] if pc else 0):>9.3f}"
              f"{(accmean('paq')[c] or 0):>8.3f}{(accmean('oracle')[c] or 0):>8.3f}{(accmean('full')[c] or 0):>8.3f}")
    if pooled:
        print(f"  {'POOLED(eq)':<12}{'':>6}{'':>9}{'':>10}{pooled['delta']:>9.3f}{pooled['lb95']:>9.3f}{pooled['ub95']:>9.3f}")
    print(f"\n  GATE (Sol bar a): non-inferior iff BOTH cells LB95 > {NONINF_MARGIN}")
    for c in cells:
        lb = percell_lb.get(c, -9)
        print(f"     {c}: LB95 = {lb:+.3f} -> {'PASS' if lb > NONINF_MARGIN else 'FAIL'} margin; {'BEAT' if lb > 0 else 'not-beat'}")
    for c in cells:
        m = miss[c]
        print(f"     {c} missingness: paired={m['n_paired']}/{m['pin_universe']} (miss {m['n_missing']}); "
              f"delta {m['point_delta']:+.3f} worstcase {m['worstcase_delta']:+.3f}")
    print(f"\n  Secondary: paq_t vs paq {secondary['paq_t_vs_paq']}")
    print(f"             paq_t vs hires-mean (expert-head lever) {secondary['paq_t_vs_hiresmean']}")
    print(f"             retrieval_fresh vs paq (reversal reconfirm) {secondary['retrieval_fresh_vs_paq']}")
    print(f"             paq_t vs oracle {secondary['paq_t_vs_oracle']} | vs full {secondary['paq_t_vs_full']}")
    print(f"\n  VERDICT: {vd}   (NI fragile to missingness: {ni_fragile})")
    print("=" * 104)
    print(f"[written] {VERDICT_OUT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--page-tokens", type=int, default=256, dest="page_tokens")
    ap.add_argument("--target-total", type=int, default=6000, dest="target_total")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.run:
        score(0, args.page_tokens, args.target_total); read(0); verdict(); return
    if args.score:
        score(args.smoke, args.page_tokens, args.target_total); return
    if args.read:
        read(args.smoke); return
    if args.verdict:
        verdict(); return
    ap.error("pass --selftest | --score [--smoke K] | --read [--smoke K] | --verdict | --run")


if __name__ == "__main__":
    main()
