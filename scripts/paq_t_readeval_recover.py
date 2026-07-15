#!/usr/bin/env python
"""paq_t_readeval_recover — resolve the read-eval missingness BLOCK (Sol result review): the 31 OOM-missing
paq_t queries (6 big docs, 53-76pp) are INFORMATIVE (their cached ColQwen2 acc 0.62 >> complete-case 0.51/0.32),
so complete-case NI is optimistically biased. This scores ONLY those 6 recoverable docs (cached ColQwen2 exists)
at an ADAPTIVELY-fitting lower resolution (they OOM'd at tt=6000; drop tt until the vision encoder fits ->
CONSERVATIVE for paq_t: lower scoring res = worse selection), reads top-b + hiresmean via the SAME reader/render/
scoring, and writes recovered acc rows. A combined verdict (paired complete-case UNION recovered) then tests
whether NI survives FULL coverage. Head = 21_11 (global-best; leak-free since these docs were OUTSIDE the
head-selection CV folds).

Usage: python scripts/paq_t_readeval_recover.py [--tts 4000,3000,2000] | --verdict
"""
from __future__ import annotations
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import kg1_screen as K
import mmlb_scoring
import paq as P
import paq_t_gate as G
import paq_t_readeval as R
import qselect_kv as Q

HEAD = (21, 11)                       # global-best head; leak-free for docs outside the CV folds
RECOVER_ACC = "research/paq_t_readeval_recover_acc.jsonl"
COMBINED_VERDICT = "research/paq_t_readeval_combined_verdict.json"


def recoverable_docs():
    meta = json.load(open(R.SCORES_OUT)); fp = R.scores_fingerprint(meta)
    A = {(r["cell"], r["doc_name"], r["qi"]) for r in (json.loads(l) for l in open(R.ACC_OUT)) if r.get("fp") == fp and r.get("paq_t") is not None}
    res = {(r["cell"], r["doc_name"], r["qi"]): r for r in (json.loads(l) for l in open(R.RESULTS)) if r["cell"] != "counting"}
    pin = json.load(open(R.PIN))
    docn = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}
    rf = lambda k: (k in res) and (res[k]["by_b"].get("0.05", {}).get("acc", {}).get("retrieval_fresh") is not None)
    recdocs = collections.OrderedDict()
    for d in pin["docs"]:
        for qi in range(len(d["queries"])):
            k = (d["cell"], d["doc_name"], qi)
            if rf(k) and k not in A:
                recdocs.setdefault((d["cell"], d["doc_name"]), docn[(d["cell"], d["doc_name"])])
    return list(recdocs.values())


def score_and_read(tts):
    import torch
    docs = recoverable_docs()
    print(f"[recover] {len(docs)} recoverable docs; head={HEAD[0]}_{HEAD[1]}; tt ladder {tts}", flush=True)
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_t_recover {os.getpid()} {time.time()}\n")
    try:
        # ── Phase A: score (eager) at an adaptively-fitting tt, head 21_11 raw + all-layer mean ──
        model, proc = P._load_model_eager()
        img_tok = model.config.image_token_id
        mods = P._find_decoder_attn(model); L = HEAD[0]
        cap = {"runs": None, "mode": "off", "scores": {}}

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
        sel = []
        for d in docs:
            pages = d["page_images"]; n = len(pages); done = False
            for tt in tts:
                try:
                    enc = P._coarse_content(proc, model, pages, page_tokens=256, target_total=tt)
                    ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
                    assert len(runs) == n
                    with torch.no_grad():
                        past = model(**enc, use_cache=True, output_attentions=False).past_key_values
                    done = True; break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f"  [A] {d['doc_name'][:20]} prefill-OOM at tt={tt}, dropping", flush=True)
            if not done:
                print(f"  [A] {d['doc_name'][:20]} UNRECOVERABLE (OOM at all tt)", flush=True); continue
            cap["runs"] = runs
            for qi, qq in enumerate(d["queries"]):
                q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
                cap["scores"] = {}; cap["mode"] = "qt"
                with torch.no_grad():
                    model(input_ids=torch.tensor([q_ids], device=model.device), past_key_values=past,
                          use_cache=True, output_attentions=False)
                cap["mode"] = "off"; past.crop(n_ctx)
                if L not in cap["scores"]:
                    continue
                meanacc = None
                for li, pg in cap["scores"].items():
                    m = pg.mean(dim=0); meanacc = m if meanacc is None else meanacc + m
                sel.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n, "tt": tt,
                            "gold": qq["gold_page_indices"], "head_scores": cap["scores"][L][HEAD[1]].tolist(),
                            "meanagg": (meanacc / max(1, len(cap["scores"]))).tolist()})
            print(f"  [A] {d['cell']}/{d['doc_name'][:18]:18s} n={n} scored at tt={tt}", flush=True)
        for h in handles:
            h.remove()
        del model; torch.cuda.empty_cache()
        # ── Phase B: read (sdpa) ──
        reader, _ = K.load_reader()
        pin = json.load(open(R.PIN)); docmeta = {(d["cell"], d["doc_name"]): d for d in pin["docs"]}
        out_f = open(RECOVER_ACC, "w")

        def rd(item, keep):
            txt, imgs, q, sysp = K.render_context(item, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)
        for s in sel:
            d = docmeta[(s["cell"], s["doc_name"])]; qq = d["queries"][s["qi"]]; n = s["n_pages"]; ptoks = [1] * n
            item = {"task": "docqa", "orig_id": s["doc_name"], "doc_name": s["doc_name"], "question": qq["question"],
                    "answer": qq["answer"], "answer_format": qq["answer_format"],
                    "gold": {"gold_page_indices": qq["gold_page_indices"]},
                    "context_spec": {"page_images": d["page_images"], "n_pages": n}, "target_tokens": d["target_tokens"]}
            keep = Q.select_budget(s["head_scores"], ptoks, R.B_STAR)
            keepm = Q.select_budget(s["meanagg"], ptoks, R.B_STAR)
            rec = {"cell": s["cell"], "doc_name": s["doc_name"], "qi": s["qi"], "tt": s["tt"], "head_used": f"{HEAD[0]}_{HEAD[1]}",
                   "gold": s["gold"], "n_pages": n, "recovered": True}
            try:
                rec["paq_t"] = rd(item, keep)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rec["paq_t"] = None
            try:
                rec["paq_t_hiresmean"] = rd(item, keepm)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rec["paq_t_hiresmean"] = None
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            print(f"  [B] {s['cell'][:4]}/{s['doc_name'][:16]:16s} q{s['qi']} tt={s['tt']} paq_t={rec['paq_t']}", flush=True)
        out_f.close(); del reader; torch.cuda.empty_cache()
        print(f"[recover] wrote {RECOVER_ACC}", flush=True)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def combined_verdict():
    import statistics as st
    meta = json.load(open(R.SCORES_OUT)); fp = R.scores_fingerprint(meta)
    A = {(r["cell"], r["doc_name"], r["qi"]): r for r in (json.loads(l) for l in open(R.ACC_OUT)) if r.get("fp") == fp}
    rec = {(r["cell"], r["doc_name"], r["qi"]): r for r in (json.loads(l) for l in open(RECOVER_ACC))} if os.path.exists(RECOVER_ACC) else {}
    res = [r for r in (json.loads(l) for l in open(R.RESULTS)) if r["cell"] != "counting"]
    pin = json.load(open(R.PIN)); pin_q = collections.Counter(d["cell"] for d in pin["docs"] for _ in d["queries"])
    paired = []
    for r in res:
        k = (r["cell"], r["doc_name"], r["qi"]); rf = r["by_b"].get("0.05", {}).get("acc", {}).get("retrieval_fresh")
        a = A.get(k) or rec.get(k)
        if a is None or a.get("paq_t") is None or rf is None:
            continue
        paired.append({"cell": r["cell"], "doc_name": r["doc_name"], "paq_t": a["paq_t"], "retrieval_fresh": rf,
                       "recovered": bool(rec.get(k))})
    cells = sorted({p["cell"] for p in paired})
    cl = lambda rows, a, b: P.cluster_lb95([x for x in rows if x.get(a) is not None and x.get(b) is not None], a, b)
    am = lambda key, c: st.mean([p[key] for p in paired if p["cell"] == c])
    pooled = cl(paired, "paq_t", "retrieval_fresh")
    percell = {c: cl([p for p in paired if p["cell"] == c], "paq_t", "retrieval_fresh") for c in cells}
    n_q = {c: sum(1 for p in paired if p["cell"] == c) for c in cells}
    n_docs = {c: len({p["doc_name"] for p in paired if p["cell"] == c}) for c in cells}
    n_rec = {c: sum(1 for p in paired if p["cell"] == c and p["recovered"]) for c in cells}
    percell_lb = {c: percell[c]["lb95"] for c in cells}
    vd = R.classify(percell_lb, pooled["lb95"], n_q, n_docs)
    out = {"verdict_combined": vd, "coverage": {c: f"{n_q[c]}/{pin_q[c]} ({n_rec[c]} recovered)" for c in cells},
           "acc": {"paq_t": {c: am("paq_t", c) for c in cells}, "retrieval_fresh": {c: am("retrieval_fresh", c) for c in cells}},
           "per_cell": percell, "pooled_equalcell": pooled,
           "unpairable_remaining": pin_q["mmlongdoc"] - n_q.get("mmlongdoc", 0) - 0}
    json.dump(out, open(COMBINED_VERDICT, "w"), indent=2)
    print("=" * 96)
    print("PAQ-T READ-EVAL COMBINED VERDICT (complete-case UNION recovered; near-full coverage)")
    print("=" * 96)
    for c in cells:
        pc = percell[c]
        print(f"  {c:<12} n={n_q[c]}/{pin_q[c]} (+{n_rec[c]} rec)  paq_t={am('paq_t',c):.3f} ColQwen2={am('retrieval_fresh',c):.3f} "
              f"delta={pc['delta']:+.3f} LB95={pc['lb95']:+.3f} UB95={pc['ub95']:+.3f} "
              f"-> {'PASS' if pc['lb95']>-0.03 else 'FAIL'} margin; {'BEAT' if pc['lb95']>0 else 'not-beat'}")
    print(f"  POOLED(eq) delta={pooled['delta']:+.3f} LB95={pooled['lb95']:+.3f}")
    print(f"\n  COMBINED VERDICT: {vd}")
    print("=" * 96)
    print(f"[written] {COMBINED_VERDICT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default="4000,3000,2000")
    ap.add_argument("--verdict", action="store_true")
    args = ap.parse_args()
    if args.verdict:
        combined_verdict(); return
    tts = [int(x) for x in args.tts.split(",")]
    R.G._ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    score_and_read(tts)
    combined_verdict()


if __name__ == "__main__":
    main()
