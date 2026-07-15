#!/usr/bin/env python
"""paq_reversibility_crop_check — CROWN-JEWEL exposure check. The confirmatory REVERSIBILITY result
(LB95(paq - paq_stale) > 0, doc-cluster) was produced by paq.HookedBackend.query_scores, which reuses the
retained doc KV cache across a doc's queries WITHOUT cropping — so under transformers 5.x query qi saw
q0..q_{i-1} (KV-cache pollution; see paq_kvcrop_diag: pollution INFLATES page recall ~+0.05 and grows with qi).
Because paq (re-select) benefits from the growing pollution on every query while paq_stale (committed from the
first M queries) does not, the bug plausibly INFLATES the paq - paq_stale gap = reversibility.

This runs the reversibility isolation contrast on a SUBSET, scoring paq per query BOTH ways
(POLLUTED = original no-crop; CLEAN = past.crop(n_ctx) after each query) with the EXACT confirmatory coarse
settings (_coarse_content defaults 128 tok/page, target 3500), then reads+scores at b=GATE_R and reports
doc-cluster LB95(paq - paq_stale) and LB95(paq - gold_frequency_static) under each. NON-DESTRUCTIVE: writes
only to research/paq_revcrop_*.  If the CLEAN LB95(paq - paq_stale) stays > 0 with a similar point delta ->
reversibility is robust to the bug. If it shrinks toward/below 0 -> the frozen confirmatory is inflated and
must be re-run clean (human decision).

Usage: python scripts/paq_reversibility_crop_check.py [--docs 12]
"""
from __future__ import annotations
import argparse, collections, json, os, socket, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import kg1_screen as K
import mmlb_scoring
import paq as P
import qselect_kv as Q

PIN = P.CONFIRM_PIN
GATE_R = P.GATE_R
SEL_OUT = "research/paq_revcrop_sel.json"
ROWS_OUT = "research/paq_revcrop_rows.json"
VERDICT_OUT = "research/paq_revcrop_verdict.json"


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def score_subset(docs):
    import torch
    model, proc = P._load_model_eager()
    be = P.HookedBackend(model, lambda s: proc.tokenizer.encode(s, add_special_tokens=False), device=model.device)
    img_tok = model.config.image_token_id
    sel = []
    for d in docs:
        pages = d["page_images"]; n = len(pages)
        try:
            enc = P._coarse_content(proc, model, pages)          # confirmatory coarse settings (128/3500)
            ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
            assert len(runs) == n
        except Exception as e:
            print(f"  skip {d['doc_name'][:20]}: {e}", flush=True); continue
        q_id_list = [proc.tokenizer.encode("\n\nQuestion: " + q["question"], add_special_tokens=False) for q in d["queries"]]

        def paq_pass(crop):
            with torch.no_grad():
                past = model(**enc, use_cache=True, output_attentions=False).past_key_values
            outp = []
            for q_ids in q_id_list:
                try:
                    qs = be.query_scores(ids=None, q_ids=q_ids, past=past, n_ctx=n_ctx)
                    outp.append(P._query_units(qs["qtok"], runs, vision=True)["paq"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); outp.append(None)
                if crop:
                    past.crop(n_ctx)
            del past
            return outp

        paq_clean = paq_pass(crop=True)
        paq_poll = paq_pass(crop=False)
        if any(x is None for x in paq_clean) or any(x is None for x in paq_poll):
            print(f"  {d['doc_name'][:20]} had score-OOM; skip", flush=True); continue
        stale_clean = P.stale_paq(paq_clean); stale_poll = P.stale_paq(paq_poll)
        gold_static = P.gold_frequency(d["queries"], n)
        ptoks = [1] * n
        for qi, qq in enumerate(d["queries"]):
            keeps = {"paq_clean": Q.select_budget(paq_clean[qi], ptoks, GATE_R),
                     "paq_poll": Q.select_budget(paq_poll[qi], ptoks, GATE_R),
                     "paq_stale_clean": Q.select_budget(stale_clean, ptoks, GATE_R),
                     "paq_stale_poll": Q.select_budget(stale_poll, ptoks, GATE_R),
                     "gold_frequency_static": Q.select_budget(gold_static, ptoks, GATE_R)}
            sel.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n,
                        "gold": qq["gold_page_indices"], "keeps": keeps})
        print(f"  [A] {d['cell']}/{d['doc_name'][:18]:18s} n={n} q={len(q_id_list)} scored (clean+polluted)", flush=True)
    del model; torch.cuda.empty_cache()
    return sel


def read_subset(sel, pin):
    import torch
    reader, _ = K.load_reader()
    docmeta = {(dd["cell"], dd["doc_name"]): dd for dd in pin["docs"]}
    arms = ["paq_clean", "paq_poll", "paq_stale_clean", "paq_stale_poll", "gold_frequency_static"]
    rows = []
    for s in sel:
        d = docmeta[(s["cell"], s["doc_name"])]; qq = d["queries"][s["qi"]]
        item = {"task": "docqa", "orig_id": s["doc_name"], "doc_name": s["doc_name"],
                "question": qq["question"], "answer": qq["answer"], "answer_format": qq["answer_format"],
                "gold": {"gold_page_indices": qq["gold_page_indices"]},
                "context_spec": {"page_images": d["page_images"], "n_pages": s["n_pages"]},
                "target_tokens": d["target_tokens"]}

        def rd(keep):
            txt, imgs, q, sysp = K.render_context(item, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)
        rec = {"cell": s["cell"], "doc_name": s["doc_name"], "qi": s["qi"], "gold": s["gold"], "n_pages": s["n_pages"]}
        ok = True
        for a in arms:
            try:
                rec[a] = rd(s["keeps"][a])
                rec[a + "_rec"] = Q.needle_cov(s["keeps"][a], s["gold"])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rec[a] = None; ok = False
        if ok:
            rows.append(rec)
        json.dump(rows, open(ROWS_OUT, "w"))
        print(f"  [B] {s['cell'][:4]}/{s['doc_name'][:14]:14s} q{s['qi']} "
              f"paq_c={rec.get('paq_clean')} stale_c={rec.get('paq_stale_clean')} "
              f"paq_p={rec.get('paq_poll')} stale_p={rec.get('paq_stale_poll')}", flush=True)
    del reader; torch.cuda.empty_cache()
    return rows


def report(rows):
    import statistics as st
    cl = lambda a, b: P.cluster_lb95([r for r in rows if r.get(a) is not None and r.get(b) is not None], a, b)
    am = lambda k: st.mean([r[k] for r in rows if r.get(k) is not None]) if rows else 0.0
    rc = lambda k: st.mean([r[k + "_rec"] for r in rows if r.get(k + "_rec") is not None]) if rows else 0.0
    out = {
        "n_rows": len(rows), "n_docs": len({(r["cell"], r["doc_name"]) for r in rows}),
        "acc": {k: am(k) for k in ("paq_clean", "paq_poll", "paq_stale_clean", "paq_stale_poll", "gold_frequency_static")},
        "gold_recall": {k: rc(k) for k in ("paq_clean", "paq_poll", "paq_stale_clean", "paq_stale_poll", "gold_frequency_static")},
        "reversibility_CLEAN_LB95(paq-paq_stale)": cl("paq_clean", "paq_stale_clean"),
        "reversibility_POLLUTED_LB95(paq-paq_stale)": cl("paq_poll", "paq_stale_poll"),
        "vs_gold_static_CLEAN_LB95(paq-gold)": cl("paq_clean", "gold_frequency_static"),
        "vs_gold_static_POLLUTED_LB95(paq-gold)": cl("paq_poll", "gold_frequency_static"),
        "paq_clean_vs_poll_LB95": cl("paq_clean", "paq_poll"),
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=2)
    print("=" * 100)
    print(f"REVERSIBILITY CROP EXPOSURE (subset n_rows={out['n_rows']}, n_docs={out['n_docs']}, b={GATE_R}, coarse 128/3500)")
    print("=" * 100)
    print(f"  acc         paq_clean={out['acc']['paq_clean']:.3f} paq_poll={out['acc']['paq_poll']:.3f} | "
          f"stale_clean={out['acc']['paq_stale_clean']:.3f} stale_poll={out['acc']['paq_stale_poll']:.3f} | "
          f"gold_static={out['acc']['gold_frequency_static']:.3f}")
    print(f"  gold_recall paq_clean={out['gold_recall']['paq_clean']:.3f} paq_poll={out['gold_recall']['paq_poll']:.3f} | "
          f"stale_clean={out['gold_recall']['paq_stale_clean']:.3f} stale_poll={out['gold_recall']['paq_stale_poll']:.3f}")
    rc_ = out["reversibility_CLEAN_LB95(paq-paq_stale)"]; rp_ = out["reversibility_POLLUTED_LB95(paq-paq_stale)"]
    print(f"\n  REVERSIBILITY  paq - paq_stale:")
    print(f"     POLLUTED (buggy, as-frozen): delta={rp_['delta']:+.3f}  LB95={rp_['lb95']:+.3f}  UB95={rp_['ub95']:+.3f}")
    print(f"     CLEAN    (crop fix)        : delta={rc_['delta']:+.3f}  LB95={rc_['lb95']:+.3f}  UB95={rc_['ub95']:+.3f}")
    gc = out["vs_gold_static_CLEAN_LB95(paq-gold)"]; gp = out["vs_gold_static_POLLUTED_LB95(paq-gold)"]
    print(f"  paq - gold_frequency_static:  POLLUTED delta={gp['delta']:+.3f} LB95={gp['lb95']:+.3f} | CLEAN delta={gc['delta']:+.3f} LB95={gc['lb95']:+.3f}")
    survive = rc_["lb95"] > 0
    print(f"\n  Reversibility (LB95>0) survives CLEAN on this subset: {survive}  "
          f"(NOTE: subset CIs are WIDE; a shrunk point delta is the key signal, not subset significance)")
    print("=" * 100)
    print(f"[written] {VERDICT_OUT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--read-only", action="store_true", dest="read_only")
    args = ap.parse_args()
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_revcrop {os.getpid()} {time.time()}\n")
    try:
        pin = json.load(open(PIN))
        by = collections.defaultdict(list)
        for d in pin["docs"]:
            by[d["cell"]].append(d)
        docs = sum(([by[c][i] for i in range(min(args.docs, len(by[c])))] for c in sorted(by)), [])
        if args.read_only and os.path.exists(SEL_OUT):
            sel = json.load(open(SEL_OUT))
        else:
            sel = score_subset(docs)
            json.dump(sel, open(SEL_OUT, "w"))
            print(f"[A] wrote {SEL_OUT} ({len(sel)} query-selections)", flush=True)
        rows = read_subset(sel, pin)
        report(rows)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


if __name__ == "__main__":
    main()
