#!/usr/bin/env python
"""paq_kvcrop_diag — quantify the BLAST RADIUS of the transformers-5.x DynamicCache in-place pollution bug
(Sol/codex build review): question previews were appended to the retained doc KV cache and NOT cropped, so
query qi saw q0..q_{i-1}. Present in paq_t_gate.py AND paq.py HookedBackend.query_scores (the confirmatory).

For K docs/cell, per doc: prefill ONCE (hires, target_total=6000, page_tokens=256), then score each query's
question->page attention TWICE:
  * POLLUTED: reuse the growing cache across queries (NO crop) — reproduces the buggy path.
  * CLEAN:    crop(n_ctx) after every query — each query sees only [context + its own question].
Compare page SELECTION (top-b, b=5%) and gold-recall between the two, for (a) the mean-over-all-heads/layers
aggregate (proxy for the confirmatory `paq` reduction) and (b) the recall-gate's global candidate head 21_10.
Reports per-query top-b Jaccard(clean,polluted), recall deltas, and whether the effect grows with query order.
If Jaccard ~1.0 and recall deltas ~0 -> the bug is inert for these long contexts (frozen heads/confirmatory
robust, fix-forward). If materially <1 -> regenerate.

Usage: python scripts/paq_kvcrop_diag.py [--docs 6] [--page-tokens 256] [--target-total 6000]
"""
from __future__ import annotations
import argparse, collections, json, os, socket, statistics as st, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import paq as P
import paq_t_gate as G
import qselect_kv as Q

PIN = P.CONFIRM_PIN
CAND = (21, 10)   # global-best candidate head in both cells (paq_t_gate verdict)
R = 0.05


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def jacc(a, b):
    sa, sb = set(a), set(b)
    return (len(sa & sb) / len(sa | sb)) if (sa | sb) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--page-tokens", type=int, default=256, dest="page_tokens")
    ap.add_argument("--target-total", type=int, default=6000, dest="target_total")
    args = ap.parse_args()
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_kvcrop_diag {os.getpid()} {time.time()}\n")
    try:
        model, proc = P._load_model_eager()
        img_tok = model.config.image_token_id
        mods = P._find_decoder_attn(model)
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

        pin = json.load(open(PIN))
        by = collections.defaultdict(list)
        for d in pin["docs"]:
            by[d["cell"]].append(d)
        docs = sum(([by[c][i] for i in range(min(args.docs, len(by[c])))] for c in sorted(by)), [])

        def score_query(past, q_ids):
            cap["scores"] = {}; cap["mode"] = "qt"
            with torch.no_grad():
                model(input_ids=torch.tensor([q_ids], device=model.device),
                      past_key_values=past, use_cache=True, output_attentions=False)
            cap["mode"] = "off"
            L = CAND[0]
            head = cap["scores"][L][CAND[1]].tolist() if L in cap["scores"] else None
            meanacc = None
            for _, pg in cap["scores"].items():
                m = pg.mean(dim=0); meanacc = m if meanacc is None else meanacc + m
            mean = (meanacc / max(1, len(cap["scores"]))).tolist()
            return head, mean

        rows = []
        for d in docs:
            pages = d["page_images"]; n = len(pages)
            try:
                enc = P._coarse_content(proc, model, pages, page_tokens=args.page_tokens, target_total=args.target_total)
                ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
                assert len(runs) == n
            except Exception as e:
                print(f"  skip {d['doc_name'][:20]}: {e}", flush=True); continue
            cap["runs"] = runs
            q_id_list = [proc.tokenizer.encode("\n\nQuestion: " + q["question"], add_special_tokens=False)
                         for q in d["queries"]]
            golds = [q["gold_page_indices"] for q in d["queries"]]
            # CLEAN pass (crop after each query)
            with torch.no_grad():
                past = model(**enc, use_cache=True, output_attentions=False).past_key_values
            clean = []
            for qi, q_ids in enumerate(q_id_list):
                try:
                    clean.append(score_query(past, q_ids))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); clean.append((None, None))
                past.crop(n_ctx)
            # POLLUTED pass (reuse growing cache, NO crop) — fresh prefill so clean pass didn't matter
            with torch.no_grad():
                past2 = model(**enc, use_cache=True, output_attentions=False).past_key_values
            poll = []
            for qi, q_ids in enumerate(q_id_list):
                try:
                    poll.append(score_query(past2, q_ids))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); poll.append((None, None))
                # NO crop -> pollution accumulates
            for qi in range(len(q_id_list)):
                ch, cm = clean[qi]; ph, pm = poll[qi]
                if cm is None or pm is None:
                    continue
                b = G.b_pages(n, R)
                sel = lambda v: Q.select_budget(v, [1] * n, R)
                rec = {"cell": d["cell"], "doc": d["doc_name"], "qi": qi, "n": n, "b": b,
                       "jacc_mean": jacc(sel(cm), sel(pm)),
                       "rec_mean_clean": G.recall_at_b(cm, golds[qi], n, R),
                       "rec_mean_poll": G.recall_at_b(pm, golds[qi], n, R)}
                if ch is not None and ph is not None:
                    rec.update({"jacc_head": jacc(sel(ch), sel(ph)),
                                "rec_head_clean": G.recall_at_b(ch, golds[qi], n, R),
                                "rec_head_poll": G.recall_at_b(ph, golds[qi], n, R)})
                rows.append(rec)
            print(f"  {d['cell']}/{d['doc_name'][:18]:18s} n={n} q={len(q_id_list)} done", flush=True)
        for h in handles:
            h.remove()
        del model; torch.cuda.empty_cache()

        # report
        cells = sorted({r["cell"] for r in rows})
        print("=" * 92)
        print(f"KV-CROP POLLUTION DIAGNOSTIC (n_q={len(rows)}, b=5%, head={CAND[0]}_{CAND[1]}, tt={args.target_total})")
        print("=" * 92)
        for c in cells + ["ALL"]:
            rs = rows if c == "ALL" else [r for r in rows if r["cell"] == c]
            if not rs:
                continue
            jm = st.mean(r["jacc_mean"] for r in rs)
            jh = st.mean(r["jacc_head"] for r in rs if "jacc_head" in r) if any("jacc_head" in r for r in rs) else float("nan")
            rmc = st.mean(r["rec_mean_clean"] for r in rs); rmp = st.mean(r["rec_mean_poll"] for r in rs)
            rhc = st.mean(r["rec_head_clean"] for r in rs if "rec_head_clean" in r) if any("rec_head_clean" in r for r in rs) else float("nan")
            rhp = st.mean(r["rec_head_poll"] for r in rs if "rec_head_poll" in r) if any("rec_head_poll" in r for r in rs) else float("nan")
            print(f"  {c:<11} jacc_mean={jm:.3f} jacc_head={jh:.3f} | rec_mean clean/poll={rmc:.3f}/{rmp:.3f} "
                  f"(Δ{rmc-rmp:+.3f}) | rec_head clean/poll={rhc:.3f}/{rhp:.3f} (Δ{rhc-rhp:+.3f})")
        # order effect: jacc by qi bucket
        byqi = collections.defaultdict(list)
        for r in rows:
            byqi[min(r["qi"], 8)].append(r["jacc_head"] if "jacc_head" in r else r["jacc_mean"])
        print("  jacc(head) by query index (pollution grows with qi if this DROPS):")
        print("   " + " ".join(f"q{qi}={st.mean(v):.2f}" for qi, v in sorted(byqi.items())))
        json.dump({"rows": rows, "meta": {"docs": args.docs, "target_total": args.target_total, "head": f"{CAND[0]}_{CAND[1]}"}},
                  open("research/paq_kvcrop_diag.json", "w"), indent=2)
        print("=" * 92)
        print("[written] research/paq_kvcrop_diag.json")
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


if __name__ == "__main__":
    main()
