#!/usr/bin/env python
"""N1 gather-and-reread NOMINATION FALSIFIER (Sol red-team catch #5).

Measures the REAL deployable top-K page nomination recall of the frozen V0 scorer over all 463 longdocurl
DEV queries — inference-only (prefill + preview, NO decode). This directly tests N1's load-bearing
assumption (that P0's 0.906 == top-K all-gold recall) BEFORE any decode/append_prefill spend.

Faithful subset of paqc_spike.run_screen Phase-0/Phase-1: it IMPORTS the frozen functions so the V0 scores
are byte-identical to what paqkv uses. Gates in research/paqc_nomgate_frozen_meta.json.

Usage:
  python scripts/paqc_nomgate.py --smoke 3      # GPU-smoke on 3 docs (writes _smoke files)
  python scripts/paqc_nomgate.py --run          # full 80-doc DEV run (resume-safe)
  python scripts/paqc_nomgate.py --score        # (re)compute verdict from existing rows
"""
import os, sys, json, time, argparse, collections, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import paqc_spike as S   # frozen harness (module import = constants + guarded main only; safe)

K_GRID = [2, 4, 6, 8, 12]
PRIMARY_K = 8
ROWS_OUT = "research/paqc_nomgate_rows.jsonl"
VERDICT_OUT = "research/paqc_nomgate_verdict.json"


def _done(path):
    d = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l); d.add((r["doc"], r["qi"]))
            except Exception:
                pass
    return d


def run(smoke=None, rows_out=ROWS_OUT):
    import torch
    model, proc = S.load_model_sdpa()
    img_tok = model.config.image_token_id
    pin = json.load(open(S.CONFIRM_PIN))
    docs = [d for d in pin["docs"] if d["cell"] == "longdocurl"]
    if smoke:
        docs = docs[:smoke]
    done = _done(rows_out)
    out_f = open(rows_out, "a")
    t_all = time.time()
    for di, doc in enumerate(docs):
        dn = doc["doc_name"]; nq = len(doc["queries"])
        if all((dn, qi) in done for qi in range(nq)):
            print(f"  [nomgate] skip done {dn[:16]} ({nq} q)", flush=True); continue
        torch.cuda.empty_cache()
        item0 = S._item_for_query(doc, doc["queries"][0])
        inp0, _ = S.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
        ids0 = inp0["input_ids"][0].tolist(); runs = S.C1.image_token_runs(ids0, img_tok); ctx_end = runs[-1][1]
        n_pages_rendered = len(runs)
        try:
            fp0 = S.full_positions(model, inp0, img_tok)
            past = S.prefill_context(model, inp0, fp0, ctx_end)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [nomgate] PREFILL-OOM {dn[:16]} -> record skip rows", flush=True)
            for qi, q in enumerate(doc["queries"]):
                if (dn, qi) in done:
                    continue
                out_f.write(json.dumps({"doc": dn, "qi": qi, "qid": q["id"], "skip": "prefill-oom",
                                        "n_pages": doc["n_pages"], "n_gold": len(q["gold_page_indices"])}) + "\n")
            out_f.flush(); continue
        t0 = time.time()
        try:
            for qi, q in enumerate(doc["queries"]):
                if (dn, qi) in done:
                    continue
                item = S._item_for_query(doc, q)
                inputs, _ = S.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                fp = S.full_positions(model, inputs, img_tok)
                inputs.pop("pixel_values", None)
                ts = S.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                ps = S.page_scores_from_tokens(ts, runs)                       # per-page V0 score (len = n_pages_rendered)
                ranked = sorted(range(len(ps)), key=lambda p: ps[p], reverse=True)
                gold = set(q["gold_page_indices"])
                gold_in_range = {g for g in gold if 0 <= g < n_pages_rendered}
                rec = {"doc": dn, "qi": qi, "qid": q["id"], "n_pages": doc["n_pages"],
                       "n_pages_rendered": n_pages_rendered, "n_gold": len(gold),
                       "gold_out_of_range": sorted(gold - gold_in_range),
                       "gold": sorted(gold), "top12": ranked[:12]}
                for K in K_GRID:
                    topk = set(ranked[:K])
                    if gold_in_range:
                        rec[f"macro_{K}"] = len(topk & gold_in_range) / len(gold_in_range)
                        rec[f"allgold_{K}"] = 1.0 if gold_in_range.issubset(topk) else 0.0
                    else:
                        rec[f"macro_{K}"] = None; rec[f"allgold_{K}"] = None
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        except torch.cuda.OutOfMemoryError:
            del past; torch.cuda.empty_cache()
            print(f"  [nomgate] PHASE1-OOM {dn[:16]} -> partial doc recorded", flush=True); continue
        del past; torch.cuda.empty_cache()
        print(f"  [nomgate] {di+1}/{len(docs)} {dn[:16]:16s} nq={nq} pages={n_pages_rendered} ctx={ctx_end} {time.time()-t0:.0f}s", flush=True)
    out_f.close(); del model; torch.cuda.empty_cache()
    print(f"[nomgate] all docs done in {time.time()-t_all:.0f}s", flush=True)


def _lb_proportion_doccluster(rows, key, n_boot=10000, seed=0):
    """One-sample DOC-CLUSTER bootstrap 2.5th-pct lower bound of mean(key) over queries (resample DOCS)."""
    by = collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r["doc"]].append(r[key])
    docs = list(by)
    if not docs:
        return {"point": None, "lb95": None, "n_q": 0}
    point = sum(v for d in docs for v in by[d]) / sum(len(by[d]) for d in docs)
    rng = random.Random(seed); dist = []
    for _ in range(n_boot):
        samp = [docs[rng.randrange(len(docs))] for _ in docs]
        vals = [v for d in samp for v in by[d]]
        dist.append(sum(vals) / len(vals))
    dist.sort()
    return {"point": point, "lb95": dist[int(0.025 * n_boot)], "ub95": dist[int(0.975 * n_boot)],
            "n_docs": len(docs), "n_q": sum(len(by[d]) for d in docs)}


def score(rows_out=ROWS_OUT, verdict_out=VERDICT_OUT):
    rows = [json.loads(l) for l in open(rows_out)]
    scored = [r for r in rows if r.get("skip") is None and r.get("allgold_8") is not None]
    n_skip = sum(1 for r in rows if r.get("skip"))
    n_oor = sum(1 for r in scored if r.get("gold_out_of_range"))

    def strat(r):
        return "1" if r["n_gold"] == 1 else ("2" if r["n_gold"] == 2 else ">=3")
    strata = {"1": [], "2": [], ">=3": []}
    for r in scored:
        strata[strat(r)].append(r)

    def mean(rs, k):
        v = [x[k] for x in rs if x.get(k) is not None]
        return round(sum(v) / len(v), 4) if v else None

    curve = {}
    for K in K_GRID:
        curve[K] = {"macro": mean(scored, f"macro_{K}"), "allgold": mean(scored, f"allgold_{K}"),
                    "allgold_by_stratum": {s: mean(strata[s], f"allgold_{K}") for s in strata}}
    lb8 = _lb_proportion_doccluster(scored, f"allgold_{PRIMARY_K}")
    ag8 = curve[PRIMARY_K]["allgold"]
    if ag8 is None:
        call = "NO_DATA"
    elif ag8 < 0.85:
        call = "KILL_N1"
    elif (lb8["lb95"] or 0) < 0.80:
        call = "DOWNGRADE_N1"
    else:
        call = "PASS_N1"
    verdict = {"gate": "N1_nomination_falsifier", "n_q_scored": len(scored), "n_docs": lb8.get("n_docs"),
               "n_skip_rows": n_skip, "n_gold_out_of_range_rows": n_oor,
               "n_gold_counts": {s: len(strata[s]) for s in strata},
               "allgold_recall@8": ag8, "allgold_recall@8_docLB95": lb8["lb95"],
               "macro_recall@8": curve[PRIMARY_K]["macro"], "K_curve": curve,
               "PAQ_T_page_recall_ref": 0.68,
               "PRE_FROZEN_GATES": {"KILL": "allgold@8<0.85", "DOWNGRADE": ">=0.85 & LB95<0.80", "PASS": ">=0.85 & LB95>=0.80"},
               "CALL": call}
    json.dump(verdict, open(verdict_out, "w"), indent=1)
    print(json.dumps(verdict, indent=1))
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        sm = ROWS_OUT.replace(".jsonl", "_smoke.jsonl")
        run(smoke=a.smoke, rows_out=sm)
        score(rows_out=sm, verdict_out=VERDICT_OUT.replace(".json", "_smoke.json"))
    elif a.run:
        run(); score()
    elif a.score:
        score()
    else:
        ap.print_help()
