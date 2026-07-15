#!/usr/bin/env python
"""paq_efficiency — efficiency/cost accounting for PAQ vs ColQwen2-fresh vs full-context (reviewers' must-have).

The accuracy gate showed PAQ < ColQwen2-fresh (LB95 -0.129 @b=5%). The surviving argument is EFFICIENCY/SIMPLICITY:
PAQ is TRAINING-FREE and adds NO separate model / NO page-embedding index — it routes pages using the base VLM's
OWN attention. ColQwen2 is a separate ~2-3B trained retriever + a page-embedding pass + stored multi-vector page
embeddings. This harness measures, on a small fixed doc set, the cost components so that argument is quantified,
not asserted.

MEASURED (small set, e.g. 5 docs/cell x their queries):
  extra trained params (ColQwen2 count vs PAQ 0 / reuses base VLM), peak VRAM per method, per-DOC prefill/embed
  cost (amortized over the doc's queries), per-QUERY selection/scoring cost, per-QUERY reread+generate cost
  (shared reader; full-context reads ALL pages), end-to-end queries/sec.
Instrumented with torch.cuda.max_memory_allocated + torch.cuda.synchronize()/perf_counter. Two-phase, memory-safe
(retriever never co-resident with the eager scorer; reader shared).

Usage: `--selftest` (CPU: the pure accounting/table) | `--run [--ndocs 5] [--budget 0.05]` (GPU; orchestrator runs).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C1
import paq as P
import qselect_kv as Q
import mmlb_scoring

PIN = P.CONFIRM_PIN
COLQWEN_ID = "vidore/colqwen2-v1.0"
OUT = "research/paq_efficiency.json"


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── PURE (CPU-selftestable): derive per-query metrics + format the table ──
def summarize(m: Dict) -> Dict:
    """m: raw measurement dict per method with totals + counts. Derive amortized/per-query costs + queries/sec."""
    out = {}
    for name, d in m.items():
        nq = max(1, d.get("n_queries", 0)); nd = max(1, d.get("n_docs", 0))
        prep = d.get("doc_prep_s", 0.0)                     # total per-doc prefill/embed (once per doc)
        sel = d.get("query_select_s", 0.0)                  # total per-query selection/scoring
        read = d.get("query_read_s", 0.0)                   # total per-query reread+generate
        wall = d.get("wall_s", prep + sel + read)
        out[name] = {
            "extra_trained_params_B": round(d.get("extra_params", 0) / 1e9, 3),
            "peak_vram_GB": round(d.get("peak_vram_bytes", 0) / 1e9, 2),
            "per_doc_prep_s": round(prep / nd, 3),
            "per_query_prep_amortized_s": round(prep / nq, 3),
            "per_query_select_s": round(sel / nq, 4),
            "per_query_read_generate_s": round(read / nq, 3),
            "per_query_total_s": round((prep + sel + read) / nq, 3),
            "queries_per_sec": round(nq / wall, 3) if wall > 0 else None,
            "n_docs": d.get("n_docs"), "n_queries": d.get("n_queries")}
    return out


def render_table(summ: Dict) -> str:
    cols = list(summ)
    rows = [("extra trained params (B)", "extra_trained_params_B"),
            ("peak VRAM (GB)", "peak_vram_GB"),
            ("per-doc prep (s)", "per_doc_prep_s"),
            ("per-query prep amortized (s)", "per_query_prep_amortized_s"),
            ("per-query select/score (s)", "per_query_select_s"),
            ("per-query reread+generate (s)", "per_query_read_generate_s"),
            ("per-query total (s)", "per_query_total_s"),
            ("queries / sec", "queries_per_sec")]
    w0 = 32
    line = "  " + "efficiency metric".ljust(w0) + "".join(c.rjust(16) for c in cols)
    out = [line, "  " + "-" * (w0 + 16 * len(cols))]
    for label, key in rows:
        cells = "".join((f"{summ[c].get(key)}" if summ[c].get(key) is not None else "-").rjust(16) for c in cols)
        out.append("  " + label.ljust(w0) + cells)
    return "\n".join(out)


def selftest():
    m = {"PAQ": {"n_docs": 5, "n_queries": 30, "extra_params": 0, "peak_vram_bytes": 22e9,
                 "doc_prep_s": 10.0, "query_select_s": 3.0, "query_read_s": 30.0, "wall_s": 43.0},
         "ColQwen2-fresh": {"n_docs": 5, "n_queries": 30, "extra_params": 2.2e9, "peak_vram_bytes": 30e9,
                            "doc_prep_s": 8.0, "query_select_s": 1.5, "query_read_s": 30.0, "wall_s": 39.5},
         "full-context": {"n_docs": 5, "n_queries": 30, "extra_params": 0, "peak_vram_bytes": 40e9,
                          "doc_prep_s": 0.0, "query_select_s": 0.0, "query_read_s": 120.0, "wall_s": 120.0}}
    s = summarize(m)
    assert s["PAQ"]["extra_trained_params_B"] == 0.0 and s["ColQwen2-fresh"]["extra_trained_params_B"] == 2.2
    assert s["PAQ"]["per_query_prep_amortized_s"] == round(10.0 / 30, 3)
    assert s["full-context"]["per_query_read_generate_s"] == 4.0
    assert abs(s["PAQ"]["queries_per_sec"] - round(30 / 43.0, 3)) < 1e-9
    print("paq_efficiency selftest: OK (summarize amortization + queries/sec + table keys)")
    print(render_table(s))


# ── GPU measurement ──
def _t():
    import torch
    torch.cuda.synchronize(); return time.perf_counter()


def _peak():
    import torch
    return torch.cuda.max_memory_allocated()


def _docs(ndocs):
    pin = json.load(open(PIN))
    by = {}
    for d in pin["docs"]:
        by.setdefault(d["cell"], []).append(d)
    return sum(([by[c][i] for i in range(min(ndocs, len(by[c])))] for c in sorted(by)), [])


def _item(d, qq, pages):
    return {"task": "docqa", "orig_id": d["doc_name"], "doc_name": d["doc_name"], "question": qq["question"],
            "answer": qq["answer"], "answer_format": qq["answer_format"],
            "gold": {"gold_page_indices": qq["gold_page_indices"]},
            "context_spec": {"page_images": pages, "n_pages": len(pages)}, "target_tokens": d["target_tokens"]}


def measure_paq(docs, reader, budget):
    import torch
    torch.cuda.reset_peak_memory_stats()
    model, proc = P._load_model_eager()
    be = P.HookedBackend(model, lambda s: proc.tokenizer.encode(s, add_special_tokens=False), device=model.device)
    img_tok = model.config.image_token_id
    prep = sel = read = 0.0; nq = 0
    for d in docs:
        pages = d["page_images"]; n = len(pages)
        t0 = _t(); enc = P._coarse_content(proc, model, pages)
        ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
        with torch.no_grad():
            o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o
        prep += _t() - t0
        for qq in d["queries"]:
            t1 = _t()
            q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
            qs = be.query_scores(ids=None, q_ids=q_ids, past=past, n_ctx=n_ctx)
            score = C1.per_page_scores(qs["qtok"], runs, "mean")
            keep = Q.select_budget(score, [1] * n, budget)
            sel += _t() - t1
            t2 = _t()
            txt, imgs, q, sysp = K.render_context(_item(d, qq, pages), keep)
            reader(txt, imgs, q, sysp, d["target_tokens"])
            read += _t() - t2; nq += 1
    peak = _peak()
    be.close(); del model; torch.cuda.empty_cache()
    return {"n_docs": len(docs), "n_queries": nq, "extra_params": 0, "peak_vram_bytes": peak,
            "doc_prep_s": prep, "query_select_s": sel, "query_read_s": read, "wall_s": prep + sel + read}


def measure_colqwen(docs, reader, budget):
    import torch
    from PIL import Image
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    torch.cuda.reset_peak_memory_stats()
    cq = ColQwen2.from_pretrained(COLQWEN_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    cqp = ColQwen2Processor.from_pretrained(COLQWEN_ID)
    nparams = sum(p.numel() for p in cq.parameters())
    prep = sel = read = 0.0; nq = 0
    for d in docs:
        pages = d["page_images"]; n = len(pages)
        t0 = _t()
        imgs = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in pages]
        embs = []
        with torch.no_grad():
            for i in range(0, len(imgs), 8):
                bi = cqp.process_images(imgs[i:i + 8]).to(cq.device); embs.extend(list(cq(**bi).float().cpu()))
        prep += _t() - t0
        for qq in d["queries"]:
            t1 = _t()
            with torch.no_grad():
                bq = cqp.process_queries([qq["question"]]).to(cq.device); qe = cq(**bq).float().cpu()
                score = cqp.score_multi_vector(qe, embs)[0].tolist()
            keep = Q.select_budget(score, [1] * n, budget)
            sel += _t() - t1
            t2 = _t()
            txt, imgs2, q, sysp = K.render_context(_item(d, qq, pages), keep)
            reader(txt, imgs2, q, sysp, d["target_tokens"])
            read += _t() - t2; nq += 1
    peak = _peak()
    del cq; torch.cuda.empty_cache()
    return {"n_docs": len(docs), "n_queries": nq, "extra_params": nparams, "peak_vram_bytes": peak,
            "doc_prep_s": prep, "query_select_s": sel, "query_read_s": read, "wall_s": prep + sel + read}


def measure_full(docs, reader):
    import torch
    torch.cuda.reset_peak_memory_stats()
    read = 0.0; nq = 0
    for d in docs:
        pages = d["page_images"]; keep = list(range(len(pages)))
        for qq in d["queries"]:
            t2 = _t()
            txt, imgs, q, sysp = K.render_context(_item(d, qq, pages), keep)
            reader(txt, imgs, q, sysp, d["target_tokens"])
            read += _t() - t2; nq += 1
    return {"n_docs": len(docs), "n_queries": nq, "extra_params": 0, "peak_vram_bytes": _peak(),
            "doc_prep_s": 0.0, "query_select_s": 0.0, "query_read_s": read, "wall_s": read}


def run(ndocs, budget):
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_efficiency {os.getpid()} {time.time()}\n")
    try:
        docs = _docs(ndocs)
        print(f"[eff] {len(docs)} docs, budget={budget}", flush=True)
        reader, _ = K.load_reader()      # shared base-VLM reader (used by PAQ + ColQwen2 + full)
        m = {}
        print("[eff] measuring PAQ ...", flush=True);          m["PAQ"] = measure_paq(docs, reader, budget)
        print("[eff] measuring ColQwen2-fresh ...", flush=True); m["ColQwen2-fresh"] = measure_colqwen(docs, reader, budget)
        print("[eff] measuring full-context ...", flush=True);  m["full-context"] = measure_full(docs, reader)
        summ = summarize(m)
        json.dump({"raw": m, "summary": summ, "ndocs_per_cell": ndocs, "budget": budget}, open(OUT, "w"), indent=2)
        print("\n" + render_table(summ))
        print(f"\n[eff] wrote {OUT}")
        print("NOTE: PAQ adds 0 trained params + 0 embedding index (reuses the base VLM's own attention); "
              "ColQwen2 = a separate trained retriever + a page-embedding pass + stored multi-vector page embeddings.")
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--ndocs", type=int, default=5, help="docs per cell to measure on (small fixed set)")
    ap.add_argument("--budget", type=float, default=0.05)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.run:
        run(args.ndocs, args.budget); return
    ap.error("pass --selftest | --run")


if __name__ == "__main__":
    main()
