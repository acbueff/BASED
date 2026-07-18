#!/usr/bin/env python
"""paq_bm25_baseline — BM25 LEXICAL page-selection baseline for the scoped mmlongdoc paper (Track-B item 4).

Sol's meta-review gap list demands an honest lexical lower-anchor: BM25 ranks the doc's pages by the query's
terms over PER-PAGE TEXT, top pages are kept at the MATCHED 5% page budget (IDENTICAL accounting to the
retrieval_fresh/paqkv arms: Q.select_budget(scores, [1]*n_pages, 0.05)), the kept pages are read FRESH through
the SAME sdpa Qwen3-VL-8B read path as every other arm (kg1_screen.load_reader + render_context), and scored
with the vendored mmlb_scoring. ONLY the page ranking differs from retrieval_fresh. mmlongdoc cell ONLY.

PER-PAGE TEXT SOURCE (decided 2026-07-18, build audit): the source docs ship NO PDFs (data/ has page JPGs only),
but MMLongBench-Doc distributes its OWN per-page extracted text (text_mmlongdoc_K*.jsonl: page_text_list aligned
to page_list; covers all 80 confirm-pin docs / 2919 pages). 821/2919 pages (28%) are EMPTY in that channel while
tesseract on the page render recovers real text (slide decks etc. burn text into the image), so the cache is
HYBRID: upstream benchmark text where non-empty, else tesseract 4.1.1 (eng) OCR of the page JPG (subprocess,
OMP_THREAD_LIMIT=1 — the paqc_alr throughput fix), else "". Per-page provenance is recorded. This gives BM25 its
best honest shot (no "you starved the lexical baseline" review attack).

FROZEN BAR (research/paq_bm25_frozen_meta.json, written by --freeze BEFORE any GPU; --run REFUSES without it):
  PRIMARY  doc-cluster LB95(paqkv@5% - bm25@5%) > 0 on mmlongdoc (paq.cluster_lb95; seed 0; n_boot 10000)
           -> the method beats the deployable lexical baseline at matched budget (paper keeps its anchor).
  EXPECTED bm25 mean well BELOW retrieval_fresh 0.3254 (visual cell); bm25 is a lower-anchor, NOT a competitor.
  STOP     LB95 <= 0 -> a text-only ranker matches the method -> escalate to orchestrator + Sol review.

Baselines come CACHED (no new GPU beyond the bm25 reads): paqkv@5% per-q from research/paqc_mmlo_topup_results
.jsonl (444 q / 80 docs); retrieval_fresh / full / oracle per-q from research/paq_results.jsonl. Sealed pin
research/paqb_fresh_pin.json is NOT read.

Usage:
  --selftest             CPU, pure logic (no torch, no model)
  --pagetext [--workers N]   CPU, build/refresh research/paq_bm25_pagetext.json (resume-safe)
  --freeze               CPU, write the frozen bar meta (chmod 444; refuses to overwrite)
  --run [--limit N]      GPU (orchestrator only): read bm25-selected pages, write results (resume-safe)
  --verdict              CPU, join + cluster_lb95 + gate -> research/paq_bm25_verdict.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import paq as P
import qselect_kv as Q
import mmlb_scoring

CELL = "mmlongdoc"
PIN = P.CONFIRM_PIN                                     # research/paq_confirm_pin.json
CACHED_RESULTS = P.OUT                                  # research/paq_results.jsonl (rf/full/oracle per q)
PAQKV_ROWS = "research/paqc_mmlo_topup_results.jsonl"   # paqkv@5% per q, 80 docs / 444 q
TEXT_GLOB = "data/mmlongbench/mmlb_data/documentQA/text_mmlongdoc_K*.jsonl"
PAGETEXT_OUT = "research/paq_bm25_pagetext.json"
META_OUT = "research/paq_bm25_frozen_meta.json"
RESULTS_OUT = "research/paq_bm25_results.jsonl"
VERDICT_OUT = "research/paq_bm25_verdict.json"
B = 0.05                                                # the confirmed cell's gate budget (paq.GATE_R)
OCR_MAX_W = 1600                                        # paqc_alr: downscale abnormally wide renders first
Q_FLOOR, D_FLOOR = 400, 70                              # power floors (expected 444 q / 80 docs)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def tok(text: str) -> List[str]:
    """The kg1_screen score_vrag tokenizer: lowercase \\w+ (keep BM25 consistent with the repo's prior BM25 use)."""
    return re.findall(r"\w+", (text or "").lower())


def bm25_page_scores(page_tokens: List[List[str]], query_tokens: List[str]) -> List[float]:
    """Okapi-BM25 page scores for one query. Guards: all-empty corpus or empty query -> zeros (select_budget
    then keeps the FIRST pages by index — deterministic, recorded via all_zero flag downstream)."""
    if not query_tokens or not any(page_tokens):
        return [0.0] * len(page_tokens)
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi(page_tokens)
    return [float(s) for s in bm.get_scores(query_tokens)]


def select_bm25(scores: List[float], n_pages: int, b: float = B) -> List[int]:
    """MATCHED page-budget selection — IDENTICAL accounting to paq_retrieval_arms phase_b:
    Q.select_budget(scores, [1]*n_pages, b) = top pages until >= max(1, int(b*n_pages)) pages."""
    return Q.select_budget(scores, [1] * n_pages, b)


def merge_page_text(upstream: str, ocr: str) -> Tuple[str, str]:
    """HYBRID per-page text: upstream benchmark text where non-empty, else OCR, else ''. Returns (text, source)."""
    if (upstream or "").strip():
        return upstream, "upstream"
    if (ocr or "").strip():
        return ocr, "ocr"
    return "", "none"


def classify(lb_primary: Optional[float], n_q: int, n_docs: int,
             q_floor: int = Q_FLOOR, d_floor: int = D_FLOOR) -> str:
    """Pre-registered verdict tree (frozen in META_OUT before GPU)."""
    if lb_primary is None or n_q < q_floor or n_docs < d_floor:
        return "INSUFFICIENT_POWER"
    return "PAQKV_BEATS_BM25" if lb_primary > 0 else "BM25_MATCHES_METHOD_STOP"


def load_upstream_page_texts(pattern: str = TEXT_GLOB) -> Dict[str, Dict[str, str]]:
    """MMLongBench-Doc's own per-page text channel: doc_name -> {page_relpath: text} (union over K files;
    same loader logic as paqc_alr.load_mmlongdoc_page_texts, vendored to keep this script import-light)."""
    per_doc: Dict[str, Dict[str, str]] = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            r = json.loads(line)
            for p, t in zip(r.get("page_list", []), r.get("page_text_list", [])):
                per_doc.setdefault(r["doc_name"], {})[p] = t or ""
    return per_doc


def pin_docs() -> List[Dict]:
    pin = json.load(open(PIN))
    return [d for d in pin["docs"] if d["cell"] == CELL]


def _pair_rows(bm25_rows: List[Dict], paqkv_rows: List[Dict], cached_rows: List[Dict]) -> List[Dict]:
    """Join per (doc,qi): bm25 (new) + paqkv_0.05 (cached topup) + rf/full/oracle (cached confirmatory).
    Complete-case on the arms each comparison needs; caller slices."""
    pk = {}
    for r in paqkv_rows:                                   # keep LAST (resume-safe files append)
        pk[(r["doc"], r["qi"])] = r.get("paqkv_0.05")
    cc = {}
    for r in cached_rows:
        if r.get("cell") != CELL:
            continue
        acc = r.get("by_b", {}).get(f"{B}", {}).get("acc", {})
        cc[(r["doc_name"], r["qi"])] = {"rf": acc.get("retrieval_fresh"),
                                        "full": r.get("single", {}).get("full"),
                                        "oracle": r.get("single", {}).get("oracle")}
    out = []
    for r in bm25_rows:
        key = (r["doc_name"], r["qi"])
        c = cc.get(key, {})
        out.append({"cell": CELL, "doc_name": r["doc_name"], "qi": r["qi"], "bm25": r.get("bm25"),
                    "paqkv": pk.get(key), "rf": c.get("rf"), "full": c.get("full"), "oracle": c.get("oracle"),
                    "gold_recall_bm25": r.get("gold_recall"), "all_zero_scores": r.get("all_zero_scores")})
    return out


def _cl(rows: List[Dict], a: str, b: str) -> Optional[Dict]:
    rr = [x for x in rows if x.get(a) is not None and x.get(b) is not None]
    return P.cluster_lb95(rr, a, b) if rr else None


def selftest():
    mmlb_scoring.selftest()
    # tokenizer + BM25 ranking: the page containing the query terms wins (NB: Okapi idf goes to 0 for terms in
    # >= half the corpus docs — keep the gold terms rare, as on real 9-104-page docs)
    corpus = [tok("annual revenue table for 2019"), tok("cover page artwork"), tok(""),
              tok("board members and their bios"), tok("forward looking statements disclaimer")]
    qs = bm25_page_scores(corpus, tok("What was the revenue in 2019?"))
    assert len(qs) == 5 and max(range(5), key=lambda i: qs[i]) == 0, qs
    assert qs[0] > 0 and qs[2] == 0.0
    # guards: all-empty corpus / empty query -> zeros
    assert bm25_page_scores([[], [], []], tok("anything")) == [0.0, 0.0, 0.0]
    assert bm25_page_scores(corpus, tok("")) == [0.0] * 5
    # MATCHED budget accounting == the retrieval arm's: 40 pages @5% -> 2 pages; 9 pages -> floor 1 page
    assert len(select_bm25([0.0] * 40, 40)) == 2 and select_bm25([0.0] * 40, 40) == [0, 1]
    assert select_bm25([0.0] * 9, 9) == [0]
    sel = select_bm25(qs, 5, b=0.4)                       # 5 pages @40% -> top-2 by score, gold page 0 in
    assert len(sel) == 2 and 0 in sel
    assert Q.select_budget([0.1, 0.9, 0.5, 0.2], [1, 1, 1, 1], 0.5) == [1, 2]   # parity with retrieval arm
    # hybrid text merge provenance
    assert merge_page_text("real text", "ocr text") == ("real text", "upstream")
    assert merge_page_text("  ", "ocr text") == ("ocr text", "ocr")
    assert merge_page_text("", " ") == ("", "none")
    # gold recall instrument
    assert Q.needle_cov([1, 3], [3]) == 1.0 and Q.needle_cov([1], [3]) == 0.0
    # join + cluster sign sanity: paqkv all 1 vs bm25 all 0 over 4 docs -> LB95 > 0
    bmr = [{"doc_name": f"d{i}", "qi": 0, "bm25": 0.0, "gold_recall": 0.0} for i in range(4)]
    pkr = [{"doc": f"d{i}", "qi": 0, "paqkv_0.05": 1.0} for i in range(4)]
    paired = _pair_rows(bmr, pkr, [])
    assert all(p["paqkv"] == 1.0 and p["bm25"] == 0.0 and p["rf"] is None for p in paired)
    lb = _cl(paired, "paqkv", "bm25")
    assert lb["delta"] == 1.0 and lb["lb95"] > 0
    # dedup keeps LAST paqkv row
    paired2 = _pair_rows(bmr[:1], [{"doc": "d0", "qi": 0, "paqkv_0.05": 0.0},
                                   {"doc": "d0", "qi": 0, "paqkv_0.05": 1.0}], [])
    assert paired2[0]["paqkv"] == 1.0
    # verdict tree + floors
    assert classify(0.04, 444, 80) == "PAQKV_BEATS_BM25"
    assert classify(-0.01, 444, 80) == "BM25_MATCHES_METHOD_STOP"
    assert classify(0.04, 100, 80) == "INSUFFICIENT_POWER"
    assert classify(None, 444, 80) == "INSUFFICIENT_POWER"
    print("paq_bm25_baseline selftest: OK (bm25 rank, empty guards, matched 5%-page budget == retrieval arm, "
          "hybrid text merge, join/dedup, cluster sign, verdict tree)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU — per-page text cache (upstream benchmark text + tesseract fill for empty pages)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _ocr_page(relpath: str) -> Tuple[str, str]:
    """Worker: tesseract (eng) on one page JPG via subprocess stdin. OMP_THREAD_LIMIT=1 (paqc_alr fix: tesseract's
    OpenMP spin-waits oversubscribe under a worker pool). Wide renders downscaled to OCR_MAX_W first."""
    import io
    abspath = os.path.join(K.IMAGE_ROOT, relpath)
    try:
        with open(abspath, "rb") as f:
            jpg = f.read()
        from PIL import Image
        img = Image.open(io.BytesIO(jpg))
        if img.width > OCR_MAX_W:
            img = img.resize((OCR_MAX_W, int(img.height * OCR_MAX_W / img.width)))
            buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=85); jpg = buf.getvalue()
        env = dict(os.environ, OMP_THREAD_LIMIT="1")
        r = subprocess.run(["tesseract", "stdin", "stdout"], input=jpg, capture_output=True, timeout=120, env=env)
        return relpath, (r.stdout.decode("utf-8", "replace") if r.returncode == 0 else "")
    except Exception:
        return relpath, ""


def build_pagetext(workers: int = 12):
    """Build/refresh the HYBRID per-page text cache for the pin's mmlongdoc docs. Resume-safe (existing entries
    kept). Records per-page source provenance + coverage counts."""
    docs = pin_docs()
    upstream = load_upstream_page_texts()
    cache = {"meta": {}, "pages": {}}
    if os.path.exists(PAGETEXT_OUT):
        cache = json.load(open(PAGETEXT_OUT))
    pages = cache["pages"]
    need_ocr = []
    for d in docs:
        ut = upstream.get(d["doc_name"], {})
        for pth in d["page_images"]:
            if pth in pages:
                continue
            up = ut.get(pth, "")
            if up.strip():
                pages[pth] = {"t": up, "src": "upstream"}
            else:
                need_ocr.append(pth)
    print(f"[pagetext] upstream-filled={sum(1 for v in pages.values() if v['src']=='upstream')} "
          f"need_ocr={len(need_ocr)} already_cached={len(pages) - len(need_ocr) if False else len(pages)}", flush=True)
    if need_ocr:
        import multiprocessing as mp
        t0 = time.time()
        with mp.Pool(workers) as pool:
            for i, (relpath, txt) in enumerate(pool.imap_unordered(_ocr_page, need_ocr, chunksize=4)):
                pages[relpath] = {"t": txt, "src": "ocr" if txt.strip() else "none"}
                if (i + 1) % 100 == 0:
                    print(f"  [ocr] {i+1}/{len(need_ocr)} ({time.time()-t0:.0f}s)", flush=True)
        print(f"  [ocr] done {len(need_ocr)} pages in {time.time()-t0:.0f}s", flush=True)
    src_counts = collections.Counter(v["src"] for v in pages.values())
    n_pin_pages = sum(d["n_pages"] for d in docs)
    covered = sum(1 for d in docs for pth in d["page_images"] if pth in pages)
    cache["meta"] = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "cell": CELL, "pin": PIN,
        "source_decision": "HYBRID: MMLongBench-Doc upstream page_text_list (text_mmlongdoc_K*.jsonl) where "
                           "non-empty; tesseract 4.1.1 (eng, subprocess, OMP_THREAD_LIMIT=1) OCR of the page "
                           "JPG for upstream-empty pages (821/2919; slide-deck text is burned into the render); "
                           "no PDFs exist in data/ so a PyMuPDF text-layer pass is impossible.",
        "n_pin_pages": n_pin_pages, "n_covered": covered, "source_counts": dict(src_counts),
        "tokenizer": "re.findall(r'\\\\w+', lower) (== kg1_screen score_vrag)",
    }
    json.dump(cache, open(PAGETEXT_OUT, "w"))
    print(f"[pagetext] wrote {PAGETEXT_OUT}: {covered}/{n_pin_pages} pin pages, sources={dict(src_counts)}", flush=True)
    assert covered == n_pin_pages, "page-text cache does not cover the pin — investigate before GPU"


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU — frozen bar (write BEFORE any GPU; --run refuses without it)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def freeze_meta():
    import stat
    if os.path.exists(META_OUT):
        print(f"[freeze] {META_OUT} already exists (frozen) — not overwriting")
        return json.load(open(META_OUT))
    meta = {
        "name": "BM25 lexical page-selection baseline @5% — mmlongdoc cell (scoped-paper prereq item 4)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pin": PIN, "pin_sha256": hashlib.sha256(open(PIN, "rb").read()).hexdigest(),
        "cell": CELL, "budget": B,
        "sealed_set_UNTOUCHED": "research/paqb_fresh_pin.json NOT read/used",
        "design": {
            "ranking": "Okapi BM25 (rank_bm25) over HYBRID per-page text (see paq_bm25_pagetext.json meta), "
                       "query = the item's question, tokenizer \\w+ lower",
            "selection": "Q.select_budget(bm25_scores, [1]*n_pages, 0.05) — IDENTICAL page-budget accounting "
                         "to retrieval_fresh (paq_retrieval_arms.phase_b)",
            "read": "IDENTICAL read path to every arm: kg1_screen.load_reader (Qwen3-VL-8B sdpa) + "
                    "render_context(item, keep) + mmlb_scoring.score_item; target_tokens from the pin",
            "comparators_cached": {"paqkv@5%": PAQKV_ROWS, "retrieval_fresh/full/oracle": CACHED_RESULTS},
        },
        "PRIMARY_BAR": "doc-cluster LB95(paqkv@5% - bm25@5%) > 0 on mmlongdoc (paq.cluster_lb95, seed 0, "
                       "n_boot 10000, LB95 = 2.5th pct) -> PAQKV_BEATS_BM25: the paper keeps its honest "
                       "lexical lower-anchor AND the method beats it at matched budget.",
        "EXPECTATION": "bm25 mean WELL BELOW retrieval_fresh 0.3254 (28% of pages have no text channel at all; "
                       "the cell is visual) — bm25 is an honest lower-anchor, NOT a competitor bar. "
                       "Point prediction: bm25 in [0.15, 0.30].",
        "SECONDARY_reported_not_gated": [
            "LB95(retrieval_fresh - bm25) (how much the visual retriever adds over lexical)",
            "bm25 gold-page recall (Q.needle_cov) vs the cell's known selector recalls",
            "bm25 accuracy on the upstream-text-rich vs OCR-only doc strata (exploratory)"],
        "POWER_FLOORS": {"Q_FLOOR": Q_FLOOR, "D_FLOOR": D_FLOOR, "expected": {"n_q": 444, "n_docs": 80}},
        "MISSINGNESS": "complete-case pairing; per-arm n reported; bm25 rows are expected complete (small reads); "
                       "any OOM/skip recorded as bm25=None and reported",
        "STOP_rule": "LB95(paqkv - bm25) <= 0 -> BM25_MATCHES_METHOD_STOP: a text-only ranker matches the "
                     "method on the confirmed cell -> escalate to orchestrator + off-meter Sol review before "
                     "any paper claim.",
    }
    json.dump(meta, open(META_OUT, "w"), indent=2)
    os.chmod(META_OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"[frozen] {META_OUT} (chmod 444)")
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU — read bm25-selected pages (orchestrator runs this)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def run(limit: int = 0):
    assert os.path.exists(META_OUT), f"frozen bar {META_OUT} missing — run --freeze first (discipline)"
    assert os.path.exists(PAGETEXT_OUT), f"{PAGETEXT_OUT} missing — run --pagetext first"
    import torch
    cache = json.load(open(PAGETEXT_OUT))
    pages_txt = cache["pages"]
    docs = pin_docs()
    if limit:
        docs = docs[:limit]
    for d in docs:                                        # coverage gate BEFORE loading the model
        for pth in d["page_images"]:
            assert pth in pages_txt, f"page text missing for {pth} — rerun --pagetext"
    done = set()
    if os.path.exists(RESULTS_OUT):
        for l in open(RESULTS_OUT):
            try:
                r = json.loads(l); done.add((r["doc_name"], r["qi"]))
            except Exception:
                pass
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_bm25 {os.getpid()} {time.time()}\n")
    else:
        print("[warn] .haste_gpu.lock present — another GPU job? proceeding (single-owner assumed).")
    try:
        reader, _ = K.load_reader()
        out_f = open(RESULTS_OUT, "a")
        for d in docs:
            dn = d["doc_name"]; n = d["n_pages"]
            ptoks = [tok(pages_txt[pth]["t"]) for pth in d["page_images"]]
            n_text = sum(1 for t in ptoks if t)
            for qi, q in enumerate(d["queries"]):
                if (dn, qi) in done:
                    continue
                scores = bm25_page_scores(ptoks, tok(q["question"]))
                keep = select_bm25(scores, n)
                item = {"task": "docqa", "orig_id": dn, "doc_name": dn,
                        "question": q["question"], "answer": q["answer"], "answer_format": q.get("answer_format"),
                        "gold": {"gold_page_indices": q["gold_page_indices"]},
                        "context_spec": {"page_images": d["page_images"], "n_pages": n},
                        "target_tokens": d["target_tokens"]}
                rec = {"cell": CELL, "doc_name": dn, "qi": qi, "qid": q["id"], "n_pages": n,
                       "n_pages_with_text": n_text, "keep": keep, "n_keep": len(keep),
                       "all_zero_scores": bool(max(scores) <= 0.0),
                       "gold": q["gold_page_indices"],
                       "gold_recall": Q.needle_cov(keep, q["gold_page_indices"]), "bm25": None}
                try:
                    txt, imgs, qq, sysp = K.render_context(item, keep or [0])
                    rec["bm25"] = mmlb_scoring.score_item(
                        "docqa", reader(txt, imgs, qq, sysp, item["target_tokens"])["output"], item)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["skip"] = "read-oom"
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
                print(f"  [bm25] {dn[:20]:20s} q{qi} keep={len(keep)}/{n} rec={rec['gold_recall']} "
                      f"acc={rec['bm25']}", flush=True)
        out_f.close()
        del reader; torch.cuda.empty_cache()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")
    verdict()


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU — verdict
# ════════════════════════════════════════════════════════════════════════════════════════════════

def verdict():
    meta = json.load(open(META_OUT))
    dedup = {}
    for l in open(RESULTS_OUT):
        r = json.loads(l); dedup[(r["doc_name"], r["qi"])] = r
    bm25_rows = list(dedup.values())
    paqkv_rows = [json.loads(l) for l in open(PAQKV_ROWS)]
    cached_rows = [json.loads(l) for l in open(CACHED_RESULTS)]
    paired = _pair_rows(bm25_rows, paqkv_rows, cached_rows)

    pk = [p for p in paired if p["bm25"] is not None and p["paqkv"] is not None]
    n_docs = len({p["doc_name"] for p in pk})
    primary = _cl(paired, "paqkv", "bm25")
    rf_vs = _cl(paired, "rf", "bm25")
    full_vs = _cl(paired, "full", "bm25")
    mean = lambda k, rows: (lambda v: round(sum(v) / len(v), 4) if v else None)(
        [x[k] for x in rows if x.get(k) is not None])
    vd = classify(primary["lb95"] if primary else None, len(pk), n_docs)
    out = {
        "verdict": vd, "cell": CELL, "b": B,
        "n_bm25_rows": len(bm25_rows), "n_paired_paqkv": len(pk), "n_docs": n_docs,
        "n_bm25_missing": sum(1 for p in paired if p["bm25"] is None),
        "n_all_zero_scores": sum(1 for p in paired if p.get("all_zero_scores")),
        "means": {"bm25": mean("bm25", paired), "paqkv": mean("paqkv", paired), "rf": mean("rf", paired),
                  "full": mean("full", paired), "oracle": mean("oracle", paired),
                  "bm25_gold_recall": mean("gold_recall_bm25", paired)},
        "PRIMARY_LB95_paqkv_minus_bm25": primary,
        "SECONDARY_LB95_rf_minus_bm25": rf_vs,
        "SECONDARY_LB95_full_minus_bm25": full_vs,
        "frozen_bar": meta["PRIMARY_BAR"],
        "provenance": {"pin": PIN, "pagetext": PAGETEXT_OUT, "paqkv_rows": PAQKV_ROWS,
                       "cached_results": CACHED_RESULTS, "meta": META_OUT,
                       "pagetext_sources": json.load(open(PAGETEXT_OUT))["meta"].get("source_counts")},
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=2)
    print("=" * 100)
    print(f"BM25 LEXICAL BASELINE — mmlongdoc @ b={B} (doc-cluster LB95, seed 0)")
    print("=" * 100)
    m = out["means"]
    print(f"  bm25={m['bm25']}  (gold-recall {m['bm25_gold_recall']})  | paqkv={m['paqkv']}  rf={m['rf']}  "
          f"full={m['full']}  oracle={m['oracle']}")
    print(f"  PRIMARY  LB95(paqkv - bm25) = {primary}")
    print(f"  SECONDARY LB95(rf - bm25)   = {rf_vs}")
    print(f"  VERDICT: {vd}   (missing bm25 rows: {out['n_bm25_missing']}; all-zero-score queries: "
          f"{out['n_all_zero_scores']})")
    print(f"[written] {VERDICT_OUT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pagetext", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="doc limit for a smoke --run")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.pagetext:
        build_pagetext(args.workers); return
    if args.freeze:
        freeze_meta(); return
    if args.run:
        run(args.limit); return
    if args.verdict:
        verdict(); return
    ap.error("pass --selftest | --pagetext | --freeze | --run [--limit N] | --verdict")


if __name__ == "__main__":
    main()
