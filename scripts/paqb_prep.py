#!/usr/bin/env python
"""paqb_prep — PAQ-T-LoRA **Path-B** CPU prep (data + harness). NO GPU, NO training here.

Spec (source of truth): research/design_notes/paqb_data_harness_spec_2026-07-16.md.
Discipline (baked in, do NOT relax): research/design_notes/paqt_lora_calibration_design_2026-07-16.md §8 +
the round-2 review addendum. Reuses the FROZEN scripts/paq.py, paq_t_gate.py machinery (imported, never edited).

WHAT THIS FILE BUILDS (all CPU-testable now):
  1. build_fresh_pin(exclude=<80-doc confirm pin>) -> research/paqb_fresh_pin.json.
     The SEALED one-touch FINAL test set (73 LongDocURL + 45 MMLongDoc docs = eligible \\ pinned). It is BUILT
     here but NEVER evaluated here (the 80-doc pin is development-only; the fresh set is sealed — round-2 review
     PROGRAM-LEVEL constraint). Reuses paq.build_pin's eligibility block VERBATIM.
  2. bench_phash_index() -> research/paqb_bench_phash.json : a 64-bit pHash (+dHash corroborator) over ALL
     benchmark pages (longdocurl + mmlongbench-doc under kg1 IMAGE_ROOT). + provenance_filter(mpdocvqa_docs):
     excludes any training doc with a page within Hamming<=6 of any benchmark page AND a source-doc-id (text)
     check. pHash ALONE is insufficient (round-2 review) -> the id check is the mandatory second signal (OCR is
     unavailable on this host; MP-DocVQA doc_ids are UCSF industry-doc ids, disjoint from our report/slide slugs).
  3. per_head_mixture harness: a REGULARIZED linear mixture over the (nL*nH)=1152 per-(layer,head) question->page
     scores (L2/L1 logistic ranking), selected by doc-level EXTERNAL CV. TRANSFER GATE = paired doc-cluster
     LB95(mixture - externally-selected-single-head) > 0 (reuses paq.cluster_lb95). The gate runs on DEV features
     (external held-out / the 80-doc pin) — NEVER on the sealed fresh set. The RAW per-(layer,head,page) feature
     dump is GPU-gated: dump_raw_features() is a documented stub (reuses paq_t_gate.score's hook, persists `pg`).
  4. fetch_mpdocvqa_val(): one-time HF fetch of lmms-lab/MP-DocVQA val (IPv4 forced).

Usage: --selftest (CPU, all synthetic) | --build-fresh | --bench-phash [--workers N] | --fetch-mpdocvqa |
       --dump-raw (GPU STUB; orchestrator only). Commit NOTHING (orchestrator owns git + freezing).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import paq as P
import paq_t_gate as G
import qselect_kv as Q
import c1_selector as C1

# ── paths / constants ──
CONFIRM_PIN = P.CONFIRM_PIN                              # the 80-doc DEV pin (frozen)
FRESH_PIN = "research/paqb_fresh_pin.json"              # SEALED final-test pin (this file emits it)
BENCH_PHASH = "research/paqb_bench_phash.json"          # benchmark pHash reference index
PROVENANCE = "research/paqb_provenance.json"           # per training-doc keep/exclude report
MIXTURE_FROZEN = "research/paqb_mixture_frozen.json"   # ONE frozen mixture w + config (emitted at real-run time)
RAW_FEATURES = "research/paqb_raw_features.json"       # GPU dump target (dump_raw_features stub)

IMAGE_ROOT = K.IMAGE_ROOT                               # data/mmlongbench/mmlb_image
# cell name (pin) -> image subdir. mmlongdoc's images live under mmlongbench-doc/ (P.CELL_IMG_PREFIX).
BENCH_CELLS = {"longdocurl": "longdocurl", "mmlongdoc": "mmlongbench-doc"}

# provenance (frozen thresholds — auditable)
PHASH_HASH_SIZE = 8                                     # 8x8 low-freq block -> 64-bit hash
PHASH_HIGHFREQ_FACTOR = 4                               # DCT computed on 32x32
PHASH_HAMMING_THRESH = 6                                # exclude training doc if any page <= this from a bench page
ID_MATCH_MIN_LEN = 6                                    # min normalized-stem length for a substring id match

B_R = 0.05                                              # recall@b budget (matches the recall gate)
MP_DOCVQA_REPO = "lmms-lab/MP-DocVQA"

MEAN_DIST = "mmlb_image dir tree scanned in document order per cell"


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 1. FRESH HELD-OUT PIN  (eligible \ pinned) — reuses paq.build_pin's eligibility block VERBATIM
# ════════════════════════════════════════════════════════════════════════════════════════════════

def pinned_doc_names(pin_path: str = CONFIRM_PIN) -> Set[Tuple[str, str]]:
    """(cell, doc_name) pairs of the 80-doc-per-cell development pin — the exclude set for the fresh pin."""
    o = json.load(open(pin_path))
    return {(d["cell"], d["doc_name"]) for d in o["docs"]}


def _cell_eligible(cell: str, fn: str, max_pages: int) -> List[Dict]:
    """The eligibility block from paq.build_pin (scripts/paq.py:281-306), reproduced VERBATIM so the fresh set
    is derived by the identical criterion (>=3 gold-bearing queries, union own-doc pages <= max_pages)."""
    path = os.path.join(P.DOCQA_DIR, fn)
    by = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        by[r["doc_name"]].append(r)
    eligible = []
    for dn, rs in by.items():
        rs = [r for r in rs if (r.get("ans_page_list") or [])]
        if len(rs) < 3:
            continue
        own = {}
        for r in rs:
            for p in r["page_list"]:
                if P._docof(p) == dn:
                    own[P._pageno(p)] = p            # page number -> image path (dedup)
        pages = [own[k] for k in sorted(own)]        # doc pages in page-number order
        if not pages or len(pages) > max_pages:
            continue
        num2idx = {P._pageno(p): i for i, p in enumerate(pages)}
        queries = []
        for r in rs:
            gi = sorted(num2idx[a] for a in (r["ans_page_list"] or []) if a in num2idx)
            if not gi:
                continue
            queries.append({"id": r["id"], "question": r["question"], "answer": r["answer"],
                            "answer_format": r.get("answer_format"), "gold_page_indices": gi,
                            "answer_sources": r.get("answer_sources"), "answer_len": len(str(r["answer"]))})
        if len(queries) < 3:
            continue
        eligible.append({"cell": cell, "doc_name": dn, "n_pages": len(pages),
                         "page_images": pages, "target_tokens": 65536, "queries": queries})
    return eligible


def build_fresh_pin(exclude: Optional[Set[Tuple[str, str]]] = None, out_path: str = FRESH_PIN,
                    max_pages: int = P.MAX_UNION_PAGES) -> Dict:
    """Emit the SEALED fresh held-out pin = (eligible \\ pinned) per cell. Same schema as the confirm pin so the
    downstream final-eval harness reads it identically. NOT frozen here (orchestrator chmod-444 + sha256)."""
    if exclude is None:
        exclude = pinned_doc_names()
    if os.path.exists(out_path) and not os.access(out_path, os.W_OK):
        raise PermissionError(f"{out_path} is read-only (frozen) — refusing to clobber.")
    manifest = {"pin": "PAQ-B-FRESH-HELDOUT (SEALED one-touch final test; NOT evaluated during dev)",
                "derivation": "eligible \\ pinned; eligibility block == paq.build_pin VERBATIM",
                "excluded_dev_pin": os.path.basename(CONFIRM_PIN), "n_excluded_docs": len(exclude),
                "regime": "prefill-once-ask-many-PAGE-ROUTING", "max_union_pages": max_pages,
                "doc_context": "union of own-doc page images across the doc's K64 queries",
                "cells": {}, "source_sha256": {}, "SEALED": True}
    docs_out = []
    for cell, fn in P.CELL_FILES.items():
        manifest["source_sha256"][fn] = hashlib.sha256(open(os.path.join(P.DOCQA_DIR, fn), "rb").read()).hexdigest()[:16]
        eligible = _cell_eligible(cell, fn, max_pages)
        fresh = [d for d in eligible if (cell, d["doc_name"]) not in exclude]
        for d in fresh:
            d["diversity"] = P.doc_diversity(d["queries"], d["n_pages"])
        docs_out.extend(fresh)
        nqs = sum(len(d["queries"]) for d in fresh)
        manifest["cells"][cell] = {"n_docs": len(fresh), "n_queries": nqs,
                                   "mean_pages": round(sum(d["n_pages"] for d in fresh) / max(1, len(fresh)), 1),
                                   "eligible_docs": len(eligible),
                                   "pinned_excluded": sum(1 for e in eligible if (cell, e["doc_name"]) in exclude)}
    obj = {"manifest": manifest, "docs": docs_out}
    json.dump(obj, open(out_path, "w"), indent=1)
    manifest["pin_sha256"] = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    json.dump(obj, open(out_path, "w"), indent=1)       # rewrite with self-hash for the orchestrator to freeze
    print(json.dumps(manifest, indent=2))
    print(f"[written] {out_path}  (SEALED; NOT frozen — orchestrator chmod-444 + records sha256; DO NOT eval here)")
    return obj


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 2. PROVENANCE — perceptual pHash reference over ALL benchmark pages + a filter (pHash + source-id)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def phash64(path_or_img, hash_size: int = PHASH_HASH_SIZE, highfreq: int = PHASH_HIGHFREQ_FACTOR) -> int:
    """64-bit perceptual pHash (PIL + numpy + scipy.fftpack), the standard imagehash.phash algorithm:
    grayscale -> resize to (hash_size*highfreq)^2 -> 2-D DCT -> keep top-left hash_size^2 low-freq block ->
    median-threshold -> 64-bit int (MSB first). imagehash is absent on this host so we implement it directly."""
    from PIL import Image
    import scipy.fftpack as fft
    img = Image.open(path_or_img) if isinstance(path_or_img, str) else path_or_img
    side = hash_size * highfreq
    img = img.convert("L").resize((side, side), Image.LANCZOS)
    px = np.asarray(img, dtype=np.float64)
    d = fft.dct(fft.dct(px, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:hash_size, :hash_size]
    bits = (low > np.median(low)).flatten()
    h = 0
    for bit in bits:
        h = (h << 1) | int(bit)
    return h


def dhash64(path_or_img, hash_size: int = PHASH_HASH_SIZE) -> int:
    """64-bit difference hash (a cheap corroborator): grayscale -> resize (hash_size+1, hash_size) -> horizontal
    adjacent-pixel gradient sign -> 64-bit int."""
    from PIL import Image
    img = Image.open(path_or_img) if isinstance(path_or_img, str) else path_or_img
    img = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    px = np.asarray(img, dtype=np.int64)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    h = 0
    for bit in bits:
        h = (h << 1) | int(bit)
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _min_hamming_vec(q: int, bench_u64: np.ndarray) -> Tuple[int, int]:
    """Vectorized nearest-neighbour Hamming distance of a query 64-bit hash to a (N,) uint64 benchmark array.
    Returns (min_distance, argmin_index). popcount via unpackbits (bit order is irrelevant for a set-bit count)."""
    x = bench_u64 ^ np.uint64(q)                                      # (N,) uint64
    bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1)      # (N, 64)
    d = bits.sum(axis=1)
    i = int(np.argmin(d))
    return int(d[i]), i


def _iter_bench_pages():
    """Yield (cell, doc_name, relpath) for every benchmark page image (relpath is relative to IMAGE_ROOT)."""
    for cell, subdir in BENCH_CELLS.items():
        root = os.path.join(IMAGE_ROOT, subdir)
        if not os.path.isdir(root):
            continue
        for doc in sorted(os.listdir(root)):
            dpath = os.path.join(root, doc)
            if not os.path.isdir(dpath):
                continue
            for fn in sorted(os.listdir(dpath)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    yield cell, doc, os.path.join(subdir, doc, fn)


def _phash_worker(relpath: str) -> Tuple[str, Optional[int], Optional[int]]:
    try:
        return relpath, phash64(os.path.join(IMAGE_ROOT, relpath)), dhash64(os.path.join(IMAGE_ROOT, relpath))
    except Exception as e:                                            # corrupt/unreadable page -> logged, skipped
        return relpath, None, str(e)  # type: ignore


def bench_phash_index(out_path: str = BENCH_PHASH, workers: Optional[int] = None) -> Dict:
    """Compute a 64-bit pHash (+dHash) over ALL benchmark pages and cache to out_path. Also records the set of
    benchmark doc_names for the source-id provenance check. CPU-only; parallelized with a process Pool."""
    pages = list(_iter_bench_pages())
    print(f"[phash] hashing {len(pages)} benchmark pages under {IMAGE_ROOT} ...", flush=True)
    t0 = time.time()
    index: Dict[str, Dict] = {}
    errors: List[Dict] = []
    meta_by = {rp: (c, d) for c, d, rp in pages}
    relpaths = [rp for _, _, rp in pages]
    workers = workers or min(24, (os.cpu_count() or 4))
    from multiprocessing import Pool
    with Pool(workers) as pool:
        for i, (rp, ph, dh) in enumerate(pool.imap_unordered(_phash_worker, relpaths, chunksize=64)):
            c, d = meta_by[rp]
            if ph is None:
                errors.append({"relpath": rp, "error": dh}); continue
            index[rp] = {"phash": ph, "dhash": dh, "doc": d, "cell": c}
            if (i + 1) % 5000 == 0:
                print(f"  [phash] {i + 1}/{len(relpaths)}  ({time.time() - t0:.0f}s)", flush=True)
    bench_doc_ids = sorted({v["doc"] for v in index.values()})
    out = {"meta": {"hash_size": PHASH_HASH_SIZE, "highfreq_factor": PHASH_HIGHFREQ_FACTOR,
                    "hamming_thresh": PHASH_HAMMING_THRESH, "id_match_min_len": ID_MATCH_MIN_LEN,
                    "n_pages": len(index), "n_errors": len(errors), "cells": list(BENCH_CELLS),
                    "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1)},
           "bench_doc_ids": bench_doc_ids, "index": index, "errors": errors}
    json.dump(out, open(out_path, "w"))
    print(f"[phash] wrote {out_path}: {len(index)} pages, {len(bench_doc_ids)} docs, {len(errors)} errors, "
          f"{time.time() - t0:.0f}s (NOT frozen — orchestrator freezes thresholds+file)", flush=True)
    return out


def _norm_id(s: str) -> str:
    """Normalize a doc identifier for the source-id check: lowercase, drop extension, keep [a-z0-9]."""
    s = os.path.splitext(str(s))[0].lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _source_id_match(train_id: str, bench_ids: Set[str]) -> Optional[str]:
    """Return the matching benchmark doc_name if the normalized training id equals a benchmark id, or one
    contains the other with length >= ID_MATCH_MIN_LEN (conservative substring). Else None."""
    tn = _norm_id(train_id)
    if not tn:
        return None
    for bid in bench_ids:
        bn = _norm_id(bid)
        if not bn:
            continue
        if tn == bn:
            return bid
        if len(tn) >= ID_MATCH_MIN_LEN and len(bn) >= ID_MATCH_MIN_LEN and (tn in bn or bn in tn):
            return bid
    return None


def provenance_filter(mpdocvqa_docs: List[Dict], index_path: str = BENCH_PHASH,
                      thresh: int = PHASH_HAMMING_THRESH, out_path: Optional[str] = PROVENANCE,
                      bench_index: Optional[Dict] = None) -> Dict:
    """Exclude any training DOC (kept only if BOTH checks clear):
        (i)  pHash: min Hamming over all its pages to any benchmark page > thresh, AND
        (ii) source-id: its doc_id does not match any benchmark doc_name.
    mpdocvqa_docs: [{doc_id, pages:[{phash} | {path}]}]. Returns per-doc report + kept/excluded counts.
    (round-2 review: pHash alone is insufficient -> the id check is the mandatory second, non-perceptual signal.)"""
    idx = bench_index if bench_index is not None else json.load(open(index_path))
    bench_u64 = np.array([v["phash"] for v in idx["index"].values()], dtype=np.uint64)
    bench_relpaths = list(idx["index"].keys())
    bench_ids = set(idx["bench_doc_ids"])
    report = []
    for d in mpdocvqa_docs:
        did = str(d["doc_id"])
        id_hit = _source_id_match(did, bench_ids)
        min_h, nearest = 65, None
        for pg in d.get("pages", []):
            ph = pg["phash"] if "phash" in pg else phash64(pg["path"])
            h, j = _min_hamming_vec(ph, bench_u64)
            if h < min_h:
                min_h, nearest = h, bench_relpaths[j]
        phash_hit = min_h <= thresh
        excluded = phash_hit or (id_hit is not None)
        reason = ([] + (["phash<=%d" % thresh] if phash_hit else []) + (["source_id"] if id_hit else []))
        report.append({"doc_id": did, "kept": not excluded, "min_hamming": min_h,
                       "nearest_benchmark_page": nearest, "source_id_match": id_hit,
                       "exclude_reason": reason})
    kept = [r for r in report if r["kept"]]
    out = {"thresh": thresh, "n_docs": len(report), "n_kept": len(kept), "n_excluded": len(report) - len(kept),
           "kept_doc_ids": [r["doc_id"] for r in kept], "report": report}
    if out_path:
        json.dump(out, open(out_path, "w"), indent=1)
        print(f"[provenance] {out['n_kept']}/{out['n_docs']} docs kept ({out['n_excluded']} excluded) -> {out_path}")
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 3. PER-HEAD MIXTURE — regularized linear mixture over 1152 per-(layer,head) question->page scores
#    external-doc CV selection; TRANSFER GATE = LB95(mixture - externally-selected single head) > 0.
#    Feature record: {cell, doc_name, qi, n_pages, gold:[...], S: (H, n_pages) list-of-lists}.
# ════════════════════════════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIGS = (
    [{"phi": "identity", "temp": 1.0, "C": c, "penalty": "l2", "n_neg": 3, "seed": 0} for c in (0.1, 1.0, 10.0)] +
    [{"phi": "zscore", "temp": 1.0, "C": c, "penalty": "l2", "n_neg": 3, "seed": 0} for c in (0.1, 1.0, 10.0)] +
    [{"phi": "softmax", "temp": t, "C": 1.0, "penalty": "l2", "n_neg": 3, "seed": 0} for t in (0.5, 1.0)] +
    [{"phi": "zscore", "temp": 1.0, "C": 1.0, "penalty": "l1", "n_neg": 3, "seed": 0}]     # sparse-mixture ablation
)


def _apply_phi(S: np.ndarray, phi: str, temp: float = 1.0) -> np.ndarray:
    """Per-(head,query) normalization of the (H, n_pages) score matrix (chosen externally; anti-leak)."""
    S = np.asarray(S, dtype=np.float64)
    if phi == "identity":
        return S
    if phi == "zscore":
        mu = S.mean(axis=1, keepdims=True); sd = S.std(axis=1, keepdims=True) + 1e-9
        return (S - mu) / sd
    if phi == "softmax":
        z = S / max(1e-6, temp); z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z); return e / (e.sum(axis=1, keepdims=True) + 1e-12)
    raise ValueError(f"unknown phi {phi}")


def _mixture_scores(S: np.ndarray, w: np.ndarray, phi: str, temp: float) -> np.ndarray:
    """Per-page mixture score f(page) = sum_lh w_lh * phi(S)[lh, page]."""
    return np.asarray(w, dtype=np.float64) @ _apply_phi(S, phi, temp)


def _recall_of_scores(scores, gold, n, r: float = B_R) -> float:
    """recall@b of a per-page score vector (reuses the recall-gate's select_budget + needle_cov)."""
    return G.recall_at_b([float(x) for x in scores], list(gold), n, r)


def _build_pairs(recs: List[Dict], phi: str, temp: float, n_neg: int, seed: int):
    """Pairwise ranking design matrix: for each gold page, form (gold - neg) diffs (label 1) + the mirror
    (label 0). neg = the top self-mined hard-negative (highest mean-head phi among non-gold) + random non-gold
    (CAPS self-mining; matches the LoRA loss it de-risks)."""
    X, y = [], []
    rng = random.Random(seed)
    for rec in recs:
        S = np.asarray(rec["S"], dtype=np.float64); n = rec["n_pages"]; gold = set(rec["gold"])
        if not gold or len(gold) >= n:
            continue
        phiS = _apply_phi(S, phi, temp)                     # (H, n_pages)
        nongold = [p for p in range(n) if p not in gold]
        if not nongold:
            continue
        meanhead = phiS.mean(axis=0)
        hard = sorted(nongold, key=lambda p: -meanhead[p])[:1]
        rand = rng.sample(nongold, min(max(0, n_neg - 1), len(nongold)))
        negs = list(dict.fromkeys(hard + rand))
        for g in gold:
            for ng in negs:
                diff = phiS[:, g] - phiS[:, ng]
                X.append(diff); y.append(1)
                X.append(-diff); y.append(0)
    return np.asarray(X), np.asarray(y)


def train_mixture(recs: List[Dict], config: Dict) -> np.ndarray:
    """Fit ONE regularized linear ranking mixture w in R^H via pairwise logistic. CPU, sklearn."""
    from sklearn.linear_model import LogisticRegression
    X, y = _build_pairs(recs, config["phi"], config["temp"], config.get("n_neg", 3), config.get("seed", 0))
    H = int(np.asarray(recs[0]["S"]).shape[0])
    if len(X) == 0 or len(set(y.tolist())) < 2:
        return np.zeros(H)
    pen = config.get("penalty", "l2")
    clf = LogisticRegression(C=config["C"], fit_intercept=False, max_iter=5000, penalty=pen,
                             solver="liblinear" if pen == "l1" else "lbfgs")
    clf.fit(X, y)
    return clf.coef_[0]


def _doc_folds(recs: List[Dict], k: int, seed: int) -> List[Set[Tuple[str, str]]]:
    """External CV folds SPLIT BY DOCUMENT (never by query; anti-leak, mirrors expert_head_cv's doc split)."""
    docs = sorted({(r["cell"], r["doc_name"]) for r in recs})
    rng = random.Random(seed); rng.shuffle(docs)
    folds: List[Set[Tuple[str, str]]] = [set() for _ in range(k)]
    for i, d in enumerate(docs):
        folds[i % k].add(d)
    return [f for f in folds if f]


def select_mixture_cv(dev_recs: List[Dict], configs: Sequence[Dict] = DEFAULT_CONFIGS, k: int = 4,
                      seed: int = 0) -> Dict:
    """Pick phi/temp/C/penalty by held-out-DOC CV on OFF-benchmark dev; refit ONE frozen w on all dev. Anti-leak:
    NOTHING is chosen on the eval set. Returns {config, cv_recall, w, all_configs}."""
    scored = []
    for cfg in configs:
        folds = _doc_folds(dev_recs, k, seed)
        heldout = []
        for fi in range(len(folds)):
            test_docs = folds[fi]
            train = [r for r in dev_recs if (r["cell"], r["doc_name"]) not in test_docs]
            test = [r for r in dev_recs if (r["cell"], r["doc_name"]) in test_docs]
            if not train or not test:
                continue
            w = train_mixture(train, cfg)
            for rec in test:
                sc = _mixture_scores(np.asarray(rec["S"], float), w, cfg["phi"], cfg["temp"])
                heldout.append(_recall_of_scores(sc, rec["gold"], rec["n_pages"]))
        scored.append({"config": cfg, "cv_recall": (sum(heldout) / len(heldout)) if heldout else 0.0})
    best = max(scored, key=lambda s: s["cv_recall"])
    w_frozen = train_mixture(dev_recs, best["config"])
    return {"config": best["config"], "cv_recall": best["cv_recall"], "w": [float(x) for x in w_frozen],
            "all_configs": scored}


def select_single_head_cv(dev_recs: List[Dict], k: int = 4, seed: int = 0) -> Dict:
    """The transfer-gate BASELINE: the best SINGLE (layer,head) chosen on the SAME external dev by held-out-DOC CV
    (NOT the benchmark-picked heads — those are diagnostic-only). Returns {frozen_head, cv_recall, picks}."""
    H = int(np.asarray(dev_recs[0]["S"]).shape[0])

    def head_recall(h, rs):
        return sum(_recall_of_scores(np.asarray(r["S"], float)[h], r["gold"], r["n_pages"]) for r in rs) / len(rs)

    folds = _doc_folds(dev_recs, k, seed)
    heldout, picks = [], []
    for fi in range(len(folds)):
        test_docs = folds[fi]
        train = [r for r in dev_recs if (r["cell"], r["doc_name"]) not in test_docs]
        test = [r for r in dev_recs if (r["cell"], r["doc_name"]) in test_docs]
        if not train or not test:
            continue
        best_h = max(range(H), key=lambda h: head_recall(h, train))
        picks.append(best_h)
        for r in test:
            heldout.append(_recall_of_scores(np.asarray(r["S"], float)[best_h], r["gold"], r["n_pages"]))
    frozen_head = max(range(H), key=lambda h: head_recall(h, dev_recs))
    return {"frozen_head": frozen_head, "cv_recall": (sum(heldout) / len(heldout)) if heldout else 0.0,
            "picks": picks}


def transfer_gate(eval_recs: List[Dict], mixture: Dict, single_head: Dict, r: float = B_R,
                  assert_not_fresh: bool = True) -> Dict:
    """THE cheapest transfer test (review §8(b)). Apply the FROZEN external mixture w and the FROZEN
    externally-selected single head to DEV eval features; paired doc-cluster LB95(mixture - single_head) per cell
    (reuses paq.cluster_lb95). GATE PASS = LB95 > 0 in every cell. If it does not clear -> a bigger Q/K LoRA is
    unlikely to -> STOP.

    DISCIPLINE: eval_recs MUST be DEV features (external held-out / the 80-doc pin), NEVER the sealed fresh set."""
    if assert_not_fresh:
        assert not any(str(rec.get("source", "")).startswith("fresh") for rec in eval_recs), \
            "transfer_gate must NOT run on the SEALED fresh set (round-2 review PROGRAM-LEVEL constraint)"
    w = np.asarray(mixture["w"], float); cfg = mixture["config"]; h = single_head["frozen_head"]
    rows = []
    for rec in eval_recs:
        S = np.asarray(rec["S"], float)
        rows.append({"cell": rec["cell"], "doc_name": rec["doc_name"],
                     "mixture": _recall_of_scores(_mixture_scores(S, w, cfg["phi"], cfg["temp"]),
                                                  rec["gold"], rec["n_pages"], r),
                     "single_head": _recall_of_scores(S[h], rec["gold"], rec["n_pages"], r)})
    cells = sorted({x["cell"] for x in rows})
    percell = {c: P.cluster_lb95([x for x in rows if x["cell"] == c], "mixture", "single_head") for c in cells}
    pooled = P.cluster_lb95(rows, "mixture", "single_head") if rows else None
    gate = bool(cells) and all(percell[c]["lb95"] > 0 for c in cells)
    mix_mean = {c: np.mean([x["mixture"] for x in rows if x["cell"] == c]) for c in cells}
    sh_mean = {c: np.mean([x["single_head"] for x in rows if x["cell"] == c]) for c in cells}
    return {"per_cell": percell, "pooled": pooled, "GATE_PASS": gate,
            "mixture_recall": {c: float(mix_mean[c]) for c in cells},
            "single_head_recall": {c: float(sh_mean[c]) for c in cells},
            "single_head_index": h, "n_rows": len(rows)}


# ── GPU STUB (documented; orchestrator runs on GPU) ──────────────────────────────────────────────
def dump_raw_features(pin_path: str, out_path: str = RAW_FEATURES, page_tokens: int = 256,
                      target_total: int = 16000, r: float = B_R, smoke: int = 0):
    """GPU-GATED STUB (do NOT run on CPU). Reuses paq_t_gate.score's frozen path (P._load_model_eager,
    P._find_decoder_attn, C1.image_token_runs, the mk(li) forward hook, past.crop(n_ctx)) but PERSISTS the raw
    per-(layer,head,page) matrix `pg` for every query instead of reducing to recall in-hook. Output rows:
        {cell, doc_name, qi, n_pages, gold, S: (nL*nH, n_pages) fp16}
    consumed by select_mixture_cv / select_single_head_cv / transfer_gate above. Two dump targets, IDENTICAL
    render/score config: the OFF-benchmark MP-DocVQA-val docs (post-provenance) and (final, one-touch) the
    sealed fresh pin. ~100KB/query fp16 -> external ~5k q ~0.5-1.3GB; fresh ~670 q ~70-170MB."""
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paqb_dump_raw {os.getpid()} {time.time()}\n")
    try:
        model, proc = P._load_model_eager()
        img_tok = model.config.image_token_id
        mods = P._find_decoder_attn(model); nL = len(mods)
        cap = {"runs": None, "mode": "off", "scores": {}}          # scores[layer] = (H, n_pages) cpu tensor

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
                qm = a[0].float().mean(dim=1)                       # (H, k) mean over question rows
                cap["scores"][li] = torch.stack([qm[:, s:e].mean(dim=1) for (s, e) in cap["runs"]], dim=1).cpu()
            return hook
        handles = [m.register_forward_hook(mk(i)) for i, (_, m) in enumerate(mods)]

        pin = json.load(open(pin_path)); docs = pin["docs"]
        if smoke:
            by = collections.defaultdict(list)
            for d in docs:
                by[d["cell"]].append(d)
            docs = sum(([by[c][i] for i in range(min(smoke, len(by[c])))] for c in sorted(by)), [])
        rows, Hn = [], None
        for d in docs:
            pages = d["page_images"]; n = len(pages)
            try:
                enc = P._coarse_content(proc, model, pages, page_tokens=page_tokens, target_total=target_total)
                ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
                assert len(runs) == n
                with torch.no_grad():
                    o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o
                del enc; torch.cuda.empty_cache()          # free prefill pixel_values + transient eager-attn buffers
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  {d['doc_name'][:24]} prefill-OOM skip", flush=True); continue
            cap["runs"] = runs
            for qi, qq in enumerate(d["queries"]):
                q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
                cap["scores"] = {}; cap["mode"] = "qt"
                try:
                    with torch.no_grad():
                        model(input_ids=torch.tensor([q_ids], device=model.device),
                              past_key_values=past, use_cache=True, output_attentions=False)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); cap["mode"] = "off"; past.crop(n_ctx); continue
                cap["mode"] = "off"; past.crop(n_ctx)              # KV-CACHE FIX: undo in-place question append
                if not cap["scores"]:
                    continue
                S = torch.cat([cap["scores"][li] for li in sorted(cap["scores"])], dim=0)   # (nL*nH, n_pages)
                Hn = S.shape[0]
                rows.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n,
                             "gold": qq["gold_page_indices"], "S": S.half().tolist()})
            del past; cap["scores"] = {}; torch.cuda.empty_cache()   # per-doc hygiene: drop KV + defrag before next
            print(f"  {d['cell']}/{d['doc_name'][:20]:20s} n={n} q={len(d['queries'])} dumped", flush=True)
        for h in handles:
            h.remove()
        del model; torch.cuda.empty_cache()
        out = {"page_tokens": page_tokens, "target_total": target_total, "r": r, "n_feats": Hn, "n_layers": nL,
               "pin": pin_path, "rows": rows}
        json.dump(out, open(out_path, "w"))
        print(f"[dump_raw] wrote {out_path} ({len(rows)} q, feats={Hn})", flush=True)
        return out
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 4. MP-DocVQA val fetch (one-time; IPv4 forced)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def fetch_mpdocvqa_val() -> Optional[str]:
    """One-time fetch of lmms-lab/MP-DocVQA VAL split (image-native parquet, ~4.7GB, answer_page_idx gold).
    Checks the HF cache first; forces IPv4; sets HF_HUB_OFFLINE=0 for this call only."""
    _ipv4()
    os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download
    try:
        cached = snapshot_download(MP_DOCVQA_REPO, repo_type="dataset", allow_patterns=["data/val-*"],
                                   local_files_only=True)
        print(f"[fetch] already cached -> {cached}")
        return cached
    except Exception:
        pass
    print(f"[fetch] downloading {MP_DOCVQA_REPO} val split (~4.7GB, IPv4) ...", flush=True)
    path = snapshot_download(MP_DOCVQA_REPO, repo_type="dataset", allow_patterns=["data/val-*"])
    print(f"[fetch] -> {path}")
    return path


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (CPU, all synthetic — no torch, no benchmark scan, no network)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _synth_doc(cell, doc, kind, n_pages=40, q_per_doc=4, spike=False):
    """Synthetic feature docs. H=8 heads, gold={0,1}, b=round(0.05*40)=2, distractor pages get 0.3 so index
    tie-breaks never leak gold. kinds:
      reliable : head0 finds gold0 ONLY -> single-head recall 0.5 (the honest globally-best head).
      both     : head0 finds BOTH gold -> single-head recall 1.0.
      comp     : head2 finds gold0 only, head3 finds gold1 only -> NO single head > 0.5, but a 2-head mixture
                 -> 1.0 (the planted complementary mixture).
    spike=True adds head5 finding BOTH gold at 2.0 (recall 1.0) — a TEMPTING head that peaks above `reliable`
    on the flagged docs but is junk elsewhere; the doc-level CV must NOT let it inflate the held-out estimate."""
    recs = []
    H = 8
    for qi in range(q_per_doc):
        S = np.zeros((H, n_pages)); S[:, 2:] = 0.3               # distractor floor on non-gold pages
        S[:, 0] = 0.0; S[:, 1] = 0.0
        if kind == "reliable":
            S[0, 0] = 1.0                                        # gold0 only -> recall 0.5
        elif kind == "both":
            S[0, 0] = 1.0; S[0, 1] = 1.0                         # both gold -> recall 1.0
        elif kind == "comp":
            S[2, 0] = 1.0; S[3, 1] = 1.0                         # complementary: needs a 2-head mixture
        if spike:
            S[5, 0] = 2.0; S[5, 1] = 2.0                         # tempting spike head (recall 1.0 where present)
        recs.append({"cell": cell, "doc_name": doc, "qi": qi, "n_pages": n_pages,
                     "gold": [0, 1], "S": S.tolist()})
    return recs


def selftest():
    import tempfile
    # ── (2a) pHash: identity Hamming-0; re-jpeg/resize copy <= thresh; a different image > thresh ──
    # pHash is a LOW-FREQUENCY signature -> exercise it on smooth structured images (what document pages are),
    # not noise (noise has no stable low-freq content and would be a meaningless test).
    from PIL import Image
    yy, xx = np.mgrid[0:256, 0:320].astype(float)
    radial = np.hypot(xx - 120, yy - 100); radial = (radial / radial.max() * 255).astype(np.uint8)
    diag = (xx * 0.5 + yy * 0.9); diag = (diag / diag.max() * 255).astype(np.uint8)
    struct = Image.fromarray(np.stack([radial] * 3, axis=2))
    diff_img = Image.fromarray(np.stack([diag] * 3, axis=2))
    with tempfile.TemporaryDirectory() as td:
        p_struct = os.path.join(td, "s.jpg"); struct.save(p_struct, quality=92)
        h0 = phash64(p_struct)
        assert hamming(h0, phash64(p_struct)) == 0                       # identity
        # resized 70% + re-jpeg at lower quality -> still a near-dup
        sm = struct.resize((224, 179), Image.LANCZOS); p_sm = os.path.join(td, "s_sm.jpg"); sm.save(p_sm, quality=80)
        assert hamming(h0, phash64(p_sm)) <= PHASH_HAMMING_THRESH, hamming(h0, phash64(p_sm))
        # a DIFFERENT structured image -> far
        p_diff = os.path.join(td, "d.jpg"); diff_img.save(p_diff, quality=92)
        assert hamming(h0, phash64(p_diff)) > PHASH_HAMMING_THRESH, hamming(h0, phash64(p_diff))
        # ── (2b) provenance_filter on a tiny synthetic bench index ──
        bench = {"meta": {}, "bench_doc_ids": ["report_alpha", "4106951"],
                 "index": {"report_alpha/p0.jpg": {"phash": h0, "dhash": 0, "doc": "report_alpha", "cell": "x"},
                           "report_alpha/p1.jpg": {"phash": phash64(p_diff), "dhash": 0, "doc": "report_alpha", "cell": "x"}}}
        # doc A: has a near-dup page (h0) -> EXCLUDE by phash; doc B: clean pages -> KEEP;
        # doc C: id collides with a benchmark doc_name -> EXCLUDE by source-id even though pages are clean.
        clean_ph = phash64(os.path.join(td, "d.jpg")) ^ ((1 << 40) - 1)   # far from both bench hashes
        docs = [{"doc_id": "ucsf_0001", "pages": [{"phash": h0}, {"phash": clean_ph}]},
                {"doc_id": "ucsf_0002", "pages": [{"phash": clean_ph}]},
                {"doc_id": "4106951", "pages": [{"phash": clean_ph}]}]
        prov = provenance_filter(docs, out_path=None, bench_index=bench)
        by_id = {r["doc_id"]: r for r in prov["report"]}
        assert not by_id["ucsf_0001"]["kept"] and "phash<=6" in by_id["ucsf_0001"]["exclude_reason"]
        assert by_id["ucsf_0002"]["kept"], by_id["ucsf_0002"]
        assert not by_id["4106951"]["kept"] and by_id["4106951"]["source_id_match"] == "4106951"
        assert prov["n_kept"] == 1

    # ── (1) fresh pin: build to a temp path; 0 overlap with the pin; counts; page paths exist ──
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "fresh.json")
        excl = pinned_doc_names()
        obj = build_fresh_pin(exclude=excl, out_path=fp)
        cells = obj["manifest"]["cells"]
        fresh_pairs = {(d["cell"], d["doc_name"]) for d in obj["docs"]}
        assert fresh_pairs.isdisjoint(excl), "fresh set overlaps the 80-doc pin"
        assert cells["longdocurl"]["n_docs"] == 73, cells["longdocurl"]
        assert cells["mmlongdoc"]["n_docs"] == 45, cells["mmlongdoc"]
        # every emitted page path exists under IMAGE_ROOT (sample a few docs)
        for d in obj["docs"][:3] + obj["docs"][-3:]:
            for p in d["page_images"][:2]:
                assert os.path.exists(os.path.join(IMAGE_ROOT, p)), p

    # ── (3a) single-head recovery + spike-does-not-inflate (mirrors paq_t_gate.selftest) ──
    dev = [r for i in range(12) for r in _synth_doc("c1", f"rel{i}", "reliable", spike=(i < 2))]
    sh = select_single_head_cv(dev, k=4, seed=0)
    assert sh["frozen_head"] == 0, sh                                # the reliable head, NOT the tempting spike
    assert abs(sh["cv_recall"] - 0.5) < 1e-6, sh                     # held-out = head0's TRUE 0.5 (spike peak 1.0 did not inflate)

    # ── (3b) planted 2-head mixture BEATS any single head (external-doc CV) ──
    mdev = [r for i in range(16) for r in _synth_doc("c1", f"comp{i}", "comp")]
    mix = select_mixture_cv(mdev, k=4, seed=0)
    sh2 = select_single_head_cv(mdev, k=4, seed=0)
    assert mix["cv_recall"] > sh2["cv_recall"] + 0.2, (mix["cv_recall"], sh2["cv_recall"])
    assert mix["cv_recall"] >= 0.99 and sh2["cv_recall"] <= 0.6, (mix["cv_recall"], sh2["cv_recall"])

    # ── (3c) TRANSFER GATE: DEV eval (comp) -> LB95(mixture - single_head) > 0; a NULL (mixture cannot beat) -> <=0 ──
    eval_recs = [r for i in range(24) for r in _synth_doc("c1", f"ev{i}", "comp")]
    tg = transfer_gate(eval_recs, mix, sh2)
    assert tg["GATE_PASS"] and tg["per_cell"]["c1"]["lb95"] > 0, tg["per_cell"]
    # NULL: eval where a single head already suffices (both-gold docs) and the mixture's comp-heads mislead -> LB95<=0
    null_recs = [r for i in range(24) for r in _synth_doc("c1", f"nz{i}", "both")]
    tg0 = transfer_gate(null_recs, mix, {"frozen_head": 0})
    assert not tg0["GATE_PASS"] and tg0["per_cell"]["c1"]["lb95"] <= 0, tg0["per_cell"]

    # ── the SEALED-set guard fires ──
    try:
        transfer_gate([{**eval_recs[0], "source": "fresh"}], mix, sh2)
        raise AssertionError("expected sealed-fresh guard to fire")
    except AssertionError as e:
        assert "SEALED" in str(e), e

    print("paqb_prep selftest: OK")
    print("  [1] fresh pin: 73 longdocurl + 45 mmlongdoc, 0 overlap w/ the 80-doc pin, page paths exist")
    print("  [2] pHash identity=0, resize+rejpeg<=6, distinct>6; provenance filter (phash + source-id) 1/3 kept")
    print("  [3] single-head CV recovers head0 (spike not inflated); 2-head mixture beats single "
          f"({mix['cv_recall']:.2f} vs {sh2['cv_recall']:.2f}); transfer gate LB95>0 on dev, <=0 on null; "
          "sealed-fresh guard fires")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-fresh", action="store_true", dest="build_fresh")
    ap.add_argument("--bench-phash", action="store_true", dest="bench_phash")
    ap.add_argument("--fetch-mpdocvqa", action="store_true", dest="fetch_mpdocvqa")
    ap.add_argument("--dump-raw", action="store_true", dest="dump_raw", help="GPU stub; orchestrator only")
    ap.add_argument("--pin", default=CONFIRM_PIN, help="pin for --dump-raw")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.build_fresh:
        build_fresh_pin(); return
    if args.bench_phash:
        bench_phash_index(workers=(args.workers or None)); return
    if args.fetch_mpdocvqa:
        fetch_mpdocvqa_val(); return
    if args.dump_raw:
        dump_raw_features(args.pin, smoke=args.smoke); return
    ap.error("pass --selftest | --build-fresh | --bench-phash | --fetch-mpdocvqa | --dump-raw")


if __name__ == "__main__":
    main()
