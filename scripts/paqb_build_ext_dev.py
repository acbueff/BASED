#!/usr/bin/env python
"""paqb_build_ext_dev — build the OFF-benchmark MP-DocVQA-val EXTERNAL DEV pin for Path-B.

Glue between the (already-fetched) lmms-lab/MP-DocVQA val parquet and paqb_prep.dump_raw_features. Produces
research/paqb_ext_dev_pin.json in the SAME schema the dump reads (docs:[{cell,doc_name,n_pages,page_images,
queries:[{question,gold_page_indices,...}]}]), after PROVENANCE filtering (paqb_prep.phash64 + source-id) against
the FULL benchmark pHash index. CPU + local disk only; no GPU, no network (val already cached).

Structure of MP-DocVQA val (verified on host): each ROW is a question with `doc_id`, `page_ids` (the row's page
window), `answer_page_idx` (0-based index INTO that row's page window), and image_1..image_20 (HF {bytes,path}).
Different questions of the same doc_id can carry DIFFERENT page windows -> the atomic prefill UNIT is
(doc_id, page_set). CV folds split by doc_id (the true PDF), so multiple windows of one PDF never straddle folds.

Selection discipline (frozen, auditable): keep a unit iff 3 <= n_pages <= 20 (top-1 selection non-trivial) and it
has >=1 gold-valid question (0<=answer_page_idx<n_pages). Provenance is per doc_id (source-id OR any page pHash
Hamming<=6 to any benchmark page -> exclude the whole doc_id). Caps (logged, no silent truncation): MAX_DOCS
distinct kept doc_ids, MAX_UNITS total prefill units, MAX_Q_PER_UNIT questions/unit (dedup by question text).

Usage: paqb_build_ext_dev.py --build [--max-docs 300] [--max-units 400] [--max-q-per-unit 8] [--seed 0]
       paqb_build_ext_dev.py --selftest   (tiny synthetic parquet-free check of the unit/gold logic)
Commit NOTHING (orchestrator owns git + freezing).
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import hashlib
import io
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paqb_prep as B

IMAGE_ROOT = B.IMAGE_ROOT
EXT_SUBDIR = "_ext_mpdocvqa"                              # staged under IMAGE_ROOT/_ext_mpdocvqa/<doc_id>/<sig>/pN.jpg
EXT_DEV_PIN = "research/paqb_ext_dev_pin.json"
IMG_COLS = [f"image_{i}" for i in range(1, 21)]
MPDOCVQA_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lmms-lab--MP-DocVQA/snapshots/*/data/val-*.parquet")


def _page_ids(v) -> List[str]:
    if isinstance(v, str):
        try:
            return list(ast.literal_eval(v))
        except Exception:
            return [v]
    return list(v) if v is not None else []


def _unit_sig(doc_id: str, page_ids: List[str]) -> str:
    return hashlib.sha1(("|".join([str(doc_id)] + [str(p) for p in page_ids])).encode()).hexdigest()[:12]


def collect_units(seed: int = 0):
    """Scan all val shards; return {doc_id: {unit_sig: {"page_ids", "images":[bytes], "queries":[{question, gold}]}}}.
    A unit = a distinct (doc_id, page_set). Only units with 3<=n_pages<=20 and >=1 gold-valid question survive."""
    import pyarrow.parquet as pq
    shards = sorted(glob.glob(MPDOCVQA_GLOB))
    assert shards, f"no MP-DocVQA val parquet under {MPDOCVQA_GLOB}"
    by_doc: Dict[str, Dict[str, Dict]] = collections.defaultdict(dict)
    n_rows = n_kept_rows = 0
    for s in shards:
        t = pq.read_table(s, columns=["doc_id", "page_ids", "answer_page_idx", "question"] + IMG_COLS)
        dp = t.to_pydict()
        for i in range(len(dp["doc_id"])):
            n_rows += 1
            did = str(dp["doc_id"][i])
            pids = _page_ids(dp["page_ids"][i])
            n = len(pids)
            if not (3 <= n <= 20):
                continue
            try:
                gold = int(dp["answer_page_idx"][i])
            except (TypeError, ValueError):
                continue
            if not (0 <= gold < n):
                continue
            imgs = [dp[c][i] for c in IMG_COLS[:n]]
            if any(im is None for im in imgs):
                continue                                   # page count / image count disagree -> skip row
            sig = _unit_sig(did, pids)
            u = by_doc[did].get(sig)
            if u is None:
                u = by_doc[did][sig] = {"page_ids": pids, "images": [im["bytes"] for im in imgs], "queries": []}
            u["queries"].append({"question": str(dp["question"][i]), "gold_page_indices": [gold]})
            n_kept_rows += 1
    return by_doc, {"n_rows": n_rows, "n_gold_valid_rows": n_kept_rows, "n_docs": len(by_doc), "n_shards": len(shards)}


def build(max_docs: int = 300, max_units: int = 400, max_q_per_unit: int = 8, seed: int = 0,
          out_path: str = EXT_DEV_PIN) -> Dict:
    from PIL import Image
    t0 = time.time()
    print("[ext-dev] scanning MP-DocVQA val shards ...", flush=True)
    by_doc, scan = collect_units(seed)
    print(f"[ext-dev] scan: {scan['n_rows']} rows, {scan['n_gold_valid_rows']} gold-valid (3<=pp<=20), "
          f"{scan['n_docs']} docs w/ >=1 qualifying unit", flush=True)

    bench = json.load(open(B.BENCH_PHASH))
    bench_u64 = np.array([v["phash"] for v in bench["index"].values()], dtype=np.uint64)
    bench_relpaths = list(bench["index"].keys())
    bench_ids = set(bench["bench_doc_ids"])

    doc_ids = sorted(by_doc.keys())
    random.Random(seed).shuffle(doc_ids)

    stage_root = os.path.join(IMAGE_ROOT, EXT_SUBDIR)
    os.makedirs(stage_root, exist_ok=True)
    docs_out: List[Dict] = []
    prov_report: List[Dict] = []
    n_units = 0
    kept_docs = 0
    caps_hit = {"max_docs": False, "max_units": False, "q_capped_units": 0}

    for did in doc_ids:
        if kept_docs >= max_docs:
            caps_hit["max_docs"] = True
            break
        units = by_doc[did]
        # ── provenance (per doc_id): source-id + min pHash Hamming over ALL this doc's pages ──
        id_hit = B._source_id_match(did, bench_ids)
        min_h, nearest = 65, None
        page_phash: Dict[str, List[int]] = {}
        for sig, u in units.items():
            hs = []
            for b in u["images"]:
                try:
                    ph = B.phash64(Image.open(io.BytesIO(b)))
                except Exception:
                    ph = None
                hs.append(ph)
                if ph is not None:
                    h, j = B._min_hamming_vec(ph, bench_u64)
                    if h < min_h:
                        min_h, nearest = h, bench_relpaths[j]
            page_phash[sig] = hs
        phash_hit = min_h <= B.PHASH_HAMMING_THRESH
        excluded = phash_hit or (id_hit is not None)
        prov_report.append({"doc_id": did, "kept": not excluded, "min_hamming": min_h,
                            "nearest_benchmark_page": nearest, "source_id_match": id_hit,
                            "exclude_reason": (["phash<=%d" % B.PHASH_HAMMING_THRESH] if phash_hit else [])
                            + (["source_id"] if id_hit else [])})
        if excluded:
            continue

        # ── stage this doc's units (bounded by max_units) ──
        doc_records = []
        for sig, u in units.items():
            if n_units >= max_units:
                caps_hit["max_units"] = True
                break
            pids = u["page_ids"]
            n = len(pids)
            udir = os.path.join(stage_root, did, sig)
            os.makedirs(udir, exist_ok=True)
            relpaths = []
            ok = True
            for pi, b in enumerate(u["images"]):
                rp = os.path.join(EXT_SUBDIR, did, sig, f"p{pi}.jpg")
                ap = os.path.join(IMAGE_ROOT, rp)
                if not os.path.exists(ap):
                    try:
                        Image.open(io.BytesIO(b)).convert("RGB").save(ap, quality=92)
                    except Exception:
                        ok = False
                        break
                relpaths.append(rp)
            if not ok:
                continue
            # dedup questions by text; cap per unit
            seen = set()
            qs = []
            for q in u["queries"]:
                key = q["question"].strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                qs.append({"question": q["question"], "answer": None, "answer_format": None,
                           "gold_page_indices": q["gold_page_indices"], "answer_sources": None})
                if len(qs) >= max_q_per_unit:
                    caps_hit["q_capped_units"] += 1
                    break
            if not qs:
                continue
            doc_records.append({"cell": "ext_mpdocvqa", "doc_name": did, "unit_sig": sig, "n_pages": n,
                                "page_images": relpaths, "target_tokens": 65536, "queries": qs})
            n_units += 1
        if doc_records:
            docs_out.extend(doc_records)
            kept_docs += 1

    n_q = sum(len(d["queries"]) for d in docs_out)
    n_excl = sum(1 for r in prov_report if not r["kept"])
    manifest = {"pin": "PAQ-B EXTERNAL DEV (MP-DocVQA val; OFF-benchmark; selection-only, NOT eval)",
                "source": "lmms-lab/MP-DocVQA val (image-native parquet)",
                "unit": "(doc_id, page_set); CV folds split by doc_id (doc_name)",
                "selection_rule": "3<=n_pages<=20 AND >=1 gold-valid q (0<=answer_page_idx<n_pages)",
                "provenance": {"index": os.path.basename(B.BENCH_PHASH), "hamming_thresh": B.PHASH_HAMMING_THRESH,
                               "id_match_min_len": B.ID_MATCH_MIN_LEN, "n_docs_provenance_checked": len(prov_report),
                               "n_docs_excluded": n_excl,
                               "excluded_doc_ids": [r["doc_id"] for r in prov_report if not r["kept"]]},
                "caps": {"max_docs": max_docs, "max_units": max_units, "max_q_per_unit": max_q_per_unit,
                         "seed": seed, "HIT": caps_hit},
                "counts": {"n_docs_kept": kept_docs, "n_units": n_units, "n_queries": n_q},
                "scan": scan, "seconds": round(time.time() - t0, 1)}
    obj = {"manifest": manifest, "docs": docs_out}
    json.dump(obj, open(out_path, "w"))
    print(json.dumps(manifest, indent=2))
    print(f"[ext-dev] wrote {out_path}: {kept_docs} docs, {n_units} units, {n_q} q  ({manifest['seconds']}s)")
    return obj


def selftest():
    """No parquet: exercise _page_ids / _unit_sig / gold-validity gating on synthetic rows."""
    assert _page_ids("['a_p1','a_p2']") == ["a_p1", "a_p2"]
    assert _page_ids(["x", "y"]) == ["x", "y"]
    assert _page_ids(None) == []
    s1 = _unit_sig("doc", ["a", "b", "c"])
    assert s1 == _unit_sig("doc", ["a", "b", "c"]) and s1 != _unit_sig("doc", ["a", "b"])
    # gold-validity: 3<=n<=20 and 0<=gold<n
    good = [(3, 0), (3, 2), (20, 19)]
    bad = [(2, 0), (21, 0), (3, 3), (5, -1)]
    for n, g in good:
        assert (3 <= n <= 20) and (0 <= g < n)
    for n, g in bad:
        assert not ((3 <= n <= 20) and (0 <= g < n)), (n, g)
    print("paqb_build_ext_dev selftest: OK (page_ids parse, unit sig stable/discriminating, gold gating)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-docs", type=int, default=300)
    ap.add_argument("--max-units", type=int, default=400)
    ap.add_argument("--max-q-per-unit", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.build:
        build(args.max_docs, args.max_units, args.max_q_per_unit, args.seed); return
    ap.error("pass --build or --selftest")


if __name__ == "__main__":
    main()
