#!/usr/bin/env python
"""kg1_pin_subset — pin the FROZEN ~150-item MMLongBench screen subset (BASED-MM, KG1 CPU step).

WHY (KG1_SCREEN handoff §2.1 + design-note §7): the amended KG1 screen reads ONE pinned, stratified subset,
seed 0, over the §7 primaries x {64K,128K} + the VRAG saturation control. This script SELECTS that subset
deterministically and records, per instance, EVERYTHING every arm needs (full / oracle-evidence / retrieval /
random-truncation / panel) so the GPU harness never re-samples. The output JSON is what gets git+chmod-444+
sha256 FROZEN (kg1_pin_frozen_meta) before any GPU spend -- NO re-sampling after the freeze.

PRIMARIES (license C1): longdocurl, slidevqa (docQA multi-page); cars196, inat2021 (many-shot ICL).
CONTROL (saturation, O13 regime): infoseek (VRAG = image-query -> text-passage RAG = entity-linking).

PER-INSTANCE gold + context spec (so the oracle/retrieval arms are constructible offline):
  docqa : gold = ans_page_list (page NUMBERS) resolved to page_list image INDICES (parse the trailing page id
          from each filename); context = ordered page image paths. Instances with any UNRESOLVABLE gold page
          are EXCLUDED (they cannot support the oracle arm; ~2% of slidevqa carry a spurious gold page 0).
  icl   : deterministic instance = exemplar_list[0], each round seed-0-shuffled then flattened (mirrors the
          upstream loader with a PINNED seed); gold = demo indices whose class id == answer; context = the
          ordered demo list [{cls,name,image}] + the test image. Oracle = class-balanced minimal support (>=1
          shot per present class, true class guaranteed) -- built by the eval harness from these indices.
  vrag  : gold = positive_ctxs doc_ids; context = ctxs (text passages) + the query entity image.

Length pinning: docQA/VRAG ids are stable across buckets -> pin the SAME ids at 64K AND 128K (clean within-item
length contrast) + record K8 presence for the reader-gate reference. ICL test pools differ by length -> pin
64K/128K independently; the 8K reference is measured cell-level on the K8 pool by the eval harness.

Usage: `--selftest` (synthetic, no data) | `--run --data-root DIR --out FILE`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

SEED = 0

# per-LENGTH counts (total = (20+20+15+15+5)*2 = 150 across {64K,128K})
CELL_COUNTS = {"longdocurl": 20, "slidevqa": 20, "cars196": 15, "inat2021": 15, "infoseek": 5}
LENGTHS = {"64K": 65536, "128K": 131072}

DOCQA = {
    "longdocurl": {"64K": "documentQA/longdocurl_K64.jsonl", "128K": "documentQA/longdocurl_K128.jsonl",
                   "8K": "documentQA/longdocurl_K8.jsonl"},
    "slidevqa":   {"64K": "documentQA/slidevqa_K64.jsonl", "128K": "documentQA/slidevqa_K128.jsonl",
                   "8K": "documentQA/slidevqa_K8.jsonl"},
}
ICL = {
    "cars196":  {"64K": "ICL/cars196_K64.json", "128K": "ICL/cars196_K128.json", "8K": "ICL/cars196_K8.json"},
    "inat2021": {"64K": "ICL/inat2021_K64.json", "128K": "ICL/inat2021_K128.json", "8K": "ICL/inat2021_K8.json"},
}
VRAG = {
    "infoseek": {"64K": "vrag/infoseek_K64_dep3.jsonl", "128K": "vrag/infoseek_K128_dep3.jsonl",
                 "8K": "vrag/infoseek_K8_dep3.jsonl"},
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── page-number parsers (docQA gold -> image index) ──
def parse_pagenum(fn: str) -> Optional[int]:
    """longdocurl: ..._pageNN.jpg ; slidevqa: ...-NN-1024.jpg"""
    m = re.search(r"_page(\d+)\.jpg$", fn)
    if m:
        return int(m.group(1))
    m = re.search(r"-(\d+)-1024\.jpg$", fn)
    if m:
        return int(m.group(1))
    return None


def _dir_of(fn: str) -> Optional[str]:
    return fn.split("/")[-2] if "/" in fn else None


def resolve_docqa_gold(page_list: List[str], ans_page_list: List[int],
                       doc_name: Optional[str] = None) -> Optional[List[int]]:
    """Return image INDICES (into page_list) for each gold page, or None if unresolvable.

    CRITICAL: MMLongBench packs MULTIPLE documents/decks into one length-bucket context. Slide numbering
    restarts per deck (slidevqa), so a page NUMBER is ambiguous across decks. Disambiguate by the TARGET
    document = the page_list directory matching doc_name; resolve the page number WITHIN that target only.
    (longdocurl page numbers happen to be unique in-context, so this is a no-op there -- verified 40/40.)
    """
    if doc_name is not None:
        target = [i for i, p in enumerate(page_list) if _dir_of(p) == doc_name]
    else:
        target = list(range(len(page_list)))
    if not target:
        target = list(range(len(page_list)))  # fallback: doc_name not found in dirs
    idx_by_num: Dict[int, int] = {}
    for i in target:
        n = parse_pagenum(page_list[i])
        if n is not None and n not in idx_by_num:
            idx_by_num[n] = i
    gold_idx = []
    for g in ans_page_list:
        if g not in idx_by_num:
            return None
        gold_idx.append(idx_by_num[g])
    return gold_idx if gold_idx else None


def read_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


# ── per-task pinners ──
def pin_docqa(ds: str, files: Dict[str, str], data_root: str, n: int, rng: random.Random) -> Dict[str, List[Dict]]:
    recs64 = {r["id"]: r for r in read_jsonl(os.path.join(data_root, files["64K"]))}
    recs128 = {r["id"]: r for r in read_jsonl(os.path.join(data_root, files["128K"]))}
    ids8 = set()
    if os.path.exists(os.path.join(data_root, files["8K"])):
        ids8 = {r["id"] for r in read_jsonl(os.path.join(data_root, files["8K"]))}
    # eligible = present in BOTH 64K and 128K with resolvable gold at 128K
    eligible = []
    for _id in sorted(set(recs64) & set(recs128)):
        r = recs128[_id]
        gold_idx = resolve_docqa_gold(r["page_list"], r["ans_page_list"], r.get("doc_name"))
        if gold_idx is not None:
            eligible.append(_id)
    chosen = rng.sample(eligible, min(n, len(eligible)))
    out = {"64K": [], "128K": []}
    for _id in chosen:
        for L in ("64K", "128K"):
            r = {"64K": recs64, "128K": recs128}[L][_id]
            gold_idx = resolve_docqa_gold(r["page_list"], r["ans_page_list"], r.get("doc_name"))
            out[L].append({
                "uid": f"{ds}_{L}_{_id}", "dataset": ds, "task": "docqa", "length_bucket": L,
                "target_tokens": LENGTHS[L], "orig_id": _id, "doc_name": r.get("doc_name"), "has_8k_ref": _id in ids8,
                "question": r["question"], "answer": r["answer"],
                "answer_format": r.get("answer_format"), "length_field": r.get("length"),
                "gold": {"ans_page_list": r["ans_page_list"], "gold_page_indices": gold_idx,
                         "n_gold_pages": len(gold_idx)},
                "context_spec": {"page_images": r["page_list"], "n_pages": len(r["page_list"])},
            })
    return out


def _flatten_icl_exemplars(exemplar_set: List[List[Dict]], rng: random.Random) -> List[Dict]:
    """Mirror the upstream loader: seed-shuffle each round, then flatten rounds in order."""
    demos: List[Dict] = []
    for rnd in exemplar_set:
        rnd_copy = list(rnd)
        rng.shuffle(rnd_copy)
        demos.extend(rnd_copy)
    return demos


def pin_icl(ds: str, files: Dict[str, str], data_root: str, n: int, rng: random.Random) -> Dict[str, List[Dict]]:
    out = {"64K": [], "128K": []}
    for L in ("64K", "128K"):
        d = json.load(open(os.path.join(data_root, files[L])))
        dom = sorted(d.keys())[0]
        dd = d[dom]
        exemplar_set = dd["exemplar_list"][0]                     # PIN pool 0
        demos = _flatten_icl_exemplars(exemplar_set, random.Random(SEED))
        demo_spec = [{"cls": it["id"], "name": it.get("name"), "image": it["image"]} for it in demos]
        classes_present = sorted(set(it["cls"] for it in demo_spec))
        tests = list(dd["test_example"])
        rng.shuffle(tests)
        for ex in tests[:min(n, len(tests))]:
            ans = ex["answer"]
            gold_demo_idx = [i for i, it in enumerate(demo_spec) if it["cls"] == ans]
            out[L].append({
                "uid": f"{ds}_{L}_{ex['id']}", "dataset": ds, "task": "icl", "length_bucket": L,
                "target_tokens": LENGTHS[L], "orig_id": ex["id"], "domain": dom,
                "question": "<test image>", "answer": ans, "answer_name": ex.get("name"),
                "gold": {"answer_class": ans, "gold_demo_indices": gold_demo_idx,
                         "n_gold_demos": len(gold_demo_idx), "n_classes_present": len(classes_present)},
                "context_spec": {"demos": demo_spec, "n_demos": len(demo_spec),
                                 "test_image": ex["image"], "exemplar_pool": 0, "flatten_seed": SEED},
            })
    return out


def pin_vrag(ds: str, files: Dict[str, str], data_root: str, n: int, rng: random.Random) -> Dict[str, List[Dict]]:
    recs64 = {r["id"]: r for r in read_jsonl(os.path.join(data_root, files["64K"]))}
    recs128 = {r["id"]: r for r in read_jsonl(os.path.join(data_root, files["128K"]))}
    eligible = sorted(set(recs64) & set(recs128))
    chosen = rng.sample(eligible, min(n, len(eligible)))
    out = {"64K": [], "128K": []}
    for _id in chosen:
        for L in ("64K", "128K"):
            r = {"64K": recs64, "128K": recs128}[L][_id]
            pos_ids = [c.get("doc_id") for c in r.get("positive_ctxs", [])]
            out[L].append({
                "uid": f"{ds}_{L}_{_id}", "dataset": ds, "task": "vrag_control", "length_bucket": L,
                "target_tokens": LENGTHS[L], "orig_id": _id,
                "question": r["question"], "answer": r["answer"],
                "gold": {"positive_doc_ids": pos_ids, "n_positive": len(pos_ids),
                         "entity_id": r.get("entity_id"), "entity_text": r.get("entity_text")},
                "context_spec": {"query_image": r["image"], "n_ctxs": len(r.get("ctxs", [])),
                                 "ctx_doc_ids": [c.get("doc_id") for c in r.get("ctxs", [])]},
            })
    return out


def run(data_root: str, out_path: str) -> Dict:
    items: List[Dict] = []
    src_files: Dict[str, str] = {}
    per_cell: Dict[str, int] = {}
    for group, table, pinner in [("docqa", DOCQA, pin_docqa), ("icl", ICL, pin_icl), ("vrag", VRAG, pin_vrag)]:
        for ds, files in table.items():
            rng = random.Random(SEED + hash(ds) % 10000)  # per-dataset stream, deterministic
            rng = random.Random(f"{SEED}:{ds}")            # string-seeded, stable across runs/py builds
            cell = pinner(ds, files, data_root, CELL_COUNTS[ds], rng)
            for L in ("64K", "128K"):
                items.extend(cell[L])
                per_cell[f"{ds}_{L}"] = len(cell[L])
            for L in ("64K", "128K", "8K"):
                if L in files:
                    fp = os.path.join(data_root, files[L])
                    if os.path.exists(fp):
                        src_files[files[L]] = sha256_file(fp)
    manifest = {
        "screen": "KG1_MMLongBench", "seed": SEED, "n_items": len(items),
        "primaries": ["longdocurl", "slidevqa", "cars196", "inat2021"],
        "control": ["infoseek"], "lengths": LENGTHS, "per_cell_counts": per_cell,
        "data_root": os.path.abspath(data_root), "source_sha256": src_files,
    }
    payload = {"manifest": manifest, "items": items}
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    return manifest


def selftest() -> None:
    # docQA gold resolution
    pl = ["a/x_page47.jpg", "a/x_page48.jpg", "a/x_page71.jpg"]
    assert resolve_docqa_gold(pl, [71]) == [2], resolve_docqa_gold(pl, [71])
    assert resolve_docqa_gold(pl, [99]) is None                       # unresolvable -> None
    assert parse_pagenum("d/foo-3-1024.jpg") == 3                     # slidevqa pattern
    assert parse_pagenum("d/foo_page12.jpg") == 12                    # longdocurl pattern
    assert parse_pagenum("weird.png") is None
    # icl flatten determinism (same seed -> same order)
    es = [[{"id": 1, "name": "a", "image": "1.jpg"}, {"id": 2, "name": "b", "image": "2.jpg"}],
          [{"id": 1, "name": "a", "image": "3.jpg"}]]
    f1 = _flatten_icl_exemplars(es, random.Random(0))
    f2 = _flatten_icl_exemplars(es, random.Random(0))
    assert [d["image"] for d in f1] == [d["image"] for d in f2], "icl flatten not deterministic"
    assert len(f1) == 3
    # gold demo indices for answer class 2
    gold = [i for i, it in enumerate(f1) if it["id"] == 2]
    assert len(gold) == 1, gold
    print("kg1_pin_subset selftest: OK (docqa gold resolve, page parsers, icl determinism)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--data-root", default="data/mmlongbench/mmlb_data")
    ap.add_argument("--out", default="research/kg1_pinned_subset.json")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.run:
        m = run(args.data_root, args.out)
        print(json.dumps(m, indent=2))
        print(f"\n[written] {args.out}  ({m['n_items']} items)")
        return
    ap.error("pass --selftest or --run")


if __name__ == "__main__":
    main()
