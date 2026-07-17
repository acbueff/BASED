#!/usr/bin/env python
"""paqc_alr_fetch — PAQ-ALR long-doc training corpus fetcher: DUDE + MP-DocVQA **train** (+ QA + metadata).

WHY: Phase-1 --data-scan found only MP-DocVQA *val* local (927 docs, bimodal n_pages) and DUDE ABSENT.
PAQ-ALR full training needs a proper long-doc pool (protocol §Data: MP-DocVQA + DUDE). This script fetches
NO-AUTH public HuggingFace mirrors — no RRC-portal registration, no license click, no token:

  dude_qa          AHS-uni/dude-qa              train/val/test QA parquet (~9 MB; 23,592/6,298/11,402 rows)
  dude_corpus      AHS-uni/dude-corpus          per-page images parquet   (23 shards, ~9.9 GB, 27,955 pages)
  mpdocvqa_qa      AHS-uni/mpdocvqa-qa          train/val/test QA parquet (~3 MB; 36,230/5,187/5,019 rows —
                                                matches the OFFICIAL MP-DocVQA split sizes exactly)
  mpdocvqa_corpus  AHS-uni/mpdocvqa-corpus      per-page images parquet   (23 shards, ~24.3 GB, 64,057 pages)
  dude_meta        jordyvl/DUDE_loader          licenses_metadata_datalineage.csv (doc -> source URL/license;
                                                feeds provenance channel 5) + official sample GT (fidelity
                                                cross-check) — small files only, NOT the 21 GB binaries tar.

Both corpus repos share one schema {document_id, page_number, image}; both QA repos share one schema
{id, question{id,text,type,tags}, document{id,type,count_pages,tags}, evidence{pages,sources,tags},
answer{type,variants,rationale,format,tags}, tags}. evidence.pages are 0-based document page numbers
(verified against the local lmms-lab val answer_page_idx in --verify-sample).

NETWORK (fenhabbanis standing rules):
  * IPv6 broken -> socket.getaddrinfo patched to AF_INET at import time (all urllib3/requests traffic).
  * HF_HUB_DISABLE_XET=1 + no hf_transfer: the Rust download backends do NOT inherit the Python socket
    patch; plain requests does. HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE are POPPED (set only for model loads).

RESUMABLE: repo revisions are pinned on first contact to data/paq_alr/fetch_pin.json (immutable re-runs);
files already on disk with the pinned size are skipped WITHOUT network; partial downloads resume via the
hf_hub .incomplete mechanism; per-file retry x3 with backoff. Safe to re-run / ctrl-C at any point.

USAGE (cwd forced to repo root; ml env: /home/andbu/miniconda3/envs/ml/bin/python):
  --sample         SMALL verification fetch: ALL QA + metadata files, but only the FIRST shard of each
                   corpus (~1.6 GB total). Confirms the sources pull unattended + measures throughput.
  --verify-sample  CPU: schema/count/join checks on the sampled files (needs --sample done). Writes
                   data/paq_alr/sample_verification.json and prints a report incl. full-download estimate.
  --full           The FULL download (~34.3 GB total; ORCHESTRATOR runs this as a monitored job).
                   [--only dude_corpus,mpdocvqa_corpus,...] restricts to named sources.
  --status         No network: per-source done/total files + bytes vs the pin.

NEVER: touches git, .haste_gpu.lock, or the sealed research/paqb_fresh_pin.json (different file; the pin
written here is data/paq_alr/fetch_pin.json and pins ONLY the five public HF repos above).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from typing import Dict, List, Optional

# ── network hygiene BEFORE any hub import ──────────────────────────────────────────────────────────────
_o_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o_getaddrinfo(h, p, socket.AF_INET, t, pr, fl)
os.environ.pop("HF_HUB_OFFLINE", None)                       # set only for offline MODEL loads elsewhere
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ["HF_HUB_DISABLE_XET"] = "1"                       # Rust backend would bypass the IPv4 patch
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_SCRIPTS)

DATA_ROOT = "data/paq_alr"
PIN_PATH = f"{DATA_ROOT}/fetch_pin.json"                     # NOT the sealed research/paqb_fresh_pin.json
SAMPLE_REPORT = f"{DATA_ROOT}/sample_verification.json"
MPDOCVQA_VAL_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lmms-lab--MP-DocVQA/snapshots/*/data/val-*.parquet")

SOURCES: Dict[str, Dict] = {
    "dude_qa": {"repo": "AHS-uni/dude-qa", "suffix": ".parquet", "corpus": False},
    "dude_corpus": {"repo": "AHS-uni/dude-corpus", "suffix": ".parquet", "corpus": True},
    "mpdocvqa_qa": {"repo": "AHS-uni/mpdocvqa-qa", "suffix": ".parquet", "corpus": False},
    "mpdocvqa_corpus": {"repo": "AHS-uni/mpdocvqa-corpus", "suffix": ".parquet", "corpus": True},
    "dude_meta": {"repo": "jordyvl/DUDE_loader", "corpus": False,
                  "files": ["licenses_metadata_datalineage.csv", "data/DUDE_dataset-sample_gt.json"]},
}
RETRIES, BACKOFF_S = 3, 20


def local_path(name: str, rfile: str) -> str:
    return os.path.join(DATA_ROOT, name, rfile)


# ── pin: repo -> {sha, files: {rfilename: size}} — resolved ONCE, then immutable ───────────────────────
def build_pin() -> Dict:
    from huggingface_hub import HfApi
    api = HfApi()
    pin = json.load(open(PIN_PATH)) if os.path.exists(PIN_PATH) else {"sources": {}}
    changed = False
    for name, src in SOURCES.items():
        if name in pin["sources"]:
            continue
        info = api.repo_info(src["repo"], repo_type="dataset")
        assert not getattr(info, "gated", False), f"{src['repo']} became GATED — report to the human"
        tree = api.list_repo_tree(src["repo"], repo_type="dataset", revision=info.sha, recursive=True)
        files = {}
        for f in tree:
            if not hasattr(f, "size") or f.size is None:
                continue
            if "files" in src:
                if f.path in src["files"]:
                    files[f.path] = f.size
            elif f.path.endswith(src.get("suffix", "")) and f.path.startswith("data/"):
                files[f.path] = f.size
        assert files, f"{src['repo']}: no matching files found"
        pin["sources"][name] = {"repo": src["repo"], "sha": info.sha,
                                "files": dict(sorted(files.items())), "corpus": src["corpus"]}
        changed = True
        print(f"[pin] {name}: {src['repo']}@{info.sha[:10]} — {len(files)} files, "
              f"{sum(files.values()) / 1e9:.2f} GB", flush=True)
    if changed:
        os.makedirs(DATA_ROOT, exist_ok=True)
        pin["meta"] = {"pinned": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "note": "public no-auth HF mirrors; revisions frozen at first contact"}
        json.dump(pin, open(PIN_PATH, "w"), indent=1)
        print(f"[pin] written {PIN_PATH}", flush=True)
    return pin


def _todo(pin: Dict, names: List[str], sample: bool) -> List[tuple]:
    """(name, rfilename, size) still missing/incomplete, in a deterministic order (QA/meta first)."""
    jobs = []
    for name in names:
        s = pin["sources"][name]
        files = list(s["files"].items())
        if sample and s["corpus"]:
            files = files[:1]                                # first shard only
        for rf, size in files:
            p = local_path(name, rf)
            if os.path.exists(p) and os.path.getsize(p) == size:
                continue
            jobs.append((name, rf, size))
    jobs.sort(key=lambda j: (SOURCES[j[0]]["corpus"], j[0], j[1]))
    return jobs


def fetch(names: List[str], sample: bool) -> None:
    from huggingface_hub import hf_hub_download
    pin = build_pin()
    jobs = _todo(pin, names, sample)
    total_b = sum(j[2] for j in jobs)
    all_b = sum(sz for n in names for f, sz in
                (list(pin["sources"][n]["files"].items())[:1] if sample and pin["sources"][n]["corpus"]
                 else pin["sources"][n]["files"].items()))
    print(f"[fetch] {'SAMPLE' if sample else 'FULL'}: {len(jobs)} files to get "
          f"({total_b / 1e9:.2f} GB of {all_b / 1e9:.2f} GB requested; rest already on disk)", flush=True)
    t0, done_b = time.time(), 0
    for i, (name, rf, size) in enumerate(jobs):
        s = pin["sources"][name]
        dest_dir = os.path.join(DATA_ROOT, name)
        for attempt in range(1, RETRIES + 1):
            try:
                t1 = time.time()
                hf_hub_download(s["repo"], rf, repo_type="dataset", revision=s["sha"], local_dir=dest_dir)
                dt = time.time() - t1
                got = os.path.getsize(local_path(name, rf))
                assert got == size, f"size mismatch {got} != pinned {size} for {name}/{rf}"
                done_b += size
                rate = done_b / max(time.time() - t0, 1e-9)
                eta = (total_b - done_b) / max(rate, 1e-9)
                print(f"[fetch] {i + 1}/{len(jobs)} {name}/{rf} {size / 1e6:.1f} MB in {dt:.0f}s "
                      f"({size / 1e6 / max(dt, 1e-9):.1f} MB/s) | cum {done_b / 1e9:.2f}/{total_b / 1e9:.2f} GB, "
                      f"eta {eta / 60:.0f}m", flush=True)
                break
            except AssertionError:
                raise
            except Exception as e:                            # noqa: BLE001 — retry any transient network error
                print(f"[fetch] attempt {attempt}/{RETRIES} FAILED for {name}/{rf}: "
                      f"{type(e).__name__}: {e}", flush=True)
                if attempt == RETRIES:
                    raise
                time.sleep(BACKOFF_S * attempt)
    print(f"[fetch] DONE — {done_b / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f}m", flush=True)
    status()


def status() -> None:
    if not os.path.exists(PIN_PATH):
        print("[status] no pin yet — run --sample or --full first (they pin on first contact)")
        return
    pin = json.load(open(PIN_PATH))
    tot_have = tot_all = 0
    print("=" * 100)
    for name, s in pin["sources"].items():
        have_n = have_b = 0
        for rf, size in s["files"].items():
            p = local_path(name, rf)
            if os.path.exists(p) and os.path.getsize(p) == size:
                have_n += 1; have_b += size
        all_b = sum(s["files"].values())
        tot_have += have_b; tot_all += all_b
        print(f"  {name:18s} {s['repo']:28s} {have_n:3d}/{len(s['files']):3d} files  "
              f"{have_b / 1e9:6.2f}/{all_b / 1e9:6.2f} GB  @{s['sha'][:10]}")
    print(f"  {'TOTAL':18s} {'':28s} {'':>7s}        {tot_have / 1e9:6.2f}/{tot_all / 1e9:6.2f} GB")
    print("=" * 100)


# ── sample verification: schema + counts + join checks + full-download estimate ────────────────────────
def verify_sample() -> Dict:
    import glob as _glob
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    rep: Dict = {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}, "counts": {}, "schema": {}}
    ok = True

    def check(key: str, cond: bool, detail: str):
        nonlocal ok
        rep["checks"][key] = {"pass": bool(cond), "detail": detail}
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {key}: {detail}", flush=True)

    # 1. QA parquets — counts, evidence pages, answers, doc-page stats per split
    for ds in ("dude", "mpdocvqa"):
        for split in ("train", "val", "test"):
            p = local_path(f"{ds}_qa", f"data/{split}-00000-of-00001.parquet")
            t = pq.read_table(p)
            d = t.to_pydict()
            n = t.num_rows
            docs = {r["id"] for r in d["document"]}
            np_by_doc = {r["id"]: r["count_pages"] for r in d["document"]}
            ev_ok = sum(1 for e in d["evidence"] if e["pages"])
            ans_ok = sum(1 for a in d["answer"] if a["variants"])
            in_band = sum(1 for v in np_by_doc.values() if v >= 4)
            rep["counts"][f"{ds}_{split}"] = {
                "n_qa": n, "n_docs": len(docs), "qa_with_evidence_pages": ev_ok,
                "qa_with_answer_variants": ans_ok,
                "docs_ge4_pages": in_band,
                "pages_total": int(sum(np_by_doc.values())),
                "pages_p50_p90_max": _pctl(sorted(np_by_doc.values()))}
            if f"{ds}_qa" not in rep["schema"]:
                rep["schema"][f"{ds}_qa"] = [f.name for f in t.schema]
        check(f"{ds}_qa_readable", True, f"3 splits read; train n={rep['counts'][f'{ds}_train']['n_qa']}")

    # 2. corpus first shards — schema + decodable images + page numbering
    for ds in ("dude", "mpdocvqa"):
        name = f"{ds}_corpus"
        pin = json.load(open(PIN_PATH))["sources"][name]
        rf = list(pin["files"])[0]
        t = pq.read_table(local_path(name, rf), columns=["document_id", "page_number"])
        d = t.to_pydict()
        docs = sorted(set(d["document_id"]))
        pages_by_doc: Dict[str, List[int]] = {}
        for doc, pg in zip(d["document_id"], d["page_number"]):
            pages_by_doc.setdefault(doc, []).append(pg)
        zero_based = all(min(v) == 0 for v in pages_by_doc.values() if v)
        contiguous = all(sorted(v) == list(range(len(v))) for doc, v in pages_by_doc.items()
                         if doc not in (docs[0], docs[-1]))   # shard-boundary docs may be split
        ti = pq.read_table(local_path(name, rf), columns=["image"]).slice(0, 3).to_pydict()
        sizes = []
        for img in ti["image"]:
            im = Image.open(io.BytesIO(img["bytes"]))
            sizes.append(list(im.size))
        rep["counts"][name + "_shard0"] = {"n_pages": t.num_rows, "n_docs": len(docs),
                                           "sample_image_sizes": sizes}
        rep["schema"][name] = [f.name for f in pq.read_schema(local_path(name, rf))]
        check(f"{name}_pages_zero_based", zero_based, f"min page_number == 0 for all {len(docs)} shard-0 docs")
        check(f"{name}_pages_contiguous", contiguous, "page_number == 0..n-1 (interior docs)")
        check(f"{name}_images_decode", len(sizes) == 3, f"3 images decoded, sizes {sizes}")

    # 3. mpdocvqa fidelity: AHS-uni val vs the LOCAL lmms-lab val parquet (docs, question ids, answers,
    #    and the evidence-page basis: evidence.pages must equal the _pN suffix of page_ids[answer_page_idx])
    import ast
    lmms = sorted(_glob.glob(MPDOCVQA_VAL_GLOB))
    if lmms:
        lt = pq.read_table(lmms[0], columns=["questionId", "doc_id", "page_ids", "answer_page_idx",
                                             "question", "answers"]).to_pydict()
        at = pq.read_table(local_path("mpdocvqa_qa", "data/val-00000-of-00001.parquet")).to_pydict()
        a_by_qid = {q["id"]: (doc["id"], ev["pages"], ans["variants"], q["text"])
                    for q, doc, ev, ans in zip(at["question"], at["document"], at["evidence"], at["answer"])}
        n_match = n_seen = n_evid_ok = n_ans_ok = 0
        for i in range(len(lt["questionId"])):
            qid = str(lt["questionId"][i])
            if qid not in a_by_qid:
                continue
            n_seen += 1
            a_doc, a_pages, a_vars, a_text = a_by_qid[qid]
            if a_doc == str(lt["doc_id"][i]) and a_text.strip() == str(lt["question"][i]).strip():
                n_match += 1
            pids = [str(x) for x in ast.literal_eval(lt["page_ids"][i])]
            gold_pid = pids[int(lt["answer_page_idx"][i])]
            gold_doc_page = int(gold_pid.rsplit("_p", 1)[1])
            if list(a_pages) and gold_doc_page in list(a_pages):
                n_evid_ok += 1
            l_ans = {str(x).strip().lower() for x in ast.literal_eval(lt["answers"][i])}
            if l_ans & {str(v).strip().lower() for v in a_vars}:
                n_ans_ok += 1
        rep["counts"]["mpdocvqa_val_join_vs_lmms_shard0"] = {
            "n_joined": n_seen, "doc+question_match": n_match, "evidence_page_match": n_evid_ok,
            "answer_overlap": n_ans_ok}
        check("mpdocvqa_qa_matches_local_lmms_val", n_seen > 50 and n_match == n_seen and
              n_evid_ok >= 0.95 * n_seen and n_ans_ok >= 0.95 * n_seen,
              f"joined {n_seen} qids from lmms val shard 0: doc/question {n_match}, "
              f"evidence-page {n_evid_ok}, answers {n_ans_ok}")
    else:
        check("mpdocvqa_qa_matches_local_lmms_val", False, "local lmms-lab val parquet not found")

    # 4. dude QA <-> corpus join on shard-0 docs
    dq = pq.read_table(local_path("dude_qa", "data/train-00000-of-00001.parquet")).to_pydict()
    d_train_docs = {r["id"] for r in dq["document"]}
    shard0 = json.load(open(PIN_PATH))["sources"]["dude_corpus"]["files"]
    c0 = pq.read_table(local_path("dude_corpus", list(shard0)[0]), columns=["document_id"]).to_pydict()
    c_docs = set(c0["document_id"])
    inter = len(c_docs & d_train_docs)
    rep["counts"]["dude_shard0_docs_in_train_qa"] = {"corpus_docs": len(c_docs), "in_train_qa": inter}
    check("dude_corpus_joins_qa", inter > 0, f"{inter}/{len(c_docs)} shard-0 corpus docs have train QA")

    # 5. full-download estimate from the pin
    pin = json.load(open(PIN_PATH))
    total = sum(sum(s["files"].values()) for s in pin["sources"].values())
    have = sum(os.path.getsize(local_path(n, rf))
               for n, s in pin["sources"].items() for rf in s["files"]
               if os.path.exists(local_path(n, rf)))
    rep["full_download"] = {"total_gb": round(total / 1e9, 2), "already_gb": round(have / 1e9, 2),
                            "remaining_gb": round((total - have) / 1e9, 2)}
    rep["verdict"] = "PASS" if ok else "FAIL"
    json.dump(rep, open(SAMPLE_REPORT, "w"), indent=1)
    print(f"[verify-sample] {rep['verdict']} — written {SAMPLE_REPORT}", flush=True)
    return rep


def _pctl(sorted_vals: List[int]) -> List[int]:
    if not sorted_vals:
        return [0, 0, 0]
    n = len(sorted_vals)
    return [sorted_vals[n // 2], sorted_vals[min(n - 1, int(0.9 * n))], sorted_vals[-1]]


def main():
    os.chdir(_REPO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="QA+meta full, corpora first-shard-only (~1.6 GB)")
    ap.add_argument("--full", action="store_true", help="everything (~34.3 GB); orchestrator-run")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--verify-sample", action="store_true", dest="verify")
    ap.add_argument("--only", type=str, default=None, help="comma-separated source names (with --full)")
    args = ap.parse_args()
    names = list(SOURCES)
    if args.only:
        names = [n.strip() for n in args.only.split(",")]
        assert all(n in SOURCES for n in names), f"unknown source in --only; valid: {list(SOURCES)}"
    if args.sample:
        fetch(names, sample=True); return
    if args.full:
        fetch(names, sample=False); return
    if args.status:
        status(); return
    if args.verify:
        verify_sample(); return
    ap.error("pass --sample | --verify-sample | --full | --status")


if __name__ == "__main__":
    main()
