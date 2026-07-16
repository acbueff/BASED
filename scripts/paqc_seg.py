#!/usr/bin/env python
"""paqc_seg — FRESH-PROCESS per-(scorer,cell) DEV-bar segment driver + V2-robust verdict.

Why: the single-process DEV bar (--dev-bar) crashed mid-mmlongdoc from CUDA-memory FRAGMENTATION accumulated over
80 longdocurl + mmlongdoc in ONE process (the earlier screen fix only held because the RESUMED screen ran
mmlongdoc in a FRESH short process). Fix = run each (scorer,cell) segment in a SEPARATE fresh process (clean CUDA
memory). This driver does NOT edit scripts/paqc_spike.py -> the frozen scoring harness (config_hash 8900dffe) and
its paqkv scoring are BYTE-IDENTICAL; only orchestration changes. run_screen already empties the cache between docs
and guards prefill/preview/decode with caught-OOM->recorded-skip; fresh-process isolation is the effective fix
(the screen ran all 30 mmlongdoc incl. q1-2023-bilibili cleanly in a fresh process).

Usage (one fresh process each; caller manages .haste_gpu.lock):
  paqc_seg.py --clean   <scorer> <cell>     # drop rows of INCOMPLETE docs of <cell> so they fully re-run
  paqc_seg.py --segment <scorer> <cell>     # --clean then run_screen for that (scorer,cell) segment
  paqc_seg.py --verdict                     # V1 sole-primary GO/NO-GO (V2 optional/diagnostic) -> paqc_scorer_verdict.json
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paqc_spike as C
import paq as P


def _expected(cell):
    """{(cell,doc_name): n_queries} for the DEV-bar docs of `cell` (by[cell][:BAR_CELL_DOCS[cell]])."""
    pin = json.load(open(C.CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    nd = C.BAR_CELL_DOCS[cell]
    return {(cell, d["doc_name"]): len(d["queries"]) for d in by[cell][:nd]}


def _complete_docs(rows, exp, cell):
    """Set of (cell,doc) whose EVERY expected query has a row with a valid paqkv_0.05 (skip rows don't count)."""
    have = collections.defaultdict(set)
    for r in rows:
        if r.get("cell") == cell and r.get("paqkv_0.05") is not None:
            have[(r["cell"], r["doc"])].add(r["qi"])
    return {k for k, n in exp.items() if len(have.get(k, set())) == n}


def clean_incomplete(scorer, cell):
    """Rewrite SCORER_FILES[scorer] keeping ALL rows of other cells + rows of COMPLETE docs of `cell`; DROP rows of
    incomplete/partial/skip docs of `cell` so run_screen re-does them fully (resume skips only complete docs)."""
    path = C.SCORER_FILES[scorer]
    if not os.path.exists(path):
        print(f"[clean] {path} absent — nothing to clean"); return
    rows = [json.loads(l) for l in open(path) if l.strip()]
    exp = _expected(cell)
    complete = _complete_docs(rows, exp, cell)
    kept, dropped = [], collections.Counter()
    for r in rows:
        if r.get("cell") == cell and (cell, r.get("doc")) not in complete:
            dropped[r.get("doc")] += 1
            continue
        kept.append(r)
    with open(path, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"[clean] {cell}: {len(complete)}/{len(exp)} complete docs kept; dropped {sum(dropped.values())} rows "
          f"from {len(dropped)} incomplete docs {list(dropped)[:8]}", flush=True)


def run_segment(scorer, cell):
    clean_incomplete(scorer, cell)
    C.run_screen(paqkv_only=True, out_path=C.SCORER_FILES[scorer], do_score=False, scorer=scorer,
                 cells=[cell], cell_docs={cell: C.BAR_CELL_DOCS[cell]})
    # report post-segment completeness
    rows = [json.loads(l) for l in open(C.SCORER_FILES[scorer]) if l.strip()]
    exp = _expected(cell)
    comp = _complete_docs(rows, exp, cell)
    print(f"[segment] {scorer}/{cell}: {len(comp)}/{len(exp)} docs complete after run", flush=True)


# ── V2-robust verdict (mirrors paqc_spike.score_scorer_bar; V1 sole primary, V2 optional/diagnostic) ──
def _prep(dd, name):
    for k, r in dd.items():
        if r.get("paqkv_0.05") is None:
            r["paqkv_0.05"] = 0.0                    # METHOD failure -> 0 (Sol #2: only the method imputes)
        assert r.get("rf") is not None, f"{name}: missing cached rf at {k} (must not happen — rf pre-checked)"
    return dd


def _percell_vs_rf(dd, cell):
    rows = [{"cell": cell, "doc_name": k[1], "m": r["paqkv_0.05"], "rf": r["rf"]} for k, r in dd.items() if k[0] == cell]
    return P.cluster_lb95(rows, "m", "rf") if rows else None


def _mean(dd, cell, key="paqkv_0.05"):
    vs = [r[key] for k, r in dd.items() if k[0] == cell]
    return round(sum(vs) / len(vs), 4) if vs else None


def verdict():
    v0 = {k: v for k, v in C._load_variant_rows(C.TOPUP_OUT).items() if k[0] == "longdocurl"}
    v0.update({k: v for k, v in C._load_variant_rows(C.SCREEN_OUT).items() if k[0] == "mmlongdoc"})
    v1 = C._load_variant_rows(C.SCORER_FILES["v1"])
    v2 = C._load_variant_rows(C.SCORER_FILES["v2"])
    _prep(v0, "v0"); _prep(v1, "v1")
    v2_present = len(v2) > 0
    if v2_present:
        _prep(v2, "v2")

    # completeness: V1 must cover EVERY expected (doc,qid) in both cells, aligned with V0
    exp_keys = {}
    for cell in C.BAR_CELL_DOCS:
        pin = json.load(open(C.CONFIRM_PIN)); by = collections.defaultdict(list)
        for d in pin["docs"]:
            by[d["cell"]].append(d)
        for d in by[cell][:C.BAR_CELL_DOCS[cell]]:
            for q in d["queries"]:
                exp_keys[(cell, d["doc_name"], q["id"])] = True
    v1_keys = set(v1); v0_keys = set(v0); exp = set(exp_keys)
    align = {}
    for cell in C.BAR_CELL_DOCS:
        e = {k for k in exp if k[0] == cell}; k1 = {k for k in v1_keys if k[0] == cell}; k0 = {k for k in v0_keys if k[0] == cell}
        align[cell] = {"expected": len(e), "v1": len(k1), "v0": len(k0),
                       "v1_complete": e <= k1, "v1_v0_aligned": (k1 & e) == (k0 & e)}
        assert e <= k1, f"{cell}: V1 incomplete — missing {sorted(e - k1)[:8]} ({len(e-k1)} keys)"
        assert (k1 & e) == (k0 & e), f"{cell}: V1/V0 key mismatch for pairing"

    percell = {"v0": {c: _percell_vs_rf(v0, c) for c in C.BAR_CELL_DOCS},
               "v1": {c: _percell_vs_rf(v1, c) for c in C.BAR_CELL_DOCS},
               "v2": {c: (_percell_vs_rf(v2, c) if v2_present else None) for c in C.BAR_CELL_DOCS}}
    means = {name: {c: {"paqkv": _mean(dd, c), "rf": _mean(dd, c, "rf")} for c in C.BAR_CELL_DOCS}
             for name, dd in (("v0", v0), ("v1", v1), ("v2", v2 if v2_present else {}))}

    lkeys = [k for k in v1 if k[0] == "longdocurl"]
    paired = [{"cell": "longdocurl", "doc_name": k[1], "v1": v1[k]["paqkv_0.05"], "v0": v0[k]["paqkv_0.05"]} for k in lkeys]
    lb_v1_v0 = P.cluster_lb95(paired, "v1", "v0")
    long_v1_rf = [{"doc_name": k[1], "m": v1[k]["paqkv_0.05"], "rf": v1[k]["rf"]} for k in lkeys]
    lb73 = C._cluster_lb95_ndraw(long_v1_rf, "m", "rf", C.POWER_MATCH_NDRAW)

    a = (percell["v1"]["longdocurl"]["lb95"] > 0) and (percell["v1"]["mmlongdoc"]["lb95"] > 0)
    b = lb_v1_v0["lb95"] > 0
    c = lb73["lb95"] > 0
    GO = bool(a and b and c)
    out = {"config_hash": "8900dffe...(scoring harness unchanged; segmentation via paqc_seg, no scoring edit)",
           "bar": "V1 SOLE primary; V2 diagnostic-only. GO iff (a) both-cell LB95(V1-rf)>0 AND (b) longdocurl "
                  "LB95(V1-V0)>0 AND (c) 73-doc power-matched longdocurl LB95(V1-rf)>0.",
           "V2_present": v2_present, "means": means, "percell_LB95_variant_minus_rf": percell, "alignment": align,
           "longdocurl_LB95_V1_minus_V0": lb_v1_v0, "longdocurl_73doc_LB95_V1_minus_rf": lb73,
           "conditions": {"a_both_cell_V1_gt_rf": a, "b_long_V1_gt_V0": b, "c_long_73doc_V1_gt_rf": c},
           "GO": GO, "CALL": "GO" if GO else "NO-GO",
           "sealed_UNTOUCHED": "research/paqb_fresh_pin.json not read/used"}
    json.dump(out, open(C.SCORER_VERDICT, "w"), indent=1)
    show = {"CALL": out["CALL"], "conditions": out["conditions"], "V2_present": v2_present,
            "V1_percell_minus_rf": {c: round(percell["v1"][c]["lb95"], 4) for c in C.BAR_CELL_DOCS},
            "V0_percell_minus_rf": {c: round(percell["v0"][c]["lb95"], 4) for c in C.BAR_CELL_DOCS},
            "long_V1_minus_V0_lb95": round(lb_v1_v0["lb95"], 4),
            "long_73doc_V1_minus_rf_lb95": round(lb73["lb95"], 4),
            "means_paqkv": {n: {c: means[n][c]["paqkv"] for c in C.BAR_CELL_DOCS} for n in ("v0", "v1")}}
    if v2_present:
        show["V2_percell_minus_rf"] = {c: (round(percell["v2"][c]["lb95"], 4) if percell["v2"][c] else None) for c in C.BAR_CELL_DOCS}
    print(json.dumps(show, indent=1))
    print(f"[verdict] wrote {C.SCORER_VERDICT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", nargs=2, metavar=("SCORER", "CELL"))
    ap.add_argument("--segment", nargs=2, metavar=("SCORER", "CELL"))
    ap.add_argument("--verdict", action="store_true")
    a = ap.parse_args()
    if a.clean:
        clean_incomplete(*a.clean); return
    if a.segment:
        run_segment(*a.segment); return
    if a.verdict:
        verdict(); return
    ap.error("pass --clean S C | --segment S C | --verdict")


if __name__ == "__main__":
    main()
