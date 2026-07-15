#!/usr/bin/env python
"""paq_aaai_analyses — CPU-only post-hoc analyses demanded by the final AAAI cross-family review (2026-07-15).

Reads research/paq_results.jsonl (the 903-row confirmatory) + the frozen confirm pin. NO GPU, NO writes to the
frozen artifacts. Prints four analyses:
  (a) INDEPENDENT-EXTENSION: isolation stats on the 50 NEW docs/cell only (pin docs 31-80; the 30 screen docs are
      the pin prefix and are NOT independent). Does REVERSIBILITY_ISOLATED hold out-of-screen-sample?
  (b) FORMAL MECHANISM TEST: doc-cluster CI for the commitment-pressure high-tercile MINUS low-tercile difference
      in (paq - gold_frequency_static) and (paq - paq_stale); + recall-difference and MATCHED-RECALL analysis
      (does paq beat the static at EQUAL gold recall? = "reading quality not coverage" as a testable claim).
  (c) MISSINGNESS: the queries in the pin but absent/incomplete in results; worst-case isolation sensitivity.
  (d) ESTIMAND ALIGNMENT: query-micro-average vs equal-cell-weight means for the headline arms; the belief gate
      (doc-cluster bootstrap) is EQUAL-CELL-WEIGHT.

Note: the confirmatory results use the arm key `best_static`; the code (v4) relabels it `gold_frequency_static`.
This script reads whichever is present (they are the same GOLD-INFORMED static arm — NOT an accuracy ceiling).

Usage: `python scripts/paq_aaai_analyses.py [--results ...] [--pin ...] [--b 0.05]`
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paq as P   # reuse the frozen pure cluster_lb95 (doc-cluster, equal-cell-weight, 2.5th pct lower bound)

GFS_KEYS = ("gold_frequency_static", "best_static")   # accept either (relabel-safe)


def gfs(acc):
    for k in GFS_KEYS:
        if k in acc:
            return acc[k]
    return None


def _complete(rows, b, need=("paq", "paq_stale"), gfs_needed=True):
    """Complete-case per query at budget b: all `need` arms + gold_frequency_static + oracle present."""
    out = []
    for r in rows:
        br = r["by_b"].get(f"{b}")
        if not br:
            continue
        acc = br["acc"]
        if any(acc.get(a) is None for a in need):
            continue
        g = gfs(acc)
        if gfs_needed and g is None:
            continue
        if r["single"].get("oracle") is None:
            continue
        row = {"cell": r["cell"], "doc_name": r["doc_name"], "qi": r["qi"],
               "paq": acc["paq"], "oracle": r["single"]["oracle"],
               "cp": (r.get("diversity") or {}).get("commitment_pressure", 0.0),
               "gr_paq": (br.get("gold_recall") or {}).get("paq"),
               "gr_gfs": (br.get("gold_recall") or {}).get("gold_frequency_static",
                          (br.get("gold_recall") or {}).get("best_static"))}
        for a in need:
            row[a] = acc[a]
        if g is not None:
            row["gfs"] = g
        out.append(row)
    return out


def _fmt(ci):
    return f"delta={ci['delta']:+.4f}  CI95=[{ci['lb95']:+.4f}, {ci['ub95']:+.4f}]  (n_docs={ci['n_docs']}, n_q={ci['n_q']})"


# ── doc-cluster bootstrap for a DIFFERENCE of group means (the interaction test) ──
def cluster_interaction_lb95(rows, delta_key, hi_docs, lo_docs, n_boot=10000, seed=0):
    """Equal-cell-weighted, doc-cluster bootstrap of (mean delta over HIGH-pressure docs) - (over LOW). rows carry
    'cell','doc_name', delta_key. hi_docs/lo_docs = sets of doc_names. Resamples docs within each (cell,group)."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))   # cell -> doc -> [deltas]
    for r in rows:
        by[r["cell"]][r["doc_name"]].append(r[delta_key])
    cells = sorted(by)

    def group_mean(cell, docs, pool):
        vals = [d for doc in pool if doc in docs for d in by[cell][doc]]
        return (sum(vals) / len(vals)) if vals else None

    def stat(sampler):
        per_cell = []
        for c in cells:
            docs = list(by[c])
            samp = sampler(docs)
            mh = group_mean(c, hi_docs, samp); ml = group_mean(c, lo_docs, samp)
            if mh is not None and ml is not None:
                per_cell.append(mh - ml)
        return (sum(per_cell) / len(per_cell)) if per_cell else 0.0

    point = stat(lambda docs: docs)
    rng = random.Random(seed); dist = []
    for _ in range(n_boot):
        dist.append(stat(lambda docs: [docs[rng.randrange(len(docs))] for _ in docs]))
    dist.sort()
    return {"delta": point, "lb95": dist[int(0.025 * n_boot)], "ub95": dist[int(0.975 * n_boot)]}


def isolation(rows, tag):
    """paq vs paq_stale and vs gold_frequency_static, doc-cluster (equal-cell) LB95; ISOLATED iff both lb95>0."""
    st_ci = P.cluster_lb95(rows, "paq", "paq_stale")
    gf_ci = P.cluster_lb95([r for r in rows if "gfs" in r], "paq", "gfs")
    iso = st_ci["lb95"] > 0 and gf_ci["lb95"] > 0
    print(f"  [{tag}]  n_q={len(rows)}  n_docs={len({(r['cell'], r['doc_name']) for r in rows})}")
    print(f"    paq - paq_stale            : {_fmt(st_ci)}   {'LB>0 OK' if st_ci['lb95'] > 0 else 'includes 0'}")
    print(f"    paq - gold_frequency_static: {_fmt(gf_ci)}   {'LB>0 OK' if gf_ci['lb95'] > 0 else 'includes 0'}")
    print(f"    => {'REVERSIBILITY_ISOLATED' if iso else 'NOT_ISOLATED'}")
    return iso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="research/paq_results.jsonl")
    ap.add_argument("--pin", default="research/paq_confirm_pin.json")
    ap.add_argument("--b", type=float, default=0.05)
    args = ap.parse_args()
    b = args.b
    rows = [json.loads(l) for l in open(args.results)]
    pin = json.load(open(args.pin))
    cells = sorted({r["cell"] for r in rows})

    # pin doc order per cell (screen = first 30; new = 31..)
    order = collections.defaultdict(list)
    for d in pin["docs"]:
        order[d["cell"]].append(d["doc_name"])
    screen_docs = {c: set(order[c][:30]) for c in order}
    new_docs = {c: set(order[c][30:]) for c in order}

    comp = _complete(rows, b)
    print("=" * 96)
    print(f"PAQ AAAI post-hoc analyses  |  results={args.results}  n_rows={len(rows)}  b={b}  "
          f"complete-cases={len(comp)}")
    print("=" * 96)

    # ── (a) INDEPENDENT-EXTENSION ──
    print("\n(a) INDEPENDENT-EXTENSION — isolation on the 50 NEW docs/cell only (pin docs 31-80):")
    for c in cells:
        print(f"  screen docs/cell={len(screen_docs.get(c, []))}  new docs/cell={len(new_docs.get(c, []))}  [{c}]")
    new_rows = [r for r in comp if r["doc_name"] in new_docs.get(r["cell"], set())]
    iso_new = isolation(new_rows, "50-new-docs/cell, pooled")
    for c in cells:
        isolation([r for r in new_rows if r["cell"] == c], f"new-docs {c}")
    print(f"  VERDICT(a): isolation on the independent extension = "
          f"{'HOLDS' if iso_new else 'DOES NOT HOLD (pooled)'}")

    # ── (b) FORMAL MECHANISM TEST ──
    print("\n(b) FORMAL MECHANISM TEST — commitment-pressure high-tercile MINUS low-tercile (doc-cluster CI):")
    # per-query deltas
    for r in comp:
        r["d_stale"] = r["paq"] - r["paq_stale"]
        r["d_gfs"] = (r["paq"] - r["gfs"]) if "gfs" in r else None
    for label, dk in (("paq - gold_frequency_static", "d_gfs"), ("paq - paq_stale", "d_stale")):
        print(f"  interaction on ({label}):")
        # per-cell tercile split by commitment pressure (doc-level), then pooled equal-cell
        rws = [r for r in comp if r.get(dk) is not None]
        pooled_hi, pooled_lo = set(), set()
        for c in cells:
            crows = [r for r in rws if r["cell"] == c]
            docvals = {}
            for r in crows:
                docvals.setdefault(r["doc_name"], r["cp"])
            if len(docvals) < 6:
                print(f"    [{c}] too few docs for terciles"); continue
            vals = sorted(docvals.values()); lo_t, hi_t = vals[len(vals) // 3], vals[2 * len(vals) // 3]
            hi = {d for d, v in docvals.items() if v >= hi_t}; lo = {d for d, v in docvals.items() if v <= lo_t}
            pooled_hi |= hi; pooled_lo |= lo
            hi_m = st.mean([r[dk] for r in crows if r["doc_name"] in hi])
            lo_m = st.mean([r[dk] for r in crows if r["doc_name"] in lo])
            ci = cluster_interaction_lb95([r for r in crows], dk, hi, lo)
            print(f"    [{c}] high={hi_m:+.4f} low={lo_m:+.4f}  high-low: {_fmt({**ci, 'n_docs': len(hi | lo), 'n_q': sum(1 for r in crows if r['doc_name'] in hi | lo)})}"
                  f"  {'INTERACTION sig' if ci['lb95'] > 0 else 'NOT sig'}")
        ci_p = cluster_interaction_lb95(rws, dk, pooled_hi, pooled_lo)
        sig = ci_p["lb95"] > 0
        print(f"    [pooled] high-low: {_fmt({**ci_p, 'n_docs': len(pooled_hi | pooled_lo), 'n_q': sum(1 for r in rws if r['doc_name'] in pooled_hi | pooled_lo)})}"
              f"  => interaction {'SURVIVES (sig>0)' if sig else 'FAILS (CI includes 0)'}")

    # recall-difference + matched-recall ("reading quality not coverage")
    print("  recall & matched-recall (paq vs gold_frequency_static):")
    rr = [r for r in comp if r.get("gr_paq") is not None and r.get("gr_gfs") is not None and "gfs" in r]
    if rr:
        dr = st.mean([r["gr_paq"] - r["gr_gfs"] for r in rr])
        print(f"    mean gold-recall(paq) - gold-recall(gfs) = {dr:+.4f}  (n_q={len(rr)})  "
              f"[~0 => coverage is NOT the driver]")
        matched = [r for r in rr if abs((r["gr_paq"] or 0) - (r["gr_gfs"] or 0)) < 1e-9]
        if matched:
            for r in matched:
                r["d_gfs_m"] = r["paq"] - r["gfs"]
            mci = P.cluster_lb95(matched, "paq", "gfs")
            print(f"    MATCHED-RECALL (equal gold-recall) paq - gfs: {_fmt(mci)}  n_q={len(matched)}  "
                  f"=> reading-quality claim {'SUPPORTED (LB>0)' if mci['lb95'] > 0 else 'NOT supported'}")
        else:
            print("    no equal-gold-recall queries")
    else:
        print("    gold_recall not recorded for both arms")
    print("  VERDICT(b): report whether the interaction CIs above exclude 0 (per the review, expect it may NOT).")

    # ── (c) MISSINGNESS ──
    print("\n(c) MISSINGNESS — pin queries absent or incomplete in results:")
    pin_q = {(d["cell"], d["doc_name"], qi) for d in pin["docs"] for qi in range(len(d["queries"]))}
    res_q = {(r["cell"], r["doc_name"], r["qi"]) for r in rows}
    # incomplete = present but paq/paq_stale/gfs/oracle None at b
    incomplete = set()
    for r in rows:
        br = r["by_b"].get(f"{b}", {}); acc = br.get("acc", {})
        if acc.get("paq") is None or acc.get("paq_stale") is None or gfs(acc) is None or r["single"].get("oracle") is None:
            incomplete.add((r["cell"], r["doc_name"], r["qi"]))
    missing = (pin_q - res_q) | incomplete
    print(f"  pin queries={len(pin_q)}  results rows={len(res_q)}  missing/incomplete={len(missing)}")
    for m in sorted(missing):
        print(f"    MISSING {m}")
    # worst-case isolation sensitivity on the pooled complete set: add the missing as adversarial rows
    if missing:
        for favor in (True, False):
            aug = [dict(r) for r in comp]
            for (c, dn, qi) in missing:
                aug.append({"cell": c, "doc_name": dn, "qi": qi,
                            "paq": 1.0 if favor else 0.0, "paq_stale": 0.0 if favor else 1.0,
                            "gfs": 0.0 if favor else 1.0, "oracle": 1.0,
                            "cp": 0.0, "gr_paq": None, "gr_gfs": None})
            st_ci = P.cluster_lb95(aug, "paq", "paq_stale")
            gf_ci = P.cluster_lb95([r for r in aug if "gfs" in r], "paq", "gfs")
            print(f"  worst-case ({'FAVOR' if favor else 'DISFAVOR'} paq): "
                  f"paq-paq_stale lb95={st_ci['lb95']:+.4f}  paq-gfs lb95={gf_ci['lb95']:+.4f}  "
                  f"=> {'still ISOLATED' if (st_ci['lb95'] > 0 and gf_ci['lb95'] > 0) else 'NOT isolated'}")
    else:
        print("  no missing/incomplete queries")

    # ── (d) ESTIMAND ALIGNMENT ──
    print("\n(d) ESTIMAND ALIGNMENT — query-micro-average vs equal-cell-weight (headline arms, complete-cases):")
    arms = [("paq", "paq"), ("paq_stale", "paq_stale"), ("gold_frequency_static", "gfs")]
    micro = {}
    eqcell = {}
    for name, key in arms:
        vals = [r[key] for r in comp if key in r]
        micro[name] = st.mean(vals) if vals else None
        cellm = []
        for c in cells:
            cv = [r[key] for r in comp if r["cell"] == c and key in r]
            if cv:
                cellm.append(st.mean(cv))
        eqcell[name] = st.mean(cellm) if cellm else None
    print(f"    {'arm':<26}{'micro-avg(pooled)':>20}{'equal-cell-weight':>20}")
    for name, _ in arms:
        m = micro[name]; e = eqcell[name]
        print(f"    {name:<26}{(f'{m:.4f}' if m is not None else '-'):>20}{(f'{e:.4f}' if e is not None else '-'):>20}")
    print(f"    delta paq - paq_stale        micro={micro['paq'] - micro['paq_stale']:+.4f}   "
          f"equal-cell={eqcell['paq'] - eqcell['paq_stale']:+.4f}")
    if micro['gold_frequency_static'] is not None:
        print(f"    delta paq - gold_freq_static micro={micro['paq'] - micro['gold_frequency_static']:+.4f}   "
              f"equal-cell={eqcell['paq'] - eqcell['gold_frequency_static']:+.4f}")
    print("    NOTE: the belief gate uses the doc-cluster bootstrap = EQUAL-CELL-WEIGHT. 'pooled' in the verdict "
          "text = query-micro-average and is a DIFFERENT estimand; report consistently.")
    print("\n" + "=" * 96)


if __name__ == "__main__":
    main()
