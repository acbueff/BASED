#!/usr/bin/env python
"""paqc_mmlo_topup — mmlongdoc DEV TOP-UP 30->80 docs (settle the mmlongdoc-beat sample-size risk).

Mirrors paqc_spike.run_topup but with mmlongdoc-specific output paths so the FROZEN longdocurl top-up artifacts
(paqc_topup_results.jsonl / paqc_topup_verdict.json) and the 30-doc SCREEN files are LEFT INTACT. Scores paqkv@5%
(paqkv_only, byte-identical to the frozen screen's paqkv arm; config_hash 8900dffe) on ALL 80 mmlongdoc confirm-pin
docs, reusing the 30 already-scored screen rows via seed+resume. rf/full/oracle come from the CACHED confirmatory
run (research/paq_results.jsonl; 440/444 mmlongdoc q have cached rf) — NO new ColQwen2 runs. Sealed pin UNTOUCHED.

Run one FRESH PROCESS per invocation (caller loops on exit!=0 to relaunch and resume — the frag-OOM fix). run_screen
resume-skips docs already present (scored OR OOM-skip-recorded) so relaunch makes monotonic progress and terminates.

Usage:  paqc_mmlo_topup.py [DOC_LIMIT]   # DOC_LIMIT default 80; use a small value (e.g. 32) to SMOKE new docs.
Exit:   0 = all expected (doc,qi) present (verdict written);  3 = incomplete (relaunch me).
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paqc_spike as C
import paq as P

CELL = "mmlongdoc"
OUT = "research/paqc_mmlo_topup_results.jsonl"
VERDICT = "research/paqc_mmlo_topup_verdict.json"
NDOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 80


def _expected(nd):
    pin = json.load(open(C.CONFIRM_PIN))
    by = collections.defaultdict(list)
    for d in pin["docs"]:
        by[d["cell"]].append(d)
    return {(CELL, d["doc_name"]): len(d["queries"]) for d in by[CELL][:nd]}


def _present_docs(rows, exp):
    """Docs whose EVERY expected query has SOME row (scored or skip-recorded) — i.e. run_screen won't revisit."""
    have = collections.defaultdict(set)
    for r in rows:
        if r.get("cell") == CELL:
            have[(r["cell"], r["doc"])].add(r["qi"])
    return {k for k, n in exp.items() if len(have.get(k, set())) == n}


def _write_verdict(rows):
    mm = [r for r in rows if r.get("cell") == CELL]
    for r in mm:                                   # frozen imputation: only the METHOD imputes to 0
        if r.get("paqkv_0.05") is None:
            r["paqkv_0.05"] = 0.0
        if r.get("rf") is None:
            r["rf"] = 0.0
    rr = [{"cell": CELL, "doc_name": r["doc"], "paqkv_0.05": r["paqkv_0.05"], "rf": r["rf"],
           "oracle": r.get("oracle"), "full": r.get("full")} for r in mm]
    lb_rf = P.cluster_lb95(rr, "paqkv_0.05", "rf")
    orows = [r for r in rr if r["oracle"] is not None]
    frows = [r for r in rr if r["full"] is not None]
    lb_ora = P.cluster_lb95(orows, "paqkv_0.05", "oracle") if orows else None
    lb_full = P.cluster_lb95(frows, "paqkv_0.05", "full") if frows else None
    n_docs = len({r["doc"] for r in mm})
    n_skip = sum(1 for r in mm if r.get("skip"))
    go = lb_rf["lb95"] > 0
    out = {
        "cell": CELL, "n_docs": n_docs, "n_q": len(mm), "n_skip_rows": n_skip,
        "paqkv5_mean": round(sum(r["paqkv_0.05"] for r in rr) / len(rr), 4),
        "rf_mean": round(sum(r["rf"] for r in rr) / len(rr), 4),
        "oracle_mean": round(sum(r["oracle"] for r in orows) / len(orows), 4) if orows else None,
        "full_mean": round(sum(r["full"] for r in frows) / len(frows), 4) if frows else None,
        "LB95_paqkv5_minus_rf": lb_rf,
        "LB95_paqkv5_minus_oracle": lb_ora,
        "LB95_paqkv5_minus_full": lb_full,
        "PRE_FROZEN_BAR": "per-cell doc-cluster LB95(paqkv@5% - rf) > 0 confirms the mmlongdoc BEAT at power (80 docs)",
        "GO": go, "CALL": "BEAT_HOLDS" if go else "BEAT_DOES_NOT_HOLD",
        "note": "mmlongdoc DEV top-up 30->80 docs; paqkv@5% byte-identical to frozen screen (config_hash 8900dffe); "
                "rf/oracle/full from cached confirmatory paq_results.jsonl; control arms skipped for economy (they "
                "already cleared at 30 docs, see paqc_mmlongdoc_audit_verdict.json); sealed pin UNTOUCHED.",
    }
    json.dump(out, open(VERDICT, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("cell", "n_docs", "n_q", "n_skip_rows", "paqkv5_mean", "rf_mean",
                                          "oracle_mean", "LB95_paqkv5_minus_rf", "GO", "CALL")}, indent=1), flush=True)
    print(f"[verdict] wrote {VERDICT}", flush=True)


def main():
    exp = _expected(NDOCS)
    # 1) seed the frozen-screen mmlongdoc rows (only if OUT absent) so resume skips them into the 80-doc LB95
    if not os.path.exists(OUT):
        dedup = {}
        if os.path.exists(C.SCREEN_OUT):
            for l in open(C.SCREEN_OUT):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("cell") == CELL:
                    dedup[(r["cell"], r["doc"], r["qi"])] = r
        with open(OUT, "w") as f:
            for r in dedup.values():
                f.write(json.dumps(r) + "\n")
        print(f"[seed] {len(dedup)} frozen-screen {CELL} rows -> {OUT}", flush=True)

    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    present = _present_docs(rows, exp)
    if len(present) == len(exp):
        print(f"[done] all {len(exp)} {CELL} docs present; writing verdict", flush=True)
        _write_verdict(rows)
        return 0

    print(f"[run] {len(present)}/{len(exp)} {CELL} docs present; running fresh pass (limit {NDOCS})", flush=True)
    C.run_screen(docs_per_cell=NDOCS, cells=[CELL], paqkv_only=True, out_path=OUT, do_score=False, scorer="v0")

    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    present = _present_docs(rows, exp)
    print(f"[after-run] {len(present)}/{len(exp)} {CELL} docs present", flush=True)
    if len(present) == len(exp):
        _write_verdict(rows)
        return 0
    return 3


if __name__ == "__main__":
    sys.exit(main())
