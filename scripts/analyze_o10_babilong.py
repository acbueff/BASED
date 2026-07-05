#!/usr/bin/env python3
"""
O10 BABILong — paired statistics: the dual-background CONTAMINATION test + HASTE-vs-full.

Reads the BABILong artifacts (le16k + 32k). For each (task, ctx) cell:
  - CONTAMINATION (the O10(b) gate): per method, pair pg19 vs non_pg19 by `payload_id` (the SAME bAbI
    payload inserted into both backgrounds) -> Δ_bg = score(pg19) - score(non_pg19), McNemar + bootstrap CI.
    A HASTE gain that exists on pg19 but vanishes on non_pg19 (fineweb-edu) would show as a positive HASTE
    Δ_bg with HASTE_non_pg19 at/below baselines -> contaminated. (babi_qa_em is binary.)
  - HASTE-vs-full per (task, ctx, background), McNemar + bootstrap CI.
Pairs by (ctx_len, seed, payload_id). Writes paper_results_o10_babilong_stats.json.

Usage: python scripts/analyze_o10_babilong.py --out paper_results_o10_babilong_stats.json <artifact ...>
"""
import argparse, json, os, sys
from collections import defaultdict
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
from eval_o3_query_aware_snapkv import mcnemar_exact_p, paired_diff_ci
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", nargs="+")
    ap.add_argument("--out", default="paper_results_o10_babilong_stats.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    op = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    if os.path.exists(op) and not args.force:
        raise SystemExit(f"refusing to clobber {op} (use --force)")

    # by (task,ctx,cond,bg) -> {(seed,payload_id): score}
    rec = defaultdict(dict)
    conds, tasks, ctxs = set(), set(), set()
    for path in args.artifacts:
        for r in json.load(open(path))["per_trial"]:
            rec[(r["task"], r["ctx_len"], r["condition"], r["background"])][(r["seed"], r["payload_id"])] = r["score"]
            conds.add(r["condition"]); tasks.add(r["task"]); ctxs.add(r["ctx_len"])

    def paired(a_map, b_map):
        keys = sorted(set(a_map) & set(b_map))
        return [a_map[k] for k in keys], [b_map[k] for k in keys]

    def mcnemar_block(A, B):
        aw = sum(1 for x, y in zip(A, B) if x > 0.5 and y <= 0.5)
        bw = sum(1 for x, y in zip(A, B) if x <= 0.5 and y > 0.5)
        return {"a_win": aw, "b_win": bw, "p_raw": round(mcnemar_exact_p(aw, bw), 6)}

    out = {"_meta": {"note": "BABILong paired stats: contamination (pg19 vs non_pg19 by payload_id) + HASTE-vs-full",
                     "metric": "babi_qa_em (binary)", "pairing": "(seed, payload_id)",
                     "source_artifacts": [os.path.basename(p) for p in args.artifacts]},
           "contamination": {}, "haste_vs_full": {}}
    for task in sorted(tasks):
        for ctx in sorted(ctxs):
            # contamination per method
            for cond in sorted(conds):
                pg = rec.get((task, ctx, cond, "pg19"), {})
                npg = rec.get((task, ctx, cond, "non_pg19"), {})
                A, B = paired(pg, npg)
                if not A:
                    continue
                dmean, lo, hi = paired_diff_ci(A, B)
                out["contamination"][f"{task}/{ctx}/{cond}"] = {
                    "n": len(A), "mean_pg19": round(float(np.mean(A)), 4),
                    "mean_non_pg19": round(float(np.mean(B)), 4),
                    "delta_pg19_minus_nonpg19": {"mean": round(dmean, 4), "ci95": [round(lo, 4), round(hi, 4)]},
                    "mcnemar": mcnemar_block(A, B)}
            # HASTE vs full per background
            for bg in ("pg19", "non_pg19"):
                ha = rec.get((task, ctx, "haste", bg), {})
                fu = rec.get((task, ctx, "full", bg), {})
                A, B = paired(ha, fu)
                if not A:
                    continue
                dmean, lo, hi = paired_diff_ci(A, B)
                out["haste_vs_full"][f"{task}/{ctx}/{bg}"] = {
                    "n": len(A), "mean_haste": round(float(np.mean(A)), 4),
                    "mean_full": round(float(np.mean(B)), 4),
                    "delta_haste_minus_full": {"mean": round(dmean, 4), "ci95": [round(lo, 4), round(hi, 4)]},
                    "mcnemar": mcnemar_block(A, B)}
    json.dump(out, open(op, "w"), indent=2)
    print("=== contamination: HASTE Δ(pg19 - non_pg19) ===")
    for k, v in sorted(out["contamination"].items()):
        if "/haste" in k:
            print(f"  {k}: pg19={v['mean_pg19']:.3f} non_pg19={v['mean_non_pg19']:.3f} "
                  f"Δ={v['delta_pg19_minus_nonpg19']['mean']:+.3f} CI{v['delta_pg19_minus_nonpg19']['ci95']}")
    print("=== HASTE vs full ===")
    for k, v in sorted(out["haste_vs_full"].items()):
        print(f"  {k}: haste={v['mean_haste']:.3f} full={v['mean_full']:.3f} "
              f"Δ={v['delta_haste_minus_full']['mean']:+.3f} CI{v['delta_haste_minus_full']['ci95']}")
    print(f"Saved {op}")

if __name__ == "__main__":
    main()
