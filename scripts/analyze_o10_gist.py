#!/usr/bin/env python3
"""
O10(c) gist-on/off control — paired analysis + the pre-registered δ=0.05 rule.

Reads the gist-control artifacts (each carrying both `haste` [gist-on] and `haste_gist_off`
[gist-off = set_memory_dropout("fact_only_remove")] conditions) for the representative subset:
RULER {vt, mv_niah}, LV-Eval factrecall, BABILong qa2. Pairs gist-on vs gist-off per
{task × context × background} cell and computes Δ = on − off with paired bootstrap 95% CI + McNemar
(binary metrics). Holm-corrects across the primary family.

Pre-registered decision (per REV_2026-06-24_03__methods__r2):
  - gist MATTERS  iff Holm-corrected paired 95% CI lower bound of Δ > +0.05 on ANY primary cell;
  - gist DEAD (lift O10(c) provisional flag) iff EVERY primary cell's 95% CI ⊂ [-0.05, +0.05];
  - else INCONCLUSIVE.
LV-Eval contributes paired-example uncertainty only (single fixed pass; no seed variance) — stamped.

Usage: python scripts/analyze_o10_gist.py --out paper_results_o10_gist_stats.json <artifact.json ...>
"""
import argparse, json, os, sys
from collections import defaultdict
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
from eval_o3_query_aware_snapkv import mcnemar_exact_p, paired_diff_ci, holm
import numpy as np

DELTA = 0.05  # pre-registered materiality / equivalence half-width

def _ctx(r):
    # Prefer `tier` (LV-Eval: 16k/32k) over `ctx_len` (per-example token count, which VARIES) so LV-Eval
    # groups into 2 tier-cells, not many singleton length-cells (per REV_2026-06-24_04 BLOCKER).
    if r.get("tier") is not None:
        return str(r["tier"])
    return str(r["ctx_len"]) if r.get("ctx_len") is not None else "na"

def cell_key(r):
    bg = r.get("background") or (r.get("corpus", {}) or {}).get("background") or "na"
    return (r.get("task") or r.get("dataset"), _ctx(r), str(bg))

def trial_key(r):
    return (_ctx(r), r.get("seed"), r.get("payload_id", r.get("trial_index")))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", nargs="+")
    ap.add_argument("--out", default="paper_results_o10_gist_stats.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = ap.parse_args()
    _op = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    if os.path.exists(_op) and not args.force:
        raise SystemExit(f"refusing to clobber {_op} (use --force)")

    # gather per-(benchmark-file, cell): on/off score maps keyed by trial
    cells = {}  # (file, task, ctx, bg) -> {"on":{tk:score}, "off":{tk:score}, "metric":m, "binary":bool}
    for path in args.artifacts:
        d = json.load(open(path))
        fname = os.path.basename(path)
        for r in d["per_trial"]:
            cond = r["condition"]
            if cond not in ("haste", "haste_gist_off"):
                continue
            ck = (fname,) + cell_key(r)
            c = cells.setdefault(ck, {"on": {}, "off": {}, "on_pred": {}, "off_pred": {},
                                      "metric": r.get("metric", "?")})
            tk = trial_key(r)
            if cond == "haste":
                c["on"][tk] = r["score"]; c["on_pred"][tk] = r.get("prediction", "")
            else:
                c["off"][tk] = r["score"]; c["off_pred"][tk] = r.get("prediction", "")

    # Diagnose incomplete cells (one arm present, the other missing/mis-keyed) BEFORE the verdict, so a
    # dropped on/off arm cannot silently shrink the primary family (per REV_2026-06-24_04 MAJOR).
    incomplete = []
    for ck, c in cells.items():
        on_n, off_n = len(c["on"]), len(c["off"])
        paired_n = len(set(c["on"]) & set(c["off"]))
        # Complete ONLY if both arms are non-empty AND every trial is paired (no unmatched keys dropped).
        if not (paired_n > 0 and paired_n == on_n == off_n):
            unmatched = sorted([str(k) for k in (set(c["on"]) ^ set(c["off"]))])[:8]
            incomplete.append({"cell": str(ck), "on_n": on_n, "off_n": off_n,
                               "paired_n": paired_n, "unmatched_keys_sample": unmatched})

    # binary if metric is exact-match-like
    BINARY_METRICS = {"exact_match", "babi_qa_em"}
    mcnemar_named, results = [], {}
    for ck, c in cells.items():
        keys = sorted(set(c["on"]) & set(c["off"]))
        if not keys:
            continue
        on = [c["on"][k] for k in keys]; off = [c["off"][k] for k in keys]
        dmean, lo, hi = paired_diff_ci(on, off)
        binary = c["metric"] in BINARY_METRICS
        # Toggle-live check (per REV_2026-06-24_05 code MAJOR): a no-op toggle yields identical PREDICTIONS
        # even when score-deltas are 0; the analyzer must see prediction divergence, not just scores, or it
        # can bless the exact no-op failure mode the archived INVALID run produced.
        pred_diff = sum(1 for k in keys if c["on_pred"].get(k, "") != c["off_pred"].get(k, ""))
        entry = {"file": ck[0], "task": ck[1], "ctx": ck[2], "background": ck[3],
                 "metric": c["metric"], "n": len(keys),
                 "mean_on": round(float(np.mean(on)), 4), "mean_off": round(float(np.mean(off)), 4),
                 "pred_diff_n": pred_diff, "pred_identity_rate": round(1 - pred_diff / len(keys), 4),
                 "delta_on_minus_off": {"mean": round(dmean, 4), "ci95": [round(lo, 4), round(hi, 4)]}}
        if binary:
            a = sum(1 for x, y in zip(on, off) if x > 0.5 and y <= 0.5)   # on wins
            b = sum(1 for x, y in zip(on, off) if x <= 0.5 and y > 0.5)   # off wins
            p = mcnemar_exact_p(a, b)
            entry["mcnemar"] = {"on_win": a, "off_win": b, "p_raw": round(p, 6)}
            mcnemar_named.append((str(ck), p))
        results[str(ck)] = entry
    for name, padj in holm(mcnemar_named).items():
        results[name]["mcnemar"]["p_holm"] = round(padj, 6)

    # Fail-closed toggle-live guard (per REV_2026-06-24_05 code MAJOR): if gist-on and gist-off produce
    # bit-identical PREDICTIONS on every paired trial, the toggle is a no-op and ANY score-based verdict is
    # an artifact (this is exactly how the archived INVALID run reached "GIST_DEAD" with all-zero deltas).
    total_pred_diff = sum(e.get("pred_diff_n", 0) for e in results.values())
    total_paired = sum(e["n"] for e in results.values())
    toggle_live = total_pred_diff > 0
    # Per-cell 100%-identity cells flagged for human attention (a legitimately gist-insensitive cell can be
    # 100% identical; the family-level zero-difference case below is the hard fail).
    all_identical_cells = [k for k, e in results.items() if e.get("pred_diff_n", 0) == 0]

    # pre-registered decision (uses the bootstrap CI on Δ; Holm McNemar reported alongside for binary)
    matters = [k for k, e in results.items() if e["delta_on_minus_off"]["ci95"][0] > DELTA]
    all_equiv = all(-DELTA <= e["delta_on_minus_off"]["ci95"][0] and e["delta_on_minus_off"]["ci95"][1] <= DELTA
                    for e in results.values()) if results else False
    if results and not toggle_live:
        # No prediction differs anywhere → the toggle is dead in code, not the gist in effect. Hard fail.
        verdict = ("INVALID_NOOP_TOGGLE (gist-on == gist-off predictions on ALL paired trials; the toggle is "
                   "a no-op — verdict is an artifact, DO NOT lift O10(c))")
    elif incomplete:
        # An incomplete primary family cannot lift the O10(c) flag — fail closed on the verdict.
        verdict = "INCOMPLETE_FAMILY (missing on/off arm in a cell; cannot lift O10(c) flag)"
    elif matters:
        verdict = "GIST_MATTERS"
    elif all_equiv:
        verdict = "GIST_DEAD_FOR_CONTROL (lift O10(c) provisional flag)"
    else:
        verdict = "INCONCLUSIVE"

    out = {"_meta": {"delta": DELTA, "rule": "matters iff any cell CI-lower>+0.05; dead iff every cell CI in [-.05,.05]; else inconclusive",
                     "fail_closed_rule": "INVALID_NOOP_TOGGLE iff gist-on==gist-off predictions on all paired trials (toggle-live guard, REV_2026-06-24_05)",
                     "toggle_live": toggle_live, "total_paired": total_paired, "total_pred_diff": total_pred_diff,
                     "cells_100pct_identical": all_identical_cells,
                     "lveval_note": "LV-Eval cells are paired-example uncertainty only (single fixed pass; no seed variance)",
                     "incomplete_cells": incomplete,
                     "source_artifacts": [os.path.basename(p) for p in args.artifacts]},
           "verdict": verdict, "cells_where_gist_matters": matters, "per_cell": results}
    op = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    json.dump(out, open(op, "w"), indent=2)
    print(f"TOGGLE-LIVE: {toggle_live}  (pred-diffs {total_pred_diff}/{total_paired} paired trials"
          + (f"; 100%-identical cells: {len(all_identical_cells)}" if all_identical_cells else "") + ")")
    print(f"VERDICT: {verdict}")
    for k, e in sorted(results.items()):
        mc = e.get("mcnemar", {})
        print(f"  {e['task']:<10} ctx={e['ctx']:<6} bg={e['background']:<8} {e['metric']:<11} "
              f"on={e['mean_on']:.3f} off={e['mean_off']:.3f} Δ={e['delta_on_minus_off']['mean']:+.3f} "
              f"CI{e['delta_on_minus_off']['ci95']} n={e['n']}"
              + (f" McNemar {mc.get('on_win')}-{mc.get('off_win')} p_holm={mc.get('p_holm')}" if mc else ""))
    print(f"Saved {op}")

if __name__ == "__main__":
    main()
