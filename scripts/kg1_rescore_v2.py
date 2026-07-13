#!/usr/bin/env python
"""kg1_rescore_v2 — merge the corrected slidevqa results into the run, re-apply gates + verdict.

The original run's slidevqa oracle was buggy (multi-deck packing; see kg1_frozen_meta post_run_correction).
This merges: original rows for {longdocurl,cars196,inat2021,infoseek} (VALID as-run) + the corrected slidevqa
rows, then re-scores with the SAME eligibility/verdict functions. The 8K references are reader-computed and
REUSED from the original verdict JSON (slidevqa's 8K ref = full-context on K8, unaffected by the gold bug).
"""
import json
import os
import sys
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K

ORIG = "research/kg1_screen_results.jsonl"
FIXED_SLIDE = "research/kg1_slidevqa_fixed.jsonl"
ORIG_VERDICT = "research/kg1_screen_verdict.json"
OUT_RESULTS = "research/kg1_screen_results_v2.jsonl"
OUT_VERDICT = "research/kg1_screen_verdict_v2.json"


def main():
    orig = [json.loads(l) for l in open(ORIG)]
    fixed = [json.loads(l) for l in open(FIXED_SLIDE)]
    merged = [r for r in orig if r["dataset"] != "slidevqa"] + fixed
    with open(OUT_RESULTS, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")
    # reuse reader-computed 8K refs from the original verdict
    ref8k = json.load(open(ORIG_VERDICT))["ref8k"]

    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    recalls = collections.defaultdict(list)
    datasets = {}
    for r in merged:
        c = f"{r['dataset']}_{r['length_bucket']}"
        datasets[c] = r["dataset"]
        for arm in ("full", "oracle", "retrieval", "trunc_rand", "trunc_det"):
            cells[c][arm].append(r["arms"][arm])
        recalls[c].append(r.get("gold_recall", 0.0))
    elig = {c: K.eligibility(dict(arms), recalls[c], ref8k.get(datasets[c])) for c, arms in cells.items()}
    pin = json.load(open(K.PIN_FILE))
    v = K.verdict(elig, pin["manifest"]["primaries"])
    summary = {"verdict": v, "eligibility_by_cell": elig, "ref8k": ref8k, "note": "v2: slidevqa gold-corrected"}
    with open(OUT_VERDICT, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== VERDICT v2:", v["verdict"], "| clearing:", v["clearing_primary_cells"])
    print(f"{'cell':18s} {'full':>5s} {'oracle':>6s} {'8k':>5s} {'panel':>6s} {'recall':>6s}  a b c ALL  o-p_LB95")
    for c in sorted(elig):
        e = elig[c]
        full = sum(cells[c]["full"]) / len(cells[c]["full"])
        s8 = "None" if e["score8k"] is None else f"{e['score8k']:.2f}"
        print(f"{c:18s} {full:5.2f} {e['m_oracle']:6.2f} {s8:>5s} {e['m_best_panel']:6.2f} {e['m_recall']:6.2f}  "
              f"{int(e['gate_a_reader'])} {int(e['gate_b_headroom'])} {int(e['gate_c_oracle_gt_panel'])} "
              f"{int(e['all_gates'])}    {e['oracle_minus_panel']['lb95']:+.2f}")
    print(f"\n[written] {OUT_RESULTS}, {OUT_VERDICT}")


if __name__ == "__main__":
    main()
