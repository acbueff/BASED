#!/usr/bin/env python3
"""M1 fail-closed analyzer (DEC15 / REQ_2026-06-26_02, panel round-2 tightened).

Renders the PRE-REGISTERED verdict HASTE_CLEARS / MATCHES / INDETERMINATE for s_niah, binding the
numeric, paired, PER-SEED gate + the F26 mechanism check, and FAILING CLOSED on: missing trial-universe
coverage, a non-null / missing / empty compact arm, non-binary per-trial scores, missing M1 stamp, or a
vacuous recovery (no baseline failure to recover). McNemar is reported for sensitivity only (not gating).

HASTE_CLEARS iff ALL of:
  (a) RECOVERY (per-seed): every per-trial that scored 0 at depth=0.5 @32K in overlap0 is recovered
      (score==1) in the overlap arm, in EVERY seed it occurs in;
  (b) F26 MECHANISM (bound): for each recovered trial, the overlap prediction CONTAINS the full gold;
  (c) NO IN-WINDOW REGRESSION: no per-trial 1->0 flip on any non-straddling cell, pairing (seed,trial_index);
  (d) COMPACT NULL: the compact (n_sink=0) arm reproduces overlap0 per-trial EXACTLY @32K (score+pred+gold).
MATCHES: recovery in some-but-not-all seeds, with (b),(c),(d) intact. INDETERMINATE otherwise (incl. any
fail-closed condition).

Usage:
    python scripts/analyze_m1_overlap.py --overlap0 J0 --overlap J64 --compact JC [--overlap32 J32] \
        --expect-ctx 4096,8192,16384,32768 --expect-depths 0.1,0.3,0.5,0.7,0.9 \
        --expect-seeds 42,137,2024 --expect-n 4 --out paper_results_m1_overlap_ruler32k.json
"""
import argparse
import json
import os
import sys
from collections import Counter

CTX_32K = 32768
DELTA = 0.05


def _norm(s):
    return ("" if s is None else str(s)).replace(" ", "").strip()


def _load(path):
    d = json.load(open(path))
    meta = d.get("_meta", {})
    b = meta.get("budgets", {})
    ov = b.get("haste_selection_overlap")
    ps = b.get("haste_position_scheme")
    if meta.get("milestone") != "M1":
        sys.exit(f"FAIL (fail-closed): {path} _meta.milestone != 'M1' (got {meta.get('milestone')!r}) "
                 f"— every M1 arm must be stamped --milestone M1")
    if ov is None or ps is None:
        sys.exit(f"FAIL: {path} missing haste_selection_overlap / haste_position_scheme stamp")
    rows = {}
    for r in d.get("per_trial", []):
        if r.get("task") == "s_niah" and r.get("condition") == "haste":
            rows[(r["ctx_len"], r["depth"], r["seed"], r["trial_index"])] = r
    if not rows:
        sys.exit(f"FAIL: {path} has no s_niah/haste per_trial rows")
    # binary-score assert (fail-closed): the recovery/flip rule is defined for EM in {0,1} (methods-opus r2/r3).
    # NOTE for future maintainers: per-trial s_niah EM IS binary. The audit's "0.917/1.0/0.250/1.0/1.0" is the
    # per-DEPTH MEAN across the 12 trials of that cell, NOT a per-trial array. If a future metric is non-binary,
    # this loader hard-fails here and you MUST pre-declare a recovery rule before running (do not silently relax).
    bad = [(k, r["score"]) for k, r in rows.items() if r["score"] not in (0, 1, 0.0, 1.0)]
    if bad:
        sys.exit(f"FAIL: {path} has {len(bad)} non-binary s_niah per-trial scores (e.g. {bad[:3]}); "
                 f"the M1 recovery/flip rule requires binary EM — define a non-binary rule before running")
    return {"overlap": ov, "position_scheme": ps, "rows": rows, "path": path}


def _coverage_problems(arm, label, exp_ctx, exp_depths, exp_seeds, exp_n):
    """Fail-closed: every (ctx,depth,seed) cell in the expected universe must have exactly exp_n trials."""
    counts = Counter((k[0], k[1], k[2]) for k in arm["rows"])
    probs = []
    for c in exp_ctx:
        for dep in exp_depths:
            for s in exp_seeds:
                n = counts.get((c, dep, s), 0)
                if n != exp_n:
                    probs.append(f"{label}: cell (ctx={c},depth={dep},seed={s}) has {n} trials, expected {exp_n}")
    return probs


def _mcnemar(a, b, keys):
    b01 = sum(1 for k in keys if a["rows"][k]["score"] == 1 and b["rows"][k]["score"] == 0)
    b10 = sum(1 for k in keys if a["rows"][k]["score"] == 0 and b["rows"][k]["score"] == 1)
    return {"b01_lost": b01, "b10_gained": b10, "n_discordant": b01 + b10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap0", required=True)
    ap.add_argument("--overlap", required=True)
    ap.add_argument("--compact", required=True)
    ap.add_argument("--overlap32", default=None)
    ap.add_argument("--expect-ctx", default="4096,8192,16384,32768")
    ap.add_argument("--expect-depths", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--expect-seeds", default="42,137,2024")
    ap.add_argument("--expect-n", type=int, required=True, help="trials per (ctx,depth,seed) cell")
    ap.add_argument("--expect-overlap", type=int, default=64,
                    help="the pre-registered HEADLINE overlap N; the --overlap arm MUST carry exactly this "
                         "(methods r3: the sensitivity arm N=32 must never render the headline verdict).")
    ap.add_argument("--out", default="paper_results_m1_overlap_ruler32k.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out) and not args.force:
        sys.exit(f"output exists: {args.out} — pass --force")

    exp_ctx = [int(x) for x in args.expect_ctx.split(",")]
    exp_depths = [float(x) for x in args.expect_depths.split(",")]
    exp_seeds = [int(x) for x in args.expect_seeds.split(",")]

    base, ovl, comp = _load(args.overlap0), _load(args.overlap), _load(args.compact)
    problems = []
    if base["overlap"] != 0:
        problems.append(f"--overlap0 arm has overlap={base['overlap']}, expected 0")
    if ovl["overlap"] != args.expect_overlap:
        problems.append(f"--overlap (headline) arm has overlap={ovl['overlap']}, expected the pre-registered "
                        f"headline N={args.expect_overlap} (a non-headline overlap may not render the verdict)")
    if comp["overlap"] != 0:
        problems.append(f"--compact arm has overlap={comp['overlap']}, expected 0 (the null arm must be "
                        f"overlap=0 + position_scheme=compact, not an overlap arm in disguise)")
    if comp["position_scheme"] != "compact":
        problems.append(f"--compact arm position_scheme={comp['position_scheme']!r}, expected 'compact'")

    # (BLOCKER-1) coverage: overlap0 + overlap64 must contain the EXACT expected trial universe.
    problems += _coverage_problems(base, "overlap0", exp_ctx, exp_depths, exp_seeds, args.expect_n)
    problems += _coverage_problems(ovl, "overlap64", exp_ctx, exp_depths, exp_seeds, args.expect_n)
    if set(base["rows"]) != set(ovl["rows"]):
        problems.append(f"overlap0/overlap64 trial-key sets differ ({len(base['rows'])} vs {len(ovl['rows'])}) "
                        f"— per-trial alignment broken")

    common = set(base["rows"]) & set(ovl["rows"])
    d05_32k = sorted(k for k in common if k[0] == CTX_32K and k[1] == 0.5)
    nonstraddle = sorted(k for k in common if not (k[0] == CTX_32K and k[1] == 0.5))

    # (a)+(b) recovery (per-seed) + F26 mechanism
    failing = [k for k in d05_32k if base["rows"][k]["score"] == 0]
    seeds_with_fail = sorted({k[2] for k in failing})
    recovered = [k for k in failing if ovl["rows"][k]["score"] == 1]
    seeds_recovered = sorted({k[2] for k in recovered})
    all_seeds_recovered = (len(failing) > 0 and set(seeds_recovered) == set(seeds_with_fail)
                           and len(recovered) == len(failing))
    mech_failures = [list(k) for k in recovered if _norm(
        ovl["rows"][k].get("gold")[0] if isinstance(ovl["rows"][k].get("gold"), list)
        else ovl["rows"][k].get("gold")) not in _norm(ovl["rows"][k].get("prediction"))]
    mech_ok = len(mech_failures) == 0

    # (c) no in-window regression (per-trial 1->0 flip)
    regressions = [k for k in nonstraddle if base["rows"][k]["score"] == 1 and ovl["rows"][k]["score"] == 0]

    # (d) compact null — fail-closed: 32K key sets must match exactly, compare score+pred+gold per-trial.
    base_32k = sorted(k for k in base["rows"] if k[0] == CTX_32K)
    comp_32k = sorted(k for k in comp["rows"] if k[0] == CTX_32K)
    compact_problems = []
    if not comp_32k:
        compact_problems.append("compact arm has ZERO 32K rows (cannot establish the null)")
    if set(base_32k) != set(comp_32k):
        compact_problems.append(f"compact 32K key set != overlap0 32K key set ({len(comp_32k)} vs {len(base_32k)})")
    comp_mismatch = [list(k) for k in (set(base_32k) & set(comp_32k))
                     if (comp["rows"][k]["score"] != base["rows"][k]["score"]
                         or _norm(comp["rows"][k].get("prediction")) != _norm(base["rows"][k].get("prediction"))
                         or _norm(str(comp["rows"][k].get("gold"))) != _norm(str(base["rows"][k].get("gold"))))]
    compact_is_null = (not compact_problems) and (len(comp_mismatch) == 0)

    # vacuous-recovery fail-closed (methods-opus r2/r3): the predicted failure must reproduce in overlap0.
    # Ordering matters: the coverage check above already appended a problem if the depth=0.5@32K cell is
    # MISSING, so a missing cell -> `problems` non-empty -> this branch is skipped (verdict INDETERMINATE via
    # coverage, labeled COVERAGE not VACUOUS). VACUOUS fires only when the cell is PRESENT at full count but
    # genuinely all-pass (no failing trial to recover).
    if not failing and not problems:
        problems.append("VACUOUS: overlap0 produced ZERO depth=0.5@32K failures — the M1 mechanism claim is "
                        "not falsifiable in this run (the audit's predicted failure did not reproduce)")

    # verdict
    if problems or compact_problems:
        verdict = "INDETERMINATE"
    elif all_seeds_recovered and mech_ok and not regressions and compact_is_null:
        verdict = "HASTE_CLEARS"
    elif recovered and mech_ok and not regressions and compact_is_null:
        verdict = "MATCHES"
    else:
        verdict = "INDETERMINATE"

    def _mean(arm, ks):
        return round(sum(arm["rows"][k]["score"] for k in ks) / len(ks), 4) if ks else None

    def _sha(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    def _gold(rec):
        g = rec.get("gold")
        return g[0] if isinstance(g, list) else g

    # Overall 32K mean per arm (not just depth-0.5) so the headline numbers reproduce from this artifact
    # alone (code-review r1 MINOR). And the recovered (gold, overlap0_pred, overlap64_pred) triples so the
    # F26 mechanism proof is in the committed artifact, not request prose (code-review r1 MINOR).
    base_all32 = sorted(k for k in base["rows"] if k[0] == CTX_32K)
    recovered_triples = [{"key": list(k), "gold": _gold(ovl["rows"][k]),
                          "overlap0_pred": (base["rows"][k].get("prediction") or "")[:48],
                          "overlap_pred": (ovl["rows"][k].get("prediction") or "")[:48]} for k in recovered]

    inputs = {"overlap0": base["path"], "overlap": ovl["path"], "compact": comp["path"]}
    input_sha = {"overlap0": _sha(base["path"]), "overlap": _sha(ovl["path"]), "compact": _sha(comp["path"])}
    if args.overlap32:
        inputs["overlap32"] = args.overlap32
        input_sha["overlap32"] = _sha(args.overlap32)

    report = {
        "verdict": verdict, "delta": DELTA,
        "delta_is": "PRE-REGISTERED gate threshold (non-inferiority/recovery), NOT the observed effect size",
        "coverage": {"expect_ctx": exp_ctx, "expect_depths": exp_depths, "expect_seeds": exp_seeds,
                     "expect_n": args.expect_n, "overlap0_n": len(base["rows"]), "overlap_n": len(ovl["rows"]),
                     "aligned": set(base["rows"]) == set(ovl["rows"])},
        "arms": {"overlap0": base["overlap"], "overlap": ovl["overlap"], "expect_overlap": args.expect_overlap,
                 "compact_overlap": comp["overlap"], "compact_position_scheme": comp["position_scheme"],
                 "mean_32k_overall": {"overlap0": _mean(base, base_all32), "overlap": _mean(ovl, base_all32),
                                      "compact": _mean(comp, comp_32k)}},
        "depth05_32k": {"n_failing_baseline": len(failing), "seeds_with_failure": seeds_with_fail,
                        "n_recovered": len(recovered), "seeds_recovered": seeds_recovered,
                        "all_seeds_recovered": all_seeds_recovered,
                        "not_recovered": [list(k) for k in failing if k not in recovered],
                        "mean_overlap0": _mean(base, d05_32k), "mean_overlap": _mean(ovl, d05_32k),
                        "recovered_triples": recovered_triples},
        "f26_mechanism": {"bound_to_verdict": True, "all_recovered_preds_contain_gold": mech_ok,
                          "mechanism_failures": mech_failures,
                          "note": "recovered_triples (depth05_32k) carry the (gold, overlap0_pred, overlap_pred) proof"},
        "in_window_regression": {"n_cells": len(nonstraddle), "n_regressions": len(regressions),
                                 "regression_keys": [list(k) for k in regressions[:20]],
                                 "note": "EM-only per-trial 1->0 flip count; sub-EM degradations NOT counted "
                                         "(conservative pre-registered rule, methods-opus r2)"},
        "compact_null": {"n_cells_32k": len(comp_32k), "is_null": compact_is_null,
                         "problems": compact_problems, "mismatch_keys": comp_mismatch[:20]},
        "mcnemar_sensitivity": {"depth05_32k": _mcnemar(base, ovl, d05_32k),
                                "in_window": _mcnemar(base, ovl, nonstraddle),
                                "note": "in_window b10_gained gains / b01_lost losses (net = gained - lost)"},
        "problems": problems,
        "_meta": {"analyzer": "scripts/analyze_m1_overlap.py", "rule": "REQ_2026-06-26_02 r2 (fail-closed)",
                  "inputs": inputs, "input_sha256": input_sha,
                  "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown"},
    }
    if args.overlap32:
        o32 = _load(args.overlap32)
        o32_32k = sorted(k for k in o32["rows"] if k[0] == CTX_32K)
        report["sensitivity_N32"] = {"overlap": o32["overlap"], "input": args.overlap32,
                                     "mean_32k_overall": _mean(o32, o32_32k),
                                     "n_recovered": sum(1 for k in failing if k in o32["rows"]
                                                        and o32["rows"][k]["score"] == 1),
                                     "in_window_regressions": sum(1 for k in nonstraddle if k in o32["rows"]
                                                                  and base["rows"][k]["score"] == 1
                                                                  and o32["rows"][k]["score"] == 0)}

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"VERDICT: {verdict}")
    print(f"  coverage: overlap0 n={len(base['rows'])} overlap n={len(ovl['rows'])} aligned={set(base['rows'])==set(ovl['rows'])}")
    print(f"  depth0.5@32K: {len(failing)} failing -> {len(recovered)} recovered "
          f"(seeds {seeds_recovered}/{seeds_with_fail}); mech_ok={mech_ok}")
    print(f"  in-window regressions: {len(regressions)}/{len(nonstraddle)}; compact null: {compact_is_null}")
    if problems or compact_problems:
        print("  PROBLEMS:", (problems + compact_problems)[:6])
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
