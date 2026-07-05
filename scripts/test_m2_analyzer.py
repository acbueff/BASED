#!/usr/bin/env python3
"""CPU self-test for scripts/analyze_m2_block.py — verifies the fail-closed, KILL-precedence-first M2 verdict
logic over SYNTHETIC arm fixtures (the real 4 input JSONs do not exist yet; the eval is mid-run).

Covers EACH verdict bucket:
  [1] CLEARS         — full d0.5@32K recovery in every seed, full-digit preds, CI-lower≥0.50, zero flips,
                       compact==overlap0, NIAH non-inferior, own-boundary INSTRUMENTED + clean.
  [2] KILL (flip)    — a NEW in-window 1->0 flip where BOTH overlap0 AND m1_overlap64 were correct.
  [3] KILL (bisect)  — an own-64-block-boundary bisection (instrumented; needle straddles a 64-boundary,
                       not fully retained).
  [4] MATCHES        — recovery in 2/3 seeds (some-but-not-all), (b/d/e/f) intact, CI-lower>0 but <0.50.
  [5] INDET (cover)  — coverage gap (a cell dropped from overlap0).
  [6] INDET (stamp)  — block arm missing _meta.milestone=='M2'.
  [7] INDET (compact)— compact-null mismatch (compact differs from overlap0 @32K).
  [8] INDET (uninstr)— own-boundary check UNINSTRUMENTED (no span/retained fields) -> fail-closed cap.
  [9] INDET (nonbin) — non-binary EM -> hard SystemExit (fail-closed at load).
 [10] KILL (NIAH reg)— a non-d0.5 cell regresses past δ_ret (block much worse than overlap0).

Run:  /home/andbu/miniconda3/envs/ml/bin/python scripts/test_m2_analyzer.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_m2_block as A  # noqa: E402

# Minimal expected universe (kept small so synthetic fixtures stay readable): two contexts, three depths,
# three seeds, n=2 trials/cell. The straddling boundary cell is (32768, 0.5); (32768, 0.5) is the recovery
# cell. depths 0.1/0.9 are in-window NIAH cells; ctx 4096 is a small in-window context.
CTX = [4096, 32768]
DEPTHS = [0.1, 0.5, 0.9]
SEEDS = [42, 137, 2024]
N = 2
BLK = 64


def _row(ctx, depth, seed, ti, score, pred, gold="78227", extra=None):
    r = {"task": "s_niah", "condition": "haste", "ctx_len": ctx, "depth": depth, "seed": seed,
         "trial_index": ti, "score": score, "prediction": pred, "gold": [gold], "metric": "exact_match",
         "task_params": {"city": "X", "number": gold},
         "corpus": {"dataset_id": "pg19", "split": "test", "background": "pg19", "doc_id": 1,
                    "selection_key": {"doc_idx": 1, "doc_start": 0, "insert_pos": 100}}}
    if extra:
        r.update(extra)
    return r


def build_universe(spec, span_instrument=False):
    """spec: dict (ctx,depth,seed,ti) -> (score, pred[, gold[, extra]]).  Defaults: score=1, full-gold pred."""
    rows = []
    for ctx in CTX:
        for dep in DEPTHS:
            for seed in SEEDS:
                for ti in range(N):
                    k = (ctx, dep, seed, ti)
                    val = spec.get(k, (1, "78227 is the number"))
                    score, pred = val[0], val[1]
                    gold = val[2] if len(val) > 2 else "78227"
                    extra = val[3] if len(val) > 3 else None
                    if span_instrument and extra is None:
                        # a non-straddling, fully-retained needle so the boundary check is clean
                        extra = {"needle_span": [128, 142], "retained_positions": list(range(128, 142))}
                    rows.append(_row(ctx, dep, seed, ti, score, pred, gold, extra))
    return rows


def write_arm(tmp, name, rows, *, block_size=None, overlap=0, scheme="inherited_rope", milestone="M2"):
    p = os.path.join(tmp, name)
    budgets = {"haste_block_size": block_size, "haste_selection_overlap": overlap,
               "haste_position_scheme": scheme}
    with open(p, "w") as f:
        json.dump({"per_trial": rows, "_meta": {"milestone": milestone, "budgets": budgets}}, f)
    return p


def verdict(tmp, block_rows, base_rows, ref_rows, comp_rows, *, block_kw=None, base_kw=None,
            ref_kw=None, comp_kw=None):
    block_kw = {"block_size": BLK, **(block_kw or {})}
    base_kw = {"block_size": None, "overlap": 0, **(base_kw or {})}
    ref_kw = {"block_size": None, "overlap": 64, **(ref_kw or {})}
    comp_kw = {"block_size": None, "overlap": 0, "scheme": "compact", **(comp_kw or {})}
    pb = write_arm(tmp, "block.json", block_rows, **block_kw)
    p0 = write_arm(tmp, "overlap0.json", base_rows, **base_kw)
    pr = write_arm(tmp, "m1_overlap64.json", ref_rows, **ref_kw)
    pc = write_arm(tmp, "compact.json", comp_rows, **comp_kw)
    rep = A.run_verdict(block=pb, overlap0=p0, m1_overlap64=pr, compact=pc,
                        exp_ctx=CTX, exp_depths=DEPTHS, exp_seeds=SEEDS, exp_n=N,
                        exp_block_size=BLK, boot_seed=123, boot_b=4000)
    return rep


def main():
    tmp = tempfile.mkdtemp()
    ok = True

    # The d0.5@32K cell: in overlap0 the needle is bisected at the 64-boundary -> EM 0 (M1/F29 failure), and
    # the truncated prediction drops the leading digit ("8227..."). The block arm recovers it (full gold).
    # 6 failing trials (3 seeds x 2 ti) in overlap0.
    def overlap0_base():
        spec = {}
        for seed in SEEDS:
            for ti in range(N):
                spec[(32768, 0.5, seed, ti)] = (0, "8227 is the number")  # bisected, truncated digit
        return build_universe(spec)

    def block_full_recovery(span_instrument=True):
        spec = {}
        for seed in SEEDS:
            for ti in range(N):
                spec[(32768, 0.5, seed, ti)] = (1, "78227 is the number")  # recovered, full digits
        return build_universe(spec, span_instrument=span_instrument)

    # m1_overlap64 reference: recovers d0.5@32K (1.0), everything else correct.
    def ref_full():
        spec = {}
        for seed in SEEDS:
            for ti in range(N):
                spec[(32768, 0.5, seed, ti)] = (1, "78227 is the number")
        return build_universe(spec)

    # ── [1] CLEARS ───────────────────────────────────────────────────────────────────────────────────────
    base = overlap0_base()
    blk = block_full_recovery(span_instrument=True)
    ref = ref_full()
    comp = overlap0_base()  # compact == overlap0 per-trial-exact
    rep = verdict(tmp, blk, base, ref, comp)
    got = rep["verdict"]
    ok &= (got == "CLEARS")
    print(f"[1] CLEARS (full recovery, CI-lower={rep['depth05_32k']['ci_lower_block_minus_overlap0']}, "
          f"flips={rep['in_window_flips']['n_flips']}, compact_null={rep['compact_null']['is_null']}, "
          f"own-instr={rep['own_block_boundary']['instrumented']}) -> {got}  "
          f"{'OK' if got == 'CLEARS' else 'FAIL ' + str(rep['problems'] + rep['kill_reasons'])}")

    # ── [2] KILL (new in-window flip where BOTH overlap0 AND m1_overlap64 were correct) ──────────────────
    blk2 = block_full_recovery(span_instrument=True)
    # flip an in-window NIAH cell (4096, 0.1, 42, 0): overlap0=1, m1_overlap64=1, block=0  -> NEW flip
    for i, r in enumerate(blk2):
        if (r["ctx_len"], r["depth"], r["seed"], r["trial_index"]) == (4096, 0.1, 42, 0):
            r["score"] = 0
    rep = verdict(tmp, blk2, base, ref, comp)
    got = rep["verdict"]
    ok &= (got == "KILL")
    print(f"[2] KILL (new in-window flip, both-correct={rep['in_window_flips']['new_flips_both_correct']}) "
          f"-> {got}  {'OK' if got == 'KILL' else 'FAIL ' + str(rep)}")

    # ── [3] KILL (own-64-block-boundary bisection) ──────────────────────────────────────────────────────
    blk3 = block_full_recovery(span_instrument=True)
    # give one trial a needle that straddles a 64-boundary AND is not fully retained by block
    for r in blk3:
        if (r["ctx_len"], r["depth"], r["seed"], r["trial_index"]) == (4096, 0.9, 137, 1):
            r["needle_span"] = [60, 70]                       # crosses the 64 boundary
            r["retained_positions"] = [60, 61, 62, 63]        # positions 64..69 dropped -> bisected
    rep = verdict(tmp, blk3, base, ref, comp)
    got = rep["verdict"]
    ok &= (got == "KILL" and rep["own_block_boundary"]["n_casualties"] >= 1)
    print(f"[3] KILL (own-boundary bisection, casualties={rep['own_block_boundary']['n_casualties']}) "
          f"-> {got}  {'OK' if got == 'KILL' else 'FAIL ' + str(rep['kill_reasons'])}")

    # ── [4] MATCHES (recovery in 2/3 seeds; (b/d/e/f) intact; CI-lower>0 but <0.50) ──────────────────────
    blk4 = block_full_recovery(span_instrument=True)
    # leave seed 2024's d0.5@32K trials UNrecovered (block stays 0) -> recovery only in seeds 42,137
    for r in blk4:
        if r["ctx_len"] == 32768 and r["depth"] == 0.5 and r["seed"] == 2024:
            r["score"] = 0
            r["prediction"] = "8227 is the number"
    rep = verdict(tmp, blk4, base, ref, comp)
    got = rep["verdict"]
    ci = rep["depth05_32k"]["ci_lower_block_minus_overlap0"]
    ok &= (got == "MATCHES")
    print(f"[4] MATCHES (seeds recovered={rep['depth05_32k']['seeds_recovered']}/"
          f"{rep['depth05_32k']['seeds_with_failure']}, CI-lower={ci}) -> {got}  "
          f"{'OK' if got == 'MATCHES' else 'FAIL ' + str(rep['problems'] + rep['kill_reasons'])}")

    # ── [5] INDETERMINATE (coverage gap: drop a cell from overlap0) ─────────────────────────────────────
    base_short = [r for r in overlap0_base()
                  if not (r["ctx_len"] == 4096 and r["depth"] == 0.1 and r["seed"] == 42 and r["trial_index"] == 0)]
    rep = verdict(tmp, block_full_recovery(True), base_short, ref, comp)
    got = rep["verdict"]
    ok &= (got == "INDETERMINATE")
    print(f"[5] INDET (coverage gap) -> {got}  {'OK' if got == 'INDETERMINATE' else 'FAIL'}  "
          f"({[p for p in rep['problems'] if 'has' in p][:1]})")

    # ── [6] INDETERMINATE (block arm missing _meta.milestone=='M2') ─────────────────────────────────────
    rep = verdict(tmp, block_full_recovery(True), base, ref, comp,
                  block_kw={"milestone": None})
    got = rep["verdict"]
    ok &= (got == "INDETERMINATE" and any("milestone" in p for p in rep["problems"]))
    print(f"[6] INDET (missing M2 stamp) -> {got}  "
          f"{'OK' if got == 'INDETERMINATE' else 'FAIL'}")

    # ── [7] INDETERMINATE (compact-null mismatch: compact differs from overlap0 @32K) ───────────────────
    comp_bad = overlap0_base()
    for r in comp_bad:  # compact 'recovers' the d0.5@32K cell -> NOT a null
        if r["ctx_len"] == 32768 and r["depth"] == 0.5:
            r["score"] = 1
            r["prediction"] = "78227 is the number"
    rep = verdict(tmp, block_full_recovery(True), base, ref, comp_bad)
    got = rep["verdict"]
    ok &= (got == "INDETERMINATE" and not rep["compact_null"]["is_null"])
    print(f"[7] INDET (compact-null mismatch, is_null={rep['compact_null']['is_null']}) -> {got}  "
          f"{'OK' if got == 'INDETERMINATE' else 'FAIL'}")

    # ── [8] INDETERMINATE (own-boundary UNINSTRUMENTED -> fail-closed cap) ───────────────────────────────
    blk_noinstr = block_full_recovery(span_instrument=False)  # no needle_span / retained_positions fields
    rep = verdict(tmp, blk_noinstr, base, ref, comp)
    got = rep["verdict"]
    ok &= (got == "INDETERMINATE" and not rep["own_block_boundary"]["instrumented"]
           and any("UNINSTRUMENTED" in p for p in rep["problems"]))
    print(f"[8] INDET (own-boundary UNINSTRUMENTED) -> {got}  "
          f"{'OK' if got == 'INDETERMINATE' else 'FAIL'}")

    # ── [9] hard fail-closed (SystemExit) on non-binary EM ──────────────────────────────────────────────
    blk_nb = block_full_recovery(span_instrument=True)
    blk_nb[0]["score"] = 0.5  # non-binary
    raised = False
    try:
        verdict(tmp, blk_nb, base, ref, comp)
    except SystemExit as e:
        raised = ("non-binary" in str(e))
    ok &= raised
    print(f"[9] non-binary EM -> SystemExit={raised}  {'OK' if raised else 'FAIL'}")

    # ── [10] KILL (NIAH non-d0.5 cell regresses past δ_ret) ─────────────────────────────────────────────
    blk10 = block_full_recovery(span_instrument=True)
    # tank an entire in-window cell (ctx 4096, depth 0.9) in block where overlap0 was perfect -> CI-lower<−0.05
    for r in blk10:
        if r["ctx_len"] == 4096 and r["depth"] == 0.9:
            r["score"] = 0
    rep = verdict(tmp, blk10, base, ref, comp)
    got = rep["verdict"]
    ok &= (got == "KILL" and len(rep["niah_noninferiority"]["regressions"]) >= 1)
    print(f"[10] KILL (NIAH regression, n_reg={len(rep['niah_noninferiority']['regressions'])}) -> {got}  "
          f"{'OK' if got == 'KILL' else 'FAIL ' + str(rep['kill_reasons'])}")

    print("\nM2 ANALYZER FAIL-CLOSED TESTS:", "ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
