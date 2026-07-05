#!/usr/bin/env python3
"""M2 fail-closed analyzer (DEC15 / REQ_2026-06-26_04 §"s_niah verdict (BINDING)", R5/R4-A).

Renders the PRE-REGISTERED TOTAL, mutually-exclusive, KILL-precedence-first verdict for the M2 contiguous
64-token block-selection diagnostic on s_niah, over four per-trial-aligned comparator arms:

    block        --block-size 64       (M2 headline)
    overlap0     --selection-overlap 0 (PRIMARY recovery baseline; F29 pre-fix flat top-k; all recovery vs THIS)
    m1_overlap64 --selection-overlap 64 (REFERENCE / non-inferiority comparator — REPORTED, NOT gating)
    compact      --position-scheme compact (documented null; must reproduce overlap0 per-trial-exact @32K)

The verdict is one of KILL / CLEARS / MATCHES / INDETERMINATE. The analyzer FAILS CLOSED to INDETERMINATE on:
any arm missing/unreadable; incomplete per-trial coverage; a missing _meta.milestone=='M2' or
_meta.budgets.haste_block_size stamp on the block arm; non-binary EM; an empty/misaligned d0.5@32K paired
array; a non-null compact arm; OR an UNINSTRUMENTED own-64-block-boundary-bisection check (the block arm's
s_niah per_trial does NOT currently expose a needle span / retained-position set — see NEEDLE_SPAN_FIELDS;
if absent the KILL-leg cannot be evaluated and the analyzer caps the verdict at INDETERMINATE rather than
silently passing). It NEVER false-passes.

δ definitions (PRE-REGISTERED gate thresholds, NOT observed effects):
  δ_recover_d05 = +0.50 absolute on the depth-0.5@32K n=12 PAIRED array (block − overlap0); bar = paired
                  bootstrap (B=20000, fixed seed) CI-lower ≥ 0.50.
  δ_ret         = 0.05 (NIAH single-key + in-window non-inferiority): per-cell CI-lower(block − overlap0) ≥ −0.05.
  McNemar       = REPORTED for sensitivity only (exact b01/b10 + p), NOT gating.
  Saturation    = a cell is "saturated" iff mean ≥ 0.99 AND SD == 0 on the OVERLAP0 reference arm only;
                  saturated cells are excluded from positive-evidence counts (frozen, applied identically
                  to positive-evidence AND no-regression denominators).

Verdict (KILL-precedence FIRST):
  (0) KILL          if ANY: NIAH (non-d0.5 cells) regress past δ_ret (per-cell CI-lower(block−overlap0) < −0.05);
                    OR ≥1 NEW in-window 1→0 flip on a cell where BOTH overlap0 AND m1_overlap64 were correct;
                    OR an own-64-block-boundary bisection (when instrumented); OR d0.5@32K CI-lower(block−overlap0) < 0.
  (1) CLEARS        if ALL: (a) per-seed structural recovery (every overlap0-EM==0 d0.5@32K trial is block-EM==1
                    in EVERY seed); (b) F26 (each recovered prediction carries the full gold digits);
                    (c) d0.5@32K CI-lower(block−overlap0) ≥ 0.50; (d) zero in-window 1→0 flips on non-straddling
                    cells AND no own-block-boundary bisection; (e) compact-null verified; (f) NIAH non-inferior.
  (2) MATCHES       if recovery holds in SOME-but-not-all seeds (or d0.5 CI-lower > 0 but < 0.50) with
                    (b),(d-no-NEW-flip),(e),(f) intact.
  (3) INDETERMINATE otherwise (incl. any fail-closed condition).

ALSO REPORTED (never gating): m1_overlap64 non-inferiority (block−m1_overlap64 32K CI-lower); 32K-overall
means per arm; per-cell tables; exact McNemar.

Usage:
    python scripts/analyze_m2_block.py \
        --block J_block --overlap0 J_overlap0 --m1-overlap64 J_overlap64 --compact J_compact \
        --expect-ctx 4096,8192,16384,32768 --expect-depths 0.1,0.3,0.5,0.7,0.9 \
        --expect-seeds 42,137,2024 --expect-n 4 --boot-seed 12345 \
        --out paper_results_m2_block_verdict.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter

import numpy as np

CTX_32K = 32768
D05 = 0.5
DELTA_RET = 0.05            # δ_ret: per-cell non-inferiority bar (CI-lower ≥ −δ_ret)
DELTA_RECOVER_D05 = 0.50    # δ_recover_d05: d0.5@32K CI-lower ≥ this to CLEAR
BLOCK_SIZE_DEFAULT = 64
BOOT_B = 20000

# Per_trial fields (s_niah) that, if present on the block arm, let the analyzer compute the own-64-block-
# boundary bisection (a needle whose gold span crosses a multiple-of-64 ABSOLUTE-position boundary and is
# not fully retained by the block arm). As of REQ_2026-06-26_04, the s_niah per_trial record (eval_ruler_
# official.py:make_records) exposes NONE of these — only corpus.selection_key={doc_idx,doc_start,insert_pos}.
# A span needs (start,end) in the FINAL post-truncation frame AND the retained position set; insert_pos alone
# is insufficient (needle length is not logged). If the eval is extended, add the real field names here and
# implement _own_boundary_bisection() against them. Until then the KILL-leg is UNINSTRUMENTED -> verdict capped.
NEEDLE_SPAN_FIELDS = ("needle_span", "needle_spans", "gold_span", "target_span")
RETAINED_POS_FIELDS = ("retained_positions", "selected_positions", "kept_positions")


def _norm(s):
    return ("" if s is None else str(s)).replace(" ", "").strip()


def _gold(rec):
    g = rec.get("gold")
    return g[0] if isinstance(g, list) and g else g


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load(path, label):
    """Load one arm. HARD-FAILS (SystemExit) on unreadable file, no rows, or non-binary EM.

    Returns {label, block_size, overlap, position_scheme, milestone, rows{key->rec}, path, _selection_fields}.
    """
    if not os.path.exists(path):
        sys.exit(f"FAIL (fail-closed): arm '{label}' file does not exist: {path}")
    try:
        with open(path) as fh:
            d = json.load(fh)
    except Exception as e:  # noqa: BLE001  -- any unreadable/invalid JSON is a fail-closed condition
        sys.exit(f"FAIL (fail-closed): arm '{label}' unreadable JSON ({path}): {e}")
    meta = d.get("_meta", {})
    budgets = meta.get("budgets", {})
    rows = {}
    selection_fields = set()
    for r in d.get("per_trial", []):
        if r.get("task") == "s_niah" and r.get("condition") == "haste":
            # _meta-independent key: (ctx_len, depth, seed, trial_index). EM field is `score` (binary).
            rows[(r["ctx_len"], r["depth"], r["seed"], r["trial_index"])] = r
            selection_fields |= set(r.keys())
            sk = r.get("corpus", {}).get("selection_key")
            if isinstance(sk, dict):
                selection_fields |= {f"selection_key.{k}" for k in sk}
    if not rows:
        sys.exit(f"FAIL (fail-closed): arm '{label}' ({path}) has no s_niah/haste per_trial rows")
    # binary-EM assert (fail-closed): the recovery/flip rule is defined for EM in {0,1} (mirrors M1 r2/r3).
    bad = [(k, r.get("score")) for k, r in rows.items() if r.get("score") not in (0, 1, 0.0, 1.0)]
    if bad:
        sys.exit(f"FAIL (fail-closed): arm '{label}' ({path}) has {len(bad)} non-binary s_niah EM scores "
                 f"(e.g. {bad[:3]}); the recovery/flip rule requires binary EM")
    return {"label": label, "path": path,
            "block_size": budgets.get("haste_block_size"),
            "overlap": budgets.get("haste_selection_overlap"),
            "position_scheme": budgets.get("haste_position_scheme"),
            "milestone": meta.get("milestone"),
            "rows": rows, "_selection_fields": selection_fields}


def _coverage_problems(arm, exp_ctx, exp_depths, exp_seeds, exp_n):
    """Fail-closed: every (ctx,depth,seed) cell in the expected universe must have exactly exp_n trials."""
    counts = Counter((k[0], k[1], k[2]) for k in arm["rows"])
    probs = []
    for c in exp_ctx:
        for dep in exp_depths:
            for s in exp_seeds:
                n = counts.get((c, dep, s), 0)
                if n != exp_n:
                    probs.append(f"{arm['label']}: cell (ctx={c},depth={dep},seed={s}) has {n} trials, "
                                 f"expected {exp_n}")
    return probs


def paired_bootstrap_ci_lower(diffs, b=BOOT_B, seed=0, alpha=0.05):
    """Pure-numpy paired bootstrap CI-lower of the MEAN of a paired difference array.

    `diffs` is the matched per-trial (a − b) EM-difference array. Returns (ci_lower, ci_upper, mean).
    Resamples WITH REPLACEMENT over the n paired entries (B times), takes the 2.5th percentile of the
    resampled means as the lower bound. Deterministic given `seed` (numpy default_rng)."""
    arr = np.asarray(diffs, dtype=float)
    n = arr.size
    if n == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(b, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi, float(arr.mean())


def mcnemar_exact(a, b, keys):
    """Exact McNemar (binomial) on the discordant pairs. b01 = a-correct & b-wrong; b10 = a-wrong & b-correct.

    REPORTED for sensitivity only (NOT gating). p = two-sided exact binomial on min(b01,b10) ~ Binom(n_disc, 0.5)."""
    b01 = sum(1 for k in keys if a["rows"][k]["score"] == 1 and b["rows"][k]["score"] == 0)
    b10 = sum(1 for k in keys if a["rows"][k]["score"] == 0 and b["rows"][k]["score"] == 1)
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        m = min(b01, b10)
        tail = sum(math.comb(n, i) for i in range(0, m + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    return {"b01_a_over_b": b01, "b10_b_over_a": b10, "n_discordant": n, "p_exact": round(p, 6)}


def _is_saturated_cell(ref_arm, keys):
    """Frozen saturation predicate, on the OVERLAP0 REFERENCE arm only: mean ≥ 0.99 AND SD == 0."""
    vals = [ref_arm["rows"][k]["score"] for k in keys]
    if not vals:
        return False
    arr = np.asarray(vals, dtype=float)
    return bool(arr.mean() >= 0.99 and arr.std(ddof=0) == 0.0)


def _own_boundary_instrumented(block_arm):
    """Does the BLOCK arm's s_niah per_trial expose enough to compute own-64-block-boundary bisection?

    Requires a needle gold-span field AND a retained-position-set field (insert_pos alone is insufficient —
    the needle LENGTH is not logged in s_niah). Returns (instrumented: bool, found_fields: list)."""
    fields = block_arm["_selection_fields"]
    span_f = [f for f in NEEDLE_SPAN_FIELDS if f in fields]
    ret_f = [f for f in RETAINED_POS_FIELDS if f in fields]
    return (bool(span_f) and bool(ret_f)), {"span_fields_found": span_f, "retained_fields_found": ret_f}


def _own_boundary_bisection(block_arm, keys, block_size, span_field, ret_field):
    """Own-64-block-boundary bisection (R5/R4 KILL leg) — only reachable when instrumented.

    A needle is a casualty iff its gold span [s,e) crosses a multiple-of-block_size ABSOLUTE-position
    boundary AND is not fully retained by the block arm (some span position not in the retained set).
    Returns list of offending trial keys. (Field names are placeholders — see NEEDLE_SPAN_FIELDS comment.)"""
    casualties = []
    for k in keys:
        rec = block_arm["rows"][k]
        span = rec.get(span_field)
        retained = rec.get(ret_field)
        if span is None or retained is None:
            continue
        s, e = int(span[0]), int(span[1])
        crosses = (s // block_size) != ((e - 1) // block_size)
        if not crosses:
            continue
        ret_set = set(int(p) for p in retained)
        if not all(p in ret_set for p in range(s, e)):
            casualties.append(list(k))
    return casualties


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", required=True, help="arm 'block' (--block-size 64), the M2 headline")
    ap.add_argument("--overlap0", required=True, help="arm 'overlap0' (PRIMARY recovery baseline)")
    ap.add_argument("--m1-overlap64", required=True, help="arm 'm1_overlap64' (REFERENCE, NOT gating)")
    ap.add_argument("--compact", required=True, help="arm 'compact' (documented null)")
    ap.add_argument("--expect-ctx", default="4096,8192,16384,32768")
    ap.add_argument("--expect-depths", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--expect-seeds", default="42,137,2024")
    ap.add_argument("--expect-n", type=int, required=True, help="trials per (ctx,depth,seed) cell")
    ap.add_argument("--expect-block-size", type=int, default=BLOCK_SIZE_DEFAULT,
                    help="the pre-registered block size the 'block' arm MUST carry (default 64)")
    ap.add_argument("--boot-seed", type=int, default=12345, help="paired-bootstrap RNG seed (deterministic)")
    ap.add_argument("--boot-b", type=int, default=BOOT_B)
    ap.add_argument("--out", default="paper_results_m2_block_verdict.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out) and not args.force:
        sys.exit(f"output exists: {args.out} — pass --force")

    report = run_verdict(
        block=args.block, overlap0=args.overlap0, m1_overlap64=args.m1_overlap64, compact=args.compact,
        exp_ctx=[int(x) for x in args.expect_ctx.split(",")],
        exp_depths=[float(x) for x in args.expect_depths.split(",")],
        exp_seeds=[int(x) for x in args.expect_seeds.split(",")],
        exp_n=args.expect_n, exp_block_size=args.expect_block_size,
        boot_seed=args.boot_seed, boot_b=args.boot_b,
    )
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    _print_summary(report)
    print(f"  wrote {args.out}")


def run_verdict(block, overlap0, m1_overlap64, compact, exp_ctx, exp_depths, exp_seeds, exp_n,
                exp_block_size=BLOCK_SIZE_DEFAULT, boot_seed=12345, boot_b=BOOT_B):
    """The verdict function. Loads the 4 arms (HARD-FAILS on unreadable/non-binary/no-rows), then renders the
    TOTAL KILL-first verdict. Returns the report dict (verdict + diagnostics + input_sha256). Importable so the
    self-test can call it directly. Paths are strings; arms are loaded here."""
    blk = _load(block, "block")
    base = _load(overlap0, "overlap0")
    ref = _load(m1_overlap64, "m1_overlap64")
    comp = _load(compact, "compact")

    problems = []        # any -> INDETERMINATE (fail-closed)
    kill_reasons = []    # any -> KILL (precedence over everything except fail-closed problems)

    # ── arm-identity / stamp checks (fail-closed) ─────────────────────────────────────────────────────────
    if blk["milestone"] != "M2":
        problems.append(f"block arm _meta.milestone != 'M2' (got {blk['milestone']!r}); every M2 arm must be "
                        f"stamped --milestone M2")
    if blk["block_size"] != exp_block_size:
        problems.append(f"block arm _meta.budgets.haste_block_size={blk['block_size']!r}, expected "
                        f"{exp_block_size} (the headline block arm must carry the pre-registered block size)")
    if base["overlap"] not in (0, None):
        # overlap0 must be the flat top-k pre-fix path. None is tolerated only on legacy un-stamped arms; the
        # real M2 overlap0 is stamped 0. A positive overlap is an error.
        if base["overlap"] != 0:
            problems.append(f"overlap0 arm has haste_selection_overlap={base['overlap']!r}, expected 0")
    elif base["overlap"] is None:
        problems.append("overlap0 arm missing haste_selection_overlap stamp (expected 0)")
    if ref["overlap"] != 64:
        problems.append(f"m1_overlap64 arm has haste_selection_overlap={ref['overlap']!r}, expected 64 "
                        f"(the M1 reference comparator)")
    if comp["position_scheme"] != "compact":
        problems.append(f"compact arm haste_position_scheme={comp['position_scheme']!r}, expected 'compact'")
    if comp["overlap"] not in (0, None) and comp["overlap"] != 0:
        problems.append(f"compact arm haste_selection_overlap={comp['overlap']!r}, expected 0 (the null arm "
                        f"must be overlap=0 + position_scheme=compact, not an overlap arm in disguise)")
    if blk["block_size"] is None:
        problems.append("block arm haste_block_size is None (this is a legacy flat-topk arm, not the M2 block arm)")

    # ── coverage (fail-closed): block + overlap0 must contain the EXACT expected trial universe ───────────
    problems += _coverage_problems(blk, exp_ctx, exp_depths, exp_seeds, exp_n)
    problems += _coverage_problems(base, exp_ctx, exp_depths, exp_seeds, exp_n)

    # ── per-trial alignment (block vs overlap0) ───────────────────────────────────────────────────────────
    blk_keys, base_keys, ref_keys, comp_keys = (set(a["rows"]) for a in (blk, base, ref, comp))
    if blk_keys != base_keys:
        problems.append(f"block/overlap0 trial-key sets differ ({len(blk_keys)} vs {len(base_keys)}) — "
                        f"per-trial alignment broken")
    common = blk_keys & base_keys
    common_ref = common & ref_keys

    d05_32k = sorted(k for k in common if k[0] == CTX_32K and k[1] == D05)
    nonstraddle = sorted(k for k in common if not (k[0] == CTX_32K and k[1] == D05))

    # ── d0.5@32K paired array (fail-closed if empty/misaligned) ───────────────────────────────────────────
    if not d05_32k:
        problems.append("d0.5@32K paired array is EMPTY (no aligned block/overlap0 trials at ctx=32768,"
                        " depth=0.5) — the binding recovery cell is missing/misaligned")

    # ── own-64-block-boundary bisection (KILL leg) — fail-closed if UNINSTRUMENTED ────────────────────────
    instrumented, ob_fields = _own_boundary_instrumented(blk)
    own_boundary_casualties = []
    if instrumented:
        span_field = ob_fields["span_fields_found"][0]
        ret_field = ob_fields["retained_fields_found"][0]
        own_boundary_casualties = _own_boundary_bisection(blk, common, exp_block_size, span_field, ret_field)
        if own_boundary_casualties:
            kill_reasons.append(f"own-64-block-boundary bisection: {len(own_boundary_casualties)} needle(s) "
                                f"straddle a {exp_block_size}-boundary and are not fully retained by block")
    else:
        # The block arm's s_niah per_trial does NOT expose a needle span + retained-position set. The KILL-leg
        # cannot be evaluated -> the analyzer MUST NOT silently pass. Cap at INDETERMINATE (fail-closed).
        problems.append(f"own-64-block-boundary-bisection check is UNINSTRUMENTED: block arm s_niah per_trial "
                        f"exposes no needle-span+retained-position fields (looked for {list(NEEDLE_SPAN_FIELDS)} "
                        f"and {list(RETAINED_POS_FIELDS)}). Cannot rule out a block-introduced bisection — "
                        f"verdict capped at INDETERMINATE (fail-closed). Extend the eval + NEEDLE_SPAN_FIELDS.")

    # ── (a) per-seed structural recovery + (b) F26 mechanism ──────────────────────────────────────────────
    failing = [k for k in d05_32k if base["rows"][k]["score"] == 0]
    seeds_with_fail = sorted({k[2] for k in failing})
    recovered = [k for k in failing if blk["rows"][k]["score"] == 1]
    seeds_recovered = sorted({k[2] for k in recovered})
    all_seeds_recovered = (len(failing) > 0 and set(seeds_recovered) == set(seeds_with_fail)
                           and len(recovered) == len(failing))
    not_recovered = [list(k) for k in failing if k not in recovered]

    # F26 mechanism: each recovered block prediction must contain the FULL gold (leading digit restored).
    mech_failures = [list(k) for k in recovered
                     if _norm(_gold(blk["rows"][k])) not in _norm(blk["rows"][k].get("prediction"))]
    mech_ok = (len(mech_failures) == 0)

    # ── (c) d0.5@32K paired bootstrap CI-lower (block − overlap0) ─────────────────────────────────────────
    d05_diffs = [blk["rows"][k]["score"] - base["rows"][k]["score"] for k in d05_32k]
    d05_lo, d05_hi, d05_mean = paired_bootstrap_ci_lower(d05_diffs, b=boot_b, seed=boot_seed)
    if d05_32k and d05_lo is not None and d05_lo < 0:
        kill_reasons.append(f"d0.5@32K CI-lower(block−overlap0)={d05_lo:.4f} < 0 (block is WORSE than overlap0 "
                            f"on the binding recovery cell)")

    # ── (d) in-window 1→0 flips on non-straddling cells (+ the NEW-flip KILL sub-leg) ─────────────────────
    flips = [k for k in nonstraddle if base["rows"][k]["score"] == 1 and blk["rows"][k]["score"] == 0]
    # KILL sub-leg: a NEW flip where BOTH overlap0 AND m1_overlap64 were correct (block broke what M1 held).
    new_flips_both_correct = [list(k) for k in flips
                              if k in ref["rows"] and ref["rows"][k]["score"] == 1]
    if new_flips_both_correct:
        kill_reasons.append(f"{len(new_flips_both_correct)} NEW in-window 1→0 flip(s) on cells where BOTH "
                            f"overlap0 AND m1_overlap64 were correct")

    # ── (f) NIAH non-inferiority: per-cell CI-lower(block − overlap0) ≥ −δ_ret on every non-d0.5 cell ─────
    # Cells = (ctx, depth) over the non-straddling universe. Saturated overlap0 cells are EXCLUDED from
    # positive-evidence; non-inferiority (no-regression) is checked on ALL non-d0.5 cells (saturated or not),
    # but the saturation flag is reported so a flat 1.0/1.0 cell does not masquerade as positive evidence.
    cells = sorted({(k[0], k[1]) for k in nonstraddle})
    niah_cell_rows = []
    niah_regressions = []   # KILL: CI-lower < −δ_ret
    for (c, dep) in cells:
        ck = sorted(k for k in nonstraddle if k[0] == c and k[1] == dep)
        diffs = [blk["rows"][k]["score"] - base["rows"][k]["score"] for k in ck]
        lo, hi, mean = paired_bootstrap_ci_lower(diffs, b=boot_b, seed=boot_seed)
        sat = _is_saturated_cell(base, ck)
        row = {"ctx": c, "depth": dep, "n": len(ck), "ci_lower": None if lo is None else round(lo, 4),
               "mean_diff": None if mean is None else round(mean, 4),
               "overlap0_saturated": sat}
        niah_cell_rows.append(row)
        if lo is not None and lo < -DELTA_RET:
            niah_regressions.append(row)
            kill_reasons.append(f"NIAH regression at cell (ctx={c},depth={dep}): CI-lower(block−overlap0)="
                                f"{lo:.4f} < −{DELTA_RET}")
    niah_noninferior = (len(niah_regressions) == 0) and bool(cells)

    # ── (e) compact-null: compact must reproduce overlap0 PER-TRIAL-EXACT @32K (EM arrays bit-identical) ──
    base_32k = sorted(k for k in base["rows"] if k[0] == CTX_32K)
    comp_32k = sorted(k for k in comp["rows"] if k[0] == CTX_32K)
    compact_problems = []
    if not comp_32k:
        compact_problems.append("compact arm has ZERO 32K rows (cannot establish the null)")
    if set(base_32k) != set(comp_32k):
        compact_problems.append(f"compact 32K key set != overlap0 32K key set ({len(comp_32k)} vs {len(base_32k)})")
    comp_mismatch = [list(k) for k in (set(base_32k) & set(comp_32k))
                     if comp["rows"][k]["score"] != base["rows"][k]["score"]]
    compact_is_null = (not compact_problems) and (len(comp_mismatch) == 0)
    if not compact_is_null:
        # compact-null failure is a fail-closed condition (INDETERMINATE), per the spec.
        problems += [f"compact-null: {p}" for p in compact_problems]
        if comp_mismatch:
            problems.append(f"compact-null: {len(comp_mismatch)} per-trial EM mismatches vs overlap0 @32K "
                            f"(must be bit-identical); e.g. {comp_mismatch[:3]}")

    # ── REPORTED-ONLY: m1_overlap64 non-inferiority (block − m1_overlap64 32K CI-lower); 32K means ────────
    ref_32k = sorted(k for k in common_ref if k[0] == CTX_32K)
    ref_diffs = [blk["rows"][k]["score"] - ref["rows"][k]["score"] for k in ref_32k]
    ref_lo, ref_hi, ref_mean = paired_bootstrap_ci_lower(ref_diffs, b=boot_b, seed=boot_seed)

    def _mean(arm, ks):
        return round(sum(arm["rows"][k]["score"] for k in ks) / len(ks), 4) if ks else None

    blk_all32 = sorted(k for k in blk["rows"] if k[0] == CTX_32K)
    base_all32 = sorted(k for k in base["rows"] if k[0] == CTX_32K)
    ref_all32 = sorted(k for k in ref["rows"] if k[0] == CTX_32K)

    # ── vacuous-recovery fail-closed: if the d0.5 cell is PRESENT at full count but overlap0 never failed,
    #    the recovery claim is not falsifiable. (Coverage check already fired if the cell is MISSING.) ─────
    if d05_32k and not failing and not problems:
        problems.append("VACUOUS: overlap0 produced ZERO d0.5@32K failures — the M2 recovery claim is not "
                        "falsifiable in this run (the predicted F29 bisection did not reproduce)")

    # ── VERDICT (TOTAL, mutually exclusive, KILL-precedence FIRST) ────────────────────────────────────────
    # Fail-closed problems dominate everything (we cannot trust a KILL or a CLEARS on a malformed input set).
    if problems or compact_problems:
        verdict = "INDETERMINATE"
    elif kill_reasons:
        verdict = "KILL"
    elif (all_seeds_recovered and mech_ok and (d05_lo is not None and d05_lo >= DELTA_RECOVER_D05)
          and not flips and not own_boundary_casualties and compact_is_null and niah_noninferior):
        verdict = "CLEARS"
    elif (recovered and mech_ok and not new_flips_both_correct and compact_is_null and niah_noninferior
          and (d05_lo is not None and d05_lo > 0)):
        # MATCHES: recovery in SOME-but-not-all seeds, OR d0.5 CI-lower in (0, 0.50); (b),(d-no-NEW-flip),(e),(f) intact.
        verdict = "MATCHES"
    else:
        verdict = "INDETERMINATE"

    report = {
        "verdict": verdict,
        "delta": {"delta_recover_d05": DELTA_RECOVER_D05, "delta_ret": DELTA_RET,
                  "note": "PRE-REGISTERED gate thresholds (recovery/non-inferiority), NOT observed effect sizes"},
        "kill_reasons": kill_reasons,
        "coverage": {"expect_ctx": exp_ctx, "expect_depths": exp_depths, "expect_seeds": exp_seeds,
                     "expect_n": exp_n, "block_n": len(blk["rows"]), "overlap0_n": len(base["rows"]),
                     "m1_overlap64_n": len(ref["rows"]), "compact_n": len(comp["rows"]),
                     "block_overlap0_aligned": blk_keys == base_keys},
        "arms": {"block_size": blk["block_size"], "overlap0_overlap": base["overlap"],
                 "m1_overlap64_overlap": ref["overlap"], "compact_position_scheme": comp["position_scheme"],
                 "block_milestone": blk["milestone"],
                 "mean_32k_overall": {"block": _mean(blk, blk_all32), "overlap0": _mean(base, base_all32),
                                      "m1_overlap64": _mean(ref, ref_all32), "compact": _mean(comp, comp_32k)}},
        "depth05_32k": {"n": len(d05_32k), "n_failing_overlap0": len(failing),
                        "seeds_with_failure": seeds_with_fail, "n_recovered": len(recovered),
                        "seeds_recovered": seeds_recovered, "all_seeds_recovered": all_seeds_recovered,
                        "not_recovered": not_recovered,
                        "mean_overlap0": _mean(base, d05_32k), "mean_block": _mean(blk, d05_32k),
                        "ci_lower_block_minus_overlap0": None if d05_lo is None else round(d05_lo, 4),
                        "ci_upper_block_minus_overlap0": None if d05_hi is None else round(d05_hi, 4),
                        "mean_diff": None if d05_mean is None else round(d05_mean, 4),
                        "clears_delta_recover": (d05_lo is not None and d05_lo >= DELTA_RECOVER_D05),
                        "boot_seed": boot_seed, "boot_b": boot_b},
        "f26_mechanism": {"bound_to_verdict": True, "all_recovered_preds_contain_gold": mech_ok,
                          "mechanism_failures": mech_failures,
                          "recovered_triples": [{"key": list(k), "gold": _gold(blk["rows"][k]),
                                                  "overlap0_pred": (base["rows"][k].get("prediction") or "")[:48],
                                                  "block_pred": (blk["rows"][k].get("prediction") or "")[:48]}
                                                 for k in recovered]},
        "in_window_flips": {"n_nonstraddle_cells_trials": len(nonstraddle), "n_flips": len(flips),
                            "flip_keys": [list(k) for k in flips[:20]],
                            "new_flips_both_correct": new_flips_both_correct,
                            "note": "EM-only per-trial 1->0 flip on non-straddling cells; the NEW-flip KILL "
                                    "sub-leg fires only where BOTH overlap0 AND m1_overlap64 were correct"},
        "own_block_boundary": {"instrumented": instrumented, "fields_found": ob_fields,
                               "n_casualties": len(own_boundary_casualties),
                               "casualty_keys": own_boundary_casualties[:20],
                               "note": "UNINSTRUMENTED -> fail-closed (INDETERMINATE-cap). The s_niah per_trial "
                                       "currently exposes only corpus.selection_key={doc_idx,doc_start,insert_pos}"
                                       "; needs a needle gold-span + retained-position set."},
        "niah_noninferiority": {"delta_ret": DELTA_RET, "non_inferior": niah_noninferior,
                                "n_cells": len(cells), "regressions": niah_regressions,
                                "per_cell": niah_cell_rows},
        "compact_null": {"n_cells_32k": len(comp_32k), "is_null": compact_is_null,
                         "problems": compact_problems, "mismatch_keys": comp_mismatch[:20]},
        "mcnemar_sensitivity": {"d05_32k_block_vs_overlap0": mcnemar_exact(blk, base, d05_32k),
                                "in_window_block_vs_overlap0": mcnemar_exact(blk, base, nonstraddle),
                                "note": "REPORTED for sensitivity only, NOT gating"},
        "reported_only": {"m1_overlap64_noninferiority": {
            "ci_lower_block_minus_m1overlap64_32k": None if ref_lo is None else round(ref_lo, 4),
            "mean_diff": None if ref_mean is None else round(ref_mean, 4),
            "non_inferior_at_delta_ret": (ref_lo is not None and ref_lo >= -DELTA_RET),
            "note": "REPORTED, NOT gating — m1_overlap64 is a reference ceiling (32K ~0.983)"}},
        "problems": problems,
        "_meta": {"analyzer": "scripts/analyze_m2_block.py",
                  "rule": "REQ_2026-06-26_04 R5/R4-A (fail-closed, KILL-first)",
                  "inputs": {"block": blk["path"], "overlap0": base["path"],
                             "m1_overlap64": ref["path"], "compact": comp["path"]},
                  "input_sha256": {"block": _sha(blk["path"]), "overlap0": _sha(base["path"]),
                                   "m1_overlap64": _sha(ref["path"]), "compact": _sha(comp["path"])},
                  "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown"},
    }
    return report


def _print_summary(report):
    v = report["verdict"]
    d = report["depth05_32k"]
    print(f"VERDICT: {v}")
    cov = report["coverage"]
    print(f"  coverage: block n={cov['block_n']} overlap0 n={cov['overlap0_n']} "
          f"aligned={cov['block_overlap0_aligned']}")
    print(f"  d0.5@32K: n={d['n']} {d['n_failing_overlap0']} failing -> {d['n_recovered']} recovered "
          f"(seeds {d['seeds_recovered']}/{d['seeds_with_failure']}); "
          f"CI-lower(block−overlap0)={d['ci_lower_block_minus_overlap0']} (bar {DELTA_RECOVER_D05}); "
          f"all_seeds_recovered={d['all_seeds_recovered']}")
    print(f"  F26 mech_ok={report['f26_mechanism']['all_recovered_preds_contain_gold']}; "
          f"in-window flips={report['in_window_flips']['n_flips']} "
          f"(new-both-correct={len(report['in_window_flips']['new_flips_both_correct'])})")
    print(f"  NIAH non-inferior={report['niah_noninferiority']['non_inferior']} "
          f"({len(report['niah_noninferiority']['regressions'])} regressions); "
          f"compact-null={report['compact_null']['is_null']}; "
          f"own-boundary instrumented={report['own_block_boundary']['instrumented']}")
    if report["kill_reasons"]:
        print("  KILL REASONS:", report["kill_reasons"][:6])
    if report["problems"]:
        print("  PROBLEMS:", report["problems"][:6])


if __name__ == "__main__":
    main()
