#!/usr/bin/env python
"""E0/A8 verdict — the ORDERED, first-match-wins verdict tree (DEC20 / O20).

Codifies `e0_a8_frozen_meta.json::verdict_precedence_ordered_RT_r4`: classify an E0/A8 run into
EXACTLY ONE of 9 buckets over 6 axes. MECE by construction (first-match-wins, top-down). This is
the "reads THIS meta" deliverable (RT-6c). torch-free -> runs on CPU with no model.

Axes (discrete):
  control_pass          : bool   -- CAPACITY_MATCHED_CONTROL_RT2 reproduces ~0.989 (else nothing is evaluable)
  headline_parity       : bool   -- HEADLINE_A8 (full, margin ON) clears F27 parity (per-seed MIN, within delta_EARNED)
  bce_only_parity       : bool   -- the BCE_ONLY_ABLATION clears parity (disambiguates a margin-destabilization FAIL)
  deid_capacity         : {fail,straddle,clear} -- the ternary CI-bounded de-id capacity control (RT-8b), worst above-floor cell
  transfer_win          : bool   -- a WIN on the construction-DISJOINT W1-kill tier (RULER-vt)
  on_corpus_query_probe : bool   -- the T2-8a disambiguator: PASS => a train->eval query-distribution shift

Buckets (9): EARNED, RECOVERS_BUT_NIAH_BOUND, TRANSFER_WITHOUT_PARITY, WALL_DEEPER, MARGIN_INDETERMINATE,
             MEMORIZATION, INDETERMINATE_TRAINING, INDETERMINATE_TRANSFER, INDETERMINATE_CAPACITY

Modes:
  --self-test               enumerate the full 6-axis grid; assert MECE + all-9-reachable + bucket-set matches
                            the frozen meta. NO GPU. MUST be green before any GPU run (the CPU-first protocol).
  --freeze [--utc ISO]      fail-closed if any placeholder survives the verdict-determining fields
                            (freeze_checklist_RT_r4_MINOR); stamp frozen_utc. Run at the first GPU run.
  --results R.json --out V  result-time: derive the 6 axes from raw per-arm CI bounds (frozen thresholds +
                            the per-cell worst-cell de-id reduction) and emit the verdict JSON.
"""
import argparse, json, os, subprocess, sys, datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FROZEN_META = os.path.join(ROOT, "e0_a8_frozen_meta.json")

BUCKETS = (
    "EARNED", "RECOVERS_BUT_NIAH_BOUND", "TRANSFER_WITHOUT_PARITY", "WALL_DEEPER",
    "MARGIN_INDETERMINATE", "MEMORIZATION", "INDETERMINATE_TRAINING",
    "INDETERMINATE_TRANSFER", "INDETERMINATE_CAPACITY",
)
DEID_VALUES = ("fail", "straddle", "clear", "nondiagnostic")


# ── the ORDERED verdict tree (verdict_precedence_ordered_RT_r4) — first-match-wins ────────────────
def classify(control_pass, headline_parity, bce_only_parity, deid_capacity,
             transfer_win, on_corpus_query_probe):
    """Return exactly one bucket. Top-down, first match wins (MECE by construction)."""
    if deid_capacity not in DEID_VALUES:
        raise ValueError(f"deid_capacity must be one of {DEID_VALUES}, got {deid_capacity!r}")
    # node 1
    if not control_pass:
        return "INDETERMINATE_TRAINING"
    # node 2 — HEADLINE_A8 parity PASS
    if headline_parity:
        if deid_capacity == "fail":                       # 2a — de-id FAIL dominates transfer on a parity-pass
            return "MEMORIZATION"
        if deid_capacity in ("straddle", "nondiagnostic"):  # 2b — control statistically open OR never diagnostic
            return "INDETERMINATE_CAPACITY"                 #      (RT-8a: non-diagnostic is NOT a PASS)
        # 2c/2d — de-id CLEARS (an AFFIRMATIVE clearance, never a vacuous non-failure)
        return "EARNED" if transfer_win else "RECOVERS_BUT_NIAH_BOUND"
    # node 3 — HEADLINE_A8 parity FAIL
    if bce_only_parity:                   # 3a — the margin destabilized it, not a wall
        return "MARGIN_INDETERMINATE"
    if on_corpus_query_probe:             # 3b — train->eval query-distribution shift (T2-8a)
        return "INDETERMINATE_TRANSFER"
    # 3c/3d — BCE-only also fails AND probe fails
    return "TRANSFER_WITHOUT_PARITY" if transfer_win else "WALL_DEEPER"


# ── axis derivation from raw per-arm CI bounds (frozen thresholds) ─────────────────────────────────
D1_COMPARATOR_FLOOR = 0.327   # frozen D1_rule / comparator_floor_RT5c: a cell counts only if the
#                               needle-supervised COMPARATOR clears this floor there (else non-inferiority is trivial).


def parity_axis(cells_in, delta_earned, comparator_floor=D1_COMPARATOR_FLOOR):
    """PASS iff every counted recovery cell has CI-lower(arm - control) >= -delta_earned (DEC5 per-cell,
    no pooling; per-seed MIN governs upstream). A cell COUNTS only if the needle-supervised COMPARATOR is
    NON-FLOORED there (comparator_em >= comparator_floor, F2 / comparator_floor_RT5c) — else non-inferiority
    is trivially satisfied. >=4 counted cells required (DEC15-H1).

    `cells_in`: a list of either dicts {"ci_lower": float, "comparator_em": float} (the binding schema) or
    bare floats (legacy: treated as ci_lower with NO comparator gate — kept for back-compat; the result-time
    path passes dicts)."""
    counted = []
    for c in cells_in:
        if c is None:
            continue
        if isinstance(c, dict):
            if c.get("comparator_em") is not None and c["comparator_em"] < comparator_floor:
                continue   # comparator floored here -> non-diagnostic cell, drop it (F2)
            counted.append(c["ci_lower"])
        else:
            counted.append(c)   # legacy float
    if len(counted) < 4:
        raise ValueError(f"parity requires >=4 counted (comparator-non-floored) cells (DEC15-H1); got {len(counted)}")
    return all(ci >= -delta_earned for ci in counted)


def deid_cell_axis(ci_lo, ci_hi, delta_deid):
    """Ternary de-id for ONE above-floor cell (RT-8b): FAIL if CI-lower>delta; CLEAR if CI-upper<=delta;
    else STRADDLE. (ci = base_EM - deid_EM drop, paired.)"""
    if ci_lo > delta_deid:
        return "fail"
    if ci_hi <= delta_deid:
        return "clear"
    return "straddle"


def deid_reduce(cells, delta_deid):
    """Per-cell -> single axis, WORST diagnostic cell (RT-8a/RT-r6): fail > straddle > clear. A cell is
    DIAGNOSTIC only if it is above-floor (RT-8a) AND its de-id is VALID (the answer survived de-id, RT-8c/
    D6-3, `valid` default True). If NO diagnostic cell survives (empty / all-floored / all-invalid), returns
    'nondiagnostic' (NOT 'clear' — RT-8a: a non-diagnostic control is NOT a PASS; it routes to
    INDETERMINATE_CAPACITY, never EARNED)."""
    verdicts = [deid_cell_axis(c["ci_lo"], c["ci_hi"], delta_deid)
                for c in cells if c.get("above_floor", True) and c.get("valid", True)]
    if not verdicts:
        return "nondiagnostic"
    if "fail" in verdicts:
        return "fail"
    if "straddle" in verdicts:
        return "straddle"
    return "clear"


def transfer_win_cell(ci_lo, point, threshold):
    """A W1-kill-tier WIN on a construction-DISJOINT cell: CI-lower(A8 - needle-blind floor) > 0
    AND point >= the FROZEN above-floor achievable-ceiling-anchored threshold (per-cell, DEC5)."""
    return (ci_lo > 0.0) and (point >= threshold)


def derive_axes(results, meta):
    """Map raw per-arm metrics (a dict of already-computed CI bounds) to the 6 discrete axes. The transfer
    threshold is taken from the FROZEN meta (thresholds.transfer_win_point_min, set at --freeze), NOT from
    the caller's results — a per-cell `threshold` in results, if present, must MATCH the frozen value
    (fail-closed on drift, D1-2)."""
    th = meta["thresholds"]
    d_earn, d_deid = th["delta_EARNED"], th["delta_deid"]
    # de-id: empty/absent deid_cells -> 'nondiagnostic' (NOT 'clear'), so a run whose anti-memorization
    # control never ran cannot be scored EARNED (BLOCKER D1-3/F1/D6-1).
    deid = deid_reduce(results.get("deid_cells") or [], d_deid)
    # transfer: bind the FROZEN threshold; fail-closed if a cell carries a disagreeing threshold (D1-2).
    tmin = th.get("transfer_win_point_min")
    if tmin is None:
        raise SystemExit("derive_axes: meta.thresholds.transfer_win_point_min is unset — run "
                         "`e0_a8_verdict.py --freeze` first (D1-2: the transfer bar must be frozen, not caller-supplied)")
    tw = False
    for c in results.get("transfer_cells", []):
        if "threshold" in c and abs(float(c["threshold"]) - float(tmin)) > 1e-9:
            raise SystemExit(f"derive_axes: transfer cell threshold {c['threshold']} != frozen "
                             f"transfer_win_point_min {tmin} (D1-2 drift — the frozen bar binds)")
        tw = tw or transfer_win_cell(c["ci_lo"], c["point"], tmin)
    # node 1 dominates (INDETERMINATE_TRAINING): short-circuit BEFORE parity_axis. If the capacity-matched
    # control is floored/undertrained, its recovery cells drop below the comparator floor and parity_axis
    # would raise on <4 counted cells — but that is EXACTLY the INDETERMINATE_TRAINING case (the pipeline,
    # not a wall). So a failed control -> INDETERMINATE_TRAINING, never a crash at the end of a multi-hour run.
    control_pass = bool(results["control_pass"])
    if not control_pass:
        return dict(control_pass=False, headline_parity=False, bce_only_parity=False,
                    deid_capacity=deid, transfer_win=tw,
                    on_corpus_query_probe=bool(results["on_corpus_query_probe_pass"]))
    hp = parity_axis(results["headline_parity_cells"], d_earn)
    # bce_only is only consulted on a parity-FAIL (node 3); compute it lazily so a valid parity-PASS run with
    # <4 bce_only cells does not crash parity_axis (critic MINOR).
    bce = parity_axis(results["bce_only_parity_cells"], d_earn) if not hp else False
    return dict(
        control_pass=control_pass,
        headline_parity=hp,
        bce_only_parity=bce,
        deid_capacity=deid,
        transfer_win=tw,
        on_corpus_query_probe=bool(results["on_corpus_query_probe_pass"]),
    )


# ── freeze fail-closed (freeze_checklist_RT_r4_MINOR) ─────────────────────────────────────────────
PLACEHOLDER_MARKERS = ("e.g.", "PIN ", "before freeze", "PENDING", "placeholder", "TODO")
# the verdict-determining fields that MUST carry a committed number by the freeze stamp
FREEZE_FIELDS = [
    ("battery_RT1_optionA", "W1_KILL_tier_construction_disjoint", "win_bar"),
    ("corpus", "mixture_pinned"),
    ("corpus", "margin_pinned"),
    ("loss_RT6a", "combination_pinned"),
]


def _dig(meta, path):
    cur = meta
    for k in path:
        cur = cur[k]
    return cur


def check_freeze(meta):
    """Return a list of (field_path, offending_marker) for any verdict-determining field that still
    carries a placeholder OR any binding numeric that is not yet a committed number. Empty list ==
    freeze-clean. D1-2: the transfer-win bar must be a committed NUMERIC (thresholds.transfer_win_point_min)
    that binds derive_axes — prose in win_bar does NOT bind."""
    offenders = []
    for path in FREEZE_FIELDS:
        val = str(_dig(meta, path))
        for m in PLACEHOLDER_MARKERS:
            if m in val:
                offenders.append((".".join(path), m))
                break
    # the binding numeric that derive_axes actually reads (D1-2): must be a committed float
    tmin = meta.get("thresholds", {}).get("transfer_win_point_min")
    if not isinstance(tmin, (int, float)):
        offenders.append(("thresholds.transfer_win_point_min", "UNSET (pin a committed number before freeze)"))
    return offenders


def _git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


# ── self-test: MECE over the full 6-axis grid ─────────────────────────────────────────────────────
def self_test(meta=None):
    seen = {}
    n = 0
    for cp in (True, False):
        for hp in (True, False):
            for bp in (True, False):
                for dc in DEID_VALUES:
                    for tw in (True, False):
                        for pr in (True, False):
                            b = classify(cp, hp, bp, dc, tw, pr)
                            assert b in BUCKETS, f"unknown bucket {b}"
                            # RT-8a: a non-diagnostic (or straddling) de-id control must NEVER earn on a parity-pass
                            if cp and hp and dc in ("nondiagnostic", "straddle"):
                                assert b == "INDETERMINATE_CAPACITY", f"non-diagnostic de-id -> {b} (must be INDETERMINATE_CAPACITY)"
                            seen.setdefault(b, 0)
                            seen[b] += 1
                            n += 1
    # exhaustive over the 4-valued de-id axis: every combo classified (classify raises on none)
    assert n == 2 * 2 * 2 * 4 * 2 * 2 == 128, f"grid size {n} != 128"
    missing = set(BUCKETS) - set(seen)
    assert not missing, f"unreachable buckets: {missing}"
    if meta is not None:
        frozen = set(meta["verdict_5_buckets_RT5a"].keys())
        assert frozen == set(BUCKETS), f"bucket set drift: meta={frozen} script={set(BUCKETS)}"
        # BIND classify() to the FROZEN ordered tree text (critic gap: the 'reads THIS meta' contract).
        # Each canonical axis-vector satisfies exactly one frozen leaf node; assert classify() returns the
        # bucket named in that node's frozen string -> the hard-coded tree cannot silently drift from the meta.
        LEAF_CANONICAL = {
            "1":  (False, True, True, "clear", True, True),
            "2a": (True, True, True, "fail", True, True),
            "2b": (True, True, True, "straddle", True, True),
            "2c": (True, True, True, "clear", True, False),
            "2d": (True, True, True, "clear", False, False),
            "3a": (True, False, True, "clear", False, False),
            "3b": (True, False, False, "clear", True, True),
            "3c": (True, False, False, "clear", True, False),
            "3d": (True, False, False, "clear", False, False),
        }
        tree = meta["verdict_precedence_ordered_RT_r4"]
        for node, vec in LEAF_CANONICAL.items():
            # the LEAF bucket is the one named after the final '->' arrow (prose may MENTION other buckets,
            # e.g. node 2b says '-> INDETERMINATE_CAPACITY (EARNED/RECOVERS NOT assignable ...)').
            arrow_seg = tree[node].rsplit("->", 1)[-1]
            present = [(arrow_seg.find(b), b) for b in BUCKETS if b in arrow_seg]
            assert present, f"frozen tree node {node!r} names no bucket after '->'"
            named = min(present)[1]                       # the earliest bucket in the arrow segment
            got = classify(*vec)
            assert got == named, f"tree drift at node {node}: classify->{got} but frozen text names {named}"
    return n, seen


def main():
    ap = argparse.ArgumentParser(description="E0/A8 ordered verdict tree (DEC20/O20)")
    ap.add_argument("--self-test", action="store_true", help="enumerate the 6-axis grid; assert MECE (no GPU)")
    ap.add_argument("--freeze", action="store_true", help="fail-closed on surviving placeholders; stamp frozen_utc")
    ap.add_argument("--utc", type=str, default=None, help="ISO timestamp for --freeze (default: now)")
    ap.add_argument("--results", type=str, default=None, help="raw per-arm CI-bounds JSON -> derive axes")
    ap.add_argument("--out", type=str, default=None, help="write the verdict JSON here (no-clobber)")
    ap.add_argument("--meta", type=str, default=FROZEN_META)
    args = ap.parse_args()

    meta = json.load(open(args.meta))

    if args.self_test:
        n, seen = self_test(meta)
        print(f"SELF-TEST PASS: {n}/128 combos classified; all {len(seen)}/9 buckets reachable; MECE; "
              f"classify() bound to the frozen ordered tree.")
        for b in BUCKETS:
            print(f"  {b}: {seen[b]} combos")
        return

    if args.freeze:
        offenders = check_freeze(meta)
        if offenders:
            for f, m in offenders:
                print(f"FREEZE-BLOCK: field '{f}' still carries a placeholder ({m!r})", file=sys.stderr)
            raise SystemExit("--freeze fail-closed: pin every verdict-determining field to a committed number first")
        stamp = args.utc or datetime.datetime.now(datetime.timezone.utc).isoformat()
        meta["frozen_utc_placeholder"] = f"FROZEN {stamp} @ {_git_commit()}"
        json.dump(meta, open(args.meta, "w"), indent=2, ensure_ascii=False)
        print(f"FROZEN {stamp} @ {_git_commit()} — {len(FREEZE_FIELDS)} verdict-determining fields clean.")
        return

    if args.results:
        # freeze-gate (critic gap): refuse to emit an OFFICIAL verdict against an UNFROZEN pre-registration.
        offenders = check_freeze(meta)
        if offenders or not str(meta.get("frozen_utc_placeholder", "")).startswith("FROZEN "):
            raise SystemExit(f"--results fail-closed: the pre-registration is NOT frozen "
                             f"(offenders={offenders}; frozen_utc={meta.get('frozen_utc_placeholder')!r}). "
                             f"Run `e0_a8_verdict.py --freeze` after pinning every verdict-determining field.")
        results = json.load(open(args.results))
        axes = derive_axes(results, meta)
        bucket = classify(**axes)
        verdict = {
            "verdict": bucket, "axes": axes, "thresholds": meta["thresholds"],
            "_meta": {"key": meta["key"], "commit": _git_commit(),
                      "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      "source_results": os.path.basename(args.results)},
        }
        if args.out:
            if os.path.exists(args.out):
                raise SystemExit(f"output exists: {args.out} — no-clobber")
            json.dump(verdict, open(args.out, "w"), indent=2, ensure_ascii=False)
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return

    ap.error("nothing to do: pass --self-test, --freeze, or --results")


if __name__ == "__main__":
    main()
