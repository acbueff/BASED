#!/usr/bin/env python
"""E0/A8 results assembler (GPU-integration 3/3, CPU) — bridges the eval battery to the verdict.

Reads a NORMALIZED intermediate of per-arm, per-cell, per-trial EM arrays (produced by the eval orchestrator
from eval_ruler_official / eval_lveval + the D6 de-id/floor/probe arms) and computes the exact
`e0_a8_verdict.py --results` input via PAIRED bootstrap CIs (DEC5 per-cell, no pooling). torch-free -> CPU.

Intermediate schema (JSON):
{
  "recovery_cells": ["s_niah@16384", ...],          # NIAH/RULER-NIAH cells for F27 parity
  "w1_kill_cells":  ["vt@16384", "vt@32768"],        # the construction-DISJOINT W1-kill tier
  "deid_cells":     ["s_niah@16384", ...],           # cells with a de-id arm (RT-8c capacity control)
  "arms": {
     "a8":          {cell: [0/1 per trial], ...},     # HEADLINE_A8 (full, margin ON)
     "bce_only":    {cell: [...], ...},               # BCE_ONLY_ABLATION
     "control":     {cell: [...], ...},               # RT-2 needle-supervised, capacity-matched (BCE-only)
     "a8_deid":     {cell: [...], ...},               # A8 on de-identified needles (RT-8c)
     "needle_blind":{cell: [...], ...},               # the vt needle-blind FLOOR arm
     "on_corpus_query": {"probe": [...]}              # A8 on the on-corpus-query NIAH probe (T2-8a)
  },
  "deid_valid": {cell: true/false},                   # (optional) per-cell de-id validity (deid_needle ok, D6-3)
  "on_corpus_query_probe_pass": true/false            # (optional) explicit; else derived from the probe arm
}
"""
import argparse, json, os, random, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FROZEN_META = os.path.join(ROOT, "e0_a8_frozen_meta.json")
# SINGLE SOURCE for the comparator floor (red-team MINOR: 0.327 was duplicated here + in e0_a8_verdict; a
# split edit would silently diverge the assembler's provenance from the verdict's parity gate). Import it.
from e0_a8_verdict import D1_COMPARATOR_FLOOR as COMPARATOR_FLOOR
# NOTE (red-team MINOR, deferred to the human): these three are verdict-determining but live only in THIS file
# (single-file -> no cross-file drift). Promoting them into e0_a8_frozen_meta.json::thresholds + FREEZE_FIELDS
# (so --freeze fail-closes on drift) is a pre-registration change; do it at the next deliberate re-freeze.
CONTROL_TARGET = 0.989       # F21 learned / F27 — the RT-2 control must reproduce ~this
DEID_BASE_FLOOR = 0.05       # RT-8a: the de-id drop is diagnostic only where base EM clears this floor (>no_context)
OCQ_FLOOR = 0.05             # the on-corpus-query probe "passes" (query-shift, not a wall) if EM clears this


def _mean(a):
    return sum(a) / len(a) if a else 0.0


def paired_bootstrap_ci(a, b, n_boot=2000, ci=0.95, seed=0):
    """Paired bootstrap of mean(a - b) over aligned per-trial 0/1 arrays. Returns (ci_lo, ci_hi, point)."""
    if len(a) != len(b) or not a:
        raise ValueError(f"paired arrays must be equal-length + non-empty (got {len(a)}, {len(b)})")
    diffs = [ai - bi for ai, bi in zip(a, b)]
    point = _mean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boot[int(((1 - ci) / 2) * n_boot)]
    hi = boot[min(n_boot - 1, int((1 - (1 - ci) / 2) * n_boot))]
    return lo, hi, point


def cells_from_ruler(per_trial, condition="haste"):
    """Map an eval_ruler_official `per_trial` array -> {cell: [EM 0/1 per trial]} where cell = 'task@ctx_len',
    keeping only records for `condition` (e.g. 'haste' = the HASTE pipeline under a given --scorer-ckpt). Trials
    are appended in file order (paired across arms by the shared seed+trial_index the eval writes)."""
    cells = {}
    for r in per_trial:
        if r.get("condition") != condition:
            continue
        cell = f"{r['task']}@{r.get('ctx_len', r.get('context_length', '?'))}"
        # Preserve the FRACTIONAL score: EM is 0/1, but mv_niah is RECALL (e.g. 2/4=0.5). Rounding to int
        # mangled mv (0.242 recall -> 0.033) and the paired bootstrap. Floats work for both mean + bootstrap.
        cells.setdefault(cell, []).append(float(r["score"]))
    return cells


def extract_intermediate(arm_json_paths, recovery_cells, w1_kill_cells, deid_cells=(),
                         condition="haste", lveval_paths=None, on_corpus_query_pass=None):
    """Build the normalized intermediate from per-arm eval_ruler_official JSONs. `arm_json_paths`:
    {arm: path} for arms in {a8, control, bce_only, a8_deid, needle_blind}. Reuses cells_from_ruler. The
    GPU eval orchestrator writes these JSONs (existing eval + the D6 de-id/floor arms); this CPU step maps
    them to the assemble() schema. lveval_paths (KPR/NoLiMa) + on_corpus_query_pass are threaded through."""
    arms = {}
    for arm, path in arm_json_paths.items():
        pt = json.load(open(path)).get("per_trial", [])
        arms[arm] = cells_from_ruler(pt, condition=condition)
    inter = {"recovery_cells": list(recovery_cells), "w1_kill_cells": list(w1_kill_cells),
             "deid_cells": list(deid_cells), "arms": arms}
    if on_corpus_query_pass is not None:
        inter["on_corpus_query_probe_pass"] = bool(on_corpus_query_pass)
    return inter


def assemble(inter, meta, seed=0):
    th = meta["thresholds"]
    tmin = th.get("transfer_win_point_min")
    if tmin is None:
        raise SystemExit("assemble: meta.thresholds.transfer_win_point_min unset — run e0_a8_verdict.py --freeze first (D1-2).")
    arms = inter["arms"]
    rec, vt, deidc = inter["recovery_cells"], inter["w1_kill_cells"], inter.get("deid_cells", [])
    deid_valid = inter.get("deid_valid", {})

    hp = [{"ci_lower": paired_bootstrap_ci(arms["a8"][c], arms["control"][c], seed=seed)[0],
           "comparator_em": _mean(arms["control"][c])} for c in rec]
    bce = [{"ci_lower": paired_bootstrap_ci(arms["bce_only"][c], arms["control"][c], seed=seed)[0],
            "comparator_em": _mean(arms["control"][c])} for c in rec]
    deid = []
    for c in deidc:
        lo, hi, _ = paired_bootstrap_ci(arms["a8"][c], arms["a8_deid"][c], seed=seed)
        deid.append({"ci_lo": lo, "ci_hi": hi,
                     "above_floor": _mean(arms["a8"][c]) > DEID_BASE_FLOOR,
                     "valid": bool(deid_valid.get(c, True))})
    transfer = []
    for c in vt:
        lo, _, _ = paired_bootstrap_ci(arms["a8"][c], arms["needle_blind"][c], seed=seed)
        transfer.append({"ci_lo": lo, "point": _mean(arms["a8"][c]), "threshold": tmin})

    # ── control_pass: absolute (r1, legacy) vs CEILING-RELATIVE (r2 A1 amendment) ─────────────────────
    # r1's absolute bar (control_min >= 0.989 - delta) mistook the pooled F21 aggregate for a per-cell
    # ceiling: at 16-32K even the known-good clean.pt reaches only mk 0.325 / mv 0.55, so the bar was
    # unachievable (the E0-r1 INDETERMINATE_TRAINING; haste_v2_aaai_strengthening_directions §0 problem 1).
    # r2 (meta.control_bar.mode == 'ceiling_relative'): per counted cell, CI-lower(control - clean_ref)
    # >= -delta, counted iff mean(clean_ref[c]) >= COMPARATOR_FLOOR; >= min_counted_cells must be counted.
    # An unmet precondition (missing clean_ref arm / too few counted cells) -> control_pass=False with a
    # provenance reason (node-1 INDETERMINATE_TRAINING, never a crash at the end of a multi-hour run).
    control_min = min((_mean(arms["control"][c]) for c in rec), default=0.0)
    cbar = meta.get("control_bar") or {}
    if cbar.get("mode") == "ceiling_relative":
        delta = float(cbar.get("delta", th["delta_EARNED"]))
        min_counted = int(cbar.get("min_counted_cells", 4))
        cells_prov, counted = {}, []
        if "clean_ref" not in arms:
            control_pass = False
            control_prov = {"mode": "ceiling_relative", "reason": "clean_ref arm MISSING (run eval_e0_a8 "
                            "--clean-ref so the bar has its per-cell clean.pt reference)"}
        else:
            for c in rec:
                ceil = _mean(arms["clean_ref"][c])
                if ceil < COMPARATOR_FLOOR:
                    cells_prov[c] = {"clean_ref_em": round(ceil, 4), "counted": False}
                    continue
                lo, _, _ = paired_bootstrap_ci(arms["control"][c], arms["clean_ref"][c], seed=seed)
                counted.append(lo >= -delta)
                cells_prov[c] = {"clean_ref_em": round(ceil, 4), "control_em": round(_mean(arms["control"][c]), 4),
                                 "ci_lower": round(lo, 4), "counted": True}
            if len(counted) < min_counted:
                control_pass = False
                control_prov = {"mode": "ceiling_relative", "cells": cells_prov,
                                "reason": f"only {len(counted)} counted (clean_ref >= {COMPARATOR_FLOOR}) cells "
                                          f"< min_counted_cells {min_counted} — widen n / cells"}
            else:
                control_pass = all(counted)
                control_prov = {"mode": "ceiling_relative", "delta": delta, "cells": cells_prov}
    else:
        control_pass = control_min >= (CONTROL_TARGET - th["delta_EARNED"])
        control_prov = {"mode": "absolute", "target": CONTROL_TARGET}

    ocq = inter.get("on_corpus_query_probe_pass")
    if ocq is None:
        ocq = _mean(arms.get("on_corpus_query", {}).get("probe", [])) > OCQ_FLOOR
    return {
        "control_pass": bool(control_pass),
        "headline_parity_cells": hp,
        "bce_only_parity_cells": bce,
        "deid_cells": deid,
        "transfer_cells": transfer,
        "on_corpus_query_probe_pass": bool(ocq),
        "_provenance": {"control_min_em": round(control_min, 4), "comparator_floor": COMPARATOR_FLOOR,
                        "deid_base_floor": DEID_BASE_FLOOR, "transfer_win_point_min": tmin,
                        "control_bar": control_prov},
    }


def main():
    ap = argparse.ArgumentParser(description="assemble E0/A8 verdict input from per-trial EM arrays")
    ap.add_argument("--intermediate", required=True, help="normalized per-arm/per-cell/per-trial EM JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=FROZEN_META)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    inter = json.load(open(args.intermediate))
    meta = json.load(open(args.meta))
    res = assemble(inter, meta, seed=args.seed)
    if os.path.exists(args.out):
        raise SystemExit(f"output exists: {args.out} — no-clobber")
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("control_pass", "on_corpus_query_probe_pass", "_provenance")}, indent=2))
    print(f"wrote {args.out} (feed to: e0_a8_verdict.py --results {args.out})")


if __name__ == "__main__":
    main()
