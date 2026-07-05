#!/usr/bin/env python3
"""
O2/W2 statistics — consumes per-trial EM arrays from eval_icae_baseline.py and applies the pre-registered
THREE-WAY decision rule (ratified `per REV_2026-06-22_03_o2-learned-compression-baseline__methods__r3`).

Per ADMISSIBLE ICAE arm (gate_admissible=true), HASTE `learned` vs that arm, δ=0.05 EM, pooled over seeds:
  d_i = EM_haste(i) − EM_icae(i);  Δ = mean(d);  95% paired-bootstrap CI [Δ_lo, Δ_hi];
  Holm-corrected exact paired McNemar over the family of admissible arms.

  1. HASTE CLEARS (in its favour)  ⟺  McNemar rejects (Holm) AND learned_better AND  Δ_lo > δ
  2. ICAE MATCHES → reframe (DEC5) ⟺  ICAE wins (Δ_hi < 0)  OR  [Δ_lo, Δ_hi] ⊂ (−δ, +δ)   (TOST equivalence)
  3. INDETERMINATE (underpowered) ⟺  any other case (CI straddles δ)  → triggers the N=512 / more-trials path
                                       (NOT a HASTE win)

Overall W2 verdict (binding = worst-for-HASTE admissible arm):
  • W2 cleared in HASTE's favour  iff EVERY admissible arm → HASTE CLEARS.
  • Reframe toward "learned compression"  iff any admissible arm → ICAE MATCHES.
  • Indeterminate (run N=512)  iff no arm matches but some arm is indeterminate.
Inadmissible arms (failed AE-fidelity gate) are reported but EXCLUDED from the verdict.

Usage:  python scripts/analyze_o2_icae.py [--in paper_results_o2_icae_panel.json] [--boot 10000]
"""

import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICAE_ARMS = ["standard", "supervised"]
REGISTERED_SEEDS = {"42", "137", "2024"}
DELTA_EM = 0.05
BOOT_SEED = 20260622
N_BOOT = 10000


def pooled(by_seed, key, field):
    out = []
    for s in sorted(by_seed, key=int):
        out.extend(by_seed[s][key][field])
    return np.array(out)


def pooled_full_ctx(by_seed):
    out = []
    for s in sorted(by_seed, key=int):
        out.extend(by_seed[s]["_full_context_niah_em"])
    return np.array(out)


def exact_mcnemar(a, b):
    """Exact paired McNemar (binomial) on binary arrays; direction>0 ⇒ a beats b on net discordants."""
    a = a.astype(int); b = b.astype(int)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0, 0, 0, 0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail), n01, n10, (n10 - n01)


def holm(pvals, alpha=0.05):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; prior = True
    for rank, (name, p) in enumerate(items):
        thr = alpha / (m - rank)
        rej = (p <= thr) and prior
        prior = rej
        out[name] = {"p": p, "holm_threshold": thr, "reject": rej}
    return out


def paired_bootstrap_ci(d, rng, n_boot=N_BOOT, ci=0.95):
    """95% paired-bootstrap CI on the mean per-trial EM delta d_i (resampling trials)."""
    n = len(d)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = d[idx].mean()
    lo = float(np.percentile(means, (1 - ci) / 2 * 100))
    hi = float(np.percentile(means, (1 + ci) / 2 * 100))
    return lo, hi


def classify(reject, learned_better, lo, hi, delta):
    """The pre-registered three-way rule for one arm."""
    if reject and learned_better and lo > delta:
        return "HASTE_CLEARS"
    if hi < 0 or (lo > -delta and hi < delta):     # ICAE wins OR interval wholly within ±delta
        return "ICAE_MATCHES"
    return "INDETERMINATE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="paper_results_o2_icae_panel.json")
    ap.add_argument("--out", default="paper_results_o2_icae_stats.json")
    ap.add_argument("--boot", type=int, default=N_BOOT, help="paired-bootstrap resamples for the CI")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data = json.load(open(os.path.join(ROOT, args.inp)))
    by_seed = data["by_seed"]
    gates = data.get("gates", {})
    rng = np.random.default_rng(BOOT_SEED)

    haste_em = pooled(by_seed, "haste_learned", "per_trial_em")
    full_ctx = pooled_full_ctx(by_seed)
    n_trials = len(haste_em)

    present_arms = [a for a in ICAE_ARMS if f"icae_{a}" in by_seed[sorted(by_seed)[0]]]
    admissible = [a for a in present_arms if gates.get(a, {}).get("gate_admissible", False)]

    # ---- per-arm summary + McNemar (family = admissible arms) ----
    summary, mcnemar_raw, detail = {}, {}, {}
    for arm in present_arms:
        em = pooled(by_seed, f"icae_{arm}", "per_trial_em")
        summary[arm] = {
            "em_pooled": round(float(em.mean()), 4),
            "exceeds_full_context": bool(em.mean() > full_ctx.mean()),
            "gate_admissible": gates.get(arm, {}).get("gate_admissible", False),
            "needle_recover_mean": round(float(np.mean(pooled(by_seed, f"icae_{arm}", "per_trial_needle_recover"))), 4)
            if "per_trial_needle_recover" in by_seed[sorted(by_seed)[0]][f"icae_{arm}"] else None,
        }
    for arm in admissible:
        comp = pooled(by_seed, f"icae_{arm}", "per_trial_em")
        p, n01, n10, direction = exact_mcnemar(haste_em, comp)
        mcnemar_raw[arm] = p
        detail[arm] = {"p_raw": p, "haste_wins_discordant": n10, "icae_wins_discordant": n01,
                       "haste_better": direction > 0}
    holm_res = holm(mcnemar_raw) if mcnemar_raw else {}

    # ---- three-way classification per admissible arm ----
    arm_verdicts = {}
    for arm in admissible:
        comp = pooled(by_seed, f"icae_{arm}", "per_trial_em")
        d = (haste_em - comp).astype(float)
        delta_mean = float(d.mean())
        lo, hi = paired_bootstrap_ci(d, rng, n_boot=args.boot)
        reject = holm_res[arm]["reject"]
        learned_better = detail[arm]["haste_better"]
        verdict = classify(reject, learned_better, lo, hi, DELTA_EM)
        detail[arm].update(holm_res[arm])
        arm_verdicts[arm] = {
            "delta_mean_em": round(delta_mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "mcnemar_reject_holm": bool(reject), "haste_better": bool(learned_better),
            "verdict": verdict,
        }

    # ---- overall W2 verdict (binding = worst-for-HASTE admissible arm) ----
    seeds_ok = set(by_seed.keys()) == REGISTERED_SEEDS
    full_n = data["_meta"].get("niah_per_cell") == 10
    both_arms = set(admissible) == set(ICAE_ARMS)
    is_complete = seeds_ok and full_n and both_arms and len(admissible) == len(present_arms)

    vlist = [arm_verdicts[a]["verdict"] for a in admissible]
    if not admissible:
        overall = "NO_ADMISSIBLE_ARM"
    elif any(v == "ICAE_MATCHES" for v in vlist):
        overall = "REFRAME_TOWARD_LEARNED_COMPRESSION"
    elif all(v == "HASTE_CLEARS" for v in vlist):
        overall = "W2_CLEARED_IN_HASTE_FAVOUR"
    else:
        overall = "INDETERMINATE_RUN_N512"

    diagnostic_only = not is_complete
    verdict = {
        "diagnostic_only": diagnostic_only,
        "overall": ("DIAGNOSTIC ONLY — incomplete run; no W2 verdict computed." if diagnostic_only else overall),
        "overall_raw": overall,
        "completeness": {"seeds_ok": seeds_ok, "full_n": full_n, "both_arms_admissible": both_arms,
                         "present_arms": present_arms, "admissible_arms": admissible},
        "per_arm": arm_verdicts,
        "delta_em": DELTA_EM, "n_trials_pooled": int(n_trials),
        "haste_em_pooled": round(float(haste_em.mean()), 4),
        "full_context_em_pooled": round(float(full_ctx.mean()), 4),
        "binding_arm": (min(admissible, key=lambda a: arm_verdicts[a]["delta_mean_em"]) if admissible else None),
    }

    out = {"verdict": verdict, "per_arm_summary": summary, "mcnemar_family_holm": detail,
           "gates": gates,
           "_meta": {"source": args.inp, "ratified_by": data["_meta"].get("ratified_by"),
                     "boot_seed": BOOT_SEED, "n_boot": args.boot,
                     "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown"}}

    if (diagnostic_only or args.inp.endswith("_SMOKE.json")) and args.out == "paper_results_o2_icae_stats.json":
        args.out = "paper_results_o2_icae_stats_SMOKE.json"
    out_path = os.path.join(ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")
    json.dump(out, open(out_path, "w"), indent=2)

    # console
    print(f"\n=== O2 ICAE vs HASTE  (n_trials pooled={n_trials}, HASTE EM={verdict['haste_em_pooled']}, "
          f"full-ctx EM={verdict['full_context_em_pooled']}) ===")
    for arm in present_arms:
        s = summary[arm]
        adm = "ADMISSIBLE" if s["gate_admissible"] else "INADMISSIBLE(gate fail)"
        print(f"  icae_{arm:<11} EM={s['em_pooled']:.3f}  recover={s['needle_recover_mean']}  {adm}")
    for arm, v in arm_verdicts.items():
        print(f"  -> icae_{arm:<11} Δ={v['delta_mean_em']:+.3f} CI={v['ci95']} "
              f"McNemar_reject={v['mcnemar_reject_holm']}  => {v['verdict']}")
    print(f"\n*** W2 overall: {verdict['overall']} ***")
    if diagnostic_only:
        print(f"    (diagnostic only — completeness {verdict['completeness']})")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
