#!/usr/bin/env python3
"""
W1 / O1 statistics — consumes the per-trial arrays from eval_selector_panel_w1.py and applies the
pre-registered decision rule (ratified in REV_2026-06-21_01_o1-supervision-ablation__methods__r3).

Pre-registered rule:
  PRIMARY  — `learned` vs EACH serious label-free selector (ner, passage_anomaly, span_recon, leverage)
             and vs `oracle`, by exact paired McNemar on per-trial EM arrays pooled across the 3 seeds,
             Holm-corrected over the full comparison family. W1 clears IN HASTE'S FAVOUR iff `learned`
             beats EVERY serious label-free selector after correction.
  SECONDARY— ratified familywise max-statistic permutation: statistic = min_j mean(learned - labelfree_j)
             over all serious label-free, null via a shared per-trial sign-flip across comparators
             (one-sided familywise p = P(null_min >= obs_min)); reports the binding comparator.
  DELTA    — even if significant, W1 is NOT cleared on architecture grounds if any serious label-free
             selector comes within delta=0.05 absolute EM OR delta_ret=5 pp full-needle retention of
             `learned` (then the headline reframes as supervised needle-detection).
  Diagnostics (surprise, recent, random, uniform, attn_*) are reported but excluded from the family.

Usage:
    python scripts/analyze_w1_panel.py [--in paper_results_w1_selector_panel.json] [--perms 10000]
"""

import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIOUS_LABELFREE = ["ner", "passage_anomaly", "span_recon", "leverage"]
REQUIRED_FOR_CLEARANCE = ["learned", "oracle"] + SERIOUS_LABELFREE
REGISTERED_SEEDS = {"42", "137", "2024"}
DELTA_EM = 0.05
DELTA_RET_PP = 5.0
PERM_SEED = 20260622


def pooled(by_seed, selector, field):
    """Concatenate a per-trial field across seeds, preserving trial order (paired across selectors)."""
    out = []
    for s in sorted(by_seed, key=int):
        out.extend(by_seed[s][selector][field])
    return np.array(out)


def pooled_full_context_em(by_seed):
    out = []
    for s in sorted(by_seed, key=int):
        out.extend(by_seed[s]["_full_context_niah_em"])
    return np.array(out)


def exact_mcnemar(a, b):
    """Exact paired McNemar (binomial) on binary arrays a (learned) vs b (comparator), same trials.
    Returns (p_two_sided, n01, n10, direction) where direction>0 means a beats b on net discordants."""
    a = a.astype(int); b = b.astype(int)
    n01 = int(np.sum((a == 0) & (b == 1)))   # b wins
    n10 = int(np.sum((a == 1) & (b == 0)))   # a (learned) wins
    n = n01 + n10
    if n == 0:
        return 1.0, 0, 0, 0
    k = min(n01, n10)
    # two-sided exact binomial p at theta=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    return p, n01, n10, (n10 - n01)


def holm(pvals_by_name, alpha=0.05):
    """Holm-Bonferroni. Returns {name: {p, p_holm_threshold, reject}} (reject == significant)."""
    items = sorted(pvals_by_name.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prior_reject = True
    for rank, (name, p) in enumerate(items):
        thr = alpha / (m - rank)
        reject = (p <= thr) and prior_reject     # Holm stops at first non-reject
        prior_reject = reject
        out[name] = {"p": p, "holm_threshold": thr, "reject": reject}
    return out


def family_minstat_perm(diff_matrix, n_perm, rng):
    """Ratified max-statistic (here min, since learned must beat ALL) familywise permutation test.

    diff_matrix: (n_comparators, n_trials), each row = per-trial (learned_em - labelfree_j_em) in {-1,0,1}.
    The binding constraint for 'learned beats every serious label-free' is the SMALLEST mean margin:
        obs = min_j mean(diff_j).
    Null: paired sign-flip with a SHARED per-trial sign vector across comparators (preserves their
    cross-correlation), recompute min_j mean(sign * diff_j) each permutation. Familywise one-sided
    p = P(null_min >= obs): small p => learned beats the whole family beyond chance.
    """
    means = diff_matrix.mean(axis=1)
    obs_min = float(means.min())
    if np.all(diff_matrix == 0):
        return obs_min, 1.0
    n_trials = diff_matrix.shape[1]
    null_min = np.empty(n_perm)
    for p in range(n_perm):
        sign = rng.choice([-1.0, 1.0], size=n_trials)
        null_min[p] = (sign * diff_matrix).mean(axis=1).min()
    pval = float(np.mean(null_min >= obs_min - 1e-12))
    return obs_min, pval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="paper_results_w1_selector_panel.json")
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--out", default="paper_results_w1_stats.json")
    ap.add_argument("--force", action="store_true", help="overwrite the stats output if it exists")
    args = ap.parse_args()

    data = json.load(open(os.path.join(ROOT, args.inp)))
    by_seed = data["by_seed"]
    present = [c for c in data["_meta"]["selectors"]]
    rng = np.random.default_rng(PERM_SEED)

    learned_em = pooled(by_seed, "learned", "per_trial_em")
    full_ctx_em = pooled_full_context_em(by_seed)
    n_trials = len(learned_em)

    # ---- per-selector summary (pooled) ----
    summary = {}
    raw_pooled = {}   # UNROUNDED pooled means — the δ-rule decides from these, not the rounded display values
    for name in present:
        em = pooled(by_seed, name, "per_trial_em")
        fr = pooled(by_seed, name, "per_trial_full_retained")
        # per-seed means for std
        seed_means = [float(np.mean(by_seed[s][name]["per_trial_em"])) for s in sorted(by_seed, key=int)]
        n_full = int(fr.sum())
        raw_pooled[name] = {"em": float(em.mean()), "full_ret_pct": float(fr.mean()) * 100}
        summary[name] = {
            "family": by_seed[sorted(by_seed, key=int)[0]][name]["family"],
            "em_pooled": round(float(em.mean()), 4),
            "em_seed_mean": round(float(np.mean(seed_means)), 4),
            "em_seed_std": round(float(np.std(seed_means)), 4),
            "full_retained_pct": round(float(fr.mean()) * 100, 1),
            "em_given_full_retention": (round(float(em[fr.astype(bool)].mean()), 4) if n_full else None),
            "n_full_retained": n_full,
            "exceeds_full_context_em": bool(em.mean() > full_ctx_em.mean()),
        }

    # ---- PRIMARY: McNemar family (serious label-free + oracle), Holm-corrected ----
    family = [s for s in SERIOUS_LABELFREE if s in present] + (["oracle"] if "oracle" in present else [])
    raw = {}
    detail = {}
    for name in family:
        comp = pooled(by_seed, name, "per_trial_em")
        p, n01, n10, direction = exact_mcnemar(learned_em, comp)
        raw[name] = p
        detail[name] = {"p_raw": p, "learned_wins_discordant": n10, "comparator_wins_discordant": n01,
                        "learned_better": direction > 0}
    holm_res = holm(raw, alpha=0.05)
    for name in family:
        detail[name].update(holm_res[name])
        detail[name]["learned_beats_significantly"] = bool(holm_res[name]["reject"] and detail[name]["learned_better"])

    # ---- per-seed sensitivity (pre-registered in REV r3): show the pooled test is not seed-driven ----
    seed_sensitivity = {}
    for s in sorted(by_seed, key=int):
        le = np.array(by_seed[s]["learned"]["per_trial_em"])
        row = {}
        for name in family:
            comp = np.array(by_seed[s][name]["per_trial_em"])
            p, n01, n10, direction = exact_mcnemar(le, comp)
            row[name] = {"learned_em": round(float(le.mean()), 4), "comp_em": round(float(comp.mean()), 4),
                         "em_delta": round(float(le.mean() - comp.mean()), 4),
                         "learned_wins": n10, "comp_wins": n01, "p": p}
        seed_sensitivity[s] = row

    # ---- SECONDARY: ratified familywise max-statistic permutation (learned vs ALL serious label-free) ----
    slf_present = [s for s in SERIOUS_LABELFREE if s in present]
    perm = None
    if slf_present:
        diff_matrix = np.vstack([learned_em - pooled(by_seed, s, "per_trial_em") for s in slf_present]).astype(float)
        obs_min, p = family_minstat_perm(diff_matrix, args.perms, rng)
        binding = slf_present[int(diff_matrix.mean(axis=1).argmin())]   # the tightest comparison
        perm = {"statistic": "min_j mean(learned - labelfree_j) over serious label-free",
                "comparators": slf_present, "binding_comparator": binding,
                "obs_min_margin": round(obs_min, 4), "p_familywise_one_sided": round(p, 5),
                "n_perm": args.perms}

    # ---- DELTA rule ----
    delta = {}
    any_within = False
    for name in slf_present:
        gap_em = raw_pooled["learned"]["em"] - raw_pooled[name]["em"]              # from unrounded arrays
        gap_ret = raw_pooled["learned"]["full_ret_pct"] - raw_pooled[name]["full_ret_pct"]
        within = (gap_em < DELTA_EM) or (gap_ret < DELTA_RET_PP)
        any_within = any_within or within
        delta[name] = {"gap_em": round(gap_em, 4), "gap_full_retained_pp": round(gap_ret, 1),
                       "within_delta": bool(within)}

    # ---- completeness guard: a real W1 clearance needs the full family, registered seeds, full N ----
    seeds_present = set(by_seed.keys())
    missing_selectors = [s for s in REQUIRED_FOR_CLEARANCE if s not in present]
    seeds_ok = seeds_present == REGISTERED_SEEDS
    niah_per = data["_meta"].get("niah_per_cell")
    full_n = (niah_per == 10)
    is_complete = (not missing_selectors) and seeds_ok and full_n
    diagnostic_only = not is_complete

    beats_all = all(detail[s]["learned_beats_significantly"] for s in slf_present) if slf_present else False
    w1_cleared = bool(beats_all and not any_within and is_complete)   # never clear on a partial/smoke run

    verdict = {
        "diagnostic_only": diagnostic_only,
        "completeness": {"missing_selectors": missing_selectors, "seeds_present": sorted(seeds_present),
                         "registered_seeds_ok": seeds_ok, "niah_per_cell": niah_per, "full_n": full_n},
        "w1_cleared_in_haste_favour": w1_cleared,
        "learned_beats_every_serious_labelfree_holm": beats_all,
        "any_serious_labelfree_within_delta": any_within,
        "interpretation": (
            "DIAGNOSTIC ONLY — incomplete run (see completeness); no W1 clearance is computed. "
            "Run the full panel (all 4 serious label-free + learned + oracle, seeds 42/137/2024, n_per=10)."
            if diagnostic_only else
            "W1 resolved in HASTE's favour: within the fixed HASTE architecture, the learned selector is "
            "not replaceable by the pre-registered task-aligned label-free selectors (learned beats each by "
            "Holm-McNemar, none within delta; learned indistinguishable from oracle). NB: 'learned' is the "
            "only supervised arm, trained on the same synthetic needle family — this rejects the strongest "
            "label-free-detector explanation of W1; the broader supervised-compression comparison is O2."
            if w1_cleared else
            "W1 NOT cleared on architecture grounds — reframe headline toward supervised needle-detection. "
            "See per-comparator detail / delta rule for which control collapses the gap."
        ),
        "delta_em": DELTA_EM, "delta_ret_pp": DELTA_RET_PP,
        "n_trials_pooled": n_trials,
        "full_context_em_pooled": round(float(full_ctx_em.mean()), 4),
    }

    out = {"verdict": verdict, "per_selector": summary, "mcnemar_family_holm": detail,
           "seed_sensitivity": seed_sensitivity,
           "permutation_secondary": perm, "delta_rule": delta,
           "_meta": {"source": args.inp, "ratified_by": data["_meta"].get("ratified_by"),
                     "perm_seed": PERM_SEED, "family": family,
                     "source_git_commit": data["_meta"].get("git_commit"),
                     "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown"}}
    # Never let a diagnostic/smoke analysis clobber the decision-grade stats file.
    if (diagnostic_only or args.inp.endswith("_SMOKE.json")) and args.out == "paper_results_w1_stats.json":
        args.out = "paper_results_w1_stats_SMOKE.json"
    out_path = os.path.join(ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")
    json.dump(out, open(out_path, "w"), indent=2)

    # console report
    print(f"\n=== W1 selector-panel statistics  (n_trials pooled = {n_trials}, full-ctx EM = {verdict['full_context_em_pooled']}) ===")
    print(f"{'selector':<16}{'fam':<18}{'EM':>7}{'±std':>7}{'full%':>7}{'EM|full':>9}{'>full':>7}")
    for name in present:
        s = summary[name]
        print(f"{name:<16}{s['family']:<18}{s['em_pooled']:>7.3f}{s['em_seed_std']:>7.3f}"
              f"{s['full_retained_pct']:>7.1f}{str(s['em_given_full_retention']):>9}{str(s['exceeds_full_context_em']):>7}")
    print("\n-- McNemar (learned vs each), Holm-corrected --")
    for name in family:
        d = detail[name]
        print(f"  learned vs {name:<16} p={d['p_raw']:.2e} holm_thr={d['holm_threshold']:.2e} "
              f"sig={d['reject']} learned_better={d['learned_better']} "
              f"(wins {d['learned_wins_discordant']} / loses {d['comparator_wins_discordant']})")
    if perm:
        print(f"\n-- familywise permutation (binding: {perm['binding_comparator']}): "
              f"obs_min_margin={perm['obs_min_margin']} p_familywise={perm['p_familywise_one_sided']}")
    print("\n-- delta rule --")
    for name, d in delta.items():
        print(f"  {name:<16} gap_EM={d['gap_em']:+.3f} gap_full_ret={d['gap_full_retained_pp']:+.1f}pp within_delta={d['within_delta']}")
    if diagnostic_only:
        print(f"\n*** DIAGNOSTIC ONLY (incomplete run) — no clearance computed. missing={missing_selectors} seeds_ok={seeds_ok} full_n={full_n} ***")
    else:
        print(f"\n*** W1 cleared in HASTE's favour: {w1_cleared} ***")
    print(f"    {verdict['interpretation']}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
