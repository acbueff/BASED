#!/usr/bin/env python3
"""
O11 statistics — consumes the per-trial arrays from `eval_selector_panel_w1.py --o11`
(paper_results_o11_selector_panel.json) and applies the pre-registered O11 decision rule
(ratified `ship` per REV_2026-06-24_09_o11-generic-supervision-control__methods__r2).

This is a SEPARATE entrypoint that imports the F21 primitives from analyze_w1_panel.py and
writes its own file (paper_results_o11_stats.json). It NEVER edits analyze_w1_panel.py or
paper_results_w1_stats.json, and it does NOT add the generic arm to SERIOUS_LABELFREE /
REQUIRED_FOR_CLEARANCE — so the ratified F21 verdict is byte-unchanged (REQ §5).

Decision rule (REQ §4) — equivalence is a POSITIVE claim, never failure-to-reject. Pooled per-trial
EM/retention arrays across the trial seeds present (paired). Let, for a generic arm:
  A = learned significantly beats generic            (exact paired McNemar, learned-better, p<0.05)
  notB = EM-difference CI ⊂ ±Δ_EM  AND  full-needle-retention-gap CI ⊂ ±Δ_ret
         (paired-bootstrap 95% CIs — a TOST; BOTH metrics, an AND, intentionally stricter than F21's OR)
  gen_beats_lf      = generic significantly beats the BEST serious label-free arm (McNemar)
  gen_equiv_lf      = (EM_generic − EM_best_labelfree) CI ⊂ ±Δ_EM   (positive equivalence to label-free)
  gates_ok          = §3(v) val-AUC ≫ chance  AND  §3(vi) needle-blind vs EM-best label-free  AND  hash_ok
  hash_ok           = the train-audit JSON's checkpoint sha == the panel-loaded scorer sha (provenance bind)
Buckets (provably exhaustive; every train-JSON-dependent verdict is hash-bound → INDETERMINATE on mismatch):
  PARITY             = ¬A ∧ notB ∧ overlap_present ∧ hash_ok ∧ (FA-label enrichment < ACCIDENTAL_ENRICH_MAX)
                                                          → supervision interchangeable (architecture-effect)
  ACCIDENTAL_DETECTOR= ¬A ∧ notB ∧ overlap_present ∧ hash_ok ∧ (FA-label enrichment ≥ ACCIDENTAL_ENRICH_MAX)
                                                          → parity reached via a needle-correlated generic target (NOT architecture)
  FAILURE            = A ∧ ¬notB ∧ ¬gen_beats_lf ∧ gen_equiv_lf ∧ gates_ok
                                                          → needle-specific supervision load-bearing (F21+O11 close W1)
  INDETERMINATE      = everything else (incl. missing overlap evidence / enrichment, hash mismatch, gates unknown)
Concordance: the headline bucket must be stable across the 3 TRIAL seeds (REQ §4) AND, if the s137/s2024
arms are present, across the 3 TRAINING seeds (REQ §6); any flip → INDETERMINATE / "seed-sensitive".

Usage:
    python scripts/analyze_o11_panel.py [--in paper_results_o11_selector_panel.json]
        [--boot 10000] [--out paper_results_o11_stats.json]
"""

import argparse
import json
import os

import numpy as np

# Import the F21 primitives + constants UNCHANGED (do not redefine them — REQ §5).
from analyze_w1_panel import (  # noqa: E402  (sibling module, same dir)
    ROOT, SERIOUS_LABELFREE, DELTA_EM, DELTA_RET_PP, PERM_SEED, REGISTERED_SEEDS,
    pooled, exact_mcnemar, family_minstat_perm,
)

GENERIC_PRIMARY = "learned_generic"                       # s42 headline arm
GENERIC_ANNEX = ["learned_generic_s137", "learned_generic_s2024"]   # training-seed robustness (REQ §6)
VAL_AUC_FLOOR = 0.55                                      # §3(v): a FAILURE requires the head actually fit its target
# §3(vii) accidental-detector threshold: a PARITY is "clean architecture-effect" only if the FA TRAINING
# label was needle-INDEPENDENT. ner_proxy_enrichment = (ner-proxy rate among FA-positive tokens) / (base
# ner-proxy rate); enrichment >= this flags the generic target as a soft needle detector → ACCIDENTAL_DETECTOR.
# NB: this threshold is a METHODS-design parameter (conservative default; raw enrichment is reported so
# methods can re-ratify). Eval needle-overlap CANNOT gate PARITY — a parity arm retains needles by necessity.
ACCIDENTAL_ENRICH_MAX = 2.0


def paired_boot_ci_diff(a, b, n_boot, rng, alpha=0.05):
    """Paired-bootstrap CI of mean(a) − mean(b) (a, b are paired per-trial arrays)."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def _ci_within(lo, hi, margin):
    return (lo >= -margin) and (hi <= margin)


def decide(bss, gen_name, present, n_boot, gates, perm_rng):
    """Apply the §4 rule for one generic arm over the by_seed SUBSET `bss` (paired). Returns a dict."""
    learned_em = pooled(bss, "learned", "per_trial_em").astype(float)
    gen_em = pooled(bss, gen_name, "per_trial_em").astype(float)
    learned_ret = pooled(bss, "learned", "per_trial_full_retained").astype(float) * 100.0
    gen_ret = pooled(bss, gen_name, "per_trial_full_retained").astype(float) * 100.0
    slf = [s for s in SERIOUS_LABELFREE if s in present]
    boot_rng = np.random.default_rng(PERM_SEED)

    # --- A: learned significantly beats generic (learned = operand a → direction>0 = learned wins) ---
    pA, n01, n10, dirA = exact_mcnemar(learned_em, gen_em)
    A = bool((pA < 0.05) and (dirA > 0))

    # --- notB: positive equivalence to learned on BOTH EM and retention (paired-bootstrap TOST) ---
    em_pt, em_lo, em_hi = paired_boot_ci_diff(learned_em, gen_em, n_boot, boot_rng)
    em_equiv = _ci_within(em_lo, em_hi, DELTA_EM)
    ret_pt, ret_lo, ret_hi = paired_boot_ci_diff(learned_ret, gen_ret, n_boot, boot_rng)
    ret_equiv = _ci_within(ret_lo, ret_hi, DELTA_RET_PP)
    notB = bool(em_equiv and ret_equiv)

    # --- vs the BEST serious label-free arm (highest pooled EM = most conservative) ---
    best_lf, lf_block = None, None
    if slf:
        best_lf = max(slf, key=lambda s: float(pooled(bss, s, "per_trial_em").mean()))
        lf_em = pooled(bss, best_lf, "per_trial_em").astype(float)
        pC, c01, c10, dirC = exact_mcnemar(gen_em, lf_em)        # gen = operand a → dir>0 = gen beats lf
        gen_beats_lf = bool((pC < 0.05) and (dirC > 0))
        d_pt, d_lo, d_hi = paired_boot_ci_diff(gen_em, lf_em, n_boot, boot_rng)
        gen_equiv_lf = _ci_within(d_lo, d_hi, DELTA_EM)
        # secondary: does generic beat the WHOLE label-free family? (min-stat permutation; reported only)
        diff_matrix = np.vstack([gen_em - pooled(bss, s, "per_trial_em").astype(float) for s in slf])
        obs_min, p_fam = family_minstat_perm(diff_matrix, 2000, perm_rng)
        lf_block = {"best_label_free": best_lf, "best_lf_em": round(float(lf_em.mean()), 4),
                    "mcnemar_p": pC, "gen_wins": c10, "lf_wins": c01, "gen_beats_lf": gen_beats_lf,
                    "gen_minus_lf_ci": [round(d_pt, 4), round(d_lo, 4), round(d_hi, 4)],
                    "gen_equiv_best_lf": gen_equiv_lf,
                    "family_minstat_obs": round(obs_min, 4), "family_minstat_p": round(p_fam, 5)}
    else:
        gen_beats_lf, gen_equiv_lf = False, False

    gates_ok = bool(gates.get("val_auc") is not None and gates["val_auc"] >= VAL_AUC_FLOOR
                    and gates.get("gen_needle_blind") is True and gates.get("hash_ok") is True)

    # --- exhaustive bucket ---
    overlap_present = gates.get("overlap_gate_present")
    enrich = gates.get("label_needle_enrichment")
    hash_ok = gates.get("hash_ok")
    if (not A) and notB:
        # Clean architecture-effect PARITY requires: the eval needle-overlap evidence PRESENT (so we can
        # characterize the arm), the FA TRAINING label needle-INDEPENDENT (§3(vii) enrichment < threshold),
        # AND the training-label audit hash-bound to the panel-loaded scorer (hash_ok) — else the enrichment
        # is read from a mismatched checkpoint and cannot license a decision-grade verdict. Eval needle-
        # overlap CANNOT gate PARITY (a parity arm retains needles by necessity); the discriminator is the
        # training-label enrichment. Fail-closed → INDETERMINATE on any missing/mismatched evidence.
        if not overlap_present or enrich is None or hash_ok is not True:
            bucket = "INDETERMINATE"
        elif enrich >= ACCIDENTAL_ENRICH_MAX:
            bucket = "ACCIDENTAL_DETECTOR"
        else:
            bucket = "PARITY"
    elif A and (not notB) and (not gen_beats_lf) and gen_equiv_lf and gates_ok:
        bucket = "FAILURE"
    else:
        bucket = "INDETERMINATE"

    return {
        "bucket": bucket,
        "n_trials": int(len(gen_em)),
        "em": {"learned": round(float(learned_em.mean()), 4), "generic": round(float(gen_em.mean()), 4)},
        "full_ret_pct": {"learned": round(float(learned_ret.mean()), 1), "generic": round(float(gen_ret.mean()), 1)},
        "A_learned_beats_generic": {"value": A, "mcnemar_p": pA, "learned_wins": n10, "generic_wins": n01},
        "notB_equivalent_to_learned": {"value": notB,
                                       "em_diff_ci": [round(em_pt, 4), round(em_lo, 4), round(em_hi, 4)],
                                       "em_equiv": em_equiv,
                                       "ret_diff_pp_ci": [round(ret_pt, 1), round(ret_lo, 1), round(ret_hi, 1)],
                                       "ret_equiv": ret_equiv, "delta_em": DELTA_EM, "delta_ret_pp": DELTA_RET_PP},
        "vs_label_free": lf_block,
        "gates": {"val_auc": gates.get("val_auc"), "val_auc_floor": VAL_AUC_FLOOR,
                  "gen_needle_blind": gates.get("gen_needle_blind"), "hash_ok": gates.get("hash_ok"),
                  "overlap_gate_present": gates.get("overlap_gate_present"),
                  "label_needle_enrichment": gates.get("label_needle_enrichment"),
                  "accidental_enrich_max": ACCIDENTAL_ENRICH_MAX, "best_lf_arm": gates.get("best_lf_arm"),
                  "gen_recall_pct": gates.get("gen_recall_pct"), "best_lf_recall_pct": gates.get("best_lf_recall_pct"),
                  "family_max_recall_pct": gates.get("family_max_recall_pct"),
                  "gen_full_ret_pct": gates.get("gen_full_ret_pct"), "best_lf_full_ret_pct": gates.get("best_lf_full_ret_pct"),
                  "family_max_full_ret_pct": gates.get("family_max_full_ret_pct"),
                  "gates_ok": gates_ok},
    }


def gates_for(bss, gen_name, present, train_json, scorer_ckpts):
    """§3(v) val-AUC learnability floor + §3(vi) eval-time needle-overlap gate + checkpoint-identity
    cross-check — all FAIL-CLOSED. Distinguishes 'needle-blind' from 'didn't learn' and 'accidental
    detector'. (code REV_…_10: the needle-overlap gate must use per-trial recall, not just mean full-
    retention, and the val-AUC must come from the SAME checkpoint the panel loaded.)"""
    val_auc, train_sha = None, None
    if train_json and os.path.exists(train_json):
        try:
            tj = json.load(open(train_json))
            val_auc = tj.get("learnability_floor", {}).get("val_auc")
            train_sha = tj.get("checkpoint_sha256")
        except Exception:
            val_auc, train_sha = None, None
    # Hash cross-check (MAJOR, REV_…_10): the val-AUC gate must come from the SAME checkpoint the panel
    # actually loaded for this arm; a stale/mismatched train JSON must NOT license a FAILURE.
    label_enrich = None
    if train_json and os.path.exists(train_json):
        try:
            label_enrich = json.load(open(train_json)).get("label_audit", {}).get("ner_proxy_enrichment")
        except Exception:
            label_enrich = None
    panel_sha = (scorer_ckpts or {}).get(gen_name, {}).get("sha256")
    hash_ok = bool(train_sha is not None and panel_sha is not None and train_sha == panel_sha)

    slf = [s for s in SERIOUS_LABELFREE if s in present]
    # Gate the needle-overlap against the SAME EM-best label-free arm the equivalence leg uses (REV_…_10 r2
    # MAJOR), not the family max; report the family max separately as a diagnostic.
    best_lf = max(slf, key=lambda s: float(pooled(bss, s, "per_trial_em").mean())) if slf else None

    def _ret(name):
        return pooled(bss, name, "per_trial_full_retained").astype(float).mean() * 100.0
    gen_ret = _ret(gen_name)
    lf_ret = _ret(best_lf) if best_lf else 0.0
    lf_ret_fmax = max((_ret(s) for s in slf), default=0.0)
    # §3(vi) needle-overlap: per-trial recall (fraction of needle TOKENS the generic selector retained).
    # FAIL-CLOSED: if the panel did not persist per_trial_retention_frac, the overlap gate is UNKNOWN.
    try:
        def _rec(name):
            return pooled(bss, name, "per_trial_retention_frac").astype(float).mean() * 100.0
        gen_rec = _rec(gen_name)
        lf_rec = _rec(best_lf) if best_lf else 0.0
        lf_rec_fmax = max((_rec(s) for s in slf), default=0.0)
        overlap_present = True
    except Exception:
        gen_rec, lf_rec, lf_rec_fmax, overlap_present = None, None, None, False
    gen_needle_blind = (None if not overlap_present
                        else bool(gen_ret <= lf_ret + DELTA_RET_PP and gen_rec <= lf_rec + DELTA_RET_PP))
    return {"val_auc": val_auc, "hash_ok": hash_ok, "train_sha": train_sha, "panel_sha": panel_sha,
            "label_needle_enrichment": label_enrich, "best_lf_arm": best_lf,
            "gen_needle_blind": gen_needle_blind, "overlap_gate_present": overlap_present,
            "gen_full_ret_pct": round(float(gen_ret), 1), "best_lf_full_ret_pct": round(float(lf_ret), 1),
            "family_max_full_ret_pct": round(float(lf_ret_fmax), 1),
            "gen_recall_pct": (round(float(gen_rec), 1) if gen_rec is not None else None),
            "best_lf_recall_pct": (round(float(lf_rec), 1) if lf_rec is not None else None),
            "family_max_recall_pct": (round(float(lf_rec_fmax), 1) if lf_rec_fmax is not None else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="paper_results_o11_selector_panel.json")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default="paper_results_o11_stats.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data = json.load(open(os.path.join(ROOT, args.inp)))
    by_seed = data["by_seed"]
    present = list(data["_meta"]["selectors"])
    perm_rng = np.random.default_rng(PERM_SEED)

    if GENERIC_PRIMARY not in present:
        raise SystemExit(f"primary generic arm '{GENERIC_PRIMARY}' not in panel selectors {present} — "
                         f"run eval_selector_panel_w1.py --o11 first")
    if "learned" not in present:
        raise SystemExit("'learned' arm missing — cannot form the parity comparison")

    seeds_present = sorted(by_seed.keys(), key=int)
    scorer_ckpts = data["_meta"].get("scorer_ckpts", {})
    def train_json(tag):
        return os.path.join(ROOT, f"o11_generic_selector_train_s{tag}.json")
    train_json_primary = train_json("42")

    # ---- completeness guard (BLOCKER, REV_…_10): a DECISION-GRADE O11 headline (PARITY/FAILURE) requires
    # the FULL ratified run — registered trial seeds {42,137,2024}, niah_per==10, and ALL required selectors
    # (learned + the serious label-free family + learned_generic + BOTH training-seed annex arms). Otherwise
    # the headline is forced INDETERMINATE and the output is routed to a DIAGNOSTIC file. ----
    REQUIRED = ["learned"] + SERIOUS_LABELFREE + [GENERIC_PRIMARY] + GENERIC_ANNEX
    missing = [s for s in REQUIRED if s not in present]
    seeds_ok = set(by_seed.keys()) == REGISTERED_SEEDS
    niah_per = data["_meta"].get("niah_per_cell")
    full_n = (niah_per == 10)
    is_complete = (not missing) and seeds_ok and full_n

    # ---- primary arm (s42): pooled decision + per-TRIAL-seed concordance (REQ §4) ----
    gates_primary = gates_for(by_seed, GENERIC_PRIMARY, present, train_json_primary, scorer_ckpts)
    pooled_primary = decide(by_seed, GENERIC_PRIMARY, present, args.boot, gates_primary, perm_rng)
    per_trial_seed = {}
    for s in seeds_present:
        bss = {s: by_seed[s]}
        per_trial_seed[s] = decide(bss, GENERIC_PRIMARY, present, args.boot,
                                   gates_for(bss, GENERIC_PRIMARY, present, train_json_primary, scorer_ckpts), perm_rng)["bucket"]
    # The POOLED headline bucket must itself be reproduced by every trial seed — not merely that the
    # single-seed buckets agree with one another (at ~50 trials they are typically all INDETERMINATE).
    # Including pooled_primary's bucket in the set catches a pooled PARITY/FAILURE that no seed supports.
    trial_seed_concordant = (len(per_trial_seed) >= 1
                             and len(set(list(per_trial_seed.values()) + [pooled_primary["bucket"]])) == 1)

    # ---- training-seed annex (s137/s2024): pooled bucket per arm + concordance (REQ §6) ----
    training_seed = {GENERIC_PRIMARY: pooled_primary["bucket"]}
    for arm, seed_tag in [(GENERIC_ANNEX[0], "137"), (GENERIC_ANNEX[1], "2024")]:
        if arm in present:
            g = gates_for(by_seed, arm, present, train_json(seed_tag), scorer_ckpts)
            training_seed[arm] = decide(by_seed, arm, present, args.boot, g, perm_rng)["bucket"]
    annex_present = [a for a in GENERIC_ANNEX if a in present]
    training_seed_concordant = (len(set(training_seed.values())) == 1) if len(training_seed) > 1 else None

    # ---- final headline: downgrade to INDETERMINATE on any seed flip OR an incomplete run ----
    headline = pooled_primary["bucket"]
    downgrade = []
    if not trial_seed_concordant:
        downgrade.append("trial-seed-sensitive")
    if training_seed_concordant is False:
        downgrade.append("training-seed-sensitive")
    if not is_complete:
        downgrade.append(f"incomplete-run(missing={missing}, seeds_ok={seeds_ok}, niah_per={niah_per})")
    if downgrade and headline != "INDETERMINATE":
        headline = "INDETERMINATE"

    # Surface the §3(vii) FA-target character (kinship/position/enrichment) as part of the REPORTED result
    # (methods REV_2026-06-25_01 §5: report it, don't hide it). Read from the primary arm's train JSON.
    fa_char = {}
    if os.path.exists(train_json_primary):
        try:
            _tj = json.load(open(train_json_primary)); _la = _tj.get("label_audit", {})
            fa_char = {"fa_window": _tj.get("fa_window"),
                       "spearman_fa_vs_attn_h2o": _la.get("spearman_fa_vs_attn_h2o"),
                       "spearman_fa_vs_position": _la.get("spearman_fa_vs_position"),
                       "ner_proxy_enrichment": _la.get("ner_proxy_enrichment"),
                       "fa_vs_attn_h2o_topp_iou": _la.get("fa_vs_attn_h2o_topp_iou")}
        except Exception:
            fa_char = {}

    interp = {
        "PARITY": ("Supervision interchangeable: a SIP-style generic future-attention supervised head reaches "
                   "`learned` parity within "
                   "the fixed HASTE architecture → the architecture-effect reading (the supervision-vs-"
                   "architecture claim MOVES but survives). Certified clean because the FA TRAINING label is "
                   "needle-INDEPENDENT (§3(vii) ner-proxy enrichment < threshold) and hash-bound to the "
                   "panel-loaded scorer; a needle-correlated label yields ACCIDENTAL_DETECTOR instead. Eval "
                   "needle-overlap is reported as diagnostic characterization only (a parity arm retains "
                   "needles by necessity, so it cannot discriminate clean parity from an accidental detector)."),
        "FAILURE": ("WITHIN-HASTE SIP REPLICATION (scoped per methods REV_2026-06-25_01): a SIP-style generic "
                    "future-attention (attention-received) supervised target does NOT substitute for needle-"
                    "specific supervision — the generic head behaves like the label-free arms (equivalent to "
                    "the best label-free arm; needle-blind; yet it fit its generic target), REPLICATING SIP "
                    "(L5) inside the HASTE architecture. SCOPE: this does NOT show that NO generic supervised "
                    "target substitutes — the FA target is ~0.93-correlated with attn_h2o (a known-failing F21 "
                    "heuristic), so the failure is largely PREDICTED; the broad 'generic supervision' claim is "
                    "reserved for a mechanistically-disjoint target or O2 (see verdict.scope)."),
        "ACCIDENTAL_DETECTOR": ("The generic head reaches learned-EM parity, but its FA TRAINING label is "
                    "needle-correlated (§3(vii) ner-proxy enrichment ≥ threshold) — parity is achieved by an "
                    "accidental needle detector, NOT by interchangeable supervision. A controlled-confound "
                    "finding, explicitly NOT an architecture-effect result."),
        "INDETERMINATE": ("Inconclusive: the generic arm is neither equivalent-to-learned nor "
                          "equivalent-to-best-label-free (or a §3 gate failed, or a seed flipped). Generic "
                          "supervision helps but does not substitute; reported honestly, no overclaim."),
    }[headline]

    verdict = {
        "o11_headline_bucket": headline,
        "downgrade_reasons": downgrade,
        "interpretation": interp,
        "primary_arm": GENERIC_PRIMARY,
        "trial_seed_buckets": per_trial_seed, "trial_seed_concordant": trial_seed_concordant,
        "training_seed_buckets": training_seed, "training_seed_concordant": training_seed_concordant,
        "training_seeds_present": annex_present,
        "is_complete": is_complete,
        "completeness": {"missing_selectors": missing, "registered_seeds_ok": seeds_ok,
                         "niah_per_cell": niah_per, "full_n": full_n, "required_selectors": REQUIRED},
        "delta_em": DELTA_EM, "delta_ret_pp": DELTA_RET_PP, "n_boot": args.boot,
        "note": ("O11 extends F21; it does NOT recompute or alter the F21 verdict. Equivalence claims are "
                 "paired-bootstrap TOST (CI within ±delta), never failure-to-reject. Buckets are exhaustive."),
        "scope": ("Claim SCOPED to C-c (methods REV_2026-06-25_01, revise→accepted): 'a SIP-style generic "
                  "future-attention/attention-received target does not substitute for needle-specific "
                  "supervision' — a within-HASTE replication of SIP. NOT 'no generic supervision substitutes' "
                  "(reserved for a mechanistically-disjoint target or O2). val-AUC is the §3(v) learnability "
                  "(head-fit) gate, NOT importance evidence. FA normalization = fixed-window W (all-future "
                  "/(C-1-i) DROPPED as a positional artifact); W pre-registered (=128), not NIAH-tuned."),
        "fa_target_character": fa_char,
    }

    out = {"o11_verdict": verdict, "primary_pooled": pooled_primary,
           "training_seed_arms": {a: decide(by_seed, a, present, args.boot,
                                            gates_for(by_seed, a, present, train_json(t), scorer_ckpts), perm_rng)
                                  for a, t in [(GENERIC_ANNEX[0], "137"), (GENERIC_ANNEX[1], "2024")] if a in present},
           "_meta": {"source": args.inp, "ratified_by": data["_meta"].get("ratified_by"),
                     "source_git_commit": data["_meta"].get("git_commit"),
                     "scorer_ckpts": data["_meta"].get("scorer_ckpts"),
                     "clean_scorer_sha256": data["_meta"].get("clean_scorer_sha256"),
                     "git_commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip() or "unknown",
                     "guard": "F21 stats untouched: this script never writes paper_results_w1_stats.json "
                              "and never edits SERIOUS_LABELFREE/REQUIRED_FOR_CLEARANCE."}}

    # Never let a partial/smoke run clobber the decision-grade stats file (BLOCKER, REV_…_10).
    if (args.inp.endswith("_SMOKE.json") or not is_complete) and args.out == "paper_results_o11_stats.json":
        args.out = "paper_results_o11_stats_DIAGNOSTIC.json"
    out_path = os.path.join(ROOT, args.out)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"output exists: {out_path} — pass --force to overwrite")
    json.dump(out, open(out_path, "w"), indent=2)

    print(f"\n=== O11 generic-supervision control ===")
    print(f"primary arm: {GENERIC_PRIMARY}   EM gen={pooled_primary['em']['generic']} vs learned={pooled_primary['em']['learned']}")
    print(f"  A(learned>gen)={pooled_primary['A_learned_beats_generic']['value']}  "
          f"notB(equiv-to-learned)={pooled_primary['notB_equivalent_to_learned']['value']}  "
          f"gates_ok={pooled_primary['gates']['gates_ok']}")
    if pooled_primary["vs_label_free"]:
        lf = pooled_primary["vs_label_free"]
        print(f"  vs best label-free ({lf['best_label_free']}): gen_beats_lf={lf['gen_beats_lf']} "
              f"gen_equiv_lf={lf['gen_equiv_best_lf']}")
    print(f"  trial-seed buckets={per_trial_seed} concordant={trial_seed_concordant}")
    print(f"  training-seed buckets={training_seed} concordant={training_seed_concordant}")
    print(f"\n*** O11 headline: {headline}" + (f"  (downgraded: {downgrade})" if downgrade else "") + " ***")
    print(f"    {interp}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
