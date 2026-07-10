"""earshot_voi — M7 EARSHOT: oracle value-of-information re-listening probe + critic interface (CPU).

Implements M-doc §2.7:
  - oracle_voi: per-segment VOI(c) = KL( p_restored_c || p_coarse ) — the answer-distribution KL
    (natural log) between the coarse pass with segment c restored to full fidelity and the plain
    coarse pass — plus the VOI ranking.
  - budget_curve: accuracy recovered vs fraction of segments restored (by any ranking), and the
    DRAFT ceiling gate: restoring the top-VOI 20% recovers >= 90% of full-fidelity accuracy
    -> "a ceiling exists" (the method's measured ceiling BEFORE training any critic).
  - relevance_vs_voi: rank correlation + the M7-reduces-to-D2 check — if Spearman >= 0.8 (DRAFT)
    relevance ~ VOI on this substrate and M7 folds into D2 (report, don't build).
  - Critic interface: featurize(segment coarse-state) + closed-form ridge train/predict with a
    correlation report ("can a critic find the VOI the oracle says exists?").
  - Synthetic generator with the doc's SIGNATURE DISSOCIATION: a relevant-but-REDUNDANT segment
    (high relevance, ~0 VOI — another segment/the coarse pass already carries the evidence) and a
    peripheral-but-answer-FLIPPING segment (low relevance, high VOI). Relevance is what
    SpeechPrune/AudioKV score; DECISION-IMPACT is what a budget should buy (§2.7).
  - run_oracle_voi_probe: the AQ-11b harness over (audio, q, segment) triple records (CPU path);
    the real-model pass is a GPU-gated stub with dispatch steps (50 items x 20 segments per doc).

Source doc: research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md §2.7.
ACTION_QUEUE: AQ-11b (M7 oracle-VOI probe).

STATUS:
  COMPLETE            — kl_divergence, oracle_voi, budget_curve, voi_ceiling_gate,
                        relevance_vs_voi, featurize, ridge_fit/ridge_predict/critic_report,
                        VOICase generators, run_oracle_voi_probe (record-level CPU harness).
  SKELETON-GPU-GATED  — run_oracle_voi_probe_gpu (dispatch steps in docstring; raises
                        NotImplementedError; transformers imported lazily inside, never at top).
  TODO-AT-DISPATCH    — AudioMarathon item selection (50 items), 20-segment splits, coarse-pass
                        config (Frame-pruned ~10% tokens), answer-distribution capture over the
                        MCQ option tokens.

Deviations from the doc math (documented):
  - The doc defines VOI(c) = E[KL(...)] as a critic-ESTIMATED expectation; oracle_voi computes
    the realized KL per (item, segment) — exactly the teacher/regression target the doc
    prescribes for distillation, so the oracle probe needs no expectation.
  - KL uses an epsilon floor (1e-12) on the reference distribution to keep the oracle target
    finite when the coarse pass assigns ~0 to an answer the restored pass revives.

Selftest (CPU, deterministic):
  cd /home/andbu/Documents/autoresearch/BASED/scripts && \
  /home/andbu/miniconda3/envs/ml/bin/python earshot_voi.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from mm_common import get_rng, run_selftests, softmax, spearman_corr

VOI_CEILING_RESTORE_FRAC_DRAFT = 0.20  # restore the top-VOI 20% of segments ...   [DRAFT, §2.7]
VOI_CEILING_RECOVER_FRAC_DRAFT = 0.90  # ... must recover >= 90% of full-fidelity accuracy
FOLD_INTO_D2_SPEARMAN_DRAFT = 0.80     # relevance ~ VOI -> M7 folds into D2       [DRAFT]
_EPS = 1e-12


# ------------------------------------------------------------------------------------------- KL
def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats. Zero p-entries contribute 0; q is floored at 1e-12 (see header)."""
    p_a = np.asarray(p, dtype=np.float64)
    q_a = np.asarray(q, dtype=np.float64)
    assert p_a.shape == q_a.shape and p_a.ndim == 1
    p_a = p_a / p_a.sum()
    q_a = np.clip(q_a / q_a.sum(), _EPS, None)
    mask = p_a > 0
    return float(np.sum(p_a[mask] * np.log(p_a[mask] / q_a[mask])))


def oracle_voi(p_coarse: np.ndarray, p_full_restored_per_segment: Sequence[np.ndarray]) -> Dict:
    """Per-segment oracle VOI = KL(p_restored_c || p_coarse), plus the descending ranking."""
    voi = np.array([kl_divergence(p_c, p_coarse) for p_c in p_full_restored_per_segment])
    return {"voi": voi, "ranking": [int(i) for i in np.argsort(-voi, kind="stable")]}


# ----------------------------------------------------------------------------------- budget curve
def budget_curve(
    voi_ranking: Sequence[int],
    restore_frac_grid: Sequence[float],
    accuracy_fn: Callable[[FrozenSet[int]], float],
) -> Dict:
    """Accuracy vs fraction restored: for each f, restore the top ceil(f*n) segments of the
    ranking and score accuracy_fn(restored_set). Works for any ranking (VOI, relevance, random)."""
    ranking = [int(i) for i in voi_ranking]
    n = len(ranking)
    fracs, ks, accs = [], [], []
    for f in restore_frac_grid:
        k = min(n, int(math.ceil(f * n))) if f > 0 else 0
        fracs.append(float(f))
        ks.append(k)
        accs.append(float(accuracy_fn(frozenset(ranking[:k]))))
    return {"frac": fracs, "k": ks, "acc": accs}


def voi_ceiling_gate(
    acc_at_frac: float,
    acc_full: float,
    restore_frac: float = VOI_CEILING_RESTORE_FRAC_DRAFT,
    recover_frac: float = VOI_CEILING_RECOVER_FRAC_DRAFT,
) -> Dict:
    """DRAFT gate: top-VOI `restore_frac` restoring >= `recover_frac` of full-fidelity accuracy
    means the ceiling exists (build the critic); otherwise the two-pass mechanism has no headroom
    at that budget and M7's ceiling is the reportable negative."""
    ceiling = bool(acc_full > 0 and acc_at_frac >= recover_frac * acc_full)
    return {
        "ceiling_exists": ceiling,
        "acc_at_frac": float(acc_at_frac),
        "acc_full": float(acc_full),
        "restore_frac": restore_frac,
        "recover_frac_DRAFT": recover_frac,
        "gate_line": f"top-VOI {restore_frac:.0%} recovers {acc_at_frac:.3f} vs full {acc_full:.3f} "
        f"(bar {recover_frac:.0%} DRAFT) -> {'CEILING EXISTS' if ceiling else 'NO HEADROOM'}",
    }


def relevance_vs_voi(
    relevance_scores: Sequence[float],
    voi: Sequence[float],
    fold_threshold: float = FOLD_INTO_D2_SPEARMAN_DRAFT,
) -> Dict:
    """Rank correlation + the M7-reduces-to-D2 check (Spearman >= 0.8 DRAFT -> fold into D2)."""
    rho = spearman_corr(relevance_scores, voi)
    fold = bool(np.isfinite(rho) and rho >= fold_threshold)
    return {
        "spearman": float(rho),
        "fold_into_d2": fold,
        "fold_threshold_DRAFT": fold_threshold,
        "message": (
            "relevance ~ VOI on this substrate -> fold into D2" if fold
            else "relevance and VOI dissociate -> decision-impact carries signal beyond relevance"
        ),
    }


# ---------------------------------------------------------------------------------------- critic
def featurize(segment_coarse_state: Mapping[str, float]) -> np.ndarray:
    """Critic input interface: a per-segment dict of scalar coarse-pass features -> vector
    (sorted-key order for determinism). At dispatch the real features are e.g. coarse-token
    count, mean coarse energy, local answer-entropy delta, query-similarity, segment position."""
    return np.array([float(segment_coarse_state[k]) for k in sorted(segment_coarse_state)])


def ridge_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Closed-form ridge with a bias column (bias regularized too — fine for the critic's use)."""
    X_a = np.asarray(X, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    Xb = np.hstack([X_a, np.ones((X_a.shape[0], 1))])
    d = Xb.shape[1]
    return np.linalg.solve(Xb.T @ Xb + l2 * np.eye(d), Xb.T @ y_a)


def ridge_predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    X_a = np.asarray(X, dtype=np.float64)
    return np.hstack([X_a, np.ones((X_a.shape[0], 1))]) @ w


def critic_report(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
    l2: float = 1.0,
) -> Dict:
    """Train the ridge critic and report held-out correlation with oracle VOI."""
    w = ridge_fit(X_train, y_train, l2=l2)
    pred = ridge_predict(w, X_test)
    yt = np.asarray(y_test, dtype=np.float64)
    pc = float(np.corrcoef(pred, yt)[0, 1]) if len(yt) > 1 else float("nan")
    return {"w": w, "pearson": pc, "spearman": float(spearman_corr(pred, yt)), "n_test": len(yt)}


# ----------------------------------------------------------------------------- synthetic substrate
@dataclass
class VOICase:
    """Evidence-group answer model: p(restored set R) = softmax(logit_base + sum of deltas of the
    groups legible at coarse OR carried by a restored segment). A group counts ONCE — that is the
    redundancy mechanism (restoring a segment whose groups are already legible changes nothing)."""

    logit_base: np.ndarray                # [K]
    group_deltas: Dict[str, np.ndarray]   # group -> [K]
    coarse_groups: Set[str]               # groups already legible at coarse fidelity
    segment_groups: List[Set[str]]        # per segment: groups restored at full fidelity
    relevance: np.ndarray                 # [n_seg] query-relevance scores (what SpeechPrune ranks)
    gold: int
    labels: Dict[str, int] = field(default_factory=dict)  # e.g. redundant/flipping segment ids

    @property
    def n_segments(self) -> int:
        return len(self.segment_groups)

    def p_of(self, restored: FrozenSet[int]) -> np.ndarray:
        groups = set(self.coarse_groups)
        for c in restored:
            groups |= self.segment_groups[c]
        logit = self.logit_base.copy()
        for g in groups:
            logit = logit + self.group_deltas[g]
        return softmax(logit)

    def p_coarse(self) -> np.ndarray:
        return self.p_of(frozenset())

    def p_restored_per_segment(self) -> List[np.ndarray]:
        return [self.p_of(frozenset([c])) for c in range(self.n_segments)]

    def accuracy_fn(self, restored: FrozenSet[int]) -> float:
        return float(int(np.argmax(self.p_of(restored))) == self.gold)


def synth_signature_case(n_segments: int = 10, seed: int = 0) -> VOICase:
    """The doc's signature dissociation (M-doc §2.7): segment A is relevant-but-REDUNDANT
    (relevance 0.9; its evidence group is already coarse-legible -> VOI exactly 0) and segment C
    is peripheral-but-answer-FLIPPING (relevance 0.1; a unique group whose delta flips the
    argmax to gold). Remaining segments carry small unique groups and mid relevance."""
    assert n_segments >= 3
    rng = get_rng(seed)
    K, gold = 4, 1
    logit_base = np.array([1.6, 0.0, -0.5, -1.0])  # coarse argmax = 0 (wrong)
    group_deltas: Dict[str, np.ndarray] = {
        "dup": np.array([0.5, 0.3, 0.0, 0.0]),          # legible at coarse AND carried by A
        "flip": np.array([-1.5, 3.0, 0.0, 0.0]),        # unique to C; flips argmax to gold
    }
    coarse_groups = {"dup"}
    seg_groups: List[Set[str]] = [set() for _ in range(n_segments)]
    relevance = np.empty(n_segments)
    a_id, c_id = 0, 1
    seg_groups[a_id] = {"dup"}
    relevance[a_id] = 0.9
    seg_groups[c_id] = {"flip"}
    relevance[c_id] = 0.1
    for c in range(n_segments):
        if c in (a_id, c_id):
            continue
        gname = f"minor{c}"
        group_deltas[gname] = rng.normal(0.0, 0.05, size=K)
        seg_groups[c] = {gname}
        relevance[c] = float(rng.uniform(0.2, 0.8))
    return VOICase(
        logit_base=logit_base,
        group_deltas=group_deltas,
        coarse_groups=coarse_groups,
        segment_groups=seg_groups,
        relevance=relevance,
        gold=gold,
        labels={"redundant": a_id, "flipping": c_id},
    )


def case_record(case: VOICase) -> Dict:
    """A VOICase as an AQ-11b probe record (the same shape the GPU pass must emit)."""
    return {
        "p_coarse": case.p_coarse(),
        "p_restored_per_segment": case.p_restored_per_segment(),
        "relevance": case.relevance,
        "accuracy_fn": case.accuracy_fn,
    }


# ------------------------------------------------------------------------------- AQ-11b harness
def run_oracle_voi_probe(
    records: Sequence[Dict],
    restore_frac_grid: Sequence[float] = (0.0, 0.1, 0.2, 0.4, 1.0),
) -> Dict:
    """The AQ-11b oracle-VOI probe over (audio, q, segment)-triple records (CPU path).

    Each record: p_coarse [K], p_restored_per_segment [n_seg, K], relevance [n_seg],
    accuracy_fn(frozenset) -> float. Computes per-item oracle VOI, aggregates VOI- and
    relevance-ranked budget curves, applies the DRAFT ceiling gate at 20%, and runs the
    fold-into-D2 check on pooled per-item Spearman."""
    curves_voi, curves_rel, spearmans = [], [], []
    acc_full: List[float] = []
    for rec in records:
        ov = oracle_voi(rec["p_coarse"], rec["p_restored_per_segment"])
        rel = np.asarray(rec["relevance"], dtype=np.float64)
        rel_ranking = [int(i) for i in np.argsort(-rel, kind="stable")]
        curves_voi.append(budget_curve(ov["ranking"], restore_frac_grid, rec["accuracy_fn"]))
        curves_rel.append(budget_curve(rel_ranking, restore_frac_grid, rec["accuracy_fn"]))
        spearmans.append(spearman_corr(rel, ov["voi"]))
        acc_full.append(float(rec["accuracy_fn"](frozenset(range(len(rel))))))
    mean_curve = lambda cs: [float(np.mean([c["acc"][i] for c in cs]))  # noqa: E731
                             for i in range(len(restore_frac_grid))]
    voi_acc, rel_acc = mean_curve(curves_voi), mean_curve(curves_rel)
    grid = [float(f) for f in restore_frac_grid]
    idx20 = grid.index(VOI_CEILING_RESTORE_FRAC_DRAFT) if VOI_CEILING_RESTORE_FRAC_DRAFT in grid else None
    full = float(np.mean(acc_full))
    gate = voi_ceiling_gate(voi_acc[idx20], full) if idx20 is not None else None
    mean_rho = float(np.mean(spearmans))
    return {
        "restore_frac_grid": grid,
        "acc_voi_ranked": voi_acc,
        "acc_relevance_ranked": rel_acc,
        "acc_full_fidelity": full,
        "ceiling_gate_DRAFT": gate,
        "fold_check": {  # the M7-reduces-to-D2 check on the mean per-item Spearman
            "spearman": mean_rho,
            "fold_into_d2": bool(mean_rho >= FOLD_INTO_D2_SPEARMAN_DRAFT),
            "fold_threshold_DRAFT": FOLD_INTO_D2_SPEARMAN_DRAFT,
        },
        "n_items": len(records),
    }


def run_oracle_voi_probe_gpu(*args, **kwargs) -> Dict:
    """SKELETON-GPU-GATED — the real AQ-11b pass. NOT runnable here (house GPU gate; a GPU
    experiment is LIVE on this machine; dispatch only after human sign-off).

    Dispatch steps (M-doc §2.7 probe, ~1 GPU-day):
      1. Lazy-import transformers INSIDE this function; load the Qwen2.5-Omni-3B Thinker only.
         No attentions needed (logits only), so sdpa is fine here — the eager-two-pass trap
         applies to mm_census extraction, not to this probe.
      2. 50 AudioMarathon items x 20 uniform segments per item. Coarse pass: Frame-pruned ~10%
         audio tokens -> record p_coarse over the MCQ option letters (first-answer-token logits
         renormalized over the option tokens).
      3. Per segment c: one pass with c restored to full fidelity (coarse elsewhere) ->
         p_restored_c. That is 50 x 21 forward passes total.
      4. Relevance arm: score the same segments with a SpeechPrune/AudioKV-style relevance
         ranker (or mm_census retrieval-head mass) for the fold-into-D2 comparison.
      5. Emit records shaped like case_record() and feed run_oracle_voi_probe. Freeze the DRAFT
         thresholds first (git + chmod 444 + sha256). The ceiling number is reportable either way.
    """
    raise NotImplementedError("GPU-gated AQ-11b wiring — see docstring for dispatch steps.")


# --------------------------------------------------------------------------------------- selftests
def _t_kl_correct() -> None:
    assert abs(kl_divergence([0.5, 0.5], [0.25, 0.75]) - 0.5 * math.log(4.0 / 3.0)) < 1e-12
    assert kl_divergence([0.3, 0.7], [0.3, 0.7]) == 0.0  # zero VOI for identical distributions
    assert abs(kl_divergence([1.0, 0.0], [0.5, 0.5]) - math.log(2.0)) < 1e-12
    # eps floor keeps the oracle target finite when the reference zeroes an answer
    assert np.isfinite(kl_divergence([0.5, 0.5], [1.0, 0.0]))


def _t_dissociation() -> None:
    case = synth_signature_case(n_segments=10, seed=1)
    rec = case_record(case)
    ov = oracle_voi(rec["p_coarse"], rec["p_restored_per_segment"])
    a_id, c_id = case.labels["redundant"], case.labels["flipping"]
    assert ov["voi"][a_id] < 1e-12, ov["voi"][a_id]          # redundant: ~0 VOI despite relevance 0.9
    assert ov["voi"][c_id] == max(ov["voi"]), ov["voi"]      # flipping: top VOI despite relevance 0.1
    assert ov["ranking"][0] == c_id
    rel_ranking = list(np.argsort(-case.relevance))
    assert rel_ranking[0] == a_id and rel_ranking.index(c_id) == len(rel_ranking) - 1
    r = relevance_vs_voi(case.relevance, ov["voi"])
    assert r["spearman"] < 0.5 and not r["fold_into_d2"], r


def _t_budget_curve() -> None:
    records = [case_record(synth_signature_case(n_segments=10, seed=s)) for s in range(10)]
    rep = run_oracle_voi_probe(records, restore_frac_grid=(0.0, 0.2, 1.0))
    i20 = rep["restore_frac_grid"].index(0.2)
    assert rep["acc_full_fidelity"] >= 0.999  # the flip group is decisive under full restore
    assert rep["acc_voi_ranked"][i20] >= 0.9 * rep["acc_full_fidelity"], rep["acc_voi_ranked"]
    assert rep["ceiling_gate_DRAFT"]["ceiling_exists"]
    assert rep["acc_relevance_ranked"][i20] < 0.6, rep["acc_relevance_ranked"]
    assert rep["acc_voi_ranked"][0] == 0.0  # coarse pass alone is wrong by construction


def _t_fold_check() -> None:
    case = synth_signature_case(n_segments=12, seed=3)
    ov = oracle_voi(case.p_coarse(), case.p_restored_per_segment())
    relevance_is_voi = 2.0 * ov["voi"] + 1.0  # a substrate where relevance IS (monotone in) VOI
    r = relevance_vs_voi(relevance_is_voi, ov["voi"])
    assert r["fold_into_d2"] and r["spearman"] >= 0.99, r
    assert "fold into D2" in r["message"]


def _t_critic_learns() -> None:
    rng = get_rng(5)
    n, d = 400, 5
    X = rng.normal(size=(n, d))
    w_true = np.array([1.2, -0.8, 0.5, 0.0, 0.3])
    y = np.log1p(np.exp(X @ w_true)) + 0.1 * rng.normal(size=n)  # VOI-like nonneg target + noise
    r = critic_report(X[:300], y[:300], X[300:], y[300:], l2=1.0)
    assert r["pearson"] >= 0.6 and r["spearman"] >= 0.6, (r["pearson"], r["spearman"])
    # featurize determinism: sorted-key order
    f = featurize({"b_energy": 2.0, "a_relevance": 1.0, "c_pos": 3.0})
    assert np.allclose(f, [1.0, 2.0, 3.0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftests(
            [
                ("v1_kl_correct", _t_kl_correct),
                ("v2_dissociation", _t_dissociation),
                ("v3_budget_curve", _t_budget_curve),
                ("v4_fold_check", _t_fold_check),
                ("v5_critic_learns", _t_critic_learns),
            ],
            "earshot_voi",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
