"""av_arbiter — M4 AV-ARBITER: cost-aware submodular cross-modal token-budget arbitration (CPU).

Implements M-doc §2.4.2:
  - Atoms i = (time_bin, modality, resolution) with token cost kappa_i and embedding zeta_i.
  - Facility-location objective  F(S) = sum_j u_j(q) * max_{i in S} sim(zeta_i, zeta_j)
    with query weights  u_j = softmax_j(<zeta_j, psi(q)> / T)   (query_weights).
  - cost_scaled_greedy: argmax dF/kappa under sum kappa <= B, plus the standard
    best-single-atom comparison (the (1-1/e)/2 ~ 0.316 knapsack guarantee);
    brute_force_opt for small instances.
  - Redundancy handling is emergent: synchronized AV atoms share high cross-modal sim in a
    shared event-embedding space, so greedy never pays twice for the same event, while an
    off-screen (audio-only) event is covered by nothing visual and must be kept in audio.
  - oracle_allocation_probe: the AQ-11a harness — {audio-only, video-only, uniform 50/50,
    arbiter, oracle-modality} at matched token budget on an accuracy-proxy callable; emits the
    DRAFT kill line "oracle <= uniform + 2 pts -> M4 dead" (M-doc §2.4.3).
  - wrong_query_selection_shift: u_j under a shuffled query must change selections.

Source doc: research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md §2.4
(mechanism + math §2.4.2; gates/kill §2.4.3).
ACTION_QUEUE: AQ-11a (M4 oracle-allocation probe).

STATUS:
  COMPLETE            — Atom, query_weights, sim_matrix, facility_location_value,
                        cost_scaled_greedy (with modality caps), brute_force_opt,
                        oracle_allocation_probe, wrong_query_selection_shift, synth generators.
  TODO-AT-DISPATCH    — run_cgav_probe_gpu: real AQ-11a wiring (100 CG-AV-Counting items on a
                        frozen Qwen2.5-Omni-3B; atom embeddings from CLAP/SigLIP or the M3
                        scanner; gold-evidence modality from the CG-AV clue annotations;
                        accuracy proxy = answer correctness at matched total token budget).
                        Raises NotImplementedError with the dispatch steps.

Deviations from the doc math (documented):
  - sim is cosine CLIPPED AT 0 (sim+ = max(0, cos)). Raw cosine can be negative, which breaks
    monotone submodularity of F; clipping preserves it exactly (coverage never decreases) and
    changes nothing for the doc's intended nonneg-similarity regime.
  - "uniform 50/50" and the single-modality arms run the SAME greedy with per-modality spend
    caps and a shared coverage state (a fair budget-split baseline, not two blind runs).

Selftest (CPU, deterministic):
  cd /home/andbu/Documents/autoresearch/BASED/scripts && \
  /home/andbu/miniconda3/envs/ml/bin/python av_arbiter.py --selftest
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mm_common import get_rng, run_selftests, softmax

KILL_MARGIN_PTS_DRAFT = 2.0  # oracle <= uniform + 2 accuracy points -> M4 dead  [DRAFT, §2.4.3]
DEFAULT_TEMPERATURE = 0.1


# ------------------------------------------------------------------------------------------ atoms
@dataclass
class Atom:
    """One budget atom: (time_bin, modality, resolution) with token cost and unit embedding."""

    atom_id: int
    time_bin: int
    modality: str  # 'a' | 'v'
    cost: float = 1.0  # kappa_i, in tokens (audio ~ 25 tok/s bins; video ~ 8x that per §2.4.2)
    resolution: str = "base"
    emb: Optional[np.ndarray] = None  # zeta_i, unit-norm


def _emb_matrix(atoms: Sequence[Atom]) -> np.ndarray:
    z = np.stack([np.asarray(a.emb, dtype=np.float64) for a in atoms])
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def sim_matrix(atoms: Sequence[Atom]) -> np.ndarray:
    """Pairwise sim+ = max(0, cosine) — clipped to keep F monotone submodular (see header)."""
    z = _emb_matrix(atoms)
    return np.clip(z @ z.T, 0.0, None)


def query_weights(
    atoms: Sequence[Atom], psi_q: np.ndarray, temperature: float = DEFAULT_TEMPERATURE
) -> np.ndarray:
    """u_j = softmax_j(<zeta_j, psi(q)> / T) — query-relevance weights over coverage targets."""
    z = _emb_matrix(atoms)
    q = np.asarray(psi_q, dtype=np.float64)
    return softmax(z @ q / max(temperature, 1e-9))


def facility_location_value(
    selected: Sequence[int], sim: np.ndarray, u: np.ndarray
) -> float:
    """F(S) = sum_j u_j * max(0, max_{i in S} sim[i, j]);  F(empty) = 0."""
    sel = list(selected)
    if not sel:
        return 0.0
    return float(u @ sim[sel].max(axis=0))


# ---------------------------------------------------------------------------------------- greedy
def cost_scaled_greedy(
    atoms: Sequence[Atom],
    budget: float,
    u: np.ndarray,
    sim: Optional[np.ndarray] = None,
    modality_caps: Optional[Dict[str, float]] = None,
) -> Dict:
    """Knapsack greedy: repeatedly pick argmax dF/kappa among affordable atoms, then return the
    better of {greedy set, best single affordable atom} (the classic guarantee-restoring fix:
    max(greedy, best-single) >= (1-1/e)/2 * OPT for monotone submodular F under a knapsack).

    modality_caps: optional per-modality spend limits (e.g. {'a': B/2, 'v': B/2} = uniform 50/50,
    {'a': B, 'v': 0} = audio-only) — a shared coverage state across modalities either way.
    Respects sum kappa <= budget exactly. Returns selected ids, value, cost, per-step log.
    """
    S = sim if sim is not None else sim_matrix(atoms)
    n = len(atoms)
    assert S.shape == (n, n) and len(u) == n
    caps = dict(modality_caps) if modality_caps else None
    spent_mod: Dict[str, float] = {}
    cov = np.zeros(n)
    selected: List[int] = []
    cost = 0.0
    steps: List[Dict] = []
    remaining = set(range(n))
    while True:
        best_i, best_ratio, best_gain = -1, 0.0, 0.0
        for i in remaining:
            k = atoms[i].cost
            if cost + k > budget + 1e-12:
                continue
            if caps is not None:
                m = atoms[i].modality
                if spent_mod.get(m, 0.0) + k > caps.get(m, 0.0) + 1e-12:
                    continue
            gain = float(u @ np.clip(S[i] - cov, 0.0, None))
            ratio = gain / max(k, 1e-12)
            if gain > 1e-15 and ratio > best_ratio:
                best_i, best_ratio, best_gain = i, ratio, gain
        if best_i < 0:
            break
        selected.append(best_i)
        remaining.discard(best_i)
        cov = np.maximum(cov, S[best_i])
        cost += atoms[best_i].cost
        m = atoms[best_i].modality
        spent_mod[m] = spent_mod.get(m, 0.0) + atoms[best_i].cost
        steps.append({"atom_id": best_i, "gain": best_gain, "ratio": best_ratio, "cost": cost})
    value = facility_location_value(selected, S, u)
    # best-single-atom comparison (only among atoms feasible under budget AND caps)
    best_single, best_single_val = -1, 0.0
    for i in range(n):
        k = atoms[i].cost
        if k > budget + 1e-12:
            continue
        if caps is not None and k > caps.get(atoms[i].modality, 0.0) + 1e-12:
            continue
        v = facility_location_value([i], S, u)
        if v > best_single_val:
            best_single, best_single_val = i, v
    if best_single >= 0 and best_single_val > value:
        return {
            "selected": [best_single],
            "value": best_single_val,
            "cost": atoms[best_single].cost,
            "arm": "best_single",
            "steps": steps,
        }
    return {"selected": selected, "value": value, "cost": cost, "arm": "greedy", "steps": steps}


def brute_force_opt(
    atoms: Sequence[Atom], budget: float, u: np.ndarray, sim: Optional[np.ndarray] = None
) -> Dict:
    """Exact optimum by subset enumeration — tests only (n <= 15)."""
    n = len(atoms)
    assert n <= 15, "brute force capped at 15 atoms"
    S = sim if sim is not None else sim_matrix(atoms)
    best_val, best_set = 0.0, []
    for r in range(1, n + 1):
        for comb in combinations(range(n), r):
            if sum(atoms[i].cost for i in comb) > budget + 1e-12:
                continue
            v = facility_location_value(list(comb), S, u)
            if v > best_val:
                best_val, best_set = v, list(comb)
    return {"selected": best_set, "value": best_val}


# ------------------------------------------------------------------------------ AQ-11a harness
def oracle_allocation_probe(
    items: Sequence[Dict],
    kill_margin_pts: float = KILL_MARGIN_PTS_DRAFT,
) -> Dict:
    """The AQ-11a probe harness (M-doc §2.4.3): five arms at matched token budget.

    Each item dict: atoms (Sequence[Atom]), psi_q (query embedding), budget (float),
    gold_modality ('a' | 'v' | 'both'), accuracy_fn (callable(item, selected_ids) -> float in
    [0,1]), optional temperature. Arms:
      audio_only / video_only — greedy with the full budget capped to one modality;
      uniform      — greedy with caps {a: B/2, v: B/2} (shared coverage state);
      arbiter      — cost_scaled_greedy over all atoms (the method);
      oracle       — budget to the gold-evidence modality (max of the two single-modality arms
                     when gold_modality == 'both').
    Emits the DRAFT kill line: oracle <= uniform + 2 pts -> modality arbitration has no headroom
    on this family and M4 dies (threshold DRAFT; freeze before any GPU run).
    """
    per_arm: Dict[str, List[float]] = {k: [] for k in
                                       ("audio_only", "video_only", "uniform", "arbiter", "oracle")}
    for it in items:
        atoms, psi_q, B = it["atoms"], it["psi_q"], float(it["budget"])
        acc_fn: Callable[[Dict, Sequence[int]], float] = it["accuracy_fn"]
        temp = float(it.get("temperature", DEFAULT_TEMPERATURE))
        S = sim_matrix(atoms)
        u = query_weights(atoms, psi_q, temp)
        sel = {
            "audio_only": cost_scaled_greedy(atoms, B, u, S, {"a": B, "v": 0.0}),
            "video_only": cost_scaled_greedy(atoms, B, u, S, {"a": 0.0, "v": B}),
            "uniform": cost_scaled_greedy(atoms, B, u, S, {"a": B / 2, "v": B / 2}),
            "arbiter": cost_scaled_greedy(atoms, B, u, S),
        }
        accs = {k: float(acc_fn(it, v["selected"])) for k, v in sel.items()}
        gm = it.get("gold_modality", "both")
        if gm == "a":
            accs["oracle"] = accs["audio_only"]
        elif gm == "v":
            accs["oracle"] = accs["video_only"]
        else:  # evidence duplicated / unknown: the best single-modality allocation
            accs["oracle"] = max(accs["audio_only"], accs["video_only"])
        for k in per_arm:
            per_arm[k].append(accs[k])
    means = {k: float(np.mean(v)) for k, v in per_arm.items()}
    headroom = means["oracle"] - means["uniform"]
    kill = headroom <= kill_margin_pts / 100.0
    return {
        "arm_means": means,
        "per_item": per_arm,
        "oracle_minus_uniform": headroom,
        "kill": kill,
        "kill_line_DRAFT": (
            f"oracle-modality - uniform = {headroom * 100:+.1f} pts; kill iff <= "
            f"+{kill_margin_pts:g} pts (DRAFT) -> {'M4 DEAD on this family' if kill else 'headroom exists'}"
        ),
        "n_items": len(items),
    }


def wrong_query_selection_shift(
    atoms: Sequence[Atom],
    budget: float,
    psi_q: np.ndarray,
    psi_q_wrong: np.ndarray,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Dict:
    """Wrong-query hook: u under a shuffled query must CHANGE selections (else the arbiter is a
    query-blind salience scheduler — the same artifact class the census's wrong_query_control
    guards against). Reports Jaccard overlap and the fraction of the matched selection changed."""
    S = sim_matrix(atoms)
    sel_q = set(cost_scaled_greedy(atoms, budget, query_weights(atoms, psi_q, temperature), S)["selected"])
    sel_w = set(
        cost_scaled_greedy(atoms, budget, query_weights(atoms, psi_q_wrong, temperature), S)["selected"]
    )
    inter, union = len(sel_q & sel_w), len(sel_q | sel_w)
    return {
        "selected_q": sorted(sel_q),
        "selected_qwrong": sorted(sel_w),
        "jaccard": (inter / union) if union else 1.0,
        "changed_frac": 1.0 - inter / max(len(sel_q), 1),
    }


# ---------------------------------------------------------------- GPU-gated real-probe stub
def run_cgav_probe_gpu(*args, **kwargs) -> Dict:
    """TODO-AT-DISPATCH — real AQ-11a run. GPU-gated (human sign-off; a GPU job may be live).

    Dispatch steps: (1) 100 CG-AV-Counting items (gold-evidence modality from clue annotations);
    (2) atoms = 2 s time-bins x {audio @25 tok/s, video @2 fps x 196 tok/frame}; embeddings from
    CLAP/SigLIP (or the M3 scanner student); (3) accuracy proxy = frozen Qwen2.5-Omni-3B answer
    correctness given only the selected atoms' tokens at matched total budget; (4) feed items to
    oracle_allocation_probe; freeze KILL_MARGIN_PTS_DRAFT first. Lazy-import transformers inside.
    """
    raise NotImplementedError("GPU-gated AQ-11a wiring — see docstring for dispatch steps.")


# ------------------------------------------------------------------------------- synth fixtures
def synth_instance(
    n_atoms: int, d: int, seed: int, cost_choices: Sequence[float] = (1.0, 2.0)
) -> Tuple[List[Atom], np.ndarray]:
    """Random instance: unit embeddings, random costs/modalities, random query. Returns (atoms, u)."""
    rng = get_rng(seed)
    atoms = []
    for i in range(n_atoms):
        z = rng.normal(size=d)
        atoms.append(
            Atom(
                atom_id=i,
                time_bin=i // 2,
                modality="a" if rng.uniform() < 0.5 else "v",
                cost=float(rng.choice(np.asarray(cost_choices))),
                emb=z / np.linalg.norm(z),
            )
        )
    psi = rng.normal(size=d)
    return atoms, query_weights(atoms, psi / np.linalg.norm(psi))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


# --------------------------------------------------------------------------------------- selftests
def _t_submodularity_spot() -> None:
    rng = get_rng(10)
    checked = 0
    while checked < 100:
        atoms, u = synth_instance(12, 16, seed=int(rng.integers(1_000_000)))
        S = sim_matrix(atoms)
        big = list(rng.choice(12, size=int(rng.integers(3, 8)), replace=False))
        small = [x for x in big if rng.uniform() < 0.5]
        rest = [i for i in range(12) if i not in big]
        if not rest:
            continue
        i = int(rng.choice(rest))
        gain_small = facility_location_value(small + [i], S, u) - facility_location_value(small, S, u)
        gain_big = facility_location_value(big + [i], S, u) - facility_location_value(big, S, u)
        assert gain_small >= gain_big - 1e-9, (gain_small, gain_big)
        checked += 1


def _t_greedy_near_opt() -> None:
    ratios = []
    for k in range(20):
        rng = get_rng(100 + k)
        n = int(rng.integers(6, 11))
        atoms, u = synth_instance(n, 12, seed=200 + k, cost_choices=(0.5, 1.0, 1.5, 2.0))
        total = sum(a.cost for a in atoms)
        budget = float(rng.uniform(0.3, 0.5)) * total
        S = sim_matrix(atoms)
        g = cost_scaled_greedy(atoms, budget, u, S)
        o = brute_force_opt(atoms, budget, u, S)
        assert g["cost"] <= budget + 1e-9
        ratio = g["value"] / max(o["value"], 1e-12)
        assert ratio >= 0.31, f"instance {k}: ratio {ratio:.3f} below the (1-1/e)/2 floor"
        ratios.append(ratio)
    mean_ratio = float(np.mean(ratios))
    assert mean_ratio >= 0.5, mean_ratio
    print(f"    greedy/opt over 20 tiny instances: mean {mean_ratio:.3f}, min {min(ratios):.3f}")


def _t_redundancy() -> None:
    rng = get_rng(30)
    d = 32
    e1 = np.zeros(d)
    e1[0] = 1.0  # synchronized AV event (heard AND seen)
    e2 = np.zeros(d)
    e2[1] = 1.0  # off-screen, audio-only event
    v1 = Atom(0, 0, "v", cost=8.0, emb=_unit(e1 + 0.02 * rng.normal(size=d)))
    a1 = Atom(1, 0, "a", cost=1.0, emb=_unit(e1 + 0.02 * rng.normal(size=d)))
    a2 = Atom(2, 1, "a", cost=1.0, emb=_unit(e2 + 0.02 * rng.normal(size=d)))
    atoms = [v1, a1, a2]
    S = sim_matrix(atoms)
    u = np.full(3, 1 / 3)
    gain_a1_empty = facility_location_value([1], S, u)
    gain_a1_after_v1 = facility_location_value([0, 1], S, u) - facility_location_value([0], S, u)
    assert gain_a1_after_v1 <= gain_a1_empty / 5.0, (gain_a1_empty, gain_a1_after_v1)
    gain_a2_empty = facility_location_value([2], S, u)
    gain_a2_after_v1 = facility_location_value([0, 2], S, u) - facility_location_value([0], S, u)
    assert gain_a2_after_v1 >= 0.8 * gain_a2_empty, (gain_a2_empty, gain_a2_after_v1)


def _t_budget_and_costs() -> None:
    # (i) budget respected exactly on random instances
    for k in range(10):
        atoms, u = synth_instance(14, 12, seed=300 + k, cost_choices=(0.5, 1.0, 3.0))
        budget = 0.35 * sum(a.cost for a in atoms)
        r = cost_scaled_greedy(atoms, budget, u)
        assert r["cost"] <= budget + 1e-9
        assert abs(sum(atoms[i].cost for i in r["selected"]) - r["cost"]) < 1e-9
    # (ii) video 8x audio cost, equal utilities -> low budget skews to audio
    rng = get_rng(31)
    d = 256
    atoms = []
    for i in range(16):
        atoms.append(Atom(i, i, "a", cost=1.0, emb=_unit(rng.normal(size=d))))
    for i in range(16):
        atoms.append(Atom(16 + i, i, "v", cost=8.0, emb=_unit(rng.normal(size=d))))
    u = query_weights(atoms, np.zeros(d))  # zero query -> exactly uniform utilities
    r = cost_scaled_greedy(atoms, 8.0, u)
    mods = [atoms[i].modality for i in r["selected"]]
    assert mods.count("a") >= 6 and mods.count("v") <= 1, mods
    assert r["cost"] <= 8.0 + 1e-9


def _make_probe_item(duplicated: bool, seed: int) -> Dict:
    """Synthetic AQ-11a item. Gold = 4 events near the query direction; fillers orthogonal.
    duplicated=False: gold evidence lives in audio only. duplicated=True: each gold event has
    both an audio and a video atom (either covers it)."""
    rng = get_rng(seed)
    d = 32
    q = np.zeros(d)
    q[0] = 1.0
    gold_embs = []
    for k in range(4):
        e = np.zeros(d)
        e[1 + k] = 0.9 - 0.05 * k  # graded -> deterministic utility ordering g0>g1>g2>g3
        gold_embs.append(_unit(q + e))
    atoms: List[Atom] = []
    aid = 0
    for k, g in enumerate(gold_embs):  # gold audio atoms
        atoms.append(Atom(aid, k, "a", cost=1.0, emb=g.copy()))
        aid += 1
    for k in range(4):  # audio fillers, orthogonal to the query
        e = np.zeros(d)
        e[10 + k] = 1.0
        atoms.append(Atom(aid, 4 + k, "a", cost=1.0, emb=_unit(e + 0.01 * rng.normal(size=d))))
        aid += 1
    if duplicated:
        for k, g in enumerate(gold_embs):  # video twins of the gold events
            atoms.append(Atom(aid, k, "v", cost=1.0, emb=g.copy()))
            aid += 1
        for k in range(4):
            e = np.zeros(d)
            e[20 + k] = 1.0
            atoms.append(Atom(aid, 4 + k, "v", cost=1.0, emb=_unit(e + 0.01 * rng.normal(size=d))))
            aid += 1
    else:
        for k in range(8):  # video fillers only — no gold evidence in video
            e = np.zeros(d)
            e[20 + k] = 1.0
            atoms.append(Atom(aid, k, "v", cost=1.0, emb=_unit(e + 0.01 * rng.normal(size=d))))
            aid += 1

    def acc_fn(item: Dict, selected: Sequence[int]) -> float:
        zs = [item["atoms"][i].emb for i in selected]
        covered = 0
        for g in item["gold_embs"]:
            if any(float(z @ g) >= 0.9 for z in zs):
                covered += 1
        return covered / len(item["gold_embs"])

    return {
        "atoms": atoms,
        "psi_q": q,
        "budget": 4.0,
        "gold_modality": "both" if duplicated else "a",
        "gold_embs": gold_embs,
        "accuracy_fn": acc_fn,
    }


def _t_oracle_probe_logic() -> None:
    # gold in one modality -> oracle beats uniform -> headroom, no kill
    items = [_make_probe_item(duplicated=False, seed=40 + i) for i in range(4)]
    r = oracle_allocation_probe(items)
    assert r["arm_means"]["oracle"] >= r["arm_means"]["uniform"] + 0.25, r["arm_means"]
    assert not r["kill"], r["kill_line_DRAFT"]
    # evidence duplicated in both modalities -> uniform matches oracle -> kill fires
    items2 = [_make_probe_item(duplicated=True, seed=50 + i) for i in range(4)]
    r2 = oracle_allocation_probe(items2)
    assert abs(r2["oracle_minus_uniform"]) <= 0.02 + 1e-9, r2["arm_means"]
    assert r2["kill"], r2["kill_line_DRAFT"]


def _t_wrong_query_shifts() -> None:
    rng = get_rng(60)
    d = 32
    c1 = np.zeros(d)
    c1[0] = 1.0
    c2 = np.zeros(d)
    c2[1] = 1.0
    atoms = []
    for i in range(8):
        atoms.append(Atom(i, i, "a" if i % 2 else "v", cost=1.0,
                          emb=_unit(c1 + 0.15 * rng.normal(size=d))))
    for i in range(8):
        atoms.append(Atom(8 + i, i, "a" if i % 2 else "v", cost=1.0,
                          emb=_unit(c2 + 0.15 * rng.normal(size=d))))
    r = wrong_query_selection_shift(atoms, budget=4.0, psi_q=c1, psi_q_wrong=c2)
    assert r["changed_frac"] >= 0.30, r
    assert len(r["selected_q"]) > 0 and len(r["selected_qwrong"]) > 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftests(
            [
                ("a1_submodularity_spot", _t_submodularity_spot),
                ("a2_greedy_near_opt", _t_greedy_near_opt),
                ("a3_redundancy", _t_redundancy),
                ("a4_budget_and_costs", _t_budget_and_costs),
                ("a5_oracle_probe_logic", _t_oracle_probe_logic),
                ("a6_wrong_query_shifts", _t_wrong_query_shifts),
            ],
            "av_arbiter",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
