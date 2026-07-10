"""iceberg_probes — M8 ICEBERG probes P2 / P3 / P4 over the iceberg_cache core.

Implements cache doc (research/cache_then_search_multimodal_longcontext_2026-07-10.md) §4.6:
  P2 (AQ-9)  — oracle budget curves: offline EXACT-attention top-k page selection at budgets
               {0.5,1.5,5,15,100}%, AFTER the full-cache competence screen; plus the
               dispersion signature (MagicPIG's oracle-top-k aggregation collapse, checked
               in AV — decides whether the coverage/SNIS leg is science or a negative).
  P3 (AQ-10) — representative fidelity under (M-)RoPE: mean-key sinc attenuation vs page
               temporal span against the analytic |sinc(w*Delta/2)| curve; Quest min-max
               bound tightness for modality-PURE vs modality-MIXED pages (decides the
               default page representative; doc §2.5/§4.2.2).
  P4 (AQ-10) — recallable-vs-evicted two-question protocol: SnapKV-lite eviction keyed on
               Q1 destroys disjoint Q2 evidence irreversibly; the lossless store recalls it
               at matched budget. This is the cheap tiebreak for the D2-cannibalization risk
               (doc §4.8 risk 1) — run BEFORE committing M8.

ACTION_QUEUE: AQ-9 (P2), AQ-10 (P3+P4). Bars: research/mm_probe_bars_DRAFT.json.

STATUS:
  COMPLETE (CPU)   — all three probe harnesses on synthetic stores (selftests q1-q6).
  TODO-AT-DISPATCH — real-data wiring: P2/P3 need cached exact attention/keys from a real
                     Qwen2.5-Omni prefill (mm_census's gated extractor produces them); P4's
                     real substrate = AudioMarathon RACE (3.46 Q/audio — Q1 then Q2 at
                     matched GPU-memory budget vs SnapKV/TOVA/KNorm, per the doc).

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python iceberg_probes.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import mm_common as MC
from iceberg_cache import (
    MOD_AUDIO,
    MOD_VIDEO,
    T_IDS_PER_CHUNK,
    IcebergStore,
    quest_bound,
)

BUDGET_GRID_PCT = (0.5, 1.5, 5.0, 15.0, 100.0)   # doc §4.6-P2
COMPETENCE_THR_DRAFT = 0.5                        # full-cache screen (DRAFT; freeze at dispatch)
COLLAPSE_RATIO_DRAFT = 0.6                        # oracle@small < 0.6 * full -> collapse flag


# ------------------------------------------------------------------------ P2: oracle curves
def oracle_topk_curve(store: IcebergStore, q: torch.Tensor, gold_pages: Sequence[int],
                      budgets_pct: Sequence[float] = BUDGET_GRID_PCT) -> Dict[float, float]:
    """Oracle top-k page selection by EXACT attention mass; accuracy proxy = fraction of the
    gold-evidence pages captured in the budget (the quantity a downstream reader is ceilinged
    by). At dispatch the proxy is replaced by the cell's real accuracy_fn."""
    frac = store.exact_page_masses(q)
    order = [int(p) for p in np.argsort(-frac, kind="stable") if store._page_alive[p]]
    total_tok = int(sum(store._count[p] for p in order))
    gold = set(int(g) for g in gold_pages)
    out = {}
    for pct in budgets_pct:
        budget = max(1, int(round(total_tok * pct / 100.0)))
        picked, used = set(), 0
        for p in order:
            c = store._count[p]
            if used + c > budget and picked:
                break
            picked.add(p)
            used += c
            if used >= budget:
                break
        out[pct] = len(picked & gold) / max(len(gold), 1)
    return out


def full_cache_competence_screen(cells: Dict[str, Dict[str, float]],
                                 thr: float = COMPETENCE_THR_DRAFT) -> Dict[str, List[str]]:
    """The doc's honesty clause: a cell whose model fails WITH the whole cache cannot measure
    a retrieval delta — report it as perception-bound, never as method-bound."""
    keep = [c for c, v in cells.items() if v["full_cache_acc"] >= thr]
    dropped = [c for c in cells if c not in keep]
    return {"eligible": keep, "perception_bound": dropped, "thr": thr}


def dispersion_signature(curve: Dict[float, float], small_pct: float = 1.5,
                         ratio: float = COLLAPSE_RATIO_DRAFT) -> Dict[str, object]:
    """MagicPIG's signature, checked in AV: oracle top-k fine on needle-shaped cells but
    collapsing on dispersed-evidence cells at small budgets. collapse=True -> the SNIS
    coverage leg has measured headroom; False everywhere -> the dispersion story is dead in
    AV (report the negative and drop the SNIS arm — doc §4.6-P2)."""
    full = curve[100.0]
    small = curve[small_pct]
    return {"collapse": bool(small < ratio * full), "small": small, "full": full,
            "ratio_bar": ratio, "small_pct": small_pct}


# ------------------------------------------------------------------------ P3: rep fidelity
def rope_rotate(keys: torch.Tensor, positions: np.ndarray, base: float = 10000.0) -> torch.Tensor:
    """Standard RoPE over dim pairs. (T, d) keys, integer positions. Fixture simplification
    of M-RoPE (documented): we rotate ALL dims as ONE temporal section — the temporal axis is
    the fastest-rotating one across a temporal page and the axis the doc's sinc-loss analysis
    concerns; height/width sections are constants within a fixed spatial patch."""
    T, d = keys.shape
    assert d % 2 == 0
    half = d // 2
    inv = base ** (-np.arange(half) / half)                       # per-pair frequencies w_i
    ang = torch.tensor(np.outer(positions, inv), dtype=keys.dtype)  # (T, half)
    cos, sin = torch.cos(ang), torch.sin(ang)
    x1, x2 = keys[:, :half], keys[:, half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=1)


def mean_key_attenuation(d: int = 32, spans: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
                         base: float = 100.0, seed: int = 0) -> Dict[str, object]:
    """Empirical mean-key norm ratio vs page span, against the analytic Dirichlet/sinc factor
    |sum_t e^{i w t}| / Delta = |sin(w*Delta/2) / (Delta * sin(w/2))| per frequency pair.
    (Averaging rotated copies of one content vector destructively interferes; the doc's
    'mean-key sinc loss' — high-frequency dims are silently erased from the representative.)"""
    rng = MC.get_rng(seed)
    k0 = torch.tensor(rng.normal(size=(d,)), dtype=torch.float64)
    k0 = k0 / k0.norm()
    half = d // 2
    inv = base ** (-np.arange(half) / half)
    emp = np.zeros((len(spans), half))
    ana = np.zeros((len(spans), half))
    for si, span in enumerate(spans):
        pos = np.arange(span)
        rot = rope_rotate(k0.unsqueeze(0).expand(span, -1).clone(), pos, base=base)
        mean = rot.mean(dim=0)
        pair_norm0 = torch.sqrt(k0[:half] ** 2 + k0[half:] ** 2)
        pair_norm = torch.sqrt(mean[:half] ** 2 + mean[half:] ** 2)
        emp[si] = (pair_norm / pair_norm0.clamp_min(1e-12)).numpy()
        w = inv
        with np.errstate(divide="ignore", invalid="ignore"):
            ana[si] = np.where(
                span == 1, 1.0,
                np.abs(np.sin(w * span / 2.0) / (span * np.sin(w / 2.0)))
            )
    corr = MC.spearman_corr(emp.ravel(), ana.ravel())
    max_abs_err = float(np.max(np.abs(emp - ana)))
    return {"empirical": emp, "analytic": ana, "spans": list(spans),
            "spearman": float(corr), "max_abs_err": max_abs_err}


def bound_tightness_pure_vs_mixed(n_pages: int = 60, page: int = 16, d: int = 24,
                                  seed: int = 0) -> Dict[str, float]:
    """Quest bound tightness (U - true page max) for modality-PURE vs modality-MIXED pages on
    synthetic AV keys with different per-modality statistics (audio: small-scale keys around
    one direction; video: larger-scale around another). Mixing key populations in one page
    widens the min-max box -> looser bound (the doc's argument for modality-pure pages)."""
    rng = MC.get_rng(seed)
    a_dir = MC.synth_prototypes(2, d, seed=seed + 1)
    q = torch.tensor(rng.normal(size=(d,)), dtype=torch.float64)

    def keys_for(mod: int, n: int) -> torch.Tensor:
        mu = a_dir[0] if mod == MOD_AUDIO else 2.5 * a_dir[1]
        sc = 0.3 if mod == MOD_AUDIO else 1.0
        return torch.tensor(mu + sc * rng.normal(size=(n, d)), dtype=torch.float64)

    def tightness(K: torch.Tensor) -> float:
        U = float(quest_bound(q, K.amin(0), K.amax(0)))
        return U - float((K @ q).max())

    pure = [tightness(keys_for(m, page)) for _ in range(n_pages // 2) for m in (MOD_AUDIO, MOD_VIDEO)]
    mixed = [
        tightness(torch.cat([keys_for(MOD_AUDIO, page // 2), keys_for(MOD_VIDEO, page // 2)]))
        for _ in range(n_pages)
    ]
    return {"pure_mean": float(np.mean(pure)), "mixed_mean": float(np.mean(mixed)),
            "looser_by": float(np.mean(mixed) - np.mean(pure))}


# ------------------------------------------------------------------------ P4: recall vs evict
def _plant_store(seed: int, n_chunks: int = 24, d: int = 16, H: int = 2
                 ) -> Tuple[IcebergStore, torch.Tensor, torch.Tensor, List[int], List[int]]:
    """A store where Q1's evidence pages and Q2's evidence pages are DISJOINT chunk sets:
    per chunk, 16 audio tokens; evidence chunks carry the query direction at high logit."""
    rng = MC.get_rng(seed)
    dir1, dir2 = torch.tensor(MC.synth_prototypes(2, d, seed=seed + 1), dtype=torch.float32)
    T = n_chunks * 16
    k = torch.tensor(0.2 * rng.normal(size=(1, T, d)), dtype=torch.float32)
    v = torch.tensor(rng.normal(size=(1, T, d)), dtype=torch.float32)
    q1_chunks = list(range(2, n_chunks, 8))
    q2_chunks = list(range(5, n_chunks, 8))
    for c in q1_chunks:
        k[0, c * 16 : (c + 1) * 16] += 4.0 * dir1
    for c in q2_chunks:
        k[0, c * 16 : (c + 1) * 16] += 4.0 * dir2
    k, v = k.repeat(H, 1, 1), v.repeat(H, 1, 1)
    ts = (np.arange(T) // 16) * T_IDS_PER_CHUNK + (np.arange(T) % 16)
    s = IcebergStore(H, d, page_size=16, n_sink=0, n_local=0)
    s.append(k, v, np.full(T, MOD_AUDIO), ts)
    q1 = (6.0 * dir1).unsqueeze(0).repeat(H, 1)
    q2 = (6.0 * dir2).unsqueeze(0).repeat(H, 1)
    g1 = [i for i, m in enumerate(s._meta) if m.chunk_id in q1_chunks]
    g2 = [i for i, m in enumerate(s._meta) if m.chunk_id in q2_chunks]
    return s, q1, q2, g1, g2


def gold_capture(store: IcebergStore, ws_pages: Sequence[int], gold_pages: Sequence[int]) -> float:
    alive_gold = [g for g in gold_pages if store._page_alive[g]]
    return len(set(ws_pages) & set(gold_pages)) / max(len(gold_pages), 1)


def run_p4_synthetic(seed: int = 0, budget_tokens: int = 96) -> Dict[str, float]:
    """The P4 protocol on the synthetic disjoint-evidence store. Arm A (eviction): SnapKV-lite
    keyed on Q1's attention, then answer Q2 from what SURVIVED. Arm B (ICEBERG): the lossless
    store retrieves for Q2 at the same budget. Proxy accuracy = Q2 gold-page capture."""
    s_evict, q1, q2, g1, g2 = _plant_store(seed)
    s_evict.evict_snapkv_lite(budget_tokens, q_obs=q1)
    ws_a = s_evict.retrieve(q2, budget_tokens=budget_tokens, mode="iceberg_topk", mass_mode="exact")
    s_full, q1b, q2b, _, g2b = _plant_store(seed)
    ws_b = s_full.retrieve(q2b, budget_tokens=budget_tokens, mode="iceberg_topk", mass_mode="exact")
    return {
        "evicted_q2_capture": gold_capture(s_evict, ws_a.page_idx, g2),
        "recallable_q2_capture": gold_capture(s_full, ws_b.page_idx, g2b),
        "q1_capture_check": gold_capture(s_full, s_full.retrieve(
            q1b, budget_tokens=budget_tokens, mode="iceberg_topk", mass_mode="exact").page_idx, _plant_store(seed)[3]),
    }


def run_audiomarathon_race(**kwargs):
    """TODO-AT-DISPATCH: the real P4 cell — AudioMarathon RACE (3.46 Q/audio): SnapKV / TOVA /
    KNorm eviction at budget B keyed on Q1, answer Q2..Qn, vs ICEBERG at matched B; decided
    on second-and-later questions (frozen bar 2 in mm_probe_bars_DRAFT.json M8_full_bars).
    Requires the mm_census gated extractor's cached prefill KV + the kvpress-style arm
    harness named in the doc; ALSO check MM-D2D3-G1/D2 results first (doc §4.8 risk 1)."""
    raise NotImplementedError("data/GPU-gated: see docstring")


# ---------------------------------------------------------------------------- selftests
def _mk_conc_store(seed: int, dispersed: bool) -> Tuple[IcebergStore, torch.Tensor, List[int]]:
    """Needle-shaped (1 hot chunk) vs dispersed (12 mildly-hot chunks) synthetic attention."""
    rng = MC.get_rng(seed)
    d, H, n_chunks = 16, 2, 24
    u = torch.zeros(d)
    u[0] = 1.0
    T = n_chunks * 16
    k = torch.tensor(0.15 * rng.normal(size=(1, T, d)), dtype=torch.float32)
    v = torch.tensor(rng.normal(size=(1, T, d)), dtype=torch.float32)
    if dispersed:
        hot = list(range(1, 24, 2))
        for c in hot:
            k[0, c * 16 : (c + 1) * 16] += 1.2 * u
    else:
        hot = [7]
        k[0, 7 * 16 : 8 * 16] += 6.0 * u
    k, v = k.repeat(H, 1, 1), v.repeat(H, 1, 1)
    ts = (np.arange(T) // 16) * T_IDS_PER_CHUNK + (np.arange(T) % 16)
    s = IcebergStore(H, d, page_size=16, n_sink=0, n_local=0)
    s.append(k, v, np.full(T, MOD_AUDIO), ts)
    gold = [i for i, m in enumerate(s._meta) if m.chunk_id in hot]
    return s, (5.0 * u).unsqueeze(0).repeat(H, 1), gold


def _q1_oracle_curve_shapes() -> None:
    s, q, gold = _mk_conc_store(0, dispersed=False)
    curve = oracle_topk_curve(s, q, gold)
    vals = [curve[p] for p in BUDGET_GRID_PCT]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), curve  # monotone
    assert curve[100.0] == 1.0


def _q2_competence_screen() -> None:
    cells = {"count_cell": {"full_cache_acc": 0.12}, "needle_cell": {"full_cache_acc": 0.9}}
    r = full_cache_competence_screen(cells)
    assert r["eligible"] == ["needle_cell"] and r["perception_bound"] == ["count_cell"]


def _q3_dispersion_signature() -> None:
    s, q, gold = _mk_conc_store(1, dispersed=False)
    needle = dispersion_signature(oracle_topk_curve(s, q, gold))
    assert not needle["collapse"], needle          # 1 hot page fits in a 1.5% budget
    s, q, gold = _mk_conc_store(2, dispersed=True)
    disp = dispersion_signature(oracle_topk_curve(s, q, gold))
    assert disp["collapse"], disp                  # 12 dispersed pages cannot fit -> collapse


def _q4_sinc_attenuation() -> None:
    r = mean_key_attenuation()
    assert r["spearman"] >= 0.95, r["spearman"]
    assert r["max_abs_err"] < 0.05, r["max_abs_err"]
    # long spans erase high-frequency pairs (the doc's 'silently erased' claim)
    emp = r["empirical"]
    assert emp[-1, 0] < 0.2 and emp[-1, -1] > 0.9  # fastest pair dead, slowest intact


def _q5_pure_vs_mixed_pages() -> None:
    r = bound_tightness_pure_vs_mixed()
    assert r["looser_by"] > 0.5, r  # mixed pages measurably looser on the synthetic AV stats


def _q6_recallable_beats_evicted() -> None:
    r = run_p4_synthetic(seed=0)
    assert r["q1_capture_check"] == 1.0, r         # sanity: Q1 was answerable pre-eviction
    assert r["recallable_q2_capture"] == 1.0, r    # lossless store recalls disjoint evidence
    assert r["recallable_q2_capture"] - r["evicted_q2_capture"] >= 0.3, r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("q1_oracle_curve_shapes", _q1_oracle_curve_shapes),
                ("q2_competence_screen", _q2_competence_screen),
                ("q3_dispersion_signature", _q3_dispersion_signature),
                ("q4_sinc_attenuation", _q4_sinc_attenuation),
                ("q5_pure_vs_mixed_pages", _q5_pure_vs_mixed_pages),
                ("q6_recallable_beats_evicted", _q6_recallable_beats_evicted),
            ],
            "iceberg_probes",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
