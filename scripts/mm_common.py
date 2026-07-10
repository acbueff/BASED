"""mm_common — shared CPU utilities for the BASED-MM experiment modules (M1–M8, D2, probes).

Used by: tallyflow.py (M1), exhaust_set.py (M2), scout_scanner.py (M3), av_arbiter.py (M4),
prism_probe.py (M5), forge_compose.py (M6), earshot_voi.py (M7), iceberg_cache.py /
iceberg_probes.py (M8), mm_census.py (P1/G1), query_keep.py (D2). See research/CODE_MAP_MM.md.

Design rules (house protocol, ORCHESTRATION.md §0):
  - CPU-only; deterministic under fixed seeds; no network; no model downloads.
  - A GPU job may be live on this rig — every consumer must stay polite: run_selftests()
    caps torch threads at POLITE_THREADS.
  - Stats here are self-contained (paired bootstrap / exact McNemar / Mann–Whitney AUC /
    Spearman) so MM modules do not couple to HASTE-heritage eval scripts.

CPU: `python mm_common.py --selftest`. No GPU path in this module.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

POLITE_THREADS = 4  # a GPU probe may be decoding video on this box; do not hog the 24 threads


# ----------------------------------------------------------------------------- seeding / rng
def set_seed(seed: int) -> None:
    """Seed python, numpy (legacy global), and torch if importable. Deterministic CPU."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:  # torch optional at this layer
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(POLITE_THREADS)
    except Exception:
        pass


def get_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------------- small maths
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def huber(x: np.ndarray, delta: float = 1.0) -> np.ndarray:
    x = np.abs(np.asarray(x, dtype=np.float64))
    return np.where(x <= delta, 0.5 * x * x, delta * (x - 0.5 * delta))


def auc_mann_whitney(pos: Sequence[float], neg: Sequence[float]) -> float:
    """AUC = P(score_pos > score_neg) + 0.5 P(tie), rank-based, no sklearn dependency."""
    pos_a, neg_a = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos_a) == 0 or len(neg_a) == 0:
        return float("nan")
    diff = pos_a[:, None] - neg_a[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman with TIE-AVERAGED (fractional) ranks. argsort-of-argsort ranking assigns
    arbitrary distinct ranks to tied values, which caps the correlation for heavy-tie data
    (e.g., span-mass vectors that are mostly zeros) — a perfect ranker then scores ~0.6."""
    from scipy.stats import rankdata

    ra = rankdata(np.asarray(a, float))
    rb = rankdata(np.asarray(b, float))
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


# ----------------------------------------------------------------------------- paired stats
def paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, float]:
    """95% (default) bootstrap CI of mean(a-b) over paired trials. Returns mean/lo/hi/p_gt0."""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    assert a_arr.shape == b_arr.shape and a_arr.ndim == 1 and len(a_arr) > 0
    d = a_arr - b_arr
    rng = get_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "p_boot_leq0": float((means <= 0).mean()),
        "n": int(len(d)),
    }


def mcnemar_exact(n01: int, n10: int) -> float:
    """Two-sided exact McNemar p (binomial on discordant pairs)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # two-sided: 2 * P(X <= k), X ~ Bin(n, 0.5), capped at 1
    c = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n)
    return float(min(1.0, 2.0 * c))


# ----------------------------------------------------------------------------- event fixtures
@dataclass
class Event:
    """A span-labelled event: [t0, t1) seconds, class label, modality 'a'|'v'|'av'."""

    t0: float
    t1: float
    label: int
    modality: str = "av"
    emb: Optional[np.ndarray] = None

    @property
    def mid(self) -> float:
        return 0.5 * (self.t0 + self.t1)


def synth_prototypes(n_classes: int, d: int, seed: int = 0) -> np.ndarray:
    """Unit-norm class prototype embeddings [n_classes, d]."""
    rng = get_rng(seed)
    p = rng.normal(size=(n_classes, d))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def synth_embedding(proto: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-norm noisy instance of a prototype; higher noise = more confusable."""
    x = proto + noise * rng.normal(size=proto.shape)
    return x / np.linalg.norm(x)


def synth_event_stream(
    dur_s: float,
    n_events: int,
    n_classes: int,
    seed: int = 0,
    d: int = 64,
    noise: float = 0.15,
    min_len: float = 0.5,
    max_len: float = 3.0,
    modality_mix: float = 0.5,
) -> Tuple[List[Event], np.ndarray]:
    """Random labelled event stream with embeddings. Returns (events sorted by t0, prototypes)."""
    rng = get_rng(seed)
    protos = synth_prototypes(n_classes, d, seed=seed + 1)
    events: List[Event] = []
    for _ in range(n_events):
        label = int(rng.integers(0, n_classes))
        ln = float(rng.uniform(min_len, max_len))
        t0 = float(rng.uniform(0, max(dur_s - ln, 1e-6)))
        events.append(
            Event(
                t0=t0,
                t1=t0 + ln,
                label=label,
                modality="a" if rng.uniform() < modality_mix else "v",
                emb=synth_embedding(protos[label], noise, rng),
            )
        )
    events.sort(key=lambda e: e.t0)
    return events, protos


def fourier_time_code(t: float, dur: float, dims: int = 8) -> np.ndarray:
    """Low-dim Fourier code of normalized time (M1 timestamp channel). dims must be even."""
    assert dims % 2 == 0
    u = 2.0 * math.pi * (t / max(dur, 1e-9))
    ks = np.arange(1, dims // 2 + 1, dtype=np.float64)
    return np.concatenate([np.sin(ks * u), np.cos(ks * u)]) / math.sqrt(dims / 2)


def time_strata(dur_s: float, n_strata: int) -> List[Tuple[float, float]]:
    edges = np.linspace(0.0, dur_s, n_strata + 1)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(n_strata)]


def count_in_prefix(events: Sequence[Event], label: int, t_end: float) -> int:
    """Gold prefix-subtotal: events of `label` with midpoint < t_end (composition-exact gold)."""
    return sum(1 for e in events if e.label == label and e.mid < t_end)


# ----------------------------------------------------------------------------- selftest harness
def run_selftests(tests: Sequence[Tuple[str, Callable[[], None]]], module: str) -> int:
    """Run (name, fn) tests; fn raises AssertionError on failure. Returns shell exit code."""
    try:
        import torch

        torch.set_num_threads(POLITE_THREADS)
    except Exception:
        pass
    n_pass = 0
    t_start = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            n_pass += 1
            print(f"[{module}] PASS  {name}  ({time.time() - t0:.2f}s)")
        except Exception:
            print(f"[{module}] FAIL  {name}")
            traceback.print_exc()
    ok = n_pass == len(tests)
    print(f"[{module}] {'ALL PASS' if ok else 'FAILURES'} — {n_pass}/{len(tests)} in {time.time() - t_start:.1f}s")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- own selftests
def _t_softmax_huber() -> None:
    s = softmax(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(s, 1 / 3)
    assert huber(np.array([0.5]))[0] == 0.125 and abs(huber(np.array([3.0]), 1.0)[0] - 2.5) < 1e-12


def _t_auc() -> None:
    assert auc_mann_whitney([2, 3], [0, 1]) == 1.0
    assert abs(auc_mann_whitney([0, 1], [0, 1]) - 0.5) < 1e-12
    rng = get_rng(0)
    pos, neg = rng.normal(1.0, 1.0, 500), rng.normal(0.0, 1.0, 500)
    assert 0.70 < auc_mann_whitney(pos, neg) < 0.85  # d'=1 → AUC≈0.76


def _t_spearman() -> None:
    a = list(range(50))
    assert abs(spearman_corr(a, a) - 1.0) < 1e-12 and abs(spearman_corr(a, a[::-1]) + 1.0) < 1e-12
    # tie-averaging: for 12-of-15 ties a PERFECT separator has analytic rho
    # sqrt(137/280) ~= 0.6995 (the tie block's rank variance is irreducible unless the
    # scorer's values tie exactly); argsort-of-argsort ranking scores strictly lower.
    t = [0.0] * 12 + [1.0, 6.0, 10.0]
    s = [-5.0 - 0.1 * i for i in range(12)] + [2.0, 3.0, 4.0]
    rho = spearman_corr(t, s)
    assert abs(rho - math.sqrt(137.0 / 280.0)) < 1e-6, rho
    # heavy-tie data therefore needs set-recovery metrics, not raw Spearman (see scout s2)


def _t_bootstrap_mcnemar() -> None:
    rng = get_rng(1)
    base = rng.normal(size=400)
    r = paired_bootstrap_ci(base + 0.3, base, n_boot=2000, seed=2)
    assert r["lo"] > 0.2 and r["hi"] < 0.4 and abs(r["mean"] - 0.3) < 0.02
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(15, 0) < 1e-3 and mcnemar_exact(5, 5) == 1.0


def _t_fixtures() -> None:
    ev, protos = synth_event_stream(60.0, 25, 5, seed=3)
    assert len(ev) == 25 and protos.shape == (5, 64)
    assert all(0 <= e.t0 < e.t1 <= 63.0 for e in ev)
    assert all(abs(np.linalg.norm(e.emb) - 1) < 1e-9 for e in ev)
    # same-class embeddings more similar than cross-class (noise 0.15)
    by = {}
    for e in ev:
        by.setdefault(e.label, []).append(e.emb)
    same = [a @ b for v in by.values() if len(v) > 1 for a, b in zip(v, v[1:])]
    cross = [by[i][0] @ by[j][0] for i in by for j in by if i < j]
    if same and cross:
        assert np.mean(same) > np.mean(cross) + 0.2
    # prefix subtotals are non-decreasing and end at the total
    lab = ev[0].label
    total = sum(1 for e in ev if e.label == lab)
    subs = [count_in_prefix(ev, lab, t) for t in np.linspace(0, 63, 10)]
    assert subs == sorted(subs) and subs[-1] == total
    tc = fourier_time_code(10.0, 60.0, 8)
    assert tc.shape == (8,) and np.isfinite(tc).all()


def _t_strata() -> None:
    st = time_strata(60.0, 6)
    assert len(st) == 6 and st[0][0] == 0.0 and abs(st[-1][1] - 60.0) < 1e-9
    assert all(abs((hi - lo) - 10.0) < 1e-9 for lo, hi in st)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftests(
            [
                ("softmax_huber", _t_softmax_huber),
                ("auc_mann_whitney", _t_auc),
                ("spearman", _t_spearman),
                ("bootstrap_mcnemar", _t_bootstrap_mcnemar),
                ("event_fixtures", _t_fixtures),
                ("time_strata", _t_strata),
            ],
            "mm_common",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
