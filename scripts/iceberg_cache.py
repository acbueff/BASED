"""ICEBERG cache core (M8) — modality-pure paged, offloaded, query-searchable KV store, CPU-first.

Implements, model-agnostic over synthetic KV tensors (one IcebergStore per layer; per-KV-head
layout [H, T, d]):
  - PageMeta (span, modality, TMRoPE t_range, 2-s chunk_id) + modality-pure paging (<=16 tok,
    split at modality AND 2-s-chunk boundaries; no page straddles either).
  - Scoring: Quest min-max upper bound U(P;q) = sum_d max(q_d*m_d, q_d*M_d), mean-key cosine arm,
    null-question calibration s = U(P;q) - U(P;q_null).
  - Cross-modal adaptive budgets (doc SS4.2.3): per-modality target cumulative softmax mass
    (exact mode for tests; Tactic-style estimated mode = exact-representative logits for the top
    ~2% + power-law tail fit y = a/x + b), minimal prefixes; greedy marginal-mass-per-token when
    the joint budget binds; emergent per-modality ratios reported.
  - Stratified-SNIS hybrid (doc SS4.2.4): top-k set T + per-time-stratum sampling from the
    floor-mixed proposal pi ~ (1-lam)*softmax(s/T0) + lam*uniform-within-stratum; subset attention
    with w_j/pi_j weights on sampled pages (doc formula); pure-top-k / pure-sampled / hybrid modes.
  - AV-sync pairing (doc SS4.1-6): selected video page pulls co-temporal audio pages (same
    chunk_id) at discount lam_pair in [0,1] (1 = forced pairing).
  - retrieve()/gather(), snapshot()/rollback() (drop question/answer KV; media store untouched),
    subset_attention()/full_attention() reference impls (the 100%-budget acceptance test),
    baselines as retrieve modes ('random_pages', 'sink_window' StreamingLLM, 'rekv_mean'
    head-SHARED mean-key cosine per doc SS2.2), and evict_snapkv_lite() eviction simulator (P4).

Source: research/cache_then_search_multimodal_longcontext_2026-07-10.md SS2.5, SS4.1, SS4.2
(4.2.1-4.2.5), SS4.3 (blueprint). ACTION_QUEUE (research/ACTION_QUEUE_MM.md): AQ-8..AQ-10
substrate + week-1 MVP cache core.

STATUS:
  COMPLETE           - paging/metadata, all scoring arms, adaptive budgets (exact + estimated),
                       stratified-SNIS hybrid, AV pairing, retrieve/gather, snapshot/rollback,
                       subset/full attention, baseline policies, evict_snapkv_lite.
  SKELETON-GPU-GATED - IcebergHFAdapter (Qwen2.5-Omni Thinker wiring; raises NotImplementedError
                       with dispatch steps; transformers is imported lazily, NEVER at module top).

House rules: CPU-only selftests (never touch the GPU; pin_memory strictly opt-in), deterministic
fixed seeds, polite threads via mm_common.run_selftests.
Selftest: /home/andbu/miniconda3/envs/ml/bin/python iceberg_cache.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

import mm_common as MC

# ----------------------------------------------------------------------------- constants
MOD_TEXT, MOD_AUDIO, MOD_VIDEO = 0, 1, 2
MOD_NAMES = {MOD_TEXT: "text", MOD_AUDIO: "audio", MOD_VIDEO: "video"}
PAGE_SIZE = 16          # Quest/IceCache/LiveVLM convergent choice; 16 audio tok = 0.64 s
T_IDS_PER_SEC = 25      # TMRoPE: one temporal id per 40 ms
T_IDS_PER_CHUNK = 50    # 2-second interleave chunks (vision first, audio second per chunk)


# ----------------------------------------------------------------------------- free functions
def quest_bound(q: torch.Tensor, min_k: torch.Tensor, max_k: torch.Tensor) -> torch.Tensor:
    """Quest min-max upper bound U(P;q) = sum_d max(q_d*m_d, q_d*M_d)  >=  max_{j in P} q.k_j.

    Broadcasting: q [..., d] against min_k/max_k [..., d]; returns [...]. Raw dot scale (no 1/sqrt(d);
    ranking-only quantity, doc SS4.2.2(ii)). Walked d=2 doc example: m=(0.2,-0.5), M=(1.0,0.8),
    q=(0.9,-1.0) -> U = 0.9 + 0.5 = 1.4 (tested in c1).
    """
    return torch.maximum(q * min_k, q * max_k).sum(-1)


def mean_key_cosine(q: torch.Tensor, mean_k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """cos(q, kbar_P) — ReKV's internal representative (doc SS4.2.2(i)); broadcasts like quest_bound."""
    qn = q / q.norm(dim=-1, keepdim=True).clamp_min(eps)
    mn = mean_k / mean_k.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (qn * mn).sum(-1)


def fit_powerlaw_tail(ranks: np.ndarray, masses: np.ndarray) -> Tuple[float, float]:
    """Least-squares fit of y = a/x + b (Tactic's tail model, doc SS4.2.3) on (rank, mass) points."""
    x = np.asarray(ranks, dtype=np.float64)
    y = np.asarray(masses, dtype=np.float64)
    assert x.ndim == 1 and x.shape == y.shape and len(x) >= 2
    A = np.stack([1.0 / x, np.ones_like(x)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b)


def estimate_masses_powerlaw(head_masses: np.ndarray, n_total: int) -> np.ndarray:
    """Per-rank mass estimates for ranks 1..n_total: head values kept exact (they come from
    fetched-free representatives), tail x > len(head) replaced by clamp(a/x + b, 0)."""
    head = np.asarray(head_masses, dtype=np.float64)
    h = len(head)
    assert 2 <= h <= n_total
    out = np.zeros(n_total, dtype=np.float64)
    out[:h] = head
    if h < n_total:
        a, b = fit_powerlaw_tail(np.arange(1, h + 1), head)
        xs = np.arange(h + 1, n_total + 1, dtype=np.float64)
        # Domain constraint from sortedness: every tail mass is <= the last exact head mass.
        # The upper clamp keeps degenerate small-n fits safe-side (never fabricate a tail
        # heavier than the head allows); fit QUALITY on real AV keys is a reported
        # measurement (P3 / c8), not something this estimator promises.
        out[h:] = np.clip(a / xs + b, 0.0, float(head[-1]))
    return out


# ----------------------------------------------------------------------------- dataclasses
@dataclass
class PageMeta:
    """Per-page metadata (doc SS4.3). span half-open [start_tok, end_tok) in cache coordinates;
    modality 0=text 1=audio 2=video; t_range = (min,max) TMRoPE temporal id (inclusive);
    chunk_id = t_id // 50 for audio/video (2-s TMRoPE chunk), -1 for text."""

    span: Tuple[int, int]
    modality: int
    t_range: Tuple[int, int]
    chunk_id: int

    def as_tuple(self) -> tuple:
        return (self.span, self.modality, self.t_range, self.chunk_id)

    @property
    def n_tok(self) -> int:
        return self.span[1] - self.span[0]


@dataclass
class WorkingSet:
    """Result of retrieve(): sinks ∪ selected pages ∪ local window (media tokens only — the real
    system appends the question's own tokens on top, doc SS4.2.5). snis_w aligns with token_idx
    (1.0 for deterministic tokens; 1/pi for sampled-page tokens, doc SS4.2.4)."""

    token_idx: torch.Tensor            # [S] long, sorted unique
    page_idx: List[int]                # selected pages (sorted); excludes sink/local-only tokens
    snis_w: torch.Tensor               # [S] float64
    report: Dict[str, object]


# ----------------------------------------------------------------------------- the store
class IcebergStore:
    """Per-layer modality-pure paged KV store, layout [H, T, d] (H = KV heads).

    Storage lives on CPU tensors. pin_memory is STRICTLY opt-in (pin_memory=True AND CUDA
    available -> pinned staging buffers for fast H2D; house rule: selftests always run with the
    default False and never touch the GPU). n_sink + n_local are flagged "GPU-resident" — see
    resident_token_idx(); on this CPU-first core they are ordinary indices.
    """

    def __init__(
        self,
        n_heads: int,
        head_dim: int,
        page_size: int = PAGE_SIZE,
        n_sink: int = 8,
        n_local: int = 32,
        dtype: torch.dtype = torch.float32,
        pin_memory: bool = False,
        layer_idx: int = 0,
    ):
        self.H, self.d = int(n_heads), int(head_dim)
        self.page_size = int(page_size)
        self.n_sink, self.n_local = int(n_sink), int(n_local)
        self.dtype, self.layer_idx = dtype, layer_idx
        self._pin = bool(pin_memory) and self._cuda_ok()
        self.n_tok = 0
        self._k: Optional[torch.Tensor] = None    # [H, cap, d]
        self._v: Optional[torch.Tensor] = None
        self._mod_ids = np.zeros(0, dtype=np.int64)
        self._t_ids = np.zeros(0, dtype=np.int64)
        self._token_alive = np.zeros(0, dtype=bool)
        # per-page state (last page may still be OPEN, i.e. can grow on the next append)
        self._meta: List[PageMeta] = []
        self._count: List[int] = []
        self._sum_k: List[torch.Tensor] = []      # [H, d] each — running mean via sum/count
        self._min_k: List[torch.Tensor] = []
        self._max_k: List[torch.Tensor] = []
        self._page_alive: List[bool] = []
        self._rep_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    # ---------------------------------------------------------------- plumbing
    @staticmethod
    def _cuda_ok() -> bool:
        try:
            return torch.cuda.is_available()
        except Exception:
            return False

    def _alloc(self, cap: int) -> torch.Tensor:
        if self._pin:
            try:
                return torch.empty(self.H, cap, self.d, dtype=self.dtype, pin_memory=True)
            except Exception:
                self._pin = False
        return torch.empty(self.H, cap, self.d, dtype=self.dtype)

    def _ensure_capacity(self, need: int) -> None:
        cap = 0 if self._k is None else self._k.shape[1]
        if need <= cap:
            return
        new_cap = max(1024, cap * 2 if cap else 1024)
        while new_cap < need:
            new_cap *= 2
        nk, nv = self._alloc(new_cap), self._alloc(new_cap)
        if self._k is not None and self.n_tok:
            nk[:, : self.n_tok] = self._k[:, : self.n_tok]
            nv[:, : self.n_tok] = self._v[:, : self.n_tok]
        self._k, self._v = nk, nv

    @property
    def n_pages(self) -> int:
        return len(self._meta)

    def keys(self) -> torch.Tensor:
        return self._k[:, : self.n_tok]

    def values(self) -> torch.Tensor:
        return self._v[:, : self.n_tok]

    # ---------------------------------------------------------------- append / paging
    def append(self, k: torch.Tensor, v: torch.Tensor, modality_ids, t_ids) -> None:
        """Append KV [H, T_new, d] with per-token modality (0/1/2) and TMRoPE temporal ids.
        Builds MODALITY-PURE pages of <= page_size tokens, split at modality boundaries AND at
        2-s chunk boundaries for audio/video (so every page has one modality tag, one rotary-phase
        family, one chunk_id — doc SS4.1-3). A partially-filled trailing page continues across
        append calls when modality+chunk match (exact chunked prefill arrives in chunks)."""
        k = torch.as_tensor(k, dtype=self.dtype)
        v = torch.as_tensor(v, dtype=self.dtype)
        assert k.dim() == 3 and k.shape[0] == self.H and k.shape[2] == self.d, "expect [H, T, d]"
        assert v.shape == k.shape
        T = k.shape[1]
        mod = np.asarray(modality_ids, dtype=np.int64)
        t = np.asarray(t_ids, dtype=np.int64)
        assert mod.shape == (T,) and t.shape == (T,)
        assert np.isin(mod, [MOD_TEXT, MOD_AUDIO, MOD_VIDEO]).all()
        g0 = self.n_tok
        self._ensure_capacity(g0 + T)
        self._k[:, g0 : g0 + T] = k
        self._v[:, g0 : g0 + T] = v
        self._mod_ids = np.concatenate([self._mod_ids, mod])
        self._t_ids = np.concatenate([self._t_ids, t])
        self._token_alive = np.concatenate([self._token_alive, np.ones(T, dtype=bool)])
        self.n_tok = g0 + T
        chunk = np.where(mod == MOD_TEXT, -1, t // T_IDS_PER_CHUNK)
        i = 0
        while i < T:  # maximal runs of constant (modality, chunk)
            j = i + 1
            while j < T and mod[j] == mod[i] and chunk[j] == chunk[i]:
                j += 1
            self._absorb_run(g0 + i, g0 + j, int(mod[i]), int(chunk[i]))
            i = j
        self._rep_cache = None

    def _absorb_run(self, a: int, b: int, modality: int, chunk_id: int) -> None:
        if self._meta:
            last = self._meta[-1]
            room = self.page_size - self._count[-1]
            if (
                room > 0
                and last.span[1] == a          # contiguous with the open page
                and last.modality == modality
                and last.chunk_id == chunk_id
                and self._page_alive[-1]
            ):
                take = min(room, b - a)
                self._extend_last_page(a, a + take)
                a += take
        while a < b:
            take = min(self.page_size, b - a)
            self._new_page(a, a + take, modality, chunk_id)
            a += take

    def _extend_last_page(self, a: int, b: int) -> None:
        self._count[-1] += b - a
        m = self._meta[-1]
        tseg = self._t_ids[a:b]
        self._meta[-1] = replace(
            m,
            span=(m.span[0], b),
            t_range=(min(m.t_range[0], int(tseg.min())), max(m.t_range[1], int(tseg.max()))),
        )
        # Recompute reps from storage over the FULL span (<= page_size tokens, trivial cost):
        # float addition is not associative, so accumulating partial sums across append calls
        # would make sliced appends bitwise-differ from one-shot appends. Recomputing with the
        # same single op over the same stored slice keeps chunked prefill EXACTLY equivalent
        # (the doc's losslessness claim; c2 asserts fingerprint equality).
        lo, hi = self._meta[-1].span
        ks_full = self._k[:, lo:hi]
        self._sum_k[-1] = ks_full.sum(dim=1)
        self._min_k[-1] = ks_full.amin(dim=1)
        self._max_k[-1] = ks_full.amax(dim=1)

    def _new_page(self, a: int, b: int, modality: int, chunk_id: int) -> None:
        ks = self._k[:, a:b]
        tseg = self._t_ids[a:b]
        self._meta.append(
            PageMeta(span=(a, b), modality=modality, t_range=(int(tseg.min()), int(tseg.max())), chunk_id=chunk_id)
        )
        self._count.append(b - a)
        self._sum_k.append(ks.sum(dim=1))
        self._min_k.append(ks.amin(dim=1))
        self._max_k.append(ks.amax(dim=1))
        self._page_alive.append(True)

    def validate_pages(self) -> None:
        """Invariants: spans partition [0, n_tok); len <= page_size; single modality per page;
        chunk_id consistent with every token's t_id; t_range exact."""
        pos = 0
        for m in self._meta:
            a, b = m.span
            assert a == pos and b > a and (b - a) <= self.page_size, f"bad span {m.span}"
            seg_mod = self._mod_ids[a:b]
            assert (seg_mod == m.modality).all(), "page straddles a modality boundary"
            tseg = self._t_ids[a:b]
            if m.modality == MOD_TEXT:
                assert m.chunk_id == -1
            else:
                assert (tseg // T_IDS_PER_CHUNK == m.chunk_id).all(), "page straddles a 2-s chunk"
            assert m.t_range == (int(tseg.min()), int(tseg.max()))
            pos = b
        assert pos == self.n_tok, "pages do not partition the cache"

    # ---------------------------------------------------------------- reps / scoring
    def _stacked_reps(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._rep_cache is None:
            mean = torch.stack([s / c for s, c in zip(self._sum_k, self._count)], dim=1)  # [H,P,d]
            mn = torch.stack(self._min_k, dim=1)
            mx = torch.stack(self._max_k, dim=1)
            self._rep_cache = (mean, mn, mx)
        return self._rep_cache

    def _pool_q(self, q, pool: str = "amax") -> torch.Tensor:
        """Accept q as [d], [H, d], or [H, n_qtok, d]; pool question tokens per KV head by amax
        (doc SS4.3 sketch) or mean (ReKV's published pooling). Returns [H, d] float64."""
        q = torch.as_tensor(q, dtype=torch.float64)
        if q.dim() == 1:
            q = q.unsqueeze(0).expand(self.H, self.d)
        elif q.dim() == 3:
            q = q.amax(dim=1) if pool == "amax" else q.mean(dim=1)
        assert q.shape == (self.H, self.d)
        return q

    def page_scores(
        self,
        q,
        q_null=None,
        arm: str = "quest",
        head_agg: Optional[str] = "max",
        pool: str = "amax",
    ) -> torch.Tensor:
        """Per-page scores. arm='quest' -> calibrated Quest bound s = U(P;q) - U(P;q_null)
        (doc SS4.2.2); arm='mean_cos' -> mean-key cosine arm. head_agg: 'max' (doc SS4.1-4
        aggregation, preserves head-specific spikes) | 'mean' | None (returns [H, P]).
        Dead (evicted) pages -> -inf."""
        mean, mn, mx = self._stacked_reps()
        qp = self._pool_q(q, pool)
        if arm == "quest":
            s = quest_bound(qp[:, None, :], mn.double(), mx.double())
            if q_null is not None:
                s = s - quest_bound(self._pool_q(q_null, pool)[:, None, :], mn.double(), mx.double())
        elif arm == "mean_cos":
            s = mean_key_cosine(qp[:, None, :], mean.double())
            if q_null is not None:
                s = s - mean_key_cosine(self._pool_q(q_null, pool)[:, None, :], mean.double())
        else:
            raise ValueError(arm)
        dead = torch.tensor([not a for a in self._page_alive])
        s = s.masked_fill(dead[None, :], float("-inf"))
        if head_agg is None:
            return s
        return s.amax(dim=0) if head_agg == "max" else s.mean(dim=0)

    def _page_starts(self) -> np.ndarray:
        return np.asarray([m.span[0] for m in self._meta], dtype=np.int64)

    def exact_page_masses(self, q, pool: str = "amax") -> np.ndarray:
        """Exact per-page attention-mass FRACTIONS (softmax over all alive tokens; averaged over
        heads). Dead pages -> 0. The 'exact-mass mode for tests' of the SS4.2.3 allocator."""
        qp = self._pool_q(q, pool)
        k = self.keys().double()
        logits = torch.einsum("hd,htd->ht", qp, k) / math.sqrt(self.d)
        alive = torch.from_numpy(self._token_alive[: self.n_tok])
        logits = logits.masked_fill(~alive[None, :], float("-inf"))
        p = torch.softmax(logits, dim=-1).numpy()  # [H, T]
        starts = self._page_starts()
        per_head = np.add.reduceat(p, starts, axis=1)  # [H, P] (spans are a contiguous partition)
        return per_head.mean(axis=0)

    def rep_page_masses(self, q, pool: str = "amax") -> np.ndarray:
        """Representative-based mass fractions: page mass ~ count * exp(q.kbar/sqrt(d)) — the
        'fetched-free representatives' whose logits the estimated allocator treats as exact for
        the top ~2% (doc SS4.2.3). Normalized per head over alive pages, then head-averaged."""
        mean, _, _ = self._stacked_reps()
        qp = self._pool_q(q, pool)
        l = torch.einsum("hd,hpd->hp", qp, mean.double()) / math.sqrt(self.d)
        alive = torch.tensor(self._page_alive)
        l = l.masked_fill(~alive[None, :], float("-inf"))
        raw = torch.exp(l - l.amax(dim=1, keepdim=True)) * torch.tensor(self._count, dtype=torch.float64)[None, :]
        raw = raw.masked_fill(~alive[None, :], 0.0)
        frac = raw / raw.sum(dim=1, keepdim=True).clamp_min(1e-300)
        return frac.mean(dim=0).numpy()

    # ---------------------------------------------------------------- SS4.2.3 adaptive budgets
    def crossmodal_adaptive_budget(
        self,
        q,
        q_null=None,
        budget_tokens: int = 0,
        tau: Union[float, Dict[int, float]] = 0.90,
        mass_mode: str = "exact",
        head_agg: str = "max",
    ) -> Tuple[List[int], Dict[str, object]]:
        """Choose the smallest per-modality budgets x_m with West_m(x_m) >= tau_m subject to
        sum_m kappa_m x_m <= B (kappa = actual page token counts); when the constraint binds,
        greedy by marginal mass per token across modality frontiers (doc SS4.2.3). Masses:
        'exact' (tests) or 'estimated' (top ~2% representative logits + a/x+b tail fit)."""
        scores = self.page_scores(q, q_null, arm="quest", head_agg=head_agg).numpy()
        frac = self.exact_page_masses(q) if mass_mode == "exact" else self.rep_page_masses(q)
        mods = sorted({m.modality for m, al in zip(self._meta, self._page_alive) if al})
        tau_of = (lambda m: tau.get(m, 0.90)) if isinstance(tau, dict) else (lambda m: tau)
        per_mod: Dict[int, dict] = {}
        for m in mods:
            idx = np.asarray(
                [i for i in range(self.n_pages) if self._meta[i].modality == m and self._page_alive[i]]
            )
            order = idx[np.argsort(-scores[idx], kind="stable")]
            costs = np.asarray([self._count[i] for i in order], dtype=np.int64)
            if mass_mode == "exact":
                masses = frac[order]
                fit_ab = None
            else:
                n_m = len(order)
                # >=4 exact head points: a 2-point fit of the 2-parameter a/x+b model is
                # degenerate; the ~2% recipe applies in the real regime (thousands of pages).
                head_n = min(n_m, max(4, math.ceil(0.02 * n_m)))
                masses = estimate_masses_powerlaw(frac[order[:head_n]], n_m)
                fit_ab = fit_powerlaw_tail(np.arange(1, head_n + 1), frac[order[:head_n]]) if n_m > 1 else None
            denom = float(masses.sum())
            W = np.cumsum(masses) / max(denom, 1e-300)
            hit = np.nonzero(W >= tau_of(m) - 1e-12)[0]
            x_min = int(hit[0]) + 1 if len(hit) else len(order)
            per_mod[m] = dict(order=order, costs=costs, masses=masses, W=W, x_min=x_min, fit_ab=fit_ab)
        minimal_cost = sum(int(d["costs"][: d["x_min"]].sum()) for d in per_mod.values())
        binding = minimal_cost > budget_tokens
        greedy_order: Optional[List[int]] = None
        if not binding:
            selected = [int(p) for d in per_mod.values() for p in d["order"][: d["x_min"]]]
            take = {m: d["x_min"] for m, d in per_mod.items()}
        else:  # greedy on marginal mass per token across the per-modality frontiers
            greedy_order, selected = [], []
            ptr = {m: 0 for m in per_mod}
            left = int(budget_tokens)
            while True:
                best_m, best_r = None, -1.0
                for m, d in per_mod.items():
                    i = ptr[m]
                    if i < len(d["order"]) and d["costs"][i] <= left:
                        r = d["masses"][i] / max(int(d["costs"][i]), 1)
                        if r > best_r:
                            best_m, best_r = m, r
                if best_m is None:
                    break
                d = per_mod[best_m]
                p = int(d["order"][ptr[best_m]])
                selected.append(p)
                greedy_order.append(p)
                left -= int(d["costs"][ptr[best_m]])
                ptr[best_m] += 1
            take = {m: ptr[m] for m in per_mod}
        tok_by_mod = {
            MOD_NAMES[m]: int(sum(self._count[p] for p in selected if self._meta[p].modality == m))
            for m in mods
        }
        total = max(sum(tok_by_mod.values()), 1)
        report = {
            "binding": binding,
            "greedy_order": greedy_order,
            "modality_token_share": {k: v / total for k, v in tok_by_mod.items()},
            "modality_tokens": tok_by_mod,
            "per_modality": {
                MOD_NAMES[m]: {
                    "x_min": d["x_min"],
                    "taken": take[m],
                    "W_achieved": float(d["W"][take[m] - 1]) if take[m] else 0.0,
                    "fit_ab": d["fit_ab"],
                }
                for m, d in per_mod.items()
            },
        }
        return sorted(int(p) for p in selected), report

    # ---------------------------------------------------------------- SS4.2.4 stratified SNIS
    def _stream_t_extent(self) -> Tuple[int, int]:
        lo = min(m.t_range[0] for m, a in zip(self._meta, self._page_alive) if a)
        hi = max(m.t_range[1] for m, a in zip(self._meta, self._page_alive) if a)
        return lo, hi + 1

    def page_stratum(self, page: int, n_strata: int) -> int:
        lo, hi = self._stream_t_extent()
        mid = 0.5 * (self._meta[page].t_range[0] + self._meta[page].t_range[1])
        s = int((mid - lo) / max(hi - lo, 1e-9) * n_strata)
        return min(max(s, 0), n_strata - 1)

    def stratified_snis_sample(
        self,
        scores: np.ndarray,
        exclude: Set[int],
        n_strata: int,
        m_per_stratum: int,
        lam: float,
        T0: float,
        seed: int,
        protected_tokens: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, float], Dict[str, object]]:
        """Per-time-stratum sampling with the floor-mixed proposal
        p_P ~ (1-lam)*softmax(s(P;q)/T0 within stratum) + lam*(1/|B_s|)  (doc SS4.2.4 step 3).
        Draw scheme: m_s categorical draws WITH replacement per stratum, keep distinct pages;
        the exact inclusion probability is then pi_P = 1 - (1 - p_P)^{m_s}, so Horvitz-Thompson
        weights w_j/pi_j make numerator and denominator of the SNIS estimator unbiased while
        every non-empty stratum contributes >= 1 page on every draw (coverage by construction).
        Pages overlapping protected (sink/local) tokens are excluded from the sampling universe
        (documented bias, zero when n_sink = n_local = 0 or page-aligned)."""
        rng = np.random.default_rng(seed)
        universe = []
        for i in range(self.n_pages):
            if i in exclude or not self._page_alive[i]:
                continue
            if protected_tokens is not None and protected_tokens[self._meta[i].span[0] : self._meta[i].span[1]].any():
                continue
            universe.append(i)
        pi: Dict[int, float] = {}
        touched = 0
        strata: Dict[int, List[int]] = {}
        for p in universe:
            strata.setdefault(self.page_stratum(p, n_strata), []).append(p)
        for s, members in sorted(strata.items()):
            sc = np.asarray([scores[p] for p in members], dtype=np.float64)
            soft = MC.softmax(sc / max(T0, 1e-9))
            p_vec = (1.0 - lam) * soft + lam / len(members)
            p_vec = p_vec / p_vec.sum()
            draws = rng.choice(len(members), size=m_per_stratum, replace=True, p=p_vec)
            got = sorted(set(int(x) for x in draws))
            if got:
                touched += 1
            for j in got:
                pi[members[j]] = float(1.0 - (1.0 - p_vec[j]) ** m_per_stratum)
        info = {"n_strata_nonempty": len(strata), "n_strata_touched": touched, "universe": len(universe)}
        return pi, info

    # ---------------------------------------------------------------- SS4.1-6 AV pairing
    def _apply_av_pairing(
        self, selected: Set[int], scores: np.ndarray, lam_pair: float
    ) -> Tuple[Set[int], List[int]]:
        """Selected VIDEO page pulls co-temporal AUDIO pages (same chunk_id) at discount
        lam_pair in [0,1]. Rule: an audio page is admitted iff its within-audio score percentile
        >= 1 - lam_pair (lam_pair = 1 -> forced pairing regardless of score; 0 -> off).
        Deterministic knob; budget overshoot from pairing is reported, not silently swapped."""
        if lam_pair <= 0.0:
            return selected, []
        audio = [i for i in range(self.n_pages) if self._meta[i].modality == MOD_AUDIO and self._page_alive[i]]
        if not audio:
            return selected, []
        a_scores = np.asarray([scores[i] for i in audio])
        ranks = np.argsort(np.argsort(a_scores, kind="stable"), kind="stable")
        pct = {p: (ranks[j] / max(len(audio) - 1, 1)) for j, p in enumerate(audio)}
        by_chunk: Dict[int, List[int]] = {}
        for p in audio:
            by_chunk.setdefault(self._meta[p].chunk_id, []).append(p)
        added: List[int] = []
        for p in sorted(selected):
            m = self._meta[p]
            if m.modality != MOD_VIDEO or m.chunk_id < 0:
                continue
            for ap in by_chunk.get(m.chunk_id, []):
                if ap not in selected and (lam_pair >= 1.0 or pct[ap] >= 1.0 - lam_pair):
                    selected.add(ap)
                    added.append(ap)
        return selected, added

    # ---------------------------------------------------------------- retrieval
    def resident_token_idx(self) -> Tuple[np.ndarray, np.ndarray]:
        """The flagged 'GPU-resident' set: sink tokens (first n_sink alive) + local window
        (last n_local alive). On this CPU core they are ordinary CPU indices."""
        alive = np.nonzero(self._token_alive[: self.n_tok])[0]
        return alive[: self.n_sink], alive[len(alive) - min(self.n_local, len(alive)) :]

    def _fill_budget(self, order: Sequence[int], budget: int) -> List[int]:
        out, left = [], int(budget)
        for p in order:
            c = self._count[p]
            if c <= left:
                out.append(int(p))
                left -= c
        return out

    def retrieve(
        self,
        q,
        q_null=None,
        budget_tokens: int = 256,
        mode: str = "iceberg_topk",
        tau: Union[float, Dict[int, float]] = 0.90,
        mass_mode: str = "estimated",
        k_top: Optional[int] = None,
        n_strata: int = 12,
        m_per_stratum: int = 1,
        lam_strat: float = 0.3,
        T0: float = 1.0,
        lam_pair: float = 0.0,
        seed: int = 0,
        include_sinks: bool = True,
        include_local: bool = True,
        head_agg: str = "max",
    ) -> WorkingSet:
        """Select the working set = [sinks | pages | local window] (doc SS4.2.5).

        modes: 'iceberg_topk' (calibrated Quest score, fill budget), 'iceberg_adaptive'
        (SS4.2.3 allocator), 'iceberg_hybrid' (top-k + stratified SNIS), 'iceberg_sampled'
        (pure sampled), and baselines 'random_pages', 'sink_window' (StreamingLLM),
        'rekv_mean' (head-SHARED mean-key cosine, mean-pooled question rep, doc SS2.2 ReKV).
        budget_tokens counts selected PAGE tokens; sinks/local are overhead (flags)."""
        report: Dict[str, object] = {"mode": mode}
        page_pi: Dict[int, float] = {}
        paired: List[int] = []
        sink_idx, local_idx = self.resident_token_idx()
        if not include_sinks:
            sink_idx = sink_idx[:0]
        if not include_local:
            local_idx = local_idx[:0]
        protected = np.zeros(self.n_tok, dtype=bool)
        protected[sink_idx] = True
        protected[local_idx] = True

        if mode == "sink_window":
            alive = np.nonzero(self._token_alive[: self.n_tok])[0]
            window = alive[len(alive) - min(budget_tokens, len(alive)) :]
            tok_w = {int(t): 1.0 for t in np.concatenate([sink_idx, window])}
            return self._assemble(tok_w, [], report)

        scores_np = None
        if mode in ("iceberg_topk", "iceberg_adaptive", "iceberg_hybrid", "iceberg_sampled"):
            scores_np = self.page_scores(q, q_null, arm="quest", head_agg=head_agg).numpy()
        elif mode == "rekv_mean":
            scores_np = self.page_scores(q, None, arm="mean_cos", head_agg="mean", pool="mean").numpy()

        if mode in ("iceberg_topk", "rekv_mean"):
            order = np.argsort(-scores_np, kind="stable")
            order = [int(p) for p in order if self._page_alive[p]]
            selected = set(self._fill_budget(order, budget_tokens))
        elif mode == "iceberg_adaptive":
            sel, rep = self.crossmodal_adaptive_budget(
                q, q_null, budget_tokens, tau=tau, mass_mode=mass_mode, head_agg=head_agg
            )
            selected = set(sel)
            report.update(rep)
        elif mode == "random_pages":
            rng = np.random.default_rng(seed)
            alive_pages = [i for i in range(self.n_pages) if self._page_alive[i]]
            order = [alive_pages[i] for i in rng.permutation(len(alive_pages))]
            selected = set(self._fill_budget(order, budget_tokens))
        elif mode in ("iceberg_hybrid", "iceberg_sampled"):
            if mode == "iceberg_sampled":
                kt = 0
            else:
                kt = k_top if k_top is not None else max(1, (budget_tokens // self.page_size) // 2)
            order = np.argsort(-scores_np, kind="stable")
            top = [int(p) for p in order if self._page_alive[p]][:kt]
            selected = set(top)
            page_pi, s_info = self.stratified_snis_sample(
                scores_np, selected, n_strata, m_per_stratum, lam_strat, T0, seed, protected
            )
            selected |= set(page_pi)
            report["snis"] = s_info
        else:
            raise ValueError(f"unknown mode {mode}")

        if lam_pair > 0.0 and mode.startswith("iceberg"):
            selected, paired = self._apply_av_pairing(set(selected), scores_np, lam_pair)
            report["paired_pages"] = paired

        tok_w: Dict[int, float] = {int(t): 1.0 for t in np.concatenate([sink_idx, local_idx])}
        for p in sorted(selected):
            a, b = self._meta[p].span
            w = 1.0 / page_pi[p] if p in page_pi else 1.0
            for t in range(a, b):
                if self._token_alive[t] and t not in tok_w:
                    tok_w[t] = w
        mods_tok = {name: 0 for name in MOD_NAMES.values()}
        for p in selected:
            mods_tok[MOD_NAMES[self._meta[p].modality]] += self._count[p]
        tot = max(sum(mods_tok.values()), 1)
        report["modality_token_share"] = report.get(
            "modality_token_share", {k: v / tot for k, v in mods_tok.items()}
        )
        report["n_pages_selected"] = len(selected)
        report["page_tokens_selected"] = int(sum(self._count[p] for p in selected))
        return self._assemble(tok_w, sorted(selected), report)

    def _assemble(self, tok_w: Dict[int, float], pages: List[int], report: Dict) -> WorkingSet:
        idx = np.asarray(sorted(tok_w), dtype=np.int64)
        w = np.asarray([tok_w[t] for t in idx], dtype=np.float64)
        return WorkingSet(
            token_idx=torch.from_numpy(idx), page_idx=pages, snis_w=torch.from_numpy(w), report=report
        )

    def gather(self, ws: WorkingSet) -> Tuple[torch.Tensor, torch.Tensor]:
        """One bulk gather of (K, V) for the working set — the CPU analogue of the single
        CPU->GPU transfer per layer per question (doc SS4.1)."""
        return self.keys()[:, ws.token_idx], self.values()[:, ws.token_idx]

    # ---------------------------------------------------------------- attention references
    def full_attention(self, q, pool: str = "amax") -> torch.Tensor:
        """Reference full attention over ALL alive tokens (float64). [H, d] output."""
        alive = np.nonzero(self._token_alive[: self.n_tok])[0]
        return self.subset_attention(q, torch.from_numpy(alive), pool=pool)

    def subset_attention(
        self,
        q,
        ws: Union[WorkingSet, torch.Tensor, np.ndarray],
        snis_w: Optional[torch.Tensor] = None,
        pool: str = "amax",
    ) -> torch.Tensor:
        """Subset attention with optional SNIS weights (doc SS4.2.4 estimator, exactly):
        Attn_hat = [sum_T w_j v_j + sum_samp (w_j/pi_j) v_j] / [same weights], w_j = exp(q.k_j/sqrt(d));
        the 1/pi reweighting enters BEFORE the softmax normalization via snis_w."""
        if isinstance(ws, WorkingSet):
            idx, w = ws.token_idx, ws.snis_w
        else:
            idx = torch.as_tensor(np.asarray(ws), dtype=torch.long)
            w = torch.ones(len(idx), dtype=torch.float64) if snis_w is None else torch.as_tensor(snis_w, dtype=torch.float64)
        qp = self._pool_q(q, pool)
        kg = self.keys()[:, idx].double()
        vg = self.values()[:, idx].double()
        logits = torch.einsum("hd,hsd->hs", qp, kg) / math.sqrt(self.d)
        logits = logits - logits.amax(dim=1, keepdim=True)
        wt = torch.exp(logits) * w[None, :]
        return torch.einsum("hs,hsd->hd", wt, vg) / wt.sum(dim=1, keepdim=True)

    def missed_mass(self, q, token_idx, pool: str = "amax") -> torch.Tensor:
        """epsilon(q, S) = sum_{j not in S} exp(q.k_j/sqrt(d)) / Z over alive tokens (doc SS4.2.1)."""
        qp = self._pool_q(q, pool)
        idx = torch.as_tensor(np.asarray(token_idx), dtype=torch.long)
        k = self.keys().double()
        logits = torch.einsum("hd,htd->ht", qp, k) / math.sqrt(self.d)
        alive = torch.from_numpy(self._token_alive[: self.n_tok])
        logits = logits.masked_fill(~alive[None, :], float("-inf"))
        m = logits.amax(dim=1, keepdim=True)
        Z = torch.exp(logits - m).sum(dim=1)
        Zs = torch.exp(logits[:, idx] - m).sum(dim=1)
        return 1.0 - Zs / Z

    def page_mass_readout(self, q, ws: WorkingSet, pages: Sequence[int], pool: str = "amax") -> float:
        """Count-proxy readout: SNIS-weighted softmax mass on the given pages within the working
        set (head-averaged). Used by c5(c) and the P2/P4 proxies."""
        qp = self._pool_q(q, pool)
        idx = ws.token_idx
        kg = self.keys()[:, idx].double()
        logits = torch.einsum("hd,hsd->hs", qp, kg) / math.sqrt(self.d)
        logits = logits - logits.amax(dim=1, keepdim=True)
        wt = torch.exp(logits) * ws.snis_w[None, :]
        page_set = set()
        for p in pages:
            a, b = self._meta[p].span
            page_set.update(range(a, b))
        mask = torch.tensor([int(t) in page_set for t in idx.tolist()])
        share = wt[:, mask].sum(dim=1) / wt.sum(dim=1)
        return float(share.mean())

    # ---------------------------------------------------------------- eviction simulator (P4)
    def evict_snapkv_lite(self, budget_tokens: int, q_obs, protect_resident: bool = True) -> Dict[str, int]:
        """SnapKV-lite: PERMANENTLY drop low-attention pages keyed on the observed query's exact
        attention masses (the eviction pole of doc SS4.6-P4; irreversible — no resurrect API).
        Keeps sinks + local window (SnapKV's observation window) when protect_resident."""
        frac = self.exact_page_masses(q_obs)
        protected_pages: Set[int] = set()
        if protect_resident:
            sink_idx, local_idx = self.resident_token_idx()
            prot = np.zeros(self.n_tok, dtype=bool)
            prot[sink_idx] = True
            prot[local_idx] = True
            for i, m in enumerate(self._meta):
                if prot[m.span[0] : m.span[1]].any():
                    protected_pages.add(i)
        order = [
            int(p)
            for p in np.argsort(-frac, kind="stable")
            if self._page_alive[p] and p not in protected_pages
        ]
        keep = set(self._fill_budget(order, budget_tokens)) | protected_pages
        dropped_pages = dropped_tokens = 0
        for i in range(self.n_pages):
            if self._page_alive[i] and i not in keep:
                self._page_alive[i] = False
                a, b = self._meta[i].span
                self._token_alive[a:b] = False
                dropped_pages += 1
                dropped_tokens += b - a
        return {
            "kept_pages": int(sum(self._page_alive)),
            "dropped_pages": dropped_pages,
            "dropped_tokens": dropped_tokens,
            "kept_tokens": int(self._token_alive[: self.n_tok].sum()),
        }

    # ---------------------------------------------------------------- snapshot / rollback / clone
    def snapshot(self) -> Dict[str, object]:
        """Mark the media-store boundary before appending question/answer KV. rollback() restores
        the store byte-identically (multi-query serving is exact under causality, doc SS2.6/SS4.3)."""
        last = None
        if self._meta:
            last = {
                "meta": replace(self._meta[-1]),
                "count": self._count[-1],
                "sum": self._sum_k[-1].clone(),
                "min": self._min_k[-1].clone(),
                "max": self._max_k[-1].clone(),
                "alive": self._page_alive[-1],
            }
        return {"n_tok": self.n_tok, "n_pages": self.n_pages, "last": last}

    def rollback(self, snap: Dict[str, object]) -> None:
        n_tok, n_pages = int(snap["n_tok"]), int(snap["n_pages"])
        assert n_tok <= self.n_tok and n_pages <= self.n_pages
        self.n_tok = n_tok
        self._mod_ids = self._mod_ids[:n_tok]
        self._t_ids = self._t_ids[:n_tok]
        self._token_alive = self._token_alive[:n_tok]
        for lst in (self._meta, self._count, self._sum_k, self._min_k, self._max_k, self._page_alive):
            del lst[n_pages:]
        if snap["last"] is not None and n_pages:
            L = snap["last"]
            self._meta[-1] = replace(L["meta"])
            self._count[-1] = L["count"]
            self._sum_k[-1] = L["sum"].clone()
            self._min_k[-1] = L["min"].clone()
            self._max_k[-1] = L["max"].clone()
            self._page_alive[-1] = L["alive"]
        self._rep_cache = None

    def clone(self) -> "IcebergStore":
        s = IcebergStore(
            self.H, self.d, self.page_size, self.n_sink, self.n_local, self.dtype, False, self.layer_idx
        )
        s.n_tok = self.n_tok
        if self.n_tok:
            s._ensure_capacity(self.n_tok)
            s._k[:, : self.n_tok] = self.keys().clone()
            s._v[:, : self.n_tok] = self.values().clone()
        s._mod_ids = self._mod_ids.copy()
        s._t_ids = self._t_ids.copy()
        s._token_alive = self._token_alive.copy()
        s._meta = [replace(m) for m in self._meta]
        s._count = list(self._count)
        s._sum_k = [t.clone() for t in self._sum_k]
        s._min_k = [t.clone() for t in self._min_k]
        s._max_k = [t.clone() for t in self._max_k]
        s._page_alive = list(self._page_alive)
        return s


# ----------------------------------------------------------------------------- HF adapter (gated)
_ADAPTER_GATE = (
    "SKELETON-GPU-GATED (doc SS4.3) — dispatch steps, in order:\n"
    " 1) transformers >= 4.52 v5 Cache API: subclass CacheLayerMixin (update()/get_mask_sizes()/"
    "offload()/prefetch(), dedicated prefetch CUDA stream); build Cache(layers=[IcebergLayer()...]).\n"
    " 2) Qwen2_5OmniThinkerForConditionalGeneration has exactly ONE cache call site:\n"
    "    key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)\n"
    "    Keys arrive POST-RoPE -> store post-RoPE, NEVER renumber positions inside the trained\n"
    "    32K window (softmax is order-invariant over the gathered set). Talker is never loaded.\n"
    " 3) Exact chunked prefill: feed TMRoPE-native 2-s AV chunks; chunk N attends over the full\n"
    "    KV of chunks 1..N-1 (bitwise-equivalent to one-shot prefill under causality).\n"
    " 4) Per-question loop: question-only forward -> pooled query states per (layer, KV-head)\n"
    "    (max over the 7/8 query heads sharing each KV head) -> layer.retrieve(...) -> generate\n"
    "    -> layer.rollback(). rope_deltas bookkeeping: Omni caches rope_deltas per sequence;\n"
    "    snapshot/restore them per question so positions continue correctly across questions.\n"
    " 5) Acceptance test: retrieval at 100% budget must reproduce full-cache logits (bitwise,\n"
    "    minus kernel nondeterminism) BEFORE any budgeted run.\n"
    " 6) No output_attentions anywhere (tf sdpa returns None — the O13 trap); all scoring is our\n"
    "    own matmul against stored representatives. IPv4 forced for HF downloads (fenhabbanis)."
)


class IcebergHFAdapter:
    """Qwen2.5-Omni Thinker wiring for IcebergStore — SKELETON-GPU-GATED, not runnable here.

    Nothing in this class touches the GPU or the network at import time; `transformers` is
    imported lazily inside load_model() only. Every method raises NotImplementedError carrying
    the precise dispatch steps (see _ADAPTER_GATE). No fake completeness.
    """

    def __init__(self, model_id: str = "Qwen/Qwen2.5-Omni-3B", n_sink: int = 128, n_local: int = 1536):
        self.model_id, self.n_sink, self.n_local = model_id, n_sink, n_local
        self.model = None

    def load_model(self):
        import importlib

        transformers = importlib.import_module("transformers")  # lazy; GPU-gated path only
        raise NotImplementedError(
            f"IcebergHFAdapter.load_model (transformers {transformers.__version__} found):\n" + _ADAPTER_GATE
        )

    def build_cache(self, n_layers: int):
        raise NotImplementedError("IcebergHFAdapter.build_cache:\n" + _ADAPTER_GATE)

    def prefill_media(self, media_path: str):
        raise NotImplementedError("IcebergHFAdapter.prefill_media (exact chunked prefill):\n" + _ADAPTER_GATE)

    def answer_question(self, question: str, budget_tokens: int):
        raise NotImplementedError("IcebergHFAdapter.answer_question (per-question retrieval loop):\n" + _ADAPTER_GATE)

    def acceptance_test_100pct(self):
        raise NotImplementedError("IcebergHFAdapter.acceptance_test_100pct:\n" + _ADAPTER_GATE)


# ============================================================================= selftests
def _mk_av_stream(
    n_chunks: int, n_vid: int, n_aud: int, d: int, H: int, seed: int, t0_chunk: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Interleaved TMRoPE-style AV stream: per 2-s chunk, n_vid video tokens THEN n_aud audio
    tokens (vision first, audio second — doc SS2.5); temporal ids stay inside the chunk."""
    rng = MC.get_rng(seed)
    mods, ts = [], []
    for c in range(t0_chunk, t0_chunk + n_chunks):
        for j in range(n_vid):
            mods.append(MOD_VIDEO)
            ts.append(c * T_IDS_PER_CHUNK + 25 * ((2 * j) // max(n_vid, 1)))
        for j in range(n_aud):
            mods.append(MOD_AUDIO)
            ts.append(c * T_IDS_PER_CHUNK + min(int(j * T_IDS_PER_CHUNK / max(n_aud, 1)), T_IDS_PER_CHUNK - 1))
    T = len(mods)
    k = torch.tensor(rng.normal(size=(H, T, d)), dtype=torch.float32)
    v = torch.tensor(rng.normal(size=(H, T, d)), dtype=torch.float32)
    return k, v, np.asarray(mods), np.asarray(ts)


def _fingerprint(s: IcebergStore) -> tuple:
    mean, mn, mx = s._stacked_reps()
    return (
        s.keys().clone(),
        s.values().clone(),
        s._mod_ids.copy(),
        s._t_ids.copy(),
        tuple(m.as_tuple() for m in s._meta),
        tuple(s._count),
        mean.clone(),
        mn.clone(),
        mx.clone(),
        s.n_tok,
        s.n_pages,
        s._token_alive.copy(),
        tuple(s._page_alive),
    )


def _fp_equal(a: tuple, b: tuple) -> bool:
    for x, y in zip(a, b):
        if isinstance(x, torch.Tensor):
            if not torch.equal(x, y):
                return False
        elif isinstance(x, np.ndarray):
            if not np.array_equal(x, y):
                return False
        elif x != y:
            return False
    return True


def _c1_quest_bound_property() -> None:
    rng = MC.get_rng(101)
    for _ in range(500):
        L, d = int(rng.integers(1, 17)), 24
        K = torch.tensor(rng.normal(size=(L, d)))
        q = torch.tensor(rng.normal(size=(d,)))
        U = float(quest_bound(q, K.amin(0), K.amax(0)))
        assert U >= float((K @ q).max()) - 1e-6
    # the doc's walked d=2 toy example reproduces U = 1.4 exactly (SS4.2.2)
    q = torch.tensor([0.9, -1.0], dtype=torch.float64)
    mn, mx = torch.tensor([0.2, -0.5], dtype=torch.float64), torch.tensor([1.0, 0.8], dtype=torch.float64)
    U = float(quest_bound(q, mn, mx))
    assert abs(U - 1.4) < 1e-12, U
    assert abs(float(q @ torch.tensor([1.0, -0.5], dtype=torch.float64)) - 1.4) < 1e-12  # tight here


def _c2_modality_pure_paging() -> None:
    H, d = 2, 8
    k, v, mods, ts = _mk_av_stream(n_chunks=6, n_vid=37, n_aud=13, d=d, H=H, seed=202)
    # text prefix (system prompt) ahead of the media
    rng = MC.get_rng(203)
    kt = torch.tensor(rng.normal(size=(H, 10, d)), dtype=torch.float32)
    vt = torch.tensor(rng.normal(size=(H, 10, d)), dtype=torch.float32)
    k = torch.cat([kt, k], dim=1)
    v = torch.cat([vt, v], dim=1)
    mods = np.concatenate([np.full(10, MOD_TEXT), mods])
    ts = np.concatenate([np.arange(10), ts])
    one = IcebergStore(H, d, n_sink=0, n_local=0)
    one.append(k, v, mods, ts)
    one.validate_pages()
    for m in one._meta:
        assert m.n_tok <= PAGE_SIZE
        seg = mods[m.span[0] : m.span[1]]
        assert (seg == m.modality).all(), "page straddles a modality boundary"
        if m.modality != MOD_TEXT:
            assert (ts[m.span[0] : m.span[1]] // T_IDS_PER_CHUNK == m.chunk_id).all()
    # per chunk: 37 video -> pages (16,16,5); 13 audio -> one page of 13
    vid_pages = [m for m in one._meta if m.modality == MOD_VIDEO]
    aud_pages = [m for m in one._meta if m.modality == MOD_AUDIO]
    assert len(vid_pages) == 18 and len(aud_pages) == 6
    assert sorted(m.n_tok for m in vid_pages)[:6] == [5] * 6  # one 5-token remainder per chunk
    assert all(m.n_tok == 13 for m in aud_pages)
    assert sorted({m.chunk_id for m in vid_pages}) == list(range(6))
    # sliced appends must produce IDENTICAL pages (open-page continuation across calls)
    sl = IcebergStore(H, d, n_sink=0, n_local=0)
    cuts = [0, 7, 23, 60, 61, 150, 310]
    for a, b in zip(cuts, cuts[1:] + [k.shape[1]]):
        sl.append(k[:, a:b], v[:, a:b], mods[a:b], ts[a:b])
    sl.validate_pages()
    assert [m.as_tuple() for m in sl._meta] == [m.as_tuple() for m in one._meta]
    assert _fp_equal(_fingerprint(sl), _fingerprint(one))


def _mk_random_store(H: int, d: int, T: int, seed: int, **kw) -> IcebergStore:
    k, v, mods, ts = _mk_av_stream(n_chunks=max(1, T // 32), n_vid=20, n_aud=12, d=d, H=H, seed=seed)
    s = IcebergStore(H, d, **kw)
    s.append(k[:, :T], v[:, :T], mods[:T], ts[:T])
    return s


def _c3_full_budget_equivalence() -> None:
    H, d, T = 4, 32, 320
    s = _mk_random_store(H, d, T, seed=303, n_sink=8, n_local=32)
    rng = MC.get_rng(304)
    for i in range(3):
        q = torch.tensor(rng.normal(size=(H, 5, d)))  # [H, n_qtok, d] — pooled inside
        ws = s.retrieve(q, budget_tokens=s.n_tok, mode="iceberg_topk")
        assert len(ws.token_idx) == s.n_tok, "100% budget must cover every token"
        full = s.full_attention(q)
        sub = s.subset_attention(q, ws)
        assert torch.allclose(sub, full, atol=1e-5), f"acceptance test failed (q{i})"


def _c4_missed_mass_bound() -> None:
    H, d, T = 2, 16, 256
    s = _mk_random_store(H, d, T, seed=404, n_sink=0, n_local=0)
    rng = MC.get_rng(405)
    vmax = s.values().double().norm(dim=-1).amax(dim=1)  # [H] max_j ||v_j||
    eps_all, err_all = [], []
    for qi in range(2):
        q = torch.tensor(rng.normal(size=(H, d)))
        full = s.full_attention(q)
        for _ in range(40):
            size = int(rng.integers(8, T - 16))
            idx = np.sort(rng.choice(T, size=size, replace=False))
            sub = s.subset_attention(q, idx)
            eps = s.missed_mass(q, idx)
            err = (full - sub).norm(dim=-1)
            bound = 2.0 * eps * vmax
            assert (err <= bound + 1e-9).all(), "SS4.2.1 inequality violated"
            eps_all.extend(eps.tolist())
            err_all.extend(err.tolist())
    rho = MC.spearman_corr(eps_all, err_all)
    assert rho > 0.8, f"error should track missed mass, spearman={rho:.3f}"


def _mk_bark_store() -> Tuple[IcebergStore, torch.Tensor, List[int], List[int]]:
    """Doc SS4.2.4 walked-example shape: 96 audio pages (16 tok each) = 12 strata x 8 pages;
    12 bark pages, ONE per stratum; 21 loud decoy pages clustered in strata 0-2 ('one loud
    cluster'); the rest near-zero distractors. Values: barks -> e0, decoys -> e1, rest -> e2."""
    H, d, P = 2, 16, 96
    rng = MC.get_rng(505)
    T = P * PAGE_SIZE
    u_b, u_d = torch.zeros(d), torch.zeros(d)
    u_b[3], u_d[7] = 1.0, 1.0
    barks = [s * 8 + (3 * s) % 8 for s in range(12)]
    decoys = [p for st in range(3) for p in range(st * 8, st * 8 + 8) if p not in barks][:21]
    k = torch.tensor(rng.normal(size=(1, T, d)) * 0.05, dtype=torch.float32).repeat(H, 1, 1)
    v = torch.zeros(H, T, d)
    v[:, :, 2] = 1.0  # distractor value = e2
    for p in barks:
        a, b = p * PAGE_SIZE, (p + 1) * PAGE_SIZE
        k[:, a:b] = 3.0 * u_b + 0.01 * torch.tensor(rng.normal(size=(b - a, d)), dtype=torch.float32)
        v[:, a:b] = 0.0
        v[:, a:b, 0] = 1.0
    for p in decoys:
        a, b = p * PAGE_SIZE, (p + 1) * PAGE_SIZE
        k[:, a:b] = 3.5 * u_d + 0.01 * torch.tensor(rng.normal(size=(b - a, d)), dtype=torch.float32)
        v[:, a:b] = 0.0
        v[:, a:b, 1] = 1.0
    mods = np.full(T, MOD_AUDIO)
    ts = (np.arange(T) // PAGE_SIZE) * T_IDS_PER_CHUNK + (np.arange(T) % PAGE_SIZE)
    s = IcebergStore(H, d, n_sink=0, n_local=0)
    s.append(k, v, mods, ts)
    q = (8.0 * (u_b + u_d)).unsqueeze(0).repeat(H, 1)
    return s, q, barks, decoys


def _c5_snis_unbiased_and_coverage() -> None:
    s, q, barks, _ = _mk_bark_store()
    full = s.full_attention(q)
    full_share = float(s.exact_page_masses(q)[barks].sum())
    # matched budget: hybrid = 12 top + 12 sampled (1/stratum, exactly) = 24 pages = 384 tokens
    ws_t = s.retrieve(q, budget_tokens=24 * PAGE_SIZE, mode="iceberg_topk")
    n_bark_topk = len(set(ws_t.page_idx) & set(barks))
    assert n_bark_topk <= 5, f"top-k should miss most dispersed barks, saw {n_bark_topk}"
    err_topk = float((s.subset_attention(q, ws_t) - full).norm() / full.norm())
    proxy_topk = s.page_mass_readout(q, ws_t, barks)
    # (a) coverage: strata touched, averaged over 50 sampling seeds
    touched = []
    for seed in range(50):
        ws = s.retrieve(q, mode="iceberg_hybrid", k_top=12, n_strata=12, m_per_stratum=1,
                        lam_strat=0.3, T0=1.0, seed=seed)
        strata = {s.page_stratum(p, 12) for p in ws.page_idx}
        touched.append(len(strata))
    assert np.mean(touched) >= 10.0, f"hybrid must cover >=10/12 strata, got {np.mean(touched):.2f}"
    # (b) SNIS mean over 200 seeds approaches full attention; top-k >= 2x that error
    outs, proxies = [], []
    for seed in range(200):
        ws = s.retrieve(q, mode="iceberg_hybrid", k_top=12, n_strata=12, m_per_stratum=1,
                        lam_strat=0.3, T0=1.0, seed=seed)
        outs.append(s.subset_attention(q, ws))
        proxies.append(s.page_mass_readout(q, ws, barks))
    mean_out = torch.stack(outs).mean(dim=0)
    err_hyb = float((mean_out - full).norm() / full.norm())
    assert err_hyb < 0.10, f"hybrid SNIS mean rel err {err_hyb:.3f} >= 10%"
    assert err_topk >= 2.0 * err_hyb, f"topk {err_topk:.3f} not >= 2x hybrid {err_hyb:.3f}"
    # (c) count-proxy readout: hybrid within 15% of full; pure top-k underestimates by > 30%
    proxy_hyb = float(np.mean(proxies))
    assert abs(proxy_hyb - full_share) / full_share < 0.15, (proxy_hyb, full_share)
    assert (full_share - proxy_topk) / full_share > 0.30, (proxy_topk, full_share)
    # pure-sampled mode smoke: runs, finite HT weights >= 1, full stratum coverage
    ws_s = s.retrieve(q, mode="iceberg_sampled", n_strata=12, m_per_stratum=2, lam_strat=0.3, seed=0)
    assert torch.isfinite(ws_s.snis_w).all() and (ws_s.snis_w >= 1.0 - 1e-12).all()
    assert len({s.page_stratum(p, 12) for p in ws_s.page_idx}) == 12


def _mk_two_mod_store(seed: int, d: int = 16, H: int = 2) -> Tuple[IcebergStore, torch.Tensor, torch.Tensor]:
    """AV store with planted per-modality evidence directions; audio pages cost 8 tokens,
    video pages 16 (different kappa_m). Returns (store, q_audio, q_video)."""
    rng = MC.get_rng(seed)
    n_chunks = 12
    u_a, u_v = torch.zeros(d), torch.zeros(d)
    u_a[1], u_v[5] = 1.0, 1.0
    mods, ts = [], []
    for c in range(n_chunks):
        mods += [MOD_VIDEO] * 16 + [MOD_AUDIO] * 8
        ts += [c * T_IDS_PER_CHUNK] * 16 + [c * T_IDS_PER_CHUNK + j for j in range(8)]
    T = len(mods)
    k = torch.tensor(rng.normal(size=(1, T, d)) * 0.05, dtype=torch.float32).repeat(H, 1, 1)
    v = torch.tensor(rng.normal(size=(H, T, d)) * 0.1, dtype=torch.float32)
    mods_np, ts_np = np.asarray(mods), np.asarray(ts)
    # evidence: audio chunks 2..5 keys ~ scaled u_a (descending); video chunks 1..3 ~ scaled u_v
    for i, c in enumerate([2, 3, 4, 5]):
        sel = (mods_np == MOD_AUDIO) & (ts_np // T_IDS_PER_CHUNK == c)
        k[:, torch.from_numpy(np.nonzero(sel)[0])] = (3.5 - 0.5 * i) * u_a
    for i, c in enumerate([1, 2, 3]):
        sel = (mods_np == MOD_VIDEO) & (ts_np // T_IDS_PER_CHUNK == c)
        k[:, torch.from_numpy(np.nonzero(sel)[0])] = (3.5 - 0.5 * i) * u_v
    s = IcebergStore(H, d, n_sink=0, n_local=0)
    s.append(k, v, mods_np, ts_np)
    qa = (6.0 * u_a).unsqueeze(0).repeat(H, 1)
    qv = (6.0 * u_v).unsqueeze(0).repeat(H, 1)
    return s, qa, qv


def _c6_adaptive_budget() -> None:
    # (i) exact-mass mode picks the MINIMAL page count for tau=0.90 — brute-force verified
    for seed in range(3):
        rng = MC.get_rng(600 + seed)
        d, H, n_pages = 16, 2, 20
        u = torch.zeros(d)
        u[0] = 1.0
        T = n_pages * 8
        scale = rng.uniform(0.0, 6.0, size=n_pages)
        k = torch.zeros(1, T, d)
        for p in range(n_pages):
            k[0, p * 8 : (p + 1) * 8] = float(scale[p]) * u + 0.02 * torch.tensor(
                rng.normal(size=(8, d)), dtype=torch.float32
            )
        k = k.repeat(H, 1, 1)
        v = torch.tensor(rng.normal(size=(H, T, d)), dtype=torch.float32)
        ts = (np.arange(T) // 8) * T_IDS_PER_CHUNK + (np.arange(T) % 8)
        s = IcebergStore(H, d, page_size=8, n_sink=0, n_local=0)
        s.append(k, v, np.full(T, MOD_AUDIO), ts)
        q = (8.0 * u).unsqueeze(0).repeat(H, 1)
        sel, rep = s.crossmodal_adaptive_budget(q, budget_tokens=10**9, tau=0.90, mass_mode="exact")
        # brute force: same score order, exact cumulative mass, first prefix >= 0.90
        order = np.argsort(-s.page_scores(q).numpy(), kind="stable")
        frac = s.exact_page_masses(q)
        cum = np.cumsum(frac[order]) / frac.sum()
        brute = int(np.nonzero(cum >= 0.90 - 1e-12)[0][0]) + 1
        assert len(sel) == brute == rep["per_modality"]["audio"]["x_min"]
        assert rep["per_modality"]["audio"]["W_achieved"] >= 0.90 - 1e-9
        if brute > 1:  # direct minimality: one fewer page misses the target
            assert cum[brute - 2] < 0.90
        # estimated-mode smoke: plumbing + the safe-side property on this concentrated toy —
        # with the >=4-point head floor and the sortedness cap the estimator may over-fetch
        # but must not under-fetch the exact-mode minimum here. Estimator ACCURACY in its
        # real regime (thousands of pages, genuine power-law tail) is c8's job, not this toy's.
        sel_e, rep_e = s.crossmodal_adaptive_budget(q, budget_tokens=10**9, tau=0.90, mass_mode="estimated")
        assert brute <= len(sel_e) <= s.n_pages, (brute, len(sel_e))
        assert rep_e["per_modality"]["audio"]["fit_ab"] is not None
    # (ii) binding joint budget -> greedy matches the marginal-mass-per-token merge order
    s, qa, qv = _mk_two_mod_store(seed=610)
    B = 64
    sel, rep = s.crossmodal_adaptive_budget(qa, budget_tokens=B, tau=0.90, mass_mode="exact")
    assert rep["binding"]
    scores = s.page_scores(qa).numpy()
    frac = s.exact_page_masses(qa)
    sim_order, ptr, left = [], {}, B
    per = {}
    for m in (MOD_AUDIO, MOD_VIDEO):
        idx = np.asarray([i for i in range(s.n_pages) if s._meta[i].modality == m])
        per[m] = idx[np.argsort(-scores[idx], kind="stable")]
        ptr[m] = 0
    while True:
        best, best_r = None, -1.0
        for m, order in per.items():
            i = ptr[m]
            if i < len(order) and s._count[order[i]] <= left:
                r = frac[order[i]] / s._count[order[i]]
                if r > best_r:
                    best, best_r = m, r
        if best is None:
            break
        p = int(per[best][ptr[best]])
        sim_order.append(p)
        left -= s._count[p]
        ptr[best] += 1
    assert rep["greedy_order"] == sim_order, "greedy must follow marginal-mass-per-token order"
    assert sorted(sim_order) == sel
    # (iii) emergent modality ratios flip with the query shape (binding regime)
    _, rep_a = s.crossmodal_adaptive_budget(qa, budget_tokens=48, tau=0.90, mass_mode="exact")
    _, rep_v = s.crossmodal_adaptive_budget(qv, budget_tokens=48, tau=0.90, mass_mode="exact")
    sh_a, sh_v = rep_a["modality_token_share"], rep_v["modality_token_share"]
    assert sh_a["audio"] > sh_a["video"], f"audio-shaped q must favor audio: {sh_a}"
    assert sh_v["video"] > sh_v["audio"], f"video-shaped q must favor video: {sh_v}"


def _c7_pairing_and_rollback() -> None:
    # --- pairing: lam_pair=1 forces co-temporal audio in whenever a video page is selected
    H, d = 2, 16
    rng = MC.get_rng(707)
    u = torch.zeros(d)
    u[4] = 1.0
    n_chunks, n_vid, n_aud = 6, 24, 10
    k, v, mods, ts = _mk_av_stream(n_chunks, n_vid, n_aud, d, H, seed=708)
    k = k * 0.05
    for c in (2, 4):  # plant video evidence in chunks 2 and 4
        sel = (mods == MOD_VIDEO) & (ts // T_IDS_PER_CHUNK == c)
        k[:, torch.from_numpy(np.nonzero(sel)[0])] = 3.0 * u
    s = IcebergStore(H, d, n_sink=0, n_local=0)
    s.append(k, v, mods, ts)
    q = (6.0 * u).unsqueeze(0).repeat(H, 1)
    ws = s.retrieve(q, budget_tokens=48, mode="iceberg_topk", lam_pair=1.0)
    vid_sel = [p for p in ws.page_idx if s._meta[p].modality == MOD_VIDEO]
    assert vid_sel and {s._meta[p].chunk_id for p in vid_sel} == {2, 4}
    for p in vid_sel:
        c = s._meta[p].chunk_id
        co_audio = [i for i in range(s.n_pages) if s._meta[i].modality == MOD_AUDIO and s._meta[i].chunk_id == c]
        assert co_audio and all(a in ws.page_idx for a in co_audio), "forced pairing violated"
    assert ws.report["paired_pages"], "pairing report missing"
    ws0 = s.retrieve(q, budget_tokens=48, mode="iceberg_topk", lam_pair=0.0)
    assert all(s._meta[p].modality == MOD_VIDEO for p in ws0.page_idx), "lam_pair=0 must not pair"
    # --- rollback A: text question/answer junk appended after snapshot
    fp0 = _fingerprint(s)
    snap = s.snapshot()
    kj = torch.tensor(MC.get_rng(709).normal(size=(H, 23, d)), dtype=torch.float32)
    tmax = int(s._t_ids.max())
    s.append(kj, kj * 0.5, np.full(23, MOD_TEXT), np.arange(tmax + 1, tmax + 24))
    assert s.n_tok == fp0[9] + 23
    s.rollback(snap)
    assert _fp_equal(_fingerprint(s), fp0), "rollback A: store not byte-identical"
    # --- rollback B: same-modality junk that EXTENDS the open trailing page (mutates its reps)
    s2 = IcebergStore(H, d, n_sink=0, n_local=0)
    k2, v2, m2, t2 = _mk_av_stream(1, 0, 10, d, H, seed=710)  # 10 audio tok -> OPEN page (<16)
    s2.append(k2, v2, m2, t2)
    assert s2._count[-1] == 10
    fp2 = _fingerprint(s2)
    snap2 = s2.snapshot()
    k3 = torch.tensor(MC.get_rng(711).normal(size=(H, 4, d)), dtype=torch.float32)
    s2.append(k3, k3, np.full(4, MOD_AUDIO), np.arange(20, 24))  # same chunk 0 -> extends page
    assert s2.n_pages == 1 and s2._count[-1] == 14, "junk should have extended the open page"
    s2.rollback(snap2)
    assert _fp_equal(_fingerprint(s2), fp2), "rollback B: open-page state not restored"


def _c8_tail_fit_sane() -> None:
    rng = MC.get_rng(808)
    N, a, b = 200, 0.5, 0.002
    x = np.arange(1, N + 1, dtype=np.float64)
    y = (a / x + b) * (1.0 + 0.02 * rng.uniform(-1, 1, size=N))  # planted power-law tail + 2% noise
    head_n = max(2, math.ceil(0.02 * N))
    est = estimate_masses_powerlaw(y[:head_n], N)
    exact_cum, est_cum = np.cumsum(y), np.cumsum(est)
    for probe in (10, 50, 100, N):
        rel = abs(est_cum[probe - 1] - exact_cum[probe - 1]) / exact_cum[probe - 1]
        assert rel < 0.10, f"tail-fit cumulative mass off by {rel:.3f} at rank {probe}"
    aa, bb = fit_powerlaw_tail(np.arange(1, head_n + 1), y[:head_n])
    assert abs(aa - a) / a < 0.15 and abs(bb) < 0.05  # recovers the planted shape


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("c1_quest_bound_property", _c1_quest_bound_property),
                ("c2_modality_pure_paging", _c2_modality_pure_paging),
                ("c3_full_budget_equivalence", _c3_full_budget_equivalence),
                ("c4_missed_mass_bound", _c4_missed_mass_bound),
                ("c5_snis_unbiased_and_coverage", _c5_snis_unbiased_and_coverage),
                ("c6_adaptive_budget", _c6_adaptive_budget),
                ("c7_pairing_and_rollback", _c7_pairing_and_rollback),
                ("c8_tail_fit_sane", _c8_tail_fit_sane),
            ],
            "iceberg_cache",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
