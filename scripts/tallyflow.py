"""tallyflow — M1 TALLYFLOW: additive kernel-measure event memory (CPU-first module).

Source: research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md — §1 (design
principles 2/3), §2.1 M1 (maths §2.1.2, worked micro-example §2.1.3, probe §2.1.5).
Serves ACTION_QUEUE_MM **AQ-6** (M1 collision probe: zero-train linear count readout vs the
±10% screen, plus gate-off/on double-count rate on planted duplicate continuations).

Memory: M = Σ_i w_i·φ(x_i) with φ = random Fourier features of an RBF kernel; a count query is
the linear functional ĉ(q) = ⟨M, φ(ψ_q)⟩·Z(q); M(A∪B) = M(A)+M(B) exactly (ungated), so
cross-segment aggregation is a theorem, not a learned behavior (doc §2.1.2 additivity theorem).

STATUS:
  COMPLETE (CPU-tested):
    - RandomFeatureMap with E_ω[φ(x)·φ(y)] = exp(-γ²‖x−y‖²/2) (ω ~ N(0, γ² I)); frozen after
      draw (seed stored); median-heuristic bandwidth helper (γ = 1/median pairwise distance).
    - TallyflowMemory: O(D) state, snapshot/copy, exact merge, count readout with scalar
      calibration Z (default 1.0 + closed-form fit), ⊗-time channel φ(x)⊗fourier_time_code(t)
      with per-bin enumeration readout (mm_common.fourier_time_code, dims=8).
    - NoveltyGate: g = 1 − max_{anchors within τ s} σ((cos(x,x')−ρ)/κ); FIFO anchor reservoir
      (max 256) with timestamps; the ONLY nonlinearity; on/off exposed (gate=None ⇒ off).
    - Losses L_count (Huber) / L_align (InfoNCE in φ space) / L_null / L_add / L_prefix as
      plain torch functions + tiny torch MLP ψ_η with a one-Adam-step smoke training path.
    - --collision-probe: SYNTHETIC AQ-6 end-to-end (mm_common.synth_event_stream windows,
      prototypes as CLAP-like embeddings, query = class prototype); per-class count absolute
      relative error at D ∈ {1024, d_feat}, gate-off vs gate-on double-count rate on streams
      with planted duplicate continuations. Prints a "COLLISION-PROBE(synthetic): ..." verdict.
  SKELETON-GPU-GATED:
    - extract_clip_embeddings(...): real CLAP/SigLIP window embeddings — raises
      NotImplementedError carrying the exact dispatch instructions (model ids, window
      sampling, output location). transformers is NEVER imported at module top.
  TODO-AT-DISPATCH:
    - .npz loader feeding real CLAP/SigLIP embeddings into run_collision_probe (replacing the
      synthetic stream); γ/Z re-tuned on real labelled calibration windows; multiplicities
      m_i from the frozen base's per-window enumeration (doc §2.1.5).

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python tallyflow.py --selftest
Probe: /home/andbu/miniconda3/envs/ml/bin/python tallyflow.py --collision-probe \
           [--d-feat 8192] [--n-classes 12] [--confusability 0.1..0.5] [--seed 0]
House rules: CPU only; no network; torch imported lazily (losses/ψ_η path only).
"""
from __future__ import annotations

import argparse
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common


# ----------------------------------------------------------------------------- small helpers
def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def _torch():
    import torch  # lazy: keeps the numpy probe path torch-free; CPU-only per house rules

    torch.set_num_threads(min(torch.get_num_threads(), mm_common.POLITE_THREADS))
    return torch


def median_heuristic_gamma(X: np.ndarray) -> float:
    """γ = 1/median pairwise distance ⇒ k_RBF at the median pair = exp(-1/2) ≈ 0.61."""
    X = np.asarray(X, dtype=np.float64)
    sq = np.sum(X * X, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
    iu = np.triu_indices(len(X), k=1)
    med = float(np.median(np.sqrt(d2[iu])))
    return 1.0 / max(med, 1e-12)


# ----------------------------------------------------------------------------- feature map
class RandomFeatureMap:
    """RFF (Rahimi–Recht / doc §2.1.2): φ(x) = sqrt(2/D)·cos(ω_k^T x + b_k), k=1..D.

    ω_k ~ N(0, γ² I_d) and b_k ~ U[0, 2π), so that (characteristic function of N(0, γ² I)):
        E_ω[⟨φ(x), φ(y)⟩] = exp(-γ²‖x−y‖²/2) = k_RBF(x, y)   — the doc's stated kernel.
    Frozen after draw: (seed, γ, D, d_in) fully determine ω, b.
    """

    def __init__(self, d_in: int, D: int, gamma: float, seed: int) -> None:
        self.d_in, self.D, self.gamma, self.seed = int(d_in), int(D), float(gamma), int(seed)
        rng = mm_common.get_rng(seed)
        self.omega = self.gamma * rng.normal(size=(self.D, self.d_in))  # rows ~ N(0, γ² I)
        self.b = rng.uniform(0.0, 2.0 * math.pi, size=self.D)
        self._scale = math.sqrt(2.0 / self.D)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self._scale * np.cos(x @ self.omega.T + self.b)

    def kernel(self, x: np.ndarray, y: np.ndarray) -> float:
        d2 = float(np.sum((np.asarray(x, float) - np.asarray(y, float)) ** 2))
        return math.exp(-self.gamma**2 * d2 / 2.0)

    def signature(self) -> Tuple[int, int, float, int]:
        return (self.d_in, self.D, self.gamma, self.seed)

    def torch_phi(self):
        """Differentiable torch twin of __call__ (same frozen ω, b) for the ψ_η training path."""
        torch = _torch()
        omega_t = torch.tensor(self.omega, dtype=torch.float32)
        b_t = torch.tensor(self.b, dtype=torch.float32)
        scale = self._scale

        def phi(x):  # x: [..., d_in] float32 tensor
            return scale * torch.cos(x @ omega_t.T + b_t)

        return phi


# ----------------------------------------------------------------------------- novelty gate
class NoveltyGate:
    """Doc §2.1.2 instance dedup: g = 1 − max_{(x',t')∈R, |t−t'|<τ} σ((cos(x,x')−ρ)/κ).

    R = FIFO anchor reservoir of (unit-norm embedding, timestamp), max_anchors slots.
    ρ, κ, τ are fixed hyperparameters here (the doc learns them — training-time concern;
    this CPU module exposes them as constructor args). The gate is the ONLY nonlinearity.
    """

    def __init__(self, rho: float = 0.9, kappa: float = 0.02, tau: float = 5.0, max_anchors: int = 256) -> None:
        self.rho, self.kappa, self.tau, self.max_anchors = rho, kappa, tau, max_anchors
        self.anchors: List[Tuple[np.ndarray, float]] = []

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x / max(float(np.linalg.norm(x)), 1e-12)

    def weight(self, x: np.ndarray, t: float) -> float:
        xn = self._unit(x)
        best = 0.0
        for a, ta in self.anchors:
            if abs(t - ta) < self.tau:
                best = max(best, _sigmoid((float(xn @ a) - self.rho) / self.kappa))
        return 1.0 - best

    def observe(self, x: np.ndarray, t: float) -> None:
        self.anchors.append((self._unit(x), float(t)))
        if len(self.anchors) > self.max_anchors:
            self.anchors.pop(0)  # FIFO keeps the reservoir recent

    def copy(self) -> "NoveltyGate":
        g = NoveltyGate(self.rho, self.kappa, self.tau, self.max_anchors)
        g.anchors = [(a.copy(), t) for a, t in self.anchors]
        return g


# ----------------------------------------------------------------------------- the memory
class TallyflowMemory:
    """M_s = M_{s-1} + Σ_i w_i φ(x_i), w_i = m_i·g_i. O(D) state; add is O(1) per event.

    gate=None ⇒ gate OFF (w = m; exact additivity). dur_s set ⇒ paired timestamp channel
    M_time += w·(φ(x) ⊗ fourier_time_code(t)) for enumeration readout.
    """

    def __init__(
        self,
        fmap: RandomFeatureMap,
        gate: Optional[NoveltyGate] = None,
        dur_s: Optional[float] = None,
        time_dims: int = 8,
    ) -> None:
        self.fmap, self.gate, self.dur_s, self.time_dims = fmap, gate, dur_s, time_dims
        self.M = np.zeros(fmap.D, dtype=np.float64)
        self.M_time = np.zeros(fmap.D * time_dims, dtype=np.float64) if dur_s is not None else None

    def add(self, x: np.ndarray, m: float = 1.0, t: Optional[float] = None) -> float:
        """Write one event; returns the applied weight w = m·g (g=1 when the gate is off)."""
        g = 1.0
        if self.gate is not None:
            assert t is not None, "gated writes need a timestamp"
            g = self.gate.weight(x, t)
            self.gate.observe(x, t)
        w = float(m) * g
        f = self.fmap(x)
        self.M += w * f
        if self.M_time is not None and t is not None:
            self.M_time += w * np.kron(f, mm_common.fourier_time_code(t, self.dur_s, self.time_dims))
        return w

    def add_events(self, events: Sequence[mm_common.Event], m: float = 1.0) -> List[float]:
        return [self.add(e.emb, m, e.mid) for e in sorted(events, key=lambda e: e.mid)]

    def count(self, psi_q: np.ndarray, Z: float = 1.0) -> float:
        """ĉ(q) = ⟨M, φ(ψ_q)⟩·Z  (doc §2.1.2 query readout; Z default 1.0)."""
        return float(self.M @ self.fmap(psi_q)) * Z

    def time_bin_scores(self, psi_q: np.ndarray, n_bins: int, Z: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Enumeration readout: per-bin score ⟨M_time, φ(ψ_q) ⊗ enc(t_bin)⟩·Z. Returns (scores, centers)."""
        assert self.M_time is not None, "memory built without a time channel (dur_s=None)"
        fq = self.fmap(psi_q)
        Mt = self.M_time.reshape(self.fmap.D, self.time_dims)
        v = fq @ Mt  # [time_dims]
        centers = np.array([0.5 * (lo + hi) for lo, hi in mm_common.time_strata(self.dur_s, n_bins)])
        scores = np.array(
            [float(v @ mm_common.fourier_time_code(c, self.dur_s, self.time_dims)) * Z for c in centers]
        )
        return scores, centers

    def snapshot(self) -> Dict[str, Optional[np.ndarray]]:
        return {"M": self.M.copy(), "M_time": None if self.M_time is None else self.M_time.copy()}

    def copy(self) -> "TallyflowMemory":
        out = TallyflowMemory(self.fmap, None if self.gate is None else self.gate.copy(), self.dur_s, self.time_dims)
        out.M = self.M.copy()
        if self.M_time is not None:
            out.M_time = self.M_time.copy()
        return out

    @staticmethod
    def merge(a: "TallyflowMemory", b: "TallyflowMemory") -> "TallyflowMemory":
        """M(A∪B) = M(A)+M(B) — exact (ungated) additivity. Merged memory carries no gate."""
        assert a.fmap.signature() == b.fmap.signature(), "merge needs identical frozen feature maps"
        assert (a.dur_s, a.time_dims) == (b.dur_s, b.time_dims)
        out = TallyflowMemory(a.fmap, None, a.dur_s, a.time_dims)
        out.M = a.M + b.M
        if a.M_time is not None:
            out.M_time = a.M_time + b.M_time
        return out


def fit_calibration_Z(raw_counts: Sequence[float], gold_counts: Sequence[float]) -> float:
    """Closed-form scalar calibration on a few labelled windows: least squares through the
    origin for ĉ = Z·raw, i.e. Z = Σ raw·gold / Σ raw² (doc's Z(q) collapsed to one scalar)."""
    r, g = np.asarray(raw_counts, float), np.asarray(gold_counts, float)
    denom = float(r @ r)
    return float(r @ g) / denom if denom > 1e-12 else 1.0


# ----------------------------------------------------------------------------- losses (torch)
def loss_count(c_hat, c_gold, delta: float = 1.0):
    """L_count = Huber(ĉ − c*)."""
    torch = _torch()
    r = torch.as_tensor(c_hat, dtype=torch.float32) - torch.as_tensor(c_gold, dtype=torch.float32)
    a = r.abs()
    return torch.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta)).mean()

def loss_align(f_query, f_pos, f_neg, temp: float = 0.1):
    """L_align = InfoNCE in φ space: query feature vs matching (+) / non-matching (−) event features."""
    torch = _torch()
    fq = torch.as_tensor(f_query, dtype=torch.float32)
    lp = torch.as_tensor(f_pos, dtype=torch.float32) @ fq / temp  # [P]
    ln = torch.as_tensor(f_neg, dtype=torch.float32) @ fq / temp  # [N]
    losses = [-p + torch.logsumexp(torch.cat([p.reshape(1), ln]), dim=0) for p in lp]
    return torch.stack(losses).mean()

def loss_null(c_hat_wrong):
    """L_null = |ĉ(q_wrong)| — the wrong-query control, trained in."""
    torch = _torch()
    return torch.as_tensor(c_hat_wrong, dtype=torch.float32).abs().mean()

def loss_add(c_ab, c_a, c_b):
    """L_add = (ĉ_{A∪B} − ĉ_A − ĉ_B)² over splice points (regularizes the gate)."""
    torch = _torch()
    d = (
        torch.as_tensor(c_ab, dtype=torch.float32)
        - torch.as_tensor(c_a, dtype=torch.float32)
        - torch.as_tensor(c_b, dtype=torch.float32)
    )
    return (d * d).mean()

def loss_prefix(pred_prefix, gold_prefix, delta: float = 1.0):
    """L_prefix = Σ_boundaries Huber(ĉ_{1:s} − c*_{1:s}) — dense subtotal supervision (M6)."""
    return loss_count(pred_prefix, gold_prefix, delta=delta)


def build_query_mlp(d_text: int, d_event: int, hidden: int = 32, seed: int = 0):
    """ψ_η: tiny 2-layer torch MLP query encoder (d_text → d_event)."""
    torch = _torch()
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(d_text, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, d_event)
    )


def train_psi_smoke(seed: int = 0, lr: float = 1e-2, n_steps: int = 15) -> Dict[str, float]:
    """Short-Adam-loop smoke of the ψ_η training path; evaluates all 5 losses through torch.

    A single large step is not guaranteed to descend through the cosine feature map, so the
    smoke takes a few small steps. Returns before/after (L_count + L_align) + step-0 losses.
    """
    torch = _torch()
    mm_common.set_seed(seed)
    d_text, d_ev, D = 16, 8, 1024
    fmap = RandomFeatureMap(d_ev, D, gamma=1.2, seed=seed + 5)
    phi_t = fmap.torch_phi()
    rng = mm_common.get_rng(seed + 1)
    protos = mm_common.synth_prototypes(4, d_ev, seed=seed + 2)  # class 3 has zero events → q_wrong
    tvecs = torch.tensor(rng.normal(size=(4, d_text)), dtype=torch.float32)
    counts = [3, 2, 4, 0]
    xs, ys = [], []
    for k in range(3):
        for _ in range(counts[k]):
            xs.append(mm_common.synth_embedding(protos[k], 0.05, rng))
            ys.append(k)
    X = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(ys)
    gold = torch.tensor(counts, dtype=torch.float32)
    # gold prefix subtotals for class 0 at boundaries after events 3/6/9 (count_in_prefix semantics)
    gold_pref = torch.tensor([float(sum(1 for v in ys[:i] if v == 0)) for i in (3, 6, 9)])
    mlp = build_query_mlp(d_text, d_ev, hidden=32, seed=seed + 3)

    def all_losses():
        fq = phi_t(mlp(tvecs))          # [4, D]
        fx = phi_t(X)                   # [9, D]
        votes = fx @ fq.T               # [9, 4] per-event kernel votes
        c_hat = votes.sum(0)            # [4]
        out = {
            "count": loss_count(c_hat[:3], gold[:3]),
            "align": loss_align(fq[0], fx[y == 0], fx[y != 0]),
            "null": loss_null(c_hat[3]),
            "add": loss_add(c_hat, votes[:5].sum(0), votes[5:].sum(0)),  # exact split ⇒ ≈0
            "prefix": loss_prefix(
                torch.stack([votes[:i, 0].sum() for i in (3, 6, 9)]), gold_pref
            ),
        }
        return out

    l0 = all_losses()
    total0 = l0["count"] + l0["align"]
    opt = torch.optim.Adam(mlp.parameters(), lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        ls = all_losses()
        (ls["count"] + ls["align"]).backward()
        opt.step()
    l1 = all_losses()
    res = {k: float(v.detach()) for k, v in l0.items()}
    res["total_before"] = float(total0.detach())
    res["total_after"] = float((l1["count"] + l1["align"]).detach())
    return res


# ----------------------------------------------------------------------------- AQ-6 probe
def plant_duplicate_continuations(
    events: Sequence[mm_common.Event],
    rng: np.random.Generator,
    frac: float = 1.0,
    dt_range: Tuple[float, float] = (0.5, 2.5),
    jitter: float = 0.005,
) -> Tuple[List[mm_common.Event], int]:
    """Re-emit each event's instance embedding within τ (a 'continuation'): the classic
    cross-window double-count trap. Gold counts are those of the BASE events only."""
    dups: List[mm_common.Event] = []
    for e in events:
        if rng.uniform() < frac:
            x = e.emb + jitter * rng.normal(size=e.emb.shape)
            dt = float(rng.uniform(*dt_range))
            dups.append(
                mm_common.Event(e.t0 + dt, e.t1 + dt, e.label, e.modality, x / np.linalg.norm(x))
            )
    return sorted(list(events) + dups, key=lambda e: e.mid), len(dups)


def _gold_counts(events: Sequence[mm_common.Event]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for e in events:
        out[e.label] = out.get(e.label, 0) + 1
    return out


def _readout_errors(
    mem: TallyflowMemory, protos: np.ndarray, gold: Dict[int, int], Z: float
) -> Tuple[float, float, float]:
    """(mean abs relative error, max abs relative error, signed total over-count fraction)."""
    labels = sorted(gold)
    rels, tot_hat, tot_gold = [], 0.0, 0.0
    for c in labels:
        c_hat = mem.count(protos[c], Z)
        rels.append(abs(c_hat - gold[c]) / max(gold[c], 1))
        tot_hat += c_hat
        tot_gold += gold[c]
    return float(np.mean(rels)), float(np.max(rels)), float((tot_hat - tot_gold) / max(tot_gold, 1e-9))


def double_count_errors(
    events_base: Sequence[mm_common.Event],
    events_dup: Sequence[mm_common.Event],
    protos: np.ndarray,
    fmap: RandomFeatureMap,
    Z: float,
    gate_kwargs: Optional[Dict] = None,
) -> Dict[str, float]:
    """Gate-off vs gate-on count error on a planted-duplicates stream (gold = base events)."""
    gold = _gold_counts(events_base)
    mem_off = TallyflowMemory(fmap)
    mem_off.add_events(events_dup)
    mem_on = TallyflowMemory(fmap, gate=NoveltyGate(**(gate_kwargs or {})))
    mem_on.add_events(events_dup)
    e_off, _, o_off = _readout_errors(mem_off, protos, gold, Z)
    e_on, _, o_on = _readout_errors(mem_on, protos, gold, Z)
    return {"err_off": e_off, "err_on": e_on, "over_off": o_off, "over_on": o_on}


def _tune_gamma_Z(
    events: Sequence[mm_common.Event],
    protos: np.ndarray,
    D: int,
    seed: int,
    grid_mults: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> Tuple[RandomFeatureMap, float, float]:
    """Validation-tuned bandwidth (doc: 'learned or validation-tuned') + closed-form Z on a
    labelled calibration stream. Returns (fmap, Z, calibration mean-abs-rel-error)."""
    embs = np.stack([e.emb for e in events])
    g0 = median_heuristic_gamma(embs)
    gold = _gold_counts(events)
    labels = sorted(gold)
    best = None
    for mult in grid_mults:
        fmap = RandomFeatureMap(embs.shape[1], D, g0 * mult, seed)
        mem = TallyflowMemory(fmap)
        mem.add_events(events)
        raw = [mem.count(protos[c]) for c in labels]
        Z = fit_calibration_Z(raw, [gold[c] for c in labels])
        err = float(np.mean([abs(r * Z - gold[c]) / max(gold[c], 1) for r, c in zip(raw, labels)]))
        if best is None or err < best[2]:
            best = (fmap, Z, err)
    return best


def run_collision_probe(
    d_feat: int = 8192,
    n_classes: int = 12,
    confusability: float = 0.3,
    seed: int = 0,
    n_events: int = 120,
    dur_s: float = 600.0,
    dup_frac: float = 0.5,
) -> Dict[str, object]:
    """AQ-6, SYNTHETIC arm (doc §2.1.5 'cheapest decisive probe', embeddings synthesized):
    prototypes stand in for CLAP/SigLIP class embeddings; query = class prototype; zero train.
    γ tuned + Z fit on a disjoint calibration stream; errors reported on the eval stream.
    """
    assert 0.05 <= confusability <= 0.6, "--confusability meant for the 0.1..0.5 range"
    ev_cal, protos_cal = mm_common.synth_event_stream(
        dur_s, n_events, n_classes, seed=seed + 100, d=64, noise=confusability
    )
    ev_eval, protos_eval = mm_common.synth_event_stream(
        dur_s, n_events, n_classes, seed=seed, d=64, noise=confusability
    )
    out: Dict[str, object] = {
        "confusability": confusability, "n_classes": n_classes, "n_events": n_events, "seed": seed,
    }
    print(f"COLLISION-PROBE(synthetic): conf={confusability:.2f} n_classes={n_classes} "
          f"n_events={n_events} seed={seed}")
    Ds = sorted({1024, int(d_feat)})
    per_d: Dict[int, Dict[str, float]] = {}
    fmap_hi, Z_hi = None, 1.0
    for D in Ds:
        fmap, Z, cal_err = _tune_gamma_Z(ev_cal, protos_cal, D, seed + 7)
        mem = TallyflowMemory(fmap)
        mem.add_events(ev_eval)
        mean_e, max_e, _ = _readout_errors(mem, protos_eval, _gold_counts(ev_eval), Z)
        per_d[D] = {"mean_rel_err": mean_e, "max_rel_err": max_e, "gamma": fmap.gamma, "Z": Z,
                    "cal_err": cal_err}
        print(f"  D={D:6d}: mean|rel err|={mean_e:.3f}  max={max_e:.3f}  "
              f"(γ={fmap.gamma:.3f}, Z={Z:.3f}, cal_err={cal_err:.3f})")
        fmap_hi, Z_hi = fmap, Z
    out["per_D"] = per_d
    # planted duplicate continuations (same instance embedding re-emitted within τ)
    rng = mm_common.get_rng(seed + 11)
    ev_dup, n_dup = plant_duplicate_continuations(ev_eval, rng, frac=dup_frac)
    dd = double_count_errors(
        ev_eval, ev_dup, protos_eval, fmap_hi, Z_hi,
        gate_kwargs={"rho": 0.9, "kappa": 0.02, "tau": 5.0, "max_anchors": 256},
    )
    out["duplicates"] = dict(dd, n_dup=n_dup)
    halved = dd["err_on"] <= 0.5 * dd["err_off"]
    print(f"  duplicates(D={Ds[-1]}, {n_dup} planted): over-count gate-off={dd['over_off']:+.3f} "
          f"gate-on={dd['over_on']:+.3f}  err_off={dd['err_off']:.3f} err_on={dd['err_on']:.3f}  "
          f"gate-halves-error={'yes' if halved else 'NO'}")
    screen = per_d[Ds[-1]]["mean_rel_err"] <= 0.10
    out["screen_pass_10pct"], out["gate_halves"] = bool(screen), bool(halved)
    print(f"COLLISION-PROBE(synthetic): ±10% screen @ D={Ds[-1]} = "
          f"{'PASS' if screen else 'FAIL'}; novelty gate halves double-count error = "
          f"{'yes' if halved else 'NO'}  [SYNTHETIC embeddings only]")
    print("NOTE: real CLAP/SigLIP embeddings are the GPU/data-gated AQ-6 step — see "
          "extract_clip_embeddings() for the dispatch recipe, then rerun this probe on them.")
    return out


# ----------------------------------------------------------------------------- GPU-gated stub
def extract_clip_embeddings(media_paths: Sequence[str], windows_s: float = 10.0,
                            backend: str = "clap", out_dir: str = "research/mm/aq6_embeddings"):
    """SKELETON-GPU-GATED — real embedding extraction for the AQ-6 probe. Not runnable here."""
    raise NotImplementedError(
        "GPU/data-gated (AQ-6 real-embedding arm; human GPU gate applies). Dispatch recipe:\n"
        "  - audio backend='clap': model `laion/clap-htsat-unfused` — resample each media file\n"
        "    to 48 kHz mono, cut non-overlapping windows of `windows_s` seconds, embed each via\n"
        "    ClapModel.get_audio_features; queries via get_text_features on the class phrase.\n"
        "  - vision backend='siglip': model `google/siglip-so400m-patch14-384` — sample 4 frames\n"
        "    uniformly per window, SiglipModel.get_image_features, mean-pool, L2-normalize.\n"
        "  - import transformers LAZILY inside this function only (never at module top).\n"
        f"  - write rows {{clip_id, window_t0, window_t1, gold_label, emb}} to {out_dir}/*.npz;\n"
        "    gold spans from UnAV-100 / EC-Bench count-subset annotations (see forge_compose\n"
        "    .load_clip_bank). Then rerun run_collision_probe on those embeddings (loader is\n"
        "    TODO-AT-DISPATCH) with γ/Z re-tuned on a small labelled calibration split."
    )


# ----------------------------------------------------------------------------- selftests
def _t1_kernel_approx() -> None:
    rng = mm_common.get_rng(0)
    X = rng.normal(size=(100, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    gamma = median_heuristic_gamma(X)
    fmap = RandomFeatureMap(16, 8192, gamma, seed=1)
    F = fmap(X)
    errs = [abs(float(F[2 * i] @ F[2 * i + 1]) - fmap.kernel(X[2 * i], X[2 * i + 1])) for i in range(50)]
    assert max(errs) < 0.05, f"max RFF error {max(errs):.4f} ≥ 0.05"


def _t2_additivity_exact() -> None:
    events, protos = mm_common.synth_event_stream(120.0, 30, 4, seed=2, d=32)
    fmap = RandomFeatureMap(32, 2048, 1.0, seed=3)
    t_split = 60.0
    A = [e for e in events if e.mid < t_split]
    B = [e for e in events if e.mid >= t_split]
    assert A and B
    mems = {}
    for name, evs in (("A", A), ("B", B), ("AB", events)):
        m = TallyflowMemory(fmap, dur_s=123.0)  # gate OFF
        m.add_events(evs)
        mems[name] = m
    q = protos[0]
    c_ab = mems["AB"].count(q)
    assert abs(c_ab - (mems["A"].count(q) + mems["B"].count(q))) < 1e-9
    merged = TallyflowMemory.merge(mems["A"], mems["B"])
    assert np.allclose(merged.M, mems["AB"].M, atol=1e-9)
    assert np.allclose(merged.M_time, mems["AB"].M_time, atol=1e-9)
    assert abs(merged.count(q) - c_ab) < 1e-9
    snap = mems["AB"].snapshot()
    assert np.array_equal(snap["M"], mems["AB"].M) and snap["M"] is not mems["AB"].M


def _t3_worked_example() -> None:
    # Doc §2.1.3: k(bark-ish, ψ)≈0.96, k(door, ψ)≈0.02; weights {1,1,1,0.07,1}; ĉ≈2.97→3.
    gamma, d = 1.0, 16
    r96 = math.sqrt(-2.0 * math.log(0.96)) / gamma  # invert k = exp(-γ²r²/2)
    r02 = math.sqrt(-2.0 * math.log(0.02)) / gamma
    rng = mm_common.get_rng(4)
    psi = rng.normal(size=d)
    psi /= np.linalg.norm(psi)

    def at_dist(r: float) -> np.ndarray:
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        return psi + r * u

    x_a, x_c, x_d, x_door = at_dist(r96), at_dist(r96), at_dist(r96), at_dist(r02)
    expected = 0.96 + 0.02 + 0.96 + 0.07 * 0.96 + 0.96  # = 2.9672
    c_hats = []
    for seed in (0, 1, 2):
        fmap = RandomFeatureMap(d, 16384, gamma, seed=seed)
        mem = TallyflowMemory(fmap)  # gate OFF; doc weights applied directly
        for x, w in ((x_a, 1.0), (x_door, 1.0), (x_c, 1.0), (x_c, 0.07), (x_d, 1.0)):
            mem.add(x, m=w)
        c_hats.append(mem.count(psi, Z=1.0))
    mean_c = float(np.mean(c_hats))
    assert abs(mean_c - expected) < 0.1, f"mean ĉ={mean_c:.4f} vs expected {expected:.4f}"
    assert round(mean_c) == 3


def _t4_novelty_gate() -> None:
    events, protos = mm_common.synth_event_stream(120.0, 24, 4, seed=5, d=64, noise=0.1)
    gate_kwargs = {"rho": 0.9, "kappa": 0.02, "tau": 5.0, "max_anchors": 256}
    # unit behavior: duplicate suppressed, distinct class passes
    g = NoveltyGate(**gate_kwargs)
    e0 = events[0]
    g.observe(e0.emb, e0.mid)
    rng = mm_common.get_rng(6)
    dup = e0.emb + 0.003 * rng.normal(size=e0.emb.shape)
    assert g.weight(dup / np.linalg.norm(dup), e0.mid + 1.0) < 0.1
    other = protos[(e0.label + 1) % 4]
    assert g.weight(other, e0.mid + 1.0) > 0.9
    # stream behavior: gate-on at least halves the double-count error
    embs = np.stack([e.emb for e in events])
    fmap = RandomFeatureMap(64, 4096, 2.0 * median_heuristic_gamma(embs), seed=7)
    mem = TallyflowMemory(fmap)
    mem.add_events(events)
    gold = _gold_counts(events)
    labels = sorted(gold)
    Z = fit_calibration_Z([mem.count(protos[c]) for c in labels], [gold[c] for c in labels])
    ev_dup, n_dup = plant_duplicate_continuations(events, mm_common.get_rng(8), frac=1.0)
    assert n_dup == 24
    dd = double_count_errors(events, ev_dup, protos, fmap, Z, gate_kwargs)
    assert dd["err_off"] > 0.5, f"planted duplicates should hurt gate-off (err={dd['err_off']:.3f})"
    assert dd["err_on"] <= 0.5 * dd["err_off"], f"gate-on {dd['err_on']:.3f} vs off {dd['err_off']:.3f}"


def _t5_time_channel() -> None:
    d, dur, n_bins = 64, 60.0, 12
    protos = mm_common.synth_prototypes(4, d, seed=9)
    rng = mm_common.get_rng(10)
    times = [7.5, 27.5, 52.5]  # bin centers of bins 1, 5, 10 (width 5 s)
    events = [
        mm_common.Event(t - 0.5, t + 0.5, 0, "av", mm_common.synth_embedding(protos[0], 0.05, rng))
        for t in times
    ]
    for t in (12.5, 22.5, 37.5, 42.5, 57.5):  # distractors, other classes
        lab = int(rng.integers(1, 4))
        events.append(
            mm_common.Event(t - 0.5, t + 0.5, lab, "av", mm_common.synth_embedding(protos[lab], 0.05, rng))
        )
    mem = TallyflowMemory(RandomFeatureMap(d, 2048, 2.0, seed=11), dur_s=dur, time_dims=8)
    mem.add_events(events)
    scores, centers = mem.time_bin_scores(protos[0], n_bins=n_bins)
    top3 = set(np.argsort(scores)[-3:].tolist())
    true_bins = {int(t // (dur / n_bins)) for t in times}
    assert top3 == true_bins, f"top-3 bins {sorted(top3)} != planted {sorted(true_bins)}"
    assert all(abs(centers[b] - t) < 2.6 for b, t in zip(sorted(true_bins), times))


def _t6_losses_smoke() -> None:
    res = train_psi_smoke(seed=0)
    for k in ("count", "align", "null", "add", "prefix"):
        assert math.isfinite(res[k]), f"loss {k} not finite: {res[k]}"
    assert res["total_after"] < res["total_before"], (
        f"Adam step did not reduce L_count+L_align: {res['total_before']:.4f} → {res['total_after']:.4f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--collision-probe", action="store_true", help="AQ-6 synthetic collision probe")
    ap.add_argument("--d-feat", type=int, default=8192, help="high random-feature dim (1024 always also run)")
    ap.add_argument("--n-classes", type=int, default=12)
    ap.add_argument("--confusability", type=float, default=0.3, help="synthetic embedding noise, 0.1..0.5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        return mm_common.run_selftests(
            [
                ("t1_kernel_approx", _t1_kernel_approx),
                ("t2_additivity_exact", _t2_additivity_exact),
                ("t3_worked_example", _t3_worked_example),
                ("t4_novelty_gate", _t4_novelty_gate),
                ("t5_time_channel", _t5_time_channel),
                ("t6_losses_smoke", _t6_losses_smoke),
            ],
            "tallyflow",
        )
    if args.collision_probe:
        run_collision_probe(
            d_feat=args.d_feat, n_classes=args.n_classes,
            confusability=args.confusability, seed=args.seed,
        )
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
