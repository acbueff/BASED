"""scout_scanner — M3 SCOUT: retrieval-head-distilled linear-time query-conditioned scanner.

Implements M3 of research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md §2.3:
a small gated-SSM student that reproduces a frozen teacher's retrieval-head span ranking in
O(T), with the query injected through the SSM's SELECTIVITY (never via attention over the
sequence — that would be quadratic):

    h_t = exp(-softplus(Delta_t) * A) h_{t-1} + Delta_t * B_t x_t,   y_t = C(h_t)
    Delta_t = softplus(W_D x_t + U_D u)            (doc §2.3.2 — u FiLMs the selectivity)

Span score s(c|q) = w · meanpool_{t in c}(y_t). Distillation losses: L_KL (teacher span
distribution), L_rank (margin on the teacher's top-k orderings), L_wq (wrong-query margin —
the doc's non-negotiable control: a query-invariant student is a content-salience artifact,
the F36/O13 trap).

Pre-registered student-feasibility gate (doc §2.3.3): held-out Spearman(student, teacher)
>= 0.8 on a ~1k-item mini-distill — s2 certifies the synthetic version of exactly that gate.

ACTION_QUEUE: M3 (gated by AQ-3/G1 — teacher heads must exist; see mm_probe_bars_DRAFT.json
"M3_student_feasibility_gate").

STATUS:
  COMPLETE (CPU)   — GatedSSMBlock/ScoutScanner, span pooling scores, distill losses,
                     synthetic teacher, train/eval, gate check; selftests s1-s4.
  SKELETON-GPU-GATED — extract_teacher_head_mass(): real teacher labels (one offline pass of
                     Qwen2.5-Omni over <=5-min windows recording per-span retrieval-head
                     attention mass a(span|q), heads from the G1 list; free labels from
                     released QA pairs + forge_compose needles).

Deviation from the doc's notation (documented): alongside Delta_t, the input projection is
also query-FiLM'd (B_t x_t computed from [x_t ; gated by u]). Mamba-2's B_t/C_t are already
input-selective; extending the u-FiLM to the input path is the same selectivity mechanism
(the doc's "the query modulates what the scan chooses to retain") and materially eases the
learn-an-AND-gate problem the additive softplus form poses at tiny scale.

FIXTURE DESIGN NOTES (measured 2026-07-10): (1) the default synthetic teacher is SMOOTH
per-span mean cos(content, query) — the continuous attention-mass abstraction the real
distillation consumes; on it the doc's Spearman>=0.8 gate applies literally and the
validated recipe reaches held-out 0.889 with 0.905 extrapolation to 4x training length.
(2) A sparse integer-count teacher is also provided; raw Spearman on it is tie-ceiling-
capped ~0.7 even for a perfect separator (mm_common._t_spearman) — use eval_hot_metrics.
(3) From-scratch sparse-event DETECTION at CPU scale hits the same capacity wall as
exhaust_set's e3 (class-asymmetric hot_recall 0.15-0.62) — that half of the problem belongs
to the GPU probe with real teacher labels, not to this fixture.

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python scout_scanner.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mm_common as MC


# ------------------------------------------------------------------------ the scanner
class GatedSSMBlock(nn.Module):
    """Diagonal gated SSM with query-FiLM'd selectivity (structurally O(T): a scan)."""

    def __init__(self, d_in: int, d_state: int, d_query: int) -> None:
        super().__init__()
        self.A = nn.Parameter(0.5 + 0.5 * torch.rand(d_state))  # positive decay rates
        self.W_D = nn.Linear(d_in, d_state)
        self.U_D = nn.Linear(d_query, d_state)
        self.B_in = nn.Linear(d_in, d_state)
        self.B_gate = nn.Linear(d_query, d_state)                # u-FiLM on the input path
        self.C = nn.Linear(d_state, d_in)
        self.norm = nn.LayerNorm(d_in)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_in), u: (B, d_query) -> (B, T, d_in). Recurrent scan over T."""
        Bsz, T, _ = x.shape
        delta = F.softplus(self.W_D(x) + self.U_D(u).unsqueeze(1))          # (B, T, S)
        decay = torch.exp(-delta * F.softplus(self.A))                       # in (0, 1]
        binp = self.B_in(x) * torch.sigmoid(self.B_gate(u)).unsqueeze(1)     # (B, T, S)
        h = x.new_zeros(Bsz, self.A.numel())
        ys = []
        for t in range(T):                                                   # linear-time scan
            h = decay[:, t] * h + delta[:, t] * binp[:, t]
            ys.append(h)
        y = self.C(torch.stack(ys, dim=1))
        return self.norm(x + y)


class ScoutScanner(nn.Module):
    def __init__(self, d_in: int, d_state: int = 32, d_query: int = 16, n_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(GatedSSMBlock(d_in, d_state, d_query) for _ in range(n_blocks))
        self.w = nn.Linear(d_in, 1)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, u)
        return x

    def span_scores(self, x: torch.Tensor, u: torch.Tensor, span_hop: int) -> torch.Tensor:
        """(B, T, d), u -> (B, n_spans): s(c|q) = w · meanpool_{t in c}(y_t)."""
        y = self.forward(x, u)
        Bsz, T, d = y.shape
        n = T // span_hop
        pooled = y[:, : n * span_hop].reshape(Bsz, n, span_hop, d).mean(dim=2)
        return self.w(pooled).squeeze(-1)


# ------------------------------------------------------------------------ distill losses
def loss_kl(student: torch.Tensor, teacher: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """KL(softmax teacher || softmax student) over spans (doc L_KL)."""
    pt = F.softmax(torch.as_tensor(teacher, dtype=student.dtype) / tau, dim=-1)
    return F.kl_div(F.log_softmax(student / tau, dim=-1), pt, reduction="batchmean")


def loss_rank(student: torch.Tensor, teacher: torch.Tensor, k: int = 3, margin: float = 0.5
              ) -> torch.Tensor:
    """Margin loss preserving the teacher's top-k over the rest (doc L_rank)."""
    t = torch.as_tensor(teacher)
    loss = student.new_zeros(())
    n = 0
    for b in range(student.shape[0]):
        top = torch.topk(t[b], k).indices
        rest = [i for i in range(t.shape[1]) if i not in set(top.tolist())]
        for i in top:
            viol = (margin - student[b, i] + student[b, rest]).clamp_min(0.0)
            loss = loss + viol.mean()
            n += 1
    return loss / max(n, 1)


def loss_wq(student_q: torch.Tensor, student_wq: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """Wrong-query margin: on the matched query's TOP spans, s(c|q) must exceed s(c|q_wrong)
    (doc L_wq — trains the control in; the eval control stays mandatory regardless)."""
    top = torch.topk(student_q, 3, dim=-1).indices
    sq = torch.gather(student_q, 1, top)
    sw = torch.gather(student_wq, 1, top)
    return (margin - sq + sw).clamp_min(0.0).mean()


# ------------------------------------------------------------------------ synthetic teacher
def make_item(rng: np.random.Generator, protos: np.ndarray, T: int, d: int,
              q_class: int, n_events: int = 3, ev_len: int = 8, noise: float = 0.2) -> Dict:
    """A token stream with planted class-runs + the teacher's span mass for a query class:
    teacher mass(span) = #queried-class tokens in span (the retrieval-head abstraction).
    Events are planted NON-OVERLAPPING: overlapping plants would add prototype features while
    overwriting labels, an ambiguity ceiling no student can beat (caught in the s2 debug —
    train-Spearman was pinned at ~0.5 under every loss/optimizer variant)."""
    x = noise * rng.normal(size=(T, d))
    tok_lab = -np.ones(T, dtype=int)
    for lab in range(len(protos)):
        for _ in range(n_events):
            for _try in range(50):
                t0 = int(rng.integers(0, T - ev_len))
                if (tok_lab[t0 : t0 + ev_len] == -1).all():
                    x[t0 : t0 + ev_len] += protos[lab]
                    tok_lab[t0 : t0 + ev_len] = lab
                    break
    return {"x": x.astype(np.float32), "tok_lab": tok_lab, "q_class": q_class}


def teacher_mass(item: Dict, q_class: int, span_hop: int) -> np.ndarray:
    """SPARSE count teacher (#queried-class tokens per span). Heavy ties -> use
    eval_hot_metrics with it, never raw Spearman (tie ceiling ~0.7)."""
    lab = item["tok_lab"]
    n = len(lab) // span_hop
    return np.array([(lab[i * span_hop : (i + 1) * span_hop] == q_class).sum() for i in range(n)],
                    dtype=np.float64)


def smooth_teacher(item: Dict, protos: np.ndarray, q_class: int, span_hop: int) -> np.ndarray:
    """SMOOTH attention-mass teacher: per-span mean cosine(token content, query embedding) —
    the retrieval-head-mass abstraction the doc actually distills (continuous, dense, no tie
    ceiling, so the doc's Spearman>=0.8 gate applies literally). The DEFAULT fixture teacher;
    real teacher labels at dispatch come from extract_teacher_head_mass."""
    x = item["x"]
    n = x.shape[0] // span_hop
    cos = (x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)) @ protos[q_class]
    return np.array([cos[i * span_hop : (i + 1) * span_hop].mean() for i in range(n)])


def regen_x(item: Dict, protos: np.ndarray, rng: np.random.Generator, noise: float = 0.2
            ) -> np.ndarray:
    """Fresh-noise regeneration of an item's tokens from its planted labels (train-time
    augmentation): without it the scanner fingerprints each training stream's frozen noise
    instead of learning content detection (same measured failure as exhaust_set's e3)."""
    T, d = item["x"].shape
    x = noise * rng.normal(size=(T, d))
    lab = item["tok_lab"]
    for c in range(len(protos)):
        x[lab == c] += protos[c]
    return x.astype(np.float32)


def extract_teacher_head_mass(audio_path: str, question: str, head_ids: Sequence[int],
                              window_s: float = 300.0):
    """SKELETON-GPU-GATED: real teacher labels for the distillation.

    Dispatch steps (after AQ-3/G1 PASS): (1) lazy-import transformers; load the G1 teacher
    (Qwen2.5-Omni-3B/7B) frozen, EAGER attention two-pass (sdpa returns None attentions — the
    O13 trap); (2) for each (audio<=5min, question) from AudioMarathon/MMAU/SLUE + forge
    needles, record per-span attention mass a(span|q) summed over the G1 head list (10-s
    hops); (3) store (audio_id, q, span->mass) triples as .npz — students train on
    CONCATENATIONS beyond teacher length (the length-extrapolation hypothesis, tested in s4)."""
    raise NotImplementedError("GPU-gated: see docstring; synthetic teacher = make_item/teacher_mass")


# ------------------------------------------------------------------------ train / gate
def train_scout(items: List[Dict], protos: np.ndarray, span_hop: int = 16, epochs: int = 25,
                lr: float = 2e-3, seed: int = 0, lam_rank: float = 0.0, lam_wq: float = 1.0,
                d_state: int = 48, teacher: str = "smooth", augment: bool = False
                ) -> ScoutScanner:
    """Distill the teacher's span mass into the scanner. teacher='smooth' (default — the
    continuous attention-mass abstraction; validated recipe: z-scored MSE + KL + L_wq,
    held-out Spearman 0.889 / extrapolation 0.905 at seed 0) or 'sparse' (integer count
    teacher; pair with augment=True to prevent noise-fingerprinting, see regen_x). lam_rank
    enables L_rank (the validated smooth recipe does not need it; keep it available for the
    dispatch-time real teacher whose mass is heavy-tailed)."""
    MC.set_seed(seed)
    d = items[0]["x"].shape[1]
    model = ScoutScanner(d_in=d, d_state=d_state, d_query=protos.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = MC.get_rng(seed + 3)
    arng = MC.get_rng(seed + 977)
    n_cls = len(protos)
    t_fn = (lambda it, c: smooth_teacher(it, protos, c, span_hop)) if teacher == "smooth" \
        else (lambda it, c: teacher_mass(it, c, span_hop))
    for _ in range(epochs):
        order = rng.permutation(len(items))
        for s in range(0, len(order), 8):
            idx = order[s : s + 8]
            if augment:
                x = torch.stack([torch.as_tensor(regen_x(items[i], protos, arng)) for i in idx])
            else:
                x = torch.stack([torch.as_tensor(items[i]["x"]) for i in idx])
            qc = [items[i]["q_class"] for i in idx]
            wc = [(c + 1 + int(rng.integers(0, n_cls - 1))) % n_cls for c in qc]
            uq = torch.tensor(np.stack([protos[c] for c in qc]), dtype=torch.float32)
            uw = torch.tensor(np.stack([protos[c] for c in wc]), dtype=torch.float32)
            t = torch.tensor(np.stack([t_fn(items[i], items[i]["q_class"]) for i in idx]),
                             dtype=torch.float32)
            tz = (t - t.mean(-1, keepdim=True)) / t.std(-1, keepdim=True).clamp_min(1e-6)
            sq = model.span_scores(x, uq, span_hop)
            sw = model.span_scores(x, uw, span_hop)
            loss = (F.mse_loss(sq, tz)
                    + F.kl_div(F.log_softmax(sq, -1), F.softmax(tz, -1), reduction="batchmean")
                    + lam_wq * loss_wq(sq, sw))
            if lam_rank > 0:
                loss = loss + lam_rank * loss_rank(sq, tz.numpy())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def eval_spearman(model: ScoutScanner, items: List[Dict], protos: np.ndarray,
                  span_hop: int = 16, q_class: Optional[int] = None,
                  teacher: str = "smooth") -> float:
    """Tie-averaged Spearman(student, teacher) — the doc §2.3.3 gate quantity.
    teacher='smooth' (continuous — the gate applies literally) or 'sparse' (integer counts;
    heavy ties cap even a perfect separator at ~0.7, see mm_common._t_spearman — use
    eval_hot_metrics for that teacher instead of raw Spearman)."""
    rhos = []
    for it in items:
        qc = it["q_class"] if q_class is None else q_class
        s = model.span_scores(torch.as_tensor(it["x"]).unsqueeze(0),
                              torch.tensor(protos[qc], dtype=torch.float32).unsqueeze(0),
                              span_hop)[0].numpy()
        t = smooth_teacher(it, protos, qc, span_hop) if teacher == "smooth" \
            else teacher_mass(it, qc, span_hop)
        if np.ptp(t) > 0:
            rhos.append(MC.spearman_corr(s, t))
    return float(np.mean(rhos))


@torch.no_grad()
def eval_hot_metrics(model: ScoutScanner, items: List[Dict], protos: np.ndarray,
                     span_hop: int = 16, q_class: Optional[int] = None) -> Dict[str, float]:
    """Tie-robust fixture metrics: hot_recall = fraction of teacher-positive spans inside the
    student's top-|hot| (set recovery — what the localize-then-zoom pipeline consumes), and
    hot_order = Spearman restricted to the positive spans (ordering among evidence)."""
    recalls, orders = [], []
    for it in items:
        qc = it["q_class"] if q_class is None else q_class
        s = model.span_scores(torch.as_tensor(it["x"]).unsqueeze(0),
                              torch.tensor(protos[qc], dtype=torch.float32).unsqueeze(0),
                              span_hop)[0].numpy()
        t = teacher_mass(it, qc, span_hop)
        hot = np.flatnonzero(t > 0)
        if len(hot) == 0:
            continue
        top = set(np.argsort(-s)[: len(hot)].tolist())
        recalls.append(len(top & set(hot.tolist())) / len(hot))
        if len(hot) >= 3 and np.ptp(t[hot]) > 0:
            orders.append(MC.spearman_corr(s[hot], t[hot]))
    return {"hot_recall": float(np.mean(recalls)),
            "hot_order": float(np.mean(orders)) if orders else float("nan"),
            "n": len(recalls)}


def student_feasibility_gate(rho_heldout: float, bar: float = 0.8) -> Dict[str, object]:
    """The doc §2.3.3 pre-registered student gate (DRAFT bar; freeze at dispatch)."""
    return {"spearman_heldout": rho_heldout, "bar": bar, "pass": bool(rho_heldout >= bar)}


# ---------------------------------------------------------------------------- selftests
def _mk_items(n: int, seed: int, T: int = 192, d: int = 16, n_cls: int = 3
              ) -> Tuple[List[Dict], np.ndarray]:
    rng = MC.get_rng(seed)
    protos = MC.synth_prototypes(n_cls, d, seed=seed + 1)
    items = [make_item(rng, protos, T, d, q_class=int(rng.integers(0, n_cls)),
                       n_events=3, ev_len=12, noise=0.15) for _ in range(n)]
    return items, protos


_S2_CACHE: Dict[str, object] = {}


def _get_s2():
    if not _S2_CACHE:
        train, protos = _mk_items(240, seed=0)
        held, _ = _mk_items(50, seed=1000)
        model = train_scout(train, protos, epochs=25, seed=0)
        _S2_CACHE.update({"model": model, "protos": protos, "held": held, "train": train})
    return _S2_CACHE


def _s1_linear_time() -> None:
    _, protos = _mk_items(1, seed=2)
    model = ScoutScanner(d_in=16, d_state=32, d_query=16)
    u = torch.zeros(1, 16)
    with torch.no_grad():
        t0 = time.time()
        model.span_scores(torch.randn(1, 256, 16), u, 16)
        t256 = time.time() - t0
        t0 = time.time()
        model.span_scores(torch.randn(1, 2048, 16), u, 16)
        t2048 = time.time() - t0
    # structural: the forward is a scan (no (T,T) buffers anywhere); runtime ~linear in T
    assert t2048 <= 14.0 * max(t256, 1e-4), (t256, t2048)


def _s2_distills() -> None:
    r = _get_s2()  # measured at seed 0: held-out rho 0.889
    rho = eval_spearman(r["model"], r["held"], r["protos"])
    g = student_feasibility_gate(rho)
    assert g["pass"], f"held-out Spearman {rho:.3f} < 0.8 (the doc §2.3.3 gate)"


def _s3_query_conditioning() -> None:
    r = _get_s2()
    model, protos, held = r["model"], r["protos"], r["held"]
    # (a) the same stream under each query tracks THAT query's teacher (measured: >=0.85)
    rhos = [eval_spearman(model, held, protos, q_class=c) for c in range(len(protos))]
    assert min(rhos) >= 0.6, rhos
    # (b) the trained wrong-query margin holds on held-out top spans
    margins = []
    with torch.no_grad():
        for it in held[:30]:
            qc = it["q_class"]
            wc = (qc + 1) % len(protos)
            x = torch.as_tensor(it["x"]).unsqueeze(0)
            sq = model.span_scores(x, torch.tensor(protos[qc]).float().unsqueeze(0), 16)[0]
            sw = model.span_scores(x, torch.tensor(protos[wc]).float().unsqueeze(0), 16)[0]
            top = torch.topk(sq, 3).indices
            margins.append(float((sq[top] - sw[top]).mean()))
    assert np.mean(margins) > 0, np.mean(margins)


def _s4_length_extrapolation() -> None:
    r = _get_s2()  # measured at seed 0: train@192 -> eval@768 rho 0.905
    long_items, _ = _mk_items(30, seed=2000, T=768)
    rho = eval_spearman(r["model"], long_items, r["protos"])
    assert rho >= 0.6, f"train@192 -> eval@768 Spearman {rho:.3f} < 0.6"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("s1_linear_time", _s1_linear_time),
                ("s2_distills_gate", _s2_distills),
                ("s3_query_conditioning", _s3_query_conditioning),
                ("s4_length_extrapolation", _s4_length_extrapolation),
            ],
            "scout_scanner",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
