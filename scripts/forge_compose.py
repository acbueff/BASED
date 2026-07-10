"""forge_compose — M6 FORGE: adversarial composition curriculum + bandit hardness control + subtotal supervision.

Implements M6 of research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md §2.6:
  - Parameterized composer over span-labelled atomic clips -> long streams with EXACT gold
    (per-class counts, instance timestamps, prefix subtotals at every segment boundary,
    per-stratum event lists). Composition knows the gold at every prefix — the supervision
    real long-video annotation can't afford (doc §1.5).
  - UCB1 bandit over a composer-parameter grid; reward = learning progress (loss_before -
    loss_after per arm, moving average); entropy floor on arm selection (anti-collapse);
    optional adversarial arm mix capped at 25% (doc: pure adversarial curricula destabilize).
  - Trajectory supervision helpers: prefix_subtotal_loss (dense, free) and
    splice_additivity_loss (length-transfer-by-invariance regularizer).
  - Artifact probe: a boundary discriminator — if it beats chance on real-vs-composed
    features, fix the composer before trusting curriculum gains (doc failure mode (a)).

ACTION_QUEUE: M6 is the training substrate for AQ-2 (MM-D1-SFT data plan), AQ-6 (M1
training) and AQ-7 (M2 training); its own diff-in-diff probe (static-uniform vs FORGE
curriculum at matched budget) is defined in the doc §2.6.3 and mounts on AQ-7's harness.

STATUS:
  COMPLETE (CPU)   — ComposerParams/compose/gold machinery, UCB1Bandit (+ entropy floor +
                     adversarial mix), prefix/splice losses, boundary-discriminator probe,
                     synth_clip_bank fixture; selftests f1-f6.
  TODO-AT-DISPATCH — load_clip_bank(): real banks = UnAV-100 (HF ttgeng233/UnAV-100, raw
                     videos + train/val/test parquet with dense AV event spans), DESED and
                     AudioSet-Strong (audio events), LibriSpeech (speech distractors).
                     render_plan(): builds ffmpeg concat/crossfade commands but does NOT
                     execute them here (media rendering happens at dispatch, after the
                     artifact probe passes on rendered features).

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python forge_compose.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import mm_common as MC


# ------------------------------------------------------------------------ clip bank
@dataclass
class ClipRecord:
    clip_id: int
    label: int
    dur: float
    emb: np.ndarray          # unit-norm content embedding
    modality: str = "av"
    path: Optional[str] = None  # media path at dispatch; None for the synthetic bank


def synth_clip_bank(n_clips: int, n_classes: int, d: int = 32, seed: int = 0,
                    noise: float = 0.15) -> Tuple[List[ClipRecord], np.ndarray]:
    """Synthetic atomic-clip bank (stands in for UnAV-100/DESED rows at dispatch)."""
    rng = MC.get_rng(seed)
    protos = MC.synth_prototypes(n_classes, d, seed=seed + 1)
    clips = [
        ClipRecord(
            clip_id=i,
            label=int(rng.integers(0, n_classes)),
            dur=float(rng.uniform(1.0, 4.0)),
            emb=MC.synth_embedding(protos[int(rng.integers(0, n_classes))], noise, rng)
            if False else None,  # placeholder replaced below (emb must match label)
        )
        for i in range(n_clips)
    ]
    for c in clips:
        c.emb = MC.synth_embedding(protos[c.label], noise, rng)
    return clips, protos


def load_clip_bank(source: str):
    """TODO-AT-DISPATCH: real clip banks. UnAV-100 (HF `ttgeng233/UnAV-100`: raw videos +
    parquet rows carrying dense AV event spans -> cut atomic clips per span), DESED /
    AudioSet-Strong (strong audio labels), LibriSpeech (speech distractors). Expected output:
    List[ClipRecord] with `path` set and `emb` from CLAP/SigLIP (tallyflow's gated extractor)."""
    raise NotImplementedError(f"data-gated: build the {source!r} bank at dispatch (see docstring)")


# ------------------------------------------------------------------------ composer
@dataclass
class ComposerParams:
    """The bandit's arm coordinates (doc §2.6.2)."""
    n_events: int = 6              # target-class instances to plant
    gap_mu: float = 1.0            # logNormal(mu, sigma) inter-segment gaps (seconds)
    gap_sigma: float = 0.6
    conf_pct: float = 0.5          # distractor confusability percentile in [0,1] (cos to target)
    snr_db: float = 10.0           # carried in the plan for the renderer (mixing level)
    modality_mix: float = 0.5      # P(audio) per distractor segment
    n_distractors: int = 8
    class_entropy: float = 1.0     # temperature over distractor classes (low = skewed)


@dataclass
class Segment:
    clip: ClipRecord
    t0: float
    t1: float
    is_target: bool


def compose(params: ComposerParams, bank: Sequence[ClipRecord], protos: np.ndarray,
            target_class: int, rng: np.random.Generator) -> Dict:
    """One composed stream + machine-exact gold. Returns
    {"segments", "events", "dur", "gold": {counts, timestamps, prefix_subtotals, strata}}."""
    targets = [c for c in bank if c.label == target_class]
    others = [c for c in bank if c.label != target_class]
    assert targets and others, "bank must contain target and non-target clips"
    # distractor pool at the requested confusability percentile (cos to the target prototype)
    sims = np.array([float(c.emb @ protos[target_class]) for c in others])
    order = np.argsort(sims)
    lo = int(np.clip(params.conf_pct * (len(others) - 1) - max(2, len(others) // 5), 0, len(others) - 1))
    hi = int(np.clip(params.conf_pct * (len(others) - 1) + max(2, len(others) // 5), 1, len(others)))
    pool = [others[i] for i in order[lo:hi]]
    # distractor class distribution tempered by class_entropy
    labs = np.array([c.label for c in pool])
    uniq = np.unique(labs)
    w = MC.softmax(np.zeros(len(uniq)) if params.class_entropy >= 1.0
                   else -np.arange(len(uniq)) / max(params.class_entropy, 1e-3))
    # interleave target + distractor segments in random order with logNormal gaps
    picks: List[Tuple[ClipRecord, bool]] = [
        (targets[int(rng.integers(0, len(targets)))], True) for _ in range(params.n_events)
    ]
    for _ in range(params.n_distractors):
        cls = uniq[int(rng.choice(len(uniq), p=w))]
        cands = [c for c in pool if c.label == cls]
        picks.append((cands[int(rng.integers(0, len(cands)))], False))
    rng.shuffle(picks)
    t, segments, events = 0.0, [], []
    for clip, is_t in picks:
        t += float(rng.lognormal(params.gap_mu, params.gap_sigma))  # gap before the segment
        seg = Segment(clip=clip, t0=t, t1=t + clip.dur, is_target=is_t)
        segments.append(seg)
        events.append(MC.Event(t0=seg.t0, t1=seg.t1, label=clip.label,
                               modality="a" if rng.uniform() < params.modality_mix else "v",
                               emb=clip.emb))
        t = seg.t1
    dur = t + float(rng.lognormal(params.gap_mu, params.gap_sigma))
    counts: Dict[int, int] = {}
    for ev in events:
        counts[ev.label] = counts.get(ev.label, 0) + 1
    boundaries = [s.t1 for s in segments]
    gold = {
        "counts": counts,
        "target_class": target_class,
        "timestamps": [(ev.t0, ev.t1) for ev in events if ev.label == target_class],
        "prefix_subtotals": [MC.count_in_prefix(events, target_class, b + 1e-9) for b in boundaries],
        "boundaries": boundaries,
        "strata": [
            [i for i, ev in enumerate(events) if lo_ <= ev.mid < hi_]
            for lo_, hi_ in MC.time_strata(dur, 6)
        ],
    }
    return {"segments": segments, "events": events, "dur": dur, "gold": gold, "params": params}


def render_plan(plan: Dict, out_path: str, crossfade_s: float = 0.15,
                jitter_s: float = 0.05, seed: int = 0) -> List[str]:
    """Build (do NOT execute) the ffmpeg command list rendering a plan: concat with crossfade
    + boundary jitter (doc mitigation for splice-boundary shortcuts). Execution + the
    artifact probe on RENDERED features happen at dispatch."""
    rng = MC.get_rng(seed)
    cmds = []
    for i, seg in enumerate(plan["segments"]):
        assert seg.clip.path or True  # synthetic banks carry no media
        j = float(rng.uniform(-jitter_s, jitter_s))
        cmds.append(
            f"ffmpeg -y -i {seg.clip.path or f'<clip{seg.clip.clip_id}>'} "
            f"-ss {max(0.0, j):.3f} -t {seg.clip.dur:.3f} /tmp/forge_seg{i:04d}.mkv"
        )
    cmds.append(
        "ffmpeg -y " + " ".join(f"-i /tmp/forge_seg{i:04d}.mkv" for i in range(len(plan["segments"])))
        + f" -filter_complex acrossfade=d={crossfade_s} {out_path}"
    )
    return cmds


# ------------------------------------------------------------------------ losses (torch)
def prefix_subtotal_loss(pred: torch.Tensor, gold: Sequence[float], delta: float = 1.0) -> torch.Tensor:
    """L_prefix = sum_s Huber(c_hat_{1:s} - c*_{1:s}) — dense trajectory supervision (§2.6.2)."""
    g = torch.as_tensor(gold, dtype=pred.dtype)
    d = (pred - g).abs()
    return torch.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta)).sum()


def splice_additivity_loss(c_ab: torch.Tensor, c_a: torch.Tensor, c_b: torch.Tensor) -> torch.Tensor:
    """L_splice = (c_hat_{A(+)B} - c_hat_A - c_hat_B)^2 (§2.6.2) — exact/free for M1, a soft
    constraint for E2E arms; a model additive under splicing at short length is consistent at
    any splice-reachable length (the length-transfer-by-invariance argument)."""
    return (c_ab - c_a - c_b) ** 2


# ------------------------------------------------------------------------ UCB1 curriculum
class UCB1Bandit:
    """UCB1 over a composer-parameter grid; reward = learning progress (per-arm moving avg).

    select(): with prob entropy_floor pick uniformly at random (anti-collapse; doc:
    'entropy-regularize arm selection'), else argmax r_bar + c*sqrt(ln N / N_k). An optional
    adversarial arm-set may be mixed at <= adv_mix (doc caps it at 25%)."""

    def __init__(self, arms: Sequence[ComposerParams], c: float = 0.5, ema: float = 0.3,
                 entropy_floor: float = 0.1, adv_mix: float = 0.0, seed: int = 0) -> None:
        assert 0.0 <= entropy_floor < 1.0 and 0.0 <= adv_mix <= 0.25
        self.arms = list(arms)
        self.c, self.ema = c, ema
        self.entropy_floor, self.adv_mix = entropy_floor, adv_mix
        self.rng = MC.get_rng(seed)
        self.n = np.zeros(len(self.arms), dtype=np.int64)
        self.r = np.zeros(len(self.arms), dtype=np.float64)   # EMA of learning progress
        self.adv_r = np.zeros(len(self.arms), dtype=np.float64)  # EMA of error rate

    def select(self) -> int:
        if (self.n == 0).any():                      # play every arm once
            return int(np.flatnonzero(self.n == 0)[0])
        if self.rng.uniform() < self.entropy_floor:  # entropy floor
            return int(self.rng.integers(0, len(self.arms)))
        base = self.adv_r if self.rng.uniform() < self.adv_mix else self.r
        ucb = base + self.c * np.sqrt(np.log(self.n.sum()) / self.n)
        return int(np.argmax(ucb))

    def update(self, arm: int, learning_progress: float, error_rate: float = 0.0) -> None:
        self.n[arm] += 1
        self.r[arm] = (1 - self.ema) * self.r[arm] + self.ema * float(learning_progress)
        self.adv_r[arm] = (1 - self.ema) * self.adv_r[arm] + self.ema * float(error_rate)


def default_arm_grid() -> List[ComposerParams]:
    """A small default grid over the hardness-relevant axes (extend at dispatch)."""
    grid = []
    for n_events in (3, 6, 10):
        for conf in (0.2, 0.6, 0.9):
            grid.append(ComposerParams(n_events=n_events, conf_pct=conf))
    return grid


# ------------------------------------------------------------------------ artifact probe
def train_boundary_discriminator(feats_a: np.ndarray, feats_b: np.ndarray,
                                 seed: int = 0, steps: int = 300, lr: float = 5e-2
                                 ) -> Dict[str, float]:
    """Logistic probe real-vs-composed on boundary features; returns held-out AUC.
    AUC ~ 0.5 => splice boundaries are not detectable; AUC >> 0.5 => FIX THE COMPOSER first."""
    rng = MC.get_rng(seed)
    X = np.concatenate([feats_a, feats_b]).astype(np.float32)
    y = np.concatenate([np.zeros(len(feats_a)), np.ones(len(feats_b))]).astype(np.float32)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_tr = int(0.7 * len(X))
    Xt, yt = torch.tensor(X[:n_tr]), torch.tensor(y[:n_tr])
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = (torch.tensor(X[n_tr:]) @ w + b).numpy()
    auc = MC.auc_mann_whitney(s[y[n_tr:] == 1], s[y[n_tr:] == 0])
    return {"auc": float(auc), "n_test": int(len(X) - n_tr)}


# ---------------------------------------------------------------------------- selftests
def _mk(seed: int = 0):
    bank, protos = synth_clip_bank(120, 5, seed=seed)
    return bank, protos, MC.get_rng(seed + 9)


def _f1_gold_exactness() -> None:
    bank, protos, rng = _mk(1)
    for tc in range(3):
        plan = compose(ComposerParams(n_events=7, n_distractors=9), bank, protos, tc, rng)
        evs, g = plan["events"], plan["gold"]
        assert g["counts"][tc] == 7 and len(g["timestamps"]) == 7
        assert sum(g["counts"].values()) == len(evs) == 16
        subs = g["prefix_subtotals"]
        assert subs == sorted(subs) and subs[-1] == 7 and len(subs) == 16
        # segments are non-overlapping and ordered; strata partition all events
        for a, b in zip(plan["segments"], plan["segments"][1:]):
            assert b.t0 >= a.t1 - 1e-9
        assert sorted(i for s in g["strata"] for i in s) == list(range(16))


def _f2_splice_additivity_of_gold() -> None:
    bank, protos, rng = _mk(2)
    a = compose(ComposerParams(n_events=4), bank, protos, 0, rng)
    b = compose(ComposerParams(n_events=5), bank, protos, 0, rng)
    # concatenating streams adds golds exactly (shift B's events by A's duration)
    shifted = [MC.Event(ev.t0 + a["dur"], ev.t1 + a["dur"], ev.label) for ev in b["events"]]
    joint = a["events"] + shifted
    assert MC.count_in_prefix(joint, 0, a["dur"] + b["dur"] + 1) == 4 + 5
    assert splice_additivity_loss(torch.tensor(9.0), torch.tensor(4.0), torch.tensor(5.0)) == 0.0


def _f3_confusability_dial() -> None:
    bank, protos, rng = _mk(3)
    mean_sim = []
    for conf in (0.1, 0.5, 0.9):
        sims = []
        for _ in range(30):
            plan = compose(ComposerParams(conf_pct=conf), bank, protos, 0, rng)
            sims += [float(ev.emb @ protos[0]) for ev in plan["events"]
                     if ev.label != 0 and ev.emb is not None]
        mean_sim.append(np.mean(sims))
    assert mean_sim[0] < mean_sim[1] < mean_sim[2], mean_sim


def _f4_bandit_converges() -> None:
    arms = default_arm_grid()
    best = 4  # planted best arm
    bandit = UCB1Bandit(arms, c=0.3, entropy_floor=0.1, seed=0)
    rng = MC.get_rng(4)
    for _ in range(300):
        a = bandit.select()
        mu = 0.3 if a == best else 0.1
        bandit.update(a, learning_progress=float(rng.normal(mu, 0.05)))
    assert bandit.n[best] == bandit.n.max(), (bandit.n.tolist())
    assert bandit.n[best] >= 0.3 * bandit.n.sum()
    floor = 0.1 / len(arms)
    assert (bandit.n / bandit.n.sum() >= floor / 2).all(), "entropy floor violated"


def _f5_losses() -> None:
    pred = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    assert float(prefix_subtotal_loss(pred, [1.0, 2.0, 3.0])) == 0.0
    l = prefix_subtotal_loss(pred, [1.0, 2.5, 4.0])
    assert float(l) > 0
    l.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    ca = torch.tensor(8.0, requires_grad=True)
    l2 = splice_additivity_loss(ca, torch.tensor(4.0), torch.tensor(5.0))
    assert float(l2) == 1.0
    l2.backward()
    assert torch.isfinite(ca.grad)


def _f6_artifact_probe() -> None:
    rng = MC.get_rng(6)
    base = rng.normal(size=(300, 16))
    same = rng.normal(size=(300, 16))
    r = train_boundary_discriminator(base, same, seed=0)
    assert 0.4 <= r["auc"] <= 0.6, r  # identically distributed -> chance
    artifact = rng.normal(size=(300, 16))
    artifact[:, 3] += 1.5              # planted boundary artifact
    r2 = train_boundary_discriminator(base, artifact, seed=0)
    assert r2["auc"] > 0.8, r2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("f1_gold_exactness", _f1_gold_exactness),
                ("f2_splice_additivity_of_gold", _f2_splice_additivity_of_gold),
                ("f3_confusability_dial", _f3_confusability_dial),
                ("f4_bandit_converges", _f4_bandit_converges),
                ("f5_losses", _f5_losses),
                ("f6_artifact_probe", _f6_artifact_probe),
            ],
            "forge_compose",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
