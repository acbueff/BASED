"""prism_probe — M5/AQ-12: the PRISM encoder linear-probe kill-test + the D5 caption probe.

Implements the CHEAPEST decisive probes of novel doc §2.5.3 (M5 PRISM) and deep doc §3-D5:
  (1) Layerwise linear probes at 1 Hz pooling — does the frozen audio encoder linearly carry
      F0 (ridge regression, R^2), speaker identity and emotion (linear classifiers, acc/AUC)
      at ANY layer? If no layer carries a cue, a connector cannot rescue it -> PRISM dies for
      a CPU-day (the kill). Thresholds DRAFT in research/mm_probe_bars_DRAFT.json (AQ-12).
  (2) The D5 gold-attribute-augmented caption probe scaffold: if captions + gold attributes
      close >= ~0.8 of the ER/SAR/SER gap, the family is caption-fixable and the connector
      story dies (model calls are dispatch-time; the scaffold builds prompts + scores gaps).

ACTION_QUEUE: AQ-12 (CPU-day probe; feature extraction is one GPU pass, then all analysis CPU).

STATUS:
  COMPLETE (CPU)     — ridge/classifier probes, per-layer table, verdict logic, pooling,
                       caption scaffold + gap-closure scorer; selftests p1-p3.
  SKELETON-GPU-GATED — load_encoder_features(): one pass of WavLM / AF-Whisper /
                       Qwen2.5-Omni audio encoder over AudioMarathon clips, layerwise
                       hidden states pooled to 1 Hz, saved as .npz (format documented).

Selftest (from scripts/): /home/andbu/miniconda3/envs/ml/bin/python prism_probe.py --selftest
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC

DRAFT_BARS = {"f0_r2": 0.5, "speaker_auc": 0.70, "emotion_auc": 0.70}  # TBD at freeze (AQ-12)


# ------------------------------------------------------------------------ pooling + probes
def pool_1hz(feats: np.ndarray, frames_per_s: int) -> np.ndarray:
    """(T_frames, d) -> (T_seconds, d) mean pooling (PRISM's Z_par rate argument: 1 tok/s)."""
    T = (feats.shape[0] // frames_per_s) * frames_per_s
    return feats[:T].reshape(-1, frames_per_s, feats.shape[1]).mean(axis=1)


def ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
                      lam: float = 1e-2) -> np.ndarray:
    """Closed-form ridge (bias folded in)."""
    Xb = np.concatenate([X_tr, np.ones((len(X_tr), 1))], axis=1)
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    w = np.linalg.solve(A, Xb.T @ y_tr)
    return np.concatenate([X_te, np.ones((len(X_te), 1))], axis=1) @ w


def r_squared(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def linear_classifier_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
                            y_te: np.ndarray, n_classes: int) -> Dict[str, float]:
    """One-vs-rest ridge classifier -> accuracy + macro AUC (no sklearn dependency)."""
    scores = np.stack(
        [ridge_fit_predict(X_tr, (y_tr == c).astype(np.float64), X_te) for c in range(n_classes)],
        axis=1,
    )
    acc = float((scores.argmax(1) == y_te).mean())
    aucs = []
    for c in range(n_classes):
        pos, neg = scores[y_te == c, c], scores[y_te != c, c]
        if len(pos) and len(neg):
            aucs.append(MC.auc_mann_whitney(pos, neg))
    return {"acc": acc, "auc": float(np.mean(aucs))}


def probe_layers(features: Sequence[np.ndarray], labels: Dict[str, np.ndarray],
                 train_frac: float = 0.7, seed: int = 0) -> Dict[str, object]:
    """The AQ-12 core: per-layer linear probes for f0 (R^2) / speaker (AUC) / emotion (AUC).

    features: per-layer arrays (N_clips, T_1hz, d) — ALREADY 1 Hz pooled (see pool_1hz /
    load_encoder_features). labels: {"f0": (N,), "speaker": (N,), "emotion": (N,)} —
    clip-level (frame labels are mean-pooled upstream at dispatch).
    Returns per-layer table + best layer per cue + the DRAFT verdict."""
    rng = MC.get_rng(seed)
    N = features[0].shape[0]
    idx = rng.permutation(N)
    tr, te = idx[: int(train_frac * N)], idx[int(train_frac * N) :]
    table: List[Dict[str, float]] = []
    for L, F in enumerate(features):
        X = F.mean(axis=1)  # clip-level readout of the 1 Hz stream
        row: Dict[str, float] = {"layer": L}
        if "f0" in labels:
            row["f0_r2"] = r_squared(labels["f0"][te], ridge_fit_predict(X[tr], labels["f0"][tr], X[te]))
        for cue in ("speaker", "emotion"):
            if cue in labels:
                y = labels[cue].astype(int)
                r = linear_classifier_probe(X[tr], y[tr], X[te], y[te], int(y.max()) + 1)
                row[f"{cue}_acc"], row[f"{cue}_auc"] = r["acc"], r["auc"]
        table.append(row)
    best = {
        "f0": int(np.argmax([r.get("f0_r2", -np.inf) for r in table])),
        "speaker": int(np.argmax([r.get("speaker_auc", -np.inf) for r in table])),
        "emotion": int(np.argmax([r.get("emotion_auc", -np.inf) for r in table])),
    }
    verdict = {
        "f0_carried": table[best["f0"]].get("f0_r2", -1) >= DRAFT_BARS["f0_r2"],
        "speaker_carried": table[best["speaker"]].get("speaker_auc", -1) >= DRAFT_BARS["speaker_auc"],
        "emotion_carried": table[best["emotion"]].get("emotion_auc", -1) >= DRAFT_BARS["emotion_auc"],
        "_note": "DRAFT bars (AQ-12); a cue no layer carries linearly at 1 Hz cannot be "
                 "rescued by a connector -> PRISM dies for that cue",
    }
    return {"table": table, "best_layer": best, "verdict": verdict}


def load_encoder_features(clips: Sequence[str], model_id: str = "Qwen/Qwen2.5-Omni-3B"):
    """SKELETON-GPU-GATED: layerwise 1 Hz features for AQ-12.

    Dispatch steps: (1) lazy-import transformers/torchaudio INSIDE this function; (2) run the
    FROZEN audio encoder (WavLM-large / AF-Whisper / Qwen2.5-Omni audio tower — lower layers
    carry prosody, doc §2.5.3) over AudioMarathon clips with output_hidden_states; (3) pool
    each layer to 1 Hz via pool_1hz(frames_per_s = encoder frame rate); (4) save
    research/prism_features_<model>.npz with arrays layer{L} = (N, T_1hz, d) + labels from
    the AudioMarathon metadata (f0 via praat/pyworld on the raw audio, speaker/emotion ids
    from the task annotations). All downstream analysis is CPU (probe_layers)."""
    raise NotImplementedError("GPU-gated: one encoder pass at dispatch; see docstring")


# ------------------------------------------------------------------------ D5 caption probe
def build_caption_prompt(caption: str, gold_attributes: Dict[str, str]) -> str:
    """Attribute-augmented caption for the D5 probe: the plain caption plus EVERY gold
    paralinguistic descriptor exactly once (pitch/speaker/emotion/rate...)."""
    attrs = "; ".join(f"{k}: {v}" for k, v in sorted(gold_attributes.items()))
    return f"{caption}\n[paralinguistic attributes] {attrs}"


def score_caption_arm(records: Sequence[Dict[str, float]], closure_bar: float = 0.8) -> Dict[str, object]:
    """Gap-closure = (aug - plain) / (gold_ceiling - plain), averaged over task records
    {plain, aug, gold_ceiling}. closure >= closure_bar (DRAFT) -> 'caption-fixable': the
    family's failure is an information bottleneck captions can carry -> the PRISM/D5
    connector story dies for that family (deep doc §3-D5 probe)."""
    closures = []
    for r in records:
        denom = r["gold_ceiling"] - r["plain"]
        if denom > 1e-9:
            closures.append((r["aug"] - r["plain"]) / denom)
    mean_closure = float(np.mean(closures)) if closures else float("nan")
    return {"mean_closure": mean_closure, "n": len(closures),
            "caption_fixable": bool(closures and mean_closure >= closure_bar),
            "_bar": closure_bar, "_status": "DRAFT"}


# ---------------------------------------------------------------------------- selftests
def _synth_features(seed: int = 0, n_layers: int = 6, N: int = 240, T: int = 8, d: int = 24):
    """Planted cues: f0 = a linear direction at layer 2; speaker clusters at layer 3;
    emotion (weaker) at layer 4; other layers pure noise."""
    rng = MC.get_rng(seed)
    f0 = rng.uniform(80, 300, size=N)
    speaker = rng.integers(0, 6, size=N)
    emotion = rng.integers(0, 4, size=N)
    spk_proto = MC.synth_prototypes(6, d, seed=seed + 1)
    emo_proto = MC.synth_prototypes(4, d, seed=seed + 2)
    f0_dir = MC.synth_prototypes(1, d, seed=seed + 3)[0]
    feats = []
    for L in range(n_layers):
        F = rng.normal(size=(N, T, d))
        if L == 2:
            F += 0.02 * (f0[:, None, None] - 190.0) * f0_dir[None, None, :]
        if L == 3:
            F += 2.0 * spk_proto[speaker][:, None, :]
        if L == 4:
            F += 0.8 * emo_proto[emotion][:, None, :]
        feats.append(F)
    return feats, {"f0": f0, "speaker": speaker, "emotion": emotion}


def _p1_probe_recovers_planted() -> None:
    feats, labels = _synth_features(seed=0)
    r = probe_layers(feats, labels)
    assert r["best_layer"]["f0"] == 2 and r["best_layer"]["speaker"] == 3
    assert r["best_layer"]["emotion"] == 4
    t = r["table"]
    assert t[2]["f0_r2"] >= 0.8 and t[0]["f0_r2"] < 0.2
    assert t[3]["speaker_acc"] >= 0.9 and abs(t[0]["speaker_auc"] - 0.5) < 0.12
    assert 0.6 <= t[4]["emotion_auc"] <= 1.0
    assert r["verdict"]["f0_carried"] and r["verdict"]["speaker_carried"]


def _p2_pooling_correctness() -> None:
    step = np.zeros((10, 2))
    step[5:, 0] = 1.0
    pooled = pool_1hz(step, frames_per_s=5)
    assert pooled.shape == (2, 2)
    assert pooled[0, 0] == 0.0 and pooled[1, 0] == 1.0 and pooled[:, 1].sum() == 0.0


def _p3_caption_scaffold() -> None:
    p = build_caption_prompt("A man speaks.", {"pitch": "rising", "emotion": "angry"})
    assert p.count("pitch: rising") == 1 and p.count("emotion: angry") == 1
    fixable = score_caption_arm([{"plain": 0.3, "aug": 0.62, "gold_ceiling": 0.65}] * 5)
    assert fixable["caption_fixable"] and abs(fixable["mean_closure"] - 0.914) < 0.01
    not_fix = score_caption_arm([{"plain": 0.3, "aug": 0.35, "gold_ceiling": 0.65}] * 5)
    assert not not_fix["caption_fixable"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests(
            [
                ("p1_probe_recovers_planted", _p1_probe_recovers_planted),
                ("p2_pooling_correctness", _p2_pooling_correctness),
                ("p3_caption_scaffold", _p3_caption_scaffold),
            ],
            "prism_probe",
        )
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
