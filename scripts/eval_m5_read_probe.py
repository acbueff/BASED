#!/usr/bin/env python3
"""M5 / READ-channel verdict probe — `read_value_recovery` (RT-3 + T1-5; design REQ_2026-06-30_03_m5-read-channel,
ratified [DEC19]).

This is the VERDICT probe for the TRAINED ~1–2 GPU-day M5 build (the per-layer KV read), NOT the cheap Step-0
inference-only gate — that is `scripts/d0_probe.py --tier-budgets` (`run_probe_c`). `value-in-top-256` is undefined
for a dissolved read pool (RT-3), so the M5 verdict uses a NON-attention causal-ablation probe:

  `read_value_recovery_ℓ` = the per-LAYER drop in the gold answer-token logprob when the NEEDLE tier-token V's are
  zeroed, contrasted against the drop when a RANDOM-OTHER tier-token's V's are zeroed. The needle is "causally
  read-reachable" at layer ℓ iff zeroing its V hurts the answer MORE than zeroing a random tier token's V.

**FROZEN (T1-5):** a PAIRED CONTRAST with NO absolute τ — `fires` iff CI-lower(needle-drop − random-drop) > 0,
aggregated MAX OVER LAYERS (mirrors D0(c) `any_layer`). The READ-WALL 2×2 + the verdict map read "probe-contrast
CI-lower > 0 / ≤ 0", never "> τ". The pre-registered layer-family multiple-comparison correction is pinned in
`m5_step0_frozen_meta.json` (the max-over-layers here is a SCREENING statistic; the per-layer CI-lowers are
reported for the trained-build results panel).

`--self-test` runs the pure mechanism functions on synthetic data (CPU, no model), mirroring `d0_probe.py`:
(1) the read-channel no-op byte-identity contract (CPU test 1: empty tier / gate-off == the one-shot path — the
F18-class regression guard), (2) the forward-level value-recovery property (zeroing the most-attended tier V
changes the output more than a least-attended one), and (3) the `read_value_recovery` paired-contrast aggregation.
The GPU driver runs against the TRAINED M5 read module (built post-Step-0, HUMAN-gated) and is intentionally not
wired here — see `run_probe`.
"""
import argparse
import os
import sys

os.environ.setdefault("LC_ALL", "C")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402


# ── Pure mechanism functions (CPU-testable; no torch/model) ───────────────────────────────────────

def _ci_lower(values, B=2000, seed=0):
    """One-sided 5th-percentile lower bound of the mean over examples (cluster=example). (mean, lo). Mirrors
    `d0_probe._cluster_bootstrap_lo`."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.array([arr[rng.integers(0, arr.size, arr.size)].mean() for _ in range(B)])
    return float(arr.mean()), float(np.percentile(means, 5.0))


def read_channel_apply(h, K_tier, V_tier, W_q, gate=1.0, scale=None):
    """Reference per-layer KV READ forward (RT-5a/f): out = h + gate · softmax(Q Kᵀ / √d) V, with Q = h·W_q and
    K_tier/V_tier the cached (already-projected) tier keys/values. **No-op contract (the F18-class byte-identity
    guard, CPU test 1):** an EMPTY tier (T=0) OR gate == 0 returns h UNCHANGED (byte-identical to the one-shot
    path). Pure numpy — the torch module built at the trained M5 build MUST satisfy this same contract (asserted
    again there)."""
    h = np.asarray(h, dtype=np.float64)
    if gate == 0 or K_tier is None or len(K_tier) == 0:
        return h.copy()
    K = np.asarray(K_tier, dtype=np.float64)
    V = np.asarray(V_tier, dtype=np.float64)
    d = h.shape[-1]
    scale = scale if scale is not None else (1.0 / np.sqrt(d))
    Q = h @ np.asarray(W_q, dtype=np.float64)
    logits = (Q @ K.T) * scale
    logits = logits - logits.max(axis=-1, keepdims=True)
    w = np.exp(logits)
    w = w / w.sum(axis=-1, keepdims=True)
    return h + gate * (w @ V)


def read_value_recovery(drop_needle, drop_random, B=2000, seed=0):
    """The M5 verdict statistic (RT-3 + T1-5). `drop_needle`/`drop_random`: arrays (nL, n_examples) — per-LAYER,
    per-example DROP in the gold answer-token logprob when the NEEDLE tier-token V's vs a RANDOM-OTHER tier
    token's V's are zeroed. Returns the PAIRED contrast `needle − random` per layer (mean + cluster-bootstrap
    CI-lower over examples), the MAX-OVER-LAYERS aggregate, and `fires = max_layer_ci_lo > 0` (NO absolute τ).
    Pure (CPU).

    The random-other-tier baseline controls for non-specific V-ablation damage (so the contrast isolates the
    needle's causal read). The max-over-layers is a SCREENING statistic over the ~nL-layer family (it mirrors
    D0(c) `any_layer`); the per-layer CI-lowers are reported so the trained-build results panel can apply the
    layer-family correction pinned in `m5_step0_frozen_meta.json`."""
    dn = np.asarray(drop_needle, dtype=float)
    dr = np.asarray(drop_random, dtype=float)
    assert dn.shape == dr.shape and dn.ndim == 2, ("expected (nL, n_examples)", dn.shape, dr.shape)
    nL, n = dn.shape
    contrast = dn - dr                                       # (nL, n) PAIRED (same examples, same layer)
    per_layer = []
    for L in range(nL):
        mean, lo = _ci_lower(contrast[L], B=B, seed=seed + L)
        per_layer.append({"layer": L, "mean_contrast": round(float(mean), 5), "ci_lo": round(float(lo), 5)})
    ci_los = [pl["ci_lo"] for pl in per_layer]
    best = int(np.argmax(ci_los)) if ci_los else None
    max_ci_lo = float(max(ci_los)) if ci_los else 0.0
    perex_max = contrast.max(axis=0) if n else np.array([])  # secondary descriptor (any_layer-style point est.)
    return {"per_layer": per_layer, "best_layer": best, "max_layer_ci_lo": round(max_ci_lo, 5),
            "fires": bool(max_ci_lo > 0), "n_layers": nL, "n_examples": n,
            "perex_max_mean": (round(float(perex_max.mean()), 5) if n else None),
            "note": "fires = max over layers of the per-layer PAIRED CI-lower > 0 (a screening statistic over the "
                    "nL-layer family — pin the correction in m5_step0_frozen_meta.json); NO absolute tau (T1-5); "
                    "random-other-tier baseline controls for non-specific damage."}


# ── CPU self-test (mirrors d0_probe.py::_self_test) ───────────────────────────────────────────────

def _self_test():
    rng = np.random.default_rng(0)
    d, S, T = 8, 3, 5
    h = rng.standard_normal((S, d))
    Wq = rng.standard_normal((d, d))
    K = rng.standard_normal((T, d))
    V = rng.standard_normal((T, d))
    # (1) no-op byte-identity contract: empty tier OR gate=0 → h unchanged (CPU test 1, the F18 guard).
    assert np.array_equal(read_channel_apply(h, np.zeros((0, d)), np.zeros((0, d)), Wq, gate=1.0), h)
    assert np.array_equal(read_channel_apply(h, None, None, Wq, gate=1.0), h)
    assert np.array_equal(read_channel_apply(h, K, V, Wq, gate=0.0), h)
    # a real read (gate>0, non-empty tier) DOES change h.
    base = read_channel_apply(h, K, V, Wq, gate=1.0)
    assert not np.allclose(base, h)
    # (2) forward value-recovery: zeroing the MOST-attended tier V changes the output more than a LEAST-attended.
    Q = h @ Wq
    w = Q @ K.T
    w = np.exp(w - w.max(axis=-1, keepdims=True))
    w = w / w.sum(axis=-1, keepdims=True)
    attn_mass = w.sum(axis=0)
    hi, lo = int(np.argmax(attn_mass)), int(np.argmin(attn_mass))

    def _zero_row(M, i):
        M2 = np.asarray(M, dtype=np.float64).copy(); M2[i] = 0.0; return M2
    drop_hi = np.abs(base - read_channel_apply(h, K, _zero_row(V, hi), Wq, gate=1.0)).sum()
    drop_lo = np.abs(base - read_channel_apply(h, K, _zero_row(V, lo), Wq, gate=1.0)).sum()
    assert drop_hi > drop_lo, (drop_hi, drop_lo)
    # (3) read_value_recovery aggregation: a CI-separated positive contrast at layer 2 FIRES (best_layer==2);
    #     a paired null (needle ≈ random) does NOT fire (no absolute τ; CI-lower ≤ 0).
    nL, n = 4, 200
    dn = rng.uniform(0.0, 0.05, (nL, n))
    dr = rng.uniform(0.0, 0.05, (nL, n))
    dn[2] = dn[2] + 0.5                                       # needle-V zeroing → a big extra answer-logprob drop
    r = read_value_recovery(dn, dr)
    assert r["fires"] and r["best_layer"] == 2, r
    base_null = rng.uniform(0.0, 0.05, (nL, n))
    rn = read_value_recovery(base_null, base_null + rng.normal(0.0, 0.001, (nL, n)))
    assert not rn["fires"], rn                               # paired ~0 contrast → does not fire
    print("PASS: M5 read-probe self-test (byte-identity no-op + forward value-recovery + read_value_recovery "
          "paired-contrast aggregation)")


def run_probe(args):
    """The GPU driver runs `read_value_recovery` against the TRAINED M5 per-layer read module (zeroing the needle
    vs a random-other tier token's cached V per layer, re-decoding the gold answer). That module is the
    ~1–2 GPU-day build, gated BEHIND the Step-0 result + explicit HUMAN approval ([DEC19]; CONTINUATION_PROMPT
    §5a). It is intentionally NOT wired here — the cheap Step-0 inference gate is `d0_probe.py --tier-budgets`."""
    sys.exit("eval_m5_read_probe: the GPU driver runs against the TRAINED M5 read module (not yet built — the "
             "human-gated ~1–2 GPU-day build per [DEC19]). The cheap Step-0 gate is `scripts/d0_probe.py "
             "--tier-budgets 256,1024,2048,full`. Use `--self-test` for the CPU mechanism check.")


def main():
    ap = argparse.ArgumentParser(description="M5 READ-channel verdict probe (read_value_recovery; RT-3/T1-5)")
    ap.add_argument("--self-test", action="store_true", help="CPU mechanism self-test (no model)")
    args = ap.parse_args()
    if args.self_test:
        _self_test(); return
    run_probe(args)


if __name__ == "__main__":
    main()
