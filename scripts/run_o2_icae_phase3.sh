#!/bin/bash
# O2/W2 Phase-3 driver: train both ICAE arms (sequential — each peaks ~59GB, no parallel), then the
# AE-fidelity gate + paired NIAH panel, then the three-way stats. Detached/idempotent; --force overwrites.
# Implementation shipped per REV_2026-06-22_04_o2-icae-implementation__code__r2. NOT GC'd (preflight: fits).
set -euo pipefail
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python
STEPS="${STEPS:-15000}"   # raised from 4000: first run under-trained the ≤4× AE gate regime
LORA="${LORA:-128}"       # raised from 16: r16 was capacity-ceilinged (~0.43 recon ≪ 0.95 gate)

echo "===== $(date) train icae_standard (steps=$STEPS, lora=$LORA) ====="
$P scripts/train_icae_baseline.py --arm standard   --lora-rank "$LORA" --steps "$STEPS" --diag-every 1000 --force

echo "===== $(date) train icae_supervised (steps=$STEPS, lora=$LORA) ====="
$P scripts/train_icae_baseline.py --arm supervised --lora-rank "$LORA" --steps "$STEPS" --diag-every 1000 --force

echo "===== $(date) eval: AE-fidelity gate + paired NIAH (seeds 42/137/2024, n_per=10) ====="
$P scripts/eval_icae_baseline.py --arms standard,supervised --lora-rank "$LORA" \
    --standard-ckpt "checkpoints/icae_standard_m320_r${LORA}.pt" \
    --supervised-ckpt "checkpoints/icae_supervised_m320_r${LORA}.pt" --force

echo "===== $(date) analyze: three-way decision rule ====="
$P scripts/analyze_o2_icae.py --force

echo "===== $(date) O2 PHASE-3 DONE ====="
