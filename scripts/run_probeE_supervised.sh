#!/bin/bash
# Probe E (DEC13(c) firewalled arm-specific): the SUPERVISED full-FT ICAE arm — AE + PWC(needle/fact)
# objective on the SAME synthetic needle family HASTE's selector saw, on the TRAIN split (leak-free). This is
# the residual architecture-vs-supervision arm (does needle supervision let an all-soft compressor answer
# needles at matched budget?). PWC-ratio 0.2 (the ratified Probe-E setting; the old 0.5 starved AE → 0.08).
# Same frozen recipe as the standard decisive runs: full-FT, LR 1e-5, 20k, --ae-max-ctx 1280, --ckpt-every
# 2000, under the fail-safe freeze-watcher, seeds 42/137/2024 sequential. Gate (G2 is HARD for supervised).
set -uo pipefail
export LC_ALL=C
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python
mkdir -p logs

for seed in 42 137 2024; do
  log="logs/probeE_supervised_s${seed}.log"
  echo "===== Probe E (supervised) seed=$seed LR=1e-5 pwc=0.2 start $(date) ====="
  $P scripts/train_icae_baseline.py --arm supervised --full-ft --seed "$seed" --steps 20000 \
     --lr 1e-5 --pwc-ratio 0.2 --ae-max-ctx 1280 --ckpt-every 2000 --grad-diag --diag-every 500 \
     --tag "s${seed}" --force > "$log" 2>&1 &
  TRAIN_PID=$!
  echo "  train pid=$TRAIN_PID; launching fail-safe freeze-watcher"
  bash scripts/watch_icae_freeze.sh "$log" "$TRAIN_PID" 60 0.50 10000 >> "$log" 2>&1 &
  WATCH_PID=$!
  wait "$TRAIN_PID"; TRAIN_RC=$?
  kill "$WATCH_PID" 2>/dev/null || true
  echo "===== Probe E seed=$seed end rc=$TRAIN_RC $(date) ====="
  grep -E '\[diag\] step 1[0-9]{4}|Saved checkpoint|fingerprint|FATAL|FREEZE' "$log" | tail -5
done
echo "ALL PROBE-E RUNS COMPLETE $(date)"
