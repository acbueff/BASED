#!/bin/bash
# Probe-D three decisive runs (DEC13 addendum / charter): seeds 42/137/2024, full-FT, 20k steps, frozen recipe
# (flat constant LR from the screen, grad-clip 1.0, batch 1), --ae-max-ctx 1280 (the ≤4× gate regime),
# --ckpt-every 2000 (best-by-diag + final), each under the lenient fail-safe freeze-watcher. SEQUENTIAL (the
# retro lesson: sequential beats parallel for freeze-killed runs — first verdict early, same wall-clock, no
# single-GPU contention). The gate (eval_icae_baseline.py --full-ft --gate-only) on best+final per seed is the
# SOLE admission signal; this script only trains.
#
# Usage: scripts/run_probeD_decisive.sh <lr>     (lr frozen by scripts/run_probeD_lr_screen.sh)
set -uo pipefail
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python
LR="${1:?usage: run_probeD_decisive.sh <lr>  (the frozen screen LR)}"
mkdir -p logs

for seed in 42 137 2024; do
  log="logs/probeD_decisive_s${seed}.log"
  echo "===== decisive seed=$seed LR=$LR start $(date) ====="
  $P scripts/train_icae_baseline.py --arm standard --full-ft --seed "$seed" --steps 20000 \
     --lr "$LR" --ae-max-ctx 1280 --ckpt-every 2000 --grad-diag --diag-every 500 \
     --tag "s${seed}" --force > "$log" 2>&1 &
  TRAIN_PID=$!
  echo "  train pid=$TRAIN_PID; launching fail-safe freeze-watcher"
  bash scripts/watch_icae_freeze.sh "$log" "$TRAIN_PID" 60 0.50 10000 >> "$log" 2>&1 &
  WATCH_PID=$!
  wait "$TRAIN_PID"; TRAIN_RC=$?
  kill "$WATCH_PID" 2>/dev/null || true            # stop the watcher once train ends
  echo "===== decisive seed=$seed end rc=$TRAIN_RC $(date) ====="
  grep -E '\[diag\] step 1[0-9]{4}|Saved checkpoint|fingerprint|FATAL|FREEZE|best=' "$log" | tail -6
done
echo "ALL DECISIVE RUNS COMPLETE $(date)"
