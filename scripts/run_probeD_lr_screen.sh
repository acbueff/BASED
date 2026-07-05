#!/bin/bash
# Probe-D predeclared LR/stability screen (DEC13 addendum / charter): seed 42, full-FT, <=2,000 steps, at
# LR in {5e-6, 1e-5, 2e-5}. Debug-diag ONLY (permitted for recipe/early-stop selection, DEC13(a)) — never the
# gate or needles. Fixed selection rule (applied after): the largest LR that (a) does NOT diverge (finite
# loss, no NaN, bounded grad-norm) and (b) maximizes the step-2000 in-training diag recon_real → frozen for
# the three decisive runs. Retries each LR on transient PG19/HF network failure (the first load can blip).
set -uo pipefail
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python
mkdir -p logs

for lr in 5e-6 1e-5 2e-5; do
  log="logs/probeD_screen_lr${lr}.log"
  ok=0
  for attempt in 1 2 3; do
    echo "===== screen LR=$lr attempt $attempt start $(date) ====="
    $P scripts/train_icae_baseline.py --arm standard --full-ft --seed 42 --steps 2000 \
       --lr "$lr" --ae-max-ctx 1280 --grad-diag --diag-every 500 --tag "screen_lr${lr}" --force \
       > "$log" 2>&1
    # success = a final-step diag line exists (step 1999) and no python Traceback
    if grep -q '\[diag\] step 1999 ' "$log" && ! grep -q '^Traceback' "$log"; then
      ok=1; break
    fi
    echo "  [retry] LR=$lr attempt $attempt did not complete (transient?), tail:"
    tail -3 "$log"
    sleep 5
  done
  if [ "$ok" = 1 ]; then
    echo "===== screen LR=$lr DONE $(date) — final diag: ====="
    grep '\[diag\]' "$log" | tail -1
  else
    echo "===== screen LR=$lr FAILED after 3 attempts $(date) ====="
  fi
done
echo "ALL SCREENS COMPLETE $(date)"
