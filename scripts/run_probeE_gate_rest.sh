#!/bin/bash
# Complete the supervised-arm gate table (appendix honesty, REV_…_11 finding #2): wait for the s2024 re-run
# to finish, then gate the 4 not-yet-gated supervised checkpoints (s42_best, s137_best, s2024, s2024_best).
# s42 (admissible) + s137 (G1-fail) finals are already gated. Gate-only; the gate is the sole admission signal.
set -uo pipefail
export LC_ALL=C
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python

# 1) wait for the s2024 supervised re-run to land its final checkpoint (or its driver to report DONE)
for i in $(seq 1 120); do
  grep -q "S2024 SUPERVISED RERUN DONE" logs/probeE_s2024_rerun_driver.log 2>/dev/null && break
  sleep 60
done
echo "s2024 re-run finished (or timeout) $(date)"

# 2) gate the remaining supervised checkpoints that exist
for ck in s42_best s137_best s2024 s2024_best; do
  f="checkpoints/icae_supervised_m320_fullft_${ck}.pt"
  [ -f "$f" ] || { echo "  [skip] $ck (no ckpt)"; continue; }
  $P scripts/eval_icae_baseline.py --arms supervised --full-ft --gate-only \
     --supervised-ckpt "$f" --out "paper_results_o2_probeE_gate_${ck}.json" --force \
     > "logs/probeE_gate_${ck}.log" 2>&1
  echo -n "  sup $ck -> "; grep 'gate:' "logs/probeE_gate_${ck}.log" | tail -1 || echo "(no gate line)"
done
echo "PROBE-E GATE TABLE COMPLETE $(date)"
