#!/bin/bash
# Probe-D gate sweep: run the held-out _05 r2 gate (--gate-only, the SOLE admission signal) on best+final per
# seed. Each writes paper_results_o2_probeD_gate_<ckpt>.json + a per-ckpt log. s137 final already done inline.
set -uo pipefail
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python
mkdir -p logs
for ck in s42 s42_best s137_best s2024 s2024_best; do
  echo "===== gate $ck start $(date) ====="
  $P scripts/eval_icae_baseline.py --arms standard --full-ft --gate-only \
     --standard-ckpt "checkpoints/icae_standard_m320_fullft_${ck}.pt" \
     --out "paper_results_o2_probeD_gate_${ck}.json" --force \
     > "logs/probeD_gate_${ck}.log" 2>&1
  echo -n "  $ck -> "; grep 'gate:' "logs/probeD_gate_${ck}.log" | tail -1 || echo "(no gate line — check log)"
done
echo "ALL PROBE-D GATES COMPLETE $(date)"
