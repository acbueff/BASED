#!/bin/bash
# Probe-D/E W2 BOTH-ARMS head-to-head: the admissible standard (full-FT s137) AND supervised (full-FT s42)
# ICAE arms vs the HASTE incumbent (learned, 256 raw + 64 soft), identical paired NIAH at matched budget,
# seeds 42/137/2024, 4K/8K/16K. Then the three-way decision rule over BOTH admissible arms (binding =
# worst-for-HASTE arm). Completes the W2 the standard-arm-only run flagged as diagnostic.
set -uo pipefail
export LC_ALL=C
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python

echo "===== W2 both-arms panel start $(date) ====="
$P scripts/eval_icae_baseline.py --arms standard,supervised --full-ft \
   --standard-ckpt   checkpoints/icae_standard_m320_fullft_s137.pt \
   --supervised-ckpt checkpoints/icae_supervised_m320_fullft_s42.pt \
   --seeds 42,137,2024 --niah-per 10 \
   --out paper_results_o2_probeD_w2_botharms_panel.json --force
echo "===== both-arms panel done $(date); three-way analysis ====="
$P scripts/analyze_o2_icae.py --in paper_results_o2_probeD_w2_botharms_panel.json \
   --out paper_results_o2_probeD_w2_botharms_stats.json --force
echo "===== W2 BOTH-ARMS ANALYSIS COMPLETE $(date) ====="
