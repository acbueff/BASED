#!/bin/bash
# Probe-D W2 head-to-head: the ADMISSIBLE ICAE+full-FT arm (seed-137 final, cleared the _05 r2 gate) vs the
# HASTE incumbent (learned, k=256 raw + 64 soft, two_lane_lora_r4) on identical paired NIAH at matched budget
# (320 soft slots ≈ 256+64), seeds 42/137/2024, 4K/8K/16K × 5 depths. Then the three-way decision rule
# (HASTE_CLEARS / ICAE_MATCHES / INDETERMINATE, δ=0.05, paired-bootstrap + McNemar). Data + rule are split.
set -uo pipefail
export LC_ALL=C
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation at long ctx
cd /home/andbu/Documents/autoresearch/HASTE
P=/home/andbu/miniconda3/envs/ml/bin/python

echo "===== W2 paired-NIAH panel start $(date) ====="
$P scripts/eval_icae_baseline.py --arms standard --full-ft \
   --standard-ckpt checkpoints/icae_standard_m320_fullft_s137.pt \
   --seeds 42,137,2024 --niah-per 10 \
   --out paper_results_o2_probeD_w2_panel.json --force
echo "===== W2 panel done $(date); running three-way analysis ====="
$P scripts/analyze_o2_icae.py --in paper_results_o2_probeD_w2_panel.json \
   --out paper_results_o2_probeD_w2_stats.json --force
echo "===== W2 ANALYSIS COMPLETE $(date) ====="
