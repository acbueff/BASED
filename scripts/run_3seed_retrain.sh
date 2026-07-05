#!/bin/bash
# Phase B: 3-seed retraining of Qwen-1.5B clean two-lane + LoRA r4
# on PG19 split="train", 2000 steps each (matching cross-backbone protocol).
#
# Usage: nohup bash scripts/run_3seed_retrain.sh > logs/3seed_retrain.log 2>&1 &

set -euo pipefail

PYTHON=/home/andbu/miniconda3/envs/ml/bin/python
SEEDS=(42 137 2024)
STEPS=2000
RANK=4

cd /home/andbu/Documents/autoresearch/HASTE
mkdir -p logs checkpoints

echo "=== Phase B: 3-seed retraining ==="
echo "Seeds: ${SEEDS[*]}"
echo "Steps: $STEPS per phase (clean + LoRA)"
echo "Started: $(date)"
echo ""

for SEED in "${SEEDS[@]}"; do
    echo "================================================================"
    echo "SEED $SEED — Clean two-lane training ($STEPS steps)"
    echo "================================================================"
    $PYTHON scripts/run_clean_dropout_train.py --steps $STEPS --seed $SEED
    echo ""

    echo "================================================================"
    echo "SEED $SEED — LoRA r$RANK adaptation ($STEPS steps)"
    echo "================================================================"
    $PYTHON scripts/run_lora_adaptation.py --steps $STEPS --rank $RANK --seed $SEED
    echo ""

    echo "SEED $SEED complete: $(date)"
    echo ""
done

echo "=== All 3 seeds complete: $(date) ==="
echo ""

# List generated checkpoints
echo "Generated checkpoints:"
ls -la checkpoints/two_lane_clean_dropout*.pt checkpoints/two_lane_lora_r${RANK}*.pt 2>/dev/null
echo ""

echo "Generated training summaries:"
ls -la paper_results_clean_dropout_train*.json paper_results_lora_r${RANK}_train*.json 2>/dev/null
