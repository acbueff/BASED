#!/bin/bash
# Phase B: Re-evaluate existing cross-backbone HASTE checkpoints under unified trial protocol.
# Independent of 3-seed retraining — but still needs GPU, so run AFTER retraining completes.
#
# Checkpoints evaluated:
#   - Llama-3.2-1B:  checkpoints/llama_two_lane_lora_r4.pt
#   - Qwen2.5-7B:    checkpoints/qwen2.5-7b_two_lane_lora_r4.pt
#   - Llama-3.1-8B:  checkpoints/llama-3.1-8b_two_lane_lora_r4.pt
#
# Also re-runs the backbone-only NIAH baselines (full-context, truncation) with new trials.
#
# Usage: nohup bash scripts/run_cross_backbone_reeval.sh > logs/cross_backbone_reeval.log 2>&1 &

set -euo pipefail

PYTHON=/home/andbu/miniconda3/envs/ml/bin/python
cd /home/andbu/Documents/autoresearch/HASTE
mkdir -p logs

echo "=== Cross-backbone NIAH re-eval (unified trial protocol) ==="
echo "Started: $(date)"
echo ""

# Verify checkpoints
for CKPT in \
    checkpoints/llama_two_lane_lora_r4.pt \
    checkpoints/qwen2.5-7b_two_lane_lora_r4.pt \
    checkpoints/llama-3.1-8b_two_lane_lora_r4.pt; do
    if [ ! -f "$CKPT" ]; then
        echo "WARNING: Missing checkpoint $CKPT — will skip that model's HASTE eval"
    else
        echo "  Found: $CKPT"
    fi
done
echo ""

# 1. Cross-backbone baselines (full-context + truncation only)
echo "================================================================"
echo "[1/3] Cross-backbone baselines (full-context + truncation)"
echo "================================================================"
$PYTHON scripts/eval_cross_backbone_niah.py --n-per 10 --seed 42
echo ""

# 2. Llama-3.2-1B HASTE eval (eval-only, skip training)
echo "================================================================"
echo "[2/3] Llama-3.2-1B HASTE NIAH (eval-only)"
echo "================================================================"
$PYTHON scripts/train_and_eval_llama_haste.py --skip-selector --skip-training --niah-trials 10 --seed 42
echo ""

# 3. Qwen2.5-7B + Llama-3.1-8B HASTE eval (eval-only, skip training)
echo "================================================================"
echo "[3/3] Scale models HASTE NIAH (eval-only)"
echo "================================================================"
$PYTHON scripts/train_and_eval_scale_haste.py --skip-selector --skip-training --niah-trials 10 --seed 42 --models qwen2.5-7b,llama-3.1-8b
echo ""

echo "=== Cross-backbone re-eval complete: $(date) ==="
echo ""
echo "Generated artifacts:"
ls -la paper_results_cross_backbone*.json paper_results_llama*.json paper_results_scale*.json 2>/dev/null
