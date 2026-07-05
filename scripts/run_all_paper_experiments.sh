#!/bin/bash
# Run all paper experiments sequentially
set -e

PYTHON="/home/andbu/miniconda3/envs/ml/bin/python"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================"
echo "Starting all paper experiments"
echo "$(date)"
echo "========================================"

echo ""
echo ">>> EXPERIMENT B: Layer Ablation (fastest, trains fresh selectors)"
$PYTHON -u "$SCRIPT_DIR/paper_exp_b_layer_ablation.py"

echo ""
echo ">>> EXPERIMENT E: Data Size Ablation"
$PYTHON -u "$SCRIPT_DIR/paper_exp_e_data_ablation.py"

echo ""
echo ">>> EXPERIMENT C: Multi-Key NIAH"
$PYTHON -u "$SCRIPT_DIR/paper_exp_c_multikey_niah.py"

echo ""
echo ">>> EXPERIMENT D: Perplexity & Context Recovery"
$PYTHON -u "$SCRIPT_DIR/paper_exp_d_perplexity.py"

echo ""
echo ">>> EXPERIMENT A: High-Power NIAH (longest — 6 conditions × 4 lengths)"
$PYTHON -u "$SCRIPT_DIR/paper_exp_a_highpower_niah.py"

echo ""
echo "========================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "$(date)"
echo "========================================"
