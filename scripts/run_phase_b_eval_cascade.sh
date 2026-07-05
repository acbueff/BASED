#!/bin/bash
# Phase B eval cascade: regenerate ALL Qwen-1.5B artifacts under unified trial protocol.
# Run AFTER run_3seed_retrain.sh completes.
#
# Usage: nohup bash scripts/run_phase_b_eval_cascade.sh > logs/phase_b_eval_cascade.log 2>&1 &

set -euo pipefail

PYTHON=/home/andbu/miniconda3/envs/ml/bin/python
cd /home/andbu/Documents/autoresearch/HASTE
mkdir -p logs

echo "=== Phase B: Full Qwen-1.5B eval cascade ==="
echo "Started: $(date)"
echo ""

# Verify all 3 seeds' checkpoints exist
for SEED in 42 137 2024; do
    TAG=""
    if [ "$SEED" -ne 42 ]; then TAG="_s${SEED}"; fi
    CLEAN="checkpoints/two_lane_clean_dropout${TAG}.pt"
    LORA="checkpoints/two_lane_lora_r4${TAG}.pt"
    if [ ! -f "$CLEAN" ] || [ ! -f "$LORA" ]; then
        echo "ERROR: Missing checkpoint for seed $SEED: $CLEAN or $LORA"
        exit 1
    fi
    echo "  Seed $SEED checkpoints OK: $CLEAN, $LORA"
done
echo ""

# ── 1. Paired clean-vs-LoRA (all 3 seeds) ──
for SEED in 42 137 2024; do
    echo "================================================================"
    echo "[1/10] Paired clean-vs-LoRA evaluation — seed $SEED (n=150)"
    echo "================================================================"
    $PYTHON scripts/eval_paired_clean_vs_lora.py --niah-trials 10 --ppl-seqs 50 --seed $SEED
    echo ""
done

# ── 2. Selector swap ablation ──
echo "================================================================"
echo "[2/10] Selector swap ablation"
echo "================================================================"
$PYTHON scripts/eval_selector_swap.py --niah-trials 5 --ppl-seqs 50
echo ""

# ── 3. Selector generalization (5 templates) ──
echo "================================================================"
echo "[3/10] Selector generalization"
echo "================================================================"
$PYTHON scripts/eval_selector_generalization.py --n-per 10
echo ""

# ── 4. KV baselines — all 5 budgets in ONE pass ──
echo "================================================================"
echo "[4/10] KV baselines (budgets 256,320,512,1024,2048)"
echo "================================================================"
$PYTHON scripts/eval_kv_baselines.py --budgets 256,320,512,1024,2048 --niah-trials 10 --ppl-seqs 50
echo ""

# ── 5. Retrieval baselines (BM25, SBERT) ──
echo "================================================================"
echo "[5/10] Retrieval baselines"
echo "================================================================"
$PYTHON scripts/eval_retrieval_baselines_niah.py --n-per 10
echo ""

# ── 6. LLMLingua baselines ──
echo "================================================================"
echo "[6/10] LLMLingua baselines"
echo "================================================================"
$PYTHON scripts/eval_llmlingua_baselines.py --niah-n-per 10
echo ""

# ── 7. Eager backend check ──
echo "================================================================"
echo "[7/10] HASTE eager backend"
echo "================================================================"
$PYTHON scripts/eval_haste_eager.py --niah-trials 10 --ppl-seqs 50
echo ""

# ── 8. LongBench pilot + expanded ──
echo "================================================================"
echo "[8/10] LongBench pilot + expanded"
echo "================================================================"
$PYTHON scripts/eval_longbench_pilot.py 2>&1 || echo "  (LongBench pilot failed — check log)"
$PYTHON scripts/eval_longbench_expanded.py 2>&1 || echo "  (LongBench expanded failed — check log)"
echo ""

# ── 9. RULER subset ──
echo "================================================================"
echo "[9/10] RULER official subset"
echo "================================================================"
$PYTHON scripts/eval_ruler_official.py 2>&1 || echo "  (RULER failed — check log)"
echo ""

# ── 10. HELMET pilot ──
echo "================================================================"
echo "[10/10] HELMET pilot"
echo "================================================================"
$PYTHON scripts/eval_helmet_pilot.py 2>&1 || echo "  (HELMET failed — check log)"
echo ""

# ── 11. Aggregate 3-seed results ──
echo "================================================================"
echo "[11/11] Aggregate 3-seed paired results"
echo "================================================================"
$PYTHON scripts/aggregate_3seed_results.py
echo ""

echo "=== Eval cascade complete: $(date) ==="
echo ""

echo "Generated artifacts:"
ls -la paper_results_*.json 2>/dev/null
