"""
Session 6 experiments:
1. Rigorous HELMET evaluation (3 seeds, n=100 test examples)
2. Longer training (5K steps) to check if convergence changes results
"""
import sys, os, json, gc, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"

import torch

# ============================================================
# Experiment 1: Rigorous HELMET (3 seeds)
# ============================================================
print("=" * 60, flush=True)
print("EXPERIMENT 1: Rigorous HELMET evaluation (3 seeds)", flush=True)
print("=" * 60, flush=True)

import haste_pipeline
# Ensure best config
haste_pipeline.ENCODER_TYPE = "mean_pool"
haste_pipeline.ACCUMULATOR_TYPE = "neural_memory"
haste_pipeline.INJECTOR_TYPE = "prepend_soft"
haste_pipeline.NUM_STATE_TOKENS = 64
haste_pipeline.EXTRACTION_LAYER = "final"
haste_pipeline.MODEL_SIZE = "1.5B"
haste_pipeline.DELTA_SELF_STUDY = 0.0
haste_pipeline.RETENTION_ENABLED = False
haste_pipeline.TOTAL_TRAIN_STEPS = 2000
haste_pipeline.SEED_OFFSET = 0

all_helmet_results = []

for seed in range(3):
    print(f"\n--- HELMET seed {seed} ---", flush=True)
    haste_pipeline.SEED_OFFSET = seed
    importlib.reload(haste_pipeline)
    haste_pipeline.SEED_OFFSET = seed

    result = haste_pipeline.build_and_train(mode="quick")
    model = result["model"]
    tokenizer = result["tokenizer"]

    from evaluation.helmet import run_helmet_icl, run_helmet_topic_disc

    print("  Running ICL evaluation...", flush=True)
    icl_results = run_helmet_icl(
        model, tokenizer,
        n_shots_list=[4, 16, 64],
        num_test=100,
        seed=42 + seed,
    )
    print(f"  ICL results: {json.dumps({k: round(v, 4) for k, v in icl_results.items()})}", flush=True)

    print("  Running topic discrimination...", flush=True)
    topic_results = run_helmet_topic_disc(
        model, tokenizer,
        num_pairs=30,
    )
    print(f"  Topic results: {json.dumps({k: round(v, 4) for k, v in topic_results.items()})}", flush=True)

    combined = {**icl_results, **topic_results, "seed": seed}
    all_helmet_results.append(combined)

    del model, result
    gc.collect()
    torch.cuda.empty_cache()

# Aggregate
print("\n" + "=" * 60, flush=True)
print("HELMET AGGREGATE (3 seeds)", flush=True)
print("=" * 60, flush=True)

keys_to_avg = [k for k in all_helmet_results[0] if k != "seed"]
for key in sorted(keys_to_avg):
    vals = [r[key] for r in all_helmet_results]
    mean = sum(vals) / len(vals)
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    print(f"  {key}: {mean:.4f} +/- {std:.4f}  (seeds: {[round(v, 4) for v in vals]})", flush=True)

# ============================================================
# Experiment 2: Longer training (5K steps)
# ============================================================
print("\n" + "=" * 60, flush=True)
print("EXPERIMENT 2: 5K-step training", flush=True)
print("=" * 60, flush=True)

importlib.reload(haste_pipeline)
haste_pipeline.ENCODER_TYPE = "mean_pool"
haste_pipeline.ACCUMULATOR_TYPE = "neural_memory"
haste_pipeline.INJECTOR_TYPE = "prepend_soft"
haste_pipeline.NUM_STATE_TOKENS = 64
haste_pipeline.EXTRACTION_LAYER = "final"
haste_pipeline.MODEL_SIZE = "1.5B"
haste_pipeline.DELTA_SELF_STUDY = 0.0
haste_pipeline.RETENTION_ENABLED = False
haste_pipeline.TOTAL_TRAIN_STEPS = 5000
haste_pipeline.SEED_OFFSET = 0

result = haste_pipeline.build_and_train(mode="quick")
model = result["model"]
tokenizer = result["tokenizer"]
config = result["config"]
training_metrics = result["training_metrics"]

print(f"  5K training loss: {training_metrics.get('final_loss', 'N/A')}", flush=True)
print(f"  Wall time: {training_metrics.get('wall_seconds', 0):.0f}s", flush=True)

# Run standard proxy eval
from evaluation.proxy import run_proxy_eval
from evaluation.composite import compute_proxy_reward
from constants import PROXY_WEIGHTS, MAX_ENCODER_PARAM_RATIO

proxy_metrics = run_proxy_eval(
    model=model, tokenizer=tokenizer,
    num_niah=20, num_vt=20, num_ppl_seqs=10,
    context_lengths=[4096, 8192],
)
trainable = model.trainable_param_count()
base_params = sum(p.numel() for p in model.base_model.parameters())
proxy_metrics["encoder_param_ratio"] = trainable / base_params
proxy_metrics["trainable_params"] = trainable

reward = compute_proxy_reward(
    metrics=proxy_metrics, weights=PROXY_WEIGHTS,
    max_encoder_param_ratio=MAX_ENCODER_PARAM_RATIO,
)
print(f"  5K composite={reward:.4f} ruler_avg={proxy_metrics.get('ruler_avg', 0):.4f} cr={proxy_metrics.get('context_recovery', 0):.4f}", flush=True)

# Also run HELMET on 5K model
print("  Running HELMET on 5K model...", flush=True)
from evaluation.helmet import run_helmet_icl, run_helmet_topic_disc
icl_5k = run_helmet_icl(model, tokenizer, n_shots_list=[4, 16, 64], num_test=100, seed=42)
topic_5k = run_helmet_topic_disc(model, tokenizer, num_pairs=30)
print(f"  5K ICL: {json.dumps({k: round(v, 4) for k, v in icl_5k.items()})}", flush=True)
print(f"  5K Topic: {json.dumps({k: round(v, 4) for k, v in topic_5k.items()})}", flush=True)

# Write to results.tsv
from prepare import write_results_row
metrics = {"mode": "quick", "composite_reward": reward, **proxy_metrics, **training_metrics}
fingerprint = model.get_fingerprint()
write_results_row(metrics, config, fingerprint)

print("\n=== Session 6 experiments complete ===", flush=True)
