"""
Phase 6 Tier 1: Test all three interventions on Qwen2.5-1.5B.

Experiments:
  1. NATL (needle-augmented training loss), epsilon=0.3
  2. STDR (state token diversity regularisation), zeta=0.1
  3. SLL (selective layer LoRA), early_4 layers, rank=8
  4. NATL + STDR combined (if both show promise)

Each experiment trains for 2000 steps and runs full proxy eval + diagnostics.
"""
import sys, os, json, gc, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"

import torch

EXPERIMENTS = [
    {
        "name": "NATL_eps0.3_numeric",
        "desc": "Needle-augmented training loss (epsilon=0.3, numeric needles)",
        "config": {
            "EPSILON_NEEDLE": 0.3,
            "NEEDLE_TYPE": "numeric",
            "NEEDLE_CHUNK_RANGE": "early",
            "ZETA_DIVERSITY": 0.0,
            "SELECTIVE_LORA_ENABLED": False,
        },
    },
    {
        "name": "STDR_zeta0.1_cosine",
        "desc": "State token diversity regularisation (zeta=0.1, cosine, tau=0.3)",
        "config": {
            "EPSILON_NEEDLE": 0.0,
            "ZETA_DIVERSITY": 0.1,
            "DIVERSITY_TYPE": "cosine",
            "DIVERSITY_THRESHOLD": 0.3,
            "SELECTIVE_LORA_ENABLED": False,
        },
    },
    {
        "name": "SLL_early4_r8",
        "desc": "Selective layer LoRA (layers 0-3, rank=8)",
        "config": {
            "EPSILON_NEEDLE": 0.0,
            "ZETA_DIVERSITY": 0.0,
            "SELECTIVE_LORA_ENABLED": True,
            "SELECTIVE_LORA_LAYERS": "early_4",
            "SELECTIVE_LORA_RANK": 8,
            "SELECTIVE_LORA_ALPHA": 16,
        },
    },
]


def run_experiment(exp):
    """Run a single experiment and return results."""
    import haste_pipeline
    importlib.reload(haste_pipeline)

    # Set best base config
    haste_pipeline.ENCODER_TYPE = "mean_pool"
    haste_pipeline.ACCUMULATOR_TYPE = "neural_memory"
    haste_pipeline.INJECTOR_TYPE = "prepend_soft"
    haste_pipeline.NUM_STATE_TOKENS = 64
    haste_pipeline.EXTRACTION_LAYER = "final"
    haste_pipeline.MODEL_SIZE = "1.5B"
    haste_pipeline.MODEL_ID_OVERRIDE = None
    haste_pipeline.DELTA_SELF_STUDY = 0.0
    haste_pipeline.RETENTION_ENABLED = False
    haste_pipeline.TOTAL_TRAIN_STEPS = 2000
    haste_pipeline.SEED_OFFSET = 0
    haste_pipeline.STAGE2_ENABLED = False

    # Reset Phase 6 defaults
    haste_pipeline.EPSILON_NEEDLE = 0.0
    haste_pipeline.NEEDLE_TYPE = "numeric"
    haste_pipeline.NEEDLE_CHUNK_RANGE = "early"
    haste_pipeline.ZETA_DIVERSITY = 0.0
    haste_pipeline.DIVERSITY_TYPE = "cosine"
    haste_pipeline.DIVERSITY_THRESHOLD = 0.3
    haste_pipeline.SELECTIVE_LORA_ENABLED = False
    haste_pipeline.SELECTIVE_LORA_LAYERS = "early_4"
    haste_pipeline.SELECTIVE_LORA_RANK = 8
    haste_pipeline.SELECTIVE_LORA_ALPHA = 16

    # Apply experiment-specific config
    for key, val in exp["config"].items():
        setattr(haste_pipeline, key, val)

    result = haste_pipeline.build_and_train(mode="quick")
    model = result["model"]
    tokenizer = result["tokenizer"]
    config = result["config"]
    training_metrics = result["training_metrics"]

    # Run proxy eval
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

    # Run state diagnostics
    from evaluation.diagnostics import compute_effective_rank, compute_mean_pairwise_similarity
    diag_state = model.init_state(1, device="cuda")
    # Build a quick state from a few chunks to measure diversity
    from training.data_loader import create_pg19_loader
    diag_loader = create_pg19_loader(
        chunk_size=2048, num_chunks=4, batch_size=1, split="validation", max_docs=5,
    )
    diag_batch = next(iter(diag_loader))
    diag_ids = diag_batch["input_ids"].to("cuda")
    with torch.no_grad():
        for k in range(min(4, diag_ids.shape[1])):
            _, diag_state, _ = model.forward_chunk(
                diag_ids[:, k, :], diag_state, chunk_idx=k,
            )
    eff_rank = compute_effective_rank(diag_state)
    mean_sim = compute_mean_pairwise_similarity(diag_state)

    # Write to results.tsv
    from prepare import write_results_row
    metrics = {"mode": "quick", "composite_reward": reward, **proxy_metrics, **training_metrics}
    fingerprint = model.get_fingerprint()
    write_results_row(metrics, config, fingerprint)

    summary = {
        "name": exp["name"],
        "composite": reward,
        "ruler_avg": proxy_metrics.get("ruler_avg", 0),
        "context_recovery": proxy_metrics.get("context_recovery", 0),
        "final_loss": training_metrics.get("final_loss", 0),
        "eff_rank": eff_rank,
        "mean_sim": mean_sim,
        "trainable_params": trainable,
    }

    del model, result, diag_state
    gc.collect()
    torch.cuda.empty_cache()

    return summary


print("=" * 60, flush=True)
print("PHASE 6 TIER 1: Breaking the NTP-Retrieval Opposition", flush=True)
print("=" * 60, flush=True)

all_results = []

for i, exp in enumerate(EXPERIMENTS):
    print(f"\n{'='*60}", flush=True)
    print(f"[{i+1}/{len(EXPERIMENTS)}] {exp['name']}: {exp['desc']}", flush=True)
    print(f"{'='*60}", flush=True)

    try:
        summary = run_experiment(exp)
        all_results.append(summary)
        print(f"  RESULT: composite={summary['composite']:.4f} "
              f"ruler_avg={summary['ruler_avg']:.4f} "
              f"cr={summary['context_recovery']:.4f} "
              f"eff_rank={summary['eff_rank']:.1f} "
              f"mean_sim={summary['mean_sim']:.4f}", flush=True)
    except Exception as e:
        print(f"  FAILED: {e}", flush=True)
        import traceback
        traceback.print_exc()
        all_results.append({"name": exp["name"], "error": str(e)})

# Summary table
print(f"\n{'='*60}", flush=True)
print("PHASE 6 TIER 1 SUMMARY", flush=True)
print(f"{'='*60}", flush=True)
print(f"{'Experiment':<30} {'Composite':>10} {'RULER':>8} {'CR':>8} {'EffRank':>8} {'MeanSim':>8}", flush=True)
print("-" * 72, flush=True)

# Include baseline for comparison
print(f"{'Baseline (session 5 mean)':30} {'0.1870':>10} {'0.1610':>8} {'0.0870':>8} {'N/A':>8} {'N/A':>8}", flush=True)

for r in all_results:
    if "error" in r:
        print(f"{r['name']:<30} {'FAILED':>10}", flush=True)
    else:
        print(f"{r['name']:<30} {r['composite']:>10.4f} {r['ruler_avg']:>8.4f} "
              f"{r['context_recovery']:>8.4f} {r['eff_rank']:>8.1f} {r['mean_sim']:>8.4f}", flush=True)

print(f"\n=== Phase 6 Tier 1 complete ===", flush=True)
