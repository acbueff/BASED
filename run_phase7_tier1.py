"""
Phase 7 Tier 1: Token Selection Experiments

Tests three token selection strategies for the hybrid architecture:
  1. NER/regex baseline (no training)
  2. NER + surprise combined
  3. LKV-style learned selector (self-distillation training)

All use hybrid injector (m=32 soft + k=256 raw retained).
Compared against surprise baseline and oracle upper bound from session 6.

Reference scores:
  Oracle:     0.667
  Surprise:   0.117
  Soft-only:  0.017
  Truncation: 0.383
"""
import sys, os, json, gc, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"

import torch

HYBRID_BASE = {
    "ENCODER_TYPE": "mean_pool",
    "ACCUMULATOR_TYPE": "neural_memory",
    "INJECTOR_TYPE": "prepend_hybrid",
    "NUM_STATE_TOKENS": 32,
    "EXTRACTION_LAYER": "final",
    "MODEL_SIZE": "1.5B",
    "MODEL_ID_OVERRIDE": None,
    "DELTA_SELF_STUDY": 0.0,
    "RETENTION_ENABLED": True,
    "MAX_RETAINED_TOKENS": 256,
    "TOTAL_TRAIN_STEPS": 2000,
    "SEED_OFFSET": 0,
    "EPSILON_NEEDLE": 0.0,
    "ZETA_DIVERSITY": 0.0,
    "SELECTIVE_LORA_ENABLED": False,
}

EXPERIMENTS = [
    {
        "name": "NER_regex",
        "desc": "NER/regex entity detection (no training)",
        "config": {"RETENTION_STRATEGY": "ner"},
        "train_selector": False,
    },
    {
        "name": "NER_plus_surprise",
        "desc": "NER entities + surprise score combined",
        "config": {"RETENTION_STRATEGY": "ner_plus_surprise"},
        "train_selector": False,
    },
    {
        "name": "Learned_LKV",
        "desc": "LKV-style learned MLP selector (self-distillation)",
        "config": {"RETENTION_STRATEGY": "learned"},
        "train_selector": True,
    },
]


def run_experiment(exp):
    import haste_pipeline
    importlib.reload(haste_pipeline)

    for key, val in HYBRID_BASE.items():
        setattr(haste_pipeline, key, val)
    for key, val in exp["config"].items():
        setattr(haste_pipeline, key, val)

    print(f"  Training HASTE model...", flush=True)
    result = haste_pipeline.build_and_train(mode="quick")
    model = result["model"]
    tokenizer = result["tokenizer"]
    config = result["config"]
    training_metrics = result["training_metrics"]

    # Ensure tokenizer is available to retainer for NER strategies
    if hasattr(model, 'token_retainer') and model.token_retainer is not None:
        model.token_retainer._tokenizer = tokenizer

    # Train the learned selector if needed
    selector_metrics = {}
    if exp.get("train_selector") and hasattr(model, 'token_retainer'):
        retainer = model.token_retainer
        if retainer.learned_scorer is not None:
            print(f"  Training learned selector (500 steps)...", flush=True)
            from training.selector_trainer import SelectorTrainer
            from training.data_loader import create_pg19_loader

            sel_loader = create_pg19_loader(
                chunk_size=2048, num_chunks=4, batch_size=2,
                split="validation", max_docs=100,
            )
            sel_trainer = SelectorTrainer(
                haste_model=model,
                data_loader=sel_loader,
                lr=3e-4,
            )
            selector_metrics = sel_trainer.train(num_steps=500)
            print(f"  Selector KL loss: {selector_metrics.get('selector_kl_loss', 'N/A'):.4f}", flush=True)

    # Run RULER evaluation
    print(f"  Running RULER evaluation...", flush=True)
    from evaluation.ruler import run_ruler_niah
    import random
    random.seed(42)
    niah_results = run_ruler_niah(
        model, tokenizer,
        context_lengths=[4096, 8192, 16384],
        num_examples=20,
    )
    print(f"  RULER NIAH: {json.dumps({k: round(v, 4) for k, v in niah_results.items()})}", flush=True)

    # Run proxy eval for composite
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

    # Write to results.tsv
    from prepare import write_results_row
    metrics = {"mode": "quick", "composite_reward": reward, **proxy_metrics, **training_metrics}
    fingerprint = model.get_fingerprint()
    write_results_row(metrics, config, fingerprint)

    summary = {
        "name": exp["name"],
        "composite": reward,
        "niah_4k": niah_results.get("niah_4k", 0),
        "niah_8k": niah_results.get("niah_8k", 0),
        "niah_16k": niah_results.get("niah_16k", 0),
        "niah_overall": niah_results.get("niah_overall", 0),
        "ruler_avg": proxy_metrics.get("ruler_avg", 0),
        "context_recovery": proxy_metrics.get("context_recovery", 0),
        **selector_metrics,
    }

    del model, result
    gc.collect()
    torch.cuda.empty_cache()

    return summary


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("PHASE 7 TIER 1: Token Selection for Hybrid Architecture", flush=True)
    print("=" * 60, flush=True)

    all_results = []

    for i, exp in enumerate(EXPERIMENTS):
        print(f"\n{'='*60}", flush=True)
        print(f"[{i+1}/{len(EXPERIMENTS)}] {exp['name']}: {exp['desc']}", flush=True)
        print(f"{'='*60}", flush=True)

        try:
            summary = run_experiment(exp)
            all_results.append(summary)
            print(f"  RESULT: niah_overall={summary['niah_overall']:.4f} "
                  f"ruler_avg={summary['ruler_avg']:.4f} "
                  f"cr={summary['context_recovery']:.4f}", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            all_results.append({"name": exp["name"], "error": str(e)})

    # Summary
    print(f"\n{'='*60}", flush=True)
    print("PHASE 7 TIER 1 SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"{'Selector':<25} {'NIAH 4K':>8} {'NIAH 8K':>8} {'NIAH 16K':>8} {'Overall':>8} {'RULER':>8}", flush=True)
    print("-" * 73, flush=True)
    print(f"{'Oracle (ref)':<25} {'0.550':>8} {'0.650':>8} {'0.800':>8} {'0.667':>8} {'—':>8}", flush=True)
    print(f"{'Truncation (ref)':<25} {'0.500':>8} {'0.500':>8} {'0.300':>8} {'0.383':>8} {'0.383':>8}", flush=True)
    print(f"{'Surprise (ref)':<25} {'0.200':>8} {'0.100':>8} {'0.050':>8} {'0.117':>8} {'0.117':>8}", flush=True)

    for r in all_results:
        if "error" in r:
            print(f"{r['name']:<25} {'FAILED':>8}", flush=True)
        else:
            print(f"{r['name']:<25} {r['niah_4k']:>8.3f} {r['niah_8k']:>8.3f} "
                  f"{r['niah_16k']:>8.3f} {r['niah_overall']:>8.3f} {r['ruler_avg']:>8.3f}", flush=True)

    print(f"\n=== Phase 7 Tier 1 complete ===", flush=True)
