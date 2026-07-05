"""
Phase 8 T4: Probe-Augmented Selector Training (REINFORCE).

1. Train HASTE model normally (2K steps, NTP on PG19)
2. Train the selector MLP with REINFORCE + synthetic needle probes (500 steps)
3. Evaluate on RULER NIAH

The selector sees needle probes during training but runs query-agnostically
at inference. This is the only approach that directly optimizes for retrieval.
"""
import sys
import os
import gc
import json
import logging
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"
logging.basicConfig(level=logging.INFO, format="%(message)s")

import torch
import random

from run_phase7_tier1 import HYBRID_BASE


def run_probe_experiment():
    import haste_pipeline
    importlib.reload(haste_pipeline)

    # Set hybrid base config with learned selector
    for key, val in HYBRID_BASE.items():
        setattr(haste_pipeline, key, val)
    setattr(haste_pipeline, "RETENTION_STRATEGY", "learned")

    # Step 1: Train HASTE model
    print("  Step 1: Training HASTE model (2K steps)...", flush=True)
    result = haste_pipeline.build_and_train(mode="quick")
    model = result["model"]
    tokenizer = result["tokenizer"]
    config = result["config"]

    if hasattr(model, 'token_retainer') and model.token_retainer is not None:
        model.token_retainer._tokenizer = tokenizer

    # Step 2: Train selector with REINFORCE + probes
    print("  Step 2: Training probe-augmented selector (500 steps)...", flush=True)
    from training.probe_selector_trainer import ProbeSelectorTrainer
    from training.data_loader import create_pg19_loader

    sel_loader = create_pg19_loader(
        chunk_size=2048, num_chunks=4, batch_size=2,
        split="validation", max_docs=100,
    )
    probe_trainer = ProbeSelectorTrainer(
        haste_model=model,
        data_loader=sel_loader,
        tokenizer=tokenizer,
        lr=1e-4,
        needle_prob=0.8,
    )
    probe_metrics = probe_trainer.train(num_steps=500)
    print(f"  Probe training: avg_reward={probe_metrics['probe_avg_reward']:.4f}", flush=True)

    # Step 3: RULER evaluation
    print("  Step 3: Running RULER evaluation...", flush=True)
    from evaluation.ruler import run_ruler_niah
    random.seed(42)
    niah_results = run_ruler_niah(
        model, tokenizer,
        context_lengths=[4096, 8192, 16384],
        num_examples=20,
    )
    print(f"  RULER NIAH: {json.dumps({k: round(v, 4) for k, v in niah_results.items()})}", flush=True)

    # Step 4: Proxy eval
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

    summary = {
        "name": "probe_reinforce",
        "composite": reward,
        "niah_4k": niah_results.get("niah_4k", 0),
        "niah_8k": niah_results.get("niah_8k", 0),
        "niah_16k": niah_results.get("niah_16k", 0),
        "niah_overall": niah_results.get("niah_overall", 0),
        "ruler_avg": proxy_metrics.get("ruler_avg", 0),
        "context_recovery": proxy_metrics.get("context_recovery", 0),
        **probe_metrics,
    }

    print(f"\nRESULT: niah_overall={summary['niah_overall']:.4f} "
          f"ruler_avg={summary['ruler_avg']:.4f} "
          f"cr={summary['context_recovery']:.4f} "
          f"probe_reward={probe_metrics['probe_avg_reward']:.4f}", flush=True)

    del model, result
    gc.collect()
    torch.cuda.empty_cache()

    return summary


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("PHASE 8 T4: Probe-Augmented Selector (REINFORCE)", flush=True)
    print("=" * 60, flush=True)

    try:
        summary = run_probe_experiment()
        print(f"\n{'='*60}", flush=True)
        print(f"FINAL: niah={summary['niah_overall']:.4f} "
              f"(vs ceiling 0.117, oracle 0.667)", flush=True)
    except Exception as e:
        print(f"FAILED: {e}", flush=True)
        import traceback
        traceback.print_exc()

    print("\n=== Probe experiment complete ===", flush=True)
