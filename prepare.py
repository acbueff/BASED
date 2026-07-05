"""
HASTE Evaluation Harness — IMMUTABLE.
Do NOT modify during experiments.

Modes:
  --mode smoke : 50-step overfit test, print loss only
  --mode quick : short training + proxy eval, print composite_reward
  --mode full  : full training + full benchmarks (Phase 5)
"""

import argparse
import os
import sys
import time
import traceback
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constants import (
    PROXY_WEIGHTS,
    FULL_WEIGHTS,
    MAX_ENCODER_PARAM_RATIO,
    RESULTS_TSV,
    BASE_MODEL_LAYERS,
)


def print_metric(name: str, value):
    """Print a metric in parseable format."""
    if isinstance(value, float):
        print(f"{name}: {value:.6f}")
    else:
        print(f"{name}: {value}")


def run_smoke(result: dict) -> dict:
    """Smoke mode: just report training metrics."""
    metrics = result["training_metrics"]
    return {
        "mode": "smoke",
        "final_loss": metrics.get("final_loss", float("inf")),
        "avg_loss": metrics.get("avg_loss", float("inf")),
        "steps_completed": metrics.get("steps_completed", 0),
        "wall_seconds": metrics.get("wall_seconds", 0),
        "peak_vram_gb": metrics.get("peak_vram_gb", 0),
        "composite_reward": 0.0,
    }


def run_quick(result: dict) -> dict:
    """Quick mode: proxy eval (synthetic recall + context recovery + throughput)."""
    from evaluation.proxy import run_proxy_eval
    from evaluation.composite import compute_proxy_reward

    model = result["model"]
    tokenizer = result["tokenizer"]
    training_metrics = result["training_metrics"]

    proxy_metrics = run_proxy_eval(
        model=model,
        tokenizer=tokenizer,
        num_niah=20,
        num_vt=20,
        num_ppl_seqs=10,
        context_lengths=[4096, 8192],
    )

    # Compute param ratio
    trainable = model.trainable_param_count()
    base_params = sum(
        p.numel() for p in model.base_model.parameters()
    )
    encoder_param_ratio = trainable / base_params if base_params > 0 else 0

    proxy_metrics["encoder_param_ratio"] = encoder_param_ratio
    proxy_metrics["trainable_params"] = trainable

    reward = compute_proxy_reward(
        metrics=proxy_metrics,
        weights=PROXY_WEIGHTS,
        max_encoder_param_ratio=MAX_ENCODER_PARAM_RATIO,
    )

    return {
        "mode": "quick",
        "composite_reward": reward,
        **proxy_metrics,
        **training_metrics,
    }


def run_full(result: dict) -> dict:
    """Full mode: complete benchmark suite (Phase 5)."""
    raise NotImplementedError(
        "Full evaluation mode is not yet implemented. Use --mode quick."
    )


def write_results_row(metrics: dict, config: dict, fingerprint: dict):
    """Append a row to results.tsv."""
    header_needed = not os.path.exists(RESULTS_TSV) or os.path.getsize(RESULTS_TSV) == 0

    columns = [
        "timestamp",
        "mode",
        "composite_reward",
        "synthetic_recall",
        "context_recovery",
        "throughput_ratio",
        "final_loss",
        "steps_completed",
        "wall_seconds",
        "peak_vram_gb",
        "trainable_params",
        "encoder_param_ratio",
        "encoder_class",
        "accumulator_class",
        "injector_class",
        "position_class",
        "encoder_type",
        "accumulator_type",
        "injector_type",
        "position_scheme",
        "num_state_tokens",
        "chunk_size",
        "extraction_layer",
        "learning_rate",
        "total_train_steps",
        "num_chunks",
        "seed_offset",
        "niah_4k",
        "niah_8k",
        "niah_16k",
        "ruler_avg",
    ]

    with open(RESULTS_TSV, "a") as f:
        if header_needed:
            f.write("\t".join(columns) + "\n")

        row = {**metrics, **config, **fingerprint}
        row["timestamp"] = datetime.now().isoformat(timespec="seconds")
        values = []
        for col in columns:
            v = row.get(col, "")
            if isinstance(v, float):
                values.append(f"{v:.6f}")
            else:
                values.append(str(v))
        f.write("\t".join(values) + "\n")


def main():
    parser = argparse.ArgumentParser(description="HASTE evaluation harness")
    parser.add_argument(
        "--mode",
        choices=["smoke", "quick", "full"],
        default="quick",
        help="Evaluation mode",
    )
    args = parser.parse_args()

    print(f"=== HASTE Evaluation Harness (mode={args.mode}) ===")
    start_time = time.time()

    try:
        import haste_pipeline

        # Build and train
        result = haste_pipeline.build_and_train(mode=args.mode)
        config = result["config"]

        # Get fingerprint
        fingerprint = result["model"].get_fingerprint()

        # Run evaluation
        if args.mode == "smoke":
            metrics = run_smoke(result)
        elif args.mode == "quick":
            metrics = run_quick(result)
        elif args.mode == "full":
            metrics = run_full(result)

    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        metrics = {"composite_reward": 0.0, "mode": args.mode, "error": str(e)}
        config = {}
        fingerprint = {}

    # Print all metrics
    print("\n=== METRICS ===")
    for key, value in sorted(metrics.items()):
        if key != "error":
            print_metric(key, value)

    # Print fingerprint
    if fingerprint:
        print("\n=== FINGERPRINT ===")
        for key, value in sorted(fingerprint.items()):
            print_metric(key, value)

    # Write results
    if config:
        write_results_row(metrics, config, fingerprint)

    elapsed = time.time() - start_time
    print(f"\ntotal_wall_seconds: {elapsed:.1f}")


if __name__ == "__main__":
    main()
