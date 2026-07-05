"""
Phase 8 Batch Runner: Non-NTP token selection experiments.

Runs multiple selector strategies back-to-back through the standard
HASTE training + RULER eval pipeline.
"""
import sys
import os
import gc
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONUNBUFFERED"] = "1"
logging.basicConfig(level=logging.INFO, format="%(message)s")

import torch
from run_phase7_tier1 import run_experiment

EXPERIMENTS = [
    {
        "name": "leverage",
        "desc": "SVD-based statistical leverage / outlier scoring",
        "config": {"RETENTION_STRATEGY": "leverage"},
        "train_selector": False,
    },
    {
        "name": "passage_anomaly",
        "desc": "Passage-level anomaly: local coherence deviation",
        "config": {"RETENTION_STRATEGY": "passage_anomaly"},
        "train_selector": False,
    },
]


if __name__ == "__main__":
    for i, exp in enumerate(EXPERIMENTS):
        print(f"\n{'='*60}", flush=True)
        print(f"[{i+1}/{len(EXPERIMENTS)}] {exp['name']}: {exp['desc']}", flush=True)
        print(f"{'='*60}", flush=True)
        try:
            summary = run_experiment(exp)
            print(
                f"  RESULT: niah_overall={summary['niah_overall']:.4f} "
                f"ruler_avg={summary['ruler_avg']:.4f} "
                f"cr={summary['context_recovery']:.4f}",
                flush=True,
            )
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== Phase 8 batch complete ===", flush=True)
