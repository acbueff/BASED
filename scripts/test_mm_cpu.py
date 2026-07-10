"""test_mm_cpu — one-command CPU validation of every BASED-MM experiment module.

Runs each module's `--selftest` in a subprocess (same interpreter) and aggregates.
Green here == the CPU contract of research/CODE_MAP_MM.md holds; it says NOTHING about
GPU-gated extractors or real-data loaders (those are dispatch-time, human-gated).

Usage:  /home/andbu/miniconda3/envs/ml/bin/python scripts/test_mm_cpu.py  (from repo root or scripts/)
Exit 0 iff every module passes. Keep polite: modules cap torch threads themselves.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

MODULES = [
    "mm_common.py",      # shared utilities
    "tallyflow.py",      # M1  (AQ-6)
    "exhaust_set.py",    # M2  (AQ-7)
    "scout_scanner.py",  # M3  (student gate; needs AQ-3/G1)
    "av_arbiter.py",     # M4  (AQ-11a)
    "prism_probe.py",    # M5  (AQ-12)
    "forge_compose.py",  # M6  (training substrate)
    "earshot_voi.py",    # M7  (AQ-11b)
    "iceberg_cache.py",  # M8 core
    "iceberg_probes.py", # M8 P2/P3/P4 (AQ-9/AQ-10)
    "mm_census.py",      # M8 P1 + shared G1 gate (AQ-8/AQ-3)
    "query_keep.py",     # D2  (gated by G1)
]


def main() -> int:
    results = []
    t0 = time.time()
    for mod in MODULES:
        path = os.path.join(HERE, mod)
        if not os.path.exists(path):
            results.append((mod, "MISSING"))
            continue
        t = time.time()
        proc = subprocess.run(
            [sys.executable, path, "--selftest"],
            cwd=HERE,
            capture_output=True,
            text=True,
        )
        ok = proc.returncode == 0
        results.append((mod, f"{'PASS' if ok else 'FAIL'} ({time.time() - t:.1f}s)"))
        if not ok:
            print(f"===== {mod} FAILED — output =====")
            print(proc.stdout[-4000:])
            print(proc.stderr[-4000:])
    print("\n===== BASED-MM CPU suite =====")
    width = max(len(m) for m, _ in results)
    for mod, status in results:
        print(f"  {mod:<{width}}  {status}")
    n_bad = sum(1 for _, s in results if not s.startswith("PASS"))
    print(f"  {'TOTAL':<{width}}  {len(results) - n_bad}/{len(results)} pass in {time.time() - t0:.1f}s")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
