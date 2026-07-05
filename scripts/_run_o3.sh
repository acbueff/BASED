#!/usr/bin/env bash
# Detached launcher for the O3 full run — disconnect-resilient (status marker + timeout watcher).
set -u
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"
MARK="logs/o3_status.json"
LOG="logs/o3_run.log"
OUT="$PWD/paper_results_o3_query_aware_snapkv.json"
mkdir -p logs
printf '{"status":"RUNNING","pid":%d,"step":"o3 full n=150 k=256,320","started":"%s"}\n' \
  "$$" "$(date -u +%FT%TZ)" > "$MARK"
flock -n "$LOCK" -c "timeout 3600 $PY scripts/eval_o3_query_aware_snapkv.py \
  --niah-trials 10 --budgets 256,320 --out '$OUT' --force" > "$LOG" 2>&1
rc=$?
st=FAILED; [ "$rc" -eq 0 ] && st=COMPLETED
printf '{"status":"%s","rc":%d,"step":"o3 full n=150 k=256,320","ended":"%s"}\n' \
  "$st" "$rc" "$(date -u +%FT%TZ)" > "$MARK"
