#!/usr/bin/env bash
set -u; export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"; MARK="logs/babilong_32k_rerun_status.json"; mkdir -p logs
printf '{"status":"WAITING_LOCK","ts":"%s"}\n' "$(date -u +%FT%TZ)" > "$MARK"
# BLOCKING flock (-w 10h): queue behind current GPU jobs, never preempt/fail-fast.
flock -w 36000 "$LOCK" -c "printf '{\"status\":\"RUNNING\",\"ts\":\"%s\"}\n' \"\$(date -u +%FT%TZ)\" > $MARK; \
  timeout 28800 $PY scripts/eval_babilong.py --tasks qa1,qa2 --lengths 32768 \
  --conditions truncation,full,haste,snapkv,bm25,sbert,llmlingua --seeds 42,137,2024 \
  --n-per 25 --max-input-tokens 0 --out $PWD/paper_results_babilong_o10_32k.json --force" \
  >> logs/babilong_o10_c32k.log 2>&1
rc=$?; printf '{"status":"%s","rc":%d,"ts":"%s"}\n' "$([ $rc -eq 0 ]&&echo DONE||echo FAIL)" "$rc" "$(date -u +%FT%TZ)" > "$MARK"
