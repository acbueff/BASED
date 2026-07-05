#!/usr/bin/env bash
# O10 BABILong sub-run — dual-background (pg19 + fineweb-edu), 1-2-hop, n_per=25.
# Two sequenced detached jobs (<=16K, then 32K), each its own artifact; disconnect-resilient.
set -u
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"
MARK="logs/babilong_o10_status.json"
mkdir -p logs
CONDS="truncation,full,haste,snapkv,bm25,sbert,llmlingua"

run() {  # $1=lengths  $2=out  $3=label
  printf '{"status":"RUNNING","step":"%s","lengths":"%s","started":"%s"}\n' \
    "$3" "$1" "$(date -u +%FT%TZ)" > "$MARK"
  flock -n "$LOCK" -c "timeout 28800 $PY scripts/eval_babilong.py \
    --tasks qa1,qa2 --lengths $1 --conditions $CONDS --seeds 42,137,2024 \
    --n-per 25 --max-input-tokens 0 --out $PWD/$2 --force" >> "logs/babilong_o10_$3.log" 2>&1
  local rc=$?
  printf '{"status":"%s","step":"%s","rc":%d,"out":"%s","ended":"%s"}\n' \
    "$([ $rc -eq 0 ] && echo DONE || echo FAIL)" "$3" "$rc" "$2" "$(date -u +%FT%TZ)" > "$MARK"
  return $rc
}

run "4096,16384" paper_results_babilong_o10_le16k.json le16k
run "32768"       paper_results_babilong_o10_32k.json  c32k
printf '{"status":"ALL_DONE","ended":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
