#!/usr/bin/env bash
# O10 RULER-32K sub-run — two sequenced detached jobs (lower tiers, then 32K),
# each writing its own artifact so partial progress survives. Disconnect-resilient.
set -u
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"
MARK="logs/ruler_o10_status.json"
mkdir -p logs
CONDS="truncation,full,haste,snapkv,bm25,sbert,llmlingua"

run() {  # $1=ctxs  $2=out  $3=label
  printf '{"status":"RUNNING","step":"%s","ctx":"%s","started":"%s"}\n' \
    "$3" "$1" "$(date -u +%FT%TZ)" > "$MARK"
  flock -n "$LOCK" -c "timeout 21600 $PY scripts/eval_ruler_official.py \
    --tasks s_niah,mk_niah,mv_niah,vt --context-lengths $1 --conditions $CONDS \
    --seeds 42,137,2024 --max-examples 20 --max-input-tokens 0 \
    --out $PWD/$2 --force" >> "logs/ruler_o10_$3.log" 2>&1
  local rc=$?
  printf '{"status":"%s","step":"%s","rc":%d,"out":"%s","ended":"%s"}\n' \
    "$([ $rc -eq 0 ] && echo DONE || echo FAIL)" "$3" "$rc" "$2" "$(date -u +%FT%TZ)" > "$MARK"
  return $rc
}

# Job 1: lower tiers (fast; 3-seed upgrade of F10's single-seed curve)
run "4096,8192,16384" paper_results_ruler32k_o10_lower.json lower
# Job 2: the new 32K tier (slower; the O4/DEC12 headline addition)
run "32768" paper_results_ruler32k_o10_32k.json c32k
printf '{"status":"ALL_DONE","ended":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
