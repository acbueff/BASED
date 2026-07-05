#!/usr/bin/env bash
# O10 tail: after BABILong frees the GPU lock, run LV-Eval (paper-grade) then the gist-on/off control
# (RULER vt+mv, LV-Eval factrecall, BABILong qa2), then the paired gist analysis. Each GPU stage waits on
# the flock (blocking, -w 10h) so it queues behind BABILong; status-marked + per-stage logs.
set -u
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"
MARK="logs/o10_tail_status.json"
mkdir -p logs
mark() { printf '{"stage":"%s","status":"%s","ts":"%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" > "$MARK"; }
gpu() {  # $1=stage $2=logfile  $3=cmd
  mark "$1" RUNNING
  flock -w 36000 "$LOCK" -c "timeout 28800 $3" >> "logs/$2" 2>&1
  local rc=$?; mark "$1" "$([ $rc -eq 0 ] && echo DONE || echo FAIL=$rc)"; return $rc
}

# A) LV-Eval paper-grade (single fixed pass; full mandatory condition set; shortcut control included)
gpu lveval o10_lveval.log "$PY scripts/eval_lveval.py --tiers 16k,32k --n-per-tier 100 --seeds 42 \
  --conditions no_context,truncation,full,haste,snapkv,bm25,sbert,llmlingua --max-input-tokens 0 \
  --out $PWD/paper_results_lveval_o10.json --force"

# B) gist control — RULER vt + mv_niah (16K,32K), 3 seeds
gpu gist_ruler o10_gist_ruler.log "$PY scripts/eval_ruler_official.py --tasks vt,mv_niah \
  --context-lengths 16384,32768 --conditions haste,haste_gist_off --seeds 42,137,2024 \
  --max-input-tokens 0 --out $PWD/paper_results_o10_gist_ruler.json --force"

# C) gist control — LV-Eval factrecall (16k,32k), single pass (--allow-partial: control-only conditions)
gpu gist_lveval o10_gist_lveval.log "$PY scripts/eval_lveval.py --tiers 16k,32k --n-per-tier 100 --seeds 42 \
  --conditions haste,haste_gist_off --allow-partial --out $PWD/paper_results_o10_gist_lveval.json --force"

# D) gist control — BABILong qa2 (16K,32K), dual background, 3 seeds, n_per 25
gpu gist_babilong o10_gist_babilong.log "$PY scripts/eval_babilong.py --tasks qa2 --lengths 16384,32768 \
  --conditions haste,haste_gist_off --seeds 42,137,2024 --n-per 25 --max-input-tokens 0 \
  --out $PWD/paper_results_o10_gist_babilong.json --force"

# E) gist paired analysis (no GPU)
mark gist_analysis RUNNING
$PY scripts/analyze_o10_gist.py --force --out $PWD/paper_results_o10_gist_stats.json \
  $PWD/paper_results_o10_gist_ruler.json $PWD/paper_results_o10_gist_lveval.json \
  $PWD/paper_results_o10_gist_babilong.json >> logs/o10_gist_analysis.log 2>&1
mark gist_analysis "$([ $? -eq 0 ] && echo DONE || echo FAIL)"
printf '{"stage":"ALL","status":"ALL_DONE","ts":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
