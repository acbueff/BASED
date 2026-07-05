#!/usr/bin/env bash
# O10(c) gist control — CORRECTED RE-RUN (2026-06-24).
# The first gist run was INVALID: run_haste's manual readout ignored set_memory_dropout, so gist-on and
# gist-off produced bit-identical predictions (no-op toggle). Fixed in eval_ruler_official.py:run_haste —
# "fact_only_remove" now injects an EMPTY gist state at readout (mirrors forward_chunk:428-437), empirically
# validated (gist-on vs gist-off predictions DIFFER on >=some trials). This re-runs ONLY the gist-control
# stages (B/C/D from _run_o10_tail.sh — IDENTICAL ratified configs, REV_2026-06-24_03/04); LV-Eval/BABILong
# paper-grade runs (already valid) are NOT re-run. Then re-analyze. Detached, flock-serialized, status-marked.
set -u
export LC_ALL=C
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
PY=/home/andbu/miniconda3/envs/ml/bin/python
LOCK="$PWD/.overnight_gpu.lock"
MARK="logs/o10_gist_rerun_status.json"
mkdir -p logs
mark() { printf '{"stage":"%s","status":"%s","ts":"%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" > "$MARK"; }
gpu() {  # $1=stage $2=logfile  $3=cmd
  mark "$1" RUNNING
  flock -w 36000 "$LOCK" -c "timeout 28800 $3" >> "logs/$2" 2>&1
  local rc=$?; mark "$1" "$([ $rc -eq 0 ] && echo DONE || echo FAIL=$rc)"; return $rc
}

# B) gist control — RULER vt + mv_niah (16K,32K), 3 seeds
gpu gist_ruler o10_gist_ruler_rerun.log "$PY scripts/eval_ruler_official.py --tasks vt,mv_niah \
  --context-lengths 16384,32768 --conditions haste,haste_gist_off --seeds 42,137,2024 \
  --max-input-tokens 0 --out $PWD/paper_results_o10_gist_ruler.json --force"

# C) gist control — LV-Eval factrecall (16k,32k), single pass (--allow-partial: control-only conditions)
gpu gist_lveval o10_gist_lveval_rerun.log "$PY scripts/eval_lveval.py --tiers 16k,32k --n-per-tier 100 --seeds 42 \
  --conditions haste,haste_gist_off --allow-partial --out $PWD/paper_results_o10_gist_lveval.json --force"

# D) gist control — BABILong qa2 (16K,32K), dual background, 3 seeds, n_per 25
gpu gist_babilong o10_gist_babilong_rerun.log "$PY scripts/eval_babilong.py --tasks qa2 --lengths 16384,32768 \
  --conditions haste,haste_gist_off --seeds 42,137,2024 --n-per 25 --max-input-tokens 0 \
  --out $PWD/paper_results_o10_gist_babilong.json --force"

# E) gist paired analysis (no GPU)
mark gist_analysis RUNNING
$PY scripts/analyze_o10_gist.py --force --out $PWD/paper_results_o10_gist_stats.json \
  $PWD/paper_results_o10_gist_ruler.json $PWD/paper_results_o10_gist_lveval.json \
  $PWD/paper_results_o10_gist_babilong.json >> logs/o10_gist_analysis_rerun.log 2>&1
mark gist_analysis "$([ $? -eq 0 ] && echo DONE || echo FAIL)"
printf '{"stage":"ALL","status":"ALL_DONE","ts":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
