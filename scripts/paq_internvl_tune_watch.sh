#!/usr/bin/env bash
# Detached watcher: refreshes the human-readable SUMMARY periodically and produces the FINAL documentation when the
# experiment finishes (DONE marker) or its process dies. Runs on fenhabbanis independent of any Claude session.
# Launch: nohup setsid bash scripts/paq_internvl_tune_watch.sh > research/paq_internvl_tune_watch.log 2>&1 &
set -u
cd "$(dirname "$0")/.."   # -> BASED/
PY=/home/andbu/miniconda3/envs/ml/bin/python
DONE=research/paq_internvl_tune.DONE
PIDF=research/paq_internvl_tune_runall.pid
WATCH_DONE=research/paq_internvl_tune_watch.DONE
RUNPID="$(cat "$PIDF" 2>/dev/null || echo 0)"

alive() { [ "${1:-0}" -gt 0 ] && kill -0 "$1" 2>/dev/null; }

echo "[watch] start $(date -u +%FT%TZ) run-all pid=$RUNPID"
while true; do
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" scripts/paq_internvl_tune_report.py >> research/paq_internvl_tune_watch.log 2>&1 || true
  if [ -f "$DONE" ]; then echo "[watch] DONE marker present -> final report"; break; fi
  if ! alive "$RUNPID"; then echo "[watch] run-all pid $RUNPID no longer alive -> final report (may be partial)"; break; fi
  sleep 300
done
# final authoritative report
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" scripts/paq_internvl_tune_report.py >> research/paq_internvl_tune_watch.log 2>&1 || true
{
  echo "watcher_complete=$(date -u +%FT%TZ)"
  echo "done_marker_present=$([ -f "$DONE" ] && echo yes || echo no)"
  echo "verdict_present=$([ -f research/paq_internvl_tune_verdict.json ] && echo yes || echo no)"
  echo "summary=research/paq_internvl_tune_SUMMARY.md"
} > "$WATCH_DONE"
echo "[watch] complete $(date -u +%FT%TZ)"
