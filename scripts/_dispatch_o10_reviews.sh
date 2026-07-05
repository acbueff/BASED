#!/usr/bin/env bash
# Dispatch O10 results/fix reviews in-session (researcher-requested). Sequential to avoid concurrent
# cursor-agent sessions. Logs each; writes REV_*.md (status: unprocessed) or a _pending paste file.
set -u
cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99
export LC_ALL=C
MARK=logs/o10_dispatch_status.json
mkdir -p logs
m(){ printf '{"req":"%s","status":"%s","ts":"%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" >> "$MARK"; }
for spec in "REQ_2026-06-24_05_o10-gist-toggle-fix.md:code" \
            "REQ_2026-06-24_06_o10-babilong-results.md:methods" \
            "REQ_2026-06-24_07_o10-lveval-results.md:methods"; do
  req="${spec%%:*}"; role="${spec##*:}"
  m "$req" "DISPATCHING($role)"
  timeout 900 bash scripts/review_handoff.sh "research/meta_prompts/$req" --roles "$role" \
    >> "logs/dispatch_${req%.md}.log" 2>&1
  m "$req" "rc=$?"
done
printf '{"req":"ALL","status":"DONE","ts":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
