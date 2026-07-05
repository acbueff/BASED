#!/usr/bin/env bash
set -u; cd /home/andbu/Documents/autoresearch/HASTE-overnight-nonO2 || exit 99; export LC_ALL=C
MARK=logs/o10_rebut_status.json; mkdir -p logs; : > "$MARK"
m(){ printf '{"rebut":"%s","status":"%s","ts":"%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" >> "$MARK"; }
for r in REBUT_2026-06-24_05_o10-gist-toggle-fix__code.md \
         REBUT_2026-06-24_06_o10-babilong-results__methods.md \
         REBUT_2026-06-24_07_o10-lveval-results__methods.md; do
  m "$r" DISPATCHING
  timeout 900 bash scripts/review_handoff.sh "research/reviews/$r" >> "logs/dispatch_${r%.md}.log" 2>&1
  m "$r" "rc=$?"
done
printf '{"rebut":"ALL","status":"DONE","ts":"%s"}\n' "$(date -u +%FT%TZ)" >> "$MARK"
