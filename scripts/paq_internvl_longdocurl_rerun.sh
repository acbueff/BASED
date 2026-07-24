#!/usr/bin/env bash
# Follow-on: re-run InternVL on longdocurl-DEV after the all-readers driver frees the GPU, using the FIXED
# teacher-forced mask_faithful identity gate. identity -> (if PASS) freeze -> decode -> verdict. Detached.
# Launch: nohup setsid bash scripts/paq_internvl_longdocurl_rerun.sh > research/paq_internvl_longdocurl_rerun.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=/home/andbu/miniconda3/envs/ml/bin/python
export PAQ_CELL=longdocurl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
S=scripts/paq_internvl_reader.py
DRIVER_DONE=research/paq_longdocurl_allreaders.DONE
MINE=research/paq_internvl_longdocurl.DONE
rm -f "$MINE"

echo "[rerun] waiting for the all-readers driver to finish (GPU free) $(date -u +%FT%TZ)"
while true; do
  [ -f "$DRIVER_DONE" ] && { echo "[rerun] driver DONE marker present"; break; }
  pgrep -f "paq_longdocurl_allreaders.sh" >/dev/null || { echo "[rerun] driver process gone"; break; }
  sleep 60
done
# small settle + ensure no reader python still holding the GPU
sleep 20
while pgrep -f "paq_qwen25vl_reader.py --decode\|paq_qwen3vl4b_reader.py --decode\|paq_internvl_reader.py --decode" >/dev/null; do sleep 30; done

# stale FAIL identity from the pre-fix attempt is overwritten by --identity-check; frozen meta not yet written
rm -f research/paq_internvl_longdocurl_frozen_meta.json 2>/dev/null || true
echo "===== [internvl longdocurl RE-RUN] $(date -u +%FT%TZ) ====="
echo "[internvl] identity-check (teacher-forced mask_faithful)"
"$PY" "$S" --identity-check || { echo "[internvl] IDENTITY FAILED (real) -> stop"; echo "identity=FAIL $(date -u +%FT%TZ)" > "$MINE"; exit 1; }
echo "[internvl] freeze"; "$PY" "$S" --freeze   || { echo "freeze failed"; exit 1; }
echo "[internvl] decode"; "$PY" "$S" --decode   || { echo "decode failed"; exit 1; }
echo "[internvl] verdict"; "$PY" "$S" --verdict || { echo "verdict failed"; exit 1; }
echo "done=$(date -u +%FT%TZ) verdict=research/paq_internvl_longdocurl_verdict.json" > "$MINE"
echo "[rerun] complete $(date -u +%FT%TZ)"
