#!/usr/bin/env bash
# Run PAQ-KV on longdocurl-DEV for the three alternative readers (InternVL3.5-8B, Qwen2.5-VL-7B, Qwen3-VL-4B).
# Per reader: identity-check -> freeze -> decode -> verdict. Cell-suffixed outputs (paq_<reader>_longdocurl_*).
# Resume-safe (decode dedups by run_manifest). Sealed pin UNTOUCHED; DEV pin only. One reader failing does not block others.
# Launch: nohup setsid bash scripts/paq_longdocurl_allreaders.sh > research/paq_longdocurl_allreaders.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=/home/andbu/miniconda3/envs/ml/bin/python
export PAQ_CELL=longdocurl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
DONE=research/paq_longdocurl_allreaders.DONE
rm -f "$DONE"
echo "[allreaders] start $(date -u +%FT%TZ) cell=$PAQ_CELL"

run_reader () {
  local name="$1"; local script="scripts/paq_${name}_reader.py"
  echo "===== [$name] $(date -u +%FT%TZ) ====="
  echo "[$name] identity-check"; "$PY" "$script" --identity-check || { echo "[$name] IDENTITY FAILED -> skip decode"; return 1; }
  echo "[$name] freeze";         "$PY" "$script" --freeze         || { echo "[$name] FREEZE FAILED"; return 1; }
  echo "[$name] decode";         "$PY" "$script" --decode         || { echo "[$name] DECODE FAILED"; return 1; }
  echo "[$name] verdict";        "$PY" "$script" --verdict        || { echo "[$name] VERDICT FAILED"; return 1; }
  echo "[$name] OK $(date -u +%FT%TZ)"
}

for r in internvl qwen25vl qwen3vl4b; do
  run_reader "$r" || echo "[allreaders] $r ended with an error (continuing)"
done

{
  echo "done=$(date -u +%FT%TZ)"
  for r in internvl qwen25vl qwen3vl4b; do
    v="research/paq_${r}_longdocurl_verdict.json"
    echo "$r verdict_present=$([ -f "$v" ] && echo yes || echo no)"
  done
} > "$DONE"
echo "[allreaders] complete $(date -u +%FT%TZ)"
