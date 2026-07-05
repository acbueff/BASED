#!/bin/bash
# Probe-D lenient freeze-kill watcher (DEC13 addendum / Probe-D charter).
#
# Terminate a full-FT ICAE training run ONLY if the in-training diag recon_real stays at/below the floor
# (<= 0.50) PAST step 10,000 — well past the stochastic escape window observed in Probes A/cidrop — so a
# healthy/escaping run always runs to its 20k budget and produces a clean held-out gate eval. The watcher
# fails SAFE: any parse miss (no diag lines yet, malformed line, missing log) NEVER kills, and it only ever
# signals the ONE pid it was given (never a pattern) so it cannot touch a process it did not start.
#
# The in-training 6-seg diag is DEBUG-ONLY (DEC13(a)); the `_05 r2` held-out gate JSON is the sole admission
# signal. This watcher is a compute-saver, not an evaluator.
#
# Train must run with `--grad-diag --diag-every <=500` so the log carries `[diag] step <N> recon_real=<x>`.
#
# Usage: scripts/watch_icae_freeze.sh <logfile> <train_pid> [poll_secs=60] [floor=0.50] [min_step=10000]
set -uo pipefail
export LC_ALL=C                       # host locale sv_SE → comma decimals silently break awk numeric compares

LOG="${1:?usage: watch_icae_freeze.sh <logfile> <train_pid> [poll_secs] [floor] [min_step]}"
PID="${2:?need the train PID (never kill a process you did not start)}"
POLL="${3:-60}"
FLOOR="${4:-0.50}"
MIN_STEP="${5:-10000}"

echo "[watch] log=$LOG pid=$PID poll=${POLL}s floor=$FLOOR min_step=$MIN_STEP (fail-safe: parse miss never kills)"
while kill -0 "$PID" 2>/dev/null; do
  sleep "$POLL"
  [ -f "$LOG" ] || continue
  # Parse every diag line '[diag] step <N> recon_real=<x>'; track the max step and the BEST (max) recon_real
  # seen across the whole run. Global-best means a run that EVER escaped the floor is never killed (lenient).
  read -r MAXSTEP BEST < <(awk '
      /\[diag\] step [0-9]+ recon_real=/ {
        step=""; r="";
        for (i=1;i<=NF;i++) {
          if ($i=="step") step=$(i+1)+0
          if ($i ~ /^recon_real=/) { v=$i; sub(/recon_real=/,"",v); r=v+0 }
        }
        if (step!="" && r!="") {
          if (step>maxstep) maxstep=step
          if (nb==0 || r>best) { best=r }
          nb=1
        }
      }
      END { if (nb==0) print "NA NA"; else printf "%d %.4f\n", maxstep, best }
    ' "$LOG" 2>/dev/null) || continue
  [ "${MAXSTEP:-NA}" = "NA" ] && continue                       # fail-safe: nothing parsable yet
  if awk -v s="$MAXSTEP" -v b="$BEST" -v ms="$MIN_STEP" -v f="$FLOOR" \
         'BEGIN{ exit !(s>=ms && b<=f) }'; then
    echo "[watch] FREEZE: maxstep=$MAXSTEP best_recon_real=$BEST <= $FLOOR past step $MIN_STEP — killing $PID"
    kill "$PID" 2>/dev/null; sleep 5; kill -9 "$PID" 2>/dev/null
    exit 0
  fi
  echo "[watch] ok: maxstep=$MAXSTEP best_recon_real=$BEST (alive; not past step $MIN_STEP or above floor)"
done
echo "[watch] train pid $PID exited on its own; watcher done."
