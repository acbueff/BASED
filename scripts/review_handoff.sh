#!/usr/bin/env bash
# review_handoff.sh — file-based reviewer handoff for the HASTE loop.
#
# Composes a self-contained reviewer prompt (persona + output contract + the filled review request +
# inlined required-reading files) and dispatches it to the right headless CLI per role, writing each
# reviewer's output to research/reviews/REV_<key>__<role>.md with canonical front-matter.
#
# The trigger is MANUAL by design (see ../AGENTS.md): a human runs this. No auto-closing loop.
#
# Usage:
#   scripts/review_handoff.sh <REQ_…|REBUT_…> [--roles methods,code] [--model code=claude] [--dry-run]
#
#   <input>            REQ_<key>.md  -> first-round review (one REV_ per role)
#                      REBUT_<key>__<role>.md -> RE-REVIEW: re-dispatches to the SAME reviewer with the
#                                       original request + prior REV_ + this rebuttal; writes REV_…__r<N+1>.md
#   --roles  R1,R2     override the roles listed in the request front-matter (review mode only)
#   --model  role=M    override the model for a role (M ∈ {gpt-5.5, claude}); repeatable
#   --dry-run          print the exact command + composed prompt for each role; execute nothing
#
# ─────────────────────────────────────────────────────────────────────────────────────────────────
#  CLI flags + model ids VERIFIED 2026-06-21 against claude 2.1.114 and cursor-agent 2026.06.19
#  (logged in as acbueff@gmail.com; GPT-5.5 id = "gpt-5.5-high" per `cursor-agent models`). claude uses
#  your existing Claude Code credentials. If cursor-agent's session later expires the script detects
#  "Not logged in" and falls back to manual paste (re-auth with `cursor-agent login`). Sanity-check new
#  requests with --dry-run.
# ─────────────────────────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ============================== CONFIG ==============================
# Binaries (absolute paths; override via env, e.g. CLAUDE_CMD=/other/claude scripts/review_handoff.sh ...).
CURSOR_CMD="${CURSOR_CMD:-/home/andbu/.local/bin/cursor-agent}"
CLAUDE_CMD="${CLAUDE_CMD:-/home/andbu/.local/bin/claude}"

# Flag ARRAYS (not strings — so the empty `--tools ""` token survives). Prompt delivery differs per CLI:
#   claude     — prompt on STDIN (its --tools flag is variadic and would otherwise swallow an argv prompt)
#   cursor-agent — prompt as a positional arg
CLAUDE_FLAGS=(-p --tools "")                                # headless print; all tools disabled (reviewer is self-contained)
CURSOR_FLAGS=(-p --mode ask --trust --output-format text)  # headless, read-only Q&A — cannot edit files or run shell

# Model id per role. The value IS the id passed to the CLI (so front-matter provenance is exact) and it
# selects the CLI: Claude family (claude/claude-*/opus/sonnet/haiku/fable) -> claude; everything else -> cursor-agent.
# Cursor model ids confirmed via `cursor-agent models` (2026-06-21): GPT-5.5 is "gpt-5.5-high" (1M High).
MODEL_methods="gpt-5.5-high"                  # methods → GPT-5.5 1M High, the independent reject-blocker voice
MODEL_code="gpt-5.5-high"                     # code default → GPT-5.5 (cross-family); override via --model code=claude
MODEL_framing="claude"                        # framing → Claude (uses your configured default Claude model)
# ====================================================================

# Resolve repo root (HASTE/) regardless of where the script is invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REVIEWS_DIR="$ROOT/research/reviews"
PERSONA_DIR="$REVIEWS_DIR/personas"
CONTRACT="$REVIEWS_DIR/OUTPUT_CONTRACT.md"
PENDING_DIR="$REVIEWS_DIR/_pending"

die() { echo "ERROR: $*" >&2; exit 1; }

# ---- arg parsing -------------------------------------------------------------------------------
REQUEST=""
ROLES_OVERRIDE=""
DRY_RUN=0
SEQUENTIAL=0      # default: review-mode lanes dispatch CONCURRENTLY (human-approved 2026-06-29, ~3x faster)
declare -A MODEL_OVERRIDE=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --roles)   ROLES_OVERRIDE="${2:?--roles needs a value}"; shift 2 ;;
    --model)   kv="${2:?--model needs role=model}"; MODEL_OVERRIDE["${kv%%=*}"]="${kv#*=}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --sequential) SEQUENTIAL=1; shift ;;   # opt-out of concurrent dispatch (ordered, one lane at a time)
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*)        die "unknown flag: $1" ;;
    *)         [[ -z "$REQUEST" ]] && REQUEST="$1" || die "unexpected arg: $1"; shift ;;
  esac
done

[[ -n "$REQUEST" ]] || die "no input file given. Usage: $0 <REQ_…|REBUT_…> [--roles ...] [--dry-run]"
[[ -f "$REQUEST" ]] || die "input file not found: $REQUEST"
[[ -f "$CONTRACT" ]] || die "output contract missing: $CONTRACT"

# ---- mode: a REQ_ input is a first-round review; a REBUT_ input is an engineer rebuttal that
#      triggers a re-review by the SAME reviewer (persona/model fixed by the prior round). ---------
INPUT="$REQUEST"
case "$(basename "$INPUT")" in
  REBUT_*) MODE="rebut" ;;
  *)       MODE="review" ;;   # REQ_ (or any other) -> first-round review (back-compat)
esac

# ---- front-matter parsing (between the first two '---' lines) ----------------------------------
fm() {  # fm KEY [FILE]  -> value (everything after 'KEY:'), inline-comment + whitespace trimmed
  awk -v k="$1" '
    NR==1 && $0=="---" {infm=1; next}
    infm && $0=="---"  {exit}
    infm && $0 ~ "^"k":" { sub("^"k":[[:space:]]*",""); print; exit }
  ' "${2:-$REQUEST}" | sed 's/[[:space:]]*#.*//; s/[[:space:]]*$//'
}
list_field() {  # parse a YAML flow list "[a, b, c]" (strip inline # comments) -> space-separated
  fm "$1" "${2:-$REQUEST}" | sed 's/#.*//; s/[][]//g; s/,/ /g'
}

if [[ "$MODE" == rebut ]]; then
  REBUT_FILE="$INPUT"
  KEY="$(fm key "$REBUT_FILE")";          [[ -n "$KEY" ]]        || die "rebuttal has no 'key:' in front-matter"
  REBUT_ROLE="$(fm role "$REBUT_FILE")";  [[ -n "$REBUT_ROLE" ]] || die "rebuttal has no 'role:' in front-matter"
  ROUND="$(fm round "$REBUT_FILE")";      ROUND="${ROUND:-1}"      # the review round this rebuttal answers
  COMMIT="$(fm commit "$REBUT_FILE")";    COMMIT="${COMMIT:-unknown}"
  [[ -z "$ROLES_OVERRIDE" ]] || die "--roles is invalid in rebuttal mode (role is fixed: $REBUT_ROLE)"
  # the request that opened this thread (required reading + scope come from it)
  REQUEST="$ROOT/research/meta_prompts/REQ_${KEY}.md"
  [[ -f "$REQUEST" ]] || die "cannot find originating request for key '$KEY': $REQUEST"
  READING="$(list_field required_reading "$REQUEST")"
  # the prior review being rebutted: round 1 = no suffix, round N>=2 = __rN
  if [[ "$ROUND" -le 1 ]]; then PRIOR_REV="$REVIEWS_DIR/REV_${KEY}__${REBUT_ROLE}.md"
  else                          PRIOR_REV="$REVIEWS_DIR/REV_${KEY}__${REBUT_ROLE}__r${ROUND}.md"; fi
  [[ -f "$PRIOR_REV" ]] || die "cannot find prior review for round $ROUND: $PRIOR_REV"
  NEXT_ROUND=$(( ROUND + 1 ))
  ROLES="$REBUT_ROLE"
else
  KEY="$(fm key)";        [[ -n "$KEY" ]]    || die "request has no 'key:' in front-matter"
  COMMIT="$(fm commit)";  COMMIT="${COMMIT:-unknown}"
  REQ_ROLES="$(list_field roles)"
  READING="$(list_field required_reading)"
  if [[ -n "$ROLES_OVERRIDE" ]]; then ROLES="${ROLES_OVERRIDE//,/ }"; else ROLES="$REQ_ROLES"; fi
fi
[[ -n "$ROLES" ]] || die "no roles to dispatch (none in request, none via --roles)"

# ---- prompt composition ------------------------------------------------------------------------
compose_prompt() {  # compose_prompt ROLE  -> full prompt on stdout
  local role="$1" persona="$PERSONA_DIR/$1.md"
  [[ -f "$persona" ]] || die "no persona file for role '$role': $persona"

  cat "$persona"
  printf '\n\n===== OUTPUT CONTRACT (obey exactly) =====\n\n'
  cat "$CONTRACT"
  if [[ "$MODE" == rebut ]]; then
    printf '\n\n===== DISPATCH NOTE (RE-REVIEW — round %s) =====\n' "$NEXT_ROUND"
    printf 'You reviewed this work before (your round-%s review is included below). The engineer has\n' "$ROUND"
    printf 'filed a rebuttal answering your findings. RE-REVIEW: read your prior review and the rebuttal,\n'
    printf 'then issue an UPDATED review obeying the contract. Do NOT emit YAML front-matter; begin at\n'
    printf '"## 1. Scope ack". In §2, state per prior finding whether the rebuttal RESOLVES /\n'
    printf 'PARTIALLY-RESOLVES / DOES-NOT-RESOLVE it, then update your §3 verdict. Hold your severity\n'
    printf 'bar — a rebuttal does not lower it; concede only on evidence, and add new findings if the\n'
    printf "rebuttal's proposed changes introduce them.\n"
  else
    printf '\n\n===== DISPATCH NOTE =====\n'
    printf 'You are dispatched by review_handoff.sh. Do NOT emit YAML front-matter — it is generated\n'
    printf 'for you. Begin your reply directly at "## 1. Scope ack" and follow the contract sections 1-6.\n'
  fi
  printf '\n\n===== REVIEW REQUEST =====\n\n'
  cat "$REQUEST"

  if [[ "$MODE" == rebut ]]; then
    printf '\n\n===== YOUR PRIOR REVIEW (round %s) =====\n\n' "$ROUND"
    cat "$PRIOR_REV"
    printf '\n\n===== ENGINEER REBUTTAL (answers your round-%s review) =====\n\n' "$ROUND"
    cat "$REBUT_FILE"
  fi

  printf '\n\n===== REQUIRED READING (inlined; you have no repo access) =====\n'
  local f
  for f in $READING; do
    if [[ -f "$ROOT/$f" ]]; then
      printf '\n----- BEGIN %s -----\n' "$f"
      cat "$ROOT/$f"
      printf '\n----- END %s -----\n' "$f"
    else
      printf '\n[!] required_reading file not found, skipped: %s\n' "$f" >&2
      printf '\n[!] (missing required_reading file: %s)\n' "$f"
    fi
  done
}

front_matter() {  # front_matter ROLE MODEL  -> canonical REV front-matter
  if [[ "$MODE" == rebut ]]; then
    printf -- '---\nkey: %s\nrole: %s\nmodel: %s\ncommit_reviewed: %s\nround: %s\nanswers_rebuttal: %s\nstatus: unprocessed\n---\n\n' \
      "$KEY" "$1" "$2" "$COMMIT" "$NEXT_ROUND" "$(basename "$REBUT_FILE")"
  else
    printf -- '---\nkey: %s\nrole: %s\nmodel: %s\ncommit_reviewed: %s\nstatus: unprocessed\n---\n\n' \
      "$KEY" "$1" "$2" "$COMMIT"
  fi
}

is_claude_model() {  # 0 if MODEL routes to the Claude CLI, 1 if to cursor-agent
  case "$1" in claude|claude-*|opus|sonnet|haiku|fable) return 0 ;; *) return 1 ;; esac
}

run_cli() {  # run_cli ROLE MODEL PROMPT  ; prints reviewer output on stdout
  local model="$2" prompt="$3"
  if is_claude_model "$model"; then
    if [[ "$model" == claude ]]; then   # generic label -> your configured default Claude model
      printf '%s' "$prompt" | "$CLAUDE_CMD" "${CLAUDE_FLAGS[@]}"
    else
      printf '%s' "$prompt" | "$CLAUDE_CMD" "${CLAUDE_FLAGS[@]}" --model "$model"
    fi
  else
    "$CURSOR_CMD" "${CURSOR_FLAGS[@]}" --model "$model" "$prompt"
  fi
}

cli_binary_for() {  # cli_binary_for MODEL -> binary path
  if is_claude_model "$1"; then echo "$CLAUDE_CMD"; else echo "$CURSOR_CMD"; fi
}

flags_display() {  # flags_display MODEL -> printable invocation (for --dry-run + provenance)
  if is_claude_model "$1"; then
    local m=""; [[ "$1" != claude ]] && m=" --model $1"
    printf '<prompt-stdin> | %s %s%s' "$CLAUDE_CMD" "${CLAUDE_FLAGS[*]}" "$m"
  else
    printf '%s %s --model %s <prompt-arg>' "$CURSOR_CMD" "${CURSOR_FLAGS[*]}" "$1"
  fi
}

cli_unready() {  # cli_unready MODEL -> empty if ready to dispatch; else a human reason for the fallback
  local model="$1" bin; bin="$(cli_binary_for "$model")"
  command -v "$bin" >/dev/null 2>&1 || { printf 'binary not found: %s' "$bin"; return; }
  if ! is_claude_model "$model"; then
    if timeout 15 "$bin" status 2>/dev/null | grep -qi 'not logged in'; then
      printf 'cursor-agent not authenticated — run: cursor-agent login'
    fi
  fi
}

# ---- dispatch ----------------------------------------------------------------------------------
if [[ "$MODE" == rebut ]]; then
  echo "mode    : re-review (round $NEXT_ROUND)"
  echo "rebuttal: $REBUT_FILE"
  echo "prior   : ${PRIOR_REV#$ROOT/}"
  echo "request : ${REQUEST#$ROOT/}"
else
  echo "mode    : review (round 1)"
  echo "request : $REQUEST"
fi
echo "key     : $KEY   commit: $COMMIT"
echo "roles   : $ROLES"
echo

# dispatch_role ROLE — compose + dispatch + write REV for ONE role. Self-contained (all state derived
# from globals + the arg) so it is safe to run CONCURRENTLY: each role writes its OWN $out/$pend/tmp
# paths (disjoint by role), and the only shared resources are append-free distinct files. Console output
# goes to stdout; the parallel caller buffers it per-lane and prints in role order so the log is readable.
dispatch_role() {
  local role="$1" model var out pend bin prompt unready tmp_out tmp_err err
  model="${MODEL_OVERRIDE[$role]:-}"
  if [[ -z "$model" ]]; then
    var="MODEL_${role}"; model="${!var:-}"
  fi
  [[ -n "$model" ]] || { echo "   [!] no model resolved for role '$role'"; return 1; }

  if [[ "$MODE" == rebut ]]; then out="$REVIEWS_DIR/REV_${KEY}__${role}__r${NEXT_ROUND}.md"
  else                            out="$REVIEWS_DIR/REV_${KEY}__${role}.md"; fi
  pend="$PENDING_DIR/$(basename "${out%.md}").prompt.md"
  bin="$(cli_binary_for "$model")"
  prompt="$(compose_prompt "$role")"

  echo "── role=$role  model=$model  cli=${bin:-?}  ->  ${out#$ROOT/}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "   [dry-run] would run: $(flags_display "$model")"
    echo "   [dry-run] composed prompt ($(printf '%s' "$prompt" | wc -l) lines, $(printf '%s' "$prompt" | wc -c) bytes):"
    echo "   ----------------------------------------------------------------"
    printf '%s\n' "$prompt" | sed 's/^/   | /'
    echo "   ----------------------------------------------------------------"
    return 0
  fi

  # Manual-paste fallback: CLI missing/unauthenticated -> write prompt + a ready-to-fill REV stub,
  # so the loop survives (with a full audit trail) before the CLIs are fully wired.
  unready="$(cli_unready "$model")"
  if [[ -n "$unready" ]]; then
    printf '%s' "$prompt" > "$pend"
    front_matter "$role" "$model" > "$out"
    printf '<!-- CLI unavailable (%s). Paste the prompt from %s into the reviewer, then paste its\n' \
      "$unready" "${pend#$ROOT/}" >> "$out"
    printf '     reply (starting at "## 1. Scope ack") below this comment, and commit. -->\n\n' >> "$out"
    echo "   [!] $unready"
    echo "   [!] wrote prompt  -> ${pend#$ROOT/}"
    echo "   [!] wrote stub    -> ${out#$ROOT/}   (paste reviewer reply into it)"
    return 0
  fi

  # Live path: dispatch into a temp; only commit a clean REV file on success.
  tmp_out="$(mktemp)"; tmp_err="$(mktemp)"
  if run_cli "$role" "$model" "$prompt" >"$tmp_out" 2>"$tmp_err" && [[ -s "$tmp_out" ]]; then
    front_matter "$role" "$model" > "$out"
    cat "$tmp_out" >> "$out"
    printf '\n\n<!-- provenance: %s | model=%s | key=%s | commit=%s -->\n' \
      "$(flags_display "$model")" "$model" "$KEY" "$COMMIT" >> "$out"
    echo "   [ok] wrote ${out#$ROOT/}"
  else
    # Graceful degrade: stash the prompt + record the error so the loop survives a CLI failure
    # (e.g. Cursor Max Mode not enabled, expired auth, model unavailable).
    err="$(cat "$tmp_err" "$tmp_out" 2>/dev/null | head -3 | tr '\n' ' ' | sed 's/  */ /g')"
    printf '%s' "$prompt" > "$pend"
    front_matter "$role" "$model" > "$out"
    printf '<!-- dispatch FAILED: %s\n' "${err:-unknown error}" >> "$out"
    printf '     prompt saved to %s — fix the cause (e.g. enable Cursor Max Mode for %s), re-run,\n' "${pend#$ROOT/}" "$model" >> "$out"
    printf '     or paste the prompt manually and fill the reply (from "## 1. Scope ack") below. -->\n\n' >> "$out"
    echo "   [!] dispatch failed: ${err:-unknown error}"
    echo "   [!] prompt saved -> ${pend#$ROOT/}   stub -> ${out#$ROOT/}"
  fi
  rm -f "$tmp_out" "$tmp_err"
}

# Count roles to decide sequential vs concurrent. Concurrent dispatch is safe (lanes are independent
# API/CLI calls writing disjoint REV files — no GPU, no shared mutable file), and is the DEFAULT for a
# multi-role review (human-approved 2026-06-29: ~3x wall-clock cut). Sequential when: --sequential, a
# rebuttal (single role), a dry-run (ordered prompt dump), or only one role.
n_roles=0; for _r in $ROLES; do n_roles=$((n_roles + 1)); done
if [[ "$SEQUENTIAL" -eq 1 || "$MODE" == rebut || "$DRY_RUN" -eq 1 || "$n_roles" -le 1 ]]; then
  for role in $ROLES; do dispatch_role "$role"; done
else
  echo "dispatch: CONCURRENT ($n_roles lanes; --sequential to disable)"
  echo
  declare -A LANE_LOG=()
  pids=()
  for role in $ROLES; do
    log="$(mktemp)"; LANE_LOG[$role]="$log"
    dispatch_role "$role" >"$log" 2>&1 &
    pids+=("$!")
  done
  wait "${pids[@]}" 2>/dev/null || true   # each lane degrades gracefully; never abort the others
  for role in $ROLES; do                   # print buffered lane output in stable role order
    cat "${LANE_LOG[$role]}"; rm -f "${LANE_LOG[$role]}"
  done
fi

echo
echo "done. New reviews are 'status: unprocessed' — ingest with the path in ../AGENTS.md."
