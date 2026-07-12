# RESUME — BASED-MM (2026-07-12)

**MANDATE (human, NON-NEGOTIABLE):** submit a METHOD that BEATS the baseline panel. **NO boundary/negative
paper.** Task/scope/modality/scale is negotiable; the win is not. Read
`research/HANDOFF_PROMPT_2026-07-12_MM_METHOD_MANDATE.md` in full — it is the operative brief.

## State (one screen)
- **D1 COUNTLEDGER = DONE at the gate (trained-negative), USE it as a constraint, do not re-litigate.** The
  ≤9B oracle-vs-realized PRODUCTION wall: the model perceives (oracle passes) but can't PRODUCE; D1's sharpest
  instance = recall↔false-emission are ONE coupled dial, no event-level emit/abstain discrimination. P(D1
  DEC1)≈0.01. `research/countledger_cpa_prime_summary.md` + `agent_logs/MM-D1-SFT.md`.
- **8-lens strategic assessment** (`tasks/whjcgo7s2.output`): under the constraints we HELD (≤9B, counting/QA),
  every surveyed method is P≤0.03; the walls are largely ONE recurring ≤9B production wall + retrieval-
  saturation (O13). **The mandate rejects the "boundary paper" modal — so the win must be in a cell we have NOT
  run** (a different scale, or a task where the method beats RETRIEVAL not the reader, or the unclaimed AV-cache
  slot). CAVEAT: the whole assessment is an all-Claude loop — the thesis needs a cross-family red-team.

## Immediate next actions (both ~free; the human approved them; they AIM the hunt)
1. **M1-alive frozen-feature probe** (<0.5 GPU-h): frozen Qwen2.5-VL window features on 505 gold(present) vs
   decoy(absent) → linear AUC. High → decoder wall → M1 is the live method shot; chance → representational →
   pivot the cell. (Queued, UN-RUN.)
2. **Cross-family THESIS red-team** (GPU-free, cursor-agent Sol+codex): attack "the ≤9B production wall + where
   the headroom is" — break the all-Claude loop before spending GPU on a re-scoped hunt.

Then: fund M1 (if alive) OR pivot the cell (scale-unlock [needs a DEC1 amendment] / retrieval-can't-saturate /
unclaimed-AV-cache) — cheap-kill-first, pre-register, cross-family the thesis, do NOT re-fight the production
wall head-on. Surface a beat before any big GPU spend.

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, detached+checkpointed, commit at every STOP,
NEVER push, NEVER ingest the spine. Cross-family: `/home/andbu/.local/bin/cursor-agent`; Fable: `Agent(model:
"fable")`. In-flight: a D1 step-500 in-domain-fe sweep may still be finishing (fold into the D1 figure; does
not change the verdict or the mandate).
