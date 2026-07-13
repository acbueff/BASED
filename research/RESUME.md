# RESUME — BASED-MM (2026-07-13)

**MANDATE (human, NON-NEGOTIABLE):** submit a METHOD that BEATS the baseline panel (BM25+dense+reranker+
IRCoT+full-context) on a real public benchmark at ~7-9B. **NO boundary paper as the goal.** Task/scope/
scale negotiable; the win is not. **Operative brief: `research/HANDOFF_PROMPT_2026-07-13_CGBENCH_BUILD.md`
— read it in full.** Session retro: `retro/RETRO_2026-07-13.md`.

## State (one screen)
- **The hunt reached its first buildable cell = CG-Bench**, via: D1 dead → de-risk pair (M1-alive: the D1
  wall is POST-representational; cross-family red-team broke the loop + re-derived the M8 lane) →
  M8/LVOmniBench ceiling probe **DEAD** (7B reader near-floor even with the oracle) → **reader-competence
  screen pivot** → CG-Bench Phase-1 **PASS** (7B reader competent given the gold clue, 0.683 vs 0.427).
- **Saturation gauntlet narrowed the win 3×:** text panel misses 65% (non-lexical), CLIP-frame finds 37%,
  CLAP-audio weak (0.17), AV-union 0.48 → the only remaining novelty = the **relational JOIN**.
- **Human DEC = BUILD with a kill-gate → the kill-gate RESOLVED = `JOIN_KILL`.** Join recall@5 **0.364 <
  CLIP-alone 0.375**, recovers only **6.5%** of the 46 per-modality-union misses → the co-occurrence
  hypothesis is refuted, the join has NO edge → **the CG-Bench method-shot is dead; the build is KILLED**
  (cheaply, pre-full-build). `research/cgbench_join_killgate.json`.

## Immediate next action = put the mandate-vs-evidence FORK to the human (NOT another probe)
Every cell now converges on the ≤9B boundary (reader-wall SCC/D1/LVOmniBench; retrieval-can't-beat-panel
O13 + CG-Bench). Do NOT build the CG-Bench retriever. Get a human DEC among:
- **(a) ship the boundary paper** (rigorous, demonstrated — but the boundary the mandate refused → the
  mandate is on the table);
- **(b) scale-reframe** to Qwen3-Omni-30B (wider margin; DEC1 amendment; red-team called scale weak);
- **(c) breadth-search a structurally-different method class** OUTSIDE retrieval-over-long-video (the last
  honest method-shot; breadth-first with a cheap ceiling gate each — NOT a deep single-cell dive);
- **(d) step back + re-weigh** the whole picture.

## Honest flag (retro §4)
The last method-shot FAILED outright (not just thin — no edge). The boundary is now the *demonstrated*
output across every cell. This is the decision, not a probe. Watch for apparatus-becoming-the-work: the
next move is a human DEC on the fork, not a 6th probe.

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, GPU-smoke the full path, freeze bars
(git+chmod444+sha256) before the runs that read them, cross-family the bars (they're DRAFT), commit at
STOP, NEVER push, NEVER ingest the spine. Cross-family: cursor-agent (Sol+codex). Data: CG-Bench + LVOmni
both gated (access granted). Models cached: Omni-7B, BGE(+reranker), clip-ViT-B-32, CLAP.
