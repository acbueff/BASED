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
  CLAP-audio weak (0.17), AV-union 0.48 → the only remaining novelty = the **relational JOIN** on the ~52%
  of co-occurrence clues per-modality retrieval misses. Win ceiling **thin** (+0.10-0.28).
- **Human DEC = BUILD with a kill-gate.** The relational-join kill-gate is **IN-FLIGHT** (may still be
  running; re-arm the watch): `research/cgbench_join_killgate.json`.

## Immediate next action
Read `research/cgbench_join_killgate.json` (re-run `scripts/cgbench_retrieval_saturation.py --join-killgate
--n 120` if it died). Then:
- **JOIN_GO** → cross-family-review the DRAFT CG-Bench bars → build the full AV relational-join retriever →
  GPU eval on CG-Bench vs the FULL panel + CLIP-frame + CLAP-audio + **video-SALMONN S incumbent**. Surface
  the beat before the big spend.
- **JOIN_KILL** → STOP the build; put the mandate-vs-evidence fork to the human (boundary paper /
  scale-reframe to Omni-30B / a structurally-different method class). Don't pick unilaterally.

## Honest flag (retro §4)
The ≤9B reader/retrieval boundary has recurred across 4 cells; the CG-Bench win is thin+contingent. The
build is the best shot, but the tension with "no boundary paper" is real — force the human choice, don't
bury it. Watch for apparatus-becoming-the-work: after the kill-gate it's build-or-decide, not more probes.

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, GPU-smoke the full path, freeze bars
(git+chmod444+sha256) before the runs that read them, cross-family the bars (they're DRAFT), commit at
STOP, NEVER push, NEVER ingest the spine. Cross-family: cursor-agent (Sol+codex). Data: CG-Bench + LVOmni
both gated (access granted). Models cached: Omni-7B, BGE(+reranker), clip-ViT-B-32, CLAP.
