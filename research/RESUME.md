# ⛔ DOCTRINE (human, 2026-07-14, NON-NEGOTIABLE): NO BOUNDARY PAPER. We ship a METHODS paper.
# On any panel-fail / baseline-loss: DO NOT settle. Either (1) Fable-research a NEW idea, OR (2) RESCOPE the
# claim to a DEFINED baseline family/set we DO beat (e.g. "best matched-budget selector, dominating the
# SnapKV/LOOK-M/CLIP/BM25 compression-retrieval family"). Ideas are a PIPELINE, not one-shot. Live inventory:
# qTTT(C3, funding now) -> C6 reader-cal adapter (never built) -> C4 audio re-exam -> C1 rescope (matched-budget
# family win) -> Fable new ideas. Only C1-"beats-full-context" was empirically killed; the rest are LIVE.

# RESUME — BASED-MM (2026-07-13 PM)

**MANDATE (human, NON-NEGOTIABLE):** submit a METHOD that BEATS the baseline panel on a real public
benchmark at ~7-9B (genuine accuracy win, not efficiency/match/collapsed-base). **NO boundary paper as the
goal.** Task/modality/scale negotiable; the win is not. **Operative brief:
`research/HANDOFF_PROMPT_2026-07-13_KG1_SCREEN.md`; authoritative plan:
`research/design_notes/mm_method_candidates_2026-07-13.md` (§7/§8 GOVERN).** Retro: `retro/RETRO_2026-07-13.md`.

## State (one screen)
- Every prior cell died on the ≤9B reader/retrieval boundary (SCC/D1/LVOmniBench reader-wall; O13 + CG-Bench
  `JOIN_KILL` retrieval-can't-beat-panel). **The breadth-search (research prompt) is DONE + red-teamed.**
- **Reframe (survived):** beat a frozen ≤9B VLM's OWN 64K-128K full-context inference via a query-conditioned
  selection/adaptation, in the position-dilution regime. **Verified-open slot:** no selection/compression/
  recalibration/TTT method has ever been evaluated on **MMLongBench** (2505.10610; Qwen VLM ICL 95.6→46.2
  at 8K→128K).
- **Ranked shortlist (§7 governs):** **C1** query-conditioned threshold-free KV/token selection (flagship,
  on native-long **Qwen3-VL-8B**, cached 17G) > **C6** reader-calibration adapter (lead if the reader gate
  fails) > **C3** per-instance TTT (oracle-LoRA gate) > **C2** M-RoPE remap (C1 ablation) > C4 audio (KILLED,
  HeadRouter already ~103%) > C5 write-policy (parked). All hang off ONE pinned MMLongBench screen.

## KG1 screen RAN (2026-07-13). Verdict = ORACLE_CLEARS on longdocurl — PROVISIONAL. ONE decision pending.
Full KG1 executed (150 items, Qwen3-VL-8B, ~60min; C2 killed for free by the KG2 census). Result note:
`research/design_notes/kg1_result_2026-07-13.md`; verdict `research/kg1_screen_verdict_v2.json`; harness
`scripts/kg1_screen.py` (+ `mmlb_scoring.py`, `kg1_pin_subset.py`, `kg1_rescore_v2.py`); frozen bar v2
`kg1_frozen_meta.json` (slidevqa gold-bug fixed post-run). Cells: **longdocurl CLEARS** (reader competent
oracle 0.66≈8K 0.69; CLIP retrieval fails recall 0.10-0.20; LB95 +0.32/+0.35) — the one cell licensing a C1
build. ICL cars196/inat2021 → SATURATED (CLIP image-image recall ~1.0 = O13). VRAG infoseek control →
entity-linking wall. slidevqa EXCLUDED (oracle 0.10<<full 0.70; instrument-unreliable, doesn't affect verdict).

**Human DEC (post-KG1) = "Build C1 now on longdocurl"** (chose build over the ColPali pre-gate). Orchestrator
fold-in: **ColPali is now a member of C1's EVALUATION panel** (not a pre-gate) — a doc-QA method must beat a
strong page retriever for the mandate, so the O13 trap is retired INSIDE the C1 comparison.

## 2026-07-14 OVERNIGHT DONE → READ `research/MORNING_BRIEFING_2026-07-14.md` FIRST. Mandate at a fork.
Selection method DEAD @≤9B (C1 loses to full-context; counting coverage ties BM25 — lexical needles; Fable#2
structural theorem = closed set). Reader-side qTTT pivot's cell (mmlongdoc) FAILS the lossy precondition
(+0.06 headroom). **YOUR DECISION (briefing §DECISION):** (A) fund the last cheap-kill = qTTT KG3' oracle-LoRA
on the LOSSY counting cell (per-instance LoRA-TTT, PEFT verified, recipe in selection_boundary_complete §NEXT;
~1-1.5 GPU-day; my read ~30-40% it clears — NOT rushed unattended, deserves validated build + cross-family);
(B) accept the (now rigorous, publishable) boundary result; (C) relax to text-aggregation (HoloBench/OOLONG).
Recommendation: run (A) then (B) if it kills. Overnight log: `research/OVERNIGHT_LOG_2026-07-14.md`. Commits
→`5796dca`, master unpushed, spine not ingested, GPU idle.

## (SUPERSEDED — C1 feasibility survived but the read-eval killed it; see above) C1 read-eval plan.
`scripts/c1_selector.py` = qattn page selector ported to Qwen3-VL (eager two-pass, coarse adaptive-res
scoring, per-page attention aggregation). Feasibility (40 frozen longdocurl items, scorer-only, gold-recall):
**qattn gold-recall 0.57 (cap 3500) / 0.72 (cap 6000) vs CLIP's KG1 0.10-0.20** → the KG1 retrieval-failure
was a CLIP weak-retriever artifact. **Genuinely QUERY-driven** (unlike F35): wrong-q removes gold in 8-11
cases, 0 reverse, McNemar p≤0.008; gap +0.20/+0.34; gold ranked #1 when found. Resolution is a lever
(0.72→0.57 on halving the scoring budget). Result: `research/design_notes/c1_feasibility_result_2026-07-14.md`,
`research/c1_feasibility.json`. **NOT YET: answer accuracy (only recall), vs ColPali, stronger diff-q control.**
NEXT = the READ-eval: add a `c1_qattn` READ arm (select top-b → read full-res → answer), panel at matched
budget = full/oracle/CLIP/**ColPali**/random+trunc + a DIFFERENT-question control; primary endpoint
`c1_qattn − max(full,best-trunc,random,best-retrieve incl. ColPali)` paired-bootstrap LB95>0 on longdocurl
64K+128K; then **cross-family review the positive** (Sol+codex) BEFORE believing it → ≥500 confirmatory.

## (SUPERSEDED by the feasibility run) build C1 — plan: `research/design_notes/c1_build_plan_2026-07-13.md`.
C1 core = PORT the O13 training-free query-conditioned selector `score_context_qattn()` (in
`scripts/eval_o13_arms.py`; the program's one live positive) text→vision + Qwen2.5→Qwen3-VL: score page
visual tokens by question→context attention at Qwen3-VL retrieval heads (EAGER two-pass), aggregate per page,
select top-b, read. Build order: (1) port `scripts/identify_retrieval_heads.py` → mine Qwen3-VL-8B heads;
(2) add `c1_qattn` arm to `kg1_screen.py` (CPU-selftest page-agg+budget); (3) integrate ColPali retriever;
(4) GPU-smoke; (5) freeze → run longdocurl (40 frozen items × arms) → truncation-defense endpoint + MANDATORY
qattn_wrongq control; (6) cross-family review the positive (Sol+codex) BEFORE believing it → confirmatory ≥500.
The win = c1_qattn beats the FULL panel (incl. ColPali) at matched budget, LB95>0. Risk: ColPali may saturate
longdocurl → SATURATED (the O13 trap, now inside C1's panel).

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, GPU + dataset download = human gate,
freeze bars (git+chmod444+sha256) before the run, GPU-smoke the full path, cheap-kill-first, cross-family
the bars, commit at STOP, NEVER push, NEVER ingest the spine. **Org Claude spend limit was HIT — economize
subagents.** Do NOT re-run the dead cells (SCC/D1/LVOmniBench/O13/CG-Bench-join).
