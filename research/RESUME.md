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

**DECISIVE CAVEAT / the pending human decision:** longdocurl's clear used CLIP (weak doc-page retriever); the
frozen bar specified a **ColPali-class** retriever. The ICL cells PROVE CLIP saturates when it's the right
modality → the docQA retrieval-failure is likely a CLIP-modality artifact (the O13 trap), and ColPali may
SATURATE longdocurl and evaporate the clear. **NEXT = human GPU/download gate: run the ColPali gate-(b)
re-check on longdocurl BEFORE any C1 build.** If ColPali stays low → real headroom → C1 build + ≥500
confirmatory. If ColPali saturates → SATURATED → boundary evidence strengthens (5th cell on the boundary).

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, GPU + dataset download = human gate,
freeze bars (git+chmod444+sha256) before the run, GPU-smoke the full path, cheap-kill-first, cross-family
the bars, commit at STOP, NEVER push, NEVER ingest the spine. **Org Claude spend limit was HIT — economize
subagents.** Do NOT re-run the dead cells (SCC/D1/LVOmniBench/O13/CG-Bench-join).
