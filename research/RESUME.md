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

## Immediate next action = human GO on the amended KG1 screen (NOT a probe)
The plan is designed + red-teamed; nothing to decide unilaterally. On the human GO, run KG1 (§2 of the
KG1_SCREEN handoff / §7-§8 of the design note): CPU first (download MMLongBench, pin the ~150-item subset,
KG2 census) → freeze the bar → GPU-smoke → the ~1-1.5 inference-only GPU-day run on Qwen3-VL-8B (full /
oracle-evidence / executed-retrieval / random+truncation). Route by the outcome: **saturated** → boundary
evidence; **reader-fails** → C6 leads; **oracle-clears-with-headroom** → C1 build + the two-stage
confirmatory (≥500 examples). Primaries = LongDocURL/SlideVQA/Cars+iNat-ICL; **VRAG = saturation control
only**; the panel is EXECUTED not cited; n=150 is a SCREEN.

## Guardrails
`ml` env, IPv4, offline flags, one GPU job on `.haste_gpu.lock`, GPU + dataset download = human gate,
freeze bars (git+chmod444+sha256) before the run, GPU-smoke the full path, cheap-kill-first, cross-family
the bars, commit at STOP, NEVER push, NEVER ingest the spine. **Org Claude spend limit was HIT — economize
subagents.** Do NOT re-run the dead cells (SCC/D1/LVOmniBench/O13/CG-Bench-join).
