# LANE C — FABLE #4: a structurally NEW method class (2026-07-14)

> **You are Lane C of the BASED-MM 4-lane program.** Read `research/MM_LANES/ORCHESTRATION.md` + `CROSS_LANE_LOG.md`
> FIRST. You are the idea-generation + cross-lane red-team lane. Orchestrator (Opus 4.8). Doctrine binds:
> methods paper, NO boundary; a DEFINED-family win; economize subagents (org spend hit — use Fable/cross-family
> deliberately). Never push/ingest.

## Your job (two functions)
1. **Surface a structurally NEW method class** we have NOT tried, hard-constrained by the 6 kills + 2 findings,
   with a DEFINED baseline family it beats and a CHEAP kill-gate on our stack. Then hand it to whichever lane
   is best positioned to build it (or build it yourself if it's new infrastructure).
2. **Red-team the other three lanes' theses** — you hold the full failure history; stress-test A/B/D's claims
   and bars BEFORE they burn GPU, and any positive BEFORE it's believed (the program's claims keep receding:
   CLIP→full, tight→fair budget, TTT-loss→task-score, isolated-scoring, reader-cal-hurts).

## Hard constraints for the new idea (the priors that killed 6 variants)
- NOT input-selection judged against full-context (Finding 1: closed set at ≤9B; docQA not lossy, counting
  lexical, images reader-walled). Selection is only alive as a COMPRESSION-family claim (Lane A owns that).
- NOT cheap narrow LoRA adaptation (Finding 2: qTTT + C6 both HURT held-out; only large diverse recipes help,
  = Lane D).
- The winnable shape must either (i) beat a DEFINED baseline FAMILY without needing to beat full-context
  (compression-style, efficiency-accuracy framing the human sanctioned), or (ii) exploit a regime property no
  baseline family has (e.g., cross-modal fusion the retrieval/compression families structurally lack).
- Executable on our stack (Qwen3-VL-8B / Qwen2.5-Omni-7B, one 96GB GPU, MMLongBench/AudioMarathon) in ~1 week.

## Candidate seeds to investigate (not exhaustive — find better)
- Decode-time DYNAMIC sparse attention for VLMs (Quest-style) at length — open slot, but kernel engineering
  is heavy; scope to a feasible variant.
- Cross-modal FUSION selection (the MMLongBench "cross-modality retrieval is the bottleneck, +26.4 entity-
  substitution" finding) — a method exploiting fused attention that text/image retrieval families structurally
  can't (the one deficit selection has NOT been tested on cleanly).
- Evidence-grounded VERIFICATION/decoding vs a defined reader family on a cell with real headroom.
- KV-cache REUSE/reconstruction (KVzip-style) as a defined-family efficiency-accuracy win.
- A learned AMORTIZED query-conditioned scorer-head (combine with Lane A: if A's training-free scorer wins a
  stratum, a small learned head that generalizes it = a stronger method — coordinate with D on the training).

## Deliverable + cross-lane
Dispatch Fable deep-research (`Agent(model:"fable", run_in_background:true)`) with the full 6-kill history + the
2 findings as HARD priors; demand ONE method + its defined baseline family + the cheapest kill-gate + the
rescope path, with over-optimism flags. POST the recommendation to `CROSS_LANE_LOG.md`; route the build to the
right lane (or spin the new harness). Also POST your red-team verdicts on A/B/D's bars. You are the connective
tissue: when two lanes' findings combine (e.g., A's scorer + D's training = amortized learned compression),
you propose the joint method.
