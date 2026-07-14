# LANE A — QSELECT-KV: query-conditioned compression METHODS PAPER (2026-07-14)

> **You are Lane A of the BASED-MM 4-lane program.** Read `research/MM_LANES/ORCHESTRATION.md` + `CROSS_LANE_LOG.md`
> FIRST. You own the most SHIPPABLE result: a defensible methods paper with strong visuals + narrative. You are
> the orchestrator (Opus 4.8). Doctrine binds: methods paper, NO boundary; beat a DEFINED family; freeze bars;
> GPU-smoke; cross-family review any positive; serialize GPU via `.haste_gpu.lock`; commit; never push/ingest.

## The claim (defined-family win — human-sanctioned rescope)
**First query-conditioned KV/token COMPRESSION study on MMLongBench 64K–128K multimodal: query-aware attention
selection beats the QUERY-AGNOSTIC compression family at matched budget; full-context is the reference CEILING
(not a competitor), retrieval is a reference row (outside the family).** This neutralizes both prior kills:
non-lossy cells are fine (full is the ceiling to retain at low budget); retrieval-saturation is irrelevant
(outside family). Novelty = query-conditioning matters for VLM long-context compression + first-at-length +
the mechanism (position-invariant clean scoring vs in-place end-of-128K diluted scoring). Precedent: Quest
(text) query-aware 99% vs query-agnostic H2O 0-10% @1K budget.

## Baseline FAMILY (must beat the query-agnostic members; SnapKV = co-query-aware, ported not beaten)
- **query-agnostic (BEAT these):** H2O (cumulative attention), FastV (layer-2 visual pruning), LOOK-M (text-
  prior merge), random-token/page, first-r truncation.
- **query-aware co-family (tie/port, honest):** SnapKV (obs-window+pooling). Report it; frame our contribution
  as query-aware>query-agnostic + first-multimodal-at-length, NOT beating SnapKV (it's text-only; we port it).
- Reference rows: full-context (ceiling), oracle-evidence.
- **CRITICAL (the program's recurring failure): implement the FAMILY FAITHFULLY.** A strawman H2O/SnapKV =
  the 4th claim-recession. The attention-capture without 128K-full-matrix OOM: use the EAGER two-pass
  (prefill context chunked → question/obs-window preview with output_attentions) as in `c1_selector`/
  `niah_coverage`; H2O/query-agnostic = same path with a generic/no-query probe or cumulative attention.

## Build (reuses `scripts/qselect_kv.py` — extend it)
1. Ours = the WORKING in-place qattn scorer (found needles cov 1.0 in smoke) — NOT the failed isolated variant.
   Also implement the mechanism-contrast arm (isolated/position-invariant) as an ABLATION to explain WHERE the
   edge is (early-gold stratum), even though isolated alone underperformed.
2. Add faithful H2O + FastV scorers (query-agnostic) at chunk/page granularity; port SnapKV (obs-window+maxpool).
3. Matched-budget r ∈ {5,10,20}% (per-instance realized token budget equalized). Cells: counting (lossy) +
   longdocurl (retention, full≈0.66 ceiling); reasoning-text as a stress cell.
4. **Endpoint (freeze before run):** at r=10%, LB95(ours − best query-AGNOSTIC-family) > 0 per cell, observed
   ≥ +4pp on ≥1 cell, no cell < family-best−2pp. Strata: gold-position tercile (early-gold = mechanism), modality.
5. GPU-smoke → freeze → run (~1-1.5 GPU-day, reuses pinned data + frozen full/oracle). Cross-family review the
   positive → then the ≥500 confirmatory before any headline number.

## The PAPER (your distinctive deliverable — visuals + narrative)
Once the gate clears (or rescopes to a stratum win), WRITE IT: `paper/` with (a) the accuracy-at-budget curves
(ours vs family across 5/10/20%), (b) the degradation-vs-length + retention plot, (c) the gold-position-tercile
bar (the mechanism figure — where query-conditioning/position-invariance wins), (d) the executed-panel table
(the field-wide "no serious retrieval panel" gap = our strength). **Load the `dataviz` skill before any chart;
build an Artifact for the visual story.** Narrative: query-conditioning is the missing axis in VLM long-context
compression; first study at 64-128K; honest scope (tie SnapKV, beat query-agnostic, mechanism-explained).
Rescope ladder if the gate under-delivers: (1) win only early-gold stratum → scope to that; (2) win only lossy
cell → scope to lossy; (3) lose broadly → post to CROSS_LANE_LOG, hand the scorer to Lane B/D, pick up their needs.

## Cross-lane (post to CROSS_LANE_LOG.md)
POST: the faithful family implementations + per-cell panel numbers (D reuses as baselines; B ports the scorer).
CONSUME: if Lane D lifts the base, re-run the contest on the improved base; if Lane C surfaces a compression
twist, fold it. Your executed panel + baseline library is shared infrastructure for all lanes' papers.
