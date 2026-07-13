---
type: paper
title: "STaR-KV: Spatio-Temporal Adaptive Re-weighting for KV Cache Compression in GUI Vision-Language Models"
authors: [Han, Yang, Chen, Jin, Zhang, Huang, Zhang]
year: 2026
arxiv: "2606.01790"
source_url: https://arxiv.org/abs/2606.01790
tags: [kv-eviction, vision-language, query-conditioned-selection, gui-agents, subspace]
modality: vision
based_relevance: high
based_connection: "A concrete query/subspace-conditioned KV-selection mechanism for visual tokens — the mechanism family the M1-alive probe (query-conditioned features carry the signal) points at; targets A3, and its beats-full-cache datapoint feeds the A2 accuracy thesis."
---

# STaR-KV: Spatio-Temporal Adaptive Re-weighting for KV Cache Compression (GUI VLMs)

## TL;DR

Training-free KV-cache compression for GUI-agent VLMs (UI-TARS-1.5-7B, OpenCUA-7B) that replaces the fixed
attention-aggregation scoring of SnapKV/GUIKV with three *adaptive* mechanisms: (1) **subspace-aware scoring** —
per-GQA-group online mutual information between attention patterns and 2D screen coordinates identifies which
attention subspace is spatially specialized *right now*, and re-weights each token by its most responsive
subspace; (2) a **temporal stability discount** that decays tokens from persistently-attended (stable) regions
while shielding dynamic ones; (3) an **entropy-derived temperature** that reshapes the score distribution per
input. Motivation is memory (UI-TARS-1.5-7B needs 76 GB for five screenshots); result is the strongest accuracy
among KV-compression methods at matched budgets — and at the 40% budget it **exceeds the full-cache baseline**
(49.94 vs 49.75 avg on UI-TARS-1.5-7B).

## Key Contributions

- **Spatial specialization lives at the attention-subspace level and migrates across layers**: within a layer
  the most spatially-coupled subspace attains up to ~33× higher MI with screen coordinates than the weakest,
  the dominant subspace *changes across layers*, and the ranking is stable across frames (Spearman ρ > 0.85).
  A single shared saliency map (the SnapKV/PyramidKV assumption) is therefore the wrong granularity for
  visual KV scoring.
- Three training-free adaptive scoring mechanisms (subspace MI re-weighting, EMA-tracked stability decay on
  visual tokens only, normalized-entropy temperature) with no compression-stage FLOPs overhead (−0.07%).
- ~40% peak-GPU-memory reduction at a 20% KV budget.

## Method (mechanics)

Per GQA group g: MI(g) between binned attention values and discretized row/column screen indices, tracked by
EMA `MI̅_g(t) = ρ·MI̅_g(t−1) + (1−ρ)·MI_g(t)`. Token re-weighting `β_t = (1−λ(t)) + λ(t)·G·w_{g*(t)}` where
g*(t) is the token's most responsive subspace. Stability `φ_g = cos(s_g, m_g)` (cosine to the historical EMA
mean) drives a decay `D_t = D_min + (1−D_min)·e^{−η_t}` applied only to visual tokens. Final score sharpening:
normalized Shannon entropy `Ĥ` sets a temperature `T = T_min + (T_max−T_min)·Ĥ`, score `s_t = max(s_t,0)^{1/T}`.
Scoring is recent-window query→history attention — i.e., **query-conditioned** through the model's own attention,
not through explicit instruction parsing.

## Results (real numbers)

Benchmarks: ScreenSpot-Pro, ScreenSpot-v2, AndroidControl, AgentNetBench. Baselines: PyramidKV, SnapKV, GUIKV.

| budget | STaR-KV (UI-TARS-1.5-7B avg) | GUIKV | full cache |
|---|---|---|---|
| 40% | **49.94** | 48.92 | 49.75 |
| 20% | 47.31 | 46.59 | 49.75 |
| 10% | 40.72 | 40.70 | 49.75 |
| 5% | 32.74 | 32.63 | 49.75 |

OpenCUA-7B: full cache 51.80; STaR-KV 50.04 vs GUIKV 47.31 at 40%; 47.01 vs 43.03 at 20%.

## Ideas for BASED

- **The accuracy-win angle (A2/A3), not the memory saving:** the 40%-budget row is an existence proof that
  query-conditioned *dropping* of visual KV can EXCEED full-context accuracy (+0.19 avg) on a real VLM task —
  small, un-emphasized (the paper is efficiency-framed), and confined to short-context GUI screenshots. The
  unclaimed slot: take the same mechanism family into the **64K–128K position-dilution regime**
  ([[mmlongbench]] VRAG/ICL buckets), where full-context is lossy and the headroom for selection-as-denoising
  should be far larger than +0.19. That is the C1 candidate in
  `research/design_notes/mm_method_candidates_2026-07-13.md`.
- **Subspace-level scoring is directly portable**: the M1-alive probe showed the query-conditioned signal is
  carried by specific representations, not the mean feature; STaR-KV says the *scoring* granularity should be
  per-attention-subspace (GQA group), not per-layer-aggregate. Any BASED selection head should score at
  head/subspace granularity and let the dominant subspace migrate across layers (cf. HASTE F22 retrieval-head
  mechanics — same lesson, text side).
- **Temporal stability discount** is a video-ready idea: persistent scene background = stable subspace = safe
  to decay; transient events = dynamic = shield. Maps onto long-video token retention for A5 sparse-event tasks.

## Limitations

- GUI screenshots, 5-image scale — NOT long context; nothing at 64K+. The beats-full-cache delta (+0.19) is
  within noise unless replicated; treat as a hypothesis-generator, not evidence of a regime.
- Efficiency-framed: no comparison against retrieval/RAG baselines, no length-scaling curves.
- Spatial-MI signal is screen-coordinate-specific; the port to natural video needs a different coordinate
  structure (time, not (row, col)).

## See Also

- [[ni2026-refreekv]] — the threshold-free adaptive-budget complement (text side)
- [[snapkv]] · [[kv-eviction]] · [[visual-token-reduction]]
- [[mmlongbench]] — the length-bucketed target where the accuracy version of this claim would live
