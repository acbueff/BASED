---
type: index
title: "BASED Integration Map — every source → a BASED aim"
last_updated: 2026-07-08
---

# BASED Integration Map

How each ingested source connects to a BASED aim (A1–A6), the baseline catalog, or the WALL/OPENING. Read with
`overview.md` (the frontier) and `where-to-beat-baselines-mmllm.md` (the buildable wins).

## A1 — Long-context audio understanding (min→hour)
- [[he2025-audiomarathon]] — minute-scale headline eval; human 87.6 vs best model 70.5; the A1 baseline panel.
- [[ye2026-voicegiraffe]] — hour-scale native eval; only Qwen3.5-Omni-Plus beats humans; sets the E2E/cascaded/LRM axis.
- [[su2025-alm-survey]] · [[luo2026-lalm-survey]] — the LALM architecture/eval taxonomies enumerating A1 baselines.

## A2 — Long-context video/visual understanding
- [[lin2025-vlm-survey-26k]] — where the VLM field spends effort (instruction tuning ≫ long-context ⇒ A2 is under-served).
- [[potatochka-vlm-collection]] · [[junha2024-vlm-list]] — curated VLM lists; the video/long-context entries + baselines.
- [[mmlongbench]] — the A2 headline benchmark (NIAH weak proxy; DocVQA best).

## A3 — Efficiency (token pruning / KV eviction / continuous tokens)
- [[he2025-audiomarathon]] — the pruning (FastV/DART/Frame) × eviction (KNorm/TOVA/SnapKV) study; Frame is the audio-safe pruner.
- [[rouard2025-calm]] — continuous latents + consistency decoding: representation-level cost cut.
- [[audiomlpapers-best]] — encoder/codec canon that sets the token-rate cost origin.
- [[liu2025-lclm-survey]] — the text lineage of every A3 method to port.

## A4 — Positional / context extension for MM
- [[chaichana2026-partial-yarn]] — Partial YaRN + VLAT: modality-decoupled RoPE extension for audio (the cheap A4 lever).
- [[potatochka-vlm-collection]] — VideoRoPE (the video position scheme).
- [[liu2025-lclm-survey]] — RoPE/YaRN/LongRoPE text background.

## A5 — Long-range memory persistence & multi-hop aggregation (the biggest opening)
- [[ye2026-voicegiraffe]] — isolates the gap: Event Tracking ≪ Causal Alignment for models, opposite for humans.
- [[he2025-audiomarathon]] — corroborates via SER/SAR (speaker/entity tracking) human–model gaps + TTS'd RACE multi-hop.
- [[rouard2025-calm]] — the noised-long + clean-short context pattern (a memory-design idea).

## A6 — Representation / connector quality
- [[rouard2025-calm]] — discrete-vs-continuous token choice.
- [[audiomlpapers-feed]] — ORCA: Q-Former connector collapse & the orthogonal-group fix (preserves paralinguistics).
- [[luo2026-lalm-survey]] — end-to-end vs cascaded, discrete vs continuous architecture axes.

## Baseline catalog (what a BASED-MM method must beat)
- **Cascaded caption aggregation ± LRM** (the multimodal "BM25") — [[ye2026-voicegiraffe]], [[cascaded-vs-e2e-inference]].
- **Full-context E2E LALM** — [[ye2026-voicegiraffe]], [[qwen3-omni]].
- **Token pruning** — [[fastv]], [[dart]], Frame ([[he2025-audiomarathon]]).
- **KV eviction** — [[snapkv]], [[h2o]], [[tova]], [[streamingllm]] ([[he2025-audiomarathon]], [[kvpress]]).
- **Position extension** — Partial YaRN ([[chaichana2026-partial-yarn]]).
- **RAG over captions/segments** — [[retrieval-augmentation]].

## Deferred / blocked
- **OpenReview `bA0khxrbTj`** — forum blocked by a browser-verification wall; content not ingestible via fetch.
  A WebSearch synthesis *suggested* it maps to AudioMarathon (already ingested as [[he2025-audiomarathon]]) but
  this is **unverified** (AudioMarathon's own OpenReview id is `i55jA7FSvZ`). Left as an open item in `log.md`;
  re-attempt with an authenticated session or the OpenReview API.

## See Also
- [[overview]] · [[index]] · [[where-to-beat-baselines-mmllm]]
