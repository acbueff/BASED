---
type: concept
title: "Multi-Hop Reasoning over Long Audio/Video"
aliases: [multi-hop AQA, cross-segment reasoning, evidence aggregation]
tags: [multi-hop-reasoning, long-context-audio, evaluation]
key_papers: [ye2026-voicegiraffe, he2025-audiomarathon]
based_role: "The A5 task family where oracle ≫ single-pass baselines — answers require aggregating evidence across non-contiguous segments."
---

# Multi-Hop Reasoning over Long Audio/Video

## Definition
Answering questions that require **connecting ≥2 pieces of evidence from non-contiguous segments** of a long
stream — e.g., causal chains, counting, cross-segment comparison — rather than reading one localized span.

## Intuition
This is the multimodal analogue of text multi-hop QA (HotpotQA/MuSiQue), which BASED's prior-art identified as
an OPENING (single-pass retrieval misses the 2nd-hop paragraph 47–81% of the time). In audio/video the hops are
separated by *minutes to hours*, and the evidence must first be perceived (not just retrieved as text).

## Task instances
- **[[voicegiraffe]] Tier-2**: *Causal Alignment* (reconstruct causal chains from distributed cues) and *Event
  Tracking* (aggregate sparse events; the memory-heavy variant → [[long-range-memory-persistence]]). Evidence
  from 2–4 non-contiguous segments spanning tens of minutes.
- **[[audiomarathon]]**: an audio-transcribed RACE (multi-hop reading comprehension) plus SER/entity tasks that
  demand cross-span integration.

## Role in BASED
Multi-hop is where a single-pass baseline (one E2E pass, or one caption→LLM pass) structurally fails, so an
iterative/agentic or memory-augmented method can beat it — the classic oracle-vs-baseline opening. A BASED
method that beats **reasoning-enhanced cascading** on multi-hop (not just raw E2E) is a hard-rule win. Watch the
asymmetry: current LALMs handle causal (salient-cue) multi-hop better than event-tracking (memory) multi-hop.

## Key Papers
[[voicegiraffe]] · [[audiomarathon]]

## See Also
- [[long-range-memory-persistence]] — the memory-limited sub-case
- [[cascaded-vs-e2e-inference]] · [[retrieval-augmentation]]
