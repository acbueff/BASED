---
type: entity
subtype: benchmark
title: "VoiceGiraffe"
tags: [benchmark, long-context-audio, memory, multi-hop-reasoning, bilingual]
based_role: "BASED's hour-scale native-recording audio benchmark; isolates the A5 memory opening and the E2E/cascaded/LRM baseline axis."
---

# VoiceGiraffe (benchmark)

## Overview
The first **hour-scale** (avg 55.2 min; 34% > 1 h; 113.1 h; 123 native recordings) bilingual (EN/ZH) audio-QA
benchmark; 1,500 QA in a two-tier taxonomy — Tier-1 perception (Temporal Localization, Semantic Content, Audio
Event, Paralinguistic) and Tier-2 reasoning (Causal Alignment, Event Tracking). Full method in
[[ye2026-voicegiraffe]].

## Technical Details
- Native, un-spliced recordings across sports, e-sports, TV drama, news, podcast (contrast concatenated clips).
- Three inference settings: E2E, cascaded caption aggregation, reasoning-enhanced cascading (captions → LRM).
- Macro-average MCQ accuracy; human reference 70.5.

## Role in BASED
The A5 frontier's cleanest measurement: Event Tracking < Causal Alignment for models, opposite for humans. Only
Qwen3.5-Omni-Plus (76.0) beats humans. The baseline BASED must beat = cascaded + strong LRM.

## Key References
[[ye2026-voicegiraffe]] · [[audiomarathon]]

## See Also
- [[audiomarathon]] · [[blab]] · [[long-range-memory-persistence]]
- [[cascaded-vs-e2e-inference]]
