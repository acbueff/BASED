---
type: entity
subtype: benchmark
title: "MMAU / MMAR"
aliases: [MMAU, MMAR]
tags: [benchmark, audio-language, reasoning, short-context]
based_role: "Short-clip audio reasoning benchmarks (10–20s) — the saturated/near-WALL baselines that long-audio benchmarks extend beyond."
---

# MMAU / MMAR (benchmark)

## Overview
**MMAU** (Massive Multi-task Audio Understanding, ~10 s clips, 10k QA) and **MMAR** (deep reasoning across
speech/audio/music, ~20 s, multi-hop) are the reference **short-context** audio reasoning benchmarks covering
speech + sound + music with instruction-following.

## Technical Details
- Second-level clips; MMAR adds multi-hop reasoning within a single short scene.
- Widely used to report audio reasoning; both [[audiomarathon]] and [[voicegiraffe]] position against them as
  the short-context predecessors.

## Role in BASED
The short-context baseline / WALL reference: strong models already do well here, so a BASED win must be at the
minute/hour scale ([[audiomarathon]], [[voicegiraffe]]), not on MMAU/MMAR.

## Key References
[[audiomarathon]] · [[voicegiraffe]] · [[su2025-alm-survey]]

## See Also
- [[air-bench]] · [[audiobench]] · [[audiomarathon]]
