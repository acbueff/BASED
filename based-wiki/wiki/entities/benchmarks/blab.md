---
type: entity
subtype: benchmark
title: "BLAB (Brutally Long Audio Bench)"
tags: [benchmark, long-context-audio, speech]
based_role: "A long (~51 min) but speech-only audio benchmark — the closest prior long-audio point to VoiceGiraffe, but single-domain."
---

# BLAB — Brutally Long Audio Bench

## Overview
BLAB (Ahia et al., 2025) extends audio evaluation to ~**51 minutes** average, but is **speech-centric** (no
sound/music) and single-domain — the longest prior benchmark before hour-scale multi-domain VoiceGiraffe.

## Technical Details
- Long-form speech tasks; no cross-domain acoustic understanding or multi-hop temporal reasoning.
- Positioned by [[voicegiraffe]] as long-but-narrow.

## Role in BASED
Shows that "long" alone is insufficient — BASED targets long **and** multi-domain **and** multi-hop. A useful
speech-only long-context stress test.

## Key References
[[voicegiraffe]] · [[audiomarathon]]

## See Also
- [[voicegiraffe]] · [[audiomarathon]] · [[long-range-memory-persistence]]
