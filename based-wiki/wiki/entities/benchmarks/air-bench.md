---
type: entity
subtype: benchmark
title: "AIR-Bench"
tags: [benchmark, audio-language, generative-comprehension, short-context]
based_role: "A tri-modal (speech/sound/music) generative-comprehension audio benchmark (~35s) — a short-context baseline reference."
---

# AIR-Bench (benchmark)

## Overview
AIR-Bench benchmarks large audio-language models via **generative comprehension** across speech, sound, and
music (~35 s average, ~21k items), with foundation and chat tracks.

## Technical Details
- Generative (open-ended) scoring in addition to MCQ-style; tri-modal coverage.
- A short-context predecessor referenced by [[audiomarathon]] and [[voicegiraffe]].

## Role in BASED
Short-context baseline; useful for sanity-checking a BASED model's base audio competence before testing
long-context wins. Not a frontier itself.

## Key References
[[audiomarathon]] · [[voicegiraffe]] · [[su2025-alm-survey]]

## See Also
- [[mmau]] · [[audiobench]] · [[audiomarathon]]
