---
type: entity
subtype: dataset
title: "RACE (audio-transcribed)"
tags: [dataset, multi-hop-reasoning, reading-comprehension, speech]
based_role: "AudioMarathon's multi-hop reasoning source — RACE reading comprehension rendered to speech via TTS (A5)."
---

# RACE (audio-transcribed)

## Overview
RACE (Lai et al., 2017) is a large reading-comprehension dataset from English exams (~28k passages, ~100k
questions). [[audiomarathon]] renders it to speech (Kokoro-82M TTS), turning multi-hop text reasoning into a
long-form **listening** comprehension task.

## Role in BASED
The A5 multi-hop probe in AudioMarathon — tests reasoning + memory over long spoken narratives. Contrast
[[voicegiraffe]]'s natively-recorded multi-hop (not TTS'd), which is more realistic.

## Key References
[[audiomarathon]]

## See Also
- [[multi-hop-audio-reasoning]] · [[voicegiraffe]]
