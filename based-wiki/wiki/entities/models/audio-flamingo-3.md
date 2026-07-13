---
type: entity
subtype: model
title: "Audio Flamingo 2 / 3"
aliases: [Audio-Flamingo-2, Audio-Flamingo-3, AF2, AF3]
tags: [model, lalm, long-audio, audio]
based_role: "Open LALMs explicitly targeting long-audio understanding (AF2: 30s–5min; AF3: up to 10min) — direct A1 baselines and design references."
---

# Audio Flamingo 2 / 3

## Overview
NVIDIA-led open LALMs designed for **long-audio understanding** and expert reasoning. AF2 handles 30 s–5 min via
the AF-CLAP encoder + AudioSkills reasoning data + 3-stage curriculum; AF3 adds the **AF-Whisper** unified
encoder (speech + sound + music), on-demand chain-of-thought, multi-turn multi-audio dialogue, and long audio up
to 10 min plus speech-to-speech.

## Technical Details
- AF-CLAP / AF-Whisper unified audio encoders; curriculum with a long-audio fine-tuning stage.
- On [[audiomarathon]], AF3 = 63.0 avg (strong on ER 54.3, SAR 40.7); on [[voicegiraffe]] it is a mid-tier
  open model whose captions benefit greatly from LRM cascading.

## Role in BASED
A key open A1 baseline and a design reference for *how* long-audio curricula and unified encoders are built —
useful when scoping a BASED long-audio training recipe. Beat AF3 on hour-scale [[voicegiraffe]] Event Tracking.

## Key References
[[audiomarathon]] · [[voicegiraffe]]

## See Also
- [[qwen2.5-omni]] · [[whisper]] · [[long-range-memory-persistence]]
