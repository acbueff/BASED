---
type: entity
subtype: dataset
title: "LibriSpeech-long"
tags: [dataset, asr, long-audio, speech]
based_role: "The long-form ASR source in AudioMarathon (concatenated same-speaker/chapter clips) — the A1 long-ASR test corpus."
---

# LibriSpeech-long

## Overview
A long-form ASR corpus built by concatenating multiple short same-speaker/same-chapter LibriSpeech clips into
continuous long audio (Park et al., 2024), used for the ASR (WAR) task in [[audiomarathon]].

## Role in BASED
Provides the long-context ASR evaluation where token pruning most visibly breaks (every phoneme matters) — the
A3 stress point. Base LibriSpeech (~1,000 h public-domain audiobooks) is the short-clip source.

## Key References
[[audiomarathon]]

## See Also
- [[audio-token-pruning]] · [[whisper]] · [[audiomarathon]]
