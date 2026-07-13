---
type: entity
subtype: model
title: "Whisper"
tags: [model, audio-encoder, asr, front-end]
based_role: "The de facto speech encoder feeding most LALM connectors; its frame rate sets the audio-token cost that A3 attacks."
---

# Whisper

## Overview
Whisper (Radford et al., 2023) is a robust ASR model trained on large-scale weak supervision; its encoder is the
**front-end** for many LALMs (SALMONN, Audio-Flamingo's AF-Whisper, ORCA's Whisper-Large-V3). It also grades
generation (WER/CER) in [[calm]].

## Technical Details
- Encoder–decoder transformer; the encoder produces frame features consumed by the connector → LLM.
- Frame rate (~50 Hz internal, downsampled) drives the ~12.5–25 tokens/s seen at the LLM after the connector.

## Role in BASED
Foundational to the A3 cost story: the encoder's output rate is the origin of the token explosion for long
audio. Whether to keep Whisper-style discrete-friendly features or move to continuous VAE latents ([[calm]]) is
an A6 decision. Canon per [[audiomlpapers-best]].

## Key References
[[audiomlpapers-best]] · [[calm]] · [[audiomarathon]]

## See Also
- [[discrete-vs-continuous-audio-tokens]] · [[q-former-connector]] · [[salmonn]]
