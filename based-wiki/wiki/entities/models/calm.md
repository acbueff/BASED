---
type: entity
subtype: model
title: "CALM / Pocket TTS"
aliases: [CALM, Pocket TTS]
tags: [model, audio-generation, continuous-latents, consistency]
based_role: "The continuous-latent audio LM system (A6/A3 proof that representation choice changes the long-context cost curve)."
---

# CALM / Pocket TTS

## Overview
CALM (Kyutai) is the continuous-latent autoregressive audio LM described in [[rouard2025-calm]]. **Pocket
TTS** is its distilled 100M product: a text-to-speech model that runs faster than real time on a laptop CPU.

## Technical Details
- Backbone sizes 300M (TTS) → 1.35B (music) → 2.2B (speech continuation); consistency sampler head 10M–601M.
- VAE latents (32-dim speech, 96–128-dim music) replace RVQ codebooks; one-step consistency decoding.
- Pocket TTS = 6-layer student backbone distilled from a 24-layer teacher (latent distillation, CFG α=1.5).

## Role in BASED
Concrete evidence for the A6/A3 thesis that continuous tokens beat discrete on the quality–compute front. A
BASED long-audio *understanding* model on continuous latents is the open hypothesis
([[discrete-vs-continuous-audio-tokens]]).

## Key References
[[rouard2025-calm]] · [[audiomlpapers-best]]

## See Also
- [[consistency-models-audio]] · [[discrete-vs-continuous-audio-tokens]]
