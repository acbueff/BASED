---
type: entity
subtype: model
title: "Phi-4-Multimodal"
tags: [model, lalm, mllm, mixture-of-loras, audio]
based_role: "A compact frozen-LLM + Mixture-of-LoRAs MLLM; an A1/A3 efficiency baseline and an example of modality-decoupled adaptation."
---

# Phi-4-Multimodal

## Overview
Phi-4-Multimodal (Microsoft) extends Phi-4-Mini to text + vision + speech/audio. Its signature is
**Mixture-of-LoRAs**: the base LLM is **frozen**, and modality-specific LoRA adapters + a router enable
multimodal reasoning without cross-modal interference.

## Technical Details
- Frozen base + per-modality LoRA experts (vision+language, vision+speech, speech-only).
- Encoding: 12.5 tokens/s, up to ~30 min / 22,500 audio tokens ([[audiomarathon]] App. C).
- On [[audiomarathon]] it is pruning-sensitive (attention-based pruning collapses its ASR).

## Role in BASED
An A3 efficiency testbed and an example of **frozen-backbone + modality adapters** — a cheap adaptation pattern
BASED could reuse (echoes HASTE's LoRA-reader). Its modality decoupling parallels Partial YaRN's positional
decoupling ([[positional-extension]]).

## Key References
[[audiomarathon]] · [[voicegiraffe]]

## See Also
- [[qwen2.5-omni]] · [[audio-token-pruning]] · [[positional-extension]]
