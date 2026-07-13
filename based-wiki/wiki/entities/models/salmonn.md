---
type: entity
subtype: model
title: "SALMONN"
tags: [model, lalm, audio, connector]
based_role: "A representative LALM used as the testbed for Partial YaRN audio-context extension (A4)."
---

# SALMONN

## Overview
SALMONN (Tang et al., ICLR 2024) is an early general-purpose LALM giving an LLM "hearing" by fusing a speech
encoder (Whisper) and an audio encoder (BEATs) into a text LLM via a Q-Former-style connector, enabling ASR,
audio QA, and audio reasoning.

## Technical Details
- Dual-encoder (speech + general audio) → window-level Q-Former → frozen LLM (Vicuna) with LoRA.
- Short native audio window — the exact bottleneck that [[chaichana2026-partial-yarn]] extends with Partial YaRN.

## Role in BASED
One of the two LALMs (with [[qwen2.5-omni]]/Qwen2-Audio) on which **Partial YaRN + VLAT** demonstrate
training-free audio-context extension (A4). Its Q-Former connector is also relevant to the connector-collapse
issue ([[q-former-connector]]).

## Key References
[[chaichana2026-partial-yarn]] · [[voicegiraffe]]

## See Also
- [[positional-extension]] · [[q-former-connector]] · [[whisper]]
