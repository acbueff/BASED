---
type: entity
subtype: model
title: "Qwen2.5-Omni"
aliases: [Qwen2.5-Omni-3B, Qwen2.5-Omni-7B]
tags: [model, lalm, omni, backbone, audio, video]
based_role: "The strongest open LALM on AudioMarathon (7B = 70.5 avg) and a default A1/A3 baseline; introduces TMRoPE and the Thinker–Talker architecture."
---

# Qwen2.5-Omni

## Overview
An end-to-end omni-modal model (text, image, audio, video in; text + speech out) from the Qwen team, with a
streaming-friendly design. On [[audiomarathon]] the 7B is the **best open model (70.5 avg)**; the 3B is a common
efficiency testbed (it *benefits* from light token pruning).

## Technical Details
- **TMRoPE** (Temporally-aligned Multimodal RoPE): synchronizes audio–video timestamps — an A4 position scheme
  ([[positional-extension]], [[video-rope]]).
- **Thinker–Talker**: Thinker generates text; Talker generates audio tokens from Thinker hidden states, avoiding
  text↔speech interference.
- Block-level processing + sliding-window DiT to cut streaming latency.
- Encoding granularity: ~25 tokens/s, up to ~21 min / 32K audio tokens ([[audiomarathon]] App. C).

## Role in BASED
Primary open A1 baseline for long audio and the A3 token-pruning/KV-eviction testbed. Its successor
[[qwen3-omni]] / Qwen3.5-Omni-Plus (256K context) is the E2E leader on [[voicegiraffe]]. Any BASED long-audio
method should report deltas vs. Qwen2.5/3-Omni.

## Key References
[[audiomarathon]] · [[voicegiraffe]] · [[luo2026-lalm-survey]]

## See Also
- [[qwen3-omni]] · [[phi-4-multimodal]] · [[audio-flamingo-3]]
- [[positional-extension]] · [[audio-token-pruning]]
