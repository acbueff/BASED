---
type: concept
title: "Video / Multimodal Rotary Position Embedding"
aliases: [VideoRoPE, TMRoPE, spatio-temporal RoPE]
tags: [position-extrapolation, rope, video, vision]
key_papers: [potatochka-vlm-collection, chaichana2026-partial-yarn, lin2025-vlm-survey-26k]
based_role: "The A4/A2 lever for long video: position schemes that encode time × space so a VLM can index events across a long stream."
---

# Video / Multimodal Rotary Position Embedding

## Definition
Extensions of RoPE that assign positions across **spatial** (H×W patch) and **temporal** (frame) axes for
video/multimodal tokens, so attention can generalize across long video and keep audio/video aligned.

## Intuition
Flattening video to a 1-D token stream throws away the 2-D+time structure; a well-designed multi-axis RoPE lets
the model extrapolate to more frames and localize events in time — the visual analogue of extending an audio
window ([[positional-extension]]).

## Variants
- **VideoRoPE** (2502.05173, [[potatochka-vlm-collection]]): studies what makes a good video rotary position
  embedding (frequency allocation across time vs. space; long-video extrapolation).
- **TMRoPE** (Qwen2.5-Omni, [[qwen2.5-omni]]): temporally-aligned multimodal RoPE synchronizing audio–video
  timestamps.
- **Partial-YaRN-style decoupling** ([[chaichana2026-partial-yarn]]): rescale visual positions only, preserving
  the text backbone — a direct A2 port of the audio result.

## Role in BASED
For an A2 long-video method, the position scheme decides whether the model can attend across thousands of frames
without collapse. Combine with [[visual-token-reduction]] (fewer tokens) and memory (A5) to reach hour-scale
video. Underexplored relative to the crowded instruction-tuning literature ([[lin2025-vlm-survey-26k]]), so a
strong long-video position + memory design is differentiated.

## Key Papers
[[potatochka-vlm-collection]] (VideoRoPE) · [[chaichana2026-partial-yarn]] · [[lin2025-vlm-survey-26k]]

## See Also
- [[positional-extension]] — the audio/text sibling
- [[visual-token-reduction]] · [[mmlongbench]]
- [[qwen2.5-omni]] — TMRoPE
