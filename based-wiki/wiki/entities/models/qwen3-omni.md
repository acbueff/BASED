---
type: entity
subtype: model
title: "Qwen3-Omni / Qwen3.5-Omni"
aliases: [Qwen3-Omni, Qwen3.5-Omni-Plus, Qwen3.5-Omni-Flash]
tags: [model, lalm, omni, long-context, audio, video]
based_role: "The current E2E long-audio leader — Qwen3.5-Omni-Plus (256K context) is the only model to beat humans on VoiceGiraffe; the A1 ceiling to beat."
---

# Qwen3-Omni / Qwen3.5-Omni

## Overview
The successor omni family. **Qwen3.5-Omni-Plus** supports a **256K-token context** and is the **only** model to
surpass the human reference on [[voicegiraffe]] (76.0 E2E vs 70.5 human). Qwen3-Omni (30B, A3B active MoE) and
Qwen3.5-Omni-Flash are also strong.

## Technical Details
- Native hour-scale E2E audio understanding (unlike models that must fall back to cascading).
- MoE variants (30B total / 3B active) for efficiency; "thinking" mode variants.
- Used both as an E2E model and as the captioner in [[voicegiraffe]]'s construction pipeline.

## Role in BASED
The A1 SOTA ceiling. A BASED method's win must be argued *relative to native long-context models like this* —
either beating them directly, or beating the cascaded+LRM baseline in the regime where they still degrade
(duration scaling, Event Tracking). Being closed/large, it is a target to beat with a smaller, sharper method.

## Key References
[[voicegiraffe]] · [[luo2026-lalm-survey]]

## See Also
- [[qwen2.5-omni]] · [[cascaded-vs-e2e-inference]] · [[long-range-memory-persistence]]
