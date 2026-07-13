---
type: entity
subtype: tool
title: "H2O (Heavy-Hitter Oracle)"
tags: [tool, kv-eviction, heavy-hitter, efficiency]
based_role: "Heavy-hitter + recent-token KV-eviction baseline (A3)."
---

# H2O — Heavy-Hitter Oracle

## Overview
H2O (Zhang et al., 2023) evicts all but **heavy-hitter** (high accumulated attention) tokens plus recent tokens,
a training-free KV-cache policy.

## Role in BASED
A [[kv-eviction]] baseline; on audio its attention-mass heuristic shares FastV's risk of dropping temporally
unique cues. Carry-over from `HASTE/haste-wiki`.

## Key References
[[audiomarathon]]

## See Also
- [[snapkv]] · [[streamingllm]] · [[tova]] · [[kv-eviction]]
