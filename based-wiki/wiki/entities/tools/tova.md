---
type: entity
subtype: tool
title: "TOVA / KNorm"
aliases: [TOVA, KNorm]
tags: [tool, kv-eviction, efficiency]
based_role: "Simple KV-eviction baselines (A3): TOVA (least attention from latest query) and KNorm (smallest key L2 norm)."
---

# TOVA / KNorm

## Overview
**TOVA** (Oren et al., 2024) greedily drops the token with least attention from the latest query (heads
averaged). **KNorm** (Devoto et al., 2024) evicts tokens with the smallest key L2 norm (low norm ⇒ low
contribution). Both are cheap, training-free KV-eviction policies.

## Role in BASED
Lightweight [[kv-eviction]] baselines evaluated on [[audiomarathon]] at 30/60/90% compression. Useful lower/mid
references for a BASED audio-aware eviction policy.

## Key References
[[audiomarathon]]

## See Also
- [[snapkv]] · [[h2o]] · [[streamingllm]] · [[kv-eviction]]
