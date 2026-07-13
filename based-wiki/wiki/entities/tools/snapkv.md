---
type: entity
subtype: tool
title: "SnapKV"
tags: [tool, kv-eviction, efficiency]
based_role: "The strongest attention-clustering KV-eviction baseline (A3); preserves local coherence via cumulative attention + 1D pooling."
---

# SnapKV

## Overview
SnapKV (Li et al., NeurIPS 2024) compresses the KV cache by keeping high-attention tokens **and their
neighbors** via cumulative-attention scoring + 1D pooling-based clustering — preserving local semantic coherence.

## Role in BASED
The best-behaved [[kv-eviction]] baseline in [[audiomarathon]] and a standard target across the field. A BASED
audio/temporally-aware eviction policy must beat SnapKV on the accuracy–memory front for long audio. Also a
carry-over from the text wiki (`HASTE/haste-wiki`).

## Key References
[[audiomarathon]] · [[ye2026-voicegiraffe]]

## See Also
- [[streamingllm]] · [[h2o]] · [[tova]] · [[kv-eviction]]
