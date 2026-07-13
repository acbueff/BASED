---
type: entity
subtype: tool
title: "kvpress"
tags: [tool, kv-eviction, library, efficiency]
based_role: "NVIDIA's KV-cache compression library used to run the KV-eviction sweeps — a ready harness for BASED's A3 baselines."
---

# kvpress

## Overview
kvpress (NVIDIA, github.com/NVIDIA/kvpress) is a library of KV-cache compression/eviction methods used by
[[audiomarathon]] to run its decode-stage eviction experiments (Random/KNorm/TOVA/SnapKV) at fixed ratios.

## Role in BASED
A drop-in harness for the A3 KV-eviction baseline panel — reuse it to benchmark a BASED eviction policy against
the standard set without re-implementing each method.

## Key References
[[audiomarathon]]

## See Also
- [[snapkv]] · [[tova]] · [[h2o]] · [[kv-eviction]]
