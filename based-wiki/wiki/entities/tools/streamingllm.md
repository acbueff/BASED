---
type: entity
subtype: tool
title: "StreamingLLM"
tags: [tool, kv-eviction, attention-sinks, streaming]
based_role: "Attention-sink + sliding-window KV baseline (A3) for unbounded streams — relevant to streaming long-audio."
---

# StreamingLLM

## Overview
StreamingLLM (Xiao et al., 2023) keeps a few fixed **attention-sink** tokens plus a sliding window, letting
finite-window LLMs stream indefinitely without collapse.

## Role in BASED
A [[kv-eviction]] baseline especially apt for **streaming** long audio (podcasts/broadcasts). Its blind window,
however, forgets distant events — precisely the [[long-range-memory-persistence]] failure. A BASED method should
beat streaming-window forgetting on Event Tracking. Carry-over from `HASTE/haste-wiki`.

## Key References
[[audiomarathon]] · [[ye2026-voicegiraffe]]

## See Also
- [[snapkv]] · [[h2o]] · [[kv-eviction]] · [[long-range-memory-persistence]]
