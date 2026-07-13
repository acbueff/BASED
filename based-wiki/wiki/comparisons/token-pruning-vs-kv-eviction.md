---
type: comparison
title: "Token Pruning vs. KV-Cache Eviction for Long Audio"
items_compared: [audio-token-pruning, kv-eviction, fastv, dart, snapkv, tova, h2o, streamingllm]
tags: [efficiency, token-selection, kv-cache]
---

# Token Pruning vs. KV-Cache Eviction for Long Audio

## Overview
Two complementary A3 levers studied side-by-side in [[audiomarathon]]: **token pruning** removes tokens at the
**prefill** stage (before/at shallow layers); **KV eviction** drops cache entries at the **decode** stage. They
compose (prune the prompt, then evict during generation).

## Comparison Table
| Axis | Token pruning | KV-cache eviction |
|------|---------------|-------------------|
| Stage | Prefill (layer ~2) | Decode |
| Saves | Prefill compute (attention over fewer tokens) | KV memory + decode latency |
| Methods | Random, [[fastv]], [[dart]], **Frame** | Random, KNorm/[[tova]], [[h2o]], [[snapkv]], [[streamingllm]] |
| Signal | attention mass / redundancy / time-stride | key norm / attention from latest query / heavy-hitter |
| Audio failure mode | attention/redundancy pruning deletes phonetic cues → ASR collapse | attention-mass eviction disrupts temporal coherence |
| Safe default (audio) | **Frame** (time-aligned) | **SnapKV** (neighbor-preserving) |

## Detailed Analysis
- Both inherit from vision/text and both mis-handle audio's **temporal continuity** unless made time-aware.
- Pruning gives the bigger prefill win for very long prompts; eviction gives the memory win during long decode.
- [[audiomarathon]]: cutting to 10% tokens → 1.8× speedup; Frame dominates the pruning Pareto; SnapKV is the
  best-behaved eviction policy; aggressive eviction hurts ASR most.

## BASED Implications
A BASED A3 contribution should be **temporally-aware** and ideally **span both stages** (prune prefill + evict
decode) to dominate the accuracy–cost frontier vs Frame + SnapKV. Use [[kvpress]] for the eviction baselines.

## See Also
- [[audio-token-pruning]] · [[kv-eviction]] · [[efficiency-for-long-mm-context]]
- [[visual-token-reduction]] (why vision policies differ)
