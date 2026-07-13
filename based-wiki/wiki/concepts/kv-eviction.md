---
type: concept
title: "KV-Cache Eviction (Long MM Context)"
aliases: [KV cache compression, cache eviction, decode-stage compression]
tags: [efficiency, kv-cache, long-context-audio]
key_papers: [he2025-audiomarathon, ye2026-voicegiraffe]
based_role: "The A3 decode-stage lever: shrink the KV cache for long audio/video without disrupting temporal coherence."
---

# KV-Cache Eviction (Long MM Context)

## Definition
Dropping (or merging) key/value cache entries during decoding to bound memory/latency for long contexts, while
retaining the entries that carry the answer.

## Intuition
The KV cache grows linearly with context; for hour-scale audio it dominates memory. Eviction keeps a budget of
"important" entries. But — as with pruning — audio's temporal dependencies mean aggressive eviction disrupts
coherence (especially ASR, where every phoneme matters).

## Variants ([[audiomarathon]], ported from text)
- **Random** — uniform eviction (lower bound).
- **KNorm** — evict by smallest key L2 norm (low norm ⇒ low attention contribution).
- **TOVA** — greedily drop tokens with least attention from the latest query (attention averaged over heads).
- **SnapKV** — keep high-attention tokens + neighbors via cumulative-attention scoring + 1D pooling
  (preserves local semantic coherence). → [[snapkv]]
- **StreamingLLM** — fixed attention sinks + sliding window for unbounded streams. → [[streamingllm]]
- **H2O** — heavy-hitter + recent tokens. → [[h2o]]

## Formal sketch
Maintain budget $B$; at each step keep $\arg\text{top-}B$ entries by score $s$ (KNorm: $-\lVert k\rVert_2$;
TOVA/H2O/SnapKV: attention-derived). Compression ratios studied: 30/60/90%.

## Role in BASED
KV eviction is a standard A3 baseline; BASED must beat it on the accuracy–memory front for *long audio/video*.
Evidence: eviction cuts peak prefill memory but audio coherence degrades faster than in vision — an
audio/temporally-aware eviction policy is an open, buildable niche. Compose with [[audio-token-pruning]]
(prefill) for end-to-end savings.

## Key Papers
[[audiomarathon]] · [[voicegiraffe]]

## See Also
- [[audio-token-pruning]] — prefill counterpart
- [[snapkv]] · [[streamingllm]] · [[h2o]] · [[tova]]
- [[kvpress]]
