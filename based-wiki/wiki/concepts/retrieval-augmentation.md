---
type: concept
title: "Retrieval Augmentation for Long MM Context"
aliases: [MM-RAG, clip retrieval, caption retrieval]
tags: [retrieval-augmentation, long-context-audio, baseline]
key_papers: [ye2026-voicegiraffe, liu2025-lclm-survey]
based_role: "A baseline family (A1/A2) — retrieve relevant clips/captions then answer; cheap but misses cross-segment multi-hop evidence (the A5 opening)."
---

# Retrieval Augmentation for Long MM Context

## Definition
Instead of feeding the whole stream, **retrieve** the segments/captions most relevant to the query and answer
from those — the multimodal analogue of text RAG (and the sibling of cascaded caption aggregation).

## Intuition
Retrieval sidesteps the quadratic cost of full context by narrowing to a few windows. It is strong for
single-hop, localizable questions but structurally weak for multi-hop/aggregation: a single retrieval pass
misses the 2nd-hop evidence and cannot count sparse events across the whole stream.

## Relation to the baselines
- **Cascaded caption aggregation** ([[cascaded-vs-e2e-inference]]) is retrieval's cousin: it keeps *all*
  captions (no retrieval filter) and lets the LLM aggregate — trading retrieval's recall risk for context length.
- **RAG over captions/segments** filters first, then answers — cheaper, but recall-limited on multi-hop.

## Role in BASED
Retrieval is a baseline to beat, not a destination. BASED's prior-art (text) found single-pass retrieval misses
the 2nd-hop answer 47–81% of the time — the OPENING. On MM, the same logic predicts retrieval fails on
[[voicegiraffe]] Event Tracking / [[multi-hop-audio-reasoning]]. A BASED method that beats retrieval *and*
cascaded+LRM on multi-hop is the target. Note: for pure-text retrieval baselines (BM25/dense/reranker), defer
to `HASTE/haste-wiki`; here retrieval is over audio/visual segments or their captions.

## Key Papers
[[ye2026-voicegiraffe]] · [[liu2025-lclm-survey]]

## See Also
- [[cascaded-vs-e2e-inference]] · [[multi-hop-audio-reasoning]]
- [[long-range-memory-persistence]]
