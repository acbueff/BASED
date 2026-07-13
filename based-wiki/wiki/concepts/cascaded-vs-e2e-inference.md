---
type: concept
title: "Cascaded vs. End-to-End Inference for Long MM Context"
aliases: [cascaded caption aggregation, E2E audio inference, reasoning-enhanced cascading]
tags: [long-context-audio, baseline, inference]
key_papers: [ye2026-voicegiraffe, he2025-audiomarathon, luo2026-lalm-survey]
based_role: "The core baseline axis BASED must beat — cascaded caption aggregation (± external LRM) is the multimodal 'BM25': cheap and embarrassingly strong."
---

# Cascaded vs. End-to-End Inference for Long MM Context

## Definition
Two ways to answer a query over long audio/video with an MLLM. **End-to-End (E2E)**: feed the raw modality
tokens + query directly to a native long-context MLLM. **Cascaded caption aggregation**: convert the stream to
temporally-ordered, windowed **text captions**, concatenate them, and let a text LLM reason over the compact
transcript. **Reasoning-enhanced cascading** adds a strong external **LRM** on top of the captions.

## Intuition
E2E preserves fine acoustic/visual cues (prosody, timing, sound events) but a weak model *dilutes* over
thousands of tokens. Cascading turns perception into a text problem — scalable and stable — but imposes an
**information bottleneck**: anything the captioner omits/hallucinates cannot be recovered downstream (fatal for
paralinguistics, exact timing, subtle sound discrimination).

## Formal sketch
E2E: $\hat a = M(\text{enc}(x_{1:T}), q)$ over $T$ modality tokens (attention cost $O(T^2)$).
Cascaded: partition into windows $w_1,\dots,w_n$; $c_i=\text{Cap}(w_i)$; $\hat a = \text{LLM}(c_1\Vert\cdots\Vert c_n, q)$.
Reasoning-enhanced: $\hat a = \text{LRM}(c_1\Vert\cdots\Vert c_n, q)$.

## Variants / findings ([[voicegiraffe]])
- **Model-dependent optimum**: strong native models gain from E2E (Qwen3.5-Omni-Plus +9.8 over cascaded);
  overwhelmed models lose badly on E2E (Gemini-3.1-Pro −34.6).
- **LRM cascading**: lifts open-source avg 37.2→55.4 but *degrades* strong proprietary models (LRM becomes the
  bottleneck; effect asymmetric by LRM choice).
- **Fine perception favors E2E; long-range semantic aggregation favors captions.**

## Role in BASED
This is the baseline BASED's hard rule points at. A method that only matches cascaded+LRM does **not** count.
The buildable win is where cascading's bottleneck bites (Temporal Localization, Paralinguistic, Audio Event) —
i.e., **E2E-with-memory** that keeps fine cues *and* aggregates over hours (A1/A5). See
[[where-to-beat-baselines-mmllm]].

## Key Papers
[[voicegiraffe]] · [[audiomarathon]] · [[luo2026-lalm-survey]]

## See Also
- [[long-range-memory-persistence]] · [[multi-hop-audio-reasoning]]
- [[retrieval-augmentation]] · [[overview]]
