---
type: concept
title: "Long-Range Memory Persistence (Event Tracking)"
aliases: [episodic memory, event tracking, sparse-state memory]
tags: [long-context-audio, memory, evaluation]
key_papers: [ye2026-voicegiraffe, he2025-audiomarathon, calm]
based_role: "The BASED A5 frontier — the single cleanest 'oracle ≫ baseline' opening: humans beat models at tracking sparse events over hours; models don't."
---

# Long-Range Memory Persistence (Event Tracking)

## Definition
The ability to **retain and retrieve sparse event states** distributed across a long stream — e.g., "how many
times did X occur?", "which event never happened?" — as opposed to reasoning over a few salient, co-located cues
(causal alignment).

## Intuition
Reasoning over salient cues only needs to *localize* a small region. Event tracking needs the model to
*continuously maintain* a running memory of sparse, often implicit events across the whole hour — a fundamentally
harder demand on the context mechanism.

## The measured gap ([[voicegiraffe]])
- Models score **4–20%** (proprietary) to **38%** (open) *lower* on **Event Tracking** than **Causal
  Alignment**. Humans score **8.9% higher** on Event Tracking.
- Interpretation: current LALMs reconstruct causal relations from salient semantic cues, but **fail to persist
  and aggregate sparse event states** over hour-scale context. Reasoning-enhanced cascading partially
  compensates (a strong LRM acts as external memory over the caption timeline), but only indirectly.
- [[audiomarathon]] corroborates: entity/speaker-tracking tasks (SER/SAR) show the largest human–model gaps.

## Role in BASED
This is the frontier most likely to yield a *practitioner-beating* method (A5). A design that gives an MLLM an
explicit **persistent episodic memory** — write sparse events as they occur, retrieve them at query time —
and beats reasoning-enhanced cascading on Event Tracking would satisfy the hard rule on tasks people actually
use (meetings, podcasts, broadcasts). Candidate mechanisms: streaming memory tokens, retrieval over a learned
event store, coarse-noised-long + clean-short state (the [[calm]] pattern).

## Key Papers
[[voicegiraffe]] · [[audiomarathon]] · [[calm]]

## See Also
- [[multi-hop-audio-reasoning]] · [[cascaded-vs-e2e-inference]]
- [[where-to-beat-baselines-mmllm]] — the buildable-win synthesis
