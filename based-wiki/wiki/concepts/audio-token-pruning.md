---
type: concept
title: "Audio Token Pruning"
aliases: [audio token dropping, prefill token reduction, Frame pruning]
tags: [efficiency, token-selection, long-context-audio]
key_papers: [he2025-audiomarathon, calm, ye2026-voicegiraffe]
based_role: "The A3 lever for long audio: cut the ~7,500 tokens/5-min prefill without breaking temporal cues — a Pareto win here satisfies the hard rule."
---

# Audio Token Pruning

## Definition
Discarding a subset of audio tokens (usually at prefill, at a shallow decoder layer) to reduce the quadratic
attention cost of long audio, keeping the tokens that matter for the task.

## Intuition
Audio encoders emit ~12.5–25 tokens/s, so minutes → thousands of tokens (A3). But audio redundancy is
**temporal continuity**, not the spatial/semantic redundancy of vision. So policies that work for vision tokens
mis-fire on audio: attention-based pruning removes brief phonetic cues and rare transient events.

## Variants ([[audiomarathon]])
- **Random** — uniform drop (lower bound).
- **FastV** — remove low-attention tokens (vision-origin); on audio, deletes high-frequency words → ASR
  collapse (FastV@20% deleted "the" 451×).
- **DART** — redundancy-guided (drop tokens similar to others); discards rare temporal segments.
- **Frame (audio-tailored)** — time-aligned uniform subsampling that preserves coverage of short/rare events;
  the safe default for speech, best on the accuracy–latency Pareto front.

## Formal sketch
Given tokens $\{t_i\}$ with scores $s_i$ and keep-ratio $\rho$, keep $\text{top-}\rho$ by $s$ (FastV: $s_i$ =
attention mass; DART: $s_i$ = −redundancy; Frame: $s_i$ = uniform-in-time stride). Applied at layer 2 (shallow
layers have balanced attention; modality tokens not yet integrated).

## Role in BASED
A time-structured, task-aware audio pruner that beats Frame/SnapKV on the accuracy–latency front is a direct A3
win. Cutting to 10% tokens gave 1.8× speedup with modest loss on Qwen2.5-Omni-3B — headroom exists. Combine
with [[positional-extension]] (extend the window *and* prune) and with continuous tokens
([[discrete-vs-continuous-audio-tokens]]).

## Key Papers
[[audiomarathon]] · [[calm]] · [[voicegiraffe]]

## See Also
- [[kv-eviction]] — the decode-stage counterpart
- [[visual-token-reduction]] — the vision analogue
- [[fastv]] · [[dart]]
