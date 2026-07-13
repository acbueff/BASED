---
type: concept
title: "Q-Former / Connector Modules in MLLMs"
aliases: [Querying Transformer, connector collapse, modality bridge, resampler]
tags: [representation, connector, audio-language, vision-language]
key_papers: [audiomlpapers-feed, junha2024-vlm-list, luo2026-lalm-survey]
based_role: "The A6 lever: the module bridging encoder→LLM is a cheap, high-leverage place to fix long-context cue loss (connector collapse)."
---

# Q-Former / Connector Modules in MLLMs

## Definition
The module that compresses a (speech/vision) encoder's variable-length output into a fixed set of tokens the LLM
reads — commonly a **Querying Transformer (Q-Former)** with learnable query vectors, or a linear/MLP projector,
or a Perceiver-style resampler.

## Intuition
The connector is a bottleneck by design (many encoder frames → few LLM tokens), so it both **saves tokens**
(good for A3) and **risks discarding information** (bad for A6). In audio, that lost information is exactly the
paralinguistic cues (speaker identity, prosody, pitch) that long-audio benchmarks show models fail on.

## The failure mode: connector collapse (ORCA, [[audiomlpapers-feed]])
Q-Former query outputs can **collapse to a single direction**, making different speakers produce nearly
identical outputs — paralinguistic cues are lost in compression. **ORCA** fixes this by partitioning queries
into $G$ groups with per-group encoder-layer mixtures and enforcing **inter-group orthogonality**, yielding
+26.4 pts on SAKURA multi-hop (75.2%, beating an 8B model), 12× less query redundancy, 75× more cross-speaker
variance — at no extra compute.

## Formal sketch
Queries $\{q_j\}$ partitioned into groups $\{G_g\}$; loss = language-modeling loss + geometric regularizer
$\mathcal L_{\text{inter}}$ (push group-mean vectors apart) + $\mathcal L_{\text{intra}}$ (diversity within
group). No attribute labels needed.

## Role in BASED
A cheap A6 win with A5 payoff: a connector that *preserves* diverse acoustic subspaces directly attacks the
paralinguistic/pitch failures in [[voicegiraffe]] and the speaker-tracking failures in [[audiomarathon]] — and
does so without scaling the model. A strong long-context BASED method should co-design the connector, not just
the LLM's attention.

## Key Papers
[[audiomlpapers-feed]] (ORCA) · [[luo2026-lalm-survey]] · [[junha2024-vlm-list]]

## See Also
- [[discrete-vs-continuous-audio-tokens]] · [[audio-token-pruning]]
- [[voicegiraffe]] — where connector-lost cues are measured
