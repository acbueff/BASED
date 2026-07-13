---
type: concept
title: "Positional / Context Extension (RoPE, YaRN, Partial YaRN)"
aliases: [RoPE scaling, YaRN, NTK interpolation, context window extension]
tags: [position-extrapolation, rope, long-context]
key_papers: [chaichana2026-partial-yarn, liu2025-lclm-survey]
based_role: "The A4 lever: cheaply extend the (audio/visual) context window of an MLLM whose text backbone is already long-context."
---

# Positional / Context Extension (RoPE, YaRN, Partial YaRN)

## Definition
Methods to make a model attend correctly to positions **beyond** its training length, primarily by rescaling
**Rotary Position Embeddings (RoPE)** rather than retraining from scratch.

## Intuition
RoPE rotates each query/key dim-pair by an angle proportional to position; at test positions unseen in
training, high-frequency rotations alias and attention entropy explodes. Interpolation/NTK methods stretch the
position→angle map so long contexts fall back into the trained regime.

## Formal description
RoPE angle for dim $i$: $\theta_i=b^{-2i/d}$, applied at position $m$ as $m\theta_i$.
- **Position Interpolation**: scale positions $m\mapsto m/s$ for extension factor $s$.
- **NTK-by-parts / YaRN**: interpolate only low-frequency dims (keep high-frequency), plus an attention
  **temperature** $1/\sqrt t$ to counter entropy growth — extends context with little/no fine-tuning.
- **Partial YaRN** ([[chaichana2026-partial-yarn]]): in an MLLM, apply YaRN **only to audio (or visual) token
  positions**, leaving text positions on base RoPE — decouples modalities so the text backbone is preserved.
- **VLAT**: training-time augmentation that samples virtual long audio lengths so the model extrapolates.

## Role in BASED
The A4 baseline lever. For LALMs whose text backbone is already 32K–256K but whose *audio* window is short,
modality-decoupled extension (Partial YaRN) is the cheap first move. BASED should implement it, then beat it on
hour-scale [[voicegiraffe]] by combining window extension with A3 compression and A5 memory. The same
decoupling maps to video ([[video-rope]]) and to A/V sync (TMRoPE in [[qwen2.5-omni]]).

## Variants across the field
Position Interpolation, NTK-aware, YaRN, LongRoPE, and the MM specializations VideoRoPE / TMRoPE / Partial YaRN.
See [[liu2025-lclm-survey]] for the text lineage.

## Key Papers
[[chaichana2026-partial-yarn]] · [[liu2025-lclm-survey]] · [[video-rope]]

## See Also
- [[video-rope]] — video position embedding
- [[qwen2.5-omni]] — TMRoPE for A/V timestamp sync
- [[yarn-derivation]] — the math
