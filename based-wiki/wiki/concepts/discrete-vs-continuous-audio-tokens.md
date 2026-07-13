---
type: concept
title: "Discrete vs. Continuous Audio Tokens"
aliases: [RVQ tokens, continuous latents, audio tokenization]
tags: [representation, efficiency, audio-generation]
key_papers: [calm, audiomlpapers-best, luo2026-lalm-survey]
based_role: "The A6/A3 representation choice: the audio token format sets the token count per second — the root cost driver for long-audio context."
---

# Discrete vs. Continuous Audio Tokens

## Definition
How audio is represented for a sequence model. **Discrete**: a neural codec (SoundStream/EnCodec/DAC) with a
**Residual Vector Quantizer (RVQ)** maps each frame to a coarse-to-fine stack of $K$ codebook tokens.
**Continuous**: a VAE encodes each frame to a continuous latent $\mathbf{x}^s\in\mathbb{R}^C$; the LM predicts
latents directly (e.g., with a diffusion/consistency head).

## Intuition
Discrete tokens make audio "look like text" (cross-entropy training, familiar LM machinery) but are **lossy**:
higher fidelity needs deeper RVQ hierarchies → more tokens/frame → more compute, and the delay/RQ-Transformer
machinery to model intra-frame dependencies. Continuous latents avoid quantization loss and codebook collapse,
reaching higher fidelity at lower latent dimensionality — fewer effective tokens for the same quality (A3).

## Formal contrast
- Discrete: $W\mapsto(q^{s,k})$, $q^{s,k}\in\{1,\dots,N_k\}$, $s\le S$, $k\le K$; loss
  $\mathcal L_{CE}=-\sum_{s,k}\log p(q^{s,k}\mid q^{<s},q^{s,<k})$.
- Continuous: $W\mapsto(\mathbf x^1,\dots,\mathbf x^S)$, $\mathbf x^s\in\mathbb R^C$; the per-frame
  distribution $p(\mathbf x^s\mid\mathbf z^s)$ is modeled by a diffusion/consistency head (see
  [[consistency-models-audio]], [[consistency-model-loss]]).

## Evidence ([[calm]])
A 32-dim VAE matches an 8-RVQ Mimi codec on quality (MOSNet 3.15 vs 3.11) and beats it on ABX/PESQ/STOI; the
continuous LM's sampler head is 12–19× faster than the RVQ RQ-Transformer, overall 1.3–2.2× faster, at equal or
better quality/FAD.

## Role in BASED
Mostly established for **generation**; the BASED hypothesis (A6/A3) is that continuous latents could also cut
the ~7,500-tokens/5-min **understanding** cost that [[audiomarathon]] blames for quadratic blowup — *if* they
retain the paralinguistic/timing cues that [[voicegiraffe]] shows models already lose. Unproven for
understanding; a concrete experiment for the OPEN_QUESTIONS spine.

## Key Papers
[[calm]] · [[audiomlpapers-best]] · [[luo2026-lalm-survey]]

## See Also
- [[consistency-models-audio]] · [[calm]]
- [[audio-token-pruning]] — the other cost lever
- [[whisper]] — the encoder side of understanding models
