---
type: concept
title: "Consistency Models for Audio Generation"
aliases: [consistency head, TrigFlow, 1-step sampling]
tags: [audio-generation, efficiency, diffusion]
key_papers: [calm]
based_role: "The A3 sampling-efficiency mechanism behind continuous audio LMs — one-step generation that makes continuous-latent decoding real-time."
---

# Consistency Models for Audio Generation

## Definition
A generative head that maps a noisy sample $\mathbf x_t$ directly to clean data $\mathbf x_0$ in **one step** by
approximating the probability-flow ODE trajectory — replacing hundreds of diffusion steps (or an RQ-Transformer)
in autoregressive audio decoding.

## Intuition
Diffusion heads are high quality but slow (many denoising steps); RVQ heads are fast per step but need deep
codebook hierarchies. A consistency head collapses denoising into a single evaluation, so a continuous-latent
audio LM ([[calm]]) can decode faster than real time while keeping fidelity.

## Formal description
Consistency parameterization with boundary condition $f_\phi(\mathbf x,0)=\mathbf x$:
$$f_\phi(\mathbf x_t,t)=c_{\text{skip}}(t)\,\mathbf x_t+c_{\text{out}}(t)\,F_\phi(\mathbf x_t,t),\quad c_{\text{skip}}(0)=1,\;c_{\text{out}}(0)=0.$$
With TrigFlow ($\alpha_t=\cos t,\sigma_t=\sin t$, $T=\tfrac\pi2$), the continuous-time consistency loss is
$$\mathcal L_{\text{CM}}=\mathbb E_{\mathbf x_t,t}\Big[\tfrac{e^{w_\psi(t)}}{D}\big\|F_\phi-F_{\phi^-}-\cos(t)\tfrac{df_{\phi^-}}{dt}\big\|_2^2-w_\psi(t)\Big].$$
See [[consistency-model-loss]] for the CALM-conditioned form and Lagrangian Self-Distillation (LSD).

## Role in BASED
The efficiency enabler for [[discrete-vs-continuous-audio-tokens]]: it is why continuous audio LMs are *faster*
than discrete ones despite modeling a continuous distribution (sampler head 12–19× faster in CALM). For a BASED
long-audio *generation* or joint understand+generate system (A3/A6), a consistency head is the decode-side lever;
for pure understanding it is indirectly relevant (it makes continuous representations practical).

## Key Papers
[[calm]]

## See Also
- [[discrete-vs-continuous-audio-tokens]] · [[calm]]
- [[consistency-model-loss]] — the derivation
