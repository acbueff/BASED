---
type: math
title: "Continuous-Time Consistency Loss (CALM)"
equations: [trigflow-noising, consistency-loss, calm-loss, latent-cfg, lsd]
prerequisite_concepts: [consistency-models-audio, discrete-vs-continuous-audio-tokens]
based_equation: false
---

# Continuous-Time Consistency Loss (CALM)

## Setup & Notation
VAE latents $(\mathbf x^1,\dots,\mathbf x^S)$, $\mathbf x^s\in\mathbb R^C$. TrigFlow schedule with
$\alpha_t=\cos t,\ \sigma_t=\sin t,\ T=\tfrac\pi2$, so the noised latent is
$$\mathbf x_t^s=\cos(t)\,\mathbf x^s+\sin(t)\,\bm\epsilon,\qquad \bm\epsilon\sim\mathcal N(0,I),\ t\in[0,1].$$
A consistency map $f_\phi(\mathbf x_t,t)=c_{\text{skip}}(t)\mathbf x_t+c_{\text{out}}(t)F_\phi(\mathbf x_t,t)$ with
$c_{\text{skip}}(0)=1,\ c_{\text{out}}(0)=0$ (boundary condition $f_\phi(\mathbf x,0)=\mathbf x$).

## Derivation (from PF-ODE to the loss)
Flow matching learns the velocity $F_\phi$ minimizing
$\mathcal L_{\text{FM}}=\mathbb E\big[w(t)\lVert F_\phi(\mathbf x_t,t)-(\alpha'_t\mathbf x_0+\sigma'_t\bm\epsilon)\rVert_2^2\big]$;
sampling then solves the probability-flow ODE $\tfrac{d\mathbf x_t}{dt}=F_\phi(\mathbf x_t,t)$. A **consistency
model** instead learns to jump to $\mathbf x_0$ in one step by matching its own trajectory tangent. Lu & Song
(2025) give the continuous-time loss (with adaptive weight $w_\psi$, EMA teacher $\phi^-$):
$$\mathcal L_{\text{CM}}(\phi,\psi)=\mathbb E_{\mathbf x_t,t}\!\Big[\tfrac{e^{w_\psi(t)}}{D}\big\|F_\phi(\mathbf x_t,t)-F_{\phi^-}(\mathbf x_t,t)-\cos(t)\tfrac{df_{\phi^-}(\mathbf x_t,t)}{dt}\big\|_2^2-w_\psi(t)\Big].$$

## CALM-conditioned form
Condition the head on $\mathbf Z^s=\mathbf z^s_{\text{long}}+\mathbf z^s_{\text{short}}$ (noised long-range +
clean short-range context):
$$\mathcal L_{\text{CALM}}(\theta,\phi,\psi)=\sum_{s=1}^{S}\mathbb E_{t,\bm\epsilon}\!\Big[\tfrac{e^{w_\psi(t)}}{D}\big\|F_\phi(\mathbf x_t^s,t,\mathbf Z^s)-F_{\bar\phi}(\mathbf x_t^s,t,\mathbf Z^s)-\cos(t)\tfrac{df_{\bar\phi}}{dt}\big\|_2^2-w_\psi(t)\Big].$$
All of $\theta$ (backbones), $\phi$ (head), $\psi$ (weighting) are trained jointly — the continuous analogue of
the discrete cross-entropy $\mathcal L_{\text{CE}}=-\sum_{s,k}\log p(q^{s,k}\mid q^{<s},q^{s,<k})$.

## One-step sampling & Latent CFG
Sample $\hat{\mathbf x}^s=f_\phi(\mathbf x^s_1{=}\bm\epsilon,\,t{=}1,\,\mathbf Z^s)$. Since 1-step consistency
has no trajectory to guide, CFG is applied to the **conditioning**:
$$\mathbf Z^s_{\text{CFG}}=\mathbf Z^s_\emptyset+\alpha\big(\mathbf Z^s_C-\mathbf Z^s_\emptyset\big).$$

## Lagrangian Self-Distillation (LSD)
Generalizes to arbitrary $(t\to s)$ maps $f_\phi(\mathbf x,t,s)=\mathbf x+(s-t)F_\phi(\mathbf x,t,s)$, trained
with $\mathcal L_{\text{FM}}+\mathcal L_{\text{LSD}}$ (75/25 batch split); yields best small-scale TTS quality.

## Intuition
$e^{w_\psi(t)}/D$ balances loss scale across noise levels (learned); the tangent term $\cos(t)\,df/dt$ enforces
self-consistency along the PF-ODE so a single evaluation lands on the data manifold.

## Connection to BASED
This is *why* continuous audio tokens are cheap at inference ([[discrete-vs-continuous-audio-tokens]]) — a
one-step head replaces deep RVQ/diffusion. Relevant to A3/A6 if BASED touches continuous-latent audio.

## See Also
- [[consistency-models-audio]] · [[calm]] · [[rouard2025-calm]]
