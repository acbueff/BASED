---
type: paper
title: "Continuous Audio Language Models (CALM)"
authors: [Rouard, Orsini, Roebel, Zeghidour, Défossez]
year: 2026
arxiv: "2509.06926"
source_url: https://arxiv.org/abs/2509.06926
tags: [discrete-vs-continuous-audio-tokens, consistency-models, audio-generation, efficiency, kv-cache]
modality: audio
based_relevance: high
based_connection: "Shows continuous latent audio LMs beat discrete RVQ token LMs on quality AND compute — the A3/A6 case that the audio-token representation itself is a lever for long-context efficiency."
---

# Continuous Audio Language Models (CALM)

## TL;DR
CALM autoregressively models audio in the **continuous** latent space of a VAE (no lossy RVQ quantization). A
causal backbone transformer produces a per-timestep conditioning vector; a small **consistency-model** MLP
head samples the next continuous frame in **one step**. This yields higher quality at lower compute than
discrete RVQ token LMs (the sampler head is 12–19× faster; overall 1.3–2.2× faster) and ships **Pocket TTS**, a
100M-param TTS that runs faster than real time on a laptop CPU. For BASED this is the strongest evidence that
the **token representation** (discrete vs. continuous) is itself a long-context efficiency lever (A3/A6).

## Key Contributions
1. **Continuous** autoregressive audio LM built on MAR, replacing RVQ tokens with VAE latents — sidesteps
   codebook collapse and the fidelity↔bitrate↔compute trade-off of deep RVQ hierarchies.
2. **Consistency-head sampling** (one step) instead of a diffusion head (hundreds of steps) or an
   RQ-Transformer, giving streaming-grade real-time factor.
3. Practical recipe: noise-injected long context + clean short-context transformer, head-batch multiplier,
   Gaussian temperature sampling, **latent** classifier-free guidance, and latent distillation → Pocket TTS.

## Method (with math)
Let $(\mathbf{x}^1,\dots,\mathbf{x}^S)$ be VAE latents, $\mathbf{x}^s\in\mathbb{R}^C$. Three components:
- **Noise-injected causal backbone**: $\mathbf{z}^s_{\text{long}} = T_{\text{long}}(\tilde{\mathbf{x}}^1,\dots,\tilde{\mathbf{x}}^{s-1})$ with variance-preserving noising $\tilde{\mathbf{x}}^s=\sqrt{k_s}\,\bm\epsilon_s+\sqrt{1-k_s}\,\mathbf{x}^s$, $k_s\sim\mathcal U(0,1)$ (prevents inference error accumulation).
- **Short-context transformer** over the last $K{=}10$ clean latents: $\mathbf{z}^s_{\text{short}}=T_{\text{short}}(\mathbf{x}^{s-K},\dots,\mathbf{x}^{s-1})$ (restores local detail lost to noising).
- **Consistency head** conditioned on $\mathbf{Z}^s=\mathbf{z}^s_{\text{long}}+\mathbf{z}^s_{\text{short}}$; one-step sample $\hat{\mathbf x}^s=f_\phi(\mathbf x^s_1{=}\bm\epsilon,\,t{=}1,\,\mathbf Z^s)$.

Trained jointly with a continuous-time consistency loss (TrigFlow parameterization, $\mathbf x_t^s=\cos(t)\mathbf x^s+\sin(t)\bm\epsilon$); see [[consistency-model-loss]] for the full derivation of
$$\mathcal L_{\text{CALM}}=\sum_s\mathbb E_{t,\bm\epsilon}\Big[\tfrac{e^{w_\psi(t)}}{D}\big\|F_\phi(\mathbf x^s_t,t,\mathbf Z^s)-F_{\bar\phi}(\mathbf x^s_t,t,\mathbf Z^s)-\cos(t)\tfrac{df_{\bar\phi}}{dt}\big\|_2^2-w_\psi(t)\Big].$$
**Latent CFG**: $\mathbf Z^s_{\text{CFG}}=\mathbf Z^s_\emptyset+\alpha(\mathbf Z^s_C-\mathbf Z^s_\emptyset)$ (applied to the *conditioning*, since 1-step consistency has no trajectory to guide). **Latent distillation** copies the teacher MLP head and distills the CFG-guided backbone into a smaller student (24→6 layers for Pocket TTS).

## Results (real numbers)
- **VAE**: 32-dim VAE matches an 8-RVQ Mimi codec on MOSNet (3.15 vs 3.11) and beats it on ABX/PESQ/STOI.
- **Speech continuation**: 1-step consistency beats 8-RVQ RQ-Transformer on all metrics; sampler head **12.3×**
  faster, overall **1.3×**; PPX 23.8 vs 26.8, best acoustic Elo.
- **Music continuation**: sampler head **19.3×** faster (57.7%→6.6% of inference time), overall **2.2×**, FAD
  0.83 vs 1.06 for 32-RVQ baseline. Ablation: removing the short-context transformer wrecks FAD (0.93→4.03).
- **TTS**: CALM-LSD (313M) WER **1.81** beats F5-TTS/DiTAR/SALAD. **Pocket TTS** (100M) WER 1.84, only model
  faster than real-time on CPU.
- **Consistency vs. TrigFlow**: below ~10 steps (RTF<1, streaming) only consistency stays high-quality.

## Ideas for BASED
- **A6/A3 representation lever**: CALM proves the *token representation* changes the long-context cost curve —
  continuous frames need no deep RVQ hierarchy, so far fewer tokens per second of audio. A BASED **understanding**
  model built on continuous latents (rather than discrete audio tokens) could cut the ~7,500-tokens/5-min cost
  that [[audiomarathon]] blames for quadratic blowup (A1/A3), *if* continuous latents preserve enough semantic
  detail for QA.
- **Noise-injected long + clean short context** is a reusable pattern for A5: a coarse noised long-range state
  plus a sharp local window — analogous to episodic-memory + working-memory designs.
- **Consistency 1-step decoding** is a general efficiency idea for any diffusion-style MM head.
- **Caveat**: CALM is generation, not understanding — the transfer to long-audio *comprehension* is a hypothesis,
  not a result. Validate that continuous-latent representations retain paralinguistic/timing cues (the very cues
  cascading loses in [[voicegiraffe]]).

## Limitations
Generation-only; scalability study is preliminary (3B); consistency temperature is a heuristic; understanding
transfer untested.

## Key Figures
![[raw/images/rouard2025-calm/fig-1.png]]
*CALM: VAE encoder/decoder, noise-mixed causal backbone (z_long), short-context transformer (z_short), and a
one-step consistency head per timestep.*

## See Also
- [[discrete-vs-continuous-audio-tokens]] — the core representation debate
- [[consistency-models-audio]] · [[consistency-model-loss]] — the sampling method + math
- [[audiomarathon]] — where audio-token cost is the long-context bottleneck
- [[kv-eviction]]
