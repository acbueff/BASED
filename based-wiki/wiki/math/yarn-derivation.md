---
type: math
title: "RoPE Scaling and (Partial) YaRN"
equations: [rope, position-interpolation, ntk-by-parts, yarn-temperature, partial-yarn]
prerequisite_concepts: [positional-extension]
based_equation: false
---

# RoPE Scaling and (Partial) YaRN

## Setup & Notation
RoPE rotates each query/key 2-D sub-vector $i$ by angle $m\theta_i$ at position $m$, with base $b$ (e.g. 10000):
$$\theta_i=b^{-2i/d},\qquad i=0,\dots,d/2-1.$$
Wavelength of dim $i$: $\lambda_i=2\pi/\theta_i=2\pi\,b^{2i/d}$ (short for high-freq $i$, long for low-freq $i$).
Target: run at length $L'=sL$ with a model trained at $L$ (extension factor $s$).

## Derivation
**Position Interpolation (PI).** Rescale positions $m\mapsto m/s$ so the max angle stays in-range — uniform,
but crushes high-frequency (local) resolution.
**NTK-aware / YaRN (NTK-by-parts).** Interpolate only where the wavelength exceeds the context — i.e., leave
high-frequency dims ($\lambda_i\ll L$) untouched and interpolate low-frequency dims ($\lambda_i\gtrsim L$).
Define a per-dim ramp $\gamma_i\in[0,1]$ (by ratio $L/\lambda_i$) and set
$$\theta_i^{\text{YaRN}}=\big(1-\gamma_i\big)\tfrac{\theta_i}{s}+\gamma_i\,\theta_i.$$
**Attention temperature.** Longer contexts inflate attention entropy; YaRN scales logits by $1/\sqrt t$
(equivalently multiplies q,k by $\sqrt{1/t}$) with $t$ a mild function of $s$ — recovering sharpness with
little/no fine-tuning.

## Partial YaRN (multimodal decoupling)
In an MLLM the position index spans interleaved text and audio (or visual) tokens. Apply the YaRN rescaling
**only on the audio position range** $\mathcal P_{\text{audio}}$, keep base RoPE on text positions:
$$\theta_i^{\text{(pos }m)}=\begin{cases}\theta_i^{\text{YaRN}}, & m\in\mathcal P_{\text{audio}}\\[2pt]\theta_i, & m\in\mathcal P_{\text{text}}\end{cases}$$
so the audio window extends while the text backbone's positional behavior — and thus its text competence — is
untouched. **VLAT** adds a training-time augmentation: sample virtual audio lengths / layouts so the model
extrapolates to unseen long audio.

## Intuition
Keep the fast (local, high-freq) rotations that encode fine detail; stretch only the slow (global, low-freq)
ones that encode long-range order — and restrict the stretch to the modality that actually needs a longer window.

## Connection to BASED
The A4 lever ([[positional-extension]]): a cheap, training-free way to lengthen the audio/visual window before
adding A3 compression or A5 memory. Implement Partial YaRN as a baseline; beat it on hour-scale [[voicegiraffe]].

## See Also
- [[positional-extension]] · [[chaichana2026-partial-yarn]] · [[video-rope]]
