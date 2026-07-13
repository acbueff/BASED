---
type: paper
title: "Extending Audio Context for Long-Form Understanding in Large Audio-Language Models (Partial YaRN + VLAT)"
authors: [Chaichana, Taveekitworachai, Sirichotedumrong, Manakul, Pipatanakul]
year: 2026
arxiv: null
source_url: https://aclanthology.org/2026.eacl-long.286/
tags: [positional-extension, rope, long-context-audio, training-free]
modality: audio
based_relevance: high
based_connection: "Directly targets A4: a modality-decoupled RoPE context extension that lengthens the AUDIO window while preserving the text backbone — a concrete, cheap long-audio lever BASED can build on and beat."
---

# Partial YaRN + VLAT

## TL;DR
LALMs inherit a long-context text backbone but are bottlenecked by a **short audio context window**. This paper
adapts RoPE context-extension (YaRN) to the multimodal setting with **Partial YaRN**: a *training-free*,
*modality-decoupled* method that rescales RoPE frequencies **only at audio-token positions**, leaving text
positions untouched so the base LLM's text ability is preserved. It further proposes **VLAT (Virtual Longform
Audio Training)**, a training-time positional augmentation that simulates diverse audio lengths so the model
generalizes to audio far longer than seen in training. On SALMONN and Qwen2-Audio, Partial YaRN beats the base
models across settings and VLAT adds large gains on unseen long-audio lengths. This is BASED's cleanest A4
lever.

## Key Contributions
1. **Partial YaRN** — apply YaRN-style RoPE interpolation/NTK rescaling to *audio* positions only; text
   positions keep their original RoPE, decoupling the two modalities so text competence is not degraded.
2. **VLAT** — turn Partial YaRN into a training-time augmentation: sample diverse virtual audio lengths and
   positional layouts during fine-tuning to induce length generalization.
3. Demonstrations on two representative LALMs (SALMONN, Qwen2-Audio) across a wide range of settings.

## Method
**Background — YaRN.** RoPE rotates query/key dimension pairs by position-dependent angles $m\theta_i$,
$\theta_i=b^{-2i/d}$. To extend context by factor $s$, YaRN interpolates positions non-uniformly across
frequency bands (NTK-by-parts: high-frequency dims kept, low-frequency dims interpolated) and adds an attention
**temperature** $1/\sqrt{t}$ to counter entropy growth — extending the window with little or no fine-tuning.
See [[positional-extension]] for the derivation.
**Partial YaRN (the multimodal twist).** In a LALM the token stream interleaves text and audio positions. Naive
YaRN rescales *all* positions and harms text. Partial YaRN restricts the rescaling to the **audio span** of the
position index, so only audio tokens see the extended/interpolated RoPE while text tokens keep base RoPE —
lengthening the effective audio window without disturbing the text backbone.
**VLAT.** During fine-tuning, simulate long audio by augmenting audio-position layouts (virtual lengths beyond
the training audio), so the learned positional behavior extrapolates to unseen lengths at inference.

## Results
Per the abstract: Partial YaRN **outperforms the original models across a wide range of settings** on both
SALMONN and Qwen2-Audio, and **VLAT provides substantial improvement on long audio of unseen lengths**.
(Exact per-benchmark numbers are in the EACL-2026 paper, pp. 6046–6066; not reproduced here — extract before
citing specific figures.)

## Ideas for BASED
- **A4 buildable lever**: modality-decoupled position rescaling is exactly the kind of *training-free* baseline
  BASED should implement first and then try to beat — it isolates the audio-window bottleneck without a text
  regression. Combine with A3 token compression: extend the audio window *and* prune redundant audio tokens.
- **VLAT-style length augmentation** is a general recipe for A1/A5: training on virtual long lengths could help
  the long-range memory persistence gap seen in [[voicegiraffe]] (models fail at unseen hour-scale lengths).
- **Baseline to beat**: Partial YaRN + base LALM is a strong, cheap A4 baseline; a BASED method must beat it on
  hour-scale [[voicegiraffe]] / minute-scale [[audiomarathon]], not just match it.
- **Cross-modal transfer**: the same decoupling applies to VLMs (rescale visual positions only) — relevant to
  A2 and to [[video-rope]].

## Limitations
Training-free extension has a ceiling; abstract-level evidence only here (numbers deferred); tested on two
LALMs; interaction with token pruning/KV eviction unstudied.

## See Also
- [[positional-extension]] — RoPE / YaRN / NTK background + math
- [[video-rope]] — the visual analogue of decoupled position schemes
- [[salmonn]] · [[qwen2.5-omni]] — LALM backbones
- [[voicegiraffe]] · [[audiomarathon]] — where extended audio windows must prove out
