---
type: paper
title: "AudioMarathon: A Comprehensive Benchmark for Long-Context Audio Understanding and Efficiency in Audio LLMs"
authors: [He, Wen, Wang, Liu, Huang, Lei, Gu, Jin, Yang, Li, Liu, Li, Wang, He, Zhang]
year: 2025
arxiv: "2510.07293"
source_url: https://arxiv.org/abs/2510.07293
tags: [long-context-audio, benchmark, token-pruning, kv-eviction, multi-hop-audio-reasoning, efficiency]
modality: audio
based_relevance: high
based_connection: "The headline minute-scale long-audio benchmark + the efficiency (pruning/eviction) study that defines BASED's A1/A3 baselines and openings."
---

# AudioMarathon

## TL;DR
AudioMarathon is a minute-scale (90–300 s; 2,250–7,500 audio tokens) long-audio benchmark spanning **speech,
sound, and music** across **10 tasks** grouped into Speech Content Extraction (SER/SCR/ASR), Audio
Classification (SED/MC/ASC), and Speaker Information Modeling (SD/ER/SAR/SGR), plus multi-hop reasoning via an
audio version of RACE. It evaluates 16 LALMs and shows a large **human 87.6 vs. best model 70.5** gap, and it
systematically studies **token pruning** (prefill) and **KV-cache eviction** (decode) for efficiency. It is
the reference for BASED's A1 (long-audio understanding) and A3 (efficiency) frontiers.

## Key Contributions
1. A 6,567-question long-audio benchmark (392 h; avg 212.8 s per clip) with **full-domain** coverage and a
   6-stage construction pipeline with manual verification (see [[audiomarathon]]).
2. A 16-model evaluation (open: Qwen2.5-Omni-3B/7B, Phi-4-Multimodal, Audio-Flamingo-2/3, Gemma-3n, Voxtral,
   Baichuan-Omni-1.5, Aero-1-Audio; closed: GPT-4o-Audio, Gemini-2.0/2.5 family) exposing a clear
   length-driven degradation and a human–model gap.
3. A systematic efficiency study: 4 token-pruning methods (Random, FastV, DART, **Frame**=their audio-tailored
   time-aligned pruner) × 3 ratios (30/60/90%), and 4 KV-eviction policies (Random, KNorm, TOVA, SnapKV).

## Method (benchmark + efficiency)
**Tasks & metrics.** ASR uses Word Accuracy Rate on LibriSpeech-long; the other 9 are MCQs scored by F1 (SD/SGR
2-option, SAR 5-option, rest 4-option), with randomized option order to blunt positional bias.
**Encoding cost (A3).** Token rates are 12.5–25 tokens/s; a 5-minute clip → ~7,500 tokens, forcing quadratic
attention cost. Pruning is applied **at the 2nd decoder layer** (shallow layers have balanced attention and
modality tokens are not yet integrated), acting as an early low-level compression.
**Frame pruning (their method).** Because audio redundancy is *temporal continuity* (not spatial/semantic
redundancy as in vision), attention-based pruning removes brief phonetic cues; Frame uniformly subsamples in
time to preserve coverage of rare/short events.

## Results (real numbers)
- **Headline gap**: best model **Qwen2.5-Omni-7B = 70.5** avg; most open models 30–60; **human = 87.6**.
- **Weakest tasks**: long-form **SER** (top model just >30) and **SAR** — entity tracking + temporal reasoning.
- **All closed models fail** long-audio emotion recognition & authenticity detection (<35); Qwen2.5-Omni
  reaches 72.3 on authenticity (SD).
- **Semantic vs. acoustic**: closed models ~60 F1 on semantically-sensitive tasks; all models <65 on
  speaker-related tasks (under-emphasized in current LALMs).
- **Efficiency**: cutting to 10% of tokens → 56% of baseline time (**1.8× speedup**). **Frame** is the safe
  default for speech; **DART**/redundancy pruning discards rare temporal segments; **FastV** attention-pruning
  risks temporal-coherence loss (in ASR, FastV@20% deletes 451× "the", collapsing WAR). Notably Qwen2.5-Omni-3B
  *improves* under light pruning (Speech Understanding 53.8→58.6).

## Ideas for BASED
- **A3 direct win**: the paper shows naive/attention pruning breaks temporal ASR but a **time-aligned** pruner
  (Frame) keeps accuracy while cutting cost — a BASED audio-token compressor that is *temporally structured*
  (not query-blind, not attention-mass-blind) is a buildable win. Beat Frame/SnapKV on the accuracy–latency
  Pareto front to satisfy the hard rule.
- **A1/A5 opening**: SER/SAR (entity + speaker tracking over minutes) is where humans crush models — a method
  with persistent speaker/event memory targets the cleanest gap.
- **WALL warning**: MC (music genre) is ~100 for top models — do not claim a win there.
- **Baseline to beat**: use their 16-model table + pruning/eviction sweeps as the exact A1/A3 baseline panel.

## Limitations
English-only; automatic concatenation/option generation can inject bias; multi-hop is a TTS'd text benchmark
(RACE) rather than natively long audio (contrast [[voicegiraffe]], which uses native hour-scale recordings).

## Key Figures
![[raw/images/he2025-audiomarathon/fig-1.png]]
*The 10 AudioMarathon sub-tasks with example QA cards.*

![[raw/images/he2025-audiomarathon/fig-5.png]]
*Latency vs. performance for Qwen2.5-Omni-3B under token-pruning strategies — Frame dominates the Pareto front.*

## See Also
- [[voicegiraffe]] — the hour-scale, native-recording successor
- [[audio-token-pruning]] · [[kv-eviction]] — the efficiency levers studied here
- [[qwen2.5-omni]] · [[audio-flamingo-3]] — top models evaluated
- [[cascaded-vs-e2e-inference]] · [[multi-hop-audio-reasoning]]
