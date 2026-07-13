---
type: paper
title: "VoiceGiraffe: A Benchmark for Extreme Long-Context Audio-Language Understanding"
authors: [Ye, Wang, Ye, Zhou, Lin, Han, Wang, Yuan, Li, Shi, Shu, Song, Zheng]
year: 2026
arxiv: "2605.27976"
source_url: https://arxiv.org/abs/2605.27976
tags: [long-context-audio, benchmark, multi-hop-audio-reasoning, long-range-memory-persistence, cascaded-vs-e2e-inference]
modality: audio
based_relevance: high
based_connection: "The hour-scale, native-recording audio benchmark that isolates BASED's biggest opening (A5: long-range memory / event tracking) and the exact baseline axis (E2E vs cascaded vs LRM-cascaded)."
---

# VoiceGiraffe

## TL;DR
VoiceGiraffe is the first **hour-scale** (avg 55.2 min; 34% > 1 h; 113.1 h total; native, un-spliced
recordings) bilingual (EN/ZH) audio-QA benchmark, with **1,500** QA over a two-tier taxonomy: Tier-1 single-hop
perception (Temporal Localization, Semantic Content, Audio Event, Paralinguistic) and Tier-2 multi-hop
reasoning (Causal Alignment, Event Tracking). Evaluating 14 models + humans under three inference paradigms, it
finds hour-scale audio is **far from saturated** (only Qwen3.5-Omni-Plus at 76.0 beats human 70.5), no
inference paradigm universally wins, and — crucially for BASED — **long-range memory persistence is the key
bottleneck**: models are far worse at Event Tracking than Causal Alignment, the *opposite* of humans.

## Key Contributions
1. Hour-scale, **native** long-form audio (vs. concatenated clips in prior work), bilingual, five domains
   (sports, e-sports, TV drama, news, podcast) with interleaved speech/sound/music.
2. A perception→reasoning two-tier taxonomy that isolates **event tracking** (sparse-state memory) from
   **causal alignment** (salient-cue reasoning).
3. A three-paradigm comparison — **End-to-End (E2E)**, **Cascaded Caption Aggregation**, and
   **Reasoning-Enhanced Cascading** (captions → external LRM) — plus an LRM-selection ablation.

## Method (benchmark + protocol)
**Pipeline (4 stages).** VAD segmentation (pyannote, 30–40 s clips with global time anchors) → hierarchical
captioning (Qwen3-Omni clip captions + Qwen3.5-Omni holistic caption) → evidence-grounded QA construction
(Gemini-3.0; retrieval-anchored multi-hop synthesis to curb hallucination) → collaborative verification
(text-bias elimination, automated acoustic grounding, 8 human experts).
**Inference paradigms (the baseline axis).** (i) E2E: full audio + query for native long-context models;
(ii) Cascaded: 30 s sliding-window captions concatenated → original LALM; (iii) Reasoning-enhanced: aggregated
captions + query → strong LRM (GPT-5.2-Thinking / Gemini-3.1-Pro). Metric: macro-average MCQ accuracy.

## Results (real numbers)
- **Difficulty**: only **Qwen3.5-Omni-Plus (76.0 E2E)** beats **human 70.5**; open-source models cluster
  30–45% under pure cascading.
- **Paradigm is model-dependent**: strong native models gain from E2E (Qwen3.5-Omni-Plus +9.8 over cascaded);
  weaker/overwhelmed models (Gemini-3.1-Pro E2E) drop 34.6 vs cascaded.
- **Reasoning-enhanced cascading**: lifts open-source avg **37.2 → 55.4**, but *degrades* strong proprietary
  models (LRM becomes the bottleneck; GPT-5.2 −9% overall on strong models, Gemini-3.1-Pro LRM +22% avg).
- **A5 — the memory opening**: models score 4–20% (proprietary) to 38% (open) *lower* on **Event Tracking**
  than **Causal Alignment**; **humans score 8.9% higher** on Event Tracking. Models reason over salient cues
  but cannot persist sparse event states over hours.
- **Duration degradation**: every mode declines with length (E2E 61.7→55.1; cascaded proprietary 66.0→60.5;
  reasoning-enhanced most stable 61.3→58.5).
- **Paralinguistics**: pitch is a shared failure (open 37.8%, proprietary 50.6%); gender gap open-vs-proprietary
  48.4%. Moderate language bias (Chinese-origin models favor ZH by 2.1–5.2%).

## Ideas for BASED
- **A5 is the buildable win**: the Event-Tracking < Causal-Alignment asymmetry is a clean oracle-vs-model gap.
  A BASED method with an explicit **long-range episodic memory** (persist + retrieve sparse event states) that
  beats *reasoning-enhanced cascading* on Event Tracking would satisfy the hard rule on a task family
  practitioners care about (meetings, podcasts, broadcasts).
- **Baseline to beat = cascaded-caption + strong-LRM**, not raw E2E. This is the multimodal "BM25": it lifts
  weak models to ~55%. The synthesis [[where-to-beat-baselines-mmllm]] argues BASED must target the regime
  where cascading's *information bottleneck* (lost paralinguistics/timing) hurts — Temporal Localization,
  Paralinguistic, Audio Event.
- **A4/A3 angle**: hour-scale E2E overwhelms most models → native long-context (position extension +
  token/KV compression) that preserves fine cues is exactly the lever E2E needs to beat cascading.
- **Caution**: cascading is a genuinely strong, cheap baseline — a method that only matches it does not count.

## Limitations
MCQ-only; captioning-based construction can inherit captioner bias; two languages; LRM-cascading conflates the
LALM's captions with the external reasoner's ability.

## Key Figures
![[raw/images/ye2026-voicegiraffe/fig-1.png]]
*Example QA across the six categories — Tier-1 perception (orange) and Tier-2 multi-hop reasoning (purple).*

![[raw/images/ye2026-voicegiraffe/fig-3.png]]
*Four-stage construction pipeline: VAD → hierarchical captioning → two-tier QA → model+human verification.*

## See Also
- [[audiomarathon]] — the minute-scale predecessor (concatenated clips)
- [[long-range-memory-persistence]] — the A5 opening this benchmark isolates
- [[cascaded-vs-e2e-inference]] — the baseline axis
- [[qwen3-omni]] · [[audio-flamingo-3]] — models evaluated
- [[where-to-beat-baselines-mmllm]]
