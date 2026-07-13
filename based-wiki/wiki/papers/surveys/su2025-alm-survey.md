---
type: paper
title: "Audio-Language Models for Audio-Centric Tasks: A Systematic Survey"
authors: [Su, Bai, Xu, Xu, Dou]
year: 2025
arxiv: "2501.15177"
source_url: https://arxiv.org/abs/2501.15177
tags: [survey, audio-language, taxonomy, evaluation, datasets]
modality: audio
based_relevance: medium
based_connection: "A unified taxonomy of ALM architectures + training objectives across speech/music/sound, with the evaluation/dataset landscape — BASED's reference for A1/A5 baselines and A5 dataset choices."
---

# Audio-Language Models for Audio-Centric Tasks: A Systematic Survey

## TL;DR
The first systematic review of Audio-Language Models (ALMs) trained on paired audio–text with **natural-language
supervision** (vs. fixed labels), spanning **speech, music, and sound** from a general-audio perspective. It
offers (1) broad coverage across the three audio domains, (2) a unified taxonomy of ALM **foundations**
(architectures + training objectives), and (3) a research landscape tying together evaluation, limitations, and
promising directions. It is BASED's structured index of the ALM design space and the eval/dataset ecosystem.

## Key Contributions
1. Cross-domain coverage: speech + music + sound under one general-audio lens (most surveys silo these).
2. Unified taxonomy of model architectures (encoder + LLM fusion) and training objectives
   (contrastive / captioning / instruction).
3. A landscape of evaluations, limitations, and open directions — including the long-context gap.

## Ideas for BASED
- **A5 dataset/eval map**: use the survey's dataset catalog to pick long-audio training/eval corpora and to
  cross-check the benchmark entities ([[audiomarathon]], [[voicegiraffe]], [[mmau]], [[air-bench]]).
- **A1 baseline enumeration**: its architecture taxonomy enumerates the ALM baselines a BASED method must beat
  (zero-shot ALMs, instruction-tuned ALMs).
- Complements [[luo2026-lalm-survey]] (trustworthiness) with a task/architecture focus — read both to scope the
  field before committing to a direction.

## Limitations
Survey; 2025-vintage (predates the newest hour-scale benchmarks) — pair with [[voicegiraffe]] for current SOTA.

## See Also
- [[luo2026-lalm-survey]] — complementary LALM survey
- [[audiomarathon]] · [[voicegiraffe]] · [[mmau]] — benchmarks
- [[discrete-vs-continuous-audio-tokens]]
- [[liu2025-lclm-survey]] — text long-context taxonomy
