---
type: comparison
title: "Long-Audio Benchmarks: MMAU → AudioMarathon → VoiceGiraffe"
items_compared: [mmau, air-bench, audiobench, blab, audiomarathon, voicegiraffe]
tags: [benchmark, long-context-audio, evaluation]
---

# Long-Audio Benchmarks Compared

## Overview
The audio-benchmark timescale has climbed from ~10 s clips to hour-scale native recordings. This is the map of
what each measures, so BASED reports on the right suite (A1/A5) and avoids the near-WALL short-clip suites.

## Comparison Table
| Benchmark | Avg duration | Modalities | Multi-hop | Native long-form | Role for BASED |
|-----------|-------------|-----------|-----------|------------------|----------------|
| [[mmau]] / MMAR | ~10–20 s | speech+sound+music | MMAR only | ✗ (short) | short-context / near-WALL |
| [[air-bench]] | ~35 s | speech+sound+music | ✗ | ✗ | base-competence check |
| [[audiobench]] | ~14 s | speech+sound+music | ✗ | ✗ | base-competence check |
| [[blab]] | ~51 min | speech only | ✗ | ✓ (speech) | long-but-narrow stress |
| [[audiomarathon]] | ~90–300 s | speech+sound+music | ✓ (TTS'd RACE) | ✗ (concatenated) | **A1/A3 headline** |
| [[voicegiraffe]] | ~55 min | speech+sound+music | ✓ (native) | ✓ (native) | **A5 headline** |

## Detailed Analysis
- **Short-context (MMAU/MMAR/AIR-Bench/AudioBench)**: comprehensive within a single short scene; strong models
  near-saturate ⇒ these are baselines/WALL, not BASED targets.
- **AudioMarathon**: first *minute-scale full-domain* suite with an efficiency panel (pruning/eviction). Best for
  A1 accuracy stratification and A3 Pareto studies. Caveat: multi-hop is TTS'd text (RACE); clips are concatenated.
- **VoiceGiraffe**: first *hour-scale native bilingual* suite with a memory-isolating taxonomy (Event Tracking
  vs Causal Alignment). Best for A5. Caveat: MCQ-only; captioning-based construction.
- **BLAB**: long but speech-only — shows "long ≠ solved"; useful streaming-speech stress.

## BASED Implications
Report A1 on [[audiomarathon]] (with the pruning/eviction Pareto) and A5 on [[voicegiraffe]] (Event Tracking vs
Causal). Use short-context suites only to confirm base competence. Beat **cascaded+LRM**, not just raw E2E, on
the long suites.

## See Also
- [[audiomarathon]] · [[voicegiraffe]] · [[long-range-memory-persistence]]
- [[where-to-beat-baselines-mmllm]]
