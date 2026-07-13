---
type: entity
subtype: benchmark
title: "AudioMarathon"
tags: [benchmark, long-context-audio, efficiency, multi-hop-reasoning]
based_role: "BASED's minute-scale (90–300s) long-audio benchmark + efficiency (pruning/eviction) panel — the A1/A3 headline eval."
---

# AudioMarathon (benchmark)

## Overview
A 6,567-question long-audio benchmark (90–300 s clips, 2,250–7,500 audio tokens; 392 h; avg 212.8 s) over
**speech, sound, music** and **10 tasks** in 3 groups: Speech Content Extraction (SER/SCR/ASR), Audio
Classification (SED/MC/ASC), Speaker Information Modeling (SD/ER/SAR/SGR). Full method in [[he2025-audiomarathon]].

## Technical Details
- Difficulty Easy:Medium:Hard = 24:61:15; ASR uses WAR on [[librispeech-long]], rest are MCQs scored by F1.
- Multi-hop via TTS'd RACE ([[race-audio]]); source datasets include DESED, GTZAN, TAU-Urban, VoxCeleb, SLUE.
- Ships an efficiency panel: token pruning (Random/FastV/DART/Frame) × KV eviction (Random/KNorm/TOVA/SnapKV).

## Role in BASED
The A1 accuracy panel (human 87.6 vs best model 70.5) and the A3 efficiency panel. Weakest tasks (SER/SAR) mark
the speaker/entity-tracking opening. Use its 16-model table as the exact baseline set.

## Key References
[[he2025-audiomarathon]] · [[voicegiraffe]]

## See Also
- [[voicegiraffe]] · [[mmau]] · [[air-bench]]
- [[audio-token-pruning]] · [[kv-eviction]]
