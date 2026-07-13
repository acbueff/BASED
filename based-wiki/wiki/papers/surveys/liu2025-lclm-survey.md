---
type: paper
title: "A Comprehensive Survey on Long Context Language Modeling (LCLM-Horizon)"
authors: [Liu, "et al."]
year: 2025
arxiv: "2503.17407"
source_url: https://github.com/LCLM-Horizon/A-Comprehensive-Survey-For-Long-Context-Language-Modeling
tags: [survey, long-context, taxonomy, kv-cache, position-extrapolation, evaluation]
modality: text
based_relevance: medium
based_connection: "The text-side long-context taxonomy (data / architecture / workflow / infra / eval) that BASED ports to the multimodal setting — supplies the vocabulary for A3/A4 and the baseline families to transfer."
---

# A Comprehensive Survey on Long Context Language Modeling

## TL;DR
A field-wide, continuously-updated survey + repo (LCLM-Horizon) organizing long-context LM research along the
axes of **data**, **architecture** (efficient attention, SSMs/linear attention, hybrids, position
extrapolation), **training/workflow** (context extension, KV-cache management, memory/agentic workflows),
**infrastructure**, and **evaluation** (RULER/HELMET/LongBench/NIAH-style suites). It is the text-domain
reference whose method families BASED transfers to audio/video.

## Key Contributions
1. A unified taxonomy of long-context techniques (also the backbone of the text-only `HASTE/haste-wiki`).
2. A living, curated bibliography spanning position interpolation (RoPE/YaRN/LongRoPE), KV compression
   (SnapKV/H2O/PyramidKV), sparse/linear attention, memory/RAG, and long-context evaluation.
3. A cross-cutting eval section that catalogs the synthetic vs. realistic long-context benchmark families.

## Ideas for BASED
- **A3/A4 transfer map**: nearly every method BASED needs an MM analogue of is catalogued here — position
  extension → [[positional-extension]]/[[video-rope]]; KV compression → [[kv-eviction]]; token dropping →
  [[audio-token-pruning]]. Use it to find the strongest *text* method for each lever, then port + beat.
- **Evaluation discipline**: its eval taxonomy (synthetic NIAH poorly predicts downstream) is confirmed on the
  MM side by [[mmlongbench]] and [[audiomarathon]] — reinforces BASED's DEC to report by task family, not
  cross-family averages.
- **Do not re-derive**: for pure-text baselines (BM25/dense/RAG), defer to `HASTE/haste-wiki`; this wiki focuses
  on the MM-specific deltas.

## Limitations
Text-only; MM long-context is out of its scope — BASED must supply the audio/video specializations.

## See Also
- [[positional-extension]] · [[kv-eviction]] · [[audio-token-pruning]] — the MM ports
- [[lin2025-vlm-survey-26k]] · [[luo2026-lalm-survey]] · [[su2025-alm-survey]] — the MM-side surveys
- [[overview]] — how BASED maps these levers onto A1–A6
