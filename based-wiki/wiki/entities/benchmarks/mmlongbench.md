---
type: entity
subtype: benchmark
title: "MMLongBench"
tags: [benchmark, long-context, vision-language, video, visual-rag, many-shot-icl]
based_role: "The long-context VLM benchmark — BASED's A2 headline eval; 5 categories × 5 standardized lengths (8K–128K); Visual-RAG is a built-in panel arm; NIAH is a weak proxy, DocVQA the best broad proxy."
---

# MMLongBench (benchmark)

## Overview

Long-context vision-language benchmark (arXiv 2505.10610, NeurIPS 2025 spotlight; full ingest:
[[wang2025-mmlongbench]]). 13,331 examples; **5 task categories** (Visual RAG, NIAH, Many-Shot ICL,
Summarization, Long-Document VQA) × **5 standardized lengths (8K/16K/32K/64K/128K)**; 46 models evaluated.
Finds single-task NIAH a **weak proxy** and **DocVQA the best broad proxy** for long-context skill.

## Technical Details

- Cross-modal length standardization: image tokens = 14×14 vision patches after 2×2 pixel-unshuffle; text via
  Llama2 tokenizer.
- **Visual RAG** = gold Wikipedia passage(s) inserted among filtered distractor passages at known positions
  (InfoSeek: six evenly-distributed gold positions; ViQuAE: KILT golds, three shuffles) → a controlled
  position-dilution instrument with white-box retrieval-recall scoring.
- Many-Shot ICL = Stanford Cars / Food101 / SUN397 / iNat2021 classification at scaling shot counts.
- Release: `github.com/EdinburghNLP/MMLongBench` (code + data).
- Distinct from **MMLongBench-Doc** (arXiv 2407.01523, document-only) — which is one constituent of the
  Long-Doc VQA category here. Do not conflate.

## Role in BASED

The A2 target and the natural arena for the post-2026-07-13 reframe: **beat full-context AND the Visual-RAG
arm on ACCURACY in the 64K–128K position-dilution regime** with a query-conditioned selection/compression
mechanism on a frozen 7–9B VLM (see `research/design_notes/mm_method_candidates_2026-07-13.md`). Report across
length buckets; never average over categories.

## Key References

[[wang2025-mmlongbench]] · [[lin2025-vlm-survey-26k]] · [[potatochka-vlm-collection]]

## See Also

- [[han2026-star-kv]] · [[ni2026-refreekv]] — selection mechanisms aimed at this arena
- [[visual-token-reduction]] · [[video-rope]] · [[retrieval-augmentation]]
- [[audiomarathon]] — the audio-side analogue
