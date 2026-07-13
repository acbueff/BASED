---
type: paper
title: "[VLM] Paper List (Junha Song)"
authors: [Song]
year: 2024
arxiv: null
source_url: https://www.junha.page/2024/08/vlm-paper-list.html
tags: [reading-list, vision-language, captioning, distillation, resource]
modality: vision
based_relevance: peripheral
based_connection: "A categorized VLM reading list (foundations → captioning → region → hallucination → video → distillation → CLIP efficiency); a discovery index for A2 baselines and VLM foundations."
---

# [VLM] Paper List — Junha Song (curated list)

## TL;DR
A hand-organized VLM bibliography (Aug 2024) grouped into: **General VLM** (BLIP-2, LLaVA/1.5, InternVL,
Qwen-VL, PaliGemma, Molmo/PixMo…), **Image Captioning**, **Vision-centric improvement** (Cambrian-1,
"Eyes Wide Shut", locality alignment), **Region-based VLMs**, **Hallucination**, **Long/grounded/dense CLIP**,
**Analysis/Understanding VLMs** (MM1/MM1.5, Prismatic, VILA), **In-context learning / CoT**, **Video**,
**LLM/VLM distillation**, and **CLIP efficiency**. It is the foundations index behind BASED's VLM vocabulary.

## BASED-relevant categories (mined)
- **Video (A2)**: InternVid, InternVideo2, Video-LLaVA, PLLaVA, ShareGPT4Video, distilling VLMs on millions of
  videos — the long/video-context lineage.
- **Analysis/design of VLMs**: MM1/MM1.5, Prismatic VLMs, "What matters when building VLMs", VILA — how the
  vision→LLM bridge and data are chosen (informs A2/A6 design).
- **Dense/long CLIP (A4/A6)**: Long-CLIP (unlocking long-text capability), DCI ("a picture is worth more than
  77 tokens") — the context-length limits of the encoder side.
- **VLM distillation / CLIP efficiency (A3)**: PromptKD, SILC, EfficientVLM, RECLIP — efficiency baselines.

## Ideas for BASED
- Use for **VLM foundations grounding** (BLIP-2/LLaVA/InternVL/Qwen-VL) when choosing a VLM backbone for an A2
  long-video method.
- The **dense/long CLIP** thread flags the encoder-side token-length bottleneck that A4/A6 must address before
  the LLM even sees the tokens.
- Discovery index only; predates the 2025–2026 long-context VLM/video benchmarks — pair with
  [[potatochka-vlm-collection]] and [[mmlongbench]].

## See Also
- [[potatochka-vlm-collection]] — the newer VLM list
- [[lin2025-vlm-survey-26k]] — quantitative VLM trend survey
- [[mmlongbench]] · [[visual-token-reduction]]
