---
type: paper
title: "VLM Papers — Potatochka Hugging Face Collection"
authors: [Potatochka]
year: 2025
arxiv: null
source_url: https://huggingface.co/collections/Potatochka/vlm-papers
tags: [reading-list, vision-language, video, efficiency, resource]
modality: vision
based_relevance: peripheral
based_connection: "A curated VLM reading list; mined here for the long-context / token-efficiency / video-position entries relevant to A2/A3/A4."
---

# VLM Papers — Potatochka Collection (curated list)

## TL;DR
A Hugging Face collection (~60 papers, updated Mar 2025) of vision-language / multimodal models. Not a paper —
a reading list. Below are the entries most relevant to BASED's long-context/efficiency/position frontiers
(A2/A3/A4); the rest are general VLM architecture/reasoning.

## BASED-relevant entries (mined)
- **Long video / long context (A2)**: *LongVILA* (2408.10188, scaling long-context VLMs for long videos);
  *Token-Efficient Long Video Understanding for MLLMs* (2503.04130); *mPLUG-Owl3* (long image-sequence);
  *LEOPARD* (text-rich multi-image).
- **Token reduction / efficiency (A3)**: *VisionZip* (2412.04467, "longer is better but not necessary");
  *AIM* (2412.03248, token merging + pruning); *HiRED* (2408.10945, attention-guided token dropping);
  *LLaVA-Mini* (2501.03895, one vision token); *Matryoshka Multimodal Models* (2405.17430, nested token
  granularity); *FastVLM* (2412.13303, efficient vision encoding).
- **Position / video RoPE (A4)**: *VideoRoPE* (2502.05173, "what makes for good video rotary position
  embedding") → see [[video-rope]].
- **Architecture / long-context backbones**: *MiniMax-01* (2501.08313, lightning attention);
  *Scaling Pre-training to 100B data for VLMs* (2502.07617); *Qwen2.5-VL* (2502.13923); *SigLIP 2*
  (2502.14786, improved VL encoders); *Aria* (MoE multimodal), *NVILA*, *PaliGemma 2*.
- **Benchmarks/eval**: *MME-Survey* (2411.15296) and *VisionArena* (2412.08687).

## Ideas for BASED
- **A3 shortlist**: VisionZip / AIM / LLaVA-Mini / Matryoshka are the visual-token-reduction baselines a BASED
  long-video efficiency method must beat — see [[visual-token-reduction]].
- **A4**: VideoRoPE is the video-position baseline; pair with [[positional-extension]] and Partial-YaRN's
  audio analogue.
- Use as a discovery index only; promote any entry that becomes a direct baseline to its own paper page.

## See Also
- [[junha2024-vlm-list]] — the other curated VLM list
- [[visual-token-reduction]] · [[video-rope]] · [[mmlongbench]]
- [[lin2025-vlm-survey-26k]]
