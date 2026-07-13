---
type: paper
title: "Vision Language Models: A Survey of 26K Papers"
authors: [Lin]
year: 2025
arxiv: "2510.09586"
source_url: https://arxiv.org/abs/2510.09586
tags: [survey, vision-language, trends]
modality: vision
based_relevance: medium
based_connection: "Quantifies the macro shift toward VLM/instruction-following and the retreat of from-scratch encoders — tells BASED where the VLM field's effort (and gaps) actually are (A2/A4)."
---

# Vision Language Models: A Survey of 26K Papers

## TL;DR
A transparent, reproducible measurement of research trends across **26,104** accepted CVPR/ICLR/NeurIPS papers
(2023–2025), assigning up to 35 topical labels via a hand-crafted lexicon. Three macro shifts: (1) a sharp rise
of **multimodal vision-language-LLM** work that reframes perception as instruction-following + multi-step
reasoning; (2) steady growth of generative/diffusion methods (controllability, distillation, speed); (3)
resilient 3D/video work (NeRF→Gaussian splatting; human/agent-centric understanding). It is a map of *where the
field spends effort* — useful for BASED to locate the under-served long-context corners (A2).

## Key Contributions
1. A reproducible lexicon-based measurement pipeline (released) over titles/abstracts of 26K papers.
2. Within-VLM findings: **parameter-efficient adaptation** (prompting / adapters / **LoRA**) and lightweight
   vision-language **bridges** dominate; training shifted from building encoders from scratch to
   **instruction tuning / finetuning strong backbones**; contrastive objectives recede vs.
   cross-entropy/ranking/distillation.
3. Cross-venue structure: CVPR heavier on 3D, ICLR highest VLM share; reliability themes (efficiency,
   robustness) diffuse across areas.

## Results / Signals
- The center of gravity is **instruction-following VLMs on strong backbones**, not new encoders — implies A2
  wins come from *how context is fed/managed*, not new vision backbones.
- Efficiency and robustness are cross-cutting but not concentrated — a long-context efficiency method (A3) has
  room to be a distinctive contribution.

## Ideas for BASED
- **Positioning**: the survey confirms the VLM field under-invests in *long-context* mechanisms relative to
  instruction tuning — a BASED long-video method (A2/A3) is differentiated rather than crowded.
- Use it to pick VLM baselines and to justify targeting **video / multi-image long context** (where token
  counts explode) rather than single-image tasks (crowded, near the WALL).

## Limitations
Abstract-only scope; lexicon recall limits; trends not outcomes (says what is studied, not what wins).

## See Also
- [[mmlongbench]] — the long-context VLM benchmark to target (A2)
- [[luo2026-lalm-survey]] · [[su2025-alm-survey]] — the audio-side surveys
- [[liu2025-lclm-survey]] — the text long-context taxonomy
- [[potatochka-vlm-collection]] · [[junha2024-vlm-list]] — curated VLM reading lists
