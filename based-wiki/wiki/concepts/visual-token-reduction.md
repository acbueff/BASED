---
type: concept
title: "Visual Token Reduction (Long Video/Image VLMs)"
aliases: [token merging, token pruning, VisionZip, LLaVA-Mini, Matryoshka tokens]
tags: [efficiency, token-selection, vision, video]
key_papers: [potatochka-vlm-collection, junha2024-vlm-list, he2025-audiomarathon]
based_role: "The A2/A3 lever for long video: cut the exploding visual-token count so a VLM can span many frames — the vision counterpart of audio token pruning."
---

# Visual Token Reduction (Long Video/Image VLMs)

## Definition
Reducing the number of visual tokens fed to (or cached by) a VLM — via merging, pruning, or nested granularity —
to make long/multi-image/video context tractable.

## Intuition
A single image is hundreds of tokens; a long video is astronomically many. Unlike audio (temporal continuity),
visual redundancy is **spatial/semantic**, so similarity-based merging/pruning works well — which is *why*
naive transfer of these methods to audio fails ([[audio-token-pruning]]).

## Variants ([[potatochka-vlm-collection]], [[junha2024-vlm-list]])
- **Token merging (ToMe)** — merge similar patch tokens.
- **FastV** — drop low-attention visual tokens after layer 2 (origin of the audio FastV baseline).
- **VisionZip** — "longer is better but not necessary": keep an informative subset.
- **AIM** — token merging + pruning combined.
- **LLaVA-Mini** — compress an image to *one* vision token.
- **Matryoshka Multimodal** — nested token granularities (choose budget at inference).
- **HiRED / SparseVLM** — attention-guided dropping / sparsification.

## Role in BASED
The A2/A3 baseline set for long-video efficiency. A BASED long-video method must beat these on the
accuracy–token-count front (analogous to beating Frame/SnapKV on audio). Pair with [[video-rope]] (position)
and A5 memory to reach hour-scale video. The lesson for cross-modal transfer: spatial-redundancy pruners do
**not** port to audio — modality-specific structure matters.

## Key Papers
[[potatochka-vlm-collection]] · [[junha2024-vlm-list]] · [[he2025-audiomarathon]] (audio contrast)

## See Also
- [[audio-token-pruning]] — the audio counterpart (and why transfer fails)
- [[video-rope]] · [[mmlongbench]] · [[kv-eviction]]
