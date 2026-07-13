---
type: entity
subtype: tool
title: "FastV"
tags: [tool, token-pruning, efficiency, vision, audio]
based_role: "Attention-based token pruning baseline (A3); works for vision but breaks temporal ASR when ported to audio."
---

# FastV

## Overview
FastV (Chen et al., ECCV 2024) is a plug-and-play inference accelerator that prunes low-attention tokens after
layer 2 ("an image is worth 1/2 tokens after layer 2"), originally for VLMs.

## Role in BASED
The canonical **attention-based** pruning baseline in [[audio-token-pruning]]. On audio ([[audiomarathon]]) it
mis-fires: attention pruning deletes high-frequency words, collapsing ASR (FastV@20% deleted "the" 451×). A
BASED audio pruner must beat FastV *and* preserve temporal cues.

## Key References
[[audiomarathon]] · [[he2025-audiomarathon]]

## See Also
- [[dart]] · [[audio-token-pruning]] · [[visual-token-reduction]]
