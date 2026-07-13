---
type: entity
subtype: tool
title: "DART"
tags: [tool, token-pruning, efficiency, redundancy]
based_role: "Redundancy-guided token pruning baseline (A3); discards rare temporal segments on audio."
---

# DART

## Overview
DART (Wen et al., 2025, "Duplication matters more") prunes by **redundancy** — dropping tokens similar to others
rather than low-attention ones. Strong for over-represented signals.

## Role in BASED
A key [[audio-token-pruning]] baseline. On [[audiomarathon]], DART's redundancy focus discards **rare temporal
segments**, hurting fine-grained speech tasks under aggressive ratios. Good where redundancy is high (music),
risky for speech.

## Key References
[[audiomarathon]] · [[he2025-audiomarathon]]

## See Also
- [[fastv]] · [[audio-token-pruning]] · [[visual-token-reduction]]
