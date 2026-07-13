---
type: entity
subtype: dataset
title: "LAION-Disco-12M"
tags: [dataset, music, generation]
based_role: "The music training corpus for CALM's continuous-latent music LM (A6 generation)."
---

# LAION-Disco-12M

## Overview
A large music dataset; [[calm]] trains its music continuation model on a ~400K-song / ~20K-hour subset (32 kHz
mono) for broad-genre coverage.

## Role in BASED
The generation-side corpus behind the continuous-vs-discrete result ([[discrete-vs-continuous-audio-tokens]]);
relevant if a BASED direction touches audio generation rather than understanding.

## Key References
[[rouard2025-calm]]

## See Also
- [[calm]] · [[consistency-models-audio]]
