---
type: paper
title: "Audio ML Papers (audiomlpapers.com) — weekly feed"
authors: [audiomlpapers.com]
year: 2026
arxiv: null
source_url: https://audiomlpapers.com/
tags: [resource, aggregator, audio-language, weekly-feed]
modality: audio
based_relevance: peripheral
based_connection: "A weekly-scored aggregator of new audio-ML papers; BASED's live discovery feed for emerging LALM connector/efficiency/long-context work (A3/A6)."
---

# Audio ML Papers — weekly feed (resource)

## TL;DR
An automatically-curated, ML-relevance-scored feed of new audio-ML papers (weekly), with per-paper analyses
(methodology, evaluation, reproducibility, limitations). Not a paper — BASED's live radar for the audio side.
It surfaces exactly the connector/representation and efficiency work that bears on A3/A6.

## Notable recent entries (mined, week of Jul 2026)
- **ORCA — Groupwise Orthogonal Connectors for ALMs** (NTU): diagnoses **Q-Former connector collapse** (output
  vectors collapse to one direction; speakers become indistinguishable, paralinguistic cues lost) and fixes it
  by splitting queries into groups with orthogonality constraints. +26.4 pts on SAKURA multi-hop (75.2%,
  beating an 8B Audio-Flamingo-3), 12× less query redundancy, 75× more cross-speaker variance. → [[q-former-connector]]
- **TRACE-EVC**: instruction-guided *relative* emotional voice conversion via source-anchored rectified flow.
- **Flowley**: single-stage video-to-audio with Progressive Soft-masked Cross-Attention (zero extra attention cost).

## Ideas for BASED
- **A6 direct hit**: ORCA shows the *connector* is a major, cheap lever for preserving the paralinguistic cues
  that [[voicegiraffe]] finds models fail on — a group-orthogonal / capacity-preserving connector is a
  buildable component of a BASED long-audio method.
- Use the feed to keep the baseline panel current; promote any paper that becomes a direct A1/A3 baseline to
  its own page.

## See Also
- [[audiomlpapers-best]] — the all-time canon from the same source
- [[q-former-connector]] — the connector-collapse concept ORCA addresses
- [[voicegiraffe]] — where paralinguistic/connector quality is measured
