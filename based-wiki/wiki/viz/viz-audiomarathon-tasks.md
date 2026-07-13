---
type: viz
title: "AudioMarathon: per-task human–model gap (A1/A5 openings vs WALL)"
script: viz/scripts/audiomarathon_tasks.py
tags: [long-context-audio, evaluation, visualization]
---

# AudioMarathon: human vs. best model per task

![[viz/images/audiomarathon_tasks.png]]
*Human vs. best-model score per task (He et al. 2025, Table 3), with the gap labelled. Large gaps on
**SER/ASC/SD/ER/SAR** (speaker/entity/scene tracking) are the openings; **MC/SGR** are saturated (the WALL).*

## What it shows
The human–model gap is concentrated in speaker/entity/temporal tasks (A5) — not in music/gender classification
(the WALL). BASED should target the labelled-gap tasks.

## See Also
- [[audiomarathon]] · [[long-range-memory-persistence]] · [[viz-voicegiraffe-memory]]
