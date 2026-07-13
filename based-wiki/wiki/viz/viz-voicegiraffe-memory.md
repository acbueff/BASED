---
type: viz
title: "VoiceGiraffe: the Event-Tracking memory bottleneck (A5)"
script: viz/scripts/voicegiraffe_memory.py
tags: [long-range-memory-persistence, evaluation, visualization]
---

# VoiceGiraffe: Causal Alignment vs. Event Tracking

![[viz/images/voicegiraffe_memory.png]]
*Causal Alignment (x) vs. Event Tracking (y), numbers from Ye et al. 2026 Table 2. Models fall **below** the
diagonal (Causal > Event = memory bottleneck); the **human** star sits **above** it. This asymmetry is BASED's
cleanest A5 opening.*

## What it shows
LALMs reason over salient causal cues better than they track sparse events over hours; humans do the opposite.
A BASED method with persistent episodic memory should push points *up toward/above* the diagonal — beating
reasoning-enhanced cascading on Event Tracking (see [[where-to-beat-baselines-mmllm]]).

## See Also
- [[voicegiraffe]] · [[long-range-memory-persistence]] · [[viz-audiomarathon-tasks]]
