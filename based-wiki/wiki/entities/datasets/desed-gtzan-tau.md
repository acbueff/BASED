---
type: entity
subtype: dataset
title: "DESED / GTZAN / TAU Urban (audio scene & event sources)"
aliases: [DESED, GTZAN, TAU Urban Acoustic Scenes]
tags: [dataset, sound-event, music, acoustic-scene]
based_role: "Sound/music/scene sources for AudioMarathon's Audio Classification tasks (SED/MC/ASC) — the near-WALL end of the audio spectrum."
---

# DESED / GTZAN / TAU Urban

## Overview
- **DESED**: domestic-environment **sound event detection** with strong (timed) annotations over 10 classes.
- **GTZAN**: 1,000 30-s tracks over 10 **music genres** (MC).
- **TAU Urban Acoustic Scenes 2019**: 10 acoustic **scenes** across European cities (ASC).

## Role in BASED
Sources for AudioMarathon's Audio Classification group (SED/MC/ASC). These tasks are near-saturated for top
LALMs (MC ~100) — the **WALL**: do not build a method whose only win is here. DESED's timed events are, however,
useful for temporal-localization stress (A5-adjacent).

## Key References
[[audiomarathon]]

## See Also
- [[audiomarathon]] · [[multi-hop-audio-reasoning]]
