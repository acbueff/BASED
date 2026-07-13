---
type: entity
subtype: dataset
title: "VoxCeleb (VoxAge / VoxGender)"
tags: [dataset, speaker, paralinguistic]
based_role: "Speaker-characteristic source for AudioMarathon's SAR/SGR — probes the paralinguistic/speaker-tracking opening (A5/A6)."
---

# VoxCeleb (VoxAge / VoxGender)

## Overview
VoxCeleb (Nagrani et al., 2017) is a large in-the-wild speaker dataset from celebrity interview videos. Its
metadata yields **VoxAge** (age) and **VoxGender** (gender) tasks used for Speaker Age/Gender Recognition in
[[audiomarathon]].

## Role in BASED
Feeds the speaker-characteristic tasks where models most trail humans (A6 paralinguistics, A5 speaker tracking
over long audio). Related paralinguistic failures (pitch, gender) are quantified in [[voicegiraffe]].

## Key References
[[audiomarathon]] · [[voicegiraffe]]

## See Also
- [[q-former-connector]] · [[long-range-memory-persistence]]
