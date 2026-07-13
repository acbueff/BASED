---
type: synthesis
title: "Where a BASED-MM Method Can Actually Beat the Baselines"
source_count: 8
themes: [long-range-memory, cascaded-baseline, efficiency, positional-extension, hard-rule]
---

# Where a BASED-MM Method Can Actually Beat the Baselines

## Thesis
Under BASED's hard rule (beat the standard baselines, don't characterize a boundary), the multimodal
long-context literature points to **one strong opening and one strong baseline to beat**: the opening is
**long-range memory / event tracking (A5)**; the baseline to beat is **cascaded caption aggregation + a strong
external LRM** — the multimodal "BM25". A BASED win means beating *that* baseline on a task family practitioners
reach for (meetings, podcasts, broadcasts, long video), not beating a raw E2E model.

## Evidence
1. **The A5 gap is clean and human-verified.** On [[voicegiraffe]], models score 4–38% *lower* on Event
   Tracking than Causal Alignment; **humans score higher** on Event Tracking. Models reason over salient cues
   once localized but cannot persist sparse event states over hours. [[audiomarathon]] corroborates: the
   largest human–model gaps are on speaker/entity-tracking (SER/SAR).
2. **Duration always hurts.** Every inference mode degrades with length ([[voicegiraffe]] E2E 61.7→55.1,
   cascaded 66.0→60.5). Native long-context capacity — not reasoning — is the bottleneck.
3. **The cascaded+LRM baseline is brutal.** It lifts open-source LALMs 37.2→55.4 overall; a method that only
   matches it fails the hard rule. But it has an **information bottleneck**: it loses paralinguistics, exact
   timing, and subtle sound distinctions (fatal on Temporal Localization / Paralinguistic / Audio Event).
4. **Efficiency is a genuine win only if accuracy holds.** [[audiomarathon]] shows naive/attention pruning
   breaks temporal ASR, but a time-aligned pruner (Frame) keeps accuracy at 1.8× speedup — headroom on the
   accuracy–latency Pareto front (A3).
5. **Cheap levers exist and stack.** Partial YaRN extends the audio window training-free ([[positional-extension]]);
   continuous tokens cut per-second cost ([[discrete-vs-continuous-audio-tokens]]); orthogonal connectors
   preserve paralinguistic cues ([[q-former-connector]]).

## Counter-Evidence / risks
- **The WALL**: short single-domain classification is near-saturated (MC ~100). A method winning only there
  does not count.
- **Strong native models exist**: Qwen3.5-Omni-Plus already beats humans on [[voicegiraffe]] via E2E — a BASED
  method must beat it or beat cascaded+LRM in the regime where such models still degrade (duration, event
  tracking), ideally at a smaller size.
- **Cascading is cheap and strong** — matching it is not a contribution.

## Concrete proposals for BASED
1. **P1 — Persistent episodic memory for long audio (A5).** Give an E2E LALM a streaming write/retrieve memory
   of sparse events; **success bar**: beat *reasoning-enhanced cascading* on [[voicegiraffe]] Event Tracking
   *and* preserve Tier-1 perception (where cascading's bottleneck loses). Oracle upper bound = gold-event memory.
2. **P2 — Temporally-structured token/KV compression (A3).** A pruner+eviction policy tailored to audio temporal
   continuity; **success bar**: dominate Frame/SnapKV on the accuracy–latency/memory Pareto on [[audiomarathon]].
3. **P3 — Window-extension + memory stack (A1/A4).** Partial YaRN (or VideoRoPE for video) + P1 memory; beat the
   base model *and* cascaded+LRM at hour scale.
4. **Method discipline (inherited)**: pre-registered bars, oracle upper bounds, paired-bootstrap/McNemar,
   wrong-query controls, cheap zero-train gates before expensive builds; report by task family, no cross-family
   averaging.

## See Also
- [[long-range-memory-persistence]] · [[cascaded-vs-e2e-inference]] · [[multi-hop-audio-reasoning]]
- [[efficiency-for-long-mm-context]] · [[overview]] · [[based-integration]]
