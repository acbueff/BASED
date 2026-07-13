---
type: overview
title: "BASED-MM: Long Context in Audio & Visual Language Models"
last_updated: 2026-07-08
---

# BASED-MM Overview — Long Context in Audio & Visual LMs

## Why this wiki exists

BASED's charter (`../MISSION.md`) demands a long-context method that **beats the standard baselines** on
accuracy, not one that merely characterizes a boundary. The text-only version of that fight is hard: on
single-hop factoid QA, dense retrieval already equals the oracle (HASTE's "WALL"), and BM25 is a brutal
baseline. This wiki asks whether the **multimodal** long-context frontier — hour-scale **audio** and
long **video** — offers more room, because the measured evidence says current models degrade sharply and
sit far below human performance there.

The short answer from the literature: **yes, there is room, and it is concentrated in a few places.**
Minute-to-hour audio understanding, multi-hop event tracking, and long-range memory persistence are all
*unsaturated* and show a large human–model gap; short single-domain classification is *saturated* and is a
WALL. This overview catalogs the frontier (A1–A6), the baselines a BASED method must beat, and the
benchmark/dataset map.

## The BASED-MM frontier (A1–A6)

| Aim | Frontier | Status (evidence) | Where it's measured |
|-----|----------|-------------------|---------------------|
| **A1** | Long-context **audio** understanding (min→hour) | Unsaturated; best LALM 70.5 avg vs human 87.6 on [[audiomarathon]]; only 1 model beats humans on [[voicegiraffe]] | [[audiomarathon]], [[voicegiraffe]] |
| **A2** | Long-context **video/visual** understanding | NIAH is a weak proxy; DocVQA best broad proxy | [[mmlongbench]] |
| **A3** | **Efficiency** for long MM context (pruning / KV eviction / continuous tokens) | Audio tokens are ~7,500 for 5 min; naive pruning breaks ASR; continuous tokens beat discrete on quality *and* speed | [[audio-token-pruning]], [[kv-eviction]], [[discrete-vs-continuous-audio-tokens]] |
| **A4** | **Positional / context extension** for MM | Training-free RoPE extension (Partial-YaRN) works if it decouples modalities; VideoRoPE/TMRoPE for A/V sync | [[positional-extension]], [[video-rope]] |
| **A5** | **Long-range memory persistence & multi-hop aggregation** | The biggest opening — humans beat models on Event Tracking; models good at salient causal cues, bad at sparse-event memory | [[long-range-memory-persistence]], [[multi-hop-audio-reasoning]] |
| **A6** | **Representation / connector** quality | Q-Former connectors collapse (paralinguistic cues lost); discrete audio codecs lose fidelity | [[q-former-connector]], [[discrete-vs-continuous-audio-tokens]] |

## The baseline catalog (what a BASED-MM method must beat)

The multimodal analogues of BM25/dense/RAG/full-context. A winning method must beat the best of these on a
task family a practitioner would actually reach for.

| Baseline | What it is | Where it's strong / weak | Entity/Concept |
|----------|-----------|--------------------------|----------------|
| **Full-context E2E LALM** | Feed the whole audio into a native long-context model | Strong when the model natively handles hour-scale (Qwen3.5-Omni-Plus); dilutes for weaker models | [[cascaded-vs-e2e-inference]] |
| **Cascaded caption aggregation** | Sliding-window caption → concatenate → text LLM answers | Stabilizes small models overwhelmed by long audio; loses paralinguistic/timing detail (info bottleneck) | [[cascaded-vs-e2e-inference]] |
| **Reasoning-enhanced cascading** | Captions → strong external LRM (GPT-5.2 / Gemini-3.1) | +22% for weak LALMs; can *hurt* strong proprietary models (LRM becomes the bottleneck) | [[cascaded-vs-e2e-inference]] |
| **Token pruning** | Drop audio/visual tokens at prefill (FastV, DART, Frame, Random) | Frees compute; attention-based pruning breaks temporal ASR cues | [[audio-token-pruning]], [[fastv]], [[dart]] |
| **KV-cache eviction** | Drop KV entries at decode (SnapKV, H2O, TOVA, KNorm, StreamingLLM) | Cuts memory; aggressive eviction disrupts temporal coherence | [[kv-eviction]], [[snapkv]], [[streamingllm]] |
| **RAG over captions / segments** | Retrieve relevant clips/captions then answer | Cheap; misses cross-segment multi-hop evidence | [[retrieval-augmentation]] |

**The BM25-analogue lesson**: just as BM25 is the text baseline that is embarrassingly hard to beat,
**cascaded caption aggregation + a strong LRM** is the multimodal baseline that is embarrassingly strong —
on [[voicegiraffe]] it lifts open-source LALMs from ~37% to ~55% overall. A BASED-MM method must beat this,
not just beat a raw E2E LALM.

## The measured openings vs. the WALL

Carried over from HASTE's methodology (oracle upper bounds + "why would anyone use this?"):

- **OPENING — long-range memory / event tracking (A5).** On [[voicegiraffe]], models score 4–38% *lower* on
  Event Tracking than Causal Alignment; humans score *higher* on Event Tracking. Models can reason over
  salient cues once localized but cannot memorize/retrieve sparse event states over hour-scale context. This
  is the cleanest "oracle ≫ baseline" gap.
- **OPENING — hour-scale degradation (A1).** Every inference mode degrades with duration; even the best drop
  several points from short→long. Native long-context capacity, not reasoning, is the bottleneck.
- **OPENING — paralinguistic / pitch perception (A6).** Pitch is a *shared* failure mode (open-source 37.8%,
  proprietary 50.6% on [[voicegiraffe]]); cascading destroys these cues.
- **OPENING — efficiency without accuracy loss (A3).** Audio tokens carry strong temporal dependencies; naive
  or attention-based pruning removes phonetic cues. A pruning/eviction policy that keeps accuracy *and* cuts
  cost is a genuine win (see [[audio-token-pruning]]).
- **WALL — short single-domain classification.** Music-genre/scene classification is ~100 F1 for the top
  LALMs; do not build a method whose only win is here.

## The landscape in one paragraph

**Audio (LALMs)**: an audio encoder (Whisper / AF-Whisper / wav2vec2 / HuBERT / CLAP-style) → a connector
(Q-Former or projector) → a text LLM; token rates are ~12.5–25 tokens/s so minutes of audio = thousands of
tokens (A3). Generation-side, discrete RVQ codecs are being displaced by **continuous** latent LMs
([[discrete-vs-continuous-audio-tokens]], [[calm]]). **Vision/Video (VLMs)**: a vision encoder (SigLIP/CLIP)
→ projector/resampler → LLM; long video explodes the visual-token count, so token merging/pruning and
position schemes (VideoRoPE) dominate. Both fields converge on the same three levers this wiki tracks:
**context extension (A4), token/KV compression (A3), and memory/aggregation (A5).** See
[[based-integration]] for the per-source map and the surveys [[lin2025-vlm-survey-26k]], [[luo2026-lalm-survey]],
[[su2025-alm-survey]], and [[liu2025-lclm-survey]] for the field-wide taxonomies.

## See Also
- [[index]] — full catalog
- [[based-integration]] — per-source → A# map
- [[where-to-beat-baselines-mmllm]] — synthesis: the buildable wins
- [[cascaded-vs-e2e-inference]] — the core baseline axis
- [[long-range-memory-persistence]] — the biggest opening (A5)
