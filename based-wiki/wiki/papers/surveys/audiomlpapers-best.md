---
type: paper
title: "Audio ML Papers — Best of All Time (audiomlpapers.com/best)"
authors: [audiomlpapers.com]
year: 2026
arxiv: null
source_url: https://audiomlpapers.com/best
tags: [resource, canon, audio-language, codecs, encoders]
modality: audio
based_relevance: peripheral
based_connection: "The audio-ML canon — the encoder/codec/generation foundations BASED builds on (Whisper, WavLM, HuBERT, EnCodec/SoundStream/DAC, AudioLM, VALL-E, MusicGen, CLAP)."
---

# Audio ML Papers — Best of All Time (resource)

## TL;DR
A curated "best of all time" ranking of foundational audio-ML papers from the same aggregator. It is the canon
of building blocks that every LALM inherits — the audio **encoders**, **codecs**, and **generative** systems
that determine BASED's token rates, representations, and baselines.

## The canon (mined, BASED-grouped)
- **Self-supervised encoders (the LALM front-end)**: *WavLM* (89), *HuBERT*, *wav2vec 2.0*, *Whisper* (84) —
  the encoders feeding the connector; their frame rates set the audio-token cost that A3 attacks.
- **Neural audio codecs (discrete tokens)**: *SoundStream* (RVQ, enabled AudioLM), *EnCodec*, *DAC / improved
  RVQGAN* — the discrete-token substrate that [[calm]] argues to replace with continuous latents (A6).
- **Audio/speech language models**: *AudioLM*, *VALL-E* (codec LM zero-shot TTS), *AudioPaLM* (LLM that speaks +
  listens), *Moshi* (real-time speech-text dialogue), *Audio Flamingo* (few-shot ALM), *YuE* (long-form music).
- **Text-to-audio / TTS**: *MusicGen*, *AudioGen*, *AudioLDM(2)*, *Voicebox*, *F5-TTS*, *NaturalSpeech*,
  *HiFi-GAN*, *DiffWave*, *WaveNet* (92, the origin).
- **Contrastive audio–text**: *CLAP* (audio concepts from language) — the audio analogue of CLIP.

## Ideas for BASED
- **A6 substrate choice**: the codec canon (SoundStream/EnCodec/DAC) vs. continuous-VAE ([[calm]]) is the exact
  discrete-vs-continuous decision — [[discrete-vs-continuous-audio-tokens]].
- **A3 cost origin**: encoder frame rates (Whisper/WavLM) explain the ~12.5–25 tokens/s that makes long audio
  expensive; a BASED efficiency method should be justified against these encoders' output rates.
- Foundations index; not a long-context source itself — pair with [[audiomarathon]]/[[voicegiraffe]].

## See Also
- [[audiomlpapers-feed]] — the weekly feed
- [[discrete-vs-continuous-audio-tokens]] · [[calm]]
- [[whisper]] · [[qwen2.5-omni]]
