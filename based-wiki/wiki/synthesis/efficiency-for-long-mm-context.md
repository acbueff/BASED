---
type: synthesis
title: "Efficiency for Long MM Context: Why Vision Tricks Don't Port to Audio"
source_count: 6
themes: [token-pruning, kv-eviction, continuous-tokens, modality-structure]
---

# Efficiency for Long MM Context: Why Vision Tricks Don't Port to Audio

## Thesis
The A3 efficiency levers (token pruning, KV eviction, cheaper token representations) are all necessary for long
MM context, but **the right policy is modality-specific**: audio redundancy is *temporal continuity*, whereas
visual redundancy is *spatial/semantic*. Naive transfer of vision efficiency methods to audio destroys the very
cues long-audio tasks need. A BASED efficiency win must respect audio's temporal structure — and can additionally
attack cost at the representation level (continuous tokens).

## Evidence
1. **Cost origin.** Audio encoders emit ~12.5–25 tokens/s → a 5-min clip ≈ 7,500 tokens → quadratic attention
   ([[audiomarathon]]). Long video is worse (thousands of tokens per minute).
2. **Vision pruning ≠ audio pruning.** FastV (attention) and DART (redundancy) are strong for vision tokens
   ([[visual-token-reduction]]) but on audio they delete brief phonetic cues / rare temporal events, collapsing
   ASR (FastV@20% deleted "the" 451×). The audio-tailored **Frame** (time-aligned subsampling) is the Pareto
   winner ([[audio-token-pruning]]).
3. **KV eviction has the same trap.** Attention-mass policies (H2O/TOVA) risk temporal-coherence loss; SnapKV's
   neighbor-preserving clustering is the best baseline, but hour-scale audio still needs a temporally-aware
   policy ([[kv-eviction]]).
4. **Representation-level savings.** Continuous VAE latents ([[discrete-vs-continuous-audio-tokens]], [[calm]])
   reach codec-level quality without deep RVQ hierarchies, and a one-step consistency head makes decoding faster
   than discrete — cutting cost *before* any pruning.
5. **Connector as compression.** The Q-Former already compresses encoder frames to a few tokens; done wrong it
   collapses and loses paralinguistics ([[q-former-connector]]) — a place to save tokens *and* keep cues.

## Counter-Evidence
- Pruning can *help* some models (Qwen2.5-Omni-3B improves under light pruning) — so "compression hurts" is not
  universal; the win is a policy that helps *and* generalizes across tasks.
- Efficiency alone doesn't satisfy the hard rule unless accuracy is held — a faster-but-worse method fails.

## Concrete proposals for BASED
- **Temporally-structured compression** (P2 in [[where-to-beat-baselines-mmllm]]): combine Frame-style prefill
  pruning + a temporally-aware eviction policy; benchmark against Frame/SnapKV via [[kvpress]] on [[audiomarathon]].
- **Representation + window stack**: continuous tokens (fewer tokens/sec) + Partial YaRN (longer window) +
  temporal compression — attack cost at three levels while holding accuracy.
- Always report the **accuracy–cost Pareto**, not a single operating point (DEC-style honesty).

## See Also
- [[audio-token-pruning]] · [[kv-eviction]] · [[discrete-vs-continuous-audio-tokens]]
- [[token-pruning-vs-kv-eviction]] · [[where-to-beat-baselines-mmllm]]
