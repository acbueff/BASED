---
type: paper
title: "A Survey of Large Audio Language Models: Generalization, Trustworthiness, and Outlook"
authors: [Luo, Zhou, Wang, Lin, Xiao, Shao, Zhang, Li, Yu, Lyu, "et al."]
year: 2026
arxiv: "2605.20266"
source_url: https://arxiv.org/abs/2605.20266
tags: [survey, audio-language, trustworthiness, architecture]
modality: audio
based_relevance: medium
based_connection: "Field-wide taxonomy of LALM architectures + alignment; frames how the shift to unified end-to-end audio LMs expands capability (and attack surface) — orients BASED's A1/A6 architecture choices."
---

# A Survey of Large Audio Language Models (Generalization, Trustworthiness, Outlook)

## TL;DR
A comprehensive survey of Large Audio Language Models (LALMs): the architectural innovations and alignment
algorithms behind emergent audio reasoning, the transition to **unified end-to-end** frameworks that integrate
continuous acoustic signals, and a trustworthiness taxonomy (hallucination, robustness, safety, privacy,
fairness, authentication). For BASED it is the map of *how LALMs are built* (encoder → connector → LLM;
end-to-end vs cascaded) and where their long-context/robustness gaps sit (A1/A6).

## Key Contributions
1. A taxonomy of LALM **architectures** (audio encoder + connector + LLM; discrete-token vs. continuous;
   cascaded ASR+LLM vs. end-to-end) and **alignment** algorithms.
2. Analysis of how end-to-end unification + continuous acoustic signals expand capability *and* attack surface
   (cross-modal jailbreaking, acoustic backdoors, biometric privacy).
3. Six trustworthiness pillars and a "Defense-in-Depth" roadmap (causal auditory world modeling, intrinsic
   representation engineering).

## Ideas for BASED
- **A6 architecture framing**: the survey's discrete-vs-continuous and cascaded-vs-end-to-end axes are exactly
  BASED's design choices; cross-reference [[discrete-vs-continuous-audio-tokens]] and
  [[cascaded-vs-e2e-inference]]. The end-to-end continuous direction ([[calm]]) is the efficiency lever.
- **A1 outlook**: use its taxonomy to enumerate LALM baselines and to justify a long-context method as an
  orthogonal, under-served axis relative to the safety-heavy literature it catalogs.
- Trustworthiness is out-of-scope for BASED's hard rule (it's an accuracy-win program), but privacy/robustness
  of long-audio memory could be a secondary framing.

## Limitations
Survey (no new results); trustworthiness-centric, so long-context method detail is shallow — pair with
[[audiomarathon]]/[[voicegiraffe]] for the empirical long-audio picture.

## See Also
- [[su2025-alm-survey]] — the audio-centric-tasks survey (complementary)
- [[discrete-vs-continuous-audio-tokens]] · [[cascaded-vs-e2e-inference]]
- [[audiomarathon]] · [[voicegiraffe]] — the empirical long-audio benchmarks
- [[qwen2.5-omni]] · [[salmonn]] · [[audio-flamingo-3]]
