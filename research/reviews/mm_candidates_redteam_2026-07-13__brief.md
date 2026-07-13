# RED-TEAM BRIEF — BASED-MM method-candidate shortlist (2026-07-13)

First: state exactly which model/family you are (self-identify). Then attack the following research plan as a
hostile but expert reviewer. Your ONE core question: **why will each candidate ALSO die on the walls this
program has already hit — the ≤9B reader/production wall, retrieval-panel saturation, tiny effect sizes, or
"efficiency-paper-in-disguise" — and which kill-gate is mis-designed or missing?** Be concrete and numeric.

## Program state (honest)
Mandate (human, non-negotiable): submit a METHOD that BEATS the standard baselines AND a retrieval panel
(BM25 + dense + cross-encoder reranker + IRCoT + full-context, or modality analogue) on ACCURACY, on a real
public benchmark, at ~7-9B. Efficiency-only, boundary papers, matching, or beating-only-a-collapsed-base do
NOT count. Everything so far died: text extraction (reader wall), video counting (post-representational
production wall: query-conditioned features separate present/absent at AUC 0.884 but the model can't produce
the count; static features at chance 0.525), LVOmniBench (7B reader near-floor even given oracle evidence),
O13 (dense retrieval saturates the oracle ceiling on entity-anchored factoid QA — no selector can beat
retrieval there), CG-Bench relational-join (join recall 0.364 < CLIP-alone 0.375).

## The reframe
Stop trying to out-retrieve the panel. Instead: beat FULL-CONTEXT (and the panel) in the **position-dilution
regime** — 64K-128K inputs where full-context is feasible but LOSSY for a frozen 7-9B model — via
query-conditioned selection/recalibration/adaptation. Verified supporting facts (all fetched from source
2026-07-13):
- MMLongBench (arXiv 2505.10610, NeurIPS'25): 5 categories × 5 standardized lengths 8K-128K; Qwen2.5-VL-7B
  ICL cell degrades 95.6→46.2 from 8K→128K; VRAG = gold passages at KNOWN positions among Wikipedia
  distractors (white-box retrieval-recall scorable); NO selection/compression/recalibration method has ever
  been evaluated on it (2 independent citation sweeps).
- Exceed-full-context existence proofs: ReFreeKV (2502.16886) +2.63% over full cache on Qwen2.5-7B via
  threshold-free adaptive budgets; GUI-KV (2510.00536) +4.1% step accuracy over full cache; STaR-KV
  (2606.01790) 49.94 vs 49.75; "Make Each Token Count" (2605.09649) +14% MMDU at ≤16K with TRAINED
  QUERY-AGNOSTIC gates (nearest occupant — differentiation = query-conditioning + 64K-128K + retrieval panel);
  LongLLMLingua +21.4% (GPT-3.5); STRING (2410.18745) +3.0 RULER@128K on Llama-3.1-8B via training-free
  position-ID remapping (+15 to +31 at 70B-class); DySCO (2602.22175) +6.7pp LongBenchV2 on Qwen3-8B via
  retrieval-head attention-logit bias; text-TTT 2512.13898 +12.6/+14.1pp (Qwen3-4B) targeting "score
  dilution"; EASE-TTT (2606.06906) beats full-context AND RAG at 0.6-1.7B text.
- Audio: AudioMarathon (2510.07293, hosted, 90-300s): every pruning/KV method in the paper LOSES to full
  context, but HeadRouter (2604.23717) since claims 101.8-103.0% of vanilla at 70% tokens on Qwen2.5-Omni
  3B/7B; SpeechPrune +29 pts (own benchmark). Hour-scale: ≤9B E2E collapses (VoiceGiraffe E2E 4.4-44.5 vs
  cascaded 38-63); nothing ≤9B beats a strong cascade at hour scale.
- Video-side training-free selection panel tops out at +1.5 to +6 over uniform at 7B (AKS/BOLT/AdaReTaKe/
  ReKV); video-SALMONN S (trained streaming, 8B) sits above all of them and no streaming paper runs a
  retrieval panel.

## The candidates (attack each)
**C1 (flagship) — query-conditioned, threshold-free KV/token selection; frozen Qwen2.5-VL-7B; MMLongBench
64K/128K.** Same model, same input; score KV at head/subspace granularity with the model's own query→context
attention (our O13 probe already built a training-free query-dependent attention selector with 100% vs 37-40%
gold recall and a wrong-query kill); ReFreeKV-style norm-retention stopping (no budget knob). Beat:
full-context, VRAG retrieve-then-read (BM25+BGE dense+reranker; ColPali for doc pages), SnapKV/LOOK-M/MEDA at
matched budgets, random-selection control, wrong-query control. KILL-GATE KG1 (~1 GPU-day, inference-only,
pinned ~150-item subset, VRAG+DocVQA+ICL cells at 64K+128K): arms = full-context / ORACLE-selection (gold
evidence only) / dense-retrieve-then-read / random-truncation. Pre-registered: LB95(oracle − full) ≥ +8pts AND
LB95(oracle − max(retrieval, random)) ≥ +5pts, else the cell dies (the O13 CRUX, inverted).
**C2 — training-free M-RoPE position-ID remapping (STRING port) + optional retrieval-head logit bias (DySCO
port) on the same arena.** KILL-GATE KG2 (rides KG1's subset, ½ GPU-day): remap vs vanilla at 128K,
pre-register LB95 ≥ +3pts on ≥1 category; plus a data-only M-RoPE relative-distance under-training census as
the Figure-1 mechanism evidence.
**C3 — per-instance test-time adaptation (EASE-TTT/2512.13898 multimodal port): query-side LoRA, evidence-
aligned attention supervision, frozen base answers from full context.** KILL-GATE KG3 (rides KG1's subset):
ORACLE attention-steering — inference-only logit bias toward the KNOWN gold positions in VRAG; if oracle
steering closes <50% of the 8K→128K degradation gap, TTT toward it is dead.
**C4 — query-conditioned audio span selection on AudioMarathon** (beat full-context + the paper's own sweep +
HeadRouter + a self-run Whisper-cascade). KILL-GATE KG4: oracle gold-span-only vs full-context on Omni-7B on
span-annotated tasks; plus reproduce HeadRouter's number as the real bar.
**C5 (parked) — query-conditioned memory-WRITE policy for streaming AV** (everything published is
query-agnostic at write; but must beat VST-7B (2603.12262) and video-SALMONN S; heavy training).

## Attack questions (answer ALL, numbered)
1. C1: MMLongBench VRAG is entity-anchored factoid QA over text passages — is this O13 again (dense retrieval
   saturates; CI hi ≤ +0.035)? Does ANY category cell survive both "retrieval can't saturate" AND "reader is
   competent given evidence"? Which cells would YOU pre-register?
2. C1: is the win just "long context is padding; truncation wins" (the ICL cell: random 8K truncation beats
   128K full-context trivially)? How must the bars be written so reviewers can't call it a truncation artifact?
3. C2: STRING gave only +3.0 at 8B (the big gains were 70B+). PAS (2511.10979)/SoFA (2503.13792) adjacency.
   Is C2 an incremental port with a sub-noise effect at our scale?
4. C3: per-instance TTT at 128K on one 96GB GPU — realistic latency/VRAM? Is the oracle-steering gate (KG3) a
   valid proxy for what TTT can learn? What's the killer confound?
5. C4: with HeadRouter already at 103% of vanilla, is there ≥ +3-5pts of genuine query-conditioned headroom
   left on AudioMarathon at 7B? Is minutes-scale "long-context" branding a reviewer kill?
6. Cross-cutting: effect sizes. Realistic aggregate deltas at 128K seem to be +2 to +7 (RetMask +2.28 trained;
   MMProLong trained recipe 64K 52.24→59.56). What n / how many buckets do we need for LB95>0 on a +3-5pt
   effect, and is the pinned-150 subset big enough?
7. Cross-cutting: which candidate would YOU fund first and why? Is there a structurally better method class
   we are STILL missing after all these sweeps?
8. The panel: we propose the MMLongBench panel = full-context + retrieve-then-read (BM25/BGE/reranker/ColPali)
   + matched-budget compression (SnapKV/LOOK-M/MEDA/FastV) + random + wrong-query controls + agentic
   map-reduce cited as baseline-class. Would a hostile reviewer accept this as "the standard baselines," and
   what's missing?

Output: numbered answers, each with a verdict (KILL / SURVIVES-IF / SHIP-RISK) + the single strongest concrete
fix. No praise. Numbers over vibes.
