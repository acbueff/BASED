# DEEP RESEARCH RESULT — Candidate long-context methods vs the composed panel (2026-07-06)

**Provenance.** Produced by the deep-research harness run `wf_d68e14a1-ebe` (5 search angles → 22 primary
sources fetched → ~110 falsifiable claims extracted → 3-vote adversarial verification). The org's monthly
spend limit was hit mid-verification: **17 claims fully verified (3-0 or 2-1), 1 refuted, 7 left unverified**
(all unverified claims are flagged inline below). Synthesis was done by the main session, not a subagent.
Raw per-agent returns: session journal `wf_d68e14a1-ebe/journal.jsonl`.

**Answering the brief:** `PROMPT_deep_research_longcontext_methods_2026-07-06.md` — find a method that beats
the composed panel (BM25 + dense + cross-encoder reranker + IRCoT/agentic + full-context + thinking reader)
on accuracy, real public benchmark, 7–8B working base, A/A* methods paper.

---

## 0. Bottom line

**No published method was found that already clears the §0 bar** — the "Panel Is the Ceiling" claim survives
this sweep on text. But the sweep surfaced **one verified crack in the panel itself** and **two regimes where
the panel is structurally weak**, yielding four buildable candidates:

1. The **thinking-reader arm of the panel is beatable at working scale**: query-conditioned test-time
   training (qTTT, arXiv:2512.13898, Dec 2025) beats **FLOP-matched thinking-token baselines** on
   LongBench-v2/ZeroScrolls subsets (+12.6/+14.1 pp at Qwen3-4B), with a claimed provable limitation of
   static self-attention ("score dilution"). No composed retrieval panel was run against it — that is the
   open, cheap kill-probe.
2. **Dispersed-evidence aggregation is a verified panel-failure regime**: OOLONG (frontier thinking readers
   <50% at 128K; constructed so retrieval-style shortcuts fail), HoloBench (aggregation accuracy drops with
   length for LCLMs *and* RAG fails structurally), AGGBench (single-step RAG near-zero recall; multi-hop RAG
   0.018–0.031 recall on find-all queries), SummHay (oracle-relevance systems lag humans 10+ points; best
   realistic system = RAG + Cohere Rerank3 at 36.0; a quantified +15–20-pt coverage×citation headroom).
3. **Long-audio is the least-defended modality**: ChronosAudio reports >90% short→long degradation across
   16 audio LLMs with existing mitigations recovering only ~50% — and **no paper in the lane has ever run
   the strong cascade panel** (Whisper→BM25+dense+reranker+IRCoT+thinking reader over transcripts). The
   SCC failure mode (7B LLM as unreliable extractor) is structurally dodged here because extraction is done
   by specialized non-LLM models (ASR/diarization/AED).

Honest topline: **P(top candidate clears §0) ≈ 0.30**; see §3.

---

## 1. Verification status of the brief's named *[recent — verify]* IDs

| ID | Verdict |
|---|---|
| MemAgent 2507.02259 | **Real, verified.** Qwen2.5-7B/14B, RL overwrite-memory; 71–82% on RULER-HotpotQA 7K→3.5M. **But**: baselines are long-context readers only — no BM25/dense/reranker/IRCoT arm ever run; headline eval is synthetic RULER-HotpotQA; even at 7K (in-window) it scores only ~82%, below what a strong reader+retrieval panel reaches. Does not clear §0; the panel comparison is an open probe someone will publish. |
| EASE-TTT 2606.06906 | **Real, verified — and weaker than its abstract.** Bases are Qwen3-0.6B/1.7B, Llama-3.2-1B (all sub-2B); gains modest (30.6 vs 28.7 qTTT at 1.7B); baseline panel is full-context + BM25-RAG + qTTT only. One extracted claim ("BM25-selected evidence") was **REFUTED** on verification: selection is by an NTP-utility score r(s) = L_NTP([BOS,q]) − L_NTP([s,BOS,q]); BM25 appears only as an ablation baseline it beats. |
| TTT-NTP 2606.21803 | Not independently fetched before the spend cutoff — **unverified**. |
| qTTT 2512.13898 | **Real, verified** ("Let's (not) just put things in Context", Dec 2025). See candidate C1. |
| RAH 2606.13643 | **Not verified** before cutoff. Treat its OOLONG-synth 81–90% (frontier backbones) as unconfirmed prior art that C2 must still position against. |
| WebDetective 2510.05137 | Not fetched before cutoff — unverified. |

Also verified as real prior art with A/A* acceptances: Q-RAG (ICLR 2026), Video-RAG (NeurIPS 2025),
T* (CVPR 2025), OOLONG (CMU, Nov 2025, public harness), HoloBench (ICLR 2025), SummHay (Salesforce 2024),
HourVideo (NeurIPS 2024 D&B), AudioMarathon (Oct 2025), SpeechRAG (ICASSP 2025), Partial-YaRN/VLAT (EACL 2026).

---

## 2. Directions surveyed and killed in this sweep (do not fund)

- **ComprExIT (2602.03784, OT/Sinkhorn compression)** — verified: beats only *other soft-compression
  baselines* (ICAE, 500xCompressor, Activation Beacon); its own abstract concedes the method class is
  "noticeably inferior to using the full context"; bases are Llama-3.2-1B/3B. The §4a "optimal transport"
  seed is already colonized and it loses to a panel arm. **Dead for §0.**
- **Energy-Based Transformers (2507.02092)** — verified: real framework, 29% larger System-2 gains than
  Transformer++, but no long-context QA evidence, no 7–8B checkpoints, entire pretraining stack required.
  A framework bet, not a buildable methods paper on this horizon. **Park.**
- **Q-RAG (2511.07328, ICLR 2026)** — verified: value-based RL embedder, SOTA on BabiLong/RULER to 10M
  tokens, **but on HotpotQA loses fact-retrieval to Beam Retriever (0.93 vs 0.97 F1) and only ties answer
  F1 (0.76 vs 0.77)**; RULER multi-hop plateaus at 61–67 at every length → solves localization, not
  composition. Confirms the §2 pattern. **Dead for §0.**
- **MemAgent as-is** — see table above. The *open probe* (MemAgent vs composed panel at >128K where
  full-context is infeasible) is a real gap, but it's an audit finding, not a novel method. **Feeds the
  audit paper, not a methods paper.**
- **FinanceBench page-scorer (2602.17981-adjacent, Feb 2026)** — verified: a contrastively fine-tuned page
  scorer beats a strong composed retrieval stack (BGE-M3 + Multi-HyDE + reranker) on page recall
  0.55 vs 0.46 and numeric-match 0.30 vs 0.12, even exceeding the document-oracle bound (0.26). **But** it
  is a supervised task-specific retriever (the brief's SFT trap), has no full-context/thinking-reader arm,
  n=150, and collapses on earnings calls (0.10 vs 0.64 oracle). **Not a candidate; useful as evidence that
  within-document localization is unsaturated on long financial docs.**
- **Panel-ceiling counter-evidence worth keeping (for the audit paper):** on ChemKGMultiHopQA, iterative
  RAG beats *gold-context* by up to +25.6 pp (GPT-4o 81.96 vs 56.32) and 87.3% of failures are synthesis-
  not-retrieval — i.e., "oracle-context" is not always a ceiling, and the composition residual dominates.
  (Frontier-scale models only; verified from primary source 2601.19827.)

---

## 3. Ranked shortlist (§7 deliverable)

### C1. Panel-Facing Evidence-Aligned Test-Time Training ("TTT-vs-the-Panel") — RANK 1

1. **Mechanism (one sentence):** at inference, take a few targeted gradient steps on the *given* context —
   with the supervision signal aligned to query-relevant evidence spans scored by the decoder's own
   retrieval-head attention (the program's F22/qattn machinery) — then answer from the full context with
   the adapted weights.
2. **Modality/tasks/benchmarks:** text; dispersed-evidence + multi-hop; **OOLONG-synth/real** (public
   harness), **LongBench-v2** subsets, **HoloBench** aggregation cells; MuSiQue as the adversarial control
   (where O13 showed retrieval saturates — the method must not *lose* there).
3. **Panel:** BM25, BGE dense, bge-reranker (full strength), IRCoT with generous budget, full-context
   Qwen3-8B, **Qwen3-8B thinking + decomposition** (FLOP-matched to the TTT budget). Oracle bound: on
   OOLONG, per-chunk-perfect-analysis → aggregate ≈ 1.0 vs frontier readers <50% at 128K (verified);
   on HoloBench, oracle-SQL = 1.0.
4. **Why it can beat the panel:** the retrieval arms are structurally blind on OOLONG/HoloBench (every
   chunk matters; verified near-zero recall for top-k on find-all aggregation in AGGBench); and the
   thinking-reader arm is the one panel member with a *verified* working-scale defeat: qTTT beats
   FLOP-matched thinking-token inference (+12.6/+14.1 pp at Qwen3-4B, claimed provable "score dilution"
   limitation of static attention). TTT attacks the composition residual directly — it re-weights the
   model *for this context* instead of hoping attention finds dispersed evidence.
5. **Novelty vs §5:** qTTT (2512.13898) = query-conditioned TTT, no evidence alignment, never faced any
   retrieval panel; EASE-TTT (2606.06906) = evidence-aligned targets but sub-2B, NTP-utility scoring, weak
   panel; the novel contributions are (a) attention-head-derived evidence targets (owned mechanism, F22 —
   distinct from both papers' scoring), (b) first composed-panel confrontation for the whole TTT family,
   (c) the aggregation regime where no TTT paper has gone. Position also against Cartridges/LLoCO
   (offline distillation ≠ per-query adaptation) and TTT-NTP (unverified).
6. **Cheapest kill-probe (~1 GPU-day, zero-train in the SFT sense):** replicate qTTT's public recipe on
   Qwen3-8B, n=100 OOLONG-synth + n=100 MuSiQue; run the full panel on the same items. **Frozen bar:**
   TTT-arm accuracy ≥ max(panel) + 0.05 on OOLONG with paired McNemar p<0.05, AND ≥ max(panel) − 0.02 on
   MuSiQue (no-harm clause). Wrong-query control: TTT with a shuffled query must not gain. If qTTT-at-8B
   already fails to beat the *thinking* arm here, kill before building the evidence-aligned variant.
7. **Risks (hostile reviewer):** (i) "incremental over qTTT + EASE-TTT" — the rebuttal must rest on the
   evidence-alignment mechanism ablation (attention-target vs utility-target vs plain qTTT diff-in-diff, the
   FILM discipline) and the panel-first evaluation; (ii) per-item TTT latency makes the FLOP-matching
   contestable — pre-commit the compute-matching protocol; (iii) qTTT's gains might not survive at 8B
   (headline is 4B; "consistent across models" is claimed, verified only as a claim); (iv) OOLONG's
   aggregation may collapse under RAH-style agentic scaffolds (unverified 81–90% with *frontier* backbones —
   at 7–8B this is unknown and is itself a probe output).
8. **A/A\* framing:** "Inference compute spent adapting the model to the context provably and empirically
   beats spending it on thinking tokens *and* on retrieval — the first long-context method evaluated against
   the full composed baseline panel." Theory hook (score dilution) + panel discipline + owned mechanism.
   **P(clears §0) ≈ 0.30; P(accept | clears) ≈ 0.75 → ≈ 0.22 joint.** Honest top-candidate probability:
   **~0.30 that the §0 bar is cleared**, dominated by risk (iii)+(iv).

### C2. Verified Structured Temporal Aggregation over Long Audio ("SCC-for-Audio") — RANK 2

1. **Mechanism:** specialized non-LLM extractors (Whisper ASR, diarization, audio-event detection, emotion)
   stream hours-scale audio into a **machine-verified, coverage-guaranteed, time-aligned event ledger**
   (verbatim/timestamp checks, reject+re-extract); a 7–8B LLM compiles the query into an executable temporal
   aggregation over the ledger and composes the answer.
2. **Modality/tasks/benchmarks:** long audio; speaker/temporal/paralinguistic reasoning (counting, ordering,
   cross-stream: "did the speaker who sounded angry before the alarm return after it?"); **ChronosAudio**
   long split (36K instances, 200+ h, length-stratified; Jan 2026), **AudioMarathon** as secondary; LA-RAG's
   CASTELLA-QA only as a robustness check (author-constructed — unverified claims).
3. **Panel (must be built — nobody in the lane has run it):** (a) native audio LLM full-context
   (Qwen2.5-Omni-7B, + Partial-YaRN extension as the strongest training-free arm, EACL 2026); (b) **the
   strong cascade**: Whisper transcript → BM25 + dense + reranker + IRCoT + thinking reader; (c) cascade
   augmented with diarization/AED tags dumped as text (the *adapted* panel §0 demands); (d) map-reduce
   chunk-summarize. Oracle: gold event records → Python = 1.0 on temporal/counting cells.
4. **Why it can beat the panel:** three verified structural facts — audio LLMs collapse >90% short→long with
   mitigations recovering ~50% (ChronosAudio); the transcript cascade *cannot see* paralinguistic streams
   and linearizes away timestamps; and the SCC conjunction that failed on text at 7B **holds here**:
   extraction is reliable because it is *not* done by the 7B LLM (the exact failure that produced SCC's 0.22
   on Loong-Comparison), aggregation is non-trivially temporal, and full-context is infeasible at hours
   scale. PlanRAG-Audio's (unverified) 14.2→69.4% speaker-counting jump shows the effect size available.
5. **Novelty vs §5/prior art:** PlanRAG-Audio (2605.20414 — verified mechanism, *keyword-only* retrieval,
   no verification/coverage, constructed non-public eval, Qwen3-4B); LA-RAG (2602.14612 — event DB but
   author-constructed IoT benchmarks, two weak baselines); SpeechRAG (ASR-free retrieval, ~60 s clips, not
   long-context). New: verbatim/timestamp machine verification + read-once coverage guarantee + executable
   temporal aggregation + **the first honest composed cascade panel in long audio**.
6. **Cheapest kill-probe (≤1 GPU-day, zero-train):** n=100 ChronosAudio-long temporal/speaker items. Gate 1:
   extractor-record quality ≥0.9 vs gold (else the SCC extraction wall re-appears — kill). Gate 2:
   oracle-records→Python ≥ max(cascade panel) + 0.15 (else no headroom — kill). Gate 3: full method ≥
   max(panel) + 0.05, paired bootstrap. Freeze all three before running.
7. **Risks:** (i) "you wrote a parser" — if AED+SQL answers without the LLM, the LLM must earn its place on
   compositional cells only; scope claims to those; (ii) ChronosAudio is 6 months old with no leaderboard
   culture yet — an A* reviewer may distrust it; co-report AudioMarathon; (iii) the adapted cascade (c) may
   capture most paralinguistic signal once tags are textualized — this is the single most likely killer, and
   Gate 2 is designed to detect it; (iv) speech-content questions must be conceded to the cascade up front
   (honest scoping, as in O13).
8. **A/A\* framing:** "Long-audio understanding beyond the transcript: verified event ledgers make hours-scale
   temporal reasoning executable — and beat the strongest ASR-cascade panel ever assembled for this task."
   **P(clears §0) ≈ 0.25; P(accept | clears) ≈ 0.7 → ≈ 0.18 joint.** (Interspeech/ACL main are also natural
   venues, slightly lowering the A* difficulty.)

### C3. Coverage×Citation Joint Optimization on SummHay ("Close the Trade-off") — RANK 3

1. **Mechanism:** streaming per-document insight extraction with **verbatim-span citation verification**
   (reuse the SCC verification code) + a global merge/dedup pass, jointly optimizing the two components
   SummHay proves no current system holds simultaneously (full-context = coverage-good/citation-bad;
   RAG = citation-good/coverage-bad).
2. **Benchmarks:** **SummHay** (public, ~100k-token haystacks, ~62 gold insights/topic, joint 0–100 metric).
3. **Panel:** full-context reader; RAG with **Cohere Rerank3** (the verified empirical best, 36.0 with
   Claude 3 Opus); thinking reader on full; map-reduce summarize. Oracle: oracle-relevance systems 42–43 vs
   human 56 — verified 10+ points above *any* retrieval-composed system, and the paper itself quantifies
   a +15–20-pt combination headroom.
4. **Why it can beat the panel:** the headroom is not retrieval or reasoning but *bookkeeping* — coverage
   requires reading everything (kills RAG), citation requires span grounding (kills full-context). A
   read-once verified ledger is the mechanism shape that holds both at once, and unlike Loong-Comparison the
   per-unit extraction is open-ended insight capture, not a 61-way taxonomy.
5. **Novelty:** SummHay is a benchmark paper with no method winner; RAPTOR/GraphRAG/Chain-of-Agents do
   hierarchical summarization without verified citation or coverage guarantees; the SCC negative was on
   typed-classification extraction, not insight coverage.
6. **Kill-probe (cheap, zero-train):** 10 topics, Qwen3-8B ledger vs panel. Frozen bar: joint score ≥
   best panel arm + 5. Secondary gate: per-doc insight recall ≥ 0.6 vs gold insights (the extraction wall
   detector).
7. **Risks:** (i) 7–8B insight extraction is the same class of wall that sank SCC — this is the most
   probable failure and the reason for rank 3; (ii) LLM-judge scoring invites reviewer skepticism —
   pre-register the judge and add human spot-checks; (iii) 2024-era panel numbers are stale: a 2026 thinking
   reader may already exceed 36 — the probe must re-establish the panel fresh; (iv) crowded adjacent space
   (citation-grounded summarization).
8. **Framing:** "Coverage without losing citation: verified streaming ledgers beat the best
   retrieval-reranker systems on SummHay by holding both halves of a documented trade-off."
   **P(clears §0) ≈ 0.15–0.20; joint ≈ 0.12.**

### C4. Read-Once Video Ledger for Hour-Scale Video ("SCC-for-Video") — RANK 4

1. **Mechanism:** segment-wise typed visual records (entities/actions/scene + absolute-time anchors,
   DATE-style timestamp injection) built in one streaming pass by a 7B VLM, then executable aggregation for
   multi-segment synthesis questions.
2. **Benchmarks:** **HourVideo** (12,976 MCQs, 20–120-min videos; human 85.0 vs best model 37.3 — verified
   but Nov-2024-stale, must re-check vs Gemini-3-class) and **LV-Haystack** (480 h; keyframe methods at 2.1%
   temporal F1 — single-source, unverified).
3. **Panel:** uniform sampling; TASS/AKS keyframe selection; **Video-RAG** aux-text caption-RAG
   (NeurIPS 2025 — the strong arm); T* temporal search (CVPR 2025); full-context long VLM
   (Qwen2.5-VL-7B); frontier thinking VLM reported.
4. **Why it can beat the panel:** HourVideo questions are constructed to require multi-temporal-segment
   synthesis (verified), which defeats both keyframe selection (frame-budget-bound) and caption-RAG
   (near-chance: GPT-4V 25.7 vs 20 random, verified 2-1); coverage-guaranteed streaming is the only shape
   that reads everything at bounded memory.
5. **Novelty:** vs Video-RAG (retrieval of aux text ≠ coverage ledger), DATE/TASS (retrieval-based sampling
   — verified as being *in* the retrieval design space, not orthogonal), T* (search, not aggregation),
   WorldMM memory agents (unverified).
6. **Kill-probe:** n=100 HourVideo summarization/multi-segment MCQs, Qwen2.5-VL-7B; frozen bar: ledger ≥
   max(panel) + 0.05 and ≥ oracle-caption control − 0.05.
7. **Risks:** (i) fastest-moving, most crowded lane surveyed (three A* papers in 12 months); (ii) 7B VLM
   per-segment extraction on egocentric video is unproven — the SCC wall again, now in a harder modality;
   (iii) headroom numbers are the most stale of the four candidates; (iv) eval compute is the highest.
8. **Framing:** "Leave no minute behind: verified streaming ledgers for hour-scale video synthesis."
   **P(clears §0) ≈ 0.12; joint ≈ 0.08.**

---

## 4. Recommendation and sequencing

Run the **C1 kill-probe first** (cheapest, highest joint probability, reuses owned qattn/F22 machinery and
the existing panel harness from O13/SCC). Its probe is decisive in both directions: a qTTT-at-8B failure
against the thinking arm kills the whole TTT lane in one GPU-day; a pass funds the evidence-aligned build.
**C2 is the best diversification** — different modality, different failure modes, and its Gate-2
(oracle-vs-adapted-cascade) settles in one day whether long audio's undefendedness is real or an artifact of
weak published panels. C3/C4 only if both die.

If all four die at their gates, that outcome itself upgrades the audit paper: "The Panel Is the Ceiling"
would then hold across text, audio, and video with pre-registered probes — a stronger, cross-modal version
of the DEC3 deliverable.

**Known gaps in this sweep** (spend-limit casualties, worth one follow-up pass when the budget resets):
RAH (2606.13643) and TTT-NTP (2606.21803) never verified; PlanRAG-Audio/LA-RAG/T*-headroom/CASTELLA numbers
single-source; no dedicated sweep of interleaved image+text long-context (§4c third bullet) or of the
OT/spectral/graph §4a seeds beyond ComprExIT.
