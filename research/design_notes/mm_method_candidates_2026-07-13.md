# MM method candidates — ranked shortlist from the breadth-search (2026-07-13)

*Response to `research/PROMPT_find_novel_MM_method_2026-07-13.md` (the post-JOIN_KILL breadth mandate: survey
method CLASSES widely, reframe the win, cheap-kill each candidate, deliver a ranked shortlist + first
kill-gate, then STOP for the human). Orchestrator: Fable 5. Evidence base: 5 parallel web-survey lanes
(KV-selection accuracy wins; test-time adaptation/memory; position-dilution recalibration; many-shot ICL +
audio openings; video retrieval-baseline norms — ~150 sources fetched and number-verified 2026-07-13), the 3
human-flagged papers ingested into `based-wiki` (`han2026-star-kv`, `ni2026-refreekv`, `wang2025-mmlongbench`),
and the program's own results (M1-alive, O13, LVOmniBench, CG-Bench). Cross-family red-team (Sol + codex)
verdicts folded in §7. One survey agent died on the org spend limit mid-run; its unique questions were covered
by the other four — flagged where residue remains.*

---

## §0 Executive summary

**The reframe survives contact with the literature, and the flagship slot is verified open.** The prompt's
opening — beat **full-context** (and the panel) in the **position-dilution regime** where full-context is
feasible but lossy — turns out to be an existing, growing, but *unassembled* evidence base: KV/token selection
already EXCEEDS full-cache accuracy in published tables (ReFreeKV +2.63% on Qwen2.5-7B; GUI-KV +4.1%; STaR-KV
+0.19; "Make Each Token Count" +14% on MMDU), position-ID remapping improves a frozen 8B WITHIN its window at
128K (STRING +3.0 RULER), retrieval-head attention biasing gives +6.7pp on Qwen3-8B (DySCO), and per-instance
TTT beats full-context AND RAG in text (2512.13898 +12.6pp at 4B; EASE-TTT at ≤1.7B). **Every one of these is
text-side, short-context, query-agnostic, or efficiency-framed. Nobody has evaluated ANY selection /
compression / recalibration / TTT method on MMLongBench (2505.10610) — the one benchmark with standardized
8K→128K multimodal buckets — at all** (two independent citation sweeps). Meanwhile the frozen 7-9B VLM
degradation there is enormous (Qwen2.5-VL-7B ICL: 95.6 → 46.2 from 8K→128K), and MMLongBench's VRAG cell has
gold evidence at KNOWN positions — a white-box instrument of exactly the kind CG-Bench taught us to prize.

**Ranked shortlist (POST-red-team — §7 governs):** **C1** query-conditioned threshold-free selection
(flagship, on **Qwen3-VL-8B** after Sol's native-window catch) > **C6** query-conditioned reader-calibration
adapter (red-team-contributed; the contingency if the reader gate fails) > **C3** per-instance TTT port
(gate replaced by an oracle-LoRA realizability test) > **C2** M-RoPE remapping (DEMOTED to a C1 ablation) >
**C4** audio span selection (**KILLED** by both reviewers: post-HeadRouter headroom implausible, gate
non-executable) > **C5** memory-write (parked, future-info-leak objection on record). C1/C2/C3/C6 all hang
off ONE pinned MMLongBench screen subset and ONE ~1-GPU-day inference-only kill-gate run (§6 as amended by
§7). The O13 lesson is built into every gate as the saturation CRUX (`oracle − max(retrieval, random)` must
clear a pre-registered margin), the LVOmniBench lesson as an absolute reader floor, and the power analysis
makes the 150-item run a SCREEN with a two-stage confirmatory protocol behind it.

---

## §1 What the breadth-search established (the facts that bind the ranking)

**1a. The open slot, precisely located.** Query-aware selectors in the literature beat only *uniform sampling*
(AKS +5.0, BOLT +2.3, Q-Frame, Frame-Voyager — all vs uniform at matched frame budget); methods that beat
*full context* are query-AGNOSTIC (GUI-KV spatial saliency; 2605.09649 trained position-decay gates, ≤16K;
ReFreeKV positional prior). **No published method combines query-conditioned scoring with a verified win over
the same frozen model's own 64K-128K full-context inference — in any modality.** And no compression/selection/
recalibration method has touched MMLongBench (23-citer sweep + 18 hard-negative searches; ~75-80% confidence;
residual risk = OpenReview-only concurrent work).

**1b. The dilution regime is real and measured at our scale.** MMLongBench Qwen2.5-VL-7B ICL 95.6→46.2
(8K→128K); InternVL3-8B 97.6→8.5; MMLongBench's own diagnosis: "a bottleneck of LCVLMs lies in cross-modality
information retrieval" (replacing images with entity names gains up to +26.4 at 128K). The trained bar at our
lengths: MMProLong (2605.13831) 64K 52.24→59.56, 128K 48.94→55.84 — i.e., ~+7pts is what a *training recipe*
buys; a training-free/lightly-trained method with +3-5 LB95>0 is credible, +10 is not.

**1c. The truncation landmine.** At 128K ICL, random 8K truncation already "beats full-context" (95.6 vs
46.2). "Beats full-context" is therefore nearly free and NOT the claim; the claim must be
**selection > random-selection AND > retrieval-selection at matched kept-budget**, with full-context as the
deployment comparator, not the scientific one. Every bar below is written this way.

**1d. The audio lane narrowed while we surveyed.** AudioMarathon's own sweep has every pruning/KV method
losing to full-context — but HeadRouter (2604.23717, 2026) now claims 101.8-103.0% of vanilla on Qwen2.5-Omni
3B/7B at 70% audio tokens, taking the first-mover "selection beats full-context on AudioMarathon" slot.
SpeechPrune (+29pts, own 90s benchmark) remains the mechanism existence proof. Hour-scale stays
reader-walled at ≤9B (VoiceGiraffe E2E 4.4-44.5 vs cascaded 38-63; ChronosAudio >90% degradation, mitigation
ceiling ~50%) — C4 is therefore minutes-scale and must beat HeadRouter, not just vanilla.

**1e. Field-wide review vulnerability = our panel is the strength.** No streaming/memory/TTT/recalibration
paper runs a serious retrieval panel (verified: video-SALMONN S has zero RAG rows; ReKV's uniform/external/
internal/oracle ablation is the one clean template). Running the mandated panel is thus not just honest — it
is a differentiator reviewers in this space have never been given.

**1f. Classes surveyed and rejected (do not re-deepen):** agentic multi-pass video (taken: VideoDeepResearch
60.8 vs 52.0 at 7B, OmniAgent; these become BASELINES for any video cell, not methods); chunked map-reduce
(baseline territory; PCW debunked); streaming-memory (crowded: video-SALMONN S/StreamMem/InfiniPot-V/VST;
only the query-conditioned WRITE corner is open = C5, parked); trained positional schemes (V2PE/VideoRoPE/
MMProLong = trained, cite as bars); aggregation-by-construction at a stronger base (scale-unlock called weak
twice; no new evidence); hour-scale audio (reader-walled, benchmarks partly unhosted).

---

## §2 C1 — QSELECT (flagship): query-conditioned, threshold-free KV/token selection for a frozen Qwen2.5-VL-7B on MMLongBench 64K/128K

**Mechanism (1 para).** Same model, same input, one intervention: score the long context's KV/tokens with the
frozen model's own query→context attention read at **head/subspace granularity** (the F22/qattn mechanics our
O13 probe already implemented training-free, with 100% vs 37-40% gold recall and a wrong-query kill — the
program's one live positive), then keep an **input-adaptive** fraction chosen by a ReFreeKV-style
norm-retention stopping rule (universal T, no budget knob to accuse of dev-tuning), evict the rest, decode.
Training-free first; the trained upgrade (a small scorer head on the M1-alive query-conditioned last-token
feature) only if the training-free arm passes the gate but undershoots the panel. Extends: **D2 QUERY-KEEP**
(the retention policy, ported audio→vision), **M1-alive** (the signal), **STaR-KV** (subspace granularity),
**ReFreeKV** (threshold-freeness), and differentiates from **2605.09649** (their gates are trained,
query-agnostic, ≤16K; ours is query-conditioned, 64K-128K, panel-faced).

**Why it can beat the baselines AND the panel.** Beats *full-context* because the dilution loss at 64K-128K is
huge and measured (§1b) and removal-as-denoising has independent existence proofs (§0). Beats *retrieve-then-
read* where the evidence is non-lexical/cross-modal — MMLongBench's own finding that cross-modality retrieval
is the bottleneck (+26.4 entity-substitution) is precisely the deficit an *inside-the-model* query-conditioned
scorer can exploit: the selector reads fused attention, not a text index (the CG-Bench lesson: 65% of clues
were non-lexical; BM25 sub-chance). Beats *SnapKV/LOOK-M/MEDA at matched budget* because those are
query-agnostic-at-prefill (the published pattern, §1a). Target cells (pre-registered, NOT the whole bench):
**Long-Doc VQA** (MMLongBench-Doc/LongDocURL/SlideVQA — cross-modal, OCR-heavy, retrieval-resistant) and
**Many-Shot ICL** (dilution extreme; retrieval analogue = kNN shot selection) at 64K+128K; **VRAG** reported
as the *saturation control* (it is entity-anchored factoid QA = O13's dead regime; if we win only there the
claim is dead, if retrieval wins there and we win elsewhere the story is clean).

**Cheapest decisive kill-gate = KG1 (inference-only, ~1 GPU-day, shared subset §6).** Pinned ~150-item subset
(stratified: VRAG / DocVQA / ICL × 64K / 128K, seed 0). Arms: (a) full-context; (b) **oracle-selection** (gold
evidence only + minimal padding — gold positions/passages/pages are annotated); (c) dense retrieve-then-read
(BGE + BM25 + reranker over passages/pages; kNN shots for ICL); (d) random-truncation at the oracle's budget.
Pre-registered verdict (freeze before run): the cell GREENLIGHTS iff `LB95(oracle − full-context) ≥ +8` AND
`LB95(oracle − max(retrieval, random)) ≥ +5` (paired bootstrap). Cells failing the second clause are
O13-saturated → dead regardless of the first. If ALL cells fail → C1 dies for one GPU-day.

**Why it might die (honest).** (i) **O13 recurrence**: retrieve-then-read may saturate the oracle on DocVQA
too (pages are retrievable by ColPali-class embedders; M3DocRAG crushes full-document baselines — the gate
measures exactly this). (ii) **Reader wall recurrence**: oracle-selection may NOT recover the 8K score at
64K-128K (the reader may fail even on clean evidence at length — then no selector helps; the gate's arm (b)
vs the 8K reference measures it). (iii) **Truncation-artifact framing** (§1c) — bars are written
selection-vs-selection to dodge it. (iv) Concurrent work: the GUI-KV lineage shipped 3 papers in 9 months;
2605.09649 could add a query-aware arm any day.

---

## §3 C2 — REANCHOR: training-free M-RoPE position-ID remapping (STRING port) + retrieval-head logit bias (DySCO port), same arena

**Mechanism.** STRING (2410.18745): frozen models under-train large relative distances; remapping position IDs
to reuse well-trained small offsets gives +3.0 RULER@128K at 8B, +15 to +31 at 70B-class, training-free. Port
to M-RoPE/interleaved VLMs, where the case is *stronger*: visual tokens inflate position indices ~2 orders of
magnitude faster than text, so a 7B VLM at 64K multimodal tokens sits deeper into the under-trained
relative-distance tail than any text model ever measured — and nobody has measured it (verified: V2PE/VideoRoPE
/VRoPE are trained; PAS is short-video temporal smoothing; SoFA is ≤100-image attention masks; the 64K-128K
recalibration cell is empty). Optionally compose DySCO-style retrieval-head attention-logit bias (+6.7pp
LongBenchV2 at Qwen3-8B, unimodal). Extends: nothing of ours — a genuinely new class for the program; the
Figure-1 measurement (M-RoPE relative-distance under-training census) is citable alone, CPU-only.

**Why it can beat baselines/panel.** It doesn't compete with retrieval — it composes with everything
(orthogonal to C1; STRING×selection is an unstudied interaction and the combined arm is the headline shot).
As a standalone its claim is "training-free, zero-token-dropped accuracy gain at 64K-128K over full-context" —
the panel comparison then reduces to the C1 panel with remap as a +arm.

**Kill-gate = KG2 (rides KG1's subset, ~0.5 GPU-day + CPU census).** Remapped vs vanilla position IDs at 128K:
GREENLIGHT iff `LB95(remap − vanilla) ≥ +3` on ≥1 pre-registered category. The census (position-pair frequency
over the pretraining-visible window vs what 128K multimodal inference demands) is data-only and runs first —
if M-RoPE inference at 128K does NOT actually visit under-trained relative distances (e.g., Qwen2.5-VL's
mrope_section already compresses the temporal axis enough), the mechanism premise dies on CPU for free.

**Why it might die.** (i) Effect size: +3.0 was the 8B text number; sub-noise at n=150 is a real risk (KG2's
bar is exactly at the detectability edge — accept INDETERMINATE→widen-n as an outcome). (ii) M-RoPE's
multi-axis design may already mitigate the under-training (the census answers this). (iii) "Incremental port"
review attack — survives only if the census shows a multimodal-specific mechanism (token inflation) and the
gain composes with C1 for a combined headline.

---

## §4 C3 — REFOCUS: per-instance test-time adaptation (EASE-TTT / 2512.13898 multimodal port)

**Mechanism.** At test time, per instance: identify candidate evidence (the C1 scorer, or cheap retrieval),
convert it into a **soft attention-supervision target over token positions**, take ~10-15 LoRA steps on
query-side attention parameters only, then answer **from the original full context** with the adapted weights
(EASE-TTT's recipe: rank-8, layer-targeted, +2.4s/example at tiny scale). Text existence proofs: 2512.13898
(+12.6/+14.1pp LongBench-v2/ZeroScrolls at Qwen3-4B, explicitly counters "score dilution"); EASE-TTT (beats
full-context AND RAG at 0.6-1.7B). **The multimodal port is verified unclaimed** (TTA survey: slot "TTT
targeting position-dilution — multimodal" empty; nearest = TTA-Vid batch-level GRPO, Frames2LoRA amortized
hypernetwork at ≤2.2B parity-only). Extends: M1-alive (the supervision signal is the query-conditioned
evidence the frozen model already computes) + the C1 scorer (reused as the evidence-finder).

**Why it can beat baselines/panel.** Highest ceiling of the three MMLongBench candidates: it fixes the
*reader*, not the input — the one lever left when both selection and retrieval hand the reader good evidence
and it still underperforms its 8K self. Unlike retrieval it needs no index and answers from full context
(no coverage loss on dispersed-evidence cells — ICL and MM-NIAH-Count shapes).

**Kill-gate = KG3 (rides KG1's subset, inference-only).** **Oracle attention-steering**: DySCO-style logit
bias toward the KNOWN gold positions (VRAG annotates them; DocVQA gold pages known). GREENLIGHT iff oracle
steering closes ≥50% of the (8K-score − 128K-score) gap on ≥1 cell. Logic: TTT can at best learn to steer
attention toward evidence it can find; if *perfect* steering doesn't recover the reader, no adaptation toward
attention targets will. Zero training, same GPU-day.

**Why it might die.** (i) The steering-≠-adaptation gap: logit bias is a lower-bound proxy for weight
adaptation — a KG3 fail is decisive, but a KG3 pass still leaves the "can 15 LoRA steps find it" risk.
(ii) Cost: per-instance backward passes at 64K-128K on one 96GB card — feasible (LoRA-only grads, activation
ckpt) but slow; the paper needs a latency table vs agentic baselines. (iii) At 7B the text gains came from
4B/1.7B models — the effect may shrink with scale.

---

## §5 C4 — EARSELECT (audio) and C5 — WRITE-POLICY (parked)

**C4: query-conditioned audio span selection on AudioMarathon (Qwen2.5-Omni-7B, hosted, models cached).**
Mechanism = D2 QUERY-KEEP as specified (retrieval-head-scored span retention + time-uniform floor), now with
the survey's sharpened bars: beat full-context, the paper's own 8-method all-degrading sweep, **HeadRouter
(2604.23717, 101.8-103.0% of vanilla — reproduce it; it is the real incumbent)**, and a self-run
Whisper-cascade (absent from the paper; VoiceGiraffe says cascades beat ≤9B E2E, so it may silently be the
strongest arm — running it is itself a contribution). Win story: paralinguistic/SED/speaker tasks are where
cascades structurally fail and dilution is worst (ER 21.4 / SER 26.3 vs human 90.8/45.1). **Kill-gate KG4
(~1 GPU-day, independent of KG1):** oracle gold-span-only vs full-context on the span-annotated tasks
(SED/SLUE-derived) — GREENLIGHT iff `LB95(oracle − full) ≥ +8` AND the cascade arm does NOT already reach the
oracle on those tasks. Why it might die: HeadRouter's +3% may be most of the available headroom (its
query-conditioning status is UNVERIFIED — first action of any C4 work is reading it; if it is already
query-conditioned, C4 is dead on novelty); "90-300s = long-context" is a framing attack; minutes-scale wins
may not generalize (ChronosAudio shows the 10-20min regime collapses too hard to rescue).

**C5: query/task-conditioned memory-WRITE for streaming AV (Slot-1×Slot-5 intersection).** Verified open
(every published write policy is query-agnostic: video-SALMONN S, VST, StreamMem, InfiniPot-V, SelectStream;
MovieChat+ is offline-oracle) — but it requires training a write policy, must beat VST-7B (StreamingBench
79.5) and video-SALMONN S at 8B, and the field explicitly frames query-at-write as impractical (the scoping
fight is half the paper). PARKED: revisit only if C1-C3 all die and the human still refuses the boundary.

---

## §6 The shared kill-gate plan (what to run first) and the panel

**One pinned subset, one GPU day, three verdicts.** KG1/KG2/KG3 all read the same pinned ~150-item
MMLongBench subset (VRAG + DocVQA + ICL × 64K + 128K, stratified, seed 0, frozen meta per house protocol:
git + chmod 444 + sha256, paired-bootstrap LB95 bars, wrong-query + random controls pre-registered). Order:
**(0)** CPU-only: download MMLongBench (EdinburghNLP release), pin the subset, run the KG2 census;
**(1)** KG1 arms (full / oracle / retrieval / random) — this single run also produces the degradation curves
and the saturation map that KG2/KG3 read; **(2)** KG2 remap arm; **(3)** KG3 oracle-steering arm. Total ≈ 1-1.5
GPU-days, zero training, everything on cached Qwen2.5-VL-7B. **Decision tree:** all-cells-saturated → C1/C3
dead here, fall back to C4/C2-census or the human's boundary call; oracle-clears-but-reader-fails → C3's
domain; oracle-clears-and-reader-recovers → C1 build (training-free arm first). GPU is a human gate — this
note STOPS before any run.

**The panel (the prompt's licensed adjustment, justified from the survey).** For MMLongBench the text panel's
literal analogue is under-defined; the reviewer-defensible panel assembled from field norms is:
full-context at every bucket (the benchmark's own protocol) + retrieve-then-read (BM25 + BGE dense +
cross-encoder rerank over passages; ColPali-class for doc pages; kNN for shots — the M3DocRAG/VisRAG norm) +
matched-budget compression arms (SnapKV, LOOK-M, MEDA, FastV — the STaR-KV-lineage norm) + random-selection
at matched budget (the 2512.07580 lesson) + wrong-query control (house F35/O13 standard) + position-
extrapolation arms (YaRN — MMLongBench's own appendix protocol). IRCoT's analogue (agentic map-reduce/CoA) is
cited as baseline-class and run only if a video cell enters. This is STRICTLY STRONGER than anything published
in the space (§1e) — a reviewer cannot call it a strawman.

---

## §7 Cross-family red-team verdicts (Sol gpt-5.6-xhigh + codex gpt-5.3-high, isolated dir, self-ID verified) — AND THE AMENDED PLAN

Full outputs archived: `research/reviews/mm_candidates_redteam_2026-07-13__{sol,codex,brief}.md`. The two
families CONVERGED on every major call. **Where this section conflicts with §§2–6, THIS SECTION governs.**

| Candidate | codex | Sol | Converged verdict |
|---|---|---|---|
| C1 selection | SURVIVES-IF | SURVIVES-IF (KILL VRAG as primary) | **SURVIVES with amended KG1 (below)** |
| C2 remap | KILL standalone | KILL standalone | **DEMOTED to a pre-registered C1 ablation arm** |
| C3 TTT | SHIP-RISK (feasibility) | SURVIVES-IF (KG3 invalid) | **SURVIVES with replaced gate KG3′** |
| C4 audio | KILL (headroom 0–2) | KILL (bar = 75.6–77.6, implausible; KG4 non-executable) | **KILLED** (revisit only with a timestamped query-localized public subset) |
| C5 write-policy | — | KILL until gated (future-info leak) | **stays PARKED, now with the leak objection on record** |
| panel | SHIP-RISK (baseline gaming) | SHIP-RISK (citation-only baselines rejected) | **panel must be EXECUTED, incl. one real agentic reader** |

**The five load-bearing corrections (all adopted):**

1. **Base-model swap (Sol #2, the sharpest catch): Qwen2.5-VL-7B is native-32K — running it at 64K–128K via
   YaRN extrapolation makes any fix there a BOUNDARY fix, which the mandate excludes.** Primary base becomes
   **Qwen3-VL-8B-Instruct (native long-context; ALREADY CACHED on the rig)**, Qwen2.5-VL-7B demoted to a
   replication arm. This also raises the reader floor (stronger base) — the KG1 eligibility gates below decide
   whether headroom survives the swap.
2. **KG1 rebuilt with absolute + eligibility gates (both reviewers).** Per cell, BEFORE it can be named
   primary: (a) oracle evidence-only score ≥ 0.60 AND within 5pts of that cell's 8K score (the reader gate —
   kills the LVOmniBench failure shape); (b) panel gold-recall at the method's realized budget ≤ 0.85 with
   95%-CI upper bound < 0.90 (the retrieval-headroom gate — kills the O13 shape; needs n≈84+ per cell for the
   recall bound); (c) LB95(oracle − best panel) ≥ +5. **VRAG is excluded as a primary cell** (entity-linking
   in disguise; report it as the saturation control only). Provisional primaries: **LongDocURL + SlideVQA
   multi-page, Stanford-Cars + iNat ICL.**
3. **The truncation defense becomes the primary endpoint (codex #2, Sol #2).** Primary estimand at 128K:
   `C1 − max(full-context, best deterministic truncation, random selection over ≥10 seeds, strongest
   retrieve-then-read)` with every compressed baseline given the instance's exact realized C1 budget;
   simultaneous LB95 > 0 (maxT) against ALL of them; observed aggregate ≥ +3; no >1pt degradation at 64K;
   effect present across evidence-position terciles (with a **late-evidence split** — gold forced into the
   96K–128K third — as the headline stratum). Packed-token / original-position-ID variants separate
   deletion-gain from position-rescue.
4. **Statistical power (both, decisive): n=150 is SCREENING ONLY** (pooled MDE ≈ 9pts at q=0.20; per-50-cell
   MDE ≈ 15.7pts). Two-stage protocol: pinned ~150 kill-screen (unchanged cost) → confirmatory ≥ 500 examples
   for a +5pt claim / ≥ 1,400 for +3pt, ONE locked primary endpoint, ≤3 pre-registered strata, cluster by
   underlying question. KG1's original "+8/+5" bars implied observed gaps of ~14/11pts — retained as the
   SCREEN's pass bars precisely because only large screen effects justify the confirmatory spend.
5. **KG3 → KG3′ (Sol #4): the oracle logit-bias gate is invalid** (different intervention class; attention
   mass ≠ production; gold positions unavailable at test). Replaced with an **oracle-LoRA realizability
   gate**: run the ACTUAL TTT recipe (rank-8, ≤15 steps, query-side layers) with oracle evidence as the
   supervision target on the screen subset; pass = LB95 ≥ +5 over the best panel arm; then repeat with
   retrieved (non-oracle) evidence to isolate the retriever's share. Feasibility pre-gate (codex #4): fits
   96GB with context-KV cached + suffix-only differentiation, and latency ≤ 3× full-context inference
   (Sol estimates 40–150s/instance at 8B/128K — 2–6 GPU-h per 150-item variant; budget accordingly).

**New candidate from the red-team — C6 "READER-CAL" (both families independently pointed reader-side):**
a trained **query-conditioned reader-calibration adapter** — low-rank per-head logit/attention-routing module
trained to distill the model's own SHORT-context answer distribution into the SAME question posed at 128K
with distractors (paired short-evidence / long-distractor contexts; all tokens kept at inference; no
selection, no efficiency claim possible). Codex's variant: evidence-grounded constrained decoding
(pointer/verifier over selected evidence) as the production-wall attack. Both attack the wall the program has
actually measured (the reader/production), not the input. C6 slots between C1 and C3 in rank: **it is what
C1's KG1 licenses if the reader gate (2a) FAILS while retrieval headroom (2b) exists** — i.e., C6 is the
contingency that keeps a KG1 "reader-fails" outcome from being a dead end. Gate: the same screen subset;
train on 2 constituent datasets, evaluate held-out constituent, LB95 ≥ +3 over full-context AND the executed
panel. Distinct from 2605.09649 (query-conditioned, distillation-from-self target, accuracy-primary) — but
run its own novelty sweep before any build (reader-calibration is an active 2026 lane; unswept residue).

**Panel corrections adopted (Sol #8):** the §6 panel additionally gets: executed (not cited) hierarchical
map-reduce/reading-agent arm; LongLLMLingua + STRING + DySCO arms; SigLIP/DINOv2 kNN + class-prototype ICL
analogues; DocVQA OCR-text hybrid + ColPali; tuned top-k/budget sweeps; question-first/question-last and
evidence-reordering controls; retrieval-recall reported alongside answer-accuracy-conditional-on-recall;
oracle-evidence and oracle-position rows. Codex's "best-of-standard" discipline: pre-register the single
strongest panel member on dev; the confirmatory claim is beating THAT on test, LB95 > 0.

---

## §8 Recommendation (one paragraph, post-red-team)

Run the **amended KG1 screen** first — one pinned ~150-item MMLongBench screen on **Qwen3-VL-8B** (native
long context; cached), arms = full-context / oracle-evidence / executed-retrieval / random+deterministic
truncation, with the §7 eligibility gates (reader ≥0.60 & within 5 of 8K; panel-recall ≤0.85; LB95(oracle −
panel) ≥ +5) deciding which cells (LongDocURL, SlideVQA, Cars/iNat ICL) survive as primaries. It is still
~1–1.5 inference-only GPU-days, it kills or licenses C1, C2 (as ablation), C3 (via KG3′ on the same subset),
AND C6 (the reader-gate outcome routes to it) in one run, and every outcome is informative: saturated →
the honest boundary evidence strengthens; reader-fails → C6 becomes the lead; oracle-clears-with-headroom →
C1 build with the two-stage confirmatory protocol (≥500 examples, locked endpoint). C4 is killed; C5 stays
parked. **STOP here: MMLongBench download, subset pinning, and any GPU run await the human DEC** (per the
prompt §5 and the standing GPU gate).
