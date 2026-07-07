# THREE-PATHS PROGRAM — the methods-paper push (2026-07-07)

**Status:** DESIGN, Fable-reviewed (SHIP-WITH-CHANGES, 3 BLOCKERs folded — see
`reviews/three_paths_orchestration_review_2026-07-07__fable.md`; Fable P(program clears §0 with ≥1 lane) ≈
**0.35**, run LEDGER first). Not spine-ingested. Frozen bars live in the per-lane `*_frozen_meta.json`; this
note is the program-level rationale and the map from the deep-research shortlist to the three funded lanes.

**DEC candidate (record at kickoff, per Fable MINOR-13):** the program funds three modality lanes
(LEDGER/QRHEAD-A/PIXLEDGER) over the deep-research rank-1 text lane C1 (TTT-vs-panel, P≈0.30). Rationale in §0
+ §5; C1 is parked, not killed. X-CONS stages this as a DEC.

**REALLOCATION DEC (human, 2026-07-07) — the VoiceGiraffe data blocker fired, so the plan is amended:** Wave-A
found VoiceGiraffe **data unreleased** (repo 404, no HF, no timeline) → **LEDGER PARKED** (release-watch) and
**QRHEAD-A PARKED-or-fallback** (shares the blocker; may run rung-(c) AudioMarathon+BLAB on human call, losing
the hour-scale headline). PIXLEDGER (FROZEN, LongDocURL-primary) is the only clean runnable lane. Decision:
**run PIXLEDGER ∥ C1-TTT in parallel** — C1 is **UN-PARKED as co-lead** (deep-research rank-1, P≈0.30, runnable
on OOLONG/LongBench-v2 today, uncorrelated with PIXLEDGER's failure mode). Both audio lanes go on a weekly
VoiceGiraffe release-watch that re-opens them the moment data lands. C1 lane = `c1_ttt_frozen_meta.json` +
ORCHESTRATION steps T0/T1a/T-P01/T-RUN. Fable caveat on C1 carried into T0: the 0.30 is un-de-risked and text
is where D1+SCC died — T0 must deflate it against BASED's own reranker+IRCoT experience before any build.

**REALLOCATION-2 DEC (human, 2026-07-07, after T0/P1a/DS0) — open LEDGER-V (video) as the NEW LEAD.** T0 froze
C1 but deflated it to P≈0.10–0.12 (qTTT's edge over *thinking* is only +6.1 pp and its span-sharpening
mechanism is mis-matched to OOLONG aggregation); P1a built PIXLEDGER (23 CPU tests green, P-P01-ready). **DS0's
key finding** (2 source-verified sweeps): native audio is CERTAIN-blocked (VoiceGiraffe uniquely required, still
404), BUT the **verified-ledger METHOD is revivable today on released VIDEO — EC-Bench** (arXiv:2603.29943,
released; 152 videos >30min, gold [start,end] spans, enumeration+counting, best MLLM ~24–30% vs human ~79–83%
→ ~50-pt oracle gap, panel applies; both independently re-verified 2026-07-07). Decision: **the program's
identity is the verified-executable-ledger METHOD, not "native audio"** → open **LEDGER-V** (`ledger_v_frozen_
meta.json` + steps LV0/LV1a/LV-P01/LV1b/LV-RUN) as the new lead (P≈0.22 provisional, above both other live
lanes; the 0.30-class mechanism on a released substrate with a cleaner counting target than the taxonomy that
killed SCC-on-Loong; binding risk = the same 7-8B extraction-fidelity wall as PIXLEDGER P1, now in video).
CoMET-Bench (2606.15320, task-superior negative-query subset) = watch-list (unreleased). **Two DS0 amendments
ratified:** PIXLEDGER proceeds P-P01 on the built LongDocURL harness with **CiteVQA** (2605.12882, verified)
adopted as the P3 headline/generalization substrate (a finer oracle doesn't fix the binding SCC-gate risk, so
don't stall the cheap kill); Q-G1x gains a **BLAB** hour-scale arm. Active probe-set = **LEDGER-V ∥ PIXLEDGER ∥
C1-TTT**; native-audio lanes stay parked on the VoiceGiraffe release-watch.

**Inputs consolidated here:**
- `research/deep_research_result_longcontext_methods_2026-07-06.md` (harness run `wf_d68e14a1-ebe`; C1–C4).
- `research/path1.md` (Fable deep-dive → **LEDGER**, long-audio aggregation).
- `research/path2.md` (Fable deep-dive → **QRHEAD-A**, long-audio perception via attention-head readout).
- `research/path3.md` (Fable deep-dive → **PIXLEDGER**, long-document cross-page numeric aggregation).

---

## 0. The decision this note records

The human selected **three orthogonal, infrastructure-sharing lanes** over the text-TTT lane (C1) from the
deep-research shortlist. Rationale: the three chosen lanes (a) reuse BASED's *owned* machinery — the SCC
verified-record / executable-aggregation stack and the F22/qattn retrieval-head mechanism — (b) move to
modalities (audio, documents) where the composed panel has **never been honestly run**, and (c) share a
probe-week so ~80% of the total uncertainty resolves in one GPU-light week under the existing verdict-tree
discipline. C1 (TTT-vs-the-panel) is **parked, not killed** — it is the text fallback if all three modality
lanes die (see §5).

**The hard rule is unchanged (`MISSION.md`/DEC1, as amended by the 2026-07-06 endgame directive):** a lane
counts only if a *buildable, working-scale (≤8–9B)* method **beats the composed panel** — BM25 + dense +
cross-encoder reranker + IRCoT + full-context — on a **real public benchmark**. The thinking-reader-on-full is
a **reported comparison and the primary eater-check**, not the gate. "Beats vanilla-full but loses to a
reranker," "matches retrieval," "wins only where retrieval is inapplicable," and "you wrote a parser" all
still fail.

---

## 1. Load-bearing facts verified before funding (2026-07-07 web check)

| Fact the plan depends on | Verdict |
|---|---|
| **VoiceGiraffe** benchmark exists (path1/2 anchor) | **REAL — arXiv:2605.27976**, "A Benchmark for Extreme Long-Context Audio-Language Understanding." Task structure matches path1/2: 4 single-hop tiers (Temporal Localization, Semantic Content, Acoustic Event, Paralinguistic) + 2 multi-hop (incl. **Event Tracking**); bilingual EN/ZH; hour-scale; documented human↔model asymmetry on Event Tracking. The original harness sweep missed it (keyword gap); it is a **stronger anchor than ChronosAudio** (my C2 benchmark) because it ships the tier split and the LRM oracle-aggregation ablation path1 relies on. |
| Audio attention/localization signal exists (path2 premise) | **REAL** — steering redirects temporal attention: arXiv:2606.11400 (the 60–68% localization-probe numbers path2 cites); audio-specialist heads: arXiv:2603.06854; multimodal retrieval heads in VLMs: arXiv:2605.27243. |
| LA-RAG / LongAudio-RAG (path1's nearest prior art) | **REAL — arXiv:2602.14612** (already verified in the harness sweep: event DB + Text2SQL, edge-IoT synthetic bench, no verification loop, weak panel). |

**Novelty is narrow and time-sensitive.** For QRHEAD-A the two closest works landed in the last ~60 days
(2606.11400 steering-localization, 2603.06854 audio-specialist-heads). The differentiators that must be
written into the paper: **attention-head retrieval readout (not steering vectors, zero per-task construction)
+ cross-window score calibration + the full localize→zoom→answer system faced against the composed panel at
hour scale.** Estimated exclusive window: QRHEAD-A 2–4 months, LEDGER 3–6 months. A fresh last-30-days sweep is
step-0 of each audio lane's de-risk.

---

## 2. The three lanes (map to the deep-research shortlist)

| Lane | = shortlist | Modality / spearhead task | Benchmark(s) | Owned machinery reused | P(clears §0) |
|---|---|---|---|---|---|
| **LEDGER** | C2 (re-anchored) | Hour-scale native-audio **aggregation** (Event Tracking: count/never-happens) | VoiceGiraffe (Event Tracking); AudioMarathon + BLAB as generalization | SCC verified-record + executable-aggregation stack | **~0.30** |
| **QRHEAD-A** | new (F22 transplant) | Hour-scale native-audio **perception** (temporal localization, acoustic event, paralinguistic) | VoiceGiraffe single-hop tiers (ship gold evidence timestamps) | F22/qattn retrieval-head detection + scoring | **~0.20** |
| **PIXLEDGER** | C4-adjacent (docs not video) | Long visual documents, **cross-page numeric aggregation** over tables | MMLongBench-Doc (cross-page bucket), LongDocURL, UniDoc-Bench, DocFinQA | SCC stack + a **dual-channel** (OCR literals × VLM bindings) verifier | **~0.12–0.15** |

**The merge path is the strategic prize.** LEDGER and QRHEAD-A cover the two halves of VoiceGiraffe
(aggregation vs perception) and share the same audio infrastructure. If both probe-sets pass, they compose
into one system paper: **heads propose spans → re-listen verifies → ledger aggregates** — a single method
whose two mechanisms cover both tiers. If LEDGER's eater-check (P1) kills the aggregation ledger, QRHEAD-A is
the fallback that reuses everything the LEDGER probe forced us to build. This is why the audio infra is built
**once, shared**, and why the two audio lanes run in the **same probe-week**.

---

## 3. Why each lane can beat the panel (the accuracy source, one line each)

- **LEDGER:** deterministic Python aggregation over a *verified, deduplicated, coverage-guaranteed* event
  ledger does the counting/never-happens operation that 7–8B readers fail at — capturing the +36-point
  multi-hop oracle-aggregation headroom VoiceGiraffe's LRM ablation documents (MiMo-Audio 7B 38.2→74.7 with a
  frontier aggregator; the method asks whether **verified structure + Python** captures that residual
  *without* the frontier reasoner). The re-listen verification attacks the exact failure the benchmark authors
  name (hallucinated/omitted acoustic detail is unrecoverable downstream) and is lethal-error-preventing for
  counting (every phantom record shifts the count).
- **QRHEAD-A:** the decoder *knows where the evidence is and cannot say so through generation* (the audio
  analog of BASED's +0.145 mechanistic attention finding, now independently confirmed by 2606.11400's
  steering probe). Attention-head retrieval reads that latent signal out as a training-free retriever; the
  **zoom** step converts good localization into native-fidelity perception so no lossy caption ever touches
  the evidence — beating CLAP (short-clip-trained, weak on speech/paralinguistics), caption-dense (inherits
  every caption omission), transcript-BM25 (blind to non-speech), and full-context dilution.
- **PIXLEDGER:** the OCR-text pipeline preserves literals but destroys bindings (multi-level headers,
  "in thousands", footnote scope); the VLM pipeline preserves bindings but hallucinates literals; both lose to
  a 55–68% evidence-page recall wall. A **dual-channel** verifier (OCR literals × VLM bindings) + coverage
  guarantee + Python execution assembles the conjunction no panel member holds.

---

## 4. Shared discipline (identical across lanes — this is the BASED method)

1. **Pre-register, then freeze.** Each lane's kill-probe bars live in `<lane>_frozen_meta.json`, written by
   the de-risk step and **read-only thereafter**. Moving a bar requires a human/Fable DEC. This is the
   goalpost-lock that made HASTE's negatives trustworthy.
2. **Cheapest decisive gate first.** Every lane runs an **oracle / re-analysis probe (P0)** and an
   **eater-check (P1: thinking-reader-on-full)** before any expensive build. P1 is the single most likely kill
   in every lane (it killed the MuSiQue selection lane; honest P(P1 fires) ≈ 0.4 for LEDGER).
3. **Verdict tree, MECE + ordered.** Reuse the `*_verdict.py` self-tested tree pattern
   (`e0_a8_verdict.py`, `e1_verdict.py`, `g0_verdict.py`).
4. **Diff-in-diff isolates the mechanism** (the FILM lesson, applied offensively): report the verification
   delta and the execution delta *separately* so the gain is attributable to mechanism, not prompting.
5. **Controls:** wrong-query / shuffled control on every attention or selection signal; oracle records are
   **upper bounds only** (VoiceGiraffe's QA was generated from Qwen-Omni captions → P0's oracle is
   optimistically biased → the realized method must use a **non-Qwen** perception engine, MiMo-Audio-7B or
   Audio-Flamingo-3, to keep the win uncontaminated).
6. **CPU-first, GPU-gated.** Build + self-test on CPU; STOP at the GPU gate for human sign-off; hold the
   machine-global `.haste_gpu.lock`, force IPv4, run detached + poll. (Same rig as HASTE: fenhabbanis, `ml`
   env.)
7. **Scope honestly, up front.** Pre-register expected losses: pitch-dependent audio items (open-model pitch
   perception ~37.8%), speech-content questions conceded to the cascade, charts conceded out-of-scope for
   PIXLEDGER (geometric not typographic → OCR channel has nothing to match).

---

## 5. Sequencing and the fallback ladder

**Probe-week order (kill-cheapest-first, audio lanes share the week):**
1. **De-risk all three lanes in parallel** (no GPU): data-release audit, last-30-day novelty sweep, freeze
   the bars. Any lane whose data release is missing or whose novelty has been scooped **dies here**.
2. **Audio P0/Gate-0 re-analyses** (near-free): LEDGER P0 (released captions → ledger → Python on Event
   Tracking) and QRHEAD-A Gate-1 (do query-focused heads exist in the target LALM at all).
3. **The eater-checks (P1)** — the decisive kills. If a plain 8B thinking reader over unstructured captions
   already recovers the oracle gap, LEDGER has no residual.
4. **Build + realized runs** only for lanes that survive P0+P1.

**Fallback ladder:** LEDGER (0.30) → if P1 fires → QRHEAD-A (0.20, reuses all infra) → PIXLEDGER (0.12–0.15,
independent, cheap probes run in parallel anyway) → if all die → **C1 TTT-vs-the-panel** (text, parked) →
if that dies → the **cross-modal audit paper** ("The Panel Is the Ceiling holds across text, audio, and
document with pre-registered probes") — a strictly stronger version of the DEC3 deliverable, upgraded by
every negative the probe-week produces.

**Union probability** that *something* here clears an A-venue bar is meaningfully above any single lane's,
because the failure modes are largely uncorrelated across modalities.

---

## 6. What this note does NOT decide (human/Fable forks)

- Which target LALM for the audio lanes (MiMo-Audio-7B vs Audio-Flamingo-3 vs Qwen2.5-Omni-7B) — the de-risk
  step measures head existence / extraction quality and recommends; contamination rule forces non-Qwen for the
  *realized* run.
- Whether to run PIXLEDGER's probes in the first week or hold it as pure contingency (its P0/P1 are cheap and
  independent; default = run in parallel).
- Paper venue and whether to write one system paper (merge path) or two (LEDGER + QRHEAD-A separately).
- All frozen bar values → deferred to the per-lane `*_frozen_meta.json` produced by the de-risk agents and
  ratified by human + Fable.
