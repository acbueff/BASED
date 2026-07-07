# DRAFT OUTLINE FOR HUMAN REVIEW — "The Panel Is the Ceiling" (cross-modal)

**Status: DRAFT OUTLINE. NOT a submission, NOT spine-ingested.** A skeleton + evidence table to make the
program's modal-outcome base-case deliverable concrete and ready, per `research/retro_session_2026-07-07.md`
§4c. Prose is deliberately unpolished; the load-bearing artifact is §3 (the evidence table). Author = drafting
agent (Opus 4.8), no GPU, no new lanes.

**Provenance caveat (read before trusting any number below):** every P-estimate, kill-bar, and "wall" in this
outline was proposed by Claude agents (de-risk agents → Fable review → consolidation), NOT by cross-family
review (gpt-5.3-codex / glm). The *paper/benchmark* claims are source-verified; the *judgments* are a
self-consistent Claude loop (retro §3.2). See §7.

---

## 1. Thesis (one paragraph)

Across modalities, a **composed retrieval panel** — BM25 + dense + cross-encoder reranker + IRCoT +
full-context, with a FLOP-matched thinking reader as the eater-check — is the **practical ceiling at working
scale (≤8–9B)** for long-context evidence tasks. We pre-register a battery of orthogonal probes spanning
**text, audio, video, and documents**, each proposing a buildable ≤9B method (test-time training, verified
executable ledgers, attention-head retrieval readout, dual-channel verified extraction) designed to beat that
panel under a frozen, sha256-pinned kill-bar contract. **Every probe fails at a named, mechanism-specific
wall** — data-release logistics, mechanism-regime mismatch, or the ≤9B extraction-fidelity wall that also
sank the SCC executable-aggregation line — and none of the surviving live probes exceeds P≈0.16 of clearing
the bar *by its own de-risk agent's estimate*. The contribution is not a method but a **discipline and a
cross-modal boundary**: with pre-registration and freeze, a negative is *trustworthy*, and the same panel
ceiling recurs in four modalities that had never been honestly measured against it.

---

## 2. Section skeleton

1. **Introduction** — the working-scale long-context problem; the recurring "we beat vanilla-full but lose to
   a reranker" trap; the claim that the composed panel is the practical ceiling ≤9B; the cross-modal scope.
2. **Related work** — long-context readers, RAG/rerank/IRCoT panels; per-modality method families (TTT, audio
   retrieval-heads, video event-counting, document verified-extraction); the *saturating-literature* finding
   (DS0: DocLens/TALENT/DocVAL all Oct–Nov 2025; audio retrieval-head window "2–4 months") — these spaces are
   filling fast, which is *why the boundary is worth stating now*.
3. **The pre-registration-and-freeze methodology as a contribution** — the frozen-meta bar contract; `git
   commit + chmod 444 + sha256-pin` in a MECE ordered verdict tree so a RUN agent that mutates a bar
   fails self-test; kill-cheapest-first DAG; the eater-check as a decisive comparison, not the gate; the
   diff-in-diff FILM discipline; wrong-query controls. *This is what makes each negative believable.*
4. **The cross-modal probe battery** — the four modalities × the composed panel translation for each
   (text: literal; docs: OCR-RAG / ColQwen / VLM; video: frame-sampling / caption-RAG; audio:
   CLAP / caption-dense / transcript-BM25). Honest note that the non-text panel is a *translation* (§7).
5. **Per-lane negatives** — one subsection per row of §3: the mechanism, the bar, the wall.
6. **What would have counted as a win** — the frozen §0 hard rule: a buildable ≤9B method beats the composed
   panel on a real *public* benchmark, paired-significant, wrong-query-controlled, with the mechanism isolated
   by diff-in-diff. "Beats vanilla-full but loses to a reranker," "matches retrieval," "wins only where
   retrieval is inapplicable," and "you wrote a parser" all explicitly fail.
7. **Threats to validity** — see §4 of this outline (all-Claude estimates; the EC-Bench "why-use-this" pivot;
   the unproven non-text panel translation; correlated risk across the live lanes).
8. **Conclusion** — the panel is the ceiling across four modalities at working scale; the value is the
   disciplined boundary + the reusable pre-registration apparatus.

---

## 3. THE EVIDENCE TABLE (core deliverable)

One row per probe/lane. **Status legend:** `RESOLVED-NEG` = negative reached at a named wall;
`RESOLVED-BLOCKED` = verdict reached but the wall is data-release logistics (probe cannot run on released
data); `PENDING` = probe built/frozen but not yet run (GPU-gated). **PENDING cells that the probe-week must
still fill are marked `[PENDING]`.**

| # | Lane | Modality | Benchmark | Pre-registered bar (the win condition) | Wall it hit (or PENDING) | Status | Source |
|---|---|---|---|---|---|---|---|
| 1 | **LEDGER** | audio | VoiceGiraffe (2605.27976), Event Tracking | P0 oracle ≥ 67.4% (comp+0.15); P1 eater KILL if oracle−max(panel) <10pt; P2 precision≥0.90 ∧ recall≥0.90 ∧ q-level≥0.80; P3 realized ≥max(panel)+0.05 | **DATA-RELEASE / logistics wall.** VoiceGiraffe unreleased (repo 404 API-confirmed, no HF, no timeline); no fallback preserves hour-scale (AudioMarathon ≤5min, BLAB=speaker-count). Science/novelty survives; parked on release-watch. P≈0.30 *conditional on release*. | RESOLVED-BLOCKED | `ledger_frozen_meta.json`; `agent_logs/L0.md`; retro §1 |
| 2 | **QRHEAD-A** | audio | VoiceGiraffe single-hop tiers | G0 premise (oracle−cascade ≥10pt); G1 heads (top-1% mass ≥3× ∧ wrong-q drop ≥50%); G2 recall-race +10pt @180s; G3 readout ≥0.65/subtask; G4 realized ≥max(panel)+8pt | **DATA-RELEASE / logistics wall** (shares VoiceGiraffe blocker). No fallback preserves the hour-scale beat-the-panel headline. Interpretability-only G1 side-probe (Q-G1x, BLAB+AudioMarathon) authorized but not run. P≈0.20. | RESOLVED-BLOCKED | `qrhead_a_frozen_meta.json`; `agent_logs/Q0.md` |
| 3 | **LEDGER-V** (NEW LEAD) | video | EC-Bench (2603.29943), enum+count, gold spans | LV_P01 oracle ≥comp+0.15; eater KILL <10pt; **LV_P1b within-span precision ≥0.90 ∧ q-level ≥0.45**; LV_P1a coverage recall ≥0.90; LV_RUN ≥max(panel A1–A8)+0.05 | `[PENDING]` — LV1a harness not yet built, LV-P01 not run. **Anticipated wall = two-legged ≤9B VLM extraction fidelity** (localization recall + within-span instance recognition; count≠#gold-clips in ~48%). Binding risk = the SCC wall, now in video; false-positive compounding over 60+ segments. P≈0.16 (deflated 0.22→0.16). | PENDING | `ledger_v_frozen_meta.json`; `agent_logs/LV0.md` |
| 4 | **PIXLEDGER** | documents | LongDocURL (2412.18424) primary; CiteVQA (2605.12882) P3 headline | P0 oracle +0.15; P0b eater KILL within 5pt; **P1 SCC-gate: precision ≥0.95 ∧ recall ≥0.90 ∧ yield ≥0.70 ∧ q-level ≥0.80**; P2 parser-gate; P3 realized ≥panel+0.10 | `[PENDING]` — P1a built (23 CPU tests green) but **P-P01 STOPPED at GPU gate** (GPU-signoff not granted, `.haste_gpu.lock` held by HASTE-v3, pin now refreshed). **Anticipated wall = P1 SCC dual-channel extraction gate** (the four bars co-hold only if within-question errors are *correlated*; independent errors at k≥3 make q-level 0.80 near-unreachable). P≈0.10–0.12. | PENDING | `pixledger_frozen_meta.json`; `agent_logs/{P1a,P-P01}.md` |
| 5 | **C1-TTT** | text | OOLONG-synth (2511.02817) primary; MuSiQue no-harm control | T-P01: qTTT@8B ≥max(panel incl. FLOP-matched thinking)+0.05 on OOLONG (McNemar p<0.05) ∧ ≥max(panel)−0.02 MuSiQue; oracle-span arm ceiling; T-RUN: F22 target must ADD over qTTT | `[PENDING]` — T1a built (11 test groups green), **T-P01 STOPPED at GPU gate**. **Deflated P 0.30→0.12** (T0). **Anticipated walls:** (a) mechanism-regime mismatch (qTTT is a *retrieval* mechanism; OOLONG is *aggregation* — no single target span); (b) panel-ceiling on OOLONG; (c) F22-target ≈ EASE retriever-target (BASED F35: trained query-aware head added only +0.014). | PENDING | `c1_ttt_frozen_meta.json`; `agent_logs/{T0,T1a}.md` |
| 6 | **SCC / executable-aggregation** | text | Loong / DEC1 battleground | beat the composed panel on entity-anchored + aggregation QA | **RESOLVED NO-GO** — retrieval (reranker/IRCoT) beats it on the DEC1 battleground; the ≤9B verified-extraction fidelity wall (~0.78 unverified per-record; execution amplifies every surviving error). *This is the origin of the "Panel Is the Ceiling" thesis.* | RESOLVED-NEG | project memory `project_based_state.md`; **spine (see FINDINGS/DECISIONS)** — human to fill exact cells |
| 7 | **HASTE: selection** (windowed-FA / needle-supervised selector) | text | *prior-program — see spine* | *beat retrieval/full at working scale* | **Selection wall** — label-free generic selector = label-free floor; needle supervision required (F28). Placeholder — human fills exact benchmark/bar from HASTE spine. | RESOLVED-NEG (placeholder) | prior-program negatives (HASTE), **see spine** |
| 8 | **HASTE: compression / gist** (ICAE) | text | *prior-program — see spine* | *beat full-context reader at ratio/length* | **Compression/gist wall** — needle-supervised ICAE reaches parity @4K/8K, **collapses @16K** (cliff at 51×). Placeholder — human fills from spine. | RESOLVED-NEG (placeholder) | prior-program negatives (HASTE), **see spine** |
| 9 | **HASTE: reader-training** (M5 read-selector / SFT recovery) | text | *prior-program — see spine* | *supervised reader beats the panel* | **Reader-training wall** — E0/A8 INDETERMINATE_TRAINING; unachievable frozen control bar; the wall is the ranking/budget, not the score (F35/F36). Placeholder — human fills from spine. | RESOLVED-NEG (placeholder) | prior-program negatives (HASTE), **see spine** |
| 10 | **HASTE: TTT** (test-time training family, HASTE-era) | text | *prior-program — see spine* | *beat the panel via inference-time adaptation* | **TTT wall** — placeholder; positioned here as the prior TTT negative that C1-TTT (#5) re-probes with F22 targets. Human fills exact cells from spine. | RESOLVED-NEG (placeholder) | prior-program negatives (HASTE), **see spine** |
| 11 | **HASTE: attention-head selection** (F22/qattn, O13) | text | MuSiQue / entity-anchored factoid QA | selector beats max(bm25, dense) oracle gap by ≥+0.15 | **Attention-head selection wall (O13 NO_GO_STOP)** — pre-reg CRUX `oracle−max(bm25,dense)` = −0.005/+0.005/+0.000 (CI hi ≤+0.035 ≪ +0.15); dense retrieval saturates the oracle ceiling on entity-anchored factoid QA even under paraphrase. (Positive: the training-free qattn selector *is* genuinely query-dependent — a mechanistic result, not a beat-the-panel win.) | RESOLVED-NEG | project memory `project_haste_v2_status.md` [F41/O22/DEC23]; **spine** — human confirms cells |

**Tally: 11 rows — 3 PENDING (rows 3,4,5), 8 RESOLVED (rows 1,2 blocked-not-run; rows 6–11 negatives at a
named wall, of which rows 7–10 are placeholders for the human to fill exact benchmark/bar cells from the HASTE
spine).** The probe-week still needs to fill the three PENDING rows: LV-P01 (LEDGER-V), P-P01 (PIXLEDGER),
T-P01 (C1-TTT). Per the retro's stop rule (§5): if LV-P01 and P-P01 both die, the probe-week ends and this
audit ships.

---

## 4. Threats to validity (the retro's own concerns, named honestly)

1. **All P-estimates and bars are Claude-generated (no cross-family review).** The paper/benchmark claims are
   source-verified, but every P≈0.16, every kill-bar, and every "wall" judgment came from de-risk agents →
   Fable → consolidation — all Claude. This is a self-consistent loop that could be *confidently wrong*
   (retro §3.2). Before submission, the bars and the boundary claim need gpt-5.3-codex / glm cross-family
   review. **The freeze discipline protects against goalpost-moving, not against a shared blind spot.**
2. **The EC-Bench pivot may have preserved the mechanism at the cost of the "why-use-this."** LEDGER-audio had
   a real practitioner story (hour-scale privacy-locked meetings/clinical audio). LEDGER-V is video
   counting/enumeration, where the privacy argument is gone and frontier VLMs are the natural tool. A 0.16
   *win* on EC-Bench could still fail the "why would anyone use this?" test that sank HASTE — clearing the
   accuracy bar and re-earning the original rejection. P(anyone-cares | win) is in no frozen meta (retro §4d).
3. **The non-text panel translation is unproven with reviewers.** "Beat BM25+dense+reranker+IRCoT+full" is
   crisp for text. For video/docs/audio the honest panel is a *translation* (frame-sampling / caption-RAG /
   ColQwen / VLM / CLAP / transcript-BM25). Whether a reviewer accepts that translation as "the composed
   panel" is unproven (retro §3.4). The paper must argue each translation explicitly (skeleton §4).
4. **The live lanes are not independent bets.** LEDGER-V and PIXLEDGER share their binding risk — the ≤9B
   two-legged extraction-fidelity wall (the SCC wall, now in video and in documents). The "diversified
   probe-week" framing oversells it; the union P is lower than it looks, and the modal outcome of everything
   currently queued is a negative (retro §3.1). *That negative is exactly this paper.*
5. **The apparatus risks becoming the work.** No GPU experiment has yet moved the empirical needle; the
   probe-week is expanding, not converging (retro §4a–b). Writing the audit *now, in parallel* is the hedge.

---

## 5. What this needs before submission (checklist)

- [ ] **Fill the placeholder rows (7–10)** with exact HASTE benchmarks, bars, and walls from the spine
      (FINDINGS / DECISIONS / JOURNAL) — the drafting agent has no HASTE repo access; the human/X-CONS fills these.
- [ ] **Confirm rows 6 (SCC) and 11 (O13)** exact cells against the spine (memory-sourced here).
- [ ] **Resolve or explicitly scope the 3 PENDING rows.** Either run LV-P01 / P-P01 / T-P01 (GPU-gated) and
      record the realized wall, or state them as "probe frozen, not run" with the anticipated wall and the
      pre-registered bar (still a legitimate boundary contribution *because* the bar was frozen first).
- [ ] **Cross-family review of the bars and the central claim** (gpt-5.3-codex / glm) — threat §4.1.
- [ ] **Write and defend the per-modality panel translation** (threat §4.3) — the reviewer-acceptance risk.
- [ ] **Address the "why-use-this" for each live modality** (threat §4.2), especially LEDGER-V video counting.
- [ ] **Decide the framing scope:** is the claim "the panel is the ceiling at ≤9B" (working-scale, defensible)
      or a stronger cross-scale claim (RAH clears OOLONG at frontier+agentic — must be scoped to
      "working-scale non-agentic").
- [ ] **Venue + positioning** vs the saturating literature (DS0: the exclusive windows are closing monthly —
      the boundary loses value the longer it waits).
- [ ] **Pin the exact panel definition and the eater-check config** used across all four modalities so the
      cross-modal comparison is apples-to-apples on backbone (the shared-OCR/shared-reader fairness rule
      generalized to every modality).
