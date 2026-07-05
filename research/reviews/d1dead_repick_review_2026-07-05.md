# Review record — D1_DEAD re-pick (Fable + 3 Claude re-ranks + adversarial red-team)

*2026-07-05. Companion to `research/design_notes/d1dead_repick_2026-07-05.md`. Every load-bearing `[OURS]`
number was validated against the run JSONs by the engineer before adoption; `[EXT]` numbers are web-sourced with
primary citations (see the design note §4) and are NOT yet independently re-verified.*

---

## A. Fable (`claude-fable-5`) — cross-family result-review + re-rank

**Numbers audit:** every figure Fable cited traces exactly to `paper_results_d1_stageB_musique_3b.json` /
`_stageA_` (two_pass_oracle 0.16 vs rerank 0.49 → −0.33; sp_qattn 0.11; correct−wrong bridge +0.06; dense 0.30;
hop_necessity −0.09; oracle_answer_only 0.63; full 0.18; the EM decomposition 0.49×0.63+0.51×0.06≈0.34).
**No fabrication.**

**Key contributions:**
- **Precise D1_DEAD scoping** (adopted verbatim in the design note §1): what died is *qattn as the ranker*, not
  "bridges can't be followed"; **no salvage probe** (best case = matching a $0 reranker → fails the hard rule).
- **The D3 listwise amendment** (a genuine catch): a pairwise `(q,p)` student *structurally cannot* condition on
  the other passage where the bridge lives → converges to a tuned reranker → D3's mechanism evaporates unless the
  student is **listwise with cross-passage attention.**
- **The precision reframe:** oracle_answer_only 0.63 > oracle_multi 0.54 → the exploitable core is single-answer-
  passage *precision*, not coverage (good for D3, kills D2).
- **G0 gate-first**, with an ordered verdict tree and the observation that **IRCoT — a binding baseline — has
  never been measured in this program**, so no direction currently has a defined must-beat bar (which forbids a
  build).
- **Honesty:** estimates a "meaningful probability" the opening evaporates at 7B (rerank already ate half of it
  at $0); notes Stage A's original PASS was under-specified (gated vs rerank EM 0.26 on a collapsed reader, never
  vs IRCoT).

**Ranking:** G0 (gate) rank-0 → **D3-amended-listwise conditional rank-1** → D6 swap-in → D2 parked (hop_necessity
−0.09) → D1/D4/D5 dead.

---

## B. Three independent Claude re-ranks (distinct priors)

All three ranked **D6 (reader-side training) rank-1** (diverging from Fable's D3-lead) and converged on
gate-first. Priors and deltas:

- **Retrieval/selection-skeptic:** treats the entire in-context *selection* family as largely closed for BASED
  vs rerank+IRCoT; D6 is "the only 'why' the $0 reranker doesn't already own." Adds the `[EXT]` scaling caution
  (selection gains reverse with reader strength, 9/10 settings p<0.05).
- **Reader-side:** D6 clears the hard rule *iff* a single-prefill trained reader beats rerank AND IRCoT AND a
  free thinking-model reader; calibrated prior D6 clears the FULL bar ≈ 35%.
- **Reviewer-novelty:** ~25% prior on a clean hard-rule win; surfaces **D7** (training-free minimal-sufficient-
  context / precision reading) as a genuinely novel, cheapest companion; demotes D3 (teacher likely shares D1's
  failure; moving HippoRAG-2/BridgeRAG bar).

**Consensus build-order prior (panels):** D6 > D7 > D3, all downstream of G0; ~25-40% chance G0 → boundary paper.

---

## C. Adversarial red-team of the engineer's gate-first lean — verdict REVISE

Attacked the *first-draft* combined gate (ceiling re-establishment + a naive D3 answer-attention pre-check). Two
BLOCKERs and five MAJORs; **all are folded into the G0 design in the design note.**

**BLOCKER 1 — the gate omitted the two portfolio-deciding baselines.** A naive "ceiling + D3 probe" gate runs
neither a **thinking-model reader** (Qwen3-8B-Think, which `[EXT]` closes the recognition gap for free) nor
**IRCoT/Search-R1** (the hard-rule comparator). Any "green" would be undefendable against "just use the thinking
model / just use IRCoT." → **Resolved:** G0 §5 adds `R_think` as a first-class reader and an IRCoT/Search-R1 arm;
the verdict tree gates on both (gate 4 FREE_LUNCH, gate 3/5 include IRCoT).

**BLOCKER 2 — the D3 answer-attention pre-check is confounded by answer-token leakage (false-green risk).** The
hop-2 passage contains the answer string by construction; teacher-forcing the answer and measuring attention
measures *lexical answer-presence*, not bridge-following (the ReSCORE over-fire) — it passes "recall ≥ 0.7" for
the wrong reason, and that signal is unavailable to a query-only student. → **Resolved:** G0 §5/§6 gate 6
requires an **answer-MASKED control** + a **question-attention baseline**, scored as a *delta*, reframed to
bridge-reachable-without-answer-leakage.

**MAJORs (all folded):**
1. **FILM-7B (the consensus D6 de-risk) was dropped** while the lower-ranked D3 probe was bundled — a priority
   inversion. → G0 §5 makes `R_film` + its Mistral backbone first-class; verdict-tree gate 5 is the D6 test.
2. **No pre-registered MECE verdict tree; halo risk from bundling probes.** → G0 §6 is an ordered MECE tree;
   ceiling and attention probes reported separately.
3. **Power/scope:** D1's n=100 gave ±~0.09 CIs — too wide for the +0.05 effects the bars require (INDETERMINATE
   risk). → n≥200 with a stated MDE; **pin 2Wiki** (the harder bar) for any method claim (MuSiQue-only =
   dataset-cherry-pick / a collapse-trap cousin).
4. **Attention-probe operational hazards:** eager attention required (SDPA/FlashAttn return no weights — the
   HASTE-O13 bug); retrieval heads must be **re-derived at 7B** (not reuse the 3B's 29@p95); budget the 16K@7B
   eager pass **separately**. → All stated in G0 §5.
5. **7B non-thinking may be an insufficient ceiling reference** (the gap persists to 14B/32B; gains reverse with
   reader strength). → Flagged as residual risk in the design note §8; escalation to 14B pre-registered in gate 1.

**Collapse-trap assessment (red-team):** MEDIUM-HIGH, only *partially* mitigated — the trap mutated from
parameter-count to **reader-class** collapse; the escape is `R_think` in the gate (done). A FILM win is itself
collapse-exposed (must beat rerank+IRCoT+thinking, not just its own weak backbone). MuSiQue-only is a
dataset-collapse cousin.

**"Just use IRCoT / a reranker / a thinking model":** the first-draft gate re-measured only the *weakest* of the
three (the reranker) and left the two strongest un-run. → G0 runs all three.

---

## D. Net position adopted

Gate-first (G0), zero-train, before any build; a pre-registered MECE verdict tree maps joint outcomes →
{build D6 / build D3-iterative / build D7 / new family / boundary}. Build-order prior D6 > D7 > D3, but **the
gate decides.** The Fable-vs-panel D3/D6 divergence is resolved inside G0 by the de-confounded D3 probe. No GPU
run without the human's go; scope (FULL vs LEAN) is the human's call (design note §7).
