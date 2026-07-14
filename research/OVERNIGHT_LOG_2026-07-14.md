# BASED-MM overnight log (2026-07-14 → morning) — autonomous C1 read-eval

Human asleep; authorized autonomous continuation + Fable deep-research on walls. Brief:
`research/HANDOFF_PROMPT_2026-07-14_C1_READ_EVAL.md`. Appended per milestone.

- **[start]** C1 feasibility SURVIVED (qattn gold-recall 0.57-0.72 vs CLIP 0.10-0.20; query-driven p<=0.008).
  Built `scripts/c1_read_eval.py` (Phase A eager qattn scoring → Phase B SDPA read; arms full/oracle/c1_qattn/
  c1_qattn_diffq/clip/random/trunc). CPU-selftest green. Next: GPU-smoke → 40-item run → score → ColPali → review.

- **[milestone 1] read-eval smoke (n=4)**: pipeline GREEN. Concerning signal — c1_qattn ≈ full on all 4
  (c1 beats CLIP 0.00 decisively but does NOT beat full-context). Traces to KG1: longdocurl oracle 0.66 ≈
  full 0.63 (the "clear" was oracle-vs-weak-retrieval, not oracle-vs-full). Truncation-defense endpoint needs
  beating max(full,...). n=4 too small (all 4 in the query-invariant subset). RUNNING full n=40 to decide;
  if SATURATED holds, ColPali can't rescue (only strengthens panel) → dispatch Fable on the core wall.

- **[milestone 2] Phase A (qattn scoring) — the DIFFQ CONTROL LOOKS BROKEN FOR C1.** On 34/34 items
  `qattn_rec == diffq_rec` EXACTLY (21 both-hit, 13 both-miss; qattn recall 0.62). A *coherent different-item*
  question reproduces qattn's page selection perfectly. Yet feasibility's token-SHUFFLE changed recall on 8/40.
  Reconciliation (NOT a bug): the selector responds to query COHERENCE / page-saliency, NOT query CONTENT — a
  shuffled word-salad attends diffusely (drops gold on 8), but ANY coherent question lands on the same salient
  page. The feasibility "query-driven p<=0.008" was coherent-vs-word-salad, not content-conditioning. **This is
  the F35 shape recurring** (HASTE: trained query-aware head added no needle-independent selection). The
  stronger diffq control (handoff-mandated) exposes it. Decisive test = Phase B answer accuracy + the
  answer-level query-driven control (c1_qattn vs c1_qattn_diffq). Prep: colpali-engine 0.3.17 installed
  (transformers 5.5.4 compatible, --no-deps, env intact) + ColQwen2-v1.0 adapter + colqwen2-base downloaded;
  `scripts/c1_colpali_arm.py` built + CPU-selftest green.

- **[milestone 3] CRITICAL BUGFIX — the diffq control was VACUOUS (killed + fixed + re-running).** Before the
  first run finished I verified the donor questions: the pin = 20 unique longdocurl docs × 2 length buckets
  (items 0-19 = 64K, items 20-39 = the SAME 20 docs @128K). `donor_question` used offset `len//2 = 20`, which
  mapped every item to its OWN 64K/128K twin → an IDENTICAL question → `c1_qattn_diffq` selected the same pages
  as `c1_qattn` BY CONSTRUCTION. So the "c1==diffq / query-control-fails / F35-shape" signal from the killed
  run + the smoke was a **harness artifact, NOT a finding.** Fixed `donor_question` to pick the first item with
  a different `orig_id` (+ a runtime assert donor≠real). Verified: 0 vacuous donors; clean run's first item now
  shows `qattn_rec=1 diffq_rec=0` (a different question no longer finds gold — a WORKING query-content control).
  Killed PID 6016, re-froze the bar (v2), re-launched PID 12063. **Feasibility UNAFFECTED** (it used
  token-shuffle, a separate valid control). ColQwen2 discrimination smoke (real longdocurl page): gold ranked
  #1 (23.82 vs 18.29, spread 7.56) despite a benign `custom_text_proj` LoRA key-map warning under tf-5.x →
  retriever is functional (slightly-degraded = a conservative strong baseline). Lesson: the vacuous control
  would have shipped a false "query-invariant" claim — always verify a control actually varies.

- **[milestone 2] C1 read-eval n=29 (11 largest OOM-skipped in Phase A) — DECISIVE NEGATIVE.**
  acc: oracle 0.72 | full 0.68 | **c1_qattn 0.42** | clip 0.12 | random 0.06 | trunc 0.06.
  **c1_qattn − full = −0.26, LB95 −0.41 → C1 LOSES to full-context.** Beats clip/random/trunc (+0.30/+0.36/
  +0.36). WALL: longdocurl full-context is COMPETENT & not diluted, so subset-selection loses to reading all;
  c1 bottlenecked by 0.66 recall. oracle−full only +0.04 → the KG1 "clear" was oracle-vs-WEAK-retrieval, never
  vs full. ColPali moot (c1<full already). Human caught a donor-question bug (diffq==real, vacuous) — moot for
  this negative (primary endpoint c1-vs-full doesn't use diffq). → DISPATCHING Fable deep-research on the core
  wall: where can a query-conditioned selector beat BOTH full-context AND strong retrieval on long MM QA @≤9B?

- **[milestone 3] Fable deep-research on the wall → decisive PIVOT.** Intersection regime (full-context lossy
  AND retrieval non-saturating) EXISTS and was deferred by KG1: **MM-NIAH text-needle COUNTING/REASONING**
  (full-context 67.6→6.8 @1K→64K counting = hard-lossy; RAG only 45.9 because counting needs ALL needles →
  fixed-k retrieval structurally omits evidence). Wall is NOT fundamental: qTTT (test-time training) is a
  GENUINE +16.5pp@8B accuracy-over-full-context win (never faced retrieval); KV-eviction "exceed-full" proofs
  all in-regime artifacts. RECOMMENDATION: KG1-style screen on MM-NIAH-Count text-needle @8K-128K on
  Qwen3-VL-8B n~150, arms full/oracle/retrieval/random, ordered gates G0 (8K full>=0.40 reader-competent — the
  real risk, counting is partly a reader wall at <=26B) / G1 (LB95(oracle-full@64-128K)>=+8 lossy) / G2
  (LB95(oracle-max(retr,random))>=+5 not saturated). Pass all → qattn COVERAGE-mode selector + qTTT-port.
  G0/G1 fail → boundary complete → verdict A. Full report: agent transcript; folding into a design note next.

- **[milestone 2b] dilution crux on the 14 LARGEST longdocurl items (mean 60 pages): full 0.60 / oracle 0.56,
  gap −0.04.** Even at max dilution, oracle does NOT beat full (slightly below) → longdocurl is definitively
  NOT a selection regime. C1-longdocurl negative is airtight; the KG1 "clear" was purely oracle-vs-weak-retrieval.

- **[milestone 4] NIAH screen smoke + needle-bugfix.** Needles are SUBSTRINGS inserted into haystack ctxs
  (not standalone) → fixed oracle detection to substring-match. Raw-output diagnostic (mm-niah-0, answer [1]):
  full=1.0 @8K(in_len 6463) and @64K(in_len 53098), oracle=1.0 — pipeline correct (RAW output '[1]'). Earlier
  all-0 smoke = needle bug + 2 unlucky hard items. Launching full 152-item screen.

- **[milestone 5 — PIVOTAL POSITIVE] MM-NIAH counting screen (n=152): LICENSE_COVERAGE_SELECTOR — ALL 3 GATES PASS.**
  per-cell acc (full/oracle/retrieval/random): 8K .58/.92/.63/0 · 32K .32/.92/.42/0 · 64K .18/.90/.21/0 ·
  128K **.11/.87/.05**/0. G0 full@8K=.58>=.40 ✓ (reader competent short). G1 oracle-full@64-128K delta +.74
  LB95 **+.63** ✓✓ (full COLLAPSES with length, oracle holds ~.90 = genuine dilution). G2 oracle-max(retr,rnd)
  delta +.75 LB95 **+.64** ✓✓ (retrieval collapses .63->.05 = counting defeats fixed-budget retrieval).
  **THE FIRST regime where full is lossy AND retrieval can't saturate — huge headroom (128K oracle .87 vs full
  .11 vs retr .05).** Fable's prediction confirmed. LICENSES (not yet wins) the method → build the qattn
  COVERAGE-mode selector (keep ALL needle-like chunks, not top-b; counting needs all needles) + qTTT-port.
  Verdict `research/niah_screen_verdict.json`.

- **[milestone 6] Coverage selector on MM-NIAH counting → NO_WIN + a refined wall.** qattn text-chunk needle
  coverage ≈ 0.03 (mean-agg washed the needle out → fixed to max-agg → needle now ranks top-4/top-7 but NOT #1;
  non-needle distractors outscore it). Decisive: **BM25 retrieval scores 1.0 on most items at the method's
  fair budget** (needles are LEXICAL: "key"/"penguin" ∈ question) → the screen's G2 "retrieval can't saturate"
  was largely a TIGHT (oracle-token) budget artifact; at fair budget BM25 saturates lexical-text counting.
  qattn beat CLIP on longdocurl only because CLIP was weak on doc IMAGES; here the strong LEXICAL baseline ties
  it → no query-conditioned advantage. WALL: the mandate's intersection needs lossy AND NON-LEXICAL AND
  reader-competent; text-counting = lexical (retrieval-solvable), image-counting = reader wall (Fable: dead
  ≤26B). → DISPATCHING Fable #2 on the refined wall. `research/niah_coverage_verdict.json`.

- **[milestone 7] CPU pre-screen for Fable#2: reasoning-text is NON-LEXICAL.** BM25 gold-recall@n_needles +
  question-needle lexical overlap: reasoning-text **0.38 / 0.24** (non-lexical!) vs counting-text 0.56/0.78
  (lexical) vs retrieval-text 0.62/0.51. Reasoning needle e.g. "meeting starts at 3 PM ends at 4 PM" for
  "What occurs at 1 PM?" → temporal reasoning, no keyword match → BM25 weak. This is the mandate profile
  (lossy + NON-LEXICAL), pending reader-competence @≤9B. Data + screen infra ready (metric = sub_em). Awaiting
  Fable#2's decisive rec (reasoning-text screen vs qTTT reader-pivot vs boundary-complete).

- **[milestone 8] mmlongdoc lossy precondition (reader-only, n=17): NOT LOSSY.** full@8K .57 / full@128K .51 /
  oracle@128K .57 → lossy +.06, oracle-headroom +.06. Same non-lossy profile as longdocurl → Fable#2's
  recommended qTTT cell (MMLongBench-Doc) fails the lossy precondition on native-long Qwen3-VL-8B (its
  published degradation doesn't replicate). ~+.06 total headroom → no room for any method there.
- **[STRATEGIC FORK reached]** The docQA cells (longdocurl, mmlongdoc) are NOT lossy at ≤9B; the lossy cells
  (NIAH counting/reasoning) are retrieval-solvable (lexical) or reader-walled (images). This is the SAME
  trilemma closing on reader-side qTTT: lossy cells are retrieval-inclusive-panel-saturated; non-lossy cells
  have ~0 headroom. qTTT's published wins beat FULL-CONTEXT but (Fable#2 flag) NEVER a STRONG RETRIEVER
  head-to-head. → Escalating to the human: the method mandate (beat full AND strong retrieval @≤9B) is at a
  complete-boundary decision point. The ONE remaining cheap-kill = KG3' oracle-LoRA on the LOSSY counting cell
  (not mmlongdoc); it needs a correctness-critical per-instance LoRA-TTT build best executed with the human
  awake + cross-family-reviewed (not rushed unattended). Staged: PEFT 0.19.1 verified, recipe+gate in
  selection_boundary_complete_2026-07-14.md §NEXT.

- **[milestone 9] qTTT (LM-loss per-instance LoRA-TTT) on counting → NO_WIN, and COUNTERPRODUCTIVE.** Aggressive
  diagnostic (n=20, 6 epochs, lr 3e-4): **loss drops hard** (8K 2.6→0.9, 128K 2.6→0.3 — TTT trains fine) BUT
  qttt ties-or-HURTS full — never rescues a full=0 item, BREAKS 5 full=1 items (135/571/338). Aggregate qttt <
  full. LM-fitting the haystack degrades counting/instruction-following (mechanism-mismatch: corpus-LM ≠ learn
  to count needles; Fable's qTTT "least-motivated on aggregation" flag confirmed). qTTT-LM on counting DEAD.
  → Per DOCTRINE (no boundary): 2 methods now failed (C1-selection, qTTT-LM) → Fable #3 for a fresh method
  with a DEFINED-baseline-family win framing, armed with 3 empirical kills. `research/niah_qttt_verdict.json`.

- **[milestone 10 — STRONG LEAD] MM-NIAH reasoning-text satisfies ALL 3 mandate conditions (n=15, reader-only).**
  full@8K 0.73 / full@128K **0.20** (LOSSY +0.53) / oracle@128K **0.60** (reader-competent, headroom +0.40) /
  BM25@fair-budget **0.33** (RETRIEVAL-RESISTANT: oracle-bm25 gap +0.27 — non-lexical, unlike counting's
  BM25=1.0). CONTRADICTS Fable#2's "reasoning retrieval-solvable" (that was generous-budget RAG; at matched
  budget BM25 leaves +0.27). → the FIRST cell where a query-conditioned SELECTOR (qattn, reads internal
  relevance > lexical) can plausibly beat full (0.20) AND BM25 (0.33) toward oracle (0.60). Building the
  reasoning-text qattn-selection eval now (parallel to Fable#3). Gate: qattn > max(full,bm25) LB95>0.

- **[milestone 11 — Fable#3 → THE METHODS-PAPER PIVOT: QSELECT-KV].** Reframe our qattn selector as a KV/token
  COMPRESSION method; contest the DEFINED query-agnostic/in-place compression FAMILY {SnapKV, H2O, LOOK-M,
  MEDA, FastV, random, trunc} at MATCHED budget (5/10/20%) on MMLongBench. NEUTRALIZES both kills: full = the
  reference CEILING (not a competitor) → longdocurl non-lossiness is an ASSET (retain 0.657@10%); retrieval is
  OUTSIDE the family (reference rows only). Slot verified open 3rd time (no compressor on MMLongBench/64-128K).
  Query-conditioning edge proven in text (Quest 99% vs H2O 0-10% @1K budget). CRUX: SnapKV is ALSO query-aware
  → our edge must be MECHANISTIC (ours=chunked position-INVARIANT isolated scoring; SnapKV=in-place end-of-128K
  attention, position-diluted); test by early-gold stratum. P(beat SnapKV)<0.5 → SnapKV IN run#1. reasoning-text
  DEMOTED to stress cell (dense RAG +17pp; my BM25-only profile was optimistic). GATE KG-C1KV: qattn vs
  best-of-family @10%, LB95>0 per cell, ≥+4pp on ≥1 cell, no cell <family-best−2pp; cells longdocurl(retain)+
  counting(lossy stress); reuses pinned data+scorer. Rescope ladder: lose-only-to-SnapKV→position-invariant
  stratum claim/hybrid; win-only-lossy→scope to lossy; lose-broadly→C6 reader-cal. Building the contest harness.

- **[milestone 12] QSELECT-KV smoke → the "isolated position-invariant" edge FAILS.** cov(ours-isolated /
  snapkv-inplace) = 0.0 / 1.0 on all 8 items: in-place (SnapKV-style, = our prior working qattn) FINDS the
  needle; isolated-per-chunk scoring does NOT (and is slow: a two-pass per chunk × ~500-1200 chunks → 2min+).
  So Fable#3's proposed novelty (isolated beats in-place) is dead; our real scorer ≈ SnapKV (both in-place,
  query-aware, question-last). No CLEAN edge over the strongest baseline on this cell. Rescope ladder → either
  the MODEST "query-aware qattn > query-agnostic H2O/FastV/random/trunc, ties SnapKV" (a defined-family win but
  weak novelty over SnapKV) OR pivot to C6 reader-calibration adapter (never built, higher ceiling, big train
  build). STRATEGIC FORK → human steer. `research/qselect_kv_verdict.json` (NO_WIN on the isolated edge).

- **[milestone 13] C6-distill (reader-cal adapter, held-out n=40x2) → NO_WIN, HURTS.** 64K vanilla .525/c6 .275/
  oracle .825; 128K vanilla .275/c6 .175/oracle .775. c6_distill .225 < vanilla .40 (LB95 −0.275). Adapter
  DEGRADES held-out (overfits train; same shape as qTTT-LM: narrow LoRA training hurts the competent base).
  Oracle .80 confirms headroom is real. Before routing away: (a) gate needs the supervised (lam=0) ablation
  anyway; (b) 250-step/1e-4 may overfit + KL may hurt → running LIGHTER supervised-only (steps 80, lr 5e-5,
  lam 0), the MMProLong-style gentle long-ctx FT. If that ALSO hurts → reader-side adaptation dead on this
  cell → next idea (C4 audio / Fable#4). `research/c6_distill_results.jsonl`.

- **[milestone 14] C6-supervised (lighter, 80 steps, lr 5e-5, lam 0) → NO_WIN, also HURTS.** 64K vanilla .525/
  c6 .45/oracle .825; 128K vanilla .275/c6 .20/oracle .775. c6_supervised .325 < vanilla .40 (LB95 −0.15).
  BOTH C6 variants (+qTTT-LM) HURT held-out → narrow LoRA adaptation degrades the competent base at this scale
  (MMProLong's +11.7 needs a large diverse recipe, not a cheap adapter; reproducing it ≠ novel method). C6 DEAD.
  **SIX method variants now killed** (C1-selection, coverage, qTTT-LM, QSELECT-isolated, C6-distill, C6-supervised).
  Pattern: selection loses to full(not-lossy)/retrieval(lexical); reader-side LoRA adaptation HURTS held-out.
  Cheap-kills exhausted → STRATEGIC FORK to human (remaining = substantial builds): (i) compression-family
  rescope (query-aware qattn > query-agnostic H2O/FastV/random, ties SnapKV — data-ready, modest, shippable);
  (ii) C4 audio (never run, new modality); (iii) Fable#4 new class; (iv) big MMProLong-style training recipe.
