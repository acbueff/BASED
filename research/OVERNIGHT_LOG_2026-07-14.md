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
