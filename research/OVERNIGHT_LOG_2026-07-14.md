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
