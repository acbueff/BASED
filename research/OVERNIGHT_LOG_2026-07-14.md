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
