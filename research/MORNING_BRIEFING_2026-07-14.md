# MORNING BRIEFING — BASED-MM overnight run (2026-07-14)

*Read this first. Full play-by-play: `research/OVERNIGHT_LOG_2026-07-14.md`. All work committed on `master`
(unpushed, spine NOT ingested). GPU idle, tree clean. Two Fable deep-research passes + ~8 GPU runs.*

## Headline
The **query-conditioned SELECTION method is dead** at ≤9B — rigorously, not for lack of trying — and the
reader-side **qTTT** pivot's recommended cell just **failed its lossy precondition**. The method mandate
(beat full-context AND a strong retriever at ~7-9B) is at a **complete-boundary decision point**. Your call.

## What ran, in order
1. **C1 selection (qattn) read-eval → NEGATIVE.** The selector mechanically works (beats weak CLIP 3-5× on
   gold-recall, genuinely query-driven, McNemar p≤0.008) but **loses to full-context on ANSWER accuracy**
   (longdocurl 0.42 vs 0.68, LB95 −0.41). Dilution-check on the largest docs: oracle 0.56 ≤ full 0.60 →
   **longdocurl is not lossy** → selection has no room.
2. **Fable #1 → pivot to MM-NIAH counting** (the one regime predicted lossy + retrieval-resistant).
3. **Counting screen (n=152) → LICENSE on tight-budget gates** (full 0.58→0.11 lossy; oracle 0.87-0.92) —
   then the **coverage selector got NO_WIN**: at the method's FAIR budget **BM25 saturates** (needles are
   lexical: "key"∈question); qattn ties it. The screen's "retrieval can't saturate" was a tight-budget artifact.
4. **Fable #2 → structural theorem: the selection boundary is a CLOSED SET.** Retrieval can fail only via
   (1) sparse non-lexical evidence (text=lexical→BM25 wins; images=reader-wall, Gemini-1.5 at chance) or
   (2) large-fraction aggregation (which also defeats tight-budget selection, and is text-only). No third
   region. Recommended reader-side **qTTT** (adds on top of any pipeline) on **MMLongBench-Doc**.
5. **mmlongdoc lossy check → NOT LOSSY** (full@8K .57 / full@128K .51 / oracle .57; +0.06 headroom). Fable's
   qTTT cell doesn't replicate its published degradation on native-long Qwen3-VL-8B → ~0 headroom there.

## The strategic picture (honest)
The docQA cells (longdocurl, mmlongdoc) are **not lossy** at ≤9B — Qwen3-VL-8B reads 128K documents fine. The
**lossy** cells (NIAH counting/reasoning, full→0.11) are **retrieval-solvable** (lexical needles) or
**reader-walled** (image needles). This same trilemma closes on qTTT: on lossy cells the retrieval-inclusive
panel is already high; on non-lossy cells there's no headroom. **qTTT's published wins (LIFT +11.8pp, qTTT
+16.5pp @8B) beat FULL-CONTEXT but — Fable's own flag — NEVER a strong retriever head-to-head.** That unproven
comparison is both the last novelty and the last risk.

## YOUR DECISION (three options)
- **(A) Fund the last cheap-kill: qTTT KG3′ oracle-LoRA on the LOSSY counting cell** (NOT mmlongdoc). Build a
  correctness-critical per-instance LoRA-TTT harness (PEFT 0.19.1 verified; recipe + gate in
  `selection_boundary_complete_2026-07-14.md` §NEXT). Test: does per-instance adaptation lift full-context
  counting (0.11) above BM25-retrieval on the high-count items where retrieval undercounts? ~1-1.5 GPU-days.
  I did NOT rush this overnight — a training method that could mislead deserves a validated build + cross-family
  review, best with you awake. **My read: ~30-40% it clears the bar** (qTTT beats full but beating retrieval
  is unproven and the trilemma is against it).
- **(B) Accept the boundary result and write it up.** It is now RIGOROUS and publishable: "at ≤9B, no
  query-conditioned selection method beats both full-context and strong retrieval on long multimodal QA — a
  closed-set structural boundary," with C1's clean negative + the counting license/artifact + the theorem.
  This is a strong paper — but it is the boundary paper the mandate forbade.
- **(C) Relax the mandate** (Fable's one supported relaxation): text-aggregation (HoloBench/OOLONG) where
  full-context provably beats RAG at 16k+ AND LIFT-style TTT has precedent — a mandate-compatible METHOD win
  if "multimodal" is negotiable. Would need a fresh screen.

## Recommendation
Run **(A)** as one more disciplined cheap-kill — it's the only way to empirically close the reader-side
question rather than conclude it by logic — but with eyes open (my ~30-40%). If (A) kills, (B) is the honest,
strong result. I did not start (A) unattended because it is the last live method and a rushed training harness
is exactly where a false positive/negative would hide (the program's discipline: cross-family review positives,
GPU-smoke training paths, don't over-claim). Ready to build (A) on your go.

## Artifacts / commits (master, unpushed)
Harnesses: `c1_selector.py`, `c1_read_eval.py`, `niah_screen.py`, `niah_coverage.py`, `mmlongdoc_profile.py`,
`mmlb_scoring.py`. Notes: `c1_feasibility_result_2026-07-14.md`, `selection_boundary_complete_2026-07-14.md`
(the §NEXT qTTT recipe). Results JSONs + verdicts in `research/`. Commits `ba13c83`→`5796dca`.
