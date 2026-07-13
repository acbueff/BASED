# C1 build plan — training-free query-conditioned page selector on longdocurl (2026-07-13)

*Human DEC (post-KG1): "Build C1 now on longdocurl" (chose to build rather than run the ColPali pre-gate).
Orchestrator note folded in: **ColPali is a member of C1's EVALUATION panel** (not a pre-gate) — a doc-QA
method must beat a strong page retriever to satisfy the mandate, so the O13 trap is retired IN the C1
comparison, not skipped. KG1 result: `kg1_result_2026-07-13.md`. C1 licenses off longdocurl only.*

## The method (C1 = QSELECT): reuse the program's one live positive
C1's core is the O13 **training-free query-conditioned attention-head selector** — `score_context_qattn()`
in `scripts/eval_o13_arms.py` (F22 mechanics; on O13 it was genuinely query-dependent: 100% vs 37-40% gold
recall, wrong-q killed the effect). Port it text→vision, Qwen2.5→Qwen3-VL:

1. **Score:** EAGER two-pass (sdpa returns None attentions in tf-5.5.4 — the codebase standard): chunked
   growing-cache prefill of the CONTEXT (all page visual tokens + interleaving text, `output_attentions=False`,
   OOM-safe), then a question preview with `output_attentions=True`. Per context-token score = mean over
   Qwen3-VL retrieval heads of (mean over question rows of question→context attention).
2. **Aggregate to pages (the multimodal adaptation):** each page = a contiguous span of visual tokens; page
   score = mean (and max, ablation) of its tokens' scores. Select top-b PAGES (b = matched budget = |oracle|,
   the KG1 convention), render via `kg1_screen.render_context(item, top_pages)`, read.
3. **New arm `c1_qattn`** slots into `kg1_screen.py` alongside oracle/retrieval; reuses render + scoring.

## Prerequisite: Qwen3-VL-8B retrieval heads
O13 used frozen top-17 p95 heads for Qwen2.5 (`retrieval_heads_qwen25_{3b,7b}.json`). Port
`scripts/identify_retrieval_heads.py` to Qwen3-VL-8B (NIAH-style copy probe → p95 heads →
`retrieval_heads_qwen3vl_8b.json`). Fallback if mining is noisy: head-agnostic variant (mean over ALL heads,
or top-k heads by question-attention mass per instance) — cheaper, report as an ablation.

## Evaluation (longdocurl, 64K + 128K; the KG1-frozen items)
Arms at MATCHED budget b: **c1_qattn** vs full / oracle / CLIP-retrieval / **ColPali** (the strong doc-page
retriever — the mandate-critical baseline) / random(×10) / trunc-det. Reuse `mmlb_scoring` + the paired
bootstrap. Primary endpoint (truncation-defense, §7): `c1_qattn − max(full, best-trunc, random, best
retrieve-then-read INCLUDING ColPali)`, simultaneous LB95>0. MANDATORY controls: **qattn_wrongq** (shuffled
question — MUST kill the effect, the F35/F36 discipline) + random-at-budget. Report gold-recall of c1_qattn's
selected pages alongside answer accuracy.

## Bars + discipline
- The win: c1_qattn beats the FULL panel (incl. ColPali) at matched budget, LB95>0, on longdocurl.
- If ColPali (in-panel) saturates gold-recall → c1_qattn must still beat it on ANSWER accuracy, else SATURATED.
- **Cross-family review the positive** (Sol+codex) BEFORE believing it (handoff §3) — the program's rule after
  the all-Claude loop burned it. Then the two-stage confirmatory (≥500 longdocurl items, one locked endpoint).
- Freeze the C1 eval bar (git+chmod444+sha256) before the GPU run; GPU-smoke first (M5 lesson).
- GPU + ColPali download = human gate (already GO'd for the build).

## Build order (CPU-first)
1. Port `identify_retrieval_heads.py` → mine Qwen3-VL-8B heads (GPU, cheap). 
2. Add `score_context_qattn_vl` + `c1_qattn` arm to `kg1_screen.py` (CPU-selftest the page-aggregation + budget).
3. Integrate ColPali retriever (download vidore/colpali-class; add `score_docqa_colpali`).
4. GPU-smoke c1_qattn + ColPali on ~3 longdocurl items (attentions present, page-agg sane, no OOM).
5. Freeze → run longdocurl (40 frozen items × arms) → primary endpoint + wrong-q control.
6. Cross-family review → (if positive) confirmatory ≥500.

## Risk register
- ColPali may saturate longdocurl → c1_qattn wins on recall but not accuracy → SATURATED (the O13 trap, now
  inside C1's own panel — the honest place for it).
- Qwen3-VL retrieval heads may not localize as cleanly as Qwen2.5's (different training) → head-agnostic fallback.
- Visual-token attention may be diffuse across a page → per-page max vs mean aggregation ablation.
- n=40 longdocurl (frozen screen subset) is SCREEN-scale for the build; a real claim needs the ≥500 confirmatory.
