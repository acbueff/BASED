# CG-Bench cell — de-risk scorecard (2026-07-13)

*The post-LVOmniBench pivot (human DEC = reader-competence screen). CG-Bench is the first cell in the
BASED-MM hunt to survive the cheap-kill gauntlet. This note is the consolidated evidence + the build
go/no-go. Harnesses: `scripts/cgbench_reader_screen.py`, `scripts/cgbench_retrieval_saturation.py`
(both CPU-self-tested). Results: `research/cgbench_screen_phase1.json`, `..._phase2.json`,
`..._retrieval_saturation.json`. Reader = Qwen2.5-Omni-7B (Thinker).*

## The scorecard — every precondition a panel-beating AV-retrieval method needs
| precondition | test | result | verdict |
|---|---|---|---|
| full-context INFEASIBLE (retrieval IS the panel) | video duration | 10–66 min (≫ Omni 32K/~4 min) | ✅ |
| reader COMPETENT given the right evidence | gold clue → reader | Phase-1 (pre-cut gold) **0.683**; Phase-2 (clip gold, harder subset) **0.511** | ✅ / borderline |
| reader USES the evidence (not prior-answerable) | gold vs blind | 0.68 vs 0.43; 0.51 vs 0.28 (LB95>0 both) | ✅ |
| LOCALIZATION matters (concentration helps) | gold vs uniform whole-video | 0.51 vs 0.39 (+0.12, consistent per-subcat) | ✅ (apparent) |
| retrieval CAN'T SATURATE (panel misses the clue) | BM25/dense/reranker recall@5 of gold clue over subtitles | best (dense) **0.351**, misses 65%; **BM25 0.131 < random 0.218** | ✅-leaning (INDET boundary) |
| PRODUCTION trivial | MC (pick a letter) | ✓ | ✅ |

## What the de-risks establish (and what they don't)
- **The cell has the right STRUCTURE.** A 7B reader competent-given-clue + localization-matters +
  full-context-infeasible + text-retrieval-misses-65%-of-clues (BM25 below chance ⇒ evidence is largely
  NON-LEXICAL). This is the profile where an audio/visual retriever can beat a text panel. It is the
  strongest cell of the whole hunt (contrast LVOmniBench: reader near-floor even with the oracle).
- **The ONE thing NOT de-risked is the method's core novelty itself:** can an AV retriever actually FIND
  the ~65% non-lexical clues the text panel misses? That is unmeasurable without building the retriever —
  which is the correct place to be: all cheap preconditions cleared, the method's own claim is the build.
- **Residual risks (honest):**
  1. reader-competence is subset-dependent (0.51–0.68 bracketing the 0.55 bar) → the win MARGIN may be
     thin (AV-retriever-reader ~0.51–0.68 vs a text-panel-reader that gets dense's ~35% of clues).
  2. saturation is INDET not a clean ROOM (dense = 0.35, some semantic findability).
  3. the saturation probe tested TEXT retrieval only — a **visual-frame (CLIP) retriever** is a stronger
     baseline the AV method must ALSO beat; untested. (Cheap follow-up: add a CLIP-frame-retrieval arm to
     the saturation probe before/at the build.)
  4. video-SALMONN S (the 7-8B incumbent, A1) must be beaten end-to-end, not just the panel.

## The build (if GO): the AV relational-join retriever
Per A1's defensible novelty — hard-bimodal, hypothesis-conditioned retrieval with a first-class
query-conditioned AUDIO path + explicit RELATIONAL TEMPORAL JOIN — on Qwen2.5-Omni-7B, evaluated on
CG-Bench (clue-grounded: retrieval-recall directly scorable vs the gold clue spans) vs the full panel
(BM25+dense+reranker+IRCoT+full) + a CLIP-frame-retrieval baseline + video-SALMONN S. Clue-grounded scoring
means the method's retrieval-recall of the gold clue is directly measurable (white-box) — a strong paper.
This is a multi-day build (design → CPU-build+selftests → freeze → GPU eval), the first justified by
cleared preconditions rather than hope.

## Recommendation
GO to the build — with a cheap rider FIRST: add a **CLIP-frame-retrieval arm** to the saturation probe (a
few GPU-min) to close residual-risk #3 (confirm a visual-frame retriever ALSO misses the clues, so the
novelty is the AUDIO + RELATIONAL-JOIN, not just "any frame retrieval"). If a plain CLIP-frame retriever
already finds the clues, the novelty narrows sharply → reconsider. Otherwise build.
