# C1 feasibility (qattn page selector) — RESULT: SURVIVES the cheap-kill (2026-07-14)

*Ran `scripts/c1_selector.py --feasibility` on the 40 frozen longdocurl items (Qwen3-VL-8B, eager two-pass,
coarse adaptive-res scoring, scorer-only — no read). Cheap-kill question: does qattn find the gold page (vs
CLIP's KG1 recall 0.10-0.20), and is it genuinely QUERY-driven (wrong-q control)? Result `c1_feasibility.json`.*

## Result: SURVIVES.
| metric | n=40 (cap 3500 tok) | n=32 (cap 6000 tok) |
|---|---|---|
| qattn gold-recall@b | **0.57** | 0.72 |
| wrong-q (shuffled) gold-recall | 0.38 | 0.38 |
| **query-driven gap** | **+0.20** | +0.34 |
| McNemar (real-only vs wrongq-only) | 8 vs 0, **p=0.008** | 11 vs 0, p=0.001 |
| median gold rank (0 = #1) | **0** | 0 |
| CLIP baseline (KG1) | 0.10-0.20 | 0.10-0.20 |

## Reading
- **qattn beats CLIP 3-5× on gold-recall** — the KG1 "CLIP can't find the gold page" was indeed a
  weak-retriever artifact for a query-conditioned *attention* selector (CLIP text-image is weak on text-dense
  pages; qattn reads the model's own question→page attention).
- **Genuinely query-conditioned** (unlike F35's query-INVARIANT residual-dot head): shuffling the question
  NEVER helps and removes the gold page in 8/40 (n=40) / 11/32 (n=32) cases; zero reverse cases; McNemar
  p≤0.008. Since token-shuffle preserves the content words, word-ORDER mattering ⇒ compositional query use.
- **There IS a query-invariant floor (0.38)** — a page-saliency prior finds gold 38% regardless of question
  — but it too beats CLIP (0.38 > 0.20), and the query-driven gap sits ON TOP of it.
- **Resolution is a real lever:** recall 0.72→0.57 when the scoring budget was halved (6000→3500 tokens) to
  fit the largest items. The read-eval should score at the best resolution memory allows (single eager
  prefill caps ~15K tokens; page-chunked prefill would lift the cap).

## What this is NOT (discipline — do not over-claim)
- **Gold-RECALL, not answer accuracy.** The method WIN = C1-selected pages → the reader ANSWERS better than
  the panel at matched budget. Recall is necessary, not sufficient.
- **Not yet vs ColPali** — the mandate-critical strong doc retriever. ColPali may match qattn's recall (both
  are doc-aware); C1 must then win on ANSWER accuracy or via the query-conditioning ColPali lacks.
- **Lenient control.** Token-shuffle keeps content words; add a DIFFERENT-question control for the read-eval.
- n=40, longdocurl only, SCREEN-scale. A claim needs the ≥500 confirmatory + cross-family review.

## Next (the read-eval)
1. Add `c1_qattn` READ arm to the eval: select top-b pages by qattn → read at full res → answer accuracy.
2. Panel at matched budget: full / oracle / CLIP / **ColPali** / random+trunc, + the different-question control.
3. Primary endpoint (truncation-defense): `c1_qattn − max(full, best-trunc, random, best retrieve-then-read
   incl. ColPali)`, paired-bootstrap LB95>0, on longdocurl 64K+128K.
4. **Cross-family review the positive** (Sol+codex) BEFORE believing it → then the ≥500 confirmatory.
