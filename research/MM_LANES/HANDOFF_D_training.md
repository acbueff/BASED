# LANE D — TRAINING RECIPE: long-context adaptation done RIGHT + a novel twist (2026-07-14)

> **You are Lane D of the BASED-MM 4-lane program.** Read `research/MM_LANES/ORCHESTRATION.md` + `CROSS_LANE_LOG.md`
> FIRST. You own the highest-ceiling, longest lane. Orchestrator (Opus 4.8). Doctrine binds: methods paper, NO
> boundary; beat a DEFINED family; freeze; GPU-smoke; cross-family review; serialize GPU; commit; never push/ingest.

## The bet + the SHARP constraint from this session (Finding 2)
Long-context TRAINING can lift the base (MMProLong: +11.7 avg on MM-NIAH at Qwen3-VL-8B; counting 25.3→45.7@64K).
BUT this session proved a **cheap narrow LoRA adapter HURTS held-out** (qTTT + C6-distill + C6-supervised all
degraded generalization). So the naive recipe is a KNOWN failure — Lane D only justifies itself if it (a) uses
a LARGE, DIVERSE, carefully-scheduled recipe (not 80-250 narrow steps), AND (b) carries a NOVEL TWIST that beats
the plain MMProLong-style recipe (else it's "reproduce a known recipe" — weak novelty, which the human rejects
as settling). The twist is the paper.

## Defined family to beat
{frozen base @full-context, naive supervised long-context SFT (the MMProLong-style recipe reproduced), the
in-context/thinking reader}. WIN = the novel-twist recipe beats BOTH the frozen base AND naive-SFT on HELD-OUT
(unseen questions/docs), LB95>0, on MMLongBench (counting + reasoning + docQA), with a compute/FLOP-parity note.

## Candidate novel twists (pick one, justify, gate it)
- **Distillation-from-short-self at scale** (the C6 idea, but done RIGHT: large diverse corpus, gentle schedule,
  KL from the model's own short-context answer distribution) — test whether it beats plain SFT (C6 at cheap
  scale FAILED; does scale + schedule flip it?).
- **Curriculum / anti-forgetting** (interleave short-context task data to prevent the held-out degradation we
  measured — directly targets Finding 2).
- **Amortized query-conditioned compression head** (combine with Lane A: train a small head to reproduce A's
  training-free query-aware selection, generalizing across instances — a learned compressor, joint claim with A).

## Build order (CPU-first; this lane is GPU-heaviest → serialize LAST, do design/corpus while A/B run)
1. Assemble a LARGE diverse long-context training corpus (MMLongBench train splits across cells + held-out
   splits reserved) — CPU/data work, do in parallel with other lanes' GPU jobs.
2. Reuse `c6_readercal.py`'s train loop (logits_to_keep, LoRA, adapter eval) but scale: more data, gentle lr,
   anti-forgetting mix; GPU-smoke the loop (it's validated — no 38GB-logits OOM).
3. Freeze the eval bar → train → HELD-OUT eval vs the family → LB95 gate → cross-family review → confirmatory.
4. **Heed Finding 2:** if even the scaled recipe hurts held-out, the twist is the story only if it beats naive-
   SFT; if naive-SFT itself doesn't beat the frozen base at our scale, post the negative and rescope (the twist
   as a data-efficiency claim on a smaller model, or hand the amortization idea to A).

## Cross-lane (post/consume via CROSS_LANE_LOG.md)
CONSUME: Lane A's compression family + panel numbers (baselines); Lane C's twist proposals; the pinned
train/test splits (reserve held-out consistently across lanes for comparability). POST: the improved base
checkpoint — Lane A re-runs its compression contest on YOUR improved reader (compression-of-a-better-reader =
a stronger joint result); the anti-forgetting finding (does interleaving short-context data fix the held-out
degradation Finding 2 measured?). Coordinate the joint amortized-compression claim with A + C. GPU: you run
LAST (longest job) — use the wait to nail the corpus + the twist + the frozen bar so the GPU run is one-shot.
