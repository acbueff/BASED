# BASED — DECISIONS

## DEC1 — THE HARD RULE (founding, binding). *(2026-07-05)*
BASED produces a strong METHODS paper: a long-context method that BEATS the standard baselines on accuracy
(in particular BM25; also dense, reranker, iterative-RAG, full-context) OR generalizes across long-context
tasks better than any of them. A "characterize a boundary" / "match retrieval" / "win only on a collapsed
base" outcome does NOT count and is not pursued. The "why would anyone use this?" test binds every direction.
See MISSION.md.

## DEC2 — Carry over the HASTE methodology; start a fresh spine. *(2026-07-05)*
Pre-registered bars, oracle upper bounds, paired stats, wrong-query controls, cheap zero-train gates before
builds (the discipline that made HASTE's results trustworthy). Reuse HASTE-v2 harnesses (copied to
`scripts/`, `evaluation/`); do not re-derive HASTE's findings (cite as prior-art). Scale: 3B on the current
system, 7B via HPC; win on a working base.

Next-free id: **DEC3**.
