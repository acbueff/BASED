# BASED — OPEN QUESTIONS

## O1 — Which method direction beats the standard long-context baselines (BM25 + dense + reranker +
iterative-RAG + full) on a real task family, on a working 3B/7B base? — OPEN (the founding question)
IDEATION DONE (2026-07-05, `research/design_notes/kickoff_directions_2026-07-05__fable.md`, engineer-validated):
6 directions across 5 paradigm families (4 orthogonal to frozen-decoder+selection). **LEAD = D1: decoder-native
iterative bridge-following selection** — ceiling gate CLEARS on our own data (oracle_answer_only 0.60 ≫ single-pass
retrieval 0.175 = +0.425 on MuSiQue-2hop [OURS-R3]; the answer paragraph is readable but not query-matchable). The
UNMEASURED link = the pass-2 bridge re-query (F41's 100% recall was single-hop gold). NEXT = the zero-train D1
Stage-A/B de-risk at Qwen2.5-3B (4-clause pre-registered bar in the design note). Must-beat comparator = iterative
RAG (IRCoT/self-ask), NOT in the harness → external sourcing for the build. Human-gated: run the D1 de-risk?

Next-free id: **O2**.
