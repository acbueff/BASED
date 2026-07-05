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

**D1 DE-RISK DONE (2026-07-05): D1 is DEAD.** Stage A gate PASSED @3B (oracle_answer_only 0.63 vs full 0.18 =
+0.45), but Stage B (`paper_results_d1_stageB_musique_3b.json`, n=100 MuSiQue-2hop @16K @3B) FAILED: even with
the GOLD bridge, two-pass qattn ans_hop 0.16 < rerank 0.49 (MECHANISM -0.33 [-0.43,-0.24]) — the decoder's
attention does NOT follow the bridge to the non-query-matched hop-2. Two reframing facts: (1) the reranker is
strong on MuSiQue (0.49/0.69) — decoder-native selection is worse than a $0 reranker; (2) the READER is the
bottleneck (rerank recalls 0.69 but reads EM 0.26; clean answer passage reads 0.63). O1 stays OPEN; next =
Fable-review the negative + re-pick (D3 answer-attention retriever / D6 reader training / reader-side precision),
must beat the reranker+IRCoT, 7B/strong-reader check now central. See HANDOFF_PROMPT_2026-07-05.md.

Next-free id: **O2**.
