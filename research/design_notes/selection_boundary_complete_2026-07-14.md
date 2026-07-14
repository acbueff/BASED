# Selection-method boundary COMPLETE @≤9B — and the reader-side pivot (2026-07-14, overnight)

*Consolidates the overnight autonomous run. Two Fable deep-research passes + our own GPU results converge:
a query-conditioned INPUT-SELECTION method cannot beat BOTH full-context AND strong retrieval at ~7-9B on
any tested long-context multimodal cell. The mandate survives only READER-SIDE (qTTT).*

## The empirical record (this session, Qwen3-VL-8B)
- **C1 selection on longdocurl:** qattn selector beats weak CLIP retrieval 3-5x on gold-recall + is genuinely
  query-driven (McNemar p≤0.008) BUT **loses to full-context on ANSWER accuracy** (0.42 vs 0.68, LB95 −0.41).
  Dilution-check on the largest items: oracle 0.56 ≤ full 0.60 → longdocurl is NOT lossy. Selection has no room.
- **MM-NIAH counting-text screen (n=152):** LICENSED on the tight-budget gates (full 0.58→0.11 lossy; oracle
  0.87-0.92) — BUT the coverage selector got NO_WIN: at the method's FAIR budget **BM25 saturates** (needles
  are lexical: "key"∈question), qattn ties it (needle ranks top-4/7, not #1). The screen's "retrieval can't
  saturate" gate was a tight-oracle-budget artifact.

## The structural theorem (Fable #2, cited)
For tight-budget input-selection, leg (b) "retrieval fails at fair budget" is satisfiable only by:
  (1) sparse non-lexical evidence — in TEXT this is template-generated → lexical → BM25 wins (counting-text
      BM25≈1.0; reasoning-text RAG **+17.1pp**); in IMAGES it hits the ≤9B perception wall (Gemini-1.5 at
      chance on MM-NIAH image needles; InternVL counting-image 5.0);
  (2) large-fraction aggregation (HoloBench/OOLONG: full-context beats RAG at 16k+) — but this ALSO defeats
      tight-budget selection by construction (the property starving retrieval starves the selector) AND is
      text-only (fails the MM mandate) + reader-shaky at 8B.
There is no third region → **the boundary is a closed set, not an unfilled gap.** Every MM cell is
not-lossy (longdocurl), retrieval-solvable (counting/reasoning/MMLongBench-Doc via ColPali/M3DocRAG), or a
reader wall (image-NIAH, infoseek/O13). MMProLong (2605.13831) confirms parameter-side headroom exists on
exactly MM-NIAH@Qwen3-VL-8B (counting 25.3→45.7@64K) — the needle selection can't move but adaptation can.

## The pivot: reader-side qTTT (C3, now lead) — the ONLY live mandate-compatible method
Reader-side test-time adaptation exits the coverage game: it adds ON TOP of the best pipeline (incl.
retrieval), so it doesn't need retrieval to fail. Precedent @8B: LIFT +11.8pp (LooGLE), qTTT +16.5pp
(LongBench-v2), MMProLong +11.7 avg (MM-NIAH). NEXT ACTION = KG3′ oracle-LoRA kill-gate (below).

## NEXT = KG3′ (build plan)
- **Method:** per-document LoRA TTT on Qwen3-VL-8B (LoRA r=16-32, LLM blocks only, vision frozen), 1-3 epochs
  next-token on the doc's interleaved stream, answer with adapted weights. Arms: qTTT+full, qTTT+ColPali-pages.
- **Cell:** MMLongBench-Doc (mmlongdoc) 64K/128K, Qwen3-VL-8B. Lossy + multimodal + reader-competent; strong
  baseline = M3DocRAG/ColPali (published SOTA). Secondary LongDocURL.
- **KG3′ (cheapest first):** LoRA-TTT on the GOLD evidence pages (oracle), n=150 screen; panel {full, BM25,
  ColPali, oracle-pages-in-context}. **KILL if oracle-LoRA ≤ best panel +2pp.** Real-method bar: screen ≥+5pp
  over max(panel); confirmatory n≥500 paired. Report FLOP parity (TTT ≈ 2-4× a full pass).
- **Fail branch:** if KG3′ kills → reader-side also closed → escalate to human (mandate unsatisfiable as
  stated; one relaxation with published support = text-aggregation HoloBench/OOLONG if "multimodal" negotiable).
- **Over-optimism flags:** qTTT +16.5 is a different cell (port risk); LIFT never beat a STRONG retriever
  head-to-head (our novelty AND risk — pre-register that comparison); MMProLong occupies parameter-side gains
  (scope to per-instance/frozen-base); reviewers attack TTT latency (budget-parity in the pre-registration).
