# BASED vs QRHead — sharpened novelty + the two-axis pivot gate

*Engineer/researcher, 2026-07-06 (Opus 4.8), autonomy grant; human confirmed the framing. QRHead
(arXiv:2506.09944) read directly from source (abstract + HTML). Supersedes the gate section of
`family_pivot_2026-07-06.md`. STAGED — not ingested. Fable review of this positioning pending before GPU.*

---

## Bottom line

**QRHead already published BASED's F22/F41 mechanism on real long-context — so "a training-free attention-head
selector beats retrieval/full on long multi-hop" is NO LONGER novel. BASED's contribution must be the two
things QRHead never tested, and its thin real margin makes them the crux:**
1. **[Axis-1, necessary] Does the head-selector's edge SURVIVE the strong panel QRHead skipped** — a
   cross-encoder reranker, a THINKING reader on full-context + self-ask, and IRCoT? (QRHead's best-tested
   baseline was Contriever; its real margin was only ~+5, and the DEC1 hard rule requires beating the full
   panel — the exact MuSiQue-2hop failure mode.)
2. **[Axis-2, the headline] Does the head-selector capture NON-LEXICAL/associative relevance that ALL
   embedding/lexical retrievers are structurally BLIND to** (NoLiMa-family)? "Attention sees what embeddings
   can't" is a *capability* claim no retriever can match, and QRHead is English-query-matchable only.

**The one sentence:** QRHead showed the mechanism works against *weak* baselines on query-matchable tasks;
BASED wins only if the head-selector (a) still beats a *thinking* reader on full + IRCoT + a reranker, and/or
(b) finds *non-lexical* evidence embedding retrieval cannot represent — and the gate tests exactly those.

---

## §1 — QRHead, verified from source (arXiv:2506.09944, Zhang/Yin/Yen/Chen/Ye, Princeton)

- **Mechanism:** identify "query-focused retrieval heads" by aggregating each head's attention mass from the
  query tokens, using **70 examples** (LongMemEval single-session) → a **FIXED set of 16 heads** (models <10B;
  32 for 70B; ~1–2% of heads). **Forward-pass only, no gradient training.** `QRRetriever` scores each passage
  by accumulated QRscore across those heads → keep top-k. (This is BASED's F22/F41, few-shot-calibrated.)
- **Bases:** Llama-3.2-3B, **Llama-3.1-8B**, Llama-3.1-70B, **Qwen2.5-7B-Instruct** (our base — QRHead tested it).
- **Benchmarks/lengths:** LongMemEval (~115K), CLIPPER (~90K); BEIR (reranking).
- **Results (Llama-3.1-8B, end-to-end acc):** LongMemEval — full 46.5 / BM25 50.9 / Contriever 55.4 /
  **QRRetriever 60.2**; CLIPPER — full 31.3 / BM25 37.9 / Contriever 31.1 / **QRRetriever 41.9**.
- **Baselines they DID compare:** vanilla full-context, BM25, Contriever/dense, RankGPT (fails, "near-zero recall
  with small models"). **Baselines they did NOT: cross-encoder reranker, thinking/reasoning reader on full,
  chain-of-thought/self-ask/decomposition, IRCoT / iterative RAG.**
- **Stated limitations:** "we do not explore techniques that involve updating model parameters" (training-free
  is their deliberate scope → a trained/adaptive selector is *their explicit future work*); "we lack a complete
  understanding of the internal mechanism"; unclear generalization beyond re-ranking/multi-hop; **English-only.**
- **No non-lexical/associative/latent (NoLiMa-style) setting tested.**

**The load-bearing reframe:** QRHead's "+10% over full" is over *vanilla* full (46.5). But BM25 (50.9) and
Contriever (55.4) **already beat vanilla full** on LongMemEval, so QR's margin over its *best-tested* baseline
is **+4.8**, and over a *stronger* untested baseline (reranker / thinking-full / IRCoT) it is **unknown and
possibly ≤0**. That thin, untested margin is precisely BASED's opening — and its risk.

---

## §2 — BASED's contribution (the three axes, ranked)

- **Axis-2 (HEADLINE, most novel): "attention sees what embeddings can't."** The head-selector captures
  *non-lexical / associative* relevance that BM25 + dense + cross-encoder are structurally blind to (they score
  a fixed (q,p) embedding/lexical similarity; attention conditions on the full query×context interaction). If
  the selector recalls NoLiMa-style latent needles that all three embedding retrievers miss — where even a
  thinking reader on full fails (o1 → 31% @32K) but the reader answers a *short* clean needle ~99% — that is a
  capability no retriever has and a clean "why use this." Novel vs QRHead (English-query-matchable only) and vs
  the closed MuSiQue-2hop (there the failure was non-*matchable* bridges = recall wall; here it's non-*lexical*
  but single-hop-findable-by-attention).
- **Axis-1 (NECESSARY, hard-rule): survive the strong panel.** Show the head-selector beats a cross-encoder
  reranker + a THINKING reader on full + self-ask + IRCoT at ~90–115K — the DEC1 bar QRHead never faced. Alone
  this is an "evaluation-rigor / we-ran-the-baseline-they-skipped" result; combined with Axis-2 it's the win.
- **Axis-3 (OPTIONAL, incremental): label-free or query-adaptive head selection.** QRHead uses a 70-example
  fixed head set; a label-free head identification (no task examples) or per-query-adaptive selection is
  *their explicit future work*. Incremental; pursue only if Axes 1–2 clear and it adds a distinct claim.

---

## §3 — The two-axis pivot gate (zero-train, local, pre-registered)

**Base:** Qwen2.5-7B-Instruct (working base; QRHead-tested → we build on their setup, differentiate via the
panel + non-lexical). Metric discipline = the G0 protocol (concise + `unanswerable`, refusal-first, token-F1
secondary, human audit). Reuse `eval_o13_arms` qattn + re-derive 16 QRHead-style heads at Qwen2.5-7B (70-example
LongMemEval calibration, per QRHead) — a fixed head set, forward-pass only.

**Axis-1 arm — hard-rule panel, on LongMemEval + CLIPPER @ ~90–115K (n≈100–150):**
arms = {full-context, **thinking-full + self-ask** (the MuSiQue-killer), BM25, dense/Contriever, **cross-encoder
reranker**, **IRCoT**, **head-selector top-k**}. **GO iff head-selector > ALL** — in particular > thinking-full+
self-ask AND ≥ reranker AND ≥ IRCoT (paired CI-clean). **NO-GO if thinking-full+self-ask or the reranker closes
the head-selector's edge** (the MuSiQue-2hop failure mode; QRHead's ~+5 margin was over weaker baselines).

**Axis-2 arm — non-lexical relevance, on NoLiMa @32K (n≈150) [+ ImpliRet as a real second family if available]:**
arms = {BM25, dense, cross-encoder reranker, **head-selector**, oracle-needle, thinking-full}. Measure
needle-RECALL (does the selector find the non-lexical needle?) and end-to-end. **GO iff head-selector recall −
max(BM25, dense, reranker) ≥ +0.15 (CI-clean)** — i.e. attention finds what embeddings miss — AND oracle-needle
reads out ≥ ~0.5 (method-fixable, not a reader wall) AND thinking-full fails (confirmed ~31%).

**Verdict tree:** strong methods paper iff **both axes GO**; a weaker "rigorous-eval extends QRHead" paper iff
only Axis-1; **boundary paper** if neither (Axis-2 fail = attention is also blind to non-lexical needles →
selection truly closed).

**Compute:** LongMemEval/CLIPPER @90–115K on Qwen2.5-7B fits 96GB (full-context KV ~15–30GB); ~115K forwards are
slow → n≈100–150, ~1–1.5 GPU-days for Axis-1. NoLiMa @32K cheaper (~0.5 GPU-day). Net-new: LongMemEval, CLIPPER,
NoLiMa loaders (+ QRHead-head re-derivation at 7B; we have NIAH-derived heads but should use QRHead's
LongMemEval-calibrated 16-head recipe for a clean comparison).

---

## §4 — Honest caveats
- **Axis-1 alone is thin** (QRHead is prior art; "we added the missing baseline" is not a strong paper). The
  contribution needs **Axis-2** (the non-lexical capability) to be a real methods paper. Bias the build toward
  Axis-2 as the headline, Axis-1 as the hard-rule floor.
- **The MuSiQue risk is live:** QRHead's real margin over strong baselines is untested and only ~+5 over its
  best-tested one. Fully plausible a reranker or thinking-full erases it → NO-GO → boundary paper. The gate is
  built to find that cheaply.
- **Axis-2's own risk:** the family-pivot workflow's extreme-length source argued NoLiMa "defeats buildable
  retrievers = recall wall" — i.e. maybe the attention selector ALSO can't find the non-lexical needle. The
  counter-hope: per-short-chunk the reader is ~99%, and attention is query×context (not a fixed embedding), so
  it *may* see associative relevance. Genuinely unmeasured — the Axis-2 arm decides it. If attention is also
  blind → Axis-2 fails → boundary paper (a clean negative: "non-lexical relevance is invisible to attention-head
  selection too").
- QRHead tested Qwen2.5-7B — verify their Qwen numbers (HTML showed the Llama-3.1-8B table) so our Axis-1
  head-selector baseline reproduces theirs before we claim to extend it.

## Provenance
QRHead arXiv:2506.09944 (read from source, §1 numbers are QRHead's Llama-3.1-8B Table 1). `[OURS]`: F22/F41
retrieval-head live positive; the closed MuSiQue-2hop thesis (G0/G0.5/FILM); the G0 metric protocol. NoLiMa
arXiv:2502.05167 (o1→31% @32K, base ~99%); ImpliRet arXiv:2506.14407 ("NoLiMa for retrievers", real 2nd family).
Next-free spine ids F1/O2/DEC3.
