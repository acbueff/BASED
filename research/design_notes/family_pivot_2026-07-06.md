# BASED family pivot — the winning cell is feasible-but-degraded ~100–128K multi-hop, building on/beating QRHead

*Engineer/researcher synthesis, 2026-07-06 (Opus 4.8), autonomy grant. Inputs: two Fable web-verification
sub-agents (extreme-length/NoLiMa; aggregation/synthesis) + a Claude-side workflow (5 family sources → 3
rankings → adversarial gate; 8/9 agents, 1 schema-error). All numbers `[EXT — verify]` unless marked `[OURS]`.
STAGED — not ingested. Human chose "pivot family, chase a methods win" after the MuSiQue-2hop selection +
reader-training thesis closed.*

---

## Bottom line

**The pivot has a genuinely strong survivor: the FEASIBLE-BUT-DEGRADED ~100–128K multi-hop / dispersed-evidence
cell, where a training-free query-focused attention-head selector (BASED's own F22/F41 mechanism) already
BEATS full-context + BM25 + dense on real benchmarks — published as QRHead.** It clears filters #1/#4/#5
cleanly and has an existence proof for #3. **The entire bet rides on the one filter that killed MuSiQue-2hop —
#2: does a THINKING reader + self-ask on full-context eat the selector's gap?** QRHead never tested that, and
there are loud warnings it might. So the next step is a cheap, local, zero-train gate whose KEY arm is exactly
that thinking-full baseline — runnable in ~1 GPU-day on hardware we already have set up (the 7B retrieval heads
are already derived).

**The one sentence:** unlike MuSiQue-2hop @16K (where the bridge was non-query-matchable → recall wall, and
self-ask on full ate the gap), the ~115K multi-hop cell has *query-matchable-but-diluted* evidence a head
selector demonstrably finds (QRHead +13.7 over full), and full-context degrades far more at 115K than at 16K —
so the selector's win may survive a thinking reader where it didn't at 16K; the gate tests exactly that first.

---

## §1 — Family adjudication against the 5-part filter (both sweeps, primary-sourced)

| family | verdict | why |
|---|---|---|
| **~100–128K multi-hop / dispersed (feasible cell)** | **SURVIVOR (top pick)** | #1 ✓ (oracle≫retrieval; QRHead LongMemEval 60.2 vs BM25 50.9 / Contriever 55.4); #3 EXISTENCE-PROOF ✓ (QRHead beats full 46.5 +13.7 AND BM25/dense on Llama-3.1-8B @90–115K); #4 ✓ (reader reads out given evidence); #5 ✓ (real benchmarks LongMemEval/Clipper, feasible @115K on 96GB, cheap gate); **#2 UNRESOLVED** — the decisive risk |
| NoLiMa non-lexical needles | SECONDARY (higher-variance) | #2 ✓ strongly (o1→31% @32K, CoT doesn't rescue), #4 ✓ (base ~99% → method-fixable), but the two sweeps DIVERGE on #1/#3: retrieval-recall on NoLiMa is *unmeasured* (Fable sub-agent) vs "latent needle defeats buildable retrievers = recall wall" (workflow). A windowed LLM-scan (base ~99% per short chunk) is the hopeful-but-unproven angle |
| Aggregation / coverage / counting | DEAD | #3 FAILS: no coverage method beats the panel (QAMPARI RVR MRecall@100 31.6, oracle-verifier ceiling only 33.8 = recall wall; TRQA "no clear victor", agents *lose* to closed-book); and the hard cells fail #4 (reader wall — TRQA attributes 90–96% of oracle errors to REASONING; RULER-CWE-hard <1%). Filters #2 and #4 are anti-correlated here |
| Global synthesis / NoCha | DEAD | reader-SYNTHESIS wall (global pairs 41.6% vs sentence 59.8%; selection can't manufacture synthesis) → fails #3/#4; retrieval < full (BM25+GPT-4o 49.7 < full 55.8) so no oracle≫retrieval story |
| OOLONG per-entry aggregation | DEAD (crowded) | #2 ✓ (GPT-5/Claude/Gemini <50% @128K) BUT already WON by 2026 agentic scaffolds (RAH 81–90% vs full 59%) with NO retrieval baseline (retrieval-inapplicable) → not our lane, crowded |
| Cross-doc contradiction @50K+ | DEAD | #5 FAILS: **no public benchmark at 50K+ exists** (ContraDoc single-doc; WikiContradict passage-pair; LegalWiz small-synthetic). Constructing one = the "constructed-benchmark isn't a win" trap |
| SummHay coverage-summarization | WEAK | #1 ✓ (oracle 44.6 > realistic 36.0, unclosed since 2024) but modest ~8pt and CITATION-driven; competes with mature summarization/RAG lit |

---

## §2 — The top pick, in full

**Mechanism.** At feasible-but-degraded length (~100–128K, where full-context still *runs* on a working base
but degrades badly — "context rot" steepest at 100–500K), use a **training-free query-focused attention-head
selector** (BASED's F22/F41 retrieval heads = the QRHead mechanism) to pull the query-relevant-but-diluted
evidence into a compact window the reader answers well.

**Win story.** Beats full-context (evidence is lost-in-the-middle at 115K) AND BM25/dense (single-pass
under-recalls dispersed multi-hop evidence) — the QRHead existence proof `[EXT: arXiv:2506.09944]`:
LongMemEval 60.2 vs full 46.5 (+13.7) / BM25 50.9 / Contriever 55.4; Clipper 41.9 vs full 31.3 (+10.6) [source-verified; an earlier draft mis-cited 44.4] / BM25 37.9 / Contriever 31.1; heads
found @32K transfer to 128K. **This is BASED's own measured live positive (F22/F41) `[OURS]`, now with a
published real-long-context existence proof — and it refutes the MuSiQue recall wall for query-matchable-but-
diluted tasks** (MuSiQue's bridge was non-query-matchable; here the evidence IS query-matchable, just diluted).

**Why this is NOT re-opening the closed MuSiQue door:** (a) MuSiQue @16K — full-context is a strong baseline
(fits, thinking reads it, self-ask closed the gap), and the bridge was non-query-matchable (recall wall). (b)
Here @115K — full-context degrades far more (context rot), and the evidence is query-matchable-but-diluted (a
head selector finds it, QRHead proves). Different failure mode (dilution, not non-matchability), different
length regime (full is weak at 115K), and a positive existence proof.

**The decisive risk (filter #2, the MuSiQue killer, UNRESOLVED):** does a THINKING reader + self-ask
decomposition on full-context eat the selector's gap? QRHead never ran that arm. Warnings it might: LongBench-v2
o1-preview CoT 57.7 BEATS humans 53.7 `[EXT:2412.15204]`; LaRA — on strong models full-context beats RAG +9pt
multi-hop / +15pt comparison @32–128K `[EXT:2502.09977]`. Hope it survives: context rot is steepest at
100–500K, so at 115K full may degrade enough that the selector wins even vs a thinking reader (it didn't at
16K). **This is exactly what the gate measures first.**

**Novelty vs QRHead (prior art — must EXTEND/BEAT, not reproduce):** the clean lane is that **QRHead never faced
a thinking-full / self-ask baseline or IRCoT** — if BASED shows the head selector beats a *thinking reader on
full* (and IRCoT) at 115K, that is the exact contribution QRHead is silent on, and the exact bar the hard rule
demands. Secondary novelty axes: a better/query-adaptive head selector; the non-lexical/NoLiMa sub-cell where
even QRHead-style selection is untested; a cost/latency framing.

**Why use this:** *find the query-relevant evidence a 100K+ context buries and single-pass retrieval
under-recalls, with a training-free pass over the model's own attention — beating both a (degraded)
full-context read and a retrieval pipeline on real long multi-hop QA.*

---

## §3 — The cheapest decisive gate (zero-train, local, ~1 GPU-day) — run FIRST

On **LongMemEval + Clipper @ ~115K** with **Qwen2.5-7B** (working base, full-context feasible on 96GB; **we
already have `retrieval_heads_qwen25_7b.json`**), 5 zero-train arms, same items:
1. oracle-answer-only (ceiling / filter-4 read-out)
2. full-context (vanilla)
3. **full-context + self-ask/decomposition** = the THINKING-full proxy (the MuSiQue-killer arm)
4. BM25 / dense / cross-encoder-reranker top-k → read
5. **QRHead-style attention-head selector top-k → read** (reuse `eval_o13_arms` qattn + the 7B heads)
Plus, cheaply: an IRCoT arm (reuse the G0 IRCoT), and (optional secondary) a NoLiMa @32K retrieval-recall probe.

**Pre-registered GO/NO-GO:** GO iff (a) `oracle − thinking_full_decomp` stays LARGE (headroom survives a
thinking reader) AND (b) `head_selector > thinking_full_decomp` (not merely > vanilla full) AND (c)
`head_selector ≥ reranker` and `≥ IRCoT`. **NO-GO if self-ask on full closes the selector's ~13pt gap** — the
exact MuSiQue-2hop failure mode → then the boundary paper stands.

**Metric discipline (carry the G0 lesson):** concise + explicit-`unanswerable` prompt, refusal-checked-first,
token-F1 secondary, human audit — these instruct/thinking readers need it or substring-EM is invalid.

---

## §4 — Honest caveats
- **The whole pick rides on filter #2**, unmeasured and the exact thing that killed the last family. The gate
  is designed to kill it cheaply if self-ask-on-full eats the gap. Genuine ~coin-flip risk.
- **QRHead is prior art.** Reproducing it is not a paper; the contribution must be beating it / the thinking-
  full survival result / a better selector. Sharpen novelty before the build (not before the gate).
- **`[EXT]` numbers (QRHead, LaRA, LongBench-v2, NoLiMa) are web-sourced, not independently verified.** But the
  gate RE-MEASURES the selector on our harness, so the decision doesn't rely on QRHead's paper numbers — it
  reproduces them. Verify QRHead's method details before adopting its exact recipe.
- **NoLiMa non-lexical** is a higher-variance secondary (sources diverge on whether retrieval/selection can find
  the needle); fold in as an optional gate arm, not the primary.
- Boundary paper remains the committed fallback if the gate is NO-GO.

## Provenance
Two Fable web-verification sub-agents (extreme-length/NoLiMa: NoLiMa arXiv:2502.05167, BABILong 2406.10149,
Chain-of-Agents 2406.02818, Cartridges 2506.06266; aggregation/synthesis: SummHay 2407.01370, HoloBench
2410.11996, OOLONG 2511.02817, RULER 2404.06654/ONERULER 2503.01996, NoCha 2406.16264, contradiction survey).
Workflow `wf_40d90076-f16` (5 sources / 3 rankings / redteam): extreme-length source surfaced QRHead
(**arXiv:2506.09944, EMNLP 2025**) + LaRA (2502.09977) + QRHead LongMemEval/Clipper numbers; rankings diverged
(practitioner→extreme-length-attn-selector, hardliner→contradiction-detection[fails #5]). `[OURS]`: F22/F41
retrieval-head live positive; the closed MuSiQue-2hop selection thesis (G0/G0.5/FILM). Next-free spine ids
F1/O2/DEC3.
