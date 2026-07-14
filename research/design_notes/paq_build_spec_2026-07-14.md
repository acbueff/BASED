# PAQ — "Prefill-once, Ask-many": orchestrator build spec for Lane A (2026-07-14)

*Consolidates Lane C's Fable proposal (`lane_c_fable_2026-07-14.md`) + its red-team of Lane A into an executable
spec, with the F1–F4 fixes folded in. This SUPERSEDES the single-query QSELECT-KV headline; the single-query
family ports Lane A already built become PAQ's baselines + the paper's reference rows (no work wasted). Governed
by `research/MM_LANES/ORCHESTRATION.md` (doctrine: faithful baselines, freeze-before-run, GPU-smoke, paired
bootstrap, cross-family review any positive). Author: orchestrator.*

## Why PAQ (the consolidation)
Lane A's single-query claim ("query-aware qattn > query-agnostic family") is a **known text result** (Quest,
SnapKV) and one review cycle from "SnapKV ported to VLMs"; worse, the family framing is a **strawman landmine**
(FastV & LOOK-M both attend to the question text → reclassified as query-aware → the query-agnostic family
collapses to {H2O, random, trunc}). PAQ fixes BOTH by changing the axis from *query-awareness* to
**REVERSIBILITY**, in the multi-query regime our benchmarks actually have.

## The regime (the novelty)
Our docQA benchmarks are **multi-query**: MMLongBench-Doc ≈ 8.1 questions/doc, LongDocURL ≈ 5.9 q/doc. Deploy
once, ask many. **PAQ:** prefill the doc ONCE, retain the FULL KV (~19 GB @128K on Qwen3-VL-8B — fits the 96 GB
card), then answer each of the doc's k queries by **re-selecting** a query-conditioned top-b KV subset from the
retained cache. The eviction family must **commit to ONE subset before seeing all k queries** — it lacks
reversibility. Text lit already proves the family loses cross-query: KVzip (2505.23416) shows SnapKV/H2O "decay
rapidly" across queries; Quest (2406.10774) 99% vs H2O 0–10% retention at tight budget. **This neutralizes
milestone-12**: the same in-place qattn scorer that *ties* SnapKV single-query becomes a *different method class*
when re-applied per query over a retained cache.

Finding-1 safe (never needs to beat full — full is the ceiling reference row). Finding-2 safe (zero training for
v1). Slot re-verified open (nothing evaluates selection/compression on MMLongBench 64–128K; neighbors HybridKV
2604.05887 / SinkRouter / MadaKV are single-query, short-context, or speed-framed).

## Family — framed by REVERSIBILITY, not query-awareness (the landmine fix)
Pre-register every arm's classification in the frozen bar. Two axes stated explicitly (F3): the family saves
**resident memory** (evict once); PAQ saves **per-query decode bandwidth/compute** (attend to top-b, not full
KV, per query) while retaining the full cache. The contest is at **matched per-query budget b**; PAQ's claim is
"at the same per-query budget, per-query re-selection beats evict-once, because of reversibility." Memory
tradeoff (ShadowKV-style offload is the memory answer) is out of scope for v1 — state it.

- **PAQ (OURS):** per-query re-selection from the retained full KV via the working IN-PLACE qattn scorer
  (question-last, question→context attention, per-chunk max-agg), keep top-b. Re-runs per query; cache retained.
- **Reversibility-LACKING family (BEAT these) — each commits to ONE subset, reused for all k queries:**
  - SnapKV-**stale**: select the subset using the FIRST query's observation window, reuse for all k. (The
    natural prefill-once-evict-once deployment of the strongest evictor.)
  - H2O: query-agnostic accumulated attention mass, evict once.
  - FastV: visual-token pruning by attention rank after layer 2, once.
  - LOOK-M: text-prior KV merge, once.
  - KVzip-port: query-agnostic KV importance (port FAITHFULLY — F2; it is the real opponent), once.
  - random (fixed subset), trunc (first-b, fixed).
- **Reference rows (report, NOT claimed against):** full-context (ceiling), oracle-evidence, and **SnapKV-fresh**
  (re-run SnapKV per query with that query's observation window = the query-aware co-family upper bound; PAQ
  tying SnapKV-fresh is the honest expected outcome — the win is over the *stale* family, not fresh re-eviction).
- **Upper-envelope arm = the kill-gate probe: EXACT per-query (or per-step) top-b** by TRUE attention (one
  matmul, no heuristic/kernel). This is the CLASS's ceiling: if exact top-b can't beat SnapKV-stale, **no PAQ
  scorer can → class is dead** (cheapest decisive kill). Implement the per-query exact top-b first (select once
  per query from true query→KV attention, keep top-b for the whole answer); per-step is a stretch.

## Budgets, cells, metric
- Budgets b ∈ {2.5, 5, 10}% of retained KV tokens (per-instance realized, equalized across arms).
- Cells: **mmlongdoc** (MMLongBench-Doc) + **longdocurl** (LongDocURL), grouped BY DOC so each doc's full
  question set is answered against one prefill. 64K primary (128K if the KV fits comfortably and time allows).
- Metric: `scripts/mmlb_scoring.py` docqa scorer. Paired bootstrap **by query-instance**.

## The kill-gate (FREEZE before any GPU run — orchestrator freezes)
- **PRIMARY:** LB95(exact-top-b − SnapKV-stale) > 0, **pooled at b=5%** across mmlongdoc+longdocurl.
  - PASS → the class is alive → eval the PRACTICAL PAQ scorer (in-place qattn re-selection) vs the full family
    at all budgets; that becomes the headline contest + the ≥500 confirmatory.
  - FAIL → class dead → rescope: NIAH multi-needle **counting** (dispersed evidence punishes eviction hardest)
    OR fold PAQ into A's single-query family contest as an ablation. Post the negative to the bus.
- **Power (F1/endpoint fix):** n ≥ 100 query-instances per cell (pool with strata; MMLongBench-Doc has ≳1000 q —
  plenty). LB95>0 at n≈40 needs ~+10pp; do NOT under-power.
- **PRE-REGISTERED strata (F1):** intra-doc **query diversity** (embedding spread of the k questions AND/OR
  gold-page dispersion) — PAQ's advantage must be LARGEST in high-diversity docs, smallest in low-diversity
  (where milestone-12 recurs). Also stratify by **answer length** (short answers may be KV-insensitive). Report
  stratified; pre-register the directional hypothesis (advantage ↑ with diversity) as the mechanism evidence.

## Discipline gates (orchestrator owns)
1. **Cross-family review (Sol + codex) of the faithful family ports BEFORE freeze** — the anti-strawman gate;
   especially the KVzip port (F2) and the "stale" deployment of each evictor (is it the strongest honest
   one-subset deployment?). H2O under chunked 128K prefill is the faithless-port trap — verify.
2. **Freeze** the bar (git snapshot + `chmod 444` + sha256) with the pre-registered strata + family
   classifications baked in.
3. **GPU-smoke** the full multi-query path on ~3 docs first (prefill-once retention, per-query re-select, exact
   top-b, family-stale, scoring) — the M5 lesson: env/OOM bugs live here (KV retention at 128K, logits_to_keep).
4. Run the kill-gate → cross-family review the result → surface to human (win-to-confirm / rescope fork) →
   ≥500 confirmatory before any headline number.

## Cross-lane
- **D = PAQ v2** (amortized query-conditioned scorer head, frozen reader = Finding-2-immune) ONLY IF exact-top-b
  reveals a **measured ranking gap** between exact-top-b and the practical qattn scorer (i.e. the heuristic
  leaves accuracy on the table that a learned head could recover). Do NOT train a head without a defined gap
  (the F35 prior). D's corpus assembly is DEFERRED until that gap is measured.
- **B = dead** (HeadRouter is already query-conditioned; AudioMarathon has no long-context wall + thin spans).
  PAQ-to-audio is parked (would need a genuinely long, multi-query audio benchmark that does not obviously exist).
- The executed panel + the 6-kill boundary map remain the shared reviewer-defense appendix for the paper.
