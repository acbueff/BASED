# PAQ — FINAL AAAI-readiness cross-family review (2026-07-15): NEEDS-CHANGES-THEN-READY

*Both reviewers (codex gpt-5.3 code/stats + Sol gpt-5.6 methodology) on the CONFIRMED result. Convergent verdict:
believable Qwen3-VL page-routing result, but weak-reject/reject as-written. THE #1 threat (both): no real
query-conditioned RETRIEVAL baseline → "PAQ may simply be ordinary query-conditioned retrieval." Decisive experiment.*

## MUST-HAVE experiments (synthesized; sequencing = retrieval FIRST as the gate)
1. **DECISIVE — deployable retrieval baseline.** Pages are image-only (no OCR) → use **ColPali/ColQwen2 (SOTA
   doc-page retriever, downloaded) + CLIP** (kg1_screen has it), retrieval-FRESH (re-rank per query) + retrieval-
   STALE (commit once), same reader + page budgets, both cells, all budgets. Report doc-cluster LB95(PAQ−retrieval)
   + recall + latency. If PAQ doesn't clearly beat it → REFRAME as a multi-query regime study, not a superior router.
2. **Independent-extension analysis (CPU, hours):** the 80-doc pin CONTAINS the 30 screen docs → NOT independent.
   Re-run isolation stats on the **50 new docs/cell**; include the 4 timeout-missing queries worst-case; align
   estimands (pooled = query-micro-avg vs bootstrap = equal-cell-weight — label consistently).
3. **Formal mechanism test (CPU, hours):** clustered CI for the continuous pressure×PAQ interaction (or high−low
   diff), preferably on PAQ−paq_stale; + recall-difference & matched-recall for "reading quality not coverage."
   Mechanism claim currently FAILS (longdocurl low-pressure +0.036 not a reversal; mmlongdoc broad not gradient;
   sig-high + nonsig-low ≠ sig interaction) → DEMOTE unless the formal test passes.
4. **Static-control robustness (GPU, med):** M∈{1,3,all}, query-order permutations, all-query hindsight aggregate,
   warm-up eval (q>M); + exact gold max-coverage static (NOT called a ceiling). Show PAQ still beats them.
5. **Efficiency accounting (GPU, hours-1d):** coarse prefill / per-query scoring / reread / generation latency,
   throughput, peak VRAM, pixels-tokens, vs full-context AND retrieval. Required for the efficiency motivation.
6. **2nd VLM** — Sol's escape: SCOPE to Qwen3-VL-8B **case study** → 2nd VLM becomes NICE-TO-HAVE (avoids 3-7 GPU-days).

## CLAIM / wording fixes (fold into finalized paper before Fable composes)
- `best_static` → **`gold_frequency_static`**; drop "best possible / ceiling / beyond any fixed subset / structural
  isolation." It's a strong gold-informed static, NOT accuracy-optimal.
- **LB95 relabel:** the 2.5th pct = lower end of a TWO-sided 95% CI (or one-sided 97.5%), NOT "one-sided 95%."
  Relabel; do NOT change the frozen gate post hoc.
- **Mechanism:** DEMOTE (no clean gradient / no sig interaction) unless the formal test passes.
- **Drop "retrieval subsumed by best_static"** entirely. Keep family DEMOTED (proxies). SnapKV-fresh NOT an
  "upper bound"; full-context NOT a "ceiling"; do not claim beating canonical eviction (page-level proxies).
- "Reading quality not coverage" = HYPOTHESIS pending the recall-mediation analysis.
- Answerable subset stays SECONDARY (conditions on model outcome). Report the 4 missing queries.
- Scope explicitly = **Qwen3-VL-8B page-routing case study** unless the 2nd VLM lands.

## NICE-TO-HAVE (defer / appendix): aggregation+layer+head+question-row ablations; token-KV decode bridge (weeks);
## faithful KVzip reconstruction + canonical SnapKV-fresh (only if claiming superiority to them). DROP counting
## (single-query → paq_stale==paq → cannot test reversibility).

## RAW verdicts
### codex (gpt-5.3-codex-high)
Needs-changes-then-ready; submission-caliber IF claims tightened + 2 gaps closed (deployable-baseline + efficiency).
Must-have: retrieval row (High, 0.5-2d) [biggest threat + cheapest de-risk = BM25/SigLIP page rank @budget];
efficiency table (S-M); missingness robustness / close 907 (S); stale-policy robustness M∈{1,3,all}+perms+alt-agg
(M). Nice: stronger SnapKV port, 2nd VLM, faithful KVzip, counting (appendix). Over-claims: best_static wording,
mechanism-both-cells, retrieval-subsumed, beats-family. Add two-sided CIs + attrition sensitivity.
### Sol (gpt-5.6-sol-xhigh)
Needs-changes-then-ready; expect weak-reject/reject as-written. best_static NOT a ceiling → rename
gold_frequency_static. paq_stale = narrower claim (first-3 arbitrary/order-sensitive/not cleanly deployable).
Mechanism claim FAILS (no sig interaction). "reading quality" = hypothesis. Stats: 160 docs is the replication
scale; 2.5th pct = two-sided-95% lower bound (relabel); 80-doc pin ⊇ 30 screen → analyze 50 NEW docs/cell; report
4 missing + worst-case; align micro-avg vs equal-cell estimands; answerable secondary. Must-have: retrieval
(BM25-OCR min + dense; 1-3 GPU-d), static-control robustness (2-4 GPU-d), independent-extension (hours),
efficiency (hours-1d), 2nd VLM or frame as Qwen3-VL case study, formal mechanism test (hours). Highest de-risk:
**BM25/retrieval page rank @b=5% on all 903 q, PAQ−retrieval doc-cluster CI + recall + latency.**
