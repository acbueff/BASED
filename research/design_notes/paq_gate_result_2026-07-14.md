# PAQ v1 kill-gate RESULT (2026-07-14) — PAQ_V1_GO (frozen, doc-clustered, cross-family-pre-reviewed)

*Frozen run: `paq.py` sha256 735eecaa… + pin b194ed84… (chmod 444), commit ca66292. Gate =
`python paq.py --run --cell vision --gate-only`. Verdict `research/paq_verdict.json`; per-arm
`research/paq_results.jsonl`; log `research/paq_gate.log`. NOT yet believed — the result cross-family review +
the full contest + the ≥500 confirmatory are the remaining discipline before any headline number.*

## Verdict: PAQ_V1_GO (floors_ok; both cells; longdocurl 30 docs/164 q, mmlongdoc 30 docs/157 q)
Metric = pooled best-of-family, doc-CLUSTER paired bootstrap, LB95 one-sided 2.5th pct, at b=5%.
**`beat_ALL_family_lb95 = True`** — attn_best beats EVERY stale family arm; `min_lb95_over_family = +0.207`.
Fresh safeguard `LB95(attn_best − snapkv_fresh) = +0.084` (> −0.02; we don't just tie fresh, we beat it).

## Numbers @ b=5% (matched budget = 1.82 pages/query, all arms identical)
| arm | role | acc | gold_recall |
|---|---|---|---|
| **paq** | OURS (deployable, mean-agg) | **0.302** | **0.438** |
| attn_best | gate stat = per-q max(attn_max,paq) | 0.321 | — |
| attn_max | max-agg qattn (weak alone) | 0.215 | 0.291 |
| oracle | gold pages (ceiling) | 0.488 | 1.0 |
| snapkv_fresh | SnapKV re-select (ref) | 0.192 | 0.244 |
| **snapkv_stale** | strongest STALE family arm | **0.060** | 0.086 |
| kvzip | query-agnostic recv_max | 0.047 | 0.038 |
| h2o / fastv / lookm | query-agnostic | 0.028 | 0.010–0.017 |
| random / trunc | controls | 0.033 / 0.016 | 0.053 / 0.007 |

## Why this is NOT a strawman (the anti-recession check)
- **Reversibility isolated within one scorer:** the SAME SnapKV drops fresh 0.244 → stale 0.086 gold-recall
  (2.8×) purely from committing once. The scorer is competent; the commit-once constraint is what loses. The
  headline ("per-query re-selection beats commit-once eviction") rests on THIS contrast, not on the weak
  query-agnostic arms.
- **paq beats the strongest family arm (snapkv_stale) by +0.24** and **beats fresh re-eviction by +0.11**,
  doc-clustered LB95 well above 0 (min +0.207). Not marginal.

## HONEST caveats (carry into the full contest + paper; flag for the result review)
1. **Cheap gate only:** b=5% single budget, NO full-context reference row (skipped by --gate-only), attn_best (not
   paq) as the gate stat. HEADLINE needs the full contest: `--run --cell all` (budgets 2.5/5/10% + full + oracle +
   counting rescope), report **paq** (0.302), not attn_best (0.321 = mildly optimistic per-query max-of-2).
2. **Query-agnostic family (h2o/fastv/lookm/kvzip) is ≤ random gold-recall.** Defensible (query-agnostic
   attention-received picks sinks, cannot localize query-specific gold — the query-blindness deficit) but a
   reviewer will probe. The robust claim does NOT depend on them (rests on SnapKV fresh-vs-stale). Disclose;
   offer the faithful-KVzip-reconstruction upgrade in rebuttal.
3. **37% of queries are oracle-unanswerable** (model fails even reading only the gold pages) → deflated absolute
   numbers (base-model docQA ceiling). Affects all arms equally (paired comparison holds); report answerable-subset
   too, and full-context as the ceiling.
4. **Estimand = PAGE-ROUTING** (v1), not token-KV decode (v2). Disclosed.

## Remaining discipline before a headline
(a) result cross-family review (Sol+codex) of THIS positive; (b) full contest `--run --cell all`; (c) ≥500
confirmatory; (d) then Lane A writes the paper + dataviz. Lane D (PAQ-v2 learned head) is licensed: oracle 0.488
vs paq 0.302 = a measured +0.19 headroom a learned per-query head could close.
