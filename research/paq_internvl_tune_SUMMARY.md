# InternVL3.5-8B PAQ-KV tuning — auto-generated SUMMARY

_Generated 2026-07-24T12:18:03 by paq_internvl_tune_report.py (deterministic; no LLM). Pre-registration: `research/design_notes/paq_internvl_tune_prereg_2026-07-24.md` (frozen). DEV-only; sealed set untouched._

**Integrity:** all numbers are DEV estimates on the pre-registered TUNE/HELDOUT split of the DEV pin; NOT a sealed/mandate claim (a sealed confirmation is the human's untouched one-touch). C* is the winner of the staged procedure, not the grid's global best; a null does not prove all configs fail.

## Q1 — Budget-accuracy frontier (all 80 DEV docs, default scorer v0/mean/off; descriptive)

| R | n(q) | method | comparator | full | Δ(method−comp) / LB95 | Δ(method−full) / LB95 |
|---|---|---|---|---|---|---|
| 0.05 | 444 | 0.1876 | 0.2542 | 0.2637 | -0.0666 / -0.1063 | -0.0760 / -0.1144 |
| 0.1 | 444 | 0.2367 | 0.2762 | 0.2637 | -0.0396 / -0.0827 | -0.0270 / -0.0567 |
| 0.2 | 444 | 0.2664 | 0.2767 | 0.2637 | -0.0104 / -0.0482 | 0.0027 / -0.0177 |
| 0.3 | 444 | 0.2684 | 0.2691 | 0.2637 | -0.0007 / -0.0364 | 0.0048 / -0.0103 |

_Reading: as budget R grows, method (reader-own PAQ-KV) accuracy vs its matched ColQwen2-page comparator and vs full context. A characterization (whole curve), not a selected point._

## Q2/Q3 — tuned config C* on the HELDOUT split

- **Selected config C\*** = `{'scorer': 'max_heads', 'agg': 'mean', 'keep': 'off', 'R': 0.1}` at **R\* = 0.1**.
- **Q2 (does the read-out/agg/boundary help BEYOND budget?)** paired `C*−default(same R*)`: Δ 0.0159, LB95 -0.0140, UB95 0.0459  → **NO gain beyond budget from these knobs**.
- **Q3 (gap to comparator, noninferiority δ=0.03)** `C*−comparator`: Δ -0.0064, LB95 -0.0548, UB95 0.0413  → **NOT_NONINFERIOR**.
- `C*−full`: Δ -0.0308, LB95 -0.0662, UB95 0.0037.
- recovery@full==1: 0.7447 (35/47).
- realized-budget match (method/comparator attended-vis ratio): 1.202 (method 2126 vs comparator 1768 tokens).
- conservative-scored fraction (OOM/failed, scored method=0): {'cstar_minus_default': 0.0, 'cstar_minus_comparator': 0.0, 'cstar_minus_full': 0.0}.

**Power caveat (pre-registered):** HELDOUT n≈40 docs → doc-cluster CI half-width ~0.06; a config that merely MATCHES the comparator (Δ≈0) will not register as superiority (LB95>0). Interpret Q3 via the noninferiority margin, and weight the powered PAIRED Q2 contrast + the Q1 frontier over the absolute superiority test.

## Honest framing ceiling (from the frozen pre-reg §5)
Conclusions apply ONLY to this grid, budget range, staged procedure, and DEV holdout. NOT a sealed claim; NOT 'intrinsic to InternVL'; NOT 'gap closable in general'; NOT 'best config'. Cross-reader comparison to Qwen3-VL stays capacity-confounded and secondary.
