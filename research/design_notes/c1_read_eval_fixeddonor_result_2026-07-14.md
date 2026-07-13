# C1 read-eval — the AUTHORITATIVE n=40 fixed-donor result (2026-07-14)

*Written by the second overnight orchestrator. NOTE: two autonomous Claude sessions ran the same handoff
concurrently tonight. The other ("primary") session correctly pivoted to MM-NIAH-Count and is running that
screen. This note records the C1-longdocurl read-eval at its cleanest — n=40 (all items, no OOM skips) with a
CORRECTED (non-vacuous) query-content control. It supersedes the committed `ba13c83` verdict (which was only
the n=4 SMOKE) and REFINES the primary's negative with a valid query-driven control.*

## The donor-question bug (fixed before this run)
The pin = 20 unique longdocurl docs × 2 length buckets (items 0-19 = 64K, 20-39 = the SAME 20 docs @128K).
`donor_question` used offset `len//2 = 20` → each item's "different-question" donor was its OWN length-twin →
an IDENTICAL question → `c1_qattn_diffq` selected the same pages as `c1_qattn` BY CONSTRUCTION. That made the
earlier "c1==diffq / query-control-fails" reading a HARNESS ARTIFACT. Fix: pick the first item with a different
`orig_id` (+ runtime assert donor≠real). Re-froze the bar (v2), re-ran clean.

## Result (n=40, Qwen3-VL-8B, matched budget b=|gold|, longdocurl 64K+128K)
| arm | acc | note |
|---|---|---|
| oracle | 0.684 | ceiling (gold pages) |
| **full** | **0.657** | read ALL pages — the panel winner |
| c1_qattn | 0.364 | query-conditioned qattn top-b |
| c1_qattn_diffq | 0.060 | qattn scored with a DIFFERENT doc's question (control) |
| clip | 0.114 | CLIP text-image retrieval |
| random | 0.048 | ≥5 seeds |
| trunc_det | 0.046 | first-b pages |

Per bucket: 64K c1=0.398 diffq=0.015 full=0.687 oracle=0.684 (qattn recall 0.65);
128K c1=0.331 diffq=0.104 full=0.628 oracle=0.684 (qattn recall 0.50).

## Verdict: SATURATED (decisive negative) — but with a GENUINE query-driven positive underneath
1. **c1_qattn LOSES to full-context.** delta −0.293, paired-bootstrap LB95 **−0.433** → WIN=False. The primary
   endpoint (`c1 − max(full, trunc, random, clip)`) is negative because of `full`.
2. **The selector IS genuinely query-content-driven.** c1_qattn 0.364 vs diffq 0.060, delta **+0.305, LB95
   +0.157** → a different document's question destroys the accuracy. This is NOT the F35 shape (query-invariant);
   it is the O13 shape (real query conditioning). The vacuous-donor artifact had masked this.
3. **c1_qattn beats every weak baseline** (clip/random/trunc: +0.25/+0.32/+0.32) — the selector works; it is
   just out-classed by reading everything.
4. **The wall is longdocurl itself, not C1.** oracle 0.684 is only **+0.027** over full (LB95 excludes a
   meaningful gap; the primary's dilution-crux on the 14 largest items found oracle 0.56 ≤ full 0.60). Full
   context on longdocurl is NOT position-diluted at 64-128K on Qwen3-VL-8B → there is NO selection headroom for
   ANY method (even the perfect oracle barely clears full). The KG1 "ORACLE_CLEARS" was oracle-vs-WEAK-CLIP,
   never oracle-vs-full.

## Consequences
- **ColPali is moot for the verdict** (c1 already loses to full; a stronger retriever only strengthens the
  panel). ColQwen2-v1.0 was downloaded + validated (gold ranked #1 on a real page, spread 7.56) but NOT run —
  it cannot change a c1<full negative. A benign tf-5.x `custom_text_proj` LoRA key-map warning was diagnosed
  (retriever still functional).
- **The pivot is correct.** longdocurl is a dead selection regime. The intersection regime (full-context lossy
  AND retrieval non-saturating) is MM-NIAH-Count — the primary session is screening it now
  (`scripts/niah_screen.py`; smoke shows full=0.0/oracle=1.0 at 64-128K = lossy, ret=0.0 = retrieval can't
  saturate). This C1 result is the clean boundary evidence that MOTIVATES that pivot.

## Artifacts
`research/c1_read_eval_results.jsonl` (n=40, fixed donor), `research/c1_read_eval_verdict.json`,
`research/c1_read_eval_frozen_meta.json` (v2), harness `scripts/c1_read_eval.py` (donor fix + assert).
