# PAQ pre-gate CROSS-FAMILY review (2026-07-14) — codex (code) + Sol (methodology)

*Doctrine anti-strawman gate before the GPU-day kill-gate. Both lanes = REVISE-before-freeze: the gate as written
can BOTH false-kill (exact isn't a real ceiling; a failed superiority test ≠ class death) AND false-pass (gating
vs snapkv_stale alone while kvzip beats exact). The n=17 smoke's kvzip-beats-exact hint is the live warning.
Orchestrator folded these into a consolidated fix-list routed to Lane A (see CROSS_LANE_LOG). Raw outputs below.*

## Convergent MUST-fixes (both reviewers)
1. **PRIMARY gate = best-of-faithful-stale-family**, `min_f LB95(attn_max − f) > 0` over EVERY stale arm INCLUDING
   kvzip — not snapkv_stale alone. (codex "single most important fix"; Sol §2 with the 60/48/64 counterexample.)
2. **`exact` is not a class ceiling → rename `attn_max`; failure = NO-GO for v1, not class death.** Class futility
   needs `UB95(oracle_b − best_stale) ≤ +2pp`. (Sol §1.)
3. **Estimand:** the harness is PAGE-ROUTING (coarse-score → select pages → full-res reread), not token-KV decode
   from a retained cache. Narrow the v1 claim to page-routing OR build masked token-decode. (Sol §5.) →
   **Orchestrator call: v1 = page-routing, disclosed; token-matched masked-KV-decode = v2.**
4. **Bootstrap BY DOCUMENT (cluster), not query** (queries share a doc+subset = pseudoreplication); **≥30 docs/cell**
   (pin has 21/22). (Sol §6, §3.)
5. **Faithfulness:** KVzip = recv_max proxy (not reconstruction) → keep but put IN the gate family; FastV context-only
   proxy (disclose); strongest stale-SnapKV should aggregate the first M queries, not q0 alone; freeze query order.
   (codex #2/#4/#7; Sol §6.)
6. **Hygiene:** paired complete-cases by row (OOM misalignment), enforce both cells + n floors, restore the
   SnapKV-fresh usefulness safeguard `LB95(attn_best − snapkv_fresh) > −2pp`, define LB95 one-sided, strata =
   document-level + EXPLORATORY. (Sol §6.)

## RAW — codex (gpt-5.3-codex-high), code faithfulness
```
[per-baseline verdicts]
1 H2O            FAITHFUL              recv_sum = attention received per KV pos accumulated over prefill = H2O core.
2 KVzip          NEEDS-FIX             recv_max is a proxy, not the reconstruction pass; real KVzip likely stronger.
3 FastV          WEAK-STRAWMAN-RISK    layer-2 last-row head-mean from CONTEXT-ONLY prefill strips FastV deployment.
4 SnapKV-stale   WEAK-STRAWMAN-RISK    maxpool on already-averaged qtok; stale hardcoded to q0 only. Aggregate first M = harder.
5 LOOK-M         FAITHFUL              degenerates to H2O on image pages (disclosed); not an independent competitor.
6 matched budget FAITHFUL              all arms via same Q.select_budget; vision uses page-budget proxy ptoks=[1]*n.
7 other          NEEDS-FIX             FastV/LOOK-M computed query-never-provided -> may underpower family; proxy KVzip+SnapKV compound weak-family bias.
SINGLE MOST IMPORTANT FIX: upgrade the kill-gate opponent — gate against the STRONGEST faithful stale SnapKV (not q0), then faithful KVzip.
```

## RAW — Sol (gpt-5.6-sol-xhigh), methodology
Verdict: needs changes before freezing — can both false-kill and false-pass.
- §1 `exact` = post-softmax attention averaged over heads/tokens/layers, max-agg — not exact top-b KV, not the best
  selector. Rename `attn_max`. Read vs matched-budget oracle: oracle>stale&exact ⇒ selector-limited (PAQ-v2 headroom);
  exact within margin of oracle & both tie stale ⇒ no reversibility benefit; oracle fails but full succeeds ⇒
  annotation/budget/reader mismatch. A failed superiority test is NO-GO, not death; death needs UB95 below a
  predeclared effect. Current oracle isn't a matched-budget ceiling (reads all gold pages, fresh render).
- §2 SnapKV-stale alone isn't honest; use `min_f LB95(exact − f) > 0` over every faithful stale arm incl KVzip.
  Counterexample exact=60/snapkv_stale=48/kvzip=64 passes while the family claim is false; the n=1 smoke is this warning.
- §3 Jaccard saturation (~0.97) helps the qualitative premise but kills the gradient; gold_dispersion conflates
  query count/doc length/evidence. Prefer "commitment pressure" = distinct gold pages / 5%-budget capacity, or the
  fraction of later-query gold outside q1's gold. Strata are document-level; current terciles overweight multi-q docs.
  At ~100 queries each tercile ≈ 5-10 docs ⇒ exploratory, not a powered gate.
- §4 If KVzip's win generalizes + faithful: either stable query-agnostic importance suffices (undermines reversibility)
  or coarse attention is a weak selector — gate can't distinguish; KVzip missing from gate-only.
- §5 coarse-score/full-res-read is an ESTIMAND change: scores ~3500 low-res tokens, budgets equal page counts,
  rerenders full-res ⇒ page-routing + reread, not sparse decode from retained full-res KV. Use same retained
  full-res KV for scoring + masked decode at token-matched budgets, OR narrow the gate to a page-routing proxy.
- §6 bootstrap by document; enforce both cells + n floors; paired complete-cases by row; freeze query order;
  validate ports; define LB95 one-sided; restore SnapKV-fresh safeguard.
- Recommended frozen wording: "At b=5% ... both cells, ≥100 queries & ≥30 docs/cell, GO for PAQ-v1 iff a
  cell-stratified document-cluster bootstrap gives min_{f∈F} LB95(attn_max − f) > 0 over every faithful one-subset
  baseline incl SnapKV-stale and KVzip, and LB95(attn_max − SnapKV-fresh) > −2pp. Failure = NO-GO for PAQ-v1, not
  class death. Declare regime futility only when UB95(oracle_b − best stale) ≤ +2pp; else inconclusive. Strata =
  document-level exploratory mechanism analyses."
