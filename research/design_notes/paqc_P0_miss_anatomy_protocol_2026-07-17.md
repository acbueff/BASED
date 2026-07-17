# FROZEN PROTOCOL v2 — P0 miss-anatomy probe (longdocurl recall-vs-conversion + gate C-STRUCT / C-ITER)

**v2 (2026-07-17): folds the Sol off-meter review (bl2dgfgx3, archived research/reviews/paqc_streamD_2026-07-17/
sol_p0_verdict.txt). Supersedes v1.** Frozen BEFORE any GPU run. Diagnostic probe authorized by the human as "one
bounded controlled P0 probe". Sealed pin `research/paqb_fresh_pin.json` UNTOUCHED. Instrument = a STRATIFIED
doc-bootstrap over fractional scores (below) — NOT vanilla `cluster_lb95` fed decoded rows (Sol: that is wrong here).

## Objective
Adjudicate the longdocurl wall and gate two rescue levers in ONE bounded kill-screen:
1. **Recall vs conversion** on the 48 (oracle=1, paqkv=0) misses — is gold content SELECTED (→ conversion wall) or not?
2. **Rescue power** of **C-STRUCT** and **C-ITER**, net of collateral, isolated from budget inflation and decode noise.

## Doc sets (frozen; longdocurl, from `research/paqc_topup_results.jsonl`, scores are FRACTIONAL, binarize only where noted)
- **MISS docs (27, census)** — hold the 48 misses (round(oracle)=1 & round(paqkv@5%)=0), 217 queries total:
  4173940, 4063909, 4081036, 4190947, 4061601, 4160263, 4114758, 4151215, 4138347, 4027862, 4197991, 4055352,
  4057714, 4143372, 4146508, 4034235, 4188879, 4022936, 4077046, 4170122, 4040209, 4039789, 4093172, 4156327,
  4016274, 4140425, 4066338.
- **CONTROL docs (15, kill-screen)** — FROZEN IDs via the reproducible rule `random.Random(0).sample(sorted(no_miss_doc_names), 15)`:
  4090028, 4181043, 4091930, 4023221, 4060991, 4111897, 4106696, 4091457, 4064830, 4098399, 4086173, 4145761,
  4055861, 4179257, 4033721. (4106696 and 4145761 hold zero currently-correct queries → no GPU work but stay in the
  recorded set. The remaining 38 no-miss docs are reserved for the graduation re-run, below.) [v2.1: pinned to the
  deterministic `sorted()` rule the harness reproduces, superseding the earlier source-file-order guess.]

## Arms — decode on ALL queries of each sampled doc (misses + currently-correct + baseline-wrong), one prefill/doc
Baseline = cached **V0 diffuse @5%** paqkv score from the topup rows (do NOT re-decode it as the baseline). Config
8900dffe; new arms are ADDITIVE to the frozen harness. Fresh-process segments per `paqc_seg.py`.
- **RECALL log (misses only):** re-derive the V0@5% selection; log the selected block→page set and the RICH recall
  taxonomy (Sol #3): (i) fraction of gold pages hit; (ii) per-gold-page coverage incl. the MINIMUM; (iii)
  token-weighted gold-page coverage; (iv) selected-budget precision on gold pages; (v) pre/post-ITER newly-hit gold
  pages. **Do NOT classify a miss "conversion-bound" from coverage alone** — require CAUSAL evidence (STRUCT rescues
  after same-page completion; ITER/budget-25 rescues after newly selecting a missed gold page).
- **V0-REPLAY control (all decoded q):** byte-identical V0@5% re-decode (same mask). Measures decode
  nondeterminism / rerun-flip rate. **A rescue must exceed the replay flip baseline** (Sol #4: winner's-curse guard).
- **C-STRUCT (all decoded q):** post-process the V0@5% block set — promotion (page with ≥τ of selected budget →
  unmask whole page), halo (±1 stripe-neighbor), header (tile row-band top rows). FREEZE: τ, operation order,
  overflow/truncation, denominator, tile/header applicability (specify in the harness header). **Drop the ≤7.5%
  realized cap — it is impossible (V0 already reaches 7.83% on 34/463 rows)** (Sol #5); instead REPORT realized
  fraction honestly. **Add a MATCHED-BUDGET V0 control:** top-score V0 expanded to STRUCT's realized token count, so
  any STRUCT gain is isolated from pure budget inflation.
- **C-ITER (all decoded q):** decode a draft from V0@5% (FREEZE draft delimiter + max_new); re-`preview_tok_scores`
  with query = `question + DELIM + draft`; re-select@5%; **re-decode with the ORIGINAL question, only the mask
  changed** (Sol #5). Log selection Jaccard(V0, iter) + gold-page movement. The V0-replay is its same-mask control.
- **budget-25 anchor (misses only):** V0 @25% decode — upper anchor on residual selection headroom.

## Estimator (Sol #1 — stratified, fractional)
Per sampled doc d let `S_d(X) = Σ_{q∈d}[score_X(q) − score_paqkv(q)]` (fractional). Full-set (463-q) delta estimate:
`Δ̂(X) = [ Σ_{d∈MISS} S_d(X) + (53/n_ctrl)·Σ_{d∈CTRL} S_d(X) ] / 463`  (MISS = census of 27; CTRL = sample of the 53
no-miss docs, scaled). **CI = stratified doc-bootstrap:** resample docs WITH replacement within each stratum
(MISS: 27→27; CTRL: n_ctrl→n_ctrl), recompute Δ̂ with the 53/n_ctrl scaling each draw, take 2.5/97.5 pct. Report Δ̂,
the stratified 95% CI, rescue counts, and the V0-replay flip baseline. (Implement this wrapper; do NOT feed rows to
vanilla `cluster_lb95`.)

## FROZEN decision table (Sol #2, #4)
- The 15-control kill-screen Δ̂ is a ROUGH, wide-CI estimate. An arm X **PROCEEDS to the graduation re-run** iff:
  (a) it shows a real rescue signal on the 48 misses ABOVE the V0-replay flip baseline, with CAUSAL mechanism
  evidence consistent with X (recall taxonomy), AND (b) rough Δ̂(X) ≥ **+0.02** (trigger threshold, not graduation).
- **GRADUATION re-run** (only for a proceeding arm): decode X on ALL 463 longdocurl q (i.e. expand CTRL to all 53
  no-miss docs + keep the 27 miss-docs), recompute the stratified Δ̂ + CI + matched-budget-V0 control. **X GRADUATES
  iff full-set fractional Δ̂ ≥ +0.03 AND the stratified 95% CI lower bound > 0 AND mechanism criterion holds.**
- **If NO arm proceeds (no rescue-above-replay, or rough Δ̂ < +0.02) → STOP the longdocurl selection-side extension.**
  Do NOT fall back to the ColQwen2 wrapper (C-ROUTE) as a mandate win.

## Discipline / honesty
- Miss-conditioned rescue rates are UPPER BOUNDS (winner's curse / transfer optimism — literal RTM not guaranteed
  under deterministic decoding, but the V0-replay + full-set re-run guard it). No number is believed until the
  graduation re-run. rf/oracle/full from cache (no new ColQwen2). Sealed pin never read. GPU serialized on the lock.
- Cost: kill-screen ≈ 42 docs × (prefill + ~5 decode-arms over all queries) — orchestrator prices from Fable's
  per-doc decode-count estimate before launching; graduation re-run only if triggered (bring the trigger to the human).
