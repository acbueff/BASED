# FROZEN PROTOCOL — P0 miss-anatomy probe (longdocurl recall-vs-conversion + gate C-STRUCT / C-ITER)

Frozen by the orchestrator 2026-07-17 BEFORE any GPU run (discipline). Diagnostic probe authorized by the human as
"one bounded controlled P0 probe". Cross-family (Sol) sign-off REQUIRED before the full GPU run. Sealed pin
`research/paqb_fresh_pin.json` UNTOUCHED. Significance instrument = `paq.cluster_lb95` (doc-cluster paired bootstrap).

## Objective
Adjudicate the longdocurl wall and gate two candidate rescue levers in ONE run:
1. **Recall vs conversion:** on the 48 (oracle=1, paqkv=0) misses, is the gold content actually SELECTED (→ conversion
   wall, the reader can't read fragments) or NOT selected (→ selection wall)?
2. **Rescue power** of **C-STRUCT** (structural completion) and **C-ITER** (iterative re-selection) on the misses,
   net of **collateral damage** on currently-correct queries (measured on a population-representative doc set).

## Doc sets (frozen; from `research/paqc_topup_results.jsonl`, longdocurl, binarize accuracy at 0.5)
- **MISS docs (27)** — hold the 48 misses; 217 queries total (48 misses + 169 currently-decided-others):
  4173940, 4063909, 4081036, 4190947, 4061601, 4160263, 4114758, 4151215, 4138347, 4027862, 4197991, 4055352,
  4057714, 4143372, 4146508, 4034235, 4188879, 4022936, 4077046, 4170122, 4040209, 4039789, 4093172, 4156327,
  4016274, 4140425, 4066338.
- **CONTROL docs (15)** — a `random.Random(0)`-sampled 15 of the 53 no-miss longdocurl DEV docs (record the exact 15
  in the verdict). Their currently-correct queries measure collateral damage on a NO-miss population (Sol's control:
  miss-docs alone cannot estimate population net gain).

## Arms (per query; one prefill per doc, amortized; fresh-process segments per `paqc_seg.py` to avoid frag-OOM)
Baseline = **V0 diffuse scorer @ 5%** (byte-identical to the frozen screen paqkv arm; config_hash 8900dffe).
- **RECALL log (misses only, ~free):** re-derive the V0@5% selection; LOG the selected block→page set; compute
  **gold-page-block recall** = (selected 64-tok blocks whose page ∈ gold_page_indices) / (all blocks on gold pages).
  Report the distribution over the 48 misses; classify each miss recall-bound (recall < 0.5) vs conversion-bound.
- **(b) C-STRUCT** (post-process the V0@5% block set, then mask+decode): (1) promotion — if a page holds ≥τ of the
  selected budget, unmask the whole page; (2) halo — unmask ±1 stripe-neighbor of each selected block; (3) header —
  for tile selections, unmask the tile's row-band top rows. Freeze τ so **realized fraction ≤ 7.5%** (report realized
  frac honestly). Run on: all 48 misses (rescue) + all currently-correct queries on the 27 miss-docs + all
  currently-correct queries on the 15 control docs (collateral).
- **(c) C-ITER** (reversibility depth-2): decode a draft from V0@5%; re-`preview_tok_scores` with
  `question + " " + draft` as the query; re-select @5%; re-decode. Run on the SAME query set as (b).
- **(d) budget-25% anchor** (misses only): V0 @ 25%, decode — an upper anchor on residual selection headroom.

## Metrics & the FROZEN decision table
For each rescue arm X ∈ {C-STRUCT, C-ITER}:
- `rescue_rate` = flips miss→correct / 48. `damage_rate` = flips correct→wrong / (all decoded currently-correct q,
  miss-docs ∪ control-docs). **Projected net Δ on the full 463-q longdocurl set** =
  `rescue_rate · (48/463) − damage_rate · (234/463)` (uses the true population miss/correct counts; report a
  doc-cluster bootstrap CI over the decoded docs).
- **X GRADUATES** to a full 80-doc/463-q confirm run **iff** projected net Δ ≥ **+0.02** (Sol's bar; NOT +0.015)
  **AND** the recall/conversion split is consistent with X's mechanism (STRUCT needs conversion-bound misses with
  selected structure; ITER needs multi-hop/second-gold-page misses).
- **If NEITHER arm reaches +0.02 broad signal → STOP the longdocurl extension.** Do NOT fall back to the ColQwen2
  wrapper (C-ROUTE) as a mandate win. Report the recall/conversion verdict and close the selection-side lever.

## Discipline / honesty
- Miss-conditioned rescue rates are **upper bounds** (conditioning on the outcome → regression to the mean). Any
  graduating arm's number is NOT believed until re-run on all 463 q. Stated in the verdict.
- Collateral must be measured on BOTH miss-docs and the no-miss control docs (population-representative).
- No new ColQwen2 runs (rf/oracle/full from cache). Sealed pin never read. All GPU serialized on `.haste_gpu.lock`.
- Estimated cost ~4–6 GPU-hr (≤42 docs, one prefill each, ~4 decode arms on ~300 queries).
