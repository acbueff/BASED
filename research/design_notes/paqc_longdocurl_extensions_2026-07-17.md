# PAQ-KV longdocurl extensions — ranked shortlist with cheap kill-gates (2026-07-17)

**Author:** Fable ideation agent (Stream D). CPU/analysis only — no GPU run, no git, sealed pin
`research/paqb_fresh_pin.json` untouched. All new numbers below were computed on CPU from files already on
disk: `paqc_topup_results.jsonl` (V0, 80 longdocurl docs / 463 q), `paqc_scorer_v1_results.jsonl` (V1, same
keys), `paqc_screen_results.jsonl` (30-doc screen with budget/tile/page arms), `paq_confirm_pin.json`
(page-image paths + target_tokens; DEV pin, not the sealed set), `paqb_transfer_gate.json` (page recalls),
and `paq.cluster_lb95` (the frozen instrument).

---

## 0. TL;DR

1. **The bar is +0.04, not +0.02.** At 80 docs the doc-cluster bootstrap SE is ~0.0195, so LB95>0 needs a
   point delta ≥ ~+0.038 (≥ ~+0.040 at the sealed set's 73 long docs). Anything with a *ceiling* below
   +0.04 cannot clear even if perfect.
2. **Three seed ideas are already dead on existing data** (per-query-chooser *oracle* unions, CPU-computed):
   scorer ensemble V0∨L21.H18 caps at **+0.021**; per-query budget gate caps at **+0.023**; geometry
   (tile∨stripe) caps at **+0.024**. All below the bar *at their ceilings* — killed as standalones without
   a single GPU-hour.
3. **The read-resolution lever is predicted near-dead on longdocurl by a CPU audit**: native page images are
   *below* the prefill per-page pixel cap for 79/80 DEV docs (median native/cap = 0.50). The prefill already
   encodes pages at native resolution, and the cached oracle already reads gold pages at native resolution.
   There is no resolution headroom to recover unless upscaling-beyond-native (interpolation only — the corpus
   ships JPGs, no higher-DPI source) surprises. → Flag to Stream C before it spends GPU.
4. **The only measured combination whose *perfect* version clears the bar is paqkv ∪ ColQwen2-rf**:
   per-query best-of-two = 0.5970, **LB95(union − rf) = +0.061** (clears at 80 docs). paqkv and rf make
   substantially different mistakes (rf=1∧paqkv=0 on 6.7% of q; rf=0∧paqkv=1 on 8.6%). A router capturing
   ~1/3 of this headroom beats ColQwen2 with LB95>0. Even the dumbest possible routing feature (doc size,
   post-hoc) captures ~45% of it on DEV.
5. **The residual selection-side pool is small and split.** Only 10.4% of queries are selection-capturable
   (oracle=1, paqkv=0 → net perfect-selection gain +0.05); 41.3% fail *even at the native-resolution
   gold-page oracle* (reader/metric/question-bound; paqkv rescues just 2.2% of those). The 48 miss-queries
   concentrate in 27 docs → one cheap multi-arm probe on those docs adjudicates all remaining
   selection-side ideas at once.
6. **Honest program-level realism:** the highest-EV single lane (agreement router) has a realistic effect of
   +0.02–0.035, i.e. borderline against the +0.04 bar. A stacked frozen config (router + one rescued
   selection-side lever) is the only path with p(clears) meaningfully above a coin flip (~40–50% by my
   estimate). The human's "accept the mmlongdoc-scoped result" fork stays live; nothing here is a likely
   slam-dunk, and the note says so deliberately.

---

## 1. New evidence (CPU re-analysis of existing rows)

### 1.1 The significance bar

From `paqc_topup_verdict.json`: delta +0.0191, LB95 −0.0192 → bootstrap SE = (0.0191+0.0192)/1.96 ≈
**0.0195** at 80 docs (per-doc mean-delta sd = 0.173). Therefore:

| n docs | delta needed for LB95>0 |
|---|---|
| 80 (DEV) | **≥ +0.038** |
| 73 (sealed long cell) | **≥ +0.040** |
| 320 | +0.019 (the "more docs" route the human already discounted) |

Rank rule used throughout: *an idea's ceiling must exceed +0.04, and its realistic capture must plausibly
reach +0.04, or it is not a mandate candidate.* A method that also shrinks per-doc variance (rescuing the
negative-tail docs) lowers the bar — noted where relevant.

### 1.2 Failure taxonomy (80 docs / 463 q, V0, binarized at 0.5; fractional scores used for all means)

| joint state | share | reading |
|---|---|---|
| paqkv=1, oracle=1 | 48.4% | won |
| paqkv=0, oracle=0 | 39.1% | **dead to any selection method** (fails at native-res gold pages) |
| paqkv=0, oracle=1 | **10.4%** | the entire selection-capturable pool (net +0.05 = the oracle−paqkv gap) |
| paqkv=1, oracle=0 | 2.2% | below-page beats gold-page annotation (cross-page / annotation noise) |

Complementarity with ColQwen2: rf=1∧paqkv=0 = 6.7%, rf=0∧paqkv=1 = 8.6% (net +0.019 = the known delta).
The 48 selection-miss queries live in **27 of 80 docs** (top doc has 5).

### 1.3 Ceilings of per-query choosers (mean of per-query max; oracle upper bounds for any selector/gate)

| chooser | ceiling over paqkv@5 (0.5315) | verdict at the +0.04 bar |
|---|---|---|
| V0 ∨ V1(L21.H18) [463 q] | **+0.021** (union 0.5527; onlyV1 rescues 9 q, onlyV0 5 q) | **DEAD** (seed #6) |
| best-of-budgets {2.5,5,10}% [164 q screen] | **+0.023** (0.5398 vs 0.5172) | **DEAD** (seed #4) |
| tile ∨ stripe [164 q] | **+0.024** (0.5445; tile−stripe alone = +0.003) | **DEAD** standalone (seed #5) |
| page ∨ block granularity [164 q] | +0.017 | dead |
| **paqkv ∨ rf** [463 q] | **+0.066** (union 0.5970); **LB95(union−rf)=+0.061, LB95(union−paqkv)=+0.041** | **ONLY ceiling that clears** |

### 1.4 Resolution audit (pure CPU, PIL header reads on the DEV pin's images)

Prefill per-page token cap = 0.8·65536/n_pages ∈ [514, 2097]; native page images ≈ 320–640 merged-token
equivalents (w·h/56²). **Median native/cap = 0.50; 79/80 docs have native < cap** (worst: one 92-page doc at
1.1×, a ~10% down-res). Consequences:
- The full-context prefill (and hence the paqkv KV cache) already encodes pages at native resolution.
- The cached oracle (`read(gold)` with per-img cap 0.8·65536/n_gold ≥ ~17K tokens) is also native.
- → **oracle − paqkv (+0.05) is selection/conversion, not resolution.** And "read gold at higher res"
  (Stream C Step-0) can only add information via interpolation above native (JPGs, no source PDFs at higher
  DPI in the corpus dir) — expected ≈ nil. Recommend Stream C be reduced to a 3-doc upscale sanity check
  before any build.

### 1.5 Doc-size regime split (the variance structure has a shape)

80-doc set, per-doc mean(paqkv−rf): **small half (25–44 pages) +0.064; large half (44–102 pages) −0.005**.
30-doc screen budget curve by half: small @5=0.550 @10=0.568, oracle 0.632, rf 0.514; large: *everything*
flat ≈ 0.477–0.485 (@10 ≤ @5), oracle only 0.534. Large longdocurl docs are a low-leverage dead zone for
every arm — more budget doesn't help, and even native-res gold reading barely does. The method's real edge
lives on small/medium docs. (Resolution is ruled out as the cause by §1.4; distractor-block scaling and
question difficulty remain.)

A post-hoc doc-size-gated hybrid (paqkv if n_pages ≤ thr else rf) reaches delta ≈ +0.029 with LB95 ≈ 0
(+0.0096 at thr=36, ~0.000 at thr=40–48; threshold-shopped across 5 values → *fragile, not a lane*), and
cuts per-doc delta sd from 0.173 → 0.144. Its value is evidential: **the crudest conceivable routing feature
already captures ~45% of the router-oracle headroom**, which is what makes candidate C-ROUTE's required
~1/3 capture credible with strictly richer features (answer agreement + decode confidence).

### 1.6 Other measured facts used below

- Attention-preview *page-level* recall on longdocurl ≈ 0.65–0.68 (`paqb_transfer_gate.json`) → any coarse
  page-gate loses the gold ~1/3 of the time at small k; bounds coarse→fine.
- paqkv acc by n gold pages: 1p 0.586 / 2p 0.462 / 3p 0.491 (oracle 0.658/0.535/0.608) → multi-page
  evidence hurts paqkv slightly more than the oracle (budget splitting / second-hop misses).
- Generated text is NOT stored in any results file → conversion-vs-recall on the miss pool cannot be
  adjudicated on CPU; it needs the P0 probe (below).

---

## 2. Candidates

Format per candidate: (i) mechanism; (ii) why longdocurl specifically; (iii) cheap kill-gate;
(iv) honest effect size; (v) cost to decisive verdict; (vi) risk/novelty.

### C-ROUTE — Agreement-gated hybrid: paqkv ∥ rf with training-free routing  [seed #7, done honestly]

(i) Run both arms per query (the paqkv path amortized on the prefill-once cache; the rf path = ColQwen2
top-K pages read fresh, ~6–8 native pages ≈ small prefill). If the two answers agree → emit. If they
disagree → pick by a frozen, training-free confidence rule (normalized decode logprob; tie-break to paqkv).
No learned weights → the training-free story survives.

(ii) It is the only lane whose *measured ceiling clears the bar* (§1.3: LB95(union−rf)=+0.061). paqkv and
ColQwen2 fail on substantially different queries — exactly the "real small effect drowned by variance"
regime: the router turns anti-correlated errors into delta and *reduces per-doc variance* (double effect on
LB95). §1.5 shows even doc-size-only routing captures ~45% of the headroom on DEV.

(iii) Kill-gate (2 stages): **Stage 1 (~3 GPU-hr):** on the 30 screen docs (164 q), re-decode paqkv@5 storing
answers+logprobs, run rf reads storing answers+logprobs; evaluate the FROZEN rule (agree→emit;
disagree→higher normalized logprob) with doc-cluster LB95(routed−rf). KILL if capture < 20% of the
per-query-max headroom on those docs (i.e. if routed−paqkv < ~+0.013 there). **Stage 2 (~4–6 GPU-hr):**
extend to all 80 docs; GO iff LB95(routed−rf) > 0. Freeze the rule *before* Stage 1; no threshold shopping.

(iv) Ceiling +0.066 (measured). Realistic +0.02–0.035 (needs ~1/3 capture; answer agreement is a strong,
well-calibrated feature — when two independent systems agree they are usually right; VLM logprob
calibration on the disagree set is the weak link). p(clears LB95 at 80 docs) ≈ 25–35% alone; higher stacked.

(v) ~3 GPU-hr to a kill; ~7–9 GPU-hr to a full DEV verdict. No new model, no training, harness exists
(rf read path + `restricted_decode` both in place; only logprob logging is new).

(vi) Risk: reviewers read it as a wrapper. Mitigation-framing (human decision, per mandate): the claim
becomes *"given the same retriever budget, adding reversible below-page KV re-selection to retrieval beats
retrieval alone (LB95>0), and beats it outright on dispersed-evidence documents (mmlongdoc)"* — the
comparison against ColQwen2 stays end-to-end and same-reader. Novelty of routing per se is low; the
complementary-error-surface finding (block-attention vs late-interaction retrieval) is a real, reportable
observation. **Paper-framing must go to the human before any sealed run.**

### C-MISS-PROBE (P0) — Miss-anatomy multi-arm probe on the 27 miss-docs  [diagnostic; the recommended first probe]

(i) Not a method — the decisive experiment. On the 27 docs holding the 48 (oracle=1, paqkv=0) misses:
prefill once per doc; per miss-query log (a) gold-page block recall of the V0 selection at 5% (is the right
content selected?), and decode three rescue arms: (b) **structural completion** (see C-STRUCT), (c)
**iterative re-selection** (see C-ITER), (d) budget 25% (upper anchor). Also decode the ~110 currently-
correct queries on those docs under (b) and (c) to measure collateral damage.

(ii) The whole remaining selection-side headroom is +0.05 concentrated in these 48 queries. One run
adjudicates *which* failure mode dominates: low block-recall (→ selection signal is the wall; coarse→fine
or scorer work could matter) vs high recall with failed decode (→ conversion is the wall; structural
completion is the lever, all pure-selection work is dead). It also produces rescue/damage rates for
C-STRUCT and C-ITER directly.

(iii) It IS the kill-gate — for three candidates at once. Pre-freeze: rescue-rate and damage-rate
definitions, and the decision table: arm X graduates iff net effect on the full 463-q set (rescues −
collateral losses, projected) ≥ +0.015 AND recall/conversion split is consistent with its mechanism.

(iv) n/a (diagnostic). Its output re-prices C-STRUCT, C-ITER, C-CF and the residual value of any scorer work.

(v) **~2–3 GPU-hr** (27 prefills + ~160 q × ≤4 arms, fresh-process segments per `paqc_seg.py`). Cheapest
decisive move on the board per candidate ruled in/out.

(vi) Risk: probing on selected misses is conditioning on the outcome — rescue rates here are upper-bound
screens (regression to the mean guaranteed); any graduating arm must re-run on all 463 q before its number
is believed. Stated openly.

### C-STRUCT — Structural completion / granularity promotion  [new]

(i) Post-process the selected block set before masking: (1) *promotion* — if a page receives ≥τ of the
selected budget, unmask the whole page; (2) *halo* — unmask ±1 stripe neighbors of each selected block;
(3) *header completion* — for tile selections, unmask the tile's row-band top rows (table headers/keys).
Pure selection post-processing; scorer, mask machinery and budget accounting unchanged (realized fraction
reported honestly — promotion trades budget, cap realized ≤ 7.5%).

(ii) longdocurl is a dense report/table corpus: a table cell without its header row or a figure without its
caption is unreadable evidence. mmlongdoc (dispersed atomic facts) is exactly where isolated 64-token
blocks suffice — and that is where PAQ already wins. The V1 lesson ("recall-optimized ≠ accuracy-optimized")
points here: the failure may not be *finding* content but *reading fragments out of structure*. Also the
one measured geometry fact (tile > stripe on longdocurl, reversed on mmlongdoc) is consistent with 2-D
structure mattering on longdocurl specifically.

(iii) Killed/crowned inside P0 arm (b): if misses show HIGH block-recall + failed decode and completion
rescues ≥ ~1/3 of them with low collateral damage → GO to a full 80-doc run; if misses are recall-limited
→ dead, no further spend.

(iv) Ceiling = conversion-share × 0.104 (unknown until P0; if conversion is ~half the misses, ceiling
~+0.05, realistic **+0.01–0.03**). p(clears alone) ≤ 15%; its real role is the stacking partner for C-ROUTE
(different rescue populations: C-ROUTE rescues rf-strong queries, C-STRUCT rescues fragment-unreadable ones).

(v) P0 covers the verdict (~0 extra); full-set confirm ~5–6 GPU-hr if graduated.

(vi) Risk: budget inflation eats the efficiency story (must report realized fraction; promotion at τ high
enough to stay ≤7.5% realized). Novelty: decent — layout-aware KV selection is a real, paper-writable
mechanism ("evidence must be selected *with its structure*").

### C-ITER — Iterative re-selection (draft → re-preview → re-decode); reversibility depth-2  [extends seed #3]

(i) Decode once from the first selection; concatenate question + draft answer as the preview query; re-score
blocks, re-select, re-decode. One extra preview + decode per query; prefill-once economics intact; identical
mask machinery. (Optionally trigger only when the draft's mean logprob is low — confidence-gated second pass.)

(ii) Multi-page evidence is where paqkv underperforms its own oracle most (§1.6: 2-gold-page acc 0.462 vs
oracle 0.535): a short question often cannot attend to the second hop's content until the first hop names
it (an entity, a section, a year). The draft supplies those anchors. And it deepens the paper's crown jewel:
re-selection beat commit-once; iterated re-selection is the same mechanism applied within a query.

(iii) Killed/crowned inside P0 arm (c): rescue ≥ ~1/3 of misses with ≤ ~5% damage on currently-correct
queries (drafts can also mislead re-selection — the known query-drift failure of iterative retrieval) → GO.

(iv) Ceiling +0.05 (the pool). Realistic **+0.015–0.03** (iterative-retrieval literature typically rescues
a fifth to a third of retrieval misses; drift losses net against it). p(clears alone) ≈ 10–15%.

(v) P0 covers the verdict; full-set confirm ~6–8 GPU-hr (2× decode cost) if graduated.

(vi) Risk: drift; doubles per-query decode compute (efficiency claim must switch to "vs re-prefill", still
favorable). Novelty: moderate (FLARE-style iteration is known; *inside a frozen reversible KV cache* is the
new bit and composes with the paper's story).

### C-CF — Coarse→fine two-stage selection  [seed #1 — conditional, currently unpromising]

(i) Stage 1: page-gate via preview attention (top-k pages); stage 2: block selection restricted within the
gate, same budget concentrated on fewer pages.

(ii) The case FOR: concentrating 5% budget within the right pages raises within-page coverage ~3–4×. The
case AGAINST (data): preview page-recall ≈ 0.65–0.68 at small k (§1.6) — a hard gate throws away the gold
~1/3 of the time, and the existing global block selection is already a soft version of this. All measured
selection-variant unions cap at ≈+0.02.

(iii) Kill-gate: CPU-first on P0's logged previews — compute recall@top-{2,3,4,6} pages of the preview on
the 48 misses. If page-recall on misses is LOW (the misses are page-level misses), C-CF cannot rescue them
→ dead. Only if misses are "right page, wrong blocks" (high page recall, low block recall) does C-CF get a
GPU arm (~2 GPU-hr, gated variant on the miss set).

(iv) Realistic **+0.00–0.02**. p(clears alone) ≈ 5–10%.

(v) ~0 extra (piggybacks P0 logs) to kill; ~2 GPU-hr if it earns an arm.

(vi) Risk: compounding recall loss; adds a hyperparameter (k). Novelty low. Keep only as a conditional.

### Killed / not-owned (with the numbers that killed them)

- **K1. Scorer ensemble V0+L21.H18** [seed #6]: per-query-chooser ceiling **+0.021** < bar (§1.3); a soft
  score-fusion captures less than the chooser oracle. DEAD. (Consistent with C-V1's lesson; the expert head
  adds 9 rescued queries and loses 5 — noise-level complementarity.)
- **K2. Learned per-query budget/gate** [seed #4]: best-of-budgets ceiling **+0.023** < bar; large docs
  prefer *less* budget (@10 ≤ @5, §1.5) so a size-adaptive rule caps ≤ +0.015. DEAD as a mandate lane.
- **K3. Below-page geometry** [seed #5]: tile−stripe **+0.003**; union ceiling **+0.024** < bar. DEAD
  standalone; 2-D structure survives only inside C-STRUCT's completion rules.
- **K4. Read-resolution** [seed #2, Stream C owns]: predicted ≈ nil on longdocurl by the CPU audit (§1.4)
  — prefill and oracle both already native-res; corpus has no higher-DPI source to re-render. Recommend
  Stream C run a 3-doc upscale sanity check (~30 min) before any build; expected verdict "resolution-
  saturated". (mmlongdoc not audited here — this claim is longdocurl-only.)
- **K5. Reader-conversion attack on the 39% double-fail mass** [seed #3, direct form]: any reader-side
  improvement (prompting/CoT/self-consistency) applies equally to the rf arm (same reader) → no
  paqkv−rf differential; compute-matched reviewers would force the same trick into the baseline. The
  *differential* version — "amortized cache buys more decode passes per second" — is an efficiency claim,
  not an accuracy-LB95 claim. DEAD for the mandate; the 39% mass is evidence-or-metric-bound, not
  selection-bound. (P0's recall measurements will incidentally sharpen how much of the 10.4% pool is
  conversion — that part IS attackable, via C-STRUCT.)

---

## 3. Ranked table (cheapest-decisive-first)

| # | candidate | decisive gate | cost to verdict | ceiling | realistic | p(clears bar alone) |
|---|---|---|---|---|---|---|
| 1 | **C-MISS-PROBE (P0)** | itself (multi-arm on 27 docs) | **~2–3 GPU-hr** | n/a | adjudicates 3 lanes + the recall/conversion fork | n/a |
| 2 | **C-ROUTE** | frozen-rule router, 30-doc stage | ~3 GPU-hr (kill) / +4–6 (full) | **+0.066 (clears)** | +0.02–0.035 | 25–35% |
| 3 | **C-STRUCT** | P0 arm (b) | inside P0 | ≤ +0.05 (conversion share) | +0.01–0.03 | ≤15% |
| 4 | **C-ITER** | P0 arm (c) | inside P0 | +0.05 | +0.015–0.03 | 10–15% |
| 5 | **C-CF** | CPU on P0 logs, then maybe 1 arm | ~0, cond. +2 GPU-hr | +0.02–0.04 | +0.00–0.02 | 5–10% |
| — | K1 ensemble / K2 budget-gate / K3 geometry | already killed on CPU (§1.3) | **0** | +0.021–0.024 | — | ~0 |
| — | K4 read-resolution (Stream C) | CPU audit §1.4 + 30-min sanity check | ~0 | ≈ interpolation only | ~0 | ~0 |
| — | K5 reader-conversion (direct) | analysis (§2) | 0 | no differential vs rf | — | ~0 |

**Stacked endgame** (if P0 graduates an arm and C-ROUTE survives its stage-1): freeze ONE combined config —
router(paqkv+STRUCT-or-ITER, rf) — and run the full 80-doc DEV bar once. Realistic stacked effect
+0.03–0.05; p(LB95>0 at 80 docs) ≈ 40–50%. That single frozen config is what would go to Sol sign-off and,
only after human OK + ColQwen2 parity audit, the sealed one-touch. Multiple-comparison discipline: the
stack is frozen BEFORE its bar run; no post-hoc member shopping.

## 4. Recommended single first probe

**P0, the miss-anatomy probe (~2–3 GPU-hr):** 27 docs, 48 miss-queries + ~110 control queries; log
gold-block recall of V0 selection; decode arms {structural-completion, iterative-reselect, @25% anchor};
CPU-score coarse-page recall from the logged previews. It is the cheapest run that (a) settles the
low-leverage vs reader-bound vs conversion-bound trichotomy *with mechanism-level resolution*, (b) delivers
go/no-go verdicts for C-STRUCT, C-ITER and C-CF simultaneously, and (c) tells us what to stack with C-ROUTE.
Freeze rescue/damage bars before the run. C-ROUTE stage-1 (~3 GPU-hr) is the natural second run (or a
parallel segment if GPU scheduling allows) since its verdict is independent of P0's.

## 5. Flags for the orchestrator / human

1. **Stream C:** §1.4 predicts its Step-0 finds no headroom on longdocurl for a structural reason (oracle
   already native-res). Suggest downgrading Step-0 to a 3-doc sanity check before burning the planned
   GPU block.
2. **C-ROUTE framing is a mandate-interpretation question** (does a retriever-in-the-loop hybrid satisfy
   "a METHOD that BEATS the baselines"?) — per the operating model this is a human decision; the data case
   (only ceiling that clears; complementary error surfaces) is ready to present.
3. **Do not fund**: scorer-ensemble, budget-gate, or geometry work — their ceilings are measured below the
   bar (§1.3). Any future proposal in those families should be required to explain why the union-oracle
   numbers here don't apply to it.
4. Reproduction: all §1 numbers derive from the four research/*.jsonl|json files named in the header via
   ~150 lines of pandas-free stdlib Python; the analysis script is in the session scratchpad and can be
   re-committed into `scripts/` if the orchestrator wants it durable (I don't own git).
