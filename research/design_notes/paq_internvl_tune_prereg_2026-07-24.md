# PRE-REGISTRATION v2 — automated InternVL3.5-8B PAQ-KV tuning (DEV-only; sealed set UNTOUCHED)

**Author:** orchestration agent (autonomous; human traveling, 2026-07-24). **Revised after off-meter Sol red-team**
(`scratchpad/sol_prereg_review.out`, VERDICT ADJUST-FIRST) + a pre-GPU power analysis. **Status: to be FROZEN
(chmod-444) before any tuning.** Sealed pin `research/paqb_fresh_pin.json` (chmod-444) is NEVER read. Work is on the
DEV pin `research/paq_confirm_pin.json` only.

## 0. Questions (reframed for power — see §4)
Q1 (descriptive, primary): **the budget–accuracy frontier** — as the selection budget R grows, how do InternVL
reader-own `paqkv_iv(R)`, the matched comparator `colqwen_iv(R)`, and `full_iv` move, and where (if anywhere) does
`paqkv_iv` reach its comparator / its full context? Q2 (powered tuning test): **does a better attention read-out /
aggregation / boundary policy help BEYOND simply spending more budget** — the paired contrast `C* − default` at the
same budget? Q3 (noninferiority): is tuned InternVL PAQ-KV noninferior to (or superior to) its comparator, within a
declared margin, on a prospective holdout?

## 1. Power analysis (pre-GPU, from cached 80-doc InternVL per-doc deltas) — determines what is concludable
Doc-cluster bootstrap (4000 iters, seed 0) of per-doc mean(paqkv_iv−colqwen_iv): overall delta **−0.078**; CI
half-width **~0.045 (n=80)**, **~0.052 (n=60)**, **~0.063 (n=40)**. Consequences, FROZEN into the design:
- The absolute superiority test (HELDOUT LB95(paqkv−comparator) > 0) at n=40 needs a true effect **> ~0.06** to fire;
  a config that merely MATCHES the comparator (delta≈0) will NOT clear it. So absolute superiority is a
  high-bar SECONDARY outcome, reported with this caveat — never as the sole success criterion.
- Therefore: **Q1 frontier uses all 80 DEV docs** (no config selection → no overfitting → max descriptive power,
  half-width ~0.045). **Q2 uses the paired within-query contrast** `C*−default` (same queries, only scorer/agg/boundary
  differ → low variance → adequately powered even at n=40). Q3 uses declared noninferiority margins.

## 2. Integrity guarantees (hardened per Sol)
1. **Sealed set untouched + positive DEV allowlist.** The harness builds an allowlisted set of `(doc,qi)` keys from the
   hashed DEV manifest and **refuses to process any doc/query not on it** (not merely a sealed-path blocklist —
   defends against aliases/copied manifests/derived caches). It asserts `paqb_fresh_pin.json` is never opened.
2. **Frozen TUNE(40)/HELDOUT(40) split**, deterministic seed 0, stratified by n_pages tertiles; written + chmod-444
   BEFORE tuning. Config selection uses TUNE only.
3. **HELDOUT is a PROSPECTIVE holdout for NEW configs, NOT pristine data.** The baseline/comparator/full were observed
   over all 80 docs in the prior study; only NEW configs (paqkv at R∈{10,20,30}, the scorer/agg/boundary variants) are
   unseen. We do NOT compare any HELDOUT result to the prior all-80 −0.078 as if independent.
4. **Immutable C\* hash-lock.** After TUNE selection, write `C*` + code SHA + cache SHAs + split SHA + metric-impl SHA
   + env to a chmod-444 handoff. HELDOUT runs ONLY on an exact-hash match; **no code/config repair after any HELDOUT
   output is observed** (a repair invalidates the holdout and forces a fresh split — logged loudly).
5. **Frozen grid + selection rule + metric + missing-data policy** (this doc, chmod-444) BEFORE the sweep.
6. **No head hunting** — scorers are a small pre-registered principled set, not a per-head search.

## 3. Parameters, budget accounting, and the FROZEN executable rules
**Budget is measured in ACTUAL attended visual-KV tokens per query**, not nominal %. `R` sets the visual-token budget
(`select_blocks` already thresholds on cumulative visual tokens ≥ R·total_visual). For every arm we RECORD the
realized attended visual tokens (`vis_sel` for method; `colq_realized_vis_tokens` for comparator) and REPORT the
per-R realized-budget match (method-vs-comparator ratio); the frontier is plotted against realized tokens, not nominal.
- **Budget** `R ∈ {0.05, 0.10, 0.20, 0.30}`. Comparator reads top-R% ColQwen2 PAGES (cached scores; matched budget,
  realized tokens recorded). `full_iv` R-independent.
- **Scorer** `s ∈ {v0_mean_all (default), lastq_mean, max_heads, entropy_wt}`. FROZEN math: scores computed over the
  question rows' attention to context columns only; NON-visual/special columns are excluded from block scores (scaffold
  is always-keep, never scored); `entropy_wt` = per-layer weight `1/(H_layer+1e-6)` with `H` the mean over question
  rows of the Shannon entropy of the row's attention over context cols, normalized to sum-to-1 across layers
  (zero-entropy layer → weight cap at the max finite weight); `max_heads` = per-(layer,ctx-col) max over heads, then
  mean over layers. All four derived from ONE hooked forward/query (cached), then CPU.
- **Aggregation** (token→block) `a ∈ {mean, max}`. `max` over a partial (edge) block uses only its present tokens
  (no padding); block score never mixes across pages (page-aligned stripes, as in the audited path).
- **Boundary keep** `k ∈ {off, first_last}`. `first_last` **consumes the R budget**: page-0 and last-page blocks are
  force-included, then the remaining budget fills top-ranked blocks until the SAME realized visual-token budget is
  reached (never additive → no extra capacity, esp. on short docs).
- `default` config ≡ `(v0_mean_all, mean, off)` — the current method, evaluated at each R for the paired contrast.

**Missing-data policy (FROZEN):** a query decode that OOMs is retried once deterministically at the same settings; if
it still fails it is scored **conservatively** (method=0, comparator=its actual score) and the config's coverage is
logged. **No favorable complete-case dropping.** A config with >5% conservative-scored queries on TUNE is flagged
low-coverage and cannot be selected as C\*.

**Metric (FROZEN):** doc-cluster bootstrap of the per-doc mean difference; **document-level resampling**, 10000 iters,
seed 0, two-sided 95% percentile interval; `LB95` = the 2.5th percentile. Paired contrasts resample the SAME docs for
both arms (paired). Implemented via the existing `paq.cluster_lb95` (document-clustered); its exact procedure is
recorded in the C\* hash-lock.

## 4. Protocol (staged; previews cached once; only decodes are GPU)
- **Stage 0 — freeze:** write split + this grid + allowlist → chmod-444; CPU `--selftest` passes.
- **Stage 1 — cache previews (ALL 80 docs):** one hooked forward/query; store per-scorer per-token score vectors +
  stripe geometry + comparator page ranking + `full_iv`. (Enables Q1 on all 80 and Q2 on the split with no extra GPU.)
- **Stage 2 — Q1 budget frontier (ALL 80, default config, NO selection):** decode `paqkv_iv(R)` for R∈grid; pull
  cached comparator/full. Report the frontier (accuracy vs realized-visual-tokens) with doc-cluster CIs. This is a
  CHARACTERIZATION — we report the whole curve and any crossover with its CI; we do NOT pick "the best R" as a result.
- **Stage 3 — TUNE config selection (TUNE 40 only):** define **R\*** = the FROZEN rule "the smallest R whose TUNE
  `paqkv_iv(R)` doc-cluster mean is within 1 half-width of `full_iv`, else the largest R" (executable, no discretion).
  At R\* (and R\*-neighbor if it exists), sweep `s × a × k` on TUNE; rank by TUNE doc-cluster mean of the PAIRED
  contrast `config − default(same R)`; **C\*** = top-ranked (tie: higher paired delta, then `off`, then lower R).
  Record **selection stability**: bootstrap winner-frequency + leave-one-doc-out rank of C\* on TUNE (reported, not
  inferential). Then hash-lock C\* (§2.4).
- **Stage 4 — HELDOUT (once, exact-hash):** decode C\*, `default(same R*)`, comparator, full on HELDOUT 40. Report:
  (a) **paired `C* − default(R*)`** [Q2, powered] with doc-cluster LB95; (b) **`C* − comparator`** [Q3] with the
  noninferiority margin; (c) vs full; (d) recovery@full==1; (e) realized-budget match.

## 5. Decision rules (FROZEN, honest per Sol)
- **Q2 (does tuning help beyond budget):** paired HELDOUT LB95(`C*−default`) > 0 → "the tuned read-out/agg/boundary
  adds a real gain beyond budget (this grid, R\*)." ≤ 0 → "no gain beyond budget from these knobs."
- **Q3 (gap):** noninferiority margin `δ = 0.03` (a small, scientifically-set fraction). SUPERIOR if HELDOUT
  LB95(`C*−comparator`) > 0; NONINFERIOR if LB95 > −δ; else "does not close the gap." All reported WITH the n=40
  power caveat (half-width ~0.063; matching is not detectable as superiority).
- **Q1 (frontier):** descriptive; report the curve + the realized-token budget at which `paqkv_iv` first has a
  doc-cluster CI overlapping `colqwen_iv`/`full_iv` (a characterization, CI-annotated, not a hypothesis test).
- **Framing ceiling (FROZEN):** conclusions apply ONLY to this grid, budget range, staged procedure, and DEV holdout.
  NOT a sealed/mandate claim (that is the human's untouched one-touch). NOT "intrinsic to InternVL," NOT "gap closable
  in general," NOT "best config." C\* is "the winner of THIS staged procedure," and a null does NOT prove all 64
  configs fail. Cross-reader-vs-Qwen3-VL stays confounded/secondary.

## 6. Automation / robustness (unattended)
Single driver `scripts/paq_internvl_tune.py`, `nohup`, resume-safe (dedup by `(stage, config_hash, doc, qi)`), IPv4 +
offline, identity-gated (teacher-forced all-true==native on ≥2 distinct docs incl ≥30pp, bound to reader+code+revision)
before any decode is trusted, OOM-safe with the §3 retry/conservative policy, per-stage checkpoints + `DONE` marker +
one `research/paq_internvl_tune_verdict.json`. Est. GPU ≈ 5–7 hr staged. CPU `--selftest` (split determinism +
stratification, scorer math on toy tensors, budget accounting, boundary-consumes-budget, config-hash, missing-data
scoring, DEV-allowlist refusal) MUST pass before GPU. STOP if the identity gate fails.
