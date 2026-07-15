# PAQ-C / E2 "PAQ-KV" — per-query reversible token-block selection over a retained full-context cache (path C design)

*C-lane designer (Fable), 2026-07-16. The un-scooped BELOW-PAGE route after the PAQ-T read-eval landed at
accuracy PARITY (`paq_t_readeval_combined_verdict.json`: longdocurl Δ+0.006 LB95 −0.018; mmlongdoc Δ+0.028
LB95 +0.001 → NONINFERIOR, not a beat). Companions: `fable_paq_caps_extensions_2026-07-15.md` (E2 first
proposed, §4), `fable_paq_vs_colqwen_2026-07-15.md` (CAPS recipe + headroom math),
`paqt_lora_calibration_design_2026-07-16.md` §8 (the B-lane cross-family REVISE — its blockers are folded
here as design constraints, §7). All numbers in §3 computed TODAY on CPU from the cached confirmatory
(`research/paq_results.jsonl`, 903 q, 80 docs/cell, frozen pin `paq_confirm_pin.json` sha 01f4e203).*

---

## 0. Bottom line up front

1. **The route:** prefill the WHOLE document once at the same rendering the cached `full` arm used (≤64K
   tokens), RETAIN the KV cache; per query, select ~5% of the doc's KV token-blocks by the reader's own exact
   question→token attention and decode the answer attending ONLY to that subset (+question+scaffold). No
   re-read, no re-render, no second model. Reversible per query by construction — the confirmed page-level
   reversibility mechanism (`paq_verdict.json`: paq−paq_stale +0.184/+0.126 both cells) pushed to token
   granularity, where CAPS cannot follow (their L2: region/sub-page selection "remains an open problem") and
   ColQwen2 cannot follow (its index is page-quantized).
2. **Why it is the only route whose ceiling is above the baseline:** its accuracy ceiling is the full-context
   arm, and in our own confirmatory full beats ColQwen2-fresh by +0.033 (longdocurl) / +0.068 (mmlongdoc).
   Every page-level route's realistic target (oracle pages) is contested and scooped; this one starts from a
   target we already hold.
3. **The CPU pricing (new, §3) sharpens the honest odds DOWN on one cell:** doc-cluster paired
   **LB95(full − retrieval_fresh) on longdocurl = −0.001** (Δ+0.033, ub +0.070). Landing exactly AT the
   ceiling FAILS the predeclared bar on longdocurl. The win there requires beating full-context — i.e. the
   selection must DENOISE, not merely preserve. The room exists (oracle−full = +0.064, LB95 +0.032 on
   longdocurl — distractor harm is real and largest exactly in the thin cell), but no evidence yet says
   token-level selection captures it. mmlongdoc is comfortable (full−rf LB95 +0.032).
4. **Feasibility verdict: BUILD-WORTHY, with a cheap hard gate first.** The primary variant (V0, §1.3) needs
   NO Quest-style key-bound approximation — selection uses the exact question-preview attention we already
   compute in every PAQ harness — so the M-RoPE risk collapses onto one testable engineering item: gathered-
   cache decode with correct M-RoPE positions, verified by a byte-identity test (§4.2 S1). GPU spend to the
   screen verdict ≈ 2 GPU-days; to confirmatory ≈ 4.
5. **Honest odds of the mandate win (both-cell LB95>0 vs ColQwen2-fresh): ~15–25%** (down from the prior
   note's 25–35% — the longdocurl ceiling-straddle is now computed, not guessed). Pooled-or-mmlongdoc-led
   positive: ~35–40%. Every predeclared failure mode is informative but NONE is shippable under the mandate;
   say so before spending.

---

## 1. Mechanism, precisely

### 1.1 What runs, step by step

Per document d (once, amortized over its ~5.7 queries — pin means 5.79/5.55 q/doc):

- **P1 (prefill-once).** Build the doc-only prompt prefix EXACTLY as the cached `full` arm did:
  `kg1_screen.render_context(item, all_pages)` → the docqa template up to (and including) the `\n\nQuestion:`
  boundary is split off; the prefix (system+context: page labels + interleaved page images at per-image pixel
  cap `0.8·65536/n_pages · 28·28` px — the deterministic formula the cached full arm used, a function of
  n_pages only, no OOM-adaptive knobs) is forwarded ONCE under **sdpa** with `use_cache=True`. Retain
  `past_key_values` (DynamicCache). Record `n_ctx`, the per-page visual-token runs
  (`c1_selector.image_token_runs`), and the block partition (§1.3).
- **P2 (per-query preview = the selection readout).** Forward the query suffix (`Question: …` +
  `\n\nAnswer:` preamble, ~20–40 tokens) over the retained cache with attention weights exposed (eager for
  this tiny forward only — (1,32,~30,64K) per layer ≈ 0.4 GB transient, freed per layer by the existing
  hook pattern; the 64K×64K prefill NEVER runs eager). Capture per-layer/head question→context-token
  attention — this is `paq.HookedBackend.query_scores` / `paq_t_readeval.score`'s capture, unchanged except
  n_ctx is now ~64K instead of 6K. **`past.crop(n_ctx)` after every preview** (the transformers-5.x in-place
  mutation fix already applied in `paq_t_readeval.py` BLOCKER-1 — mandatory here, same bug).
- **P3 (select).** Aggregate token scores into page-aligned 64-token blocks (`qselect_kv.chunk_agg` over the
  block spans), then `qselect_kv.select_budget(block_scores, block_tokens, r=0.05)` → keep-set of blocks.
  Budget pool = doc CONTENT tokens only (visual runs + their page-label text). Always-keep (free, reported,
  <1% of ctx): BOS/system preamble, the per-page text scaffold if we opt to pin it (predeclare ONE choice:
  scaffold text IS in the budget pool — it competes like everything else; only BOS/system/template head/tail
  are free), the question suffix, and all generated tokens.
- **P4 (restricted decode).** Build a GATHERED cache containing only {always-keep ∪ selected blocks} in
  original order — keys in a DynamicCache are stored post-RoPE, so gathering is position-exact and
  mathematically identical to masking — then re-forward the question suffix over the gathered cache (so the
  question's own KV is computed attending ONLY to the selection — closes the "question tokens smuggled
  full-context information" leak, §1.5) and `generate` ≤128 new tokens greedy, passing EXPLICIT
  `position_ids`/`cache_position` continuing from the ORIGINAL n_ctx (text tokens: all three M-RoPE
  components = scalar t). Score with `mmlb_scoring.score_item` — identical to every cached arm.
- **P5 (next query).** Crop back / re-gather from the retained full cache. Selection is fully reversible:
  query q_{i+1} selects from the SAME complete cache, independent of q_i. `paqkv_stale` (the isolation
  control) commits ONE gathered subset from the first-M aggregate (`paq.stale_paq` machinery verbatim, on
  block scores) and reuses it for all k queries.

### 1.2 How this differs from page-PAQ, CAPS, and the KV-eviction field

| | selection unit | selector | read path | multi-query | reversible? |
|---|---|---|---|---|---|
| PAQ (ours, confirmed) | page | reader qattn on coarse prefill | RE-RENDER selected pages hi-res, fresh forward | native | across queries, but each read is page-quantized |
| CAPS (ACL'26) | page | separate 2–3B VLM, per-page full-res forward | re-read top pages | concedes it (§4.3, 11.25 s/q) | per query = re-run everything |
| ColQwen2-fresh | page | trained late-interaction index | re-read top pages | index amortizes | page-quantized forever |
| Quest/ArkVale (text) | KV block | key min/max bound vs current query state | decode over retained cache | single-query serving | per decode step |
| SparseVILA / VL-Cache / LOOK-M | visual token | prefill-time pruning | decode over PRUNED cache | single-query | **NO — commit-once** (our confirmatory is the direct argument against this) |
| **PAQ-KV (this note)** | **64-tok page-aligned block** | **reader's own exact question-preview attention over the retained FULL cache** | **decode from the retained cache; no re-read ever** | **prefill-once-ask-many** | **fully, per query, at token granularity** |

Two structural consequences worth stating because they are the paper's mechanism claims: (a) **zero
fragmentation by construction** — every block's K/V was computed with full-document attention during prefill,
so global layout/caption context is baked into the kept blocks (the flip side is an honesty constraint,
§1.5); (b) **coverage cannot be lost** — the cache always contains the whole document, so the "ColQwen2
missed the gold page" failure class (48%/57% of queries at b=5%, §3.2 — where full beats rf by +0.090/+0.144)
is structurally impossible; what remains is whether attention finds it within budget.

### 1.3 Qwen3-VL-8B specifics (config verified from the cached checkpoint) and where they bite

- **Geometry.** Text decoder: 36 layers, 32 Q heads / **8 KV heads (GQA 4:1)**, head_dim 128. KV cost =
  36·2·8·128·2 B = **144 KiB/token bf16 → ≤9.2 GiB per 64K doc**; model ~16 GB; one doc resident at a time
  fits the 96 GB box trivially (multi-doc serving would offload — cite ShadowKV/Kamera, do NOT build).
- **Visual tokens.** patch 16, spatial_merge 2 → one visual token = a 32×32 px cell, emitted in RASTER order
  per page. At the full-arm render (~0.8·65536/n per page: cap ≈ 1298 tok/page longdocurl, 1895 mmlongdoc), a
  page is a ~30–44-token-wide raster. **A 64-token block is therefore a horizontal stripe ≈ 1.5–2 raster rows
  of the page.** For documents this is a feature (stripes align with text lines/table rows) but on
  charts/figures a stripe amputates vertical structure — the CHA/figure stratum is where block granularity
  can lose to whole-page reads. Blocks never cross page boundaries (partition each page's run into ⌈run/64⌉
  blocks; last block short). Block size {32,64,128} is a screen-time ablation; 64 is the predeclared default.
- **Interleaved M-RoPE** (`mrope_interleaved: true`, sections [24,20,20] over the 64 rotary pairs). Two
  implications. (i) For V0 selection: NONE — we read exact post-softmax attention, no key-bound
  approximation, so rotary phase heterogeneity inside blocks is irrelevant. (ii) For decode: cached keys are
  post-rotation, so gathering preserves positions exactly; the ONLY hazard is that new (generated) tokens get
  positions derived from the GATHERED cache length instead of the original stream → wrong rotary phase →
  subtly degraded output that no exception will ever flag. This is the single most dangerous silent-failure
  point in the build and it gets a byte-identity test (§4.2 S1), not an eyeball.
- **DeepStack** (`deepstack_visual_indexes: [8,16,24]`): multi-level ViT features are added into the EARLY
  decoder layers' hidden states at visual-token positions during PREFILL. Because K/V at every layer are
  computed from those (already-injected) hidden states, **the retained cache is downstream of DeepStack —
  block selection over cached K/V sees the multi-scale information for free**, and decode-time tokens are
  text (no new injection). The prior note's fear ("criticality estimated at one layer may miss DeepStack
  levels") applies only to SINGLE-layer readouts: mitigated by predeclaring the readout as (a) all-layer
  mean-agg and (b) the CV-fold expert head, both captured in one pass (they were 0.494→0.500 vs 0.655 recall
  at page level — expert-head is the lever, `paq_t_gate_verdict.json`).
- **GQA + gather representability.** Per-head selection would make the gathered cache ragged across heads
  (not representable in a standard DynamicCache). **V0 therefore uses ONE global per-query selection (same
  keep-set for all layers/heads)** — SnapKV-style globality, Quest-style granularity. Per-layer/per-head
  selection (true Quest) is V1, implemented via additive attention masks instead of gather, and is funded
  ONLY if V0 shows the ceiling transfers but leaves a measurable gap to full (§4.4).
- **The real risk these caveats sink it:** honestly, LOW for correctness (V0's selection path reuses the
  validated readout; decode has a hard identity oracle) but REAL for accuracy: raster-stripe granularity ×
  the coarse (~1.3–1.9K tok/page) render is a double resolution handicap on fine-visual questions relative
  to ColQwen2-fresh, which re-reads its 2–3 pages at native resolution (per-image cap at b=5% ≈ 18.9K
  tokens/page — the cap never binds). Both handicaps are already priced into the `full` ceiling numbers —
  full sees the same render — but they are exactly why full only nets +0.033/+0.068 over rf despite perfect
  coverage, and why selection loss on top of them is unaffordable on longdocurl.

### 1.4 What "matched TOKEN budget" means here (predeclared accounting)

- **Primary operating point:** r = 5% of the doc's OWN content tokens for paqkv (nominal, same convention as
  every cached arm's page budget); ColQwen2-fresh stays the CACHED arm (top-⌈0.05·n⌉ pages re-read hi-res).
  Both are "5% of the document by the method's own unit"; neither is charged for scaffold/question/answer.
- **Realized-token honesty:** rf's realized read tokens are NOT in the cache (vision `realized_tokens`
  counts pages). The screen logs `input_len` (already returned by `kg1_screen.load_reader`'s reader) for
  every rf-replica... rf rows are cached and will NOT be re-run — instead compute rf's realized doc tokens
  OFFLINE from the kept pages' native sizes through the same processor math (CPU, exact), and report
  side-by-side. Sensitivity arm: paqkv@r′ where r′ matches rf's measured mean realized doc-token count per
  cell. If rf realizes MORE than 5%-of-cache tokens (likely: 2.77 pages × native ≳ 3.3K vs 0.05·52K ≈ 2.6K),
  the primary comparison is conservative in our disfavor — the right direction to be wrong in.
- Budget curve r ∈ {2.5, 5, 10}% (matches cached page-budget grid); monotone-approach-to-full is the
  signature of a working selector (the cached paq curve has this shape at page level).

### 1.5 Honesty constraints stated up front (reviewers will find them anyway)

- **"5%" is a decode-attention budget, not an information budget.** Selected blocks' K/V encode full-document
  prefill context (that is the point), and this is the SAME claim semantics as Quest/SnapKV/SparseVILA. The
  paper must say "attends to 5% of the retained cache at decode," never "reads 5% of the document."
- **The question preview attends to the full cache** (it must — that's the selection signal). The DECODE-time
  question KV is recomputed under the restriction (P4), so no full-attention question states leak into
  generation. The un-recomputed variant is an ablation (leak-check), not the method.
- **Masking ≡ gathering for accuracy; neither is a measured speedup.** The efficiency table reports analytic
  per-query costs (preview = one ~30×64K attention pass ≈ one full-cache memory sweep; decode = 128 steps ×
  5% cache) + measured wall-clock of OUR implementation, and concedes that realizing the bandwidth saving
  needs paged/gathered kernels (vLLM/FlashInfer-class engineering we do not do). The accuracy estimand is
  untouched by this.
- **Memory honesty:** 9.2 GiB KV/doc vs ColQwen2's ~12 MB/doc index + resident 2–3 B encoder. PAQ-KV's regime
  claim is the interactive hot-document session (exactly the benchmarks' structure: one doc, ~6 queries), not
  a million-doc corpus. KV quant/offload cited as orthogonal.

---

## 2. Estimand + predeclared WIN BAR

**Estimand.** Multi-query long-document VQA accuracy at matched per-query token budget, where the method may
spend ONE amortized full prefill per document. Population: the FROZEN confirmatory pin (80 docs/cell, 903
vision queries). Reader/scorer/render identical to all cached arms (`kg1_screen` reader, greedy, GEN_MAX_NEW
128, `mmlb_scoring`).

**Primary (the mandate bar, frozen before any GPU):**
`PAQKV_BEATS` iff doc-cluster paired LB95(paqkv − retrieval_fresh) > 0 in **BOTH** cells {longdocurl,
mmlongdoc} at r=5%, with `paq.cluster_lb95` (10k boot, seed 0) on 100%-coverage pairs — cached
`retrieval_fresh` rows from `paq_results.jsonl` are the baseline side; NO re-run of ColQwen2 (also dodges its
IPv4-online processor fetch).

**Coverage + missingness (B-lane review item 4, adopted verbatim):** every pin query must produce a paqkv
answer under the ONE deterministic policy (§1.1 P1 formula; no per-doc tt ladder, no OOM-adaptive budgets).
Any residual missing row is adversarially imputed paqkv=0 / retrieval_fresh=1 INSIDE the bootstrap, and the
verdict must survive. The known-feasible existence proof: the cached `full` arm completed all 160 docs under
the same render policy, and paqkv's decode is strictly cheaper than full's.

**Secondary (reported, not belief):**
- LB95(paqkv − full) per cell — the ceiling-transfer diagnostic. paqkv ≈ full with a failed longdocurl
  primary = `PAQKV_CEILING_REACHED_BAR_MISSED` (honest dead-end under the mandate; NOT shippable as a beat).
- LB95(paqkv − paqkv_stale) both cells — the token-level REVERSIBILITY isolation (extends the page-level
  confirmed result; this is the paper's mechanism spine even if the beat lands).
- LB95(paqkv − paq) and LB95(paqkv − page_attend) — the GRANULARITY isolation (§4.3 arms): same scorer, same
  budget, page-quantized vs block-level. This ablation IS the thesis sentence ("page quantization is the
  binding constraint") made falsifiable.
- vs oracle (gold pages hi-res, cached) — context for the denoising story.
- Budget curve monotonicity; strata: rf-hit/rf-miss (gold recall), commitment-pressure terciles,
  evidence-source (CHA/TAB/IMG vs TXT — `answer_sources` is in the pin), single/cross-page.
- Wrong-query control (F41 discipline): selection under a shuffled query must collapse toward random-block.

**Anti-gaming (B-lane items 2/9, adapted):** ONE deployable configuration frozen at screen exit (readout =
mean-agg or expert-head; block size; r; recompute-question yes) — the confirmatory evaluates exactly one
method once; everything else becomes labeled ablation. Expert-head identity, if used, comes from the existing
gate's held-out-doc CV fold map (`paq_t_readeval.fold_head_map`, drift-asserting) and the claim is scoped
"cross-validated, benchmark-supervised model selection" exactly as the read-eval verdict scopes it; the
fully-clean alternative (head chosen on MP-DocVQA/DUDE dev) is the B-lane's job and can be inherited later.

---

## 3. CPU pricing from caches (computed 2026-07-16, zero GPU) — and the gate it sets

Script: paired complete-case (full+oracle+retrieval_fresh+paq all present) = 903/903 rows at b=0.05;
doc-cluster bootstrap identical to `paq.cluster_lb95`. Reproduce with the snippet archived in §Appendix.

### 3.1 The ceiling vs the baseline (THE numbers this route lives on)

| quantity | longdocurl (463 q / 80 docs) | mmlongdoc (440 q / 80 docs) | pooled eq-cell |
|---|---|---|---|
| full acc | 0.5456 | 0.3965 | — |
| retrieval_fresh acc | 0.5124 | 0.3284 | — |
| oracle acc | 0.6092 | 0.4314 | — |
| paq acc (context) | 0.3855 | 0.2577 | — |
| **full − rf** | **+0.0332 [LB95 −0.001, ub +0.070]** | **+0.0681 [+0.0317, +0.1055]** | +0.0506 [+0.0257, +0.0759] |
| oracle − rf | +0.0968 [+0.0605] | +0.1030 [+0.0682] | +0.0999 [+0.0748] |
| oracle − full | +0.0637 [+0.0316] | +0.0349 [−0.002] | — |
| rf gold-recall@5% | 0.664 | 0.536 | — |

Readings, stated bluntly:
- **mmlongdoc: the ceiling clears the bar with room** (+0.068, LB95 +0.032). A paqkv within ~2–3 pt of full
  very likely clears LB95>0 there.
- **longdocurl: the ceiling STRADDLES the bar** (LB95 −0.001). Matching full is NOT enough; paqkv must be
  ≳ full there. The denoising room is real and largest precisely in this cell (oracle−full +0.064, LB95
  +0.032 — dropping distractor pages is worth points), so a selector that suppresses distractor KV can in
  principle sit between full and oracle. Whether block-level attention selection actually denoises (rather
  than just loses information) is THE empirical question the screen answers; no cached quantity answers it.
- An oracle-TOKEN-selection ceiling is NOT derivable from caches (no token-level gold labels exist); oracle
  pages (hi-res re-read) is the nearest cached proxy and is NOT paqkv's ceiling (different render). Do not
  let anyone quote 0.609/0.431 as paqkv headroom — the honest ceiling band is [full, ~oracle-at-coarse-render],
  the upper end unmeasured.

### 3.2 Mechanism decomposition (why the route is plausible at all)

- **Stratified by rf's gold recall** — full−rf where ColQwen2 MISSES gold: **+0.090** (n=224, longdocurl) /
  **+0.144** (n=250, mmlongdoc); where it HITS: **−0.020** (n=239) / **−0.031** (n=190). Coverage is the
  entire ceiling margin; on the hit-stratum full is (insignificantly) WORSE — distractor harm. paqkv keeps
  the coverage win structurally (cache contains everything) and attacks the hit-stratum deficit with
  selection (that's the denoising claim). Both strata move in paqkv's favor ONLY if selection quality is
  high; if selection is mediocre, paqkv gives back coverage on hard-to-attend gold while not denoising —
  the double-loss scenario.
- **Commitment-pressure terciles** (full−rf): longdocurl +0.007/+0.036/+0.056 low→high; mmlongdoc
  +0.043/+0.046/+0.114. The ceiling margin concentrates where no small committed subset can serve the query
  stream — the same high-pressure regime that carried the page-level reversibility result. Token-level
  reversibility inherits the favorable population.
- **Win/loss texture:** full vs rf = 68W/47L (longdocurl), 75W/37L (mmlongdoc) with ~75% ties — the margin
  is thin and concentrated; doc-cluster CIs are wide. This is why 80 docs/cell can leave a +0.033 margin
  with LB95 at zero.
- **Conversion prior (from the read-eval de-risk):** per-query selection quality converts to accuracy at
  ~±0.2/query (recall-win stratum +0.206, recall-loss −0.249, `paqt_lora_calibration_design_2026-07-16.md`
  §1) — selection differences DO move answers on this reader; page-level netted to parity because wins and
  losses cancelled. Below page, rf cannot contest (it has no sub-page moves), so paqkv's wins don't have a
  symmetric rf counter-stratum — the cancellation structure is broken by construction. This is the best
  argument the route has; it is an argument, not a measurement.

### 3.3 Accounting (cached pin, exact)

- Pages/doc: 45.0 mean (longdocurl, range 25–102) / 36.5 (mmlongdoc, 9–104). target_tokens = 65536 ALL docs.
- Full-render per-page cap: ~1298 / ~1895 tokens; doc content ≈ ≤52K visual tokens + ~0.5K scaffold.
- b=5% pages (rf) = 2.77 / 2.29 pages hi-res. paqkv@5% ≈ 2.6K tokens ≈ ~41 blocks ≈ stripes spread over up
  to ~41 page-rows — the coverage-hedging shape (vs 2–3 whole pages).
- Queries/doc 5.79 / 5.55 → prefill amortization ≈ 64K/5.7 ≈ 11.2K prefill-tokens/query — paqkv does NOT win
  per-query FLOPs vs rf's ~3–8K-token re-read + query-encode; it wins no-second-model / no-index / no-re-read
  latency shape. Keep Sol's cold/warm accounting from the page-level efficiency harness.
- KV: 144 KiB/token → 7.5–9.2 GiB/doc retained (bf16). Largest doc 104 pages ≈ same ≤64K cap. Single-doc
  residency + model ≈ 26 GB peak ≪ 96 GB. No sharding, no offload needed for the eval.

### 3.4 The CPU gate (decided NOW, before any build)

GO to the spike iff ALL of: (a) pooled LB95(full−rf) > 0 → **+0.0257 PASS**; (b) the thin cell's denoising
room LB95(oracle−full) > 0 in that same cell → longdocurl **+0.0316 PASS**; (c) both-cell coverage stratum
positive (full−rf | rf-miss) → **+0.090/+0.144 PASS**. All three hold ⇒ the route is priced BUILDABLE with
the §6 odds. Had (a) or (b) failed there would be no path to the mandate bar and this note would have said
STOP. (This gate is deliberately cheap-to-audit: three numbers, one cached file.)

---

## 4. Build plan (CPU-first; GPU human-gated)

### 4.1 Code: one new file + surgical reuse (do NOT touch frozen artifacts)

**NEW `scripts/paqkv.py`** (~700 lines, pattern-cloned from `paq_t_readeval.py`'s A/B/C phase structure):
- PURE (CPU-selftestable, no torch): `block_partition(runs, block=64)` → page-aligned block spans +
  block_tokens (MECE assertions: blocks tile every visual run exactly, none cross pages);
  `block_scores = Q.chunk_agg(token_scores, block_spans, "mean")`; selection =
  `Q.select_budget(block_scores, block_tokens, r)`; `always_keep_spans(ids, runs)` (BOS/system/template
  head-tail detection by token positions outside visual runs — asserted <1% of ctx); `paqkv_stale` via
  `paq.stale_paq` on block-score vectors; gold-block mapping (a block is gold iff its page is gold →
  page-level `needle_cov` reporting stays comparable to every cached arm); verdict tree (clone
  `paq_t_readeval.classify` with the paqkv verdict names + both-cell floors Q_FLOOR/D_FLOOR) + missingness
  with adversarial-impute-in-bootstrap; selftest covering all of the above + the §2 verdict cases.
- GPU A-phase `--score`: P1 prefill (sdpa) + P2 preview (eager question forward; reuse the
  `paq_kvcrop_diag.py` hook pattern — it is already the minimal clean implementation of
  crop-per-query preview capture) → per-query block scores (all-layer mean + CV-fold expert head), dumped
  with a `scores_fingerprint` (clone).
- GPU B-phase `--read`: gathered-cache restricted decode per (query, arm, r) + per-row flush + fingerprint
  resume + `.smoke`-file isolation (clone BLOCKER-2 discipline).
- CPU C-phase `--verdict`: paired vs cached `paq_results.jsonl` rows (rf/full/oracle/paq at b=5%),
  per-cell + pooled `cluster_lb95`, strata, budget curve, missingness table.

**REUSED, unmodified:** `paq.cluster_lb95`, `paq.stale_paq`/`minmax`, `paq._load_model_eager` (variant with
sdpa default + `model.set_attn_implementation("eager")` toggle for previews — spike validates the toggle;
fallback = two loads like the page harness), `c1_selector.image_token_runs`, `qselect_kv.select_budget/
chunk_agg/realized_tokens/needle_cov`, `kg1_screen.render_context/load_reader` prompt math (imported, not
copied — prefix/suffix split around the question is new but must reproduce kg1's exact token stream),
`mmlb_scoring`, both frozen pins, cached `paq_results.jsonl`. **No new ColQwen2 computation anywhere.**

### 4.2 GPU spike (0.5–1 day, ≤3 docs, gate before ANY screen spend)

- **S1 — identity test (the go/no-go):** prefill doc-only prefix, gather 100% of blocks (i.e. everything),
  decode → generated text must be IDENTICAL to the vanilla one-shot full-prompt decode for the same
  (doc, query), and logits within bf16 tolerance at each step. This single test pins: prefix/suffix token
  split, gather mechanics, M-RoPE `position_ids`/`cache_position` continuation, DeepStack irrelevance at
  decode, cache crop hygiene. If S1 cannot be made to pass in ~2 days of effort, STOP and report — do not
  "approximately pass" it.
- **S2 — readout sanity at 64K:** per-query block scores on 2 docs; page-aggregate them and check rank
  correlation with the same queries' cached tt=6000 page scores (`paq_t_gate_scores.json`); wrong-query
  control must change selections (Jaccard ≪ 1); eager-preview memory headroom measured.
- **S3 — envelope:** biggest doc (104 pages): prefill wall-clock, peak mem, cache bytes; decode tokens/s
  gathered vs full. Numbers go straight into the efficiency table.

### 4.3 Screen (~1 GPU-day, FROZEN screen pin b194ed84: 30 docs/cell, 321 q — cached baseline rows exist for
all of it since screen ⊂ confirm)

Arms per query: `paqkv@{2.5,5,10}%`, `paqkv_stale@5%`, `random_block@5%` (3 seeds), `wrongq@5%`,
`page_attend@5%` (same qattn scores aggregated per page, top-b pages ATTENDED in-cache at matched tokens —
the granularity isolation), optional `noreq@5%` (question-KV not recomputed — leak ablation). ≈ 8 reads ×
321 q ≈ 2.6K short decodes + 60 prefills.

**Screen gates (frozen before the run):**
- G-A (ceiling transfer): per-cell mean(paqkv@5%) ≥ mean(full) − 0.02 on the screen pairs.
- G-B (bar trajectory): pooled LB95(paqkv − rf) > 0 on screen n (per-cell CIs will be wide at 30 docs; pooled
  is the honest screen statistic; per-cell is the confirmatory's job).
- **G-B-long [MANDATE GUARD, codex BC-review C2 — added 2026-07-16]:** because the mandate needs BOTH cells and
  longdocurl requires DENOISING ABOVE full (full−rf LB95=−0.001 there; the win must come from oracle−full room
  +0.064/LB95+0.032), the screen must show a longdocurl-specific positive TRAJECTORY, else STOP before
  confirmatory: require per-cell longdocurl point-delta(paqkv − full) ≥ 0 AND point-delta(paqkv − rf) ≥ +0.02 on
  the screen pairs (a denoise-above-full proxy; per-cell LB95>0 is under-powered at 30 docs but the sign+margin
  must be there). Pooled-only G-B can pass on mmlongdoc strength while longdocurl is dead-on-arrival — this guard
  prevents spending confirmatory GPU on a path that can never satisfy the two-cell mandate.
- G-C (mechanism): LB95(paqkv − random_block) > 0 AND wrongq collapses (paqkv − wrongq LB95 > 0) AND
  paqkv ≥ page_attend (granularity actually pays; if page_attend ≈ paqkv, the win — if any — is
  "attend-don't-re-read," a different, weaker paper).
- G-D: budget curve monotone toward full.
Any G-A/G-B/G-B-long fail → STOP; the residual is a negative-result section, not a submission (mandate forbids it).
G-C page_attend-parity → re-scope claim before confirmatory or stop.

### 4.4 Confirmatory (only on full screen pass; ~1.5–2 GPU-days)

Freeze `paqkv_frozen_meta.json` (ONE config from the screen: readout, block=64, r=5%, recompute-question,
seeds) + chmod 444 + sha, GPU-smoke the full path (the falsy-0.0 and crop-pollution lessons both came from
smokes), run the 80-doc pin (903 q × {paqkv@3r, paqkv_stale, random_block, wrongq, page_attend} ≈ 6.3K
decodes + 160 prefills), verdict per §2, then MANDATORY cross-family result review (Sol + codex) before
belief — same as every believed result in this program. V1 (per-layer/head masked Quest-dynamic) is funded
only if confirmatory shows paqkv < full with the bar missed narrowly — i.e. selection quality, not the
ceiling, is binding.

---

## 5. Novelty framing (honest)

**The claim nobody owns:** *on long multi-page documents in the multi-query regime, per-query REVERSIBLE
token-block re-selection over a once-retained full-document multimodal KV cache beats a SOTA page-level
visual retriever at matched per-query token budget — page quantization, not selection quality, is the
binding constraint.* Support: CAPS names sub-page selection its open problem (L2 verbatim) and concedes the
multi-query regime (§4.3); the Oct-2025 doc-RAG survey contains no reader-internal region/token selection
and no matched-budget region-vs-page comparison; RegionRAG (trained retriever-side, long-doc QA unreported),
Snappy (localization only, flags exactly this missing eval), VRAG-RL/Doc-V* (trained agents, unmatched
budgets) all miss ≥2 coordinates (mapped in `fable_paq_caps_extensions_2026-07-15.md` §2).

**Where a reviewer attacks, and the answers we actually have:**
1. *"Quest/ArkVale/SparseVILA already do query-aware KV selection — this is a port."* True at mechanism
   level. The defensible deltas: (i) evaluation against a DEPLOYABLE retrieval pipeline on accuracy (no KV
   paper compares to ColPali-class retrieval on MMLongBench/LongDocURL — they compare to their own full
   model); (ii) reversibility ISOLATED by paqkv_stale (extends our page-level confirmatory — a mechanism
   result we own end-to-end); (iii) the multi-query amortized accounting that makes full-prefill rational;
   (iv) the granularity ablation (page_attend vs blocks, same scorer/budget). If the beat lands, the paper
   is a method paper with a mechanism spine; if only (ii)+(iv) land, it is a boundary paper and the mandate
   says do not ship it — no amount of framing changes that.
2. *"Is multimodal below-page genuinely new?"* SparseVILA is the near-neighbor and MUST be re-verified
   against its published tables before any submission (its abstract claims doc-understanding accuracy
   gains; if its evals include MMLongBench-class long docs vs a retrieval baseline, claim (i) shrinks to
   the reversibility+regime deltas). VL-Cache/LOOK-M/MEDA are commit-once — our confirmatory is the direct
   counter-evidence to that whole class and we should say so loudly.
3. *"Matched budget is unfair — ColQwen2 reads at native res, you attend a coarse render."* Correct, and it
   is unfair AGAINST us; the render handicap is inside our ceiling. Report the realized-token table (§1.4)
   and the r′ sensitivity arm. The reverse attack ("your cache saw the full doc once") is answered by the
   claim semantics in §1.5 — decode-attention budget, the field's standard for this method class — plus the
   amortized prefill honestly charged in the efficiency table.
4. *"ColQwen3/ColModernVBERT moved the bar."* Same answer as the page-level program: the claim is
   mechanism/regime vs the page-quantized class, instantiated on the strongest widely-used member; a
   footnote acknowledges successors.

---

## 6. Honest odds + the top three risks

Decomposition (each estimated against the evidence named):
- P(spike lands: S1 identity + S2 readout at 64K) ≈ **0.8** — plumbing with a hard oracle; V0 removed the
  Quest-bound/M-RoPE approximation entirely; residual risk is transformers-guts friction (M-RoPE position
  continuation for gathered caches, attn-implementation toggling).
- P(G-A: selection loss ≤2 pt from full, both cells | spike) ≈ **0.45** — Quest holds accuracy at ~1/16
  budget in TEXT; here 1/20 budget, raster-stripe blocks, coarse render, 33% cross-page questions
  (Quest-family's known weak stratum), and a global (not per-head) selection. The ±0.2/query conversion
  evidence cuts both ways.
- P(longdocurl bar: paqkv ≳ full there, i.e. real denoising | G-A) ≈ **0.45–0.5** — oracle−full +0.064
  (LB95 +0.032) says the room exists; nothing yet says block selection captures it; mmlongdoc clears on
  ceiling-transfer alone with ~0.8 given G-A.
- **Net clean mandate win (both-cell LB95>0): ~15–25%.** Pooled-positive or mmlongdoc-led (not the mandate
  bar): ~35–40%. These are LOWER than the extensions note's 25–35% because §3.1 replaced a guessed margin
  with a computed straddle. Anyone selling this above 1-in-3 is ignoring the longdocurl number.

**Top risks, ranked:**
1. **The longdocurl ceiling-straddle (computed, not speculative).** full−rf LB95 = −0.001 at 80 docs. Even a
   PERFECT selector that exactly matches full fails the bar there; the win needs denoising above full in the
   cell where full's margin is thinnest. Mitigation is honesty, not engineering: the verdict tree contains
   `PAQKV_CEILING_REACHED_BAR_MISSED` and the screen G-B gate stops the spend early if the trajectory is
   parity-shaped.
2. **Conversion failure below page.** Page-level taught us selection quality converts at ±0.2/query yet
   nets to parity through win/loss cancellation; token-level breaks rf's counter-stratum by construction,
   but introduces its own loss channel: stripes from a 1.3–1.9K-tok/page render can under-resolve exactly
   the fine-visual evidence (CHA/TAB/figure strata) that rf's native-res 2–3 pages nail — the rf-hit stratum
   where full already loses −0.02/−0.03. If paqkv's losses concentrate there, the screen's evidence-source
   strata will show it; predeclared, reported, and fatal if large.
3. **Silent M-RoPE/DeepStack/positions wrongness.** The failure mode is not a crash but a quietly-degraded
   decode (wrong rotary continuation, question-KV recompute mistakes, crop-pollution regressions — the
   program has hit the in-place-cache bug TWICE). Countermeasures are all hard oracles: S1 byte-identity,
   `past.crop` after every preview, the leak ablation, and the standing rule — GPU-smoke the full path and
   red-team the RESULT (wrong-query control in the primary run, not just the spike).

Also carried, sub-risk weight: benchmark-supervised readout selection (scoped claim or B-lane off-benchmark
inheritance, §2); SparseVILA table verification before submission (§5.2); efficiency-claim discipline (§1.5);
org spend — the screen answers G-A/G-B/G-C in ONE GPU-day because every baseline it needs is already cached.

---

## 7. Discipline checklist inherited from the B-lane review (§8 of the sibling note), mapped to this design

| B-lane blocker | E2 disposition |
|---|---|
| off-benchmark provenance (MoLoRAG leak) | E2 is training-free; no training data exists. Readout-head choice = CV-fold map or all-layer mean; claim scoped accordingly (§2). |
| select everything externally | ONE frozen config out of the screen; confirmatory touched once (§4.4). |
| fresh holdout | Not available for the paired design (baseline rows exist only on the pin); mitigate by (a) the pin was frozen BEFORE this route existed, (b) screen⊂confirm ordering, (c) cross-family review of the result. Flag to reviewers proactively. |
| 100% coverage + one deterministic policy | §2; the full arm proves the policy completes on all 160 docs. |
| packed-context train/infer match | N/A (no training); the analog — prompt-identity between prefill and the cached full arm — is enforced by S1. |
| invariance test | S1 byte-identity (gather-all ≡ vanilla). |
| measured-deployment novelty | efficiency table: prefill amortization, KV bytes, preview/decode costs, vs CAPS's 11.25 s/q and ColQwen2's index+encode (§1.5, §3.3). |
| anti-gaming | one config, all seeds reported, no optional primary components (§2). |

---

## Appendix — provenance of every number used

- `research/paq_results.jsonl` (903 vision rows, confirmatory v3, commit b653e85 era): all §3 numbers;
  paired complete-case = 903/903 for {full, oracle, retrieval_fresh, paq} at b="0.05".
- `research/paq_verdict.json`: page-level reversibility (paq−paq_stale +0.184/+0.126; paq−best_static
  +0.045/+0.063). `research/paq_frozen_meta.json`: pins + gate provenance.
- `research/paq_t_readeval_combined_verdict.json`: PAQ-T parity (Δ+0.0058 LB95 −0.0178 longdocurl;
  Δ+0.0284 LB95 +0.0008 mmlongdoc; pooled Δ+0.0171 LB95 −0.0004).
- `research/paq_t_gate_verdict.json`: expert-head recall 0.683/0.626 vs ColQwen2-in-harness 0.664/0.536;
  mean-agg 0.494–0.500; picked heads 21_11/21_18; n_layers 36, n_heads 32.
- Qwen3-VL-8B-Instruct `config.json` (HF cache): 36 layers, 8 KV heads, head_dim 128, mrope_interleaved
  [24,20,20], deepstack_visual_indexes [8,16,24], patch 16 / merge 2.
- Pins: `paq_confirm_pin.json` (80 docs/cell; pages 45.0/36.5 mean; target_tokens 65536; 5.79/5.55 q/doc),
  `paq_pinned_subset.json` (30 docs/cell, 164+157 q, sha b194ed84).
- §3 pricing script: scratchpad `e2_pricing.py` (doc-cluster bootstrap identical to `paq.cluster_lb95`,
  10k boot, seed 0); re-run cost ≈ 1 min CPU. Key outputs quoted verbatim in §3 tables.
- KV math: 36 × 2 × 8 × 128 × 2 B = 147,456 B/token; 64K tokens → 9.2 GiB.

## Cross-family review round 2 (codex + Sol, 2026-07-16) — HOLD; folded fixes
Verdict: **HOLD (not kill); authorize ONLY the corrected ≤3-doc identity spike.** Fixes (Sol + codex):
- **[PROGRAM-LEVEL, dominant] SEAL the fresh 73/45 doc set as a ONE-TOUCH joint final test; the 80-doc pin is
  DEVELOPMENT-ONLY for BOTH lanes.** The 30-doc screen ⊂ 80-doc "confirmatory" (adaptive confirmation) → a beat on
  80 is benchmark-adapted. All config/readout/block-shape frozen on dev (30/80-doc pin); ColQwen2 run ONCE on the
  sealed 73/45; both-cell adversarially-imputed doc-cluster LB95>0 there = the ONLY mandate claim.
- **[BLOCKER] S1 correction:** Qwen3-VL text continuation uses the ORIGINAL M-RoPE position incl. `rope_delta`, NOT
  scalar n_ctx (the `past.crop(n_ctx)` page-scoring fix does NOT transfer to gathered-cache decode). Hard go/no-go =
  (a) 100%-gather ≡ vanilla AND (b) noncontiguous 5%-gather ≡ full-cache ADDITIVE MASK over identical positions,
  stepwise-logit equality. KILL C immediately if sparse-gather ≠ full-mask or positions can't be preserved.
- **[BLOCKER] Matched-token honesty:** 5% coarse-cache tokens vs 5% native-res pages is NOT matched-token → either
  impose ONE common absolute resource budget OR relabel the primary comparison "nominal-5%" (not "matched-token").
- **[BLOCKER] Coverage 903/907:** rerun the 4 mi_phone baseline rows or predeclare the pairable universe; missing
  paqkv rows = method 0/baseline 1 IN-CLUSTER before bootstrap.
- **[MAJOR] Raster stripes:** 64-tok block ≈ 1.5–2 rows at coarse render → dangerous for tables/charts (longdocurl
  can't afford loss vs full). Add grid-aware 2-D tiles to DEV comparison; freeze one shape before the sealed eval.
- **[MAJOR] MECE partition; KV = 9.0 GiB (not 9.2).**  Better immediate DECISION bet = C (cheap falsification);
  better MANDATE bet = B (Sol). Shared wall = reader recall→accuracy conversion (C adds a coarse-stripe loss channel).
