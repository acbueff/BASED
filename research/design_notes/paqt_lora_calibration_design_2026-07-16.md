# PAQ-T-LoRA — supervised calibration to convert PARITY → a BEAT vs ColQwen2 (path B)

*Orchestrator (opus-4.8[1m]), 2026-07-16. Human chose PATH B (LoRA calibration) at the post-read-eval fork.
Grounded in: the read-eval result (`paq_t_readeval_combined_verdict.json` = NONINFERIOR/parity), the CPU
de-risk below, and Fable's deep-research `fable_paq_vs_colqwen_2026-07-15.md` §2.1/§7 (CAPS recipe, read in full).*

## 0. Bottom line
PAQ-T (frozen-reader expert-head attention page-selection) is at accuracy PARITY with ColQwen2-fresh, training-free.
A cheap two-step CPU de-risk shows the parity is a **cancellation of complementary selection wins/losses**, and
that selection quality **converts to accuracy at ~±0.2/query**. So a supervised calibration that shifts queries
out of ColQwen2's selection-win bucket is a well-motivated path to a genuine BEAT. We propose a **toggleable LoRA
selection-adapter** on the frozen reader, trained on OFF-benchmark triplets — which ALSO discharges Sol's
"benchmark-supervised head selection" caveat. Honest odds of a clean LB95>0 beat both cells: ~30–40%.

## 1. The de-risk that motivates this (CPU, from caches — no GPU)
Read-eval combined near-full coverage (872 paired q; `paq_t_readeval_recover.py` + `_readeval_acc.jsonl`):
- **Averages (identical b=5%/keeplen):** paq_t recall 0.682/0.625, precision 0.549/0.647 — BOTH strictly > ColQwen2
  (0.656/0.526, 0.521/0.537). Yet accuracy = parity (long +0.006, mmlo +0.028). *First-pass read: "selection not
  the bottleneck." WRONG — it's an averaging artifact.*
- **Stratified by who wins the per-query selection contest (gold recall):**
  | stratum | n | paq_t acc | ColQwen2 acc | Δ |
  |---|---|---|---|---|
  | paq_t recall strictly higher | 141 | 0.350 | 0.144 | **+0.206** |
  | equal recall | 670 | 0.479 | 0.471 | +0.008 |
  | ColQwen2 recall higher | 61 | 0.180 | 0.429 | **−0.249** |
- **Reading of it:** selection CONVERTS to accuracy strongly (~±0.2/query); paq_t & ColQwen2 are COMPLEMENTARY
  selectors; parity = their wins (141) and losses (61) cancel. **Lever for a beat: reduce the 61-query
  ColQwen2-wins-selection bucket (each −0.249) and/or grow the 141 wins — i.e., improve paq_t's gold-recall on the
  queries it currently misses.** This is exactly what CAPS's +10-recall calibration does (their below-baseline
  recall → above); ours starts at parity so a comparable recall lift should push to a clear beat.
- CAVEAT to test: the 61 loss-queries may be ColQwen2's STRUCTURAL strength (surface-similarity retrieval) that
  reader-attention can't recover even trained → §7 risk. Stratify these by evidence-source/cross-page before/after.

## 2. Method — PAQ-T-LoRA (toggleable selection-adapter on the frozen reader)
- **Adapter:** LoRA on the reader's (Qwen3-VL-8B) attention Q/K projections at expert layer(s). **[CANONICAL —
  supersedes any benchmark-picked reference below; codex BC-review B1 + §8 BLOCKER-2]: the expert layer(s)/head(s)
  and ALL hyperparameters are selected on OFF-benchmark dev (MP-DocVQA val) by document — NOT on our benchmarks.
  The clean-recall-gate layer 21 / heads 21_11,21_18 are DIAGNOSTIC/ABLATION ONLY (they were chosen on our gold →
  carrying them into the primary claim leaks).** Rank small (r=8–16). **Enabled ONLY for the scoring forward**
  (question preview over the coarse doc prefill); **DISABLED for the answer-generation read** (full-res selected
  pages) → the reader that ANSWERS is byte-identical to the frozen baseline (Finding-2-immune; single deployed
  model + a small selection adapter). PEFT enable/disable per forward.
- **Amortization preserved:** one coarse prefill per doc (KV cached, LoRA-on); each query is a cheap LoRA-on readout
  over the cached prefill (crop-fixed, KV-pollution-safe). Reading = independent LoRA-off full-res forward. So the
  multi-query "prefill-once, ask-many" architecture is intact — the wedge vs CAPS (separate VLM, per-query full
  re-forward, single-query).
- **Score = calibrated question→page attention:** learned combination over the expert (layer,head) question→page
  attention (the F22/paq_t readout) after the LoRA sharpens Q/K. Optionally a learned per-head temperature/mixture
  on top (tiny). Select top-b (matched budget) + CAPS-style relative filtering (keep s ≥ θ·s_max, θ≈0.3) as an
  ablation (their precision 36.6→50.5).
- **Loss:** contrastive/logistic on gold vs hard-negative pages (τ≈0.1). Hard negs = the model's OWN zero-shot
  top-scoring NON-evidence page in the same doc (self-mined; CAPS recipe). Gradient flows into the LoRA only
  (reader frozen). Cheap (LoRA params only; ~1 GPU-day per CAPS-scale data).

## 3. Novelty wedge vs CAPS (ACL 2026) — argue MECHANISM/REGIME, not leaderboard
CAPS = attention page selector, but a SEPARATE small VLM (Qwen2.5-VL-3B), each page scored independently at full
res, PER QUERY (11.25 s/q; **§4.3 concedes the multi-query regime to embedding methods**), FULL fine-tuning,
single-query. **PAQ-T-LoRA is distinct on:** (1) **multi-query amortization** — one coarse prefill reused across a
doc's queries (CAPS's admitted weakness); (2) **reader-native single-model** — the answering reader IS the selector
(no second model, no multi-vector index); (3) **LoRA selection-adapter** toggled off for reading (reader preserved);
(4) **reversibility** (our confirmed result) rides along. Over-optimism flags (Fable §7): CAPS full-FT'd + full-res
per-page — LoRA-at-coarse-res may not replicate their +10; their baseline was ColPali-3B (weaker than ColQwen2);
their reader was weaker (inflates selection gains). So the beat, if it lands, is argued as amortized+single-model.

## 4. Training data (OFF-benchmark — also discharges Sol's benchmark-supervised caveat)
- Source: **MP-DocVQA + MoLoRAG** gold-evidence-page docQA (public, page-labeled), DISJOINT from
  MMLongBench-Doc/LongDocURL. **MANDATORY: overlap check** (doc-id + near-duplicate hash) vs `paq_confirm_pin.json`
  docs before training. ~6–10k triplets (CAPS scale).
- This makes the ENTIRE selector (adapter) trained off-benchmark, evaluated on our held-out benchmarks → removes the
  "head chosen on the same benchmarks' gold" caveat Sol raised. (The expert-LAYER identity can stay from the recall
  gate; the adapter weights come from off-benchmark data.)

## 5. Eval protocol (reuse frozen read-eval; predeclare bars BEFORE training)
- Arm `paq_t_lora`: score with LoRA-on expert attention → top-b → read LoRA-off (SAME reader/render/scoring as the
  cached ColQwen2 retrieval_fresh). Reuse `paq_t_readeval.py` machinery + the recovery pass for near-full coverage
  (avoid the informative-missingness trap — recover big docs at conservative tt).
- **PRIMARY win bar (a BEAT):** doc-cluster paired LB95(paq_t_lora − retrieval_fresh) > 0 in BOTH cells, near-full
  coverage. Non-inferiority (>−0.03) is the floor; parity-only = B failed to beat.
- **Kill-gate chain (cheap-first, freeze each):**
  (G1) held-out gold-RECALL: does the off-benchmark-trained adapter raise OUR held-out recall LB95 > the current
       zero-shot paq_t recall? (score-only, no reads — cheap). If not → adapter didn't transfer → STOP.
  (G2) the 61-loss-bucket: does the adapter shrink the ColQwen2-recall-higher bucket? (score-only).
  (G3) accuracy read-eval + verdict (full reads) — only if G1/G2 pass.
- Report: per-cell + pooled, 3 seeds, efficiency table (Fable §6: PAQ-T-LoRA vs CAPS multi-query latency; vs
  ColQwen2 index/model footprint), + the reversibility result. Cross-family review the RESULT.

## 6. Build plan (CPU-first, GPU-gated)
1. CPU: data loader + overlap check + triplet builder + contrastive loss + selftests. Freeze bars (this note's §5).
2. GPU-smoke the full train+score+read path on 1–2 docs.
3. **HUMAN GPU GATE:** train LoRA (3 seeds, ~1 GPU-day) → G1/G2 (cheap) → G3 (reads) → verdict → cross-family review.
   No multi-GPU-day spend without the design review (below) clean + human sign-off.

## 7. Risks / honest odds
- The 61 loss-queries may be ColQwen2's structural surface-similarity strength → attention can't recover even
  trained (would cap the beat). Test: stratify the 61 by evidence-source/cross-page.
- LoRA-at-coarse-scoring-res may underperform CAPS's full-res full-FT +10. Mitigation: the res lever (recall gate
  showed res only +0.02-0.03; expert-head is the lever) suggests res isn't the main gap — but calibration at coarse
  res is unproven.
- Novelty-vs-CAPS thin → lean hard on amortization + single-model + reversibility; efficiency table mandatory.
- ColQwen3-4B moving bar → argue mechanism/regime, not leaderboard.
- **Honest odds:** G1 pass ~55%; given G1, G3 beat LB95>0 both cells ~55–65%; net clean beat ~30–40% (Fable's ~20–25%
  nudged up by the de-risk showing strong selection→accuracy conversion + complementarity headroom).

## 8. CROSS-FAMILY DESIGN REVIEW (2026-07-16, codex gpt-5.3-codex-high + Sol gpt-5.6-sol-xhigh, non-MAX) → REVISE/HOLD
Verdicts: codex = conditional-go after 2 blockers; **Sol = REVISE/HOLD — do NOT build as specified.** Converge: B is
the cheapest credible path but the current spec risks a LEAKED / test-adapted "beat" a reviewer rejects. Revised
honest clean-win odds **~15–25%** (Sol) / 20–35% (codex). REQUIRED fixes before any build (fold ALL):

1. **[BLOCKER — data provenance] DROP MoLoRAG.** Its triplets are generated from documents sampled from
   MMLongBench + LongDocURL → NOT off-benchmark; CAPS itself imports MoLoRAG so its +10 is NOT clean OOD evidence
   for our cells. Use **MP-DocVQA train + DUDE train** (genuinely disjoint); perceptual/MinHash-hash EVERY training
   page against the FULL benchmarks (not just the 80-doc pin) and exclude matches.
2. **[BLOCKER — selection leak] Select EVERYTHING externally.** layer, head/mixture, LoRA rank, Q/K targets,
   temperature, θ, checkpoint, seed, scoring resolution — all chosen on off-benchmark dev by document. Benchmark-
   picked layer 21 / heads 21_11,21_18 = ABLATION ONLY (they were chosen on our gold → carrying them in leaks).
   Touch the final benchmarks ONCE.
3. **[BLOCKER — fresh holdout] Reserve a NEW confirmatory doc set.** ~73 LongDocURL + ~45 MMLongDoc docs sit OUTSIDE
   the current 80-doc pin — reserve them as a genuinely-new evaluation set (the pin has been reused across the
   program). Primary beat claim on the fresh set.
4. **[BLOCKER — razor-beat rigor] 100% baseline-pairable coverage + ONE deterministic scoring-resolution policy.**
   No OOM-triggered per-doc tt ladder (changes the method by doc size/hardware — Sol). Any residual missing →
   adversarially impute method=0/baseline=1 and STILL require both-cell LB95>0. (Headroom is thin: moving ALL 61
   loss-queries→tie = only +1.8pp pooled; longdoc needs ~+1.8pp just to reach LB95=0 → the beat needs to GROW wins,
   not just fix losses.)
5. **[MAJOR — training matches inference] Packed-context training.** CAPS trains page triplets independently at full
   res; PAQ-T scores pages JOINTLY inside one coarse packed-doc prefill. Train positives + in-doc hard-negs in the
   SAME packed context, same page-token aggregation + positional regime, else the LoRA learns a different problem.
6. **[MAJOR — invariance] LoRA-off read = a FRESH independent full-res forward; NEVER reuse scoring KV in the read.**
   Add a test: fixed selected pages, LoRA-disabled logits/output == untouched base reader.
7. **[MAJOR — gates] Revise:** G1 = paired doc-cluster recall improvement on EXTERNAL held-out dev, per cell,
   answerable-only + an unanswerable/no-harm check. G2 (loss-bucket) → DIAGNOSTIC only, replaced by signed
   recall-shortfall mass + no-new-loss. G3 = complete-coverage accuracy LB95>0 both cells (fresh set). Add codex's
   causal falsification: cross-fit Δacc ~ Δrecall + controls (query-type/pages/evidence-source), held-out slope > 0.
8. **[MAJOR — novelty] The wedge is ONLY:** (1) packed-doc prefill-once scoring, (2) one backbone adapter-switched
   selector/reader, (3) MEASURED multi-query deployment advantage. Attention-scoring/hard-negs/expert-heads/relative-
   filtering + Q/K-LoRA are all CAPS+PEFT; reversibility does NOT distinguish (CAPS is per-query too). REQUIRES a
   fair CAPS-style per-page scorer baseline + measured latency/memory vs CAPS AND ColQwen, else "CAPS with LoRA".
9. **[MAJOR — anti-gaming] Select ONE deployable adapter on external dev; evaluate ONCE; report all seeds as
   robustness (no best-seed); fixed hparam budget; remove all "optional" primary components before eval.**

### Revised staged sequence (cheapest-first)
(a) Provenance-clean MP-DocVQA+DUDE + external selection harness (CPU).
(b) **Cheapest transfer test:** train a regularized FROZEN per-head MIXTURE on cached external attention features →
    does it lift OUR held-out (external-dev-selected) recall? If not → Q/K LoRA (bigger) unlikely to → STOP/report.
(c) Only then packed-context Q/K LoRA (optionally ColQwen as an off-benchmark training-time TEACHER, single-model
    inference); freeze one adapter; score-only futility gate; complete-coverage read-eval on the FRESH set.
### Revised cost: this is a MULTI-DAY build (external data sourcing + provenance + external-selection + packed-context
training infra + fresh confirmatory set + a fair CAPS baseline + latency/memory), NOT ~1 GPU-day. → HUMAN re-confirm
scope before building (the reviews materially raised B's cost + lowered its odds vs the initial spec).

## Cross-family review round 2 (codex + Sol, 2026-07-16) — HOLD; folded fixes
Verdict: **HOLD; no GPU until the split/provenance/packed-training/final-harness are frozen.** Better MANDATE bet
than C (starts from parity, keeps native-res reading), but:
- **[PROGRAM-LEVEL, dominant] The fresh 73/45 set must NOT be consumed by the transfer gate.** Transfer/selection
  happens on OFF-benchmark dev (MP-DocVQA val, document-disjoint train/dev) + the 80-doc pin as dev; the 73/45 set
  is SEALED for the one-touch joint final eval (shared with C). Using it for the transfer gate = selection-on-test.
- **[BLOCKER] Specify the FINAL mandate-enforcing harness** (not just recall-vs-head transfer): reuse
  paq_t_readeval's doc-cluster bootstrap with missingness INSIDE the bootstrap + adversarial imputation + ONE
  deterministic resolution policy (no OOM ladder).
- **[BLOCKER] pHash alone insufficient provenance** → add OCR/text-MinHash (or source-doc provenance), thresholds
  frozen externally.
- **[MAJOR] Fresh-set power:** exact 433 long-q/73 docs, 244 mmlo-q/45 docs → mmlongdoc BELOW the 250-q floor;
  likely needs a >3–4pt effect to clear LB95 with 45 clusters. Budget for this (may need more fresh mmlo docs or a
  larger-effect target).
- **[MAJOR] Packed-context matching partial:** MP-DocVQA ≤20 pages vs targets up to ~108 → specify the packed
  Q/K-LoRA training procedure + the LoRA-off invariance test concretely.
- **[MAJOR] Anti-gaming contradiction** ("select seed by CV" vs "no best seed") → freeze ONE primary seed/config;
  others = robustness only.
