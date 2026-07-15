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
- **Adapter:** LoRA on the reader's (Qwen3-VL-8B) attention Q/K projections at the expert layer(s) identified by the
  clean recall gate (layer 21; heads 21_11/21_18). Rank small (r=8–16). **Enabled ONLY for the scoring forward**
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
