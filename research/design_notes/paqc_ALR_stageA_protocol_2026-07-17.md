# FROZEN PROTOCOL — PAQ-ALR Stage-A mini screen (train the reader UNDER the mask to beat ColQwen2 on longdocurl)

Frozen by the orchestrator 2026-07-17, authorized by the human ("PAQ-ALR now, mini QLoRA screen, gated +0.03 + fairness
control before ANY full training"). Sources: `paq_longdocurl_training_architecture_extensions_2026-07-17.md` §3 (Sol,
detailed) + `paqc_longdocurl_frontier_extensions_2026-07-17.md` F2 (Fable) + the P0 empirical signal (conversion wall:
page-recall 0.91, block-coverage 0.20). Cross-family (codex) sign-off REQUIRED before training GPU. **Sealed pin
`paqb_fresh_pin.json` UNTOUCHED (held for the strongest config per the human).** Significance instrument = `cluster_lb95`.

## Thesis
longdocurl is CONVERSION-bound (P0-proven): gold pages are selected but the frozen reader cannot convert partial/
fragmented below-page evidence into the answer. Train a small adapter to read the sparse masked interface — WITHOUT
changing the document cache — so PAQ stays prefill-once/ask-many and remains a standalone method (not a ColQwen2 wrapper).

## Architecture (the load-bearing constraint)
- **Suffix-only LoRA**: adapters active ONLY for positions ≥ `ctx_end` (question preview + answer decode). Document-side
  K/V and the vision encoder are FROZEN → the one full-document prefill cache is byte-identical and reusable across
  queries AND across adapter optimizer steps. `q = (W_Q + B_Q A_Q) h` for suffix hidden states only.
- Start rank-16 on `q_proj` + `o_proj`; add MLP adapters ONLY if the conversion screen underfits. Do NOT adapt
  document-side K/V or the vision tower. No gather / no M-RoPE re-index (PAQ's asset preserved).
- **Page anchors** `<page_id>N</page_id>` before each page image, in the always-visible scaffold (training AND eval).

## IDENTITY / INVARIANCE CHECKS — MUST ALL PASS BEFORE ANY TRAINING (cheapest falsification of the whole lane)
[v2: 6–10 added per codex review — the DynamicCache in-place-mutation / cross-query-contamination failure mode.]
1. adapter-OFF decode ≡ current PAQ V0 decode, token-identical.
2. adapter-ON at ZERO init ≡ identity (token-identical to off).
3. 100%-keep (full mask) identity holds with the adapter.
4. cropping the suffix KV back to `ctx_end` restores the reusable document cache exactly.
5. an optimizer step on the adapter does NOT alter the cached document K/V (byte-identical cache before/after).
6. **Cross-query ORDER invariance:** the same query set in a different order yields identical per-query outputs AND an identical document-cache byte-hash.
7. **Per-query RESET integrity:** the same query re-run on the same prefilled cache is bit-identical across repetitions.
8. **No-prefix-write:** after every decode+crop, ALL KV entries with position `< ctx_end` are unchanged by BYTE HASH (not just an endpoint "restored" check).
9. **Position/M-RoPE consistency:** suffix-token positions/M-RoPE indices are invariant to query length/order except the intended suffix extension.
10. **Adapter-state isolation:** eval in strict inference mode (dropout OFF), no adapter/session state carried between queries.
If any fails, the suffix-only-cache-independence premise is broken → STOP and report (do not train).

## Data (off-benchmark, provenance-clean)
- Core: MP-DocVQA + DUDE (matches DocSeeker). Optional table-heavy: ChartQA / FinQA-or-TAT-QA rendered / InfographicVQA;
  synthetic multi-page tables (split header/row-label/value/unit/footnote across blocks/pages). **MoLoRAG BANNED**
  (not off-benchmark — sampled from our benchmarks). 
- **Provenance manifest REQUIRED** [v2: multi-channel per codex — doc-id + OCR-MinHash alone miss near-duplicate
  templates/scans]: decontaminate every training doc against LongDocURL + MMLongBench eval docs on ALL of: (a) doc-id;
  (b) OCR-MinHash AND OCR-shingle similarity; (c) a NON-OCR channel — image perceptual-hash / vision-embedding nearest
  neighbor; (d) source metadata/URL/title collision. Drop any hit on any channel. A FRESH held-out doc split
  (doc-grouped) is reserved; never tuned on.
- Mini-screen size: 2–3K examples, 2 epochs.

## Training masks (curriculum; realized visibility sampled 3–8%)
gold-complete (25%) · gold-fragmented (35%, answer block w/ some headers/captions omitted — matches the P0 partial-
coverage signal) · PAQ-noisy (30%, actual V0 selection, gold inserted early in training) · hard-negative (10%, similar
wrong rows/years/pages) · multi-hop (one hop present, second initially absent). Do NOT overfit exactly 5%.

## ALR supervision
Trace format: `analysis / evidence(page,region,quoted value) / structure(row header,col/year,unit,caption) / reasoning /
answer(normalized)`. Teacher traces from gold + a few same-document distractors, NEVER from eval docs. Also train an
ANSWER-ONLY control (to attribute any gain to internalized ALR vs extra tokens).
Objective: `L = L_gen + λ_loc L_loc + λ_struct L_struct + λ_cons L_cons` (L_gen upweights final-answer tokens; L_loc =
attention→gold KL; L_struct = page/row/col/year/unit/caption/type prediction; L_cons = symmetric KL between two sparse
masks with equivalent evidence). Optional full-context self-distillation KL(p_base(ans|full/gold) || p_adapter(ans|PAQ
mask)). [v2 per codex — L_loc=0.4 over-regularizes attention cosmetics given retrieval-attention ≠ accuracy]: **ANNEAL
the auxiliaries** — start λ_loc low (≈0.1) and ramp to ≤0.4; λ_struct→0.2, λ_cons→0.1. **The PRIMARY pass signal is the
ANSWER-ONLY head accuracy**, not the ALR-trace/attention terms (guards against format-learning masquerading as
conversion). Apply L_cons ONLY to masks that are EXACTLY evidence-equivalent (approximate equivalence enforces false
invariance). Do NOT rely on attention alignment alone (the L21.H18 lesson).

## Hyperparameters (mini screen)
QLoRA 4-bit base, bf16 compute; rank 16, alpha 32, dropout 0.05; `q_proj,o_proj`; AdamW; LR sweep fixed to ≤2 values in
advance; ONE off-benchmark doc-grouped val split; ONE seed for the kill-screen (3 seeds only after graduation).

## STAGE-A GATE (frozen) — GO to a LongDocURL DEV screen ONLY IF ALL hold
1. **Conversion**: restricted-mask, doc-grouped OFF-BENCHMARK val accuracy improves ≥ **+0.03** over the frozen-PAQ baseline.
2. **No collateral on clean reading**: full/gold-evidence accuracy does NOT fall by > 0.01.
3. **Breadth**: table/layout AND multi-page strata BOTH improve.
4. **Transfers to realistic masks**: ≥ 50% of the gain survives when masks come from frozen PAQ V0 (not gold).
5. **FAIRNESS DIFFERENTIAL — QUANTITATIVE (the anti-wrapper gate; codex's single highest-value fix)**: let
   `Δ_paq = acc(adapter, PAQ-mask) − acc(base, PAQ-mask)` and `Δ_col = acc(adapter, ColQwen2-pages) − acc(base,
   ColQwen2-pages)`. The PAQ claim survives ONLY if **`Δ_paq − Δ_col ≥ 0.01` AND a one-sided doc-clustered LB95 of
   `(Δ_paq − Δ_col) > 0`**. "Positive differential" alone is NOT enough. If the gain transfers ~fully to ColQwen2 pages
   → reader-tuning win, NOT a PAQ win → mandate claim FAILS → STOP. **Stage-A GO requires BOTH #1 (conversion lift) AND
   this quantified differential** (a single +0.03 threshold is not transfer-safe on its own).
6. **mmlongdoc NO-REGRESSION — HARD BOUND**: on the frozen mmlongdoc DEV cell, require `acc(adapter) − acc(frozen) ≥
   −0.005` AND doc-cluster `LB95(adapter − frozen) > −0.01`. Fail Stage-A if violated (a longdocurl adapter that erodes
   the confirmed mmlongdoc beat is a net loss).
If ALL clear → LongDocURL DEV screen (freeze checkpoint/prompt/mask recipe/normalizer first), require projected net gain
broad across ≥15 docs, then the full 80-doc `cluster_lb95` vs ColQwen2. Only a config frozen before that bar is eligible
for the (later, human-gated) sealed one-touch. If the gate FAILS → the longdocurl beat is likely out of reach at this
scale → surface to the human (fall back to the honest one-cell paper).

## Discipline
Off-benchmark only; provenance-hashed; one adapter, eval once, seeds fixed (anti-gaming). Orchestrator owns GPU/lock/git/
freeze/monitors; Fable builds; codex reviews the frozen protocol off-meter BEFORE training. Sealed pin never read.
Staged spend: (Phase 1) architecture + identity checks + data/provenance — cheap, no training; (Phase 2) mini training +
Stage-A eval — only after Phase-1 passes AND the protocol review clears. Bring the Stage-A verdict to the human.
