# PAQ-KV cross-reader generality — consolidated results + mechanistic-limitation writeup

**Status:** FORMAL, self-contained. **SEPARATE from the primary manuscript** (`../BASED-PAQ-paper/paq_aaai.tex`) by
explicit human direction (2026-07-23). Nothing here is folded into the manuscript without a further explicit human GO.
This document consolidates the *verified* second-VLM results (InternVL3.5-8B + Qwen2.5-VL-7B), the mechanistic
narrative, the disclosed confounds, and a forward-looking viability assessment of alternative readers. The blow-by-blow
build/audit log lives in `paq_internvl_second_reader_2026-07-22.md`; this is the polished, citeable synthesis.

**One-paragraph summary.** PAQ-KV's headline win is on Qwen3-VL-8B and is real, sealed, and out-of-sample confirmed
(§1). To pre-empt the predictable "single reader" reviewer objection we ran the *full method* (reader-own attention
scoring → own block selection → reversible 4D-masked decode over the reader's own KV cache) on two additional VLMs.
**Neither is a win.** On InternVL3.5-8B (a genuinely different VLM whose LM backbone is Qwen3) the method
**significantly underperforms** the ColQwen2 comparator at matched budget (doc-cluster LB95 = **−0.067 [−0.106,
−0.029]**). On Qwen2.5-VL-7B (same Qwen-VL family, different generation) it is a **statistical dead heat** (delta
**+0.0074**, doc-cluster LB95 **[−0.037, +0.049]**). Together these characterize a **mechanistic boundary**: the
method's advantage tracks *how good the reader's own attention is as a below-page retriever* — strong on Qwen3-VL-8B,
break-even on Qwen2.5-VL-7B, net-losing on InternVL3.5-8B. This is an honest, investigated limitation, not a failure of
the sealed result.

---

## 1. Background — the method, the win, the reviewer risk

**PAQ-KV (the method).** A Qwen-VL reader prefills a full multi-page document once. Per query it computes its OWN
question→context attention (scorer v0 = mean over heads+layers), partitions the retained visual KV into 64-token
stripe blocks, selects the top ~5% by attention score, and decodes the answer under a **reversible 4D
restricted-attention mask** over its own KV cache (non-selected visual columns are masked; the non-visual scaffold is
always kept). It is a **white-box, training-free, single-reader** method: it manipulates the reader's own attention and
KV cache directly.

**The sealed win (mandate MET + confirmed).** On Qwen3-VL-8B, out-of-sample sealed MMLongBench-Doc (45 docs / 244 q):
**paqkv 0.3957 vs ColQwen2 0.3202 = +0.0755, doc-cluster LB95 +0.0290** (`research/paqb_fresh_pin.json`, chmod-444,
UNTOUCHED). This is submission-ready and is not affected by anything in this document.

**The reviewer risk.** The #1 predictable objection is "you only demonstrate this on a single reader (Qwen3-VL-8B) —
is the win a property of the method or of that one model?" This document is the investigation of exactly that question.

## 2. What the method *requires* of a reader (why generality is not automatic)

The port work surfaced the method's hard demands on any candidate reader. These are the load-bearing constraints:

1. **White-box access.** The method reads the reader's own attention weights, edits its KV cache, and injects a custom
   4D attention mask. **Any API/closed-weights model is categorically impossible** (no attention/KV access).
2. **In-line visual tokens in the decoder's self-attention KV.** Blocks are partitions of *visual token positions in
   the self-attention sequence*. A reader that injects vision via **cross-attention** (vision lives outside the
   self-attention KV) has no visual KV blocks to select/mask → the mechanism does not map without a redesign.
3. **A hookable eager attention that exposes 4D `attn_weights`** on the language self-attention layers (for the
   question→context preview) and a **unified 4D additive mask honored by the LM** (for the restricted decode). This is
   the transferability crux; it is *why* InternVL (Qwen3 LM) was portable at all.
4. **Reconstructable, continuable positions** (1-D arange or M-RoPE) and **enough context** to prefill a multi-page
   document. Sub-native context ceilings force a reduced-budget setting (a disclosed confound — see §6).
5. **And — the empirical finding of this whole effort — the reader's own attention must actually be a good below-page
   retriever.** Mechanical portability is necessary but NOT sufficient: InternVL is mechanically portable and still
   loses, because its attention is a poorer block-selector than Qwen3-VL-8B's.

## 3. Reader 1 — InternVL3.5-8B (true cross-family) — VERIFIED SIGNIFICANT NEGATIVE

**Why this reader.** A genuinely different VLM (internvl vision encoder, pixel-shuffle + dynamic tiling, image token
151671, distinct training) whose **LM backbone is Qwen3** — so the 4D-mask machinery transfers (Phase-0 spike PASS),
making a *true cross-family full-method* run feasible. **Honesty caveat:** the shared Qwen3 LM is *why* the KV/mask
transfers; disclose it (not a fully independent architecture).

**Setup.** Reader-own selection; reversible 1-D-arange 4D-masked decode; adaptive TARGET_CTX=36000 tiling (InternVL's
`max_position_embeddings=40960` forces a reduced budget); ColQwen2 comparator at matched per-page resolution. DEV pin
`paq_confirm_pin.json` (80 mmlongdoc docs / 444 q), 5% budget. Full run: **444/444 q, 80 docs, 0 skips, identity PASS**.

| arm (InternVL3.5-8B, 444 q) | mean |
|---|---|
| **paqkv_iv (method, reader-own selection)** | **0.1876** |
| colqwen_iv (comparator) | 0.2542 |
| full_iv (reference) | 0.2637 |
| cached paqkv_8b (same q, cross-reader) | 0.4042 |

- **PRIMARY doc-cluster LB95(paqkv_iv − colqwen_iv) = −0.0666 [−0.1061, −0.0293]** (entire interval < 0), imputed
  identical (0 missing) → verdict **`READER2_NO_TRANSFER`** (a genuine, well-powered NEGATIVE).
- SECONDARY: vs full_iv −0.076 [−0.113, −0.041]. Where full_iv==1 (101 answerable q) the method recovers only **0.529**
  — it loses ~47% of answerable queries to its own 8% selection.
- **VERIFIED GENUINE:** off-meter codex = GENUINE-NEGATIVE on all 5 checks + a CPU sparse-mask audit (block→column
  mapping exact). Not a mapping/harness artifact. (`research/reviews/paq_second_vlm_2026-07-22/codex_internvl_result_verification.txt`.)

**Reading.** On a genuinely cross-family reader, reader-own PAQ-KV significantly underperforms both the comparator and
its own full context at matched budget → the advantage **does not transfer**; InternVL's own attention is a poor
below-page retriever.

## 4. Reader 2 — Qwen2.5-VL-7B (same Qwen-VL family, different generation) — VERIFIED NEAR-ZERO TIE

**Why this reader.** Same Qwen-VL lineage as the 8B (M-RoPE, `get_rope_index`, image token 151655, ctx 128K) → the
audited M-RoPE method in `paqc_spike` runs verbatim (loader swap). An apples-to-apples *within-family* replication.

**Setup.** Identical protocol to the 8B; ColQwen2 comparator via the 8B page-budget protocol. **Confound found + fixed
pre-run:** Qwen2.5-VL's processor ignores per-image `max_pixels` and its ctx limit is 128K, so contexts blew past 128K
(t480 → 262K); fixed by **pre-resizing** each page to the intended `per_img_tokens` budget → controlled ~52K contexts.
Identity gate = teacher-forced **`mask_faithful`** (the criterion that validated the 8B; `single_eq_vanilla` fails only
via the benign `generate` is_causal fastpath kernel, max|Δlogit|=0.0). Full run: **444/444 q, 80 docs, 0 skips, 0
dropped, 0 off-pin, identity PASS**.

| arm (Qwen2.5-VL-7B, 444 q, matched ~52K budget, 5% sel) | mean |
|---|---|
| **paqkv_q25 (method, reader-own selection)** | **0.2698** |
| colqwen_q25 (comparator) | 0.2623 |
| full_q25 (reference) | 0.3237 |
| cached paqkv_8b (same q, cross-reader) | 0.4042 |

- **PRIMARY doc-cluster LB95(paqkv_q25 − colqwen_q25) = −0.037 [−0.037, +0.049], delta = +0.0074**, imputed identical
  → verdict **`READER2_NO_TRANSFER`** by the pre-registered LB95>0 bar, `fragile_to_missingness=False`.
  **⚠️ This is a statistical TIE centered near zero — NOT a negative.** Same label as InternVL, categorically different
  result: "no detectable difference within Qwen2.5-VL," and paqkv is nominally *ahead* by +0.7pp.
- SECONDARY: vs full_q25 −0.054 [−0.087, −0.024] (loses less to selection than InternVL's −0.076). Cross-reader vs
  paqkv_8b −0.134 [−0.176, −0.095] — **CONFOUNDED** by capacity (7B<8B) + reduced budget; secondary only.
- **DIAGNOSTIC (opposite sign to InternVL):** where full_q25==1 (128 answerable q) paqkv recovers **0.703** vs the
  comparator's **0.581** — on Qwen2.5-VL, paqkv's own attention *is* the better below-page retriever. Per-query: wins
  54 / ties 331 / losses 59 (tie-heavy, near-symmetric).
- **Budget fairness:** attended visual tokens — method 2505 (median 2626) vs comparator 3879 (median 2580, max 12540):
  same order, comparator slightly LARGER on the mean → the tie is **conservative for the method**, not inflated.
- **VERIFIED GENUINE:** (a) CPU sparse-mask audit on Qwen2.5-VL geometry = **mapping EXACT** (ALL_BLOCKS→all-true;
  sparse→exactly the right columns; 5% budget held) — closes codex's top residual to the InternVL standard
  (`research/reviews/paq_second_vlm_2026-07-22/qwen25vl_cpu_sparse_mask_audit.py`). (b) off-meter codex =
  **GENUINE-NULL-WITH-CAVEATS**: no implementation defect manufactures the tie; preview reads real question→context
  attention (not KV); teacher-forced gate correct; labeling honest; and the reduced-budget setup is *asymmetrically
  conservative against the method* → true within-family effect ≥ the observed tie
  (`research/reviews/paq_second_vlm_2026-07-22/codex_qwen25vl_result_verification.txt`).

**Reading.** Within the Qwen-VL family at matched budget the method is statistically indistinguishable from the
comparator — it does not clear the "transfers" bar, but it is break-even (not net-losing) and is the better selector on
answerable queries. Since the setup is conservative-against-method, this is a floor.

## 5. The mechanistic finding (the consolidated narrative)

A coherent **generality gradient**, ordered by architectural distance from the reader the method was validated on:

| reader | relationship to Qwen3-VL-8B | LM backbone | doc-cluster LB95(method − comparator) | reading |
|---|---|---|---|---|
| **Qwen3-VL-8B** | native (the sealed reader) | Qwen3-VL | **+0.029** (sealed OOS) / +0.041 (DEV) | **clean WIN** |
| **Qwen2.5-VL-7B** | same family, prior generation | Qwen2.5 | **+0.0074, [−0.037, +0.049]** | **break-even TIE** |
| **InternVL3.5-8B** | cross-family VLM (Qwen3 LM) | Qwen3 | **−0.067, [−0.106, −0.029]** | **net-losing NEGATIVE** |

**Interpretation.** The method's efficacy is not universal; it tracks a *measurable reader property* — the quality of
the reader's own question→context attention as a below-page retriever. Qwen3-VL-8B has it (recovers answerable queries
well at 5%); Qwen2.5-VL-7B partially has it (break-even; recovers 0.70 of answerable); InternVL3.5-8B lacks it here
(recovers 0.53, loses). This **confirms rather than blunts** the "single reader" observation, and reframes it from an
unexamined weakness into an *investigated, characterized boundary condition*.

## 6. Confounds + honesty caveats (must accompany any use of these numbers)

1. **Reduced-budget confound.** Both second readers ran below the native-long 8B budget (InternVL ~36K via 40K ctx
   ceiling; Qwen2.5-VL ~52K via 128K ceiling + processor pre-resize). → **within-reader matched-budget comparisons
   carry the findings; cross-reader-vs-8B comparisons are confounded** (capacity + budget) and are secondary only.
2. **Shared LM family.** InternVL3.5-8B's LM is Qwen3; the KV/attention/mask machinery transfers *because* of that
   shared LM. It is a legitimate cross-*VLM* result but NOT a fully independent LM architecture — disclose it.
3. **Conservative-against-method budget asymmetry (Qwen2.5-VL).** The method downscales all pages in the full-doc
   prefill; the comparator renders its 1–5 kept pages near-native → the comparator gets a slightly larger per-page
   budget. The tie is therefore a floor on the within-family effect.
4. **DEV-pin, not a new sealed claim.** All second-reader numbers are on the DEV pin (`paq_confirm_pin.json`) as a
   generality *control*. The sealed pin is untouched; no new sealed claim is made.

## 7. Forward — viability of ALTERNATIVE readers for PAQ-KV (assessment, 2026-07-23)

Prompted by a suggested-alternatives list. The method's §2 requirements are the filter. **Verified architecture facts:**

| candidate | LM backbone | vision integration | verdict for PAQ-KV | why |
|---|---|---|---|---|
| **Qwen3-VL-4B** | Qwen3-VL | M-RoPE, in-line tokens | ✅ trivial, but **same architecture** | loader swap on the existing 8B harness; a *size ablation*, NOT a cross-arch test. Cheapest possible extra point; would likely reproduce win-ish behavior. Frame honestly. |
| **Molmo-7B-D** | **Qwen2-7B** | CLIP + connector, in-line tokens (LLaVA-style) | ⚠️ feasible, LOW added value | Qwen2 LM ⇒ mask machinery likely transfers (like Qwen2.5-VL); genuinely different training (AI2 PixMo). BUT shares the **Qwen2 LM family** Qwen2.5-VL already covered → another same-family point, not a new family. |
| **MiniCPM-V 4.5 (8B)** | **Qwen3-8B** | SigLIP2 + 3D-Resampler, **heavy token compression** (≈64 tok/image, LLaVA-UHD) | ⚠️ feasible but LOW value + wildcard | Qwen3 LM ⇒ **same LM family InternVL already tested (negative)**. Aggressive visual compression (~64 tok/page) *collapses* the below-page block-selection granularity (5% of ~64 tokens ≈ nothing to select) → likely degrades or invalidates the mechanism's premise. |
| **Llama 3.2 11B Vision** | Llama 3.1 | **CROSS-ATTENTION vision adapter** (vision NOT in the self-attention KV) | ❌ **mechanism does NOT map** | Verified: vision enters via cross-attention layers, not in-line tokens. There are no visual KV blocks in the decoder's self-attention sequence to partition/select/mask (§2.2). Would need a fundamental redesign (masking cross-attention). High risk of INCOMPATIBLE. |
| **PaliGemma-2** | Gemma 2 | SigLIP, **prefix-LM (bidirectional over image+prefix)** | ❌ poor fit + high risk | Prefix-LM bidirectional attention conflicts with the causal restricted-decode assumption; Gemma LM = new port; tuned for short outputs, weak long-doc VQA fit. |
| **o3-mini / Gemini (any) / other API** | closed | closed | ❌ **impossible** | White-box KV/attention/mask access is required (§2.1); an API cannot expose it. Non-starter, full stop. |

**Key synthesis for the decision.** The candidates that are *feasible* (Molmo, MiniCPM-V, Qwen3-VL-4B) **do not add a
new LM family** — they recapitulate InternVL's Qwen3-LM result or Qwen2.5-VL's Qwen2-family result, or are a same-arch
size ablation. The candidates with a *genuinely new LM family* (Llama, PaliGemma) are architecturally incompatible or
high-risk/poor-fit. Proprietary models are impossible. **⇒ The scientific question ("does the win depend on the single
reader?") is already answered by the InternVL + Qwen2.5-VL pair. No additional reader is worth a full port for the
current paper.** If the human nonetheless wants ONE more cheap, honest data point, the ranked order is: **Qwen3-VL-4B**
(trivial, but disclose it is a size ablation) > **Molmo-7B-D** (feasible, most defensible "different model" among
feasible ones, Qwen2-LM caveat) > **MiniCPM-V 4.5** (Qwen3-LM repeat + compression wildcard). Llama/PaliGemma/API: no.

## 8. Recommended manuscript framing (ONLY if the human later GOes — currently OUT of the manuscript)

If folded in later: a tight limitation/analysis paragraph, NOT a headline. State the gradient (§5 table), the
mechanistic reading (efficacy tracks reader-own-attention-as-retriever), and the §6 confounds (reduced budget, shared
LM family, conservative-against-method). Do **not** claim "transfers within family" — Qwen2.5-VL is a tie, so that
would be an overclaim. Honest phrasing: *"reader-own PAQ-KV is a white-box method whose benefit depends on the host
reader's attention being an effective below-page retriever; across two additional VLMs at matched budget it is
break-even (same-family Qwen2.5-VL-7B) to net-losing (cross-family InternVL3.5-8B), which we report as a boundary
condition."* Alternatively (default recommendation) hold this analysis as **rebuttal ammunition** and keep the
submission's clean narrative.

## Provenance / artifacts
- Verdict + data: `research/paq_qwen25vl_verdict.json`, `research/paq_qwen25vl_results.jsonl`;
  `research/paq_internvl_verdict.json`, `research/paq_internvl_results.jsonl`, `research/paq_internvl_diagnostic.json`.
- Identity/freeze (chmod-444 meta): `research/paq_qwen25vl_identity.json`, `research/paq_qwen25vl_tf_audit.json`,
  `research/paq_qwen25vl_frozen_meta.json`; InternVL analogs.
- Verifications: `research/reviews/paq_second_vlm_2026-07-22/{codex_qwen25vl_result_verification.txt,
  codex_internvl_result_verification.txt, qwen25vl_cpu_sparse_mask_audit.py, sol_internvl_harness_review.txt}`.
- Running build/audit log: `research/design_notes/paq_internvl_second_reader_2026-07-22.md`. Decision note:
  `research/design_notes/paq_second_vlm_2026-07-22.md`.
- Sealed pin `research/paqb_fresh_pin.json` (chmod-444, UNTOUCHED). Harnesses: `scripts/paq_qwen25vl_reader.py`,
  `scripts/paq_internvl_reader.py`, `scripts/paqc_spike.py` (audited method — do not edit).

---
# PART 3 — Multi-VLM extension (human-requested 2026-07-23): run PAQ-KV on 4 more readers -> LaTeX companion

**Human directive (2026-07-23):** compose the consolidation as its OWN `.tex` in the manuscript folder
(`../BASED-PAQ-paper/paq_cross_reader_generality.tex`, separate from `paq_aaai.tex`) with tables+results+discussion,
AND run PAQ-KV on {PaliGemma-2, MiniCPM-V-4.5, Molmo-7B-D, Qwen3-VL-4B}, compiling all into that tex. Team decides
manuscript inclusion later. LaTeX companion built + compiles clean (AAAI class + tectonic shim, 4pp).

**Env survey (transformers 5.5.4):** Qwen3-VL-4B + PaliGemma-2 = NATIVE classes; Molmo-7B-D + MiniCPM-V-4.5 =
`trust_remote_code` (custom attention). "LM backbone = QwenN" only guarantees the 4D-mask machinery transfers for
NATIVE classes that delegate to a native decoder (as InternVL did); custom-attention models must be spike-verified.

## Qwen3-VL-4B — DONE, VERIFIED = NEAR-WIN (method holds at 4B; same architecture, matched budget)
Harness `scripts/paq_qwen3vl4b_reader.py` = faithful clone of the audited Qwen2.5-VL harness, loader ->
`Qwen3VLForConditionalGeneration`, input-builder delegates to the SEALED `paqc_spike.build_full_inputs` VERBATIM
(native max_pixels; Qwen3-VL ignores max_pixels just like Qwen2.5-VL -> pages render near-native). 262K ctx -> NO
ceiling. Identity PASS (mask_faithful, restrict_changes, 104pp+94pp docs). **VERIFIED CLEAN: all 80 docs' ctx_end are
BYTE-IDENTICAL to the sealed 8B's cached ctx_end -> input construction provably identical to the 8B; only the weights
differ (pure size ablation).** CPU sparse-mask audit (img_tok 151655) already covers this geometry.
- Full run 444/444 q, 80 docs, 0 skip, identity PASS. **paqkv 0.3640 vs colqwen 0.3336 vs full 0.3480; Δ +0.0304,
  doc-cluster LB95 −0.0035 [−0.0035, +0.0648]** -> `READER2_NO_TRANSFER` by the LB95>0 bar but a clear POSITIVE point
  estimate just touching zero = NEAR-WIN. Denoises above its own full (0.364>0.348). Recovery@full==1 (n=137): paqkv
  **0.869** vs comparator **0.720** (strongest below-page selection of any 2nd reader). win/tie/loss 63/336/45.
  Cross-vs-8B −0.040 [−0.071,−0.011] = PURE capacity (budget byte-identical), NOT a budget artifact.
- Verdict `research/paq_qwen3vl4b_verdict.json`; identity `research/paq_qwen3vl4b_identity.json`; frozen meta
  chmod-444. Batched off-meter verify pending (low-risk: verified clone + geometry-match + identity).

## GRADIENT (4 verified readers): 8B WIN (+0.041) -> 4B NEAR-WIN (−0.004) -> Qwen2.5-VL TIE (−0.037) -> InternVL NEG (−0.106)
Boundary is at ARCHITECTURE, not scale: both Qwen3-VL points (win, near-win) hold; same-family Qwen2.5-VL ties;
cross-family InternVL loses. Confirms the mechanistic reading (efficacy tracks reader-own-attention-as-below-page-
retriever). Recovery@answerable ladder: 8B(strong) > 4B 0.869 > Qwen2.5-VL 0.703 > InternVL 0.529.

## Remaining 3 (custom ports; spike-gated) — IN PROGRESS
- **Molmo-7B-D** (Qwen2 LM, remote code): top-level `forward` takes a 4-D `attention_bias` kwarg (direct restricted-
  mask injection) + legacy tuple cache + 1-D positions; SDPA returns no weights -> preview needs q/k-capture. FEASIBLE
  but a genuine custom port. Phase-0 spike dispatched off-meter (codex) `scripts/paq_molmo_spike.py`.
- **MiniCPM-V-4.5** (Qwen3 LM, remote code, 3D-Resampler ~64 tok/img): same LM family as InternVL (neg); heavy visual
  compression likely makes below-page selection near-degenerate. Spike pending.
- **PaliGemma-2** (Gemma-2 LM, native, prefix-LM bidirectional): native class helps mask feasibility, but prefix-LM
  conflicts with the causal restricted-decode + short-output/448px = weak long-doc fit. Spike pending (identity gate
  decides INCOMPATIBLE vs weak).

## Remaining 3 — RESOLVED (human chose "spike both, honest verdicts"): ALL THREE INCOMPATIBLE (distinct reasons)
Phase-0 feasibility probes decided all three at the input/representation level (no full run needed; honors the
"full run only if spike clean+non-degenerate" rule). Pattern: the two 2024/2025 remote-code VLMs won't run under the
pinned transformers 5.5.4; the native one can't represent a multi-page doc.
- **Molmo-7B-D → INCOMPATIBLE (model load, version drift).** Mechanism feasible in principle (forward exposes a 4-D
  `attention_bias` = clean mask-injection point), but `from_pretrained` fails under transformers 5.5.4: cascade of
  tied-weights API mismatches (`all_tied_weights_keys`, `tie_weights(missing_keys=...)`). Also needs a `tensorflow`
  stub (its remote code statically imports tf in a dead `resize_method=="tensorflow"` branch; default is torch-bilinear
  → stub at `scratchpad/tf_stub/`, zero env impact). Spike `scripts/paq_molmo_spike.py` (built off-meter, reviewed).
- **MiniCPM-V-4.5 → INCOMPATIBLE (processor, version drift).** Model weights load (with the tied-weights shim), but the
  remote-code PROCESSOR can't build inputs under 5.5.4: expects `tokenizer.im_start_id`, which the current fast
  `TokenizersBackend` doesn't expose. Independently expected-degenerate (3D-Resampler → ~64 tok/page → 5% budget <1
  block/page); Qwen3 LM = InternVL's family (negative).
- **PaliGemma-2 → INCOMPATIBLE (representation, not version).** Loads natively, accepts multi-image (1024 tok/page).
  But Gemma-2 ctx ≈8192 (4096 sliding window) × FIXED 1024 tok/page (no dynamic budget) → caps a doc at ~7 pages;
  study docs are 17–104pp (median ~32) → the doc doesn't fit → "prefill whole doc once" premise fails. Plus prefix-LM
  + short-output tuning.

## FINAL STUDY STATE (all in `../BASED-PAQ-paper/paq_cross_reader_generality.tex`, compiles clean, ~4pp)
4-reader gradient (WIN 8B → NEAR-WIN 4B → TIE Qwen2.5-VL → NEG InternVL) + 3 honest INCOMPATIBLE. Numbers cross-checked
vs verdict JSONs (exact). Takeaway added: method's practical envelope needs (i) a version-current impl w/ hookable
attention + honored additive mask, AND (ii) enough ctx + dynamic per-page budget to prefill a multi-page doc; only the
Qwen-VL family + InternVL3.5 satisfy both among readers tried. Boundary is architecture (not scale) + engineering.
