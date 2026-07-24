# PAQ-KV second reader — InternVL3.5-8B cross-family full-method port (RUNNING LOG)

**Purpose.** Dedicated, continuously-updated documentation for the second-VLM effort the human authorized on
2026-07-22 (**Option C** in `paq_second_vlm_2026-07-22.md §8.5`). **This doc stays SEPARATE from the manuscript.**
Results are folded into `../BASED-PAQ-paper/paq_aaai.tex` ONLY after analysis + a human GO. Append every phase's
result here as it lands; never overwrite prior entries.

**Mandate for this effort (from the decision note + red-team):** a *true cross-family full-method* run — InternVL
produces its OWN question→content attention scores, selects its OWN blocks, and decodes under the reversible 4D
restricted-attention mask over its OWN retained KV cache. Reader-own selection is non-negotiable (Sol #1: the
banked-8B-selection harness is only a *selection-transfer* control, not the method). Sol reviewer value: **8/10** iff
this is genuine full-method + audited; a selection-only or overclaimed result is worth less and risks credibility.

**Guardrails (inherited).** Sealed pin `paqb_fresh_pin.json` UNTOUCHED; DEV-pin generality control (NOT a new sealed
claim); freeze the bar before GPU; doc-cluster `paq.cluster_lb95`; adversarial worst-case imputation that BINDS;
identity audit (all-true-mask == native) MUST pass before any number is trusted; a null is reported honestly (an
identity/port failure = implementation incompatibility; a negative = "did not replicate on InternVL"; neither = "the
win is reader-specific"). NON-MAX for all cursor-agent. Economize (off-meter for mechanical build).

---

## Reader facts (verified CPU-only, transformers 5.5.4) — 2026-07-22
- **`OpenGVLab/InternVL3_5-8B-HF`**, cached, class `InternVLForConditionalGeneration`, model_type `internvl`.
- **Text backbone = `Qwen3ForCausalLM`** (`text_config.model_type: qwen3`), `rope_scaling: None`, `rope_theta 1e6`,
  `max_position_embeddings 40960`. → **standard 1-D RoPE**, positions passed as `position_ids` (arange), **no
  `get_rope_index`, no M-RoPE**.
- **Vision** = `internvl_vision` encoder; integration = pixel-shuffle + **dynamic tiling** (`GotOcr2ImageProcessor`,
  `crop_to_patches`, `min/max_patches`). **image_token_id = 151671** (`<IMG_CONTEXT>`); tokenizer = `Qwen2Tokenizer`.
- **Consequence (de-risks the port):** because the LM is Qwen3, the transformers unified masking (`masking_utils`)
  lives in the Qwen3 text model that the InternVL wrapper delegates to → a **custom 4D additive `attention_mask` is
  very likely honored** (confirm via the identity audit). Positions are *simpler* than Qwen-VL (1-D arange).
- **HONESTY CAVEAT for the paper (must state):** InternVL3.5-8B is a genuinely different **VLM** (vision encoder,
  pixel-shuffle/tiling integration, image token, training) but shares a **Qwen3 LM backbone** with Qwen3-VL-8B. This
  is *why* the KV/attention/mask machinery transfers. It is a legitimate cross-VLM-family result, but the shared LM
  family must be disclosed — do NOT claim a fully independent architecture.
- **Load mode:** cached → offline OK (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1` + IPv4). NOT the
  ColQwen2 online exception. Weights ≈ 16–20 GiB bf16, comfortable on 96 GB.

## Port surface (what must change vs the Qwen3-VL method in `paqc_spike.py`)
| Component | Qwen3-VL-8B | InternVL3.5-8B port |
|---|---|---|
| model class / load | `Qwen3VLForConditionalGeneration`, sdpa | `InternVLForConditionalGeneration`, sdpa |
| positions | `model.model.get_rope_index` → (3,1,T) M-RoPE | `arange(T)` → (1,T) or (T,) 1-D; verify vs model default |
| `restricted_decode` pos-continuation | `pos3 = full_pos[...,-1]+1` (3-D) | 1-D `+1` continuation |
| 4D additive mask | honored (Qwen3-VL masking_utils) | **confirm honored** (Qwen3 LM masking_utils) — identity audit |
| `build_full_inputs` | Qwen proc `max_pixels` | InternVL proc: tiling; chat template; count visual tokens/page |
| stripe/blocks (`image_token_runs`, `stripe_blocks`) | runs of img-token 151655 | runs of img-token **151671** — logic transfers |
| attention preview (`preview_tok_scores`, eager hooks) | Qwen3-VL text attn | Qwen3 attn inside `model.language_model` — hookable |
| reader-own selection | 8B previews+selects | **InternVL previews+selects (framing-B requirement)** |
| comparator arm (`colqwen_r2`) | cached ColQwen2 pages → `_gen_read` (Qwen) | cached ColQwen2 pages → InternVL fresh read (matched page budget) |

---

## PHASE LOG

### Phase 0 — feasibility spike (identity-audit-first) — IN PROGRESS 2026-07-22
Goal: cheapest-decisive go/no-go on framing B BEFORE the full port. Probe on a minimal real input (1 page image +
short question), no MMLongBench pipeline needed:
1. **Positions**: does explicit `position_ids = arange(T)` reproduce the model's default forward? (→ confirms 1-D.)
2. **4D-mask honored (crux)**: (a) all-true 4D additive mask over [context | causal suffix] reproduces native
   `generate(do_sample=False)` token-for-token; (b) a restrictive 4D mask *changes* the output (mask not ignored).
3. **Attention preview**: eager hooks on `language_model` self-attn fire and expose question→context attention.
GATE: all pass → commit to the full port (Phases 1–4). Any fail → escalate to human (may need a monkey-patch or be
infeasible) before spending days.

**RESULT — GATE PASS (all 4 tests) — 2026-07-22.** `research/paq_internvl_spike.{json,log}`; `scripts/paq_internvl_spike.py`.
| Test | Result | Evidence |
|---|---|---|
| T1 positions (arange==default) | **PASS** | argmax 785==785 → 1-D positions correct; **no M-RoPE needed** |
| T2a all-true 4D mask == native | **PASS** | token-for-token: *"…ruins of an ancient stone structure perched atop a rocky hill under a clear blue"* (identical) |
| T2b restrictive mask changes output | **PASS** | blocked 1792 img cols (kept 4) → hallucinates *"a person in a red shirt…whiteboard"* → mask gates attention AND model relies on visual KV |
| T3 preview hooks fire + non-degenerate | **PASS** | 36/36 layers, score_len 1796==ctx_end, stats min 4e-6 / max 0.515 / stdev 0.0122 |

Confirmed: **the de-risking hypothesis holds empirically** — because the LM is Qwen3, the custom 4D additive mask is
honored and the restricted-decode mechanism reproduces native decoding; reader-own attention scoring works. Load 8.2s,
weights **16.5 GiB**, comfortable on 96 GB. GPU + lock clean after.

**Tiling geometry (for the port):** InternVL renders a page into `n_tiles × 256` visual tokens (448²-px tiles;
448/14/2 = 16, 16²=256/tile). The probe image → **7 tiles → 1792 tokens**, `pixel_values` shape `[7,3,448,448]`, one
image-token run. So a "page" = one image run of `n_tiles×256` tokens; `stripe_blocks` over that run transfers.
`image_token_id = 151671`. → the input-budget policy (Phase 1) controls tiles/page to keep total context in the
~64–92K regime; the matched 5% is relative (blocks attended vs pages read), realized fractions recorded.

→ **DECISION: proceed to the full port (Phases 1–4).** Reader-own selection + reversible 4D masked decode on InternVL
is viable. No monkey-patch needed.

---

### Phase 1 — pre-registration (frozen bar + design decisions) — 2026-07-22
**⚠️ NEW CONSTRAINT discovered: InternVL3.5-8B `max_position_embeddings = 40960` (HARD).** The Qwen3-VL-8B run used
~64–92K contexts; InternVL cannot. → **Design decision (mine, documented):** render the SAME page sets within a
**TARGET_CTX = 36000**-token budget (coarser per-page tiling), disclosed as a reduced-resolution setting. The matched
5% is *relative* (blocks attended vs pages read); realized fractions recorded. Fair because both arms use the same
InternVL rendering; it is InternVL's native capacity. **Budget policy:** `tiles_per_page = clamp(round((0.85·36000/256)
/ n_pages), 1, 12)` (analog of the 8B's `per_img_tokens = max(64, 0.8·target // n_img)`); 110-page cap × 256 = 28160
< 40960 so 1 tile/page always fits; a doc that still overflows → recorded `skip: ctx-overflow`, never a crash.

**Pre-registered experiment (framing B, reader-own selection):** on the DEV pin (`paq_confirm_pin.json`, 80 mmlongdoc
docs / 444 q), InternVL prefills each doc ONCE, then per query computes its OWN question→context attention (v0 = mean
over all heads+layers), selects top-5% stripe-64 blocks, and decodes under the reversible 4D restricted-attention mask
over its own retained cache.
- **PRIMARY BAR:** doc-cluster `LB95(paqkv_iv − colqwen_iv) > 0` (`paq.cluster_lb95`, seed 0, n_boot 10000).
- **BINDING adversarial** (fixes §8.4 #2): impute every missing pin query in its doc cluster (method 0 / comparator
  1), recompute the doc-cluster LB95; verdict READER2_TRANSFERS iff n_paired≥300 AND n_docs≥60 AND complete-case
  LB95>0 AND (0 missing OR imputed-LB95>0). A mean-delta flag is NOT sufficient.
- **IDENTITY GATE (fixes §8.4 #1):** an audit (all-true 4D mask == native, token-for-token, AND chunked == single)
  on ≥2 docs incl. ≥1 with n_pages≥30 must PASS + be bound to reader+code-hash; the verdict refuses without it.
- **Comparator:** cached ColQwen2 per-page scores (`paq_retrieval_scores.json`, NO new ColQwen2 runs) → top-5% pages
  → InternVL fresh read (matched page budget).
- **STOP:** LB95≤0 → READER2_NO_TRANSFER; report honestly ("did not replicate on InternVL"); the confirmed 8B beat is
  untouched. Identity FAIL → implementation incompatibility, STOP + escalate.
- **DEV-pin generality control, NOT a new sealed claim.** Sealed pin UNTOUCHED.

**Build dispatched off-meter (codex, NON-MAX, verified maxMode=false ×2)** with a precise spec
(`scratchpad/internvl_port_spec.md`): `scripts/paq_internvl_reader.py` reusing the validated spike primitives + the
pure helpers, implementing the arms + the §8.4-fixed frozen bar/verdict. Orchestrator owns GPU + review + off-meter
verify. `--selftest` (CPU) must pass before any GPU. *(build in progress; result appended next)*

### Phase 2 — port build + review + identity audit — 2026-07-22
**Port built off-meter (codex, NON-MAX):** `scripts/paq_internvl_reader.py` (1204 lines; commit `e863e7c`). Reuses the
validated spike primitives + pure helpers; implements reader-own selection (InternVL previews+selects its own blocks),
1-D-arange 4D-masked restricted decode, adaptive 36K tiling, matched-page ColQwen2 comparator (cached scores, InternVL
fresh read), and the §8.4-fixed frozen bar/verdict (binding adversarial-imputed doc-cluster LB95 + hard identity gate).

**Orchestrator self-review = FAITHFUL + CORRECT** (read every critical fn): reader-own selection confirmed (decode:895
uses `preview_tok_scores_internvl`, never banked 8B); `restricted_decode_internvl` mirrors the validated spike;
verdict binds on imputed LB95 (not a mean-delta flag) + refuses without a bound identity PASS; CPU `--selftest` passes.
Protected files + sealed pin untouched (git-verified). One honest INTERPRETATION CAVEAT logged: the comparator reads
its 5% pages at higher per-page resolution than the method's full-doc prefill (tiles_doc, often 1/pp at the 40K
limit) — this is *conservative* (helps the comparator, so a positive is robust) and matches the 8B methodology
(fewer pages → higher per-image budget); to disclose.

**IDENTITY AUDIT — PASS** (`research/paq_internvl_identity.json`, GPU): on 2 real long docs the masked decode
reproduces native generation TOKEN-FOR-TOKEN and chunked==single:
| doc | pages | ctx | tiles/pp | chunked==single | single==vanilla |
|---|---|---|---|---|---|
| t480_ug_en | 104 | 28044 | 1 | ✅ "Answer: Left side" | ✅ |
| 52b31374… | 94 | 26106 | 1 | ✅ "Answer: Basic flat & layered maps" | ✅ |
Gate PASS (bound reader+code_hash, 2 rows all-true, ≥30pp doc present). → the mechanism holds on 100+-page docs at
36K incl. multi-chunk prefill.

**MULTI-TILE identity — PASS** (`research/paq_internvl_identity_multitile.json`): doc `2303.05039v2`, 9 pages ×
**13 realized tiles/page** (GotOcr2 adds a global tile beyond the requested 12; the harness derives geometry from the
ACTUAL image-token runs so tile-offset slicing stays correct), ctx 30191, **3 prefill chunks** → chunked==single==
vanilla ("Answer: Purple"). → the multi-tile-per-page + multi-chunk chunked-prefill path is validated. **The
mechanism holds token-for-token across every geometry the full run will hit (1-tile & multi-tile; single & multi-
chunk; 9–104 pages).** `build_inputs_with_budget` also downshifts tiles if a doc would exceed the 40960 ctx limit.

**Off-meter Sol harness review = ADJUST-FIRST** (`research/reviews/paq_second_vlm_2026-07-22/sol_internvl_harness_review.txt`).
Confirmed OK: #1 reader-own selection is genuine (banked 8B only secondary/recorded); #2 positions/masks/crop mirror
the validated spike, identity token-exact. **3 BLOCKING items** (all legitimate — same hardening the sealed harness
got; fix spec archived `internvl_fix_spec.md`, dispatched off-meter to codex):
- **#3 (biggest risk):** comparator re-renders its 5% pages from `keep` alone → up to ~12× the method's per-page
  resolution → breaks matched-budget + makes a null uninterpretable. FIX A: render comparator at `tiles_override=
  tiles_doc`, assert per-page tile counts match, log both arms' realized budgets.
- **#4:** decode doesn't hard-gate on a passing identity artifact; "≥2 docs" ≠ ≥2 DISTINCT docs; model revision
  unbound. FIX C/D: decode refuses without a bound identity PASS; ≥2 distinct docs; bind resolved model revision.
- **#5:** preview fails OPEN (silent all-zero scores); rows unbound to a run manifest / unvalidated vs pin; identity/
  coverage failure mislabeled `READER2_NO_TRANSFER`. FIX B/D/E: preview fails CLOSED; per-row run-manifest + on-pin
  `(cell,doc,qi,qid)` validation + max_new consistency; restrictive-mask sensitivity added to the identity audit;
  distinct outcomes **INCOMPATIBLE / INCOMPLETE / READER2_NO_TRANSFER / READER2_TRANSFERS** (a port/coverage failure
  must NOT read as "did not replicate").

**Plan:** codex applies FIX A–E → orchestrator re-reviews → re-run identity audit (code_hash changes; now also checks
restrictive-mask sensitivity + binds model revision) → freeze meta → full arms run (80 docs/444q) → off-meter verify
of the RESULT → analyze → human GO → manuscript.

### Phase 2b — fixes applied + re-reviewed — 2026-07-22 (commit `783e2ab`)
codex (off-meter) applied all FIX A–E; orchestrator re-reviewed every changed function against source:
- **FIX A/B/C/D/E all correct**: comparator renders at `tiles_override=tiles_doc` + logs both budgets; preview raises
  `preview-capture-empty` (fails closed); decode hard-gates on frozen-meta + identity PASS bound to reader/code_hash/
  **model_revision** + run_manifest_sha; identity gate requires ≥2 DISTINCT docs + `restrict_changes_output==True` +
  revision binding; verdict splits **INCOMPATIBLE / INCOMPLETE / READER2_NO_TRANSFER / READER2_TRANSFERS** with
  per-row run-manifest + on-pin `(cell,doc,qi,qid)` validation. CPU `--selftest` extended + passes.
- **⚠️ Orchestrator CAUGHT a real bug in FIX A** (would have silently gutted the comparator): the tile-match check
  compared the comparator's realized tiles to the *scalar* `tiles_doc` (the requested max_patches), but GotOcr2 adds a
  **+1 global tile** (requested 12 → realized 13), so `13 != 12` would mark `colq-tile-mismatch` and **skip the
  comparator for every multi-tile doc** → mass missingness → spurious INCOMPLETE. **Fixed** to compare against the
  METHOD's *realized* per-page counts `tc0` (order-independent sorted-multiset). **Validated CPU-side**: doc
  `2303.05039v2` req 12 / realized 13 → new check MATCH, old check "would WRONGLY SKIP comparator".
- Also reverted codex's out-of-scope edit to `scripts/paq_figs.py` (a paper-figures script, not in the fix spec).

### Phase 2c — hardened re-audit: caught + fixed an over-strict gate — 2026-07-22 (commit after `783e2ab`)
The first hardened re-audit returned **FAIL — but on the gate criterion, not the mechanism.** Raw GPU data (both
docs): chunked==single==vanilla ✅, model_revision bound ✅ (`741a7d03…`), 2 distinct docs ✅. But
`restrict_changes_output`: `52b3137…` = **True** (restrictive mask changed the answer → "Module 1: Basic Wikidata
Querying" ≠ "Basic flat & layered maps") while `t480_ug_en` = **False** — its query is *text-answerable*
("Answer: Left side" unchanged when all image columns are blocked). codex's gate required **ALL** docs to change,
which conflates "the mask gates attention" with "this question needs vision." **Fix:** require **≥1** non-skipped doc
to change (an ignored mask changes *nothing on any doc*, so one positive is conclusive; row 2 provides it, and the
spike's T2b proved gating directly). This *satisfies* Sol's intent ("an ignored sparse mask cannot pass on all-true
identity alone"). Selftest updated (mixed True/False PASSES; all-False FAILS).

### Phase 3 — identity PASS + freeze + smoke + FULL RUN — 2026-07-22 (commit `d720f69`)
- **Identity audit (hardened, corrected gate) = PASS** (`research/paq_internvl_identity.json`): verdict PASS,
  code_hash bound (`b54aec32`) == current file, model_revision bound (`741a7d03…`), 2 distinct docs, both
  chunked==single==vanilla, restrict_changes True on `52b3137…`.
- **Frozen meta** (`research/paq_internvl_frozen_meta.json`, chmod 444): reader + model_revision + `run_manifest_sha`
  `08104e8e…` + code_hashes bound; TARGET_CTX 36000, R 0.05, GEN_MAX_NEW 128. Decode gate binds against these.
- **2-doc decode SMOKE = clean** (`research/paq_internvl_decode_smoke.log`): 13/13 rows paired, **0 skips**;
  comparator NOT spuriously skipped (`colq_tiles=[5]` == method `tiles_doc=5` — matched resolution confirmed at
  runtime, my tile-match fix validated live); arms give real varied scores (0/1/0.333/0.5); **method realized_frac
  ≈ 0.0601** (the paper's nominal-5%/realized-~6% regime); ColQwen2 selects query-specific pages; peak 22.3 GiB,
  ~3.3 s/q.
- **FULL RUN LAUNCHED** (80 docs / 444 q; resume-safe; the 2 smoke docs already done under this manifest).

### Phase 3 RESULT — READER2_NO_TRANSFER (clean, well-powered NEGATIVE) — 2026-07-22 ⚠️ PENDING off-meter verify
**Full run complete: 444/444 q, 80 docs, 0 skips, 0 dropped, 0 off-pin, identity PASS.**
`research/paq_internvl_verdict.json`, `paq_internvl_results.jsonl`, `paq_internvl_diagnostic.json`.

| arm (InternVL, 444 q) | mean |
|---|---|
| **paqkv_iv (method, reader-own sel)** | **0.1876** |
| colqwen_iv (comparator) | 0.2542 |
| full_iv (reference) | 0.2637 |
| cached paqkv_8b (same q) | 0.4042 |

- **PRIMARY: doc-cluster LB95(paqkv_iv − colqwen_iv) = −0.0666 [−0.1061, −0.0293]** (entire interval < 0), imputed
  identical (0 missing). **VERDICT = `READER2_NO_TRANSFER`** (identity PASS + complete coverage → a genuine negative,
  NOT INCOMPATIBLE/INCOMPLETE). Method realized_frac 0.083 (~8%).
- SECONDARY: paqkv_iv vs full_iv **−0.076 [−0.113, −0.041]** (on the 8B, paqkv *matched* full). cross-reader
  paqkv_iv vs paqkv_8b −0.217 (CONFOUNDED by capacity + the reduced 36K/coarse-tiling setting — do NOT lean on it).
- **Diagnostic (why):** where full_iv==1 (101 answerable q) the method recovers only **0.529**; it loses ~47% of
  answerable queries to its 8% selection. Non-degenerate (paqkv wins 40 / ties 325 / loses 79 vs comparator) — the
  mechanism works, but the reader-own selection is net-losing on InternVL.
- **HONEST READING (within-InternVL, matched setting — the clean comparison):** on InternVL3.5-8B, reader-own
  PAQ-KV @~8% significantly underperforms BOTH the ColQwen2 comparator AND its own full context at matched budget →
  **the method's advantage does NOT transfer to InternVL.** Interpretation: InternVL's own attention is a poorer
  block-selector and/or it is more sensitive to sparse-masked KV than Qwen3-VL-8B; consistent with the 8B beat being
  (at least partly) reader-specific. **Caveat:** InternVL is a weaker doc-VQA reader in this reduced-context (36K vs
  64K) setting (full_iv 0.264), so ABSOLUTE numbers aren't comparable to the 8B; the WITHIN-InternVL matched-budget
  comparisons carry the finding.
- **This is the pre-registered STOP branch (honest null), NOT a failure of the confirmed 8B result** (untouched). It
  does NOT blunt the "single reader" reviewer attack — it *confirms* reader-specificity. **Decision-relevant for the
  human** (report as a strengthened limitation / try a different reader e.g. Qwen2.5-VL / drop).
- **✅ VERIFIED GENUINE (off-meter codex + orchestrator CPU audit).**
  `research/reviews/paq_second_vlm_2026-07-22/codex_internvl_result_verification.txt`. codex = **GENUINE-NEGATIVE**
  on all 5 checks (sparse-mask mapped to the right KV columns; the eager hook reads real question→content attention
  weights on Qwen3's `(attn_output, attn_weights)`, not KV; matched 5%-blocks-vs-5%-pages budget legitimate — method
  vis-sel mean 1174 tok vs comparator 1082 tok, same order; no method-arm-specific depressant; `READER2_NO_TRANSFER`
  honest, within-InternVL comparisons are the right primary evidence, cross-reader-8B is confounded). codex's one
  residual (the identity audit tested all-true but not the *sparse* block→column path) was **closed** by a CPU audit
  (`ALL_BLOCKS → allow-vector == [True]*ctx_end` and sparse subsets mask exactly the right columns, on docs with
  5/7/12 tiles/pp incl. the +1-global-tile geometry — **exact**). **The negative is not a mapping/harness artifact.**

**FINDING (final, verified):** On InternVL3.5-8B, reader-own PAQ-KV @~8% significantly UNDERPERFORMS both the
ColQwen2 comparator (**−0.067 [−0.106, −0.029]**) and its own full context (−0.076 [−0.113, −0.041]) at matched
budget → **the method's advantage does NOT transfer to this cross-family reader.** Mechanistic reading: the method's
efficacy depends on the *reader's own attention being a good below-page retriever* — a property Qwen3-VL-8B has and
InternVL3.5-8B lacks here (it recovers only 53% of answerable queries). Honest cross-family null; the confirmed 8B
sealed beat is untouched and unaffected. This *confirms* (does not blunt) the "single reader" limitation.

**→ DECISION FOR THE HUMAN (scope/strategy — routed):** (A) report the InternVL null as a strengthened, mechanistic
limitation (most honest; adds rigor but concedes reader-specificity); (B) try a same-lineage reader (Qwen2.5-VL-7B,
M-RoPE family — more likely to transfer → a "transfers within family, not cross-family" partial-positive story, ~7/10
per Sol; moderate extra work); or (C) drop the second VLM, ship as-is, keep this negative internal (paper submittable
at weak-accept; zero further risk). Orchestrator recommendation pending the human's risk/effort appetite.

**HUMAN DECISION (2026-07-22): (B) — try Qwen2.5-VL-7B first, then decide.** Also asked whether parameter tuning
could get InternVL to beat baselines; orchestrator answer = yes-but-integrity-bounded (budget sweep = legitimate;
scorer/head hunting on the reporting pin = p-hacking per the project's own "DEV-derived = diagnostic only" rule);
human chose Qwen2.5-VL-first (cleanest signal), InternVL budget sweep deferred.

---
# PART 2 — Qwen2.5-VL-7B (same-lineage second reader)

**Why cleaner than InternVL:** Qwen2.5-VL-7B is M-RoPE Qwen-VL (`get_rope_index` (3,1,T), image_token 151655,
14×2=28px/token) with **ctx 128000** → runs at the 8B's native ~64K budget, SAME `build_full_inputs` geometry, **no
reduced-context/tiling confound**. So `paqc_spike`'s original audited M-RoPE method runs VERBATIM (just a loader
swap). This is an apples-to-apples replication of the 8B protocol on a different Qwen-VL generation.

### Phase 0 — feasibility spike = GATE PASS — 2026-07-22 (`scripts/paq_qwen25vl_spike.py`, commit `9e7bbad`)
Reusing `paqc_spike` primitives directly on a Qwen2.5-VL model (doc 2303.05039v2, 9pp → 2508 tok/page, 22.5K ctx):
T1 positions ok (full_pos (3,1,T)); **T2a all-true 4D mask == native token-for-token** ("Blue"); T2b restrict mask
changes output ("Not answerable."); T3 preview hooks non-degenerate. peak 22.5 GiB. → `paqc_spike` M-RoPE works
verbatim on Qwen2.5-VL.

### Phase 1 — harness build (dispatched off-meter to codex) — pending
`scripts/paq_qwen25vl_reader.py`: reuse `paqc_spike` M-RoPE verbatim + copy the hardened §8.4 verdict/gate/provenance
from `paq_internvl_reader.py` + Qwen2.5-VL loader + the EXACT 8B comparator protocol (cached ColQwen2 pages →
`build_full_inputs(keep, target_tokens)` → generate; per_img_tokens scaling as the sealed 8B used — NOT the InternVL
tiles-matching). Full budget (pin target_tokens, single-shot prefill, no tiling/ctx-limit). Identity gate adapted for
single-shot (all-true==native + restrict-changes + ≥2 distinct docs + revision binding; no chunked_eq_single). Spec
`scratchpad/qwen25vl_port_spec.md`. **PRIMARY BAR (pre-registered): doc-cluster LB95(paqkv_q25 − colqwen_q25) > 0 at
5% → replicates within the Qwen-VL family.**

### Phase 1b — ⚠️ CAUGHT a validity bug pre-run: Qwen2.5-VL contexts blew past its 128K limit — 2026-07-23
Built + reviewed (`paq_qwen25vl_reader.py`, reader-own selection confirmed, 8B comparator protocol, verdict keys
consistent, single-shot identity gate correct; reverted codex's REPEAT out-of-scope `paq_figs.py` edit). But the
first identity audit exposed **contexts of 262K / 189K** (t480 104pp → 262263 tok) — **2× over Qwen2.5-VL's 131072
limit** (tokenizer warned `262303 > 131072`) → the full run would be **OOD-invalid** on big docs. The identity "PASS"
there was misleading (mechanism-only at an out-of-range length). **My earlier "no-confound / full 64K" premise was
WRONG:** Qwen2.5-VL ALSO has a context ceiling (128K), AND — verified CPU-side — its processor **IGNORES the
per-image `max_pixels`** via every API path (content dict / `processor_kwargs` / `setattr`), so `build_full_inputs`
rendered every page at native ~2508 tok regardless of budget (docs >~51pp exceed 128K).
**FIX (orchestrator, surgical):** `build_full_inputs_q25` PRE-RESIZES each page image to `per_img_px =
per_img_tokens·28·28`, `per_img_tokens = max(64, 0.8·target//n_pages)` (processor-agnostic; verified the 500-tok/pg
cap holds). Property: total visual ≤ `0.8·target` (~52K @ 65536) for big docs, native for small → **every doc stays
well under 128K**, faithfully reproducing `build_full_inputs`' INTENDED budget. Committed; selftest passes.
**Consequence:** Qwen2.5-VL is NOT confound-free after all — it runs at a controlled ~52K budget (milder than
InternVL's 36K, close to the 8B's 64K nominal, but not identical to whatever the native-long 8B realized). The
within-Qwen2.5-VL matched-budget comparison remains valid; cross-reader-vs-8B stays confounded (documented).
### Phase 1c — identity: `single_eq_vanilla` FAIL → teacher-forced audit = MASK_FAITHFUL → gate corrected — 2026-07-23
Re-audit at the fixed budget: contexts now **in-range (t480 55511, 52b 52813, ~55K)** ✓. But `single_eq_vanilla`
FAILED on t480 (native " The right side" vs all-true restricted " The camera indicator is on the right side…" —
diverges at token 2). Ran the **teacher-forced audit** (`paqc_spike.identity_audit` criterion — the test that
VALIDATED the 8B method): **MASK_FAITHFUL — 0 mask-specific argmax changes, max|Δlogit| = 0.0** across t480/52b/
measuringsuccess. → the all-true 4D-mask logits are **bit-identical** to native-causal (same cache/positions, eager);
`single_eq_vanilla=False` is the **benign `generate` is_causal-fastpath kernel artifact** `paqc_spike` documents for
the 8B (the method's explicit-mask decode is faithful; only `model.generate`'s fused kernel flips an early near-tie).
**FIX:** folded the teacher-forced check into `identity_check` (records `mask_faithful` + `n_mask_specific_argmax_
changes` + `max|Δlogit|`) and switched `_identity_gate_ok` to gate on **`mask_faithful`** — matching how the 8B
method was validated — not token-for-token generate match. Committed; selftest passes.

### Phase 2 — identity PASS (teacher-forced) + freeze + smoke + full run — 2026-07-23
- **Identity audit = PASS** (`research/paq_qwen25vl_identity.json`): both docs `mask_faithful=True` (n_mask_specific=0,
  maxΔlogit=0.0), restrict_changes True, 2 distinct docs, ≥30pp doc present, code_hash + model_revision
  (`cc594898…`) bound, contexts in-range (55511 / 52813).
- Freeze meta (chmod 444, run_manifest bound) ✓ + 2-doc smoke CLEAN (11/11 paired, 0 skips, realized_frac ~0.057 =
  the 5% regime, ctx ~53K in-range; early hint: paqkv wins several vs colqwen on doc 1 — but 2 docs, NOT significant).
- **FULL RUN LAUNCHED** 2026-07-23 ~00:20 (`nohup`, resume-safe; survives disconnect) → `research/paq_qwen25vl_
  decode_full.log` + `paq_qwen25vl_results.jsonl`. **Morning:** `--verdict` → diagnostics → off-meter verify →
  analyze here → bring the human the paper-strategy fork. Handoff: `research/HANDOFF_PROMPT_2026-07-23_second_vlm_
  morning.md`; retro: `retro/RETRO_2026-07-23_second_vlm.md`. NO manuscript edit; sealed pin UNTOUCHED.

### Phase 3 RESULT — READER2_NO_TRANSFER by the pre-registered bar, but a NEAR-ZERO TIE (not a negative) — 2026-07-23 ✅ VERIFIED GENUINE
**Full run complete: 444/444 q, 80 docs, 0 skips, 0 dropped, 0 off-pin, identity PASS (teacher-forced `mask_faithful`).**
`research/paq_qwen25vl_verdict.json`, `paq_qwen25vl_results.jsonl`.

| arm (Qwen2.5-VL-7B, 444 q, matched ~52K budget, 5% sel) | mean |
|---|---|
| **paqkv_q25 (method, reader-own selection)** | **0.2698** |
| colqwen_q25 (comparator, cached ColQwen2 pages) | 0.2623 |
| full_q25 (reference) | 0.3237 |
| cached paqkv_8b (same q, cross-reader) | 0.4042 |

- **PRIMARY: doc-cluster LB95(paqkv_q25 − colqwen_q25) = −0.037 [−0.037, +0.049], delta = +0.0074**, imputed identical
  (0 missing). **VERDICT = `READER2_NO_TRANSFER`** (fails the pre-registered LB95>0 bar), `fragile_to_missingness=False`.
  **⚠️ CRITICAL DISTINCTION from InternVL:** this is a **statistical TIE centered near zero** (paqkv nominally *ahead*
  by +0.7pp; CI straddles 0), **NOT** InternVL's clean *significant* negative (−0.067 [−0.106, −0.029], whole interval
  < 0). Same LABEL, categorically different RESULT: "no detectable difference within Qwen2.5-VL," not "underperforms."
- SECONDARY: paqkv_q25 vs full_q25 = **−0.054 [−0.087, −0.024]** (loses ~5.4pp to its own full context — but LESS than
  InternVL's −0.076). cross-reader paqkv_q25 vs paqkv_8b = **−0.134 [−0.176, −0.095]** — **CONFOUNDED** by capacity
  (7B<8B) + the reduced ~52K budget; secondary context only, do NOT lean on it.
- **DIAGNOSTIC (opposite sign to InternVL):** where full_q25==1 (128 answerable q) the method recovers **0.703** vs the
  comparator's **0.581** — on Qwen2.5-VL, paqkv's reader-own selection is the *better* below-page retriever (InternVL:
  paqkv recovered only 0.529 and *lost* to the comparator). Per-query paqkv vs colqwen: **wins 54 / ties 331 / losses
  59** (tie-heavy, near-symmetric → consistent with the ~0 delta).
- **BUDGET (the fairness crux):** attended visual tokens — method `vis_sel` mean **2505** (median 2626) vs comparator
  `colq_realized_vis_tokens` mean **3879** (median 2580, max 12540): SAME ORDER, comparator slightly LARGER on the mean.
  (`method_realized_frac` 0.0625 = attended blocks ÷ full ~50K ctx; `colq_realized_frac` 0.9689 = visual ÷ the
  comparator's OWN compact context — a different-denominator ratio, NOT "reads 97% of the doc".)

**✅ VERIFIED GENUINE** (orchestrator CPU audits + off-meter codex, NON-MAX):
- **CPU sparse-mask audit = EXACT** (`research/reviews/paq_second_vlm_2026-07-22/qwen25vl_cpu_sparse_mask_audit.py`):
  on Qwen2.5-VL geometry (img_tok 151655, contiguous per-page runs, no tiling), `image_token_runs` recovers runs
  exactly; **ALL_BLOCKS → allow-vector == [True]\*ctx_end**; empty sel → every visual col masked; sparse sel → True
  exactly on (non-visual) ∪ (selected block positions); `select_blocks` holds the ~5% budget. This **closes the SAME
  residual codex flagged** (all-true identity can't catch a sparse-only mapping bug) — to the identical standard the
  InternVL residual was closed. (Also explains the realized_frac range 0.055–0.088: small docs floor higher at the
  64-token block granularity.)
- **codex result-verification = GENUINE-NULL-WITH-CAVEATS** (`research/reviews/paq_second_vlm_2026-07-22/codex_qwen25vl_
  result_verification.txt`): tried to falsify the tie as an artifact, found **no concrete implementation defect** that
  manufactures it. Confirmed: (1) method wired `runs→blocks→scores→selected→allowed cols→restricted decode`, shared
  audited primitives, strict per-query prefix guard; (2) preview hook reads REAL question→context attention on
  language self-attn only (not KV) — Qwen2.5-VL returns 4D `attn_weights`; (4) teacher-forced `mask_faithful` is the
  correct gate (0 argmax changes, max|Δlogit|=0, incl. the big doc where `single_eq_vanilla=false`); (5) `READER2_NO_
  TRANSFER` honest, within-reader matched primary, cross-reader-8B correctly secondary-confounded, no failure
  masquerading as null (444/444, 0 skip). **Two caveats, BOTH favorable to the honest reading:** (i) the sparse-path
  ALL_BLOCKS==ALL_TRUE check is the top residual → **already closed by the CPU audit above**; (ii) the reduced-budget
  setup is **asymmetrically CONSERVATIVE AGAINST the method** (method downscales all pages via `n_img=n_pages`;
  comparator renders its 1–5 kept pages near-native → larger per-page budget) → the true within-family effect is **≥**
  the observed tie. (Optional belt-and-suspenders left undone as economical: a ~2-GPU-min teacher-forced ALL_BLOCKS==
  ALL_TRUE *decode* parity; the identity artifact already proves all-true==native at max|Δlogit|=0 and the CPU audit
  proves ALL_BLOCKS==all-true vector, so by transitivity it holds.)

**FINDING (final, verified):** On Qwen2.5-VL-7B (same Qwen-VL family, different generation, matched ~52K budget),
reader-own PAQ-KV @~6% is **statistically indistinguishable** from the ColQwen2 comparator (delta +0.0074, doc-cluster
LB95 [−0.037, +0.049]) → it does **not clear** the pre-registered "transfers" bar (LB95>0), but it is **materially
better-behaved than InternVL**: it TIES (vs InternVL's significant loss), it is the *better* selector on answerable
queries (0.703 vs 0.581), and it retains more of full performance (−0.054 vs −0.076). The reduced-budget confound is
conservative-against-the-method, so this is a floor. **Mechanistic reading: the method's efficacy tracks how good the
reader's OWN attention is as a below-page retriever — Qwen3-VL-8B (native) strong, Qwen2.5-VL-7B (same family)
break-even, InternVL3.5-8B (cross-family) net-losing.** A coherent gradient; neither second reader gives a clean
"transfers" positive.

**→ DECISION FOR THE HUMAN (paper strategy — ROUTED, not decided here):** the two second-VLM results together are
{InternVL = cross-family significant negative} + {Qwen2.5-VL = within-family near-zero tie}. Options ranked in the
handoff bring-back (a) nuanced within-vs-cross generality pair; (b) strengthened mechanistic limitation; (c) drop the
2nd VLM, ship submittable-today paper; (d, deferred) InternVL matched budget-sweep. Sealed pin UNTOUCHED; NO manuscript
edit pending an explicit human GO.
