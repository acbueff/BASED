# Decision note — does the PAQ-KV paper need a SECOND VLM (reader)? — 2026-07-22

**Author:** orchestration agent (Opus-4.8 [1M]). **Status:** RED-TEAMED (Sol + codex, NON-MAX, 2026-07-22). **§8
supersedes §0/§2–§5 where they conflict** — the red-team overturned this draft's central "Path 1 is cheap AND
method-faithful" claim. Read §8 for the corrected picture and the recommendation that goes to the human.
**Scope:** the §6 investigation from `HANDOFF_PROMPT_2026-07-22_second_vlm.md`. Decision-first; no GPU spent; no
code changed; sealed pin UNTOUCHED. All architecture claims below are verified by CPU-only config/class
introspection (`research/design_notes/probe_readers_2026-07-22.py`), reading the harness + method source, and the
banked selections.

---

> **⚠️ CORRECTED BY §8.** Two draft claims below are WRONG and the red-team killed them: (1) the as-built harness is
> **NOT method-faithful** — it *selects on Qwen3-VL-8B* and only decodes on reader-2, so reader-2 never runs the
> reader's-own-attention loop that defines PAQ-KV (it's a *selection-transfer* experiment); (2) the Qwen2.5-VL
> selection does **NOT map "exact" 1:1** — Qwen3 patch_size 16 vs Qwen2.5 patch_size 14 → *proportional* (coarser) +
> budget drift; and the identity-check does **not** gate `--decode` and ignores `single_eq_vanilla`. See §8.

## 0. TL;DR (bottom line first)

- **The paper does NOT strictly need a second VLM.** It is submittable today: mandate met, **out-of-sample sealed
  confirmation**, the single-reader scope is honestly disclosed (limitation + a Methods sentence), and single-backbone
  case studies are the norm in this subfield. "Single reader" is the **#1 predictable reviewer attack**, but it is an
  *accept-probability* issue, not an accept-*fatal* one.
- **The handoff's cost premise needs one correction.** The existing harness `paq_reader2_generality.py` runs the FULL
  METHOD (reversible 4D-masked decode over a retained KV cache) **only on the Qwen3-VL M-RoPE family**. So:
  - **InternVL3.5-8B is NOT a cheap `--reader` swap for the method.** It has **no M-RoPE / no `get_rope_index`** and a
    completely different (tiling) processor → running the *method* on it is framing **(B), a real multi-day port**, not
    the cheap framing (A) the handoff's "KEY FINDING" implies.
  - **The genuinely cheap, method-faithful second reader is `Qwen2.5-VL-7B-Instruct` (cached).** It is the same M-RoPE
    lineage; its `get_rope_index` signature is **call-compatible with the harness unchanged**; same image-token id;
    `max_pixels` processor present; same patch/merge geometry (so the 8B selection likely maps **exactly**, 1:1). The
    only real risk is whether it honors the custom 4D additive mask — and that is exactly what `--identity-check`
    gates. Port ≈ a few hours; run ≈ 2–4 GPU-h.
- **Recommendation:** run **Path 1 (Qwen2.5-VL-7B, full method, pre-registered + gated)** as a low-regret first move,
  because it is now cheap and **method-faithful**. Treat it as a **DEV-pin generality control, not a new sealed
  claim.** If it clears the frozen bar → fold a one-paragraph generality result and upgrade the limitation. If it
  straddles/negative → report honestly (it does not touch the confirmed 8B beat). **Then, only if the human wants
  genuine cross-family breadth**, add **Path 2 (InternVL3.5-8B selection-transfer re-read control)** — cross-family but
  a *selection-content* claim, not the full method. **Path 3 (InternVL full method port) is the gold standard but
  multi-day + high correctness risk; pursue only on explicit human authorization.**
- **Go/no-go + scope = human's call.** This note goes to off-meter Sol + codex red-team first, then to the human.

---

## 1. Reviewer-risk assessment — how much does "single reader" actually threaten an AAAI-27 accept?

**Claim: it is the single most likely attack, but not accept-fatal, for three reasons.**

1. **It is honestly pre-disclosed.** The paper states it twice — Methods (`paq_aaai.tex:110`): *"Everything in this
   paper is a Qwen3-VL-8B case study; no second reader VLM has been evaluated."* and Limitations (`:201`):
   *"Single reader. All results are a Qwen3-VL-8B case study; generalization to other VLMs is untested."* A disclosed
   scope limit is a far weaker attack surface than a hidden one; reviewers penalize over-claiming, not honest scoping.
2. **The result is out-of-sample confirmed.** A fresh, disjoint, sealed 45-doc/244-q set evaluated exactly once
   (+0.076, doc-cluster LB95 +0.029) is *rare rigor* for this class of paper and directly rebuts the "you tuned to
   your eval" concern — which is the deeper worry that "single reader" is often a proxy for.
3. **Single-backbone case studies are standard in this subfield.** Training-free KV-cache / long-context selection
   papers (the direct neighbors of PAQ-KV) routinely headline on one or two backbones. The contribution here is an
   *architectural mechanism* (reversible per-query masked re-selection over a retained cache), demonstrated + audited
   on one reader — a legitimate contribution shape.

**But the upside of closing it is real:** a positive generality result converts the paper's biggest disclosed weakness
into a strength and removes the most likely reason a borderline reviewer scores it down. Given the infra + banked
selections + a cached candidate reader already exist, the *cheapest* credible version is low-regret enough to be worth
running — and to let the RESULT inform whether to invest further.

*(This section's venue-norms read is my calibrated judgment; it is explicitly handed to the off-meter reviewer-
simulators, Sol + codex, to pressure-test before it reaches the human.)*

---

## 2. Which framing suffices — and what each BUYS vs COSTS

The reviewer's concern is really **two questions the phrase "single reader" conflates**:

- **Q1 — does the METHOD transfer?** Does the reversible 4D-masked-decode-over-retained-KV mechanism run on another
  VLM architecture and still beat the deployable comparator? *(This is what the paper's contribution actually is.)*
- **Q2 — is the SELECTION good regardless of reader?** Does the *content* PAQ-KV picks, read normally by a different
  reader, beat the comparator's content? *(A weaker, but genuinely cross-family, claim.)*

| Framing | Answers | Reader it's cheap on | Method-faithful? | Cost | Claim strength |
|---|---|---|---|---|---|
| **(A) masked-decode transfer** (harness as-built) | Q1 | **Qwen-VL M-RoPE family only** | ✅ yes | cheap *iff same family* | strong (method) |
| **(A2) re-read selection-transfer** (no mask/positions) | Q2 | any VLM w/ a chat template | ❌ selection only | moderate (processor port) | medium, cross-family |
| **(B) full method port to a new architecture** | Q1, cross-family | InternVL (heavy) | ✅ yes | multi-day, high risk | strongest |

**Why the method is coupled to the reader (verified in `paqc_spike.py`):** `full_positions` calls
`model.model.get_rope_index(...)` (Qwen M-RoPE); `restricted_decode` builds the text-continuation position as
`pos3 = full_pos[...,-1]+1` over the 3-D M-RoPE tensor and passes a **custom 4D additive `attention_mask`** that relies
on the transformers `create_causal_mask` 4D early-exit; `build_full_inputs` uses the Qwen processor's per-image
`max_pixels` cap. None of these exist unchanged outside the Qwen-VL family.

**Verdict:** the paper's contribution is the *method*, so the strongest honest evidence is **(A) method-faithful
transfer**. The right first target is the cheapest reader on which (A) is faithful — which is **not** InternVL.

---

## 3. Which reader(s) — ranked by claim-strength / cost

Verified by `probe_readers.py` (transformers 5.5.4; configs + class signatures; no weights/GPU):

| Reader | Cached? | Arch vs Qwen3-VL-8B | `get_rope_index` | Method port | Run | Claim |
|---|---|---|---|---|---|---|
| **Qwen2.5-VL-7B-Instruct** | ✅ | M-RoPE, **non-interleaved** `[16,24,24]` vs interleaved `[24,20,20]`; diff class/gen | **compatible signature** (extra arg is video-only) | **light** (class swap; `full_positions` unchanged; same img-token 151655; `max_pixels` present) | ~2–4 GPU-h | method transfers to a **different Qwen-VL generation** |
| **InternVL3.5-8B-HF** | ✅ | **no M-RoPE** (`rope_scaling:null`); tiling proc (`GotOcr2`, `crop_to_patches`); img-token 151671 | **absent** | (A2) moderate / (B) **heavy** | ~1–4 GPU-h | (A2) selection generalizes **cross-family**; (B) method transfers cross-family |
| Qwen3-VL-32B | ❌ (66 GiB dl, ~6.5 h, mem-tight) | same arch, larger | ✅ | none (harness as-is) | heavy | same-arch **capacity** control (weakest; human already deferred) |

**Banked selections are complete and clean** (`paq_reader2_selections.json`): 80 docs / 444 q, **444/444 vis_sel
match, 0 skips**. The SELECT phase is done for *any* reader; only the DECODE phase remains. For Qwen2.5-VL the matching
patch geometry means `map_selection` should record **"exact"** (1:1 block transfer); for InternVL, tiling forces
**"proportional"** (coarser, per-page) — recorded either way.

**Ranking:**
1. **Qwen2.5-VL-7B, full method (Path 1)** — cheapest *method-faithful* generality. Weakness: "still Qwen."
2. **InternVL3.5-8B, selection-transfer re-read (Path 2)** — genuinely cross-family, but a *selection-content* claim.
3. **Both** (a 2-point story: "method transfers across Qwen generations **and** the selection generalizes to a
   different family") — the strongest *cheap* answer to the reviewer; ~1–1.5 days eng total, modest GPU.
4. **InternVL3.5-8B, full method port (Path 3)** — gold standard (cross-family method), but multi-day + high risk.

---

## 4. Cost + honesty design for the recommended path

**Path 1 (Qwen2.5-VL-7B, full method) cost:**
- *Engineering* (off-meter codex or Fable, tight spec): adapt `_load_reader_model` to load
  `Qwen2_5_VLForConditionalGeneration` while keeping the `model.model.get_rope_index` guard; confirm the chat-template /
  `continue_final_message` prefix and per-image token counts reproduce under the Qwen2.5-VL processor; leave
  `full_positions` / `restricted_decode` / `map_selection` untouched. **~2–4 h + review.** LOW risk.
- *GPU* (I own the lock + runs): `--identity-check` on the 2 smallest docs FIRST (~5–15 min) — **must PASS**
  (chunked==single==vanilla; the all-true 4D mask == native decode) before any arm is believed; then `--decode` all
  arms over 80 docs / 444 q (~2–4 GPU-h; 7B ≈ 16 GiB weights, comfortable on 96 GB). Resume-safe; poll a marker.
- *Verify* (off-meter Sol + codex, NON-MAX): adversarial review of the port + the verdict BEFORE anything enters the
  paper; recompute LB95 with the frozen `paq.cluster_lb95`.

**Honesty design (non-negotiable, mirrors the sealed discipline):**
- **DEV-pin generality control, NOT a new sealed claim.** The sealed pin stays untouched; this is a development-pin
  replication of the headline comparison under a second reader. No fresh sealed protocol unless the human authorizes one.
- **Freeze the reader-specific bar before GPU** (`--freeze`; the harness refuses `--decode` without it). Amend
  `freeze_meta` so `reader2_default` + rationale name the *actual* chosen reader and framing (the current default text
  says "Qwen3-VL-32B same-family capacity control" — must be re-frozen to match).
- **Primary = doc-cluster `cluster_lb95(paqkv_sel_r2 − colqwen_r2) > 0`** on mmlongdoc (seed 0, n_boot 10000), the
  SAME statistic as the headline. Comparator = ColQwen2 top-pages at matched 5% page budget, **cached scores re-read
  under reader-2** (no new ColQwen2 runs).
- **Adversarial worst-case imputation** + power floors (harness already encodes Q_FLOOR 300 / D_FLOOR 60; expected
  444 q / 80 docs). Report the mapping-mode counts (exact vs proportional) + realized token fractions.
- **`--identity-check` PASS is a hard gate.** A FAIL means the mask machinery does not transfer even within the M-RoPE
  family — itself a finding — and we STOP and report, not paper over it.

**Path 2 (InternVL A2) cost, if authorized after Path 1:** port `build_full_inputs`/read to InternVL's tiling
processor + chat template; map blocks→pages; matched **page** budget; both arms plain `generate` (no mask/positions).
~0.5–1 day eng + review; ~1 GPU-h. Honestly scoped as a **selection-content** generality control, not the method.

**Path 3 (InternVL B) cost:** re-derive positions for InternVL's 1-D RoPE; verify 4D-mask honoring on InternVL's
attention; rebuild stripe geometry under dynamic tiling; a full identity audit (all-true mask == native) BEFORE any
number is trusted. Multi-day, high correctness risk. Not recommended unless the human explicitly wants the gold
standard and accepts the cost/schedule risk.

---

## 5. Recommendation + pre-declared decision gate

**Recommend to the human: authorize Path 1 (Qwen2.5-VL-7B, full method) as a low-regret, pre-registered, gated probe;
decide on Path 2 only after seeing Path 1's result.** Rationale: it is now cheap (the M-RoPE-family compatibility
removes the biggest porting risk), method-faithful (tests the actual contribution), and gated (identity-check + frozen
bar) so it cannot silently corrupt the confirmed result.

**Pre-declared gate (write into the frozen meta BEFORE GPU):**
- **Identity-check FAIL** → STOP; report "the 4D-mask mechanism does not transfer to Qwen2.5-VL"; escalate to human +
  Sol; no paper change on GPU-untrusted numbers.
- **Identity-check PASS + doc-cluster `LB95(paqkv_sel_r2 − colqwen_r2) > 0`** (and adversarial-imputation-robust) →
  **READER2_TRANSFERS**: fold a one-paragraph generality result + a row; upgrade the "Single reader" limitation from
  "untested" to "tested on a second Qwen-VL generation; cross-family untested."
- **PASS + LB95 straddles 0 or < 0** → **READER2_NO_TRANSFER / PARTIAL**: report it **honestly** (the win is
  Qwen3-VL-8B-specific on this cell; the confirmed 8B beat is untouched). Options then: keep the limitation as-is with
  a "we probed a second reader and it did not replicate at power" sentence, or proceed to Path 2/consider Path 3.
  **A null result MUST NOT silently disappear.**
- **Never** re-open, weaken, or re-run the sealed pin; a second-VLM result is strictly additive.

**Then (human-gated, after Path 1):** if Path 1 is positive and the human wants to blunt the "still Qwen" rejoinder,
add **Path 2 (InternVL A2)** for a genuinely cross-family *selection* result, honestly scoped. Reserve **Path 3** for
an explicit human decision to invest in the gold-standard cross-family *method* port.

**Alternative if the human declines the spend:** strengthen the limitation prose instead — note that the mechanism
depends only on generic decoder-VLM primitives (self-attention scores + a retained KV cache + a 4D additive mask), so
transfer is *architecturally plausible*, while stating plainly it is untested. Cheapest, zero-risk, but concedes the
attack rather than answering it.

---

## 6. What I did NOT do (guardrails honored)
- No GPU spent; no `.haste_gpu.lock` taken; no code changed; `freeze_meta` NOT called (would bake in the stale
  32B default — must be amended to the chosen reader first).
- Sealed pin `paqb_fresh_pin.json` NOT read/run; `paq_sealed_final.py` NOT touched.
- No paper edit. No push.

## 7. Provenance
- Method coupling: `scripts/paqc_spike.py` (`load_model_sdpa`, `full_positions`, `prefill_context`,
  `restricted_decode`, `_add_mask`), `scripts/paq_reader2_generality.py` (`_load_reader_model` asserts the Qwen3-VL
  M-RoPE API; `map_selection`; `freeze_meta`; `decode`/`verdict`).
- Reader introspection: `research/design_notes/probe_readers_2026-07-22.py` (transformers 5.5.4; configs +
  `get_rope_index` signatures).
- Banked selections: `research/paq_reader2_selections.json` (80 docs / 444 q, 444/444 match, 0 skip).
- Paper wording: `../BASED-PAQ-paper/paq_aaai.tex:110,201` (HEAD `5f33759`).
- Numbers: DEV +0.077 [LB95 +0.040] (80/444); SEALED +0.076 [LB95 +0.029] (45/244) — `paq_sealed_final_sealed_verdict.json`.

---

## 8. RED-TEAM RESULTS + REVISED RECOMMENDATION (Sol + codex, NON-MAX, 2026-07-22) — AUTHORITATIVE

Off-meter Sol (`gpt-5.6-sol-xhigh`, reviewer-simulator + strategy) = **ADJUST**; codex (`gpt-5.3-codex-high`,
technical) = **NOTE-HAS-DEFECTS**. Raw: `scratchpad/redteam_sol.txt`, `scratchpad/redteam_codex.txt`. Both catches
below are **independently verified against source** by me. Archived: `research/reviews/paq_second_vlm_2026-07-22/`
(`sol_reviewer_redteam.txt`, `codex_technical_redteam.txt`).

### 8.1 What the red-team overturned (all confirmed)
1. **Not method-faithful (Sol #1, decisive).** `paq_reader2_generality.select()` runs on `SELECT_MODEL =
   Qwen3-VL-8B`; `decode()` maps the *banked 8B selection* onto reader-2 and masked-decodes. **Reader-2 never scores
   its own blocks** → the reader's-own-attention single-model loop that *is* PAQ-KV is absent. As-built it tests
   "Qwen3-VL-8B-selected evidence read under reader-2's masked decode" = a **selection-transfer** control, no matter
   which reader. Advertising a positive as "second-reader full-method generality" would be an **overclaim** — Sol's
   #1 risk, "more damaging than leaving the honest limitation."
2. **Mapping is proportional, not exact (codex #2, verified).** Qwen3-VL-8B `patch_size=16` (32 px/token) vs
   Qwen2.5-VL-7B `patch_size=14` (28 px/token) → different per-page token counts → `map_selection` returns
   **"proportional"** (coarser) + **budget drift**. The `--identity-check` does **not** catch this (it only tests
   keep-all decode, never the sparse mapped mask).
3. **Identity gate is not enforced (Sol #3 = codex bug, verified).** `identity_check` PASS checks only
   `chunked_eq_single` (`single_eq_vanilla` computed at `:475`, ignored at `:482`); `decode()` never requires a PASS
   artifact bound to reader/revision/config. My "hard gate / --decode refuses without it" was **false** — `decode()`
   refuses without the frozen *meta*, not without a passing identity check.
4. **"Adversarial-imputation-robust" is below the sealed bar (Sol #4, verified).** `verdict()` emits
   `READER2_TRANSFERS` on complete-case `lb95>0` alone; the worst-case is a **mean-delta `fragile` flag**, not an
   imputed **doc-cluster LB95** that binds. Weaker than the sealed harness's binding "(0-skip OR adversarial LB95>0)".
5. **Consistency assert is weak (codex #5).** Checks `vis_sel` token-*count* equality only (not selected-block
   identity), tolerates ≤5% drift.

### 8.2 Reviewer economics (Sol, harsh-but-fair AAAI-27)
- **Paper as-is: 6/10 weak accept.** Sol **would not reject** primarily over single-reader — the sealed one-touch
  substantially defuses the tuning concern. Single-reader costs ≈1 point.
- **+ Path 1 as-designed (selection-transfer): 6.5/10** — barely moves; not full-method.
- **+ cross-family selection-only (InternVL A2): 7/10.**
- **+ true cross-family full method (reader-2 does its own scoring/selection + audited restricted decode): 8/10** —
  **the single experiment that actually closes the objection.** A true *same-family* Qwen2.5-VL full-loop caps ≈7/10
  ("does not answer transfer beyond Qwen-VL").
- Damaging *combination* that keeps it at weak-accept: one positive cell + Qwen-M-RoPE/mask-specific mechanism + no
  speed/memory win + no architectural replication.

### 8.3 The corrected option set (method-faithful ⇒ reader-2 must select for itself)

| Option | What it is | Faithful? | Family | Sol score | Cost (eng / GPU) | Risk |
|---|---|---|---|---|---|---|
| **A — SHIP AS-IS** | strengthen nothing; honest single-reader limitation | — | — | **6/10** | 0 / 0 | none |
| **A′ — prose only** | argue architectural plausibility (attn + retained KV + 4D mask are generic); still "untested" | — | — | ~6/10 | ~1h / 0 | none |
| **B — Qwen2.5-VL true full-loop** | add a *reader-2 select* phase (preview+select on Qwen2.5) → masked decode → verdict; harness fixes | ✅ | same | ~7/10 | ~12–18h / ~6–12 GPU-h | med |
| **C — InternVL cross-family full port** | re-derive positions (1-D RoPE), verify 4D-mask on InternVL attn, tiling geometry, full identity audit, reader-2 select+decode | ✅ | **cross** | **8/10** | multi-day / ~4–9 GPU-h | **high** |
| **D — selection-transfer control(s)** | the as-built harness (+InternVL re-read), honestly scoped "selection generalizes" | ❌ | either | 6.5–7/10 | ~6–10h / ~4–9 GPU-h | med + **overclaim trap** |

(Codex-corrected costs; my draft's 2–4h/2–4 GPU-h for the as-built path was optimistic. B adds a reader-2 select
phase the harness does not have today.)

### 8.4 Mandatory harness fixes BEFORE any second-reader number is trusted (all options except A/A′)
1. `identity_check` PASS must require **`chunked_eq_single` AND `single_eq_vanilla`**, test **≥1 long/stress doc**
   (not just the 2 smallest), and bind the artifact to model **revision + code/config hash**; `decode()` must
   **refuse** without a matching PASS.
2. Replace the mean-delta `fragile` flag with a **worst-case-imputed doc-cluster LB95** that **binds** the positive
   verdict (materialize missing rows within their documents; require imputed LB95 > 0). Mirror the sealed bar.
3. For any selection-transfer / Path-D or Path-2 arm: freeze an explicit **reader-agnostic page-ranking conversion**,
   enforce **exactly-matched pages or matched visual tokens**, and **report realized budgets** (no fractional-token
   spatial mapping on tiling processors).
4. Consistency check should compare **selected-block identity**, not just token counts.

### 8.5 Recommendation to the human (revised — this is the go/no-go)
**Do NOT run the as-built cheap path (Path D / draft "Path 1") as a headline move** — it is not method-faithful,
maps coarsely with budget drift, and invites the exact overclaim Sol flags as the biggest risk. The honest decision
is a genuine **cost/payoff fork that is the human's to make**, because the cheap experiments barely move a reviewer
and the one that does is expensive:

- **If low-regret + economy dominate (paper is already weak-accept, spend is constrained):** **A + A′** — ship as-is,
  optionally spend ~1h strengthening the limitation prose to argue architectural plausibility. Zero risk.
- **If maximizing accept-probability is worth a real build and weeks+ allows it:** **C** — the *true cross-family
  full-method* run on InternVL3.5-8B is the only move that meaningfully lifts the review (Sol 8/10). It is a
  multi-day port with genuine correctness risk (positions/mask/geometry re-derivation + a full identity audit) →
  dispatch the port off-meter (codex/Fable) with a tight spec, gate every step, and pre-register.
- **Middle hedge:** **B** — a *true* Qwen2.5-VL full-loop (reader-2 selects for itself). Method-faithful, cheaper
  than C, but same-family so it caps ≈7/10 and does not answer cross-family transfer.

**Whichever is chosen (B or C): pre-register BOTH the bar and (if two readers) both experiments up front** (Sol #2 —
no "decide Path 2 after seeing Path 1" garden-of-forking-paths); apply §8.4 fixes first; keep it a **DEV-pin
generality control** (sealed pin untouched); and **a null MUST be reported honestly** — an identity/port failure is
an *implementation incompatibility*, a negative is *"did not replicate on reader X,"* neither is *"the win is
reader-specific."*

**My single recommendation if forced to one:** the paper is submittable and defensible today; unless the human wants
to invest in **C** (the only needle-mover) with weeks+ of runway, **ship A + A′ now** and treat a second reader as a
post-submission / camera-ready strengthening rather than a pre-submission blocker. Bringing the A-vs-B-vs-C spend
decision to the human.
