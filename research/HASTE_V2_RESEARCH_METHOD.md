# HASTE v2 — An Architecture-First, Supervision-Agnostic Long-Context Retention Method

*Research method + implementation pipeline. Drafted against the spine of 2026-06-25
([FINDINGS.md](FINDINGS.md), [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md), [DECISIONS.md](DECISIONS.md))
and the six synthesis articles in `haste-wiki/wiki/synthesis/`.*

> **Mandate (one sentence).** Move the load that today rests on the needle-supervised selector onto the
> **architecture** — the read channel, query-conditioning, retrieval-head alignment, budget structure,
> position layout — so that a **generic / self-supervised / query-grounded selection signal that was never
> trained on the evaluation task family** matches or beats the needle-supervised selector on NIAH/RULER and
> *generalizes off-family*. A method that can be accused of "solving NIAH by training on NIAH" is a failure of
> this mandate even at high scores ([DEC14](DECISIONS.md)).

This document is organized exactly as the deliverable requires: **A** problem framing + central hypothesis,
**B** the branching map, **C** proposal cards (fixed 9-field schema), **D** the staged pipeline + ablation
ladder, **E** evaluation & pre-registration, **F** risk register & honest-failure plan, **G** HASTE v3
questions.

> **⚠ SUPERSESSION (2026-06-26, `REQ_2026-06-26_01_haste-v2-scope-and-prereg` → DEC15; panel resolution
> in progress — code + methods-opus `ship`, methods converging).** The pre-registration reviewed by the
> 3-model panel (methods=GPT-5.5, code=GLM 5.2, methods-opus=Opus 4.7) **governs wherever this document
> differs** (authoritative once methods ships; ingested as DEC15). The passages updated below are also
> corrected in place, but this block is authoritative. Specifically:
> 1. **H\* architectural levers (§A.3):** "compact-position re-indexing" is replaced by **boundary-aware
>    retention** (boundary-overlap selection + position-keyed dedup) — the M1 audit (verified) shows positions
>    are *already* compact on the default path, so that lever did not change between v1 and v2; an "earned"
>    verdict must not rest on it. The literal compact-0…255 scheme is a **documented-null ablation row**.
> 2. **§A.4 disjointness gate:** tightened to **upper-CI Spearman < 0.3** (ρ∈[0.3,0.5)→INDETERMINATE,
>    ρ≥0.5→fail) against **five anchors** (`attn_h2o`, `attn_snapkv`, `attn_mass_mean`,
>    `needle_supervised_target`, `recency_prior`); **code-enforced** (`evaluation/paper_artifact.assert_disjointness_gate`
>    + `scripts/verify_paper_artifact.py`); **fail-closed**; **symmetric across ALL verdicts** (a non-passing
>    generic target yields only `INDETERMINATE`, never `scoped`/`refuted`/`earned` — binds H3/M5 too); the
>    eval-JSON hash must cover the **full** training JSON. Also gate the **trained scorer's output** ex-post.
> 3. **M3 is the provisional SELECTION-lever H1/H2 test;** the integrated H\* `earned`/`scoped`/`refuted`
>    verdict is rendered **at/after M5** when the full architecture (incl. B1) exists. M1 is "boundary-overlap
>    selection fix + compact-position **no-op audit**", not compact-position re-indexing.
> 4. **H1** = per-cell paired non-inferiority (lower bound of `EM_generic − EM_needle` ≥ −0.05; saturated cells
>    non-informative; **≥4 non-saturated informative cells** required for a positive H1, else INDETERMINATE;
>    min-over-seeds generic vs max-over-seeds needle; **≥3 training seeds** for the headline arm). **H2** = KPR
>    CI-lower>0 **and point ≥ 0.29**; BABILong qa2 EM ≥ max(base+0.05, 0.10). **refuted** floor = **0.327**
>    (`passage_anomaly`), not ~0.27. Throughput = paired vs **FA full-attention over the full length**.
> The §A.4 enforcement + template-disjointness gate are implemented and unit-tested
> (`scripts/check_template_disjointness.py`). The F23/O12 position-OOD→boundary-bisection re-attribution is a
> **separate ingestion step (F29)**, not part of DEC15.

---

## A. Problem framing & the central hypothesis

### A.1 What we are allowed to assume (the empirical floor we build on)

Confirmed and *not* relitigated here (Section 3 of the prompt; the spine):

- **Selection is the causal bottleneck.** With re-encode + LoRA-r4 fixed, swapping only the selector moves NIAH
  EM `learned 0.989 → label-free 0.26–0.33 → oracle 0.993`; PPL is flat across selectors ([F5](FINDINGS.md),
  [F21](FINDINGS.md)). So **the highest-leverage object in the system is how the 256 slots are chosen and read.**
- **Supervision is currently load-bearing, *within the present architecture*.** Every serious label-free
  selector floors at ~0.27 ([F21](FINDINGS.md)); a SIP-style generic future-attention target also floors at
  **0.267** ([F28](FINDINGS.md)); generic-objective ICAE scores **0.000** vs needle-supervised **0.824**
  ([F27](FINDINGS.md)). **This is the wall HASTE v2 must move architecturally, not the wall we accept.**
- **The wins are fixed-budget accuracy where the 1.5B base collapses:** RULER mv_niah +0.383, vt +0.250 @32K
  ([F23](FINDINGS.md)). The losses are the v2 targets: mk_niah `0.300` vs full `0.817` ([O9](OPEN_QUESTIONS.md)),
  s_niah@32K `0.994→0.833` (position-OOD), LV-Eval factrecall **KPR 0.000** ([F25](FINDINGS.md)), BABILong no
  multi-hop win ([F24](FINDINGS.md)), throughput **0.636×** full attention @8K ([F20](FINDINGS.md)).
- **DEC3** keeps raw-token retention core; **DEC14** scopes any "architecture over supervision" claim — it must
  be *earned*, not asserted. The gist lane is inert/harmful and is a control only ([F7](FINDINGS.md),
  [F26](FINDINGS.md)); any revived soft/recurrent lane must beat the **fact-only 0.982** bar.

### A.2 The asymmetry mandate, made operational

We rank levers by **architecture-purity** first, then leverage, then cost:

1. **(a) Query-blind selection** — the kept set is independent of the prompt, provably below the query-aware
   rate-distortion floor `D*(R|q)` ([nagle2024-limits]); the leading mechanistic cause of the off-family 0.000.
2. **(b) Thin read channel** — evidence is re-encoded through 14 layers then **prepended once**; no per-layer
   cross-attention readout (CEPE/YOCO), so even a good evidence set is read through a one-shot bottleneck.
3. **(c) Flat global single-pool top-k** — no per-key/per-head partition, no anti-redundancy, no contiguity, no
   iteration (multi-key, multi-hop failures).
4. **(d) Position OOD at length** — *[R2 SUPERSEDED: the M1 audit shows retained/injected tokens are **already**
   compact (`arange`) on the default path, so this is NOT an active failure mode; the s_niah@32K loss is a
   chunk-boundary answer-bisection in the selector, attacked selection-side. Kept for historical context.]*
5. **(e) Kernel-hostile access pattern** — scattered top-k over two extra passes → slower than full attention.

Supervision changes are admitted **only** as enablers of generality (a generic surrogate signal), or as an
explicitly labeled *contrast* arm. They are never the headline.

### A.3 The central, falsifiable hypothesis (H\*)

> **H\*.** With HASTE v2's architecture (query-aware selection interface + per-layer read channel + structured
> budget + **boundary-aware retention**), a selection signal that is **never trained on the evaluation task
> family** matches the needle-supervised selector on NIAH/RULER **and** generalizes off-family, within δ.
> *(R2: "boundary-aware retention" replaces "compact-position re-indexing" — the M1 audit shows positions are
> already compact, so that lever did not change; see the supersession block.)*

Decomposed into three pre-registered sub-claims, each independently testable and reportable:

- **H1 (parity-on-family).** On NIAH single + RULER mv/vt/mk @4K–32K, the **generic-headline** selector is
  **non-inferior** to the needle-supervised contrast (paired, per cell): the 95% paired-bootstrap lower bound
  of `EM_generic − EM_needle` ≥ **−0.05**. *(R2: saturated cells (1.000±0.000) are non-informative, never
  positive evidence; a positive H1 requires **≥4 non-saturated informative cells** else INDETERMINATE; the
  seed-conservative form compares **min-over-seeds generic vs max-over-seeds needle** on **≥3 training seeds**.)*
- **H2 (off-family lift).** The generic-headline selector lifts LV-Eval factrecall **KPR off 0.000**:
  paired-bootstrap **CI-lower > 0 AND point estimate ≥ 0.29** (BM25 band lower edge; CI-lower>0 but point<0.29
  → INDETERMINATE, not cleared); and BABILong qa2 **non-floored** (EM ≥ **max(base-1.5B qa2 floor + 0.05,
  0.10)**, McNemar-paired by `payload_id`) — *without* any LV-Eval/BABILong labels.
- **H3 (architecture closes the supervision gap).** Re-running the F28/O11 control **under the upgraded read
  channel (Direction B)**, the gap `learned − generic` shrinks materially vs the current 0.989 − 0.267 = 0.722
  — computed **only against the M3 generic arm that already passed the §A.4 gate** (no new ungated arm at M5).

H\* is **earned** (`HASTE_CLEARS`) iff H1 ∧ H2 hold for a selector whose training signal passes the §A.4 gate,
**under the full architecture (incl. B1, rendered at/after M5)** — **M3 renders only a *provisional*
selection-lever H1/H2 verdict (`MATCHES`/scoped), never a final `earned`.** H\* is **scoped** (`MATCHES`,
reported but not headline) if only H3 holds, or while the integrated verdict is pending. H\* is **refuted**
(published-negative) if the gate-passing generic-headline arm cannot clear the **0.327** label-free floor
(`passage_anomaly`, the EM-best label-free arm; *not* ~0.27) under the full v2 architecture — a scientifically
valuable negative localizing supervision as irreducible. **A gate-failing generic target yields only
`INDETERMINATE`** (uninformative F28 replication), never scoped/refuted/earned — on every cell, including H3/M5.

### A.4 The F28 caveat, honored as a hard design constraint

[F28](FINDINGS.md)'s generic target was **~0.92 Spearman-correlated with `attn_h2o`**, a known-failing
baseline, so its negative was *predicted* and uninformative about whether *any* generic signal can work. HASTE
v2's generic-headline signal must therefore be **mechanistically disjoint** from attention-voting. We
pre-register a **hard, code-enforced disjointness gate** (R2 — mirroring F28's §3(vii) label audit): before any
GPU panel, for ANY learned generic-headline target at ANY granularity (token/span/block), the **upper bound of
the bootstrapped Spearman CI** on a held-out PG19 sample must be **< 0.3** against **every** anchor in
{`attn_h2o`, `attn_snapkv`, `attn_mass_mean`, `needle_supervised_target`, `recency_prior`}; ρ∈[0.3,0.5) →
INDETERMINATE for headline use; ρ≥0.5 → fail. Logged in the training JSON `_meta`
(`generic_headline_arms`, `disjointness_gate[arm].{spearman_upper_ci, threshold, gate_pass, n_held_out,
granularity}`) and **machine-checked** by `evaluation/paper_artifact.assert_disjointness_gate` (wired into
`scripts/verify_paper_artifact.py`; `gate_pass` must equal `max|ρ| < threshold`); **fail-closed** if any field
is missing. The eval-JSON `_meta` carries the training-JSON hash (covering the **full** training JSON) + the
`gate_pass` boolean so **`H\* earned = (gate_pass ∧ H1 ∧ H2)` is greppable.** The gate binds **every** verdict
slot (a non-passing target → `INDETERMINATE` only, never scoped/refuted/earned; binds H3/M5). At M3 the
**trained scorer's per-token output** is also rank-correlated against the anchors ex-post (closes the
fused-feature leak). The two signals that pass by construction:

- **Downstream-likelihood self-distillation** `log p(y | span, q)` ([xu2024-recomp], [wu2024-repoformer]) — a
  *measured end-task contribution*, not an attention statistic.
- **Retrieval-head re-activation alignment** ([wu2024-retrievalheadm]) — a copy-paste-head saliency prior;
  related to attention *structure* but to a sparse causal subset, not aggregate mass. We will measure its
  correlation and demote it to a *feature* (not the sole target) if it fails the gate.

---

## B. The branching map

### B.1 Three core directions and their fan-out

```
HASTE v2
│
├── DIRECTION A — Supervision-agnostic, query-aware SELECTION interface   (attacks a, c)
│     primary lever: WHAT enters the budget, conditioned on q, trained generic
│     ├─ A1  Query-conditioning head   MLP([h_i; ⟨h_q,h_i⟩; h_q⊙h_i])      [architectural core]
│     ├─ A2  Downstream-likelihood self-distillation  log p(y|span,q)       [generic HEADLINE target]
│     ├─ A3  Contrastive-PMI cacheable feature                              [generic feature]
│     ├─ A4  Retrieval-head-alignment saliency prior                        [disjoint generic prior]
│     ├─ A5  Reasoning-retrieval / IN²-heterogeneous generic training       [generic corpus]
│     ├─ A6  Draft-conditioned second selection pass (multi-hop)            [iterative, composes A1]
│     └─ A7  Self-route skip-gate (answerability)                           [efficiency + scope guard]
│
├── DIRECTION B — A real decoder READ channel  (the strongest arch-over-supervision lever) (attacks b, d)
│     primary lever: HOW evidence is read — per-layer, not one-shot prepend
│     ├─ B1  Per-layer cross-attention readout (CEPE/YOCO)                  [architectural core]
│     ├─ B2  KV-activation carrier for any non-raw lane (Beacon/UniGist)    [replaces inert gist]
│     ├─ B3  Reconstruction + distillation objective for the revived lane   [generic, non-gist-QA]
│     ├─ B4  xRAG-style query-aware evidence slot (off-family prose)        [composes A]
│     └─ B5  Compact-position re-indexing of injected facts                 [shared w/ X1]
│
├── DIRECTION C — BUDGET & MEMORY architecture  (multi-key, multi-hop, ≥32K) (attacks c)
│     primary lever: HOW the budget is partitioned and carried across segments
│     ├─ C1  Cluster-then-allocate per-key sub-budgets                      [architectural core]
│     ├─ C2  Anti-redundancy saturation cap                                 [parameter-light]
│     ├─ C3  Contiguous block selection (NSA l'=64)                         [also efficiency Y]
│     ├─ C4  Per-head / retrieval-head budget allocation                    [composes A4]
│     ├─ C5  Density-adaptive per-segment k                                 [composes C1]
│     └─ C6  Bounded compressive/associative memory side-lane               [HIGHEST RISK, DEC3 tension]
│
├── CROSS-CUT 1 — Position & ≥32K scaling   (attacks d)
│     ├─ X1  Compact-position re-indexing (= B5)
│     └─ X2  DCA/YaRN-extended-base control (separate fixed-budget win from base collapse)
│
└── CROSS-CUT 2 — Efficiency   (attacks e)
      ├─ Y1  Block-sparse FlashAttention re-encode (= C3 kernel)
      ├─ Y2  SSD chunked re-encode kernel
      ├─ Y3  DuoAttention head split under the frozen read
      ├─ Y4  KV quantization (3-bit) to make ≥32K runnable
      └─ Y5  Honest Θ(k²) vs Θ(N²) framing
```

### B.2 Dependency / composition diagram

**Reads as:** `→` = enables/prerequisite; `×` = multiplies (super-additive); `⟂` = independent;
`⊗` = conflict / mutually-exclusive choice.

```
                         ┌─────────────────────────────────────────────────────┐
   A1 (query head) ──→── │ A2 generic target  ×  A4 RH prior  (the headline arm) │
        │                └─────────────────────────────────────────────────────┘
        │  ×                              │
        ├──────────→ A6 draft 2nd pass ───┘   (A6 requires A1; A6 × C1 for multi-key)
        │
        ├──×── B1 per-layer read ──→ B2 KV carrier ──→ B3 recon+distill obj
        │            │                    │
        │            │                    └──⊗── (old m=64 soft-prompt prepend)   [B2 replaces it]
        │            └──×── B4 xRAG slot   (B4 requires A1's h_q; B4 × B1 read channel)
        │
        ├──×── C1 per-key budget ──→ C2 saturation ──→ C5 density-adaptive
        │            │
        │            └──×── C4 per-head budget (requires A4 retrieval-head map)
        │
        C3 block-select ──×── Y1 block-sparse kernel    [same change, accuracy + speed]
                  │
                  └──→ enables C6 memory side-lane (contiguous segments stream cleanly)

   X1 = B5  (one implementation, two roles)   ⟂ everything (position remap is orthogonal)
   X2 control ⟂ all (eval-time base swap)
   Y2/Y3/Y4 ⟂ accuracy directions (kernel/memory only); Y5 ⟂ (reporting)

   C6  ──⊗── DEC3 / F26 (must BEAT fact-only 0.982 before earning a slot)
   A2  ──⊗── F28 trap   (must pass the Spearman-disjointness gate vs attn_h2o/snapkv)
```

**Key composition facts the engineer must respect:**

- **A1 is a prerequisite** for A6, B4, and the *query-aware* form of C1/C4. Build A1 first.
- **B1 × (A2/A4)** is the H3 experiment: the read channel and the generic target multiply — a strong read
  channel is the hypothesized reason a weak/generic selector can succeed.
- **C3 = Y1**: contiguous-block selection is simultaneously the multi-key accuracy fix *and* the kernel
  efficiency fix — the single highest leverage-per-cost item that is also architecture-pure.
- **B2 ⊗ old soft prepend**: replacing the soft-prompt lane with a KV carrier is a *substitution*, not an
  addition; do not run both.
- **C6 and A2 carry pre-registered kill-gates** (the 0.982 bar; the F28 disjointness gate) and must not enter
  the headline until they clear.

### B.3 What stacks multiplicatively vs. what is mutually exclusive

| Stacks multiplicatively (build together) | Mutually exclusive / one-of | Independent (any order) |
|---|---|---|
| A1 × A2 × A4 (the generic selector) | B2 vs old soft-prompt prepend | X1 (position remap) |
| B1 × A2 (H3: read channel rescues generic) | C3-block vs scattered top-k | X2 (base-swap control) |
| C1 × C2 × C5 (budget partition family) | A2 vs A4 *as sole target* (both as features OK) | Y2, Y3, Y4 (kernels/memory) |
| C3 × Y1 (accuracy + speed, same change) | C6 vs DEC3 raw-only (C6 gated) | Y5 (reporting) |
| A6 × C1 (draft re-selection over per-key) | | A7 (gate, wraps everything) |

---

## C. Proposal cards

Schema per card: **(1) Name & targets · (2) Mechanism · (3) Code touchpoints + frozen/trainable + param
budget + cacheability · (4) Training signal + generic-vs-task-fitting argument · (5) Expected effect
(quantified) · (6) Evaluation · (7) Risk & kill-criterion · (8) Dependencies & composition · (9) Prior art.**

Priority key: **★★★** lead lever (highest leverage × low cost × architecture-pure) · **★★** strong · **★** supporting / hedge.

---

### Direction A — Supervision-agnostic, query-aware selection interface

#### A1 ★★★ Query-conditioning selector head

1. **Targets.** O10c/F25 (off-family 0.000), O9 (multi-key), mandate (a) query-blind. Architectural core of A.
2. **Mechanism.** Replace the query-blind `s_i = MLP(h_i)` with
   `s_i = MLP([ h_i ; ⟨h_q, h_i⟩ ; h_q ⊙ h_i ])`, where `h_q` is the mean-pooled (or last-token) final-layer
   state of the prompt/question, `⟨·,·⟩` a scalar dot, `⊙` elementwise product. Input dim grows `1536 → 1536 + 1 + 1536 = 3073`; keep the `→256→1` GELU body. Sits at stage 2 (scoring), *before* top-k — the
   re-encode/inject path is untouched, so the **re-encoded fact cache for a document stays cacheable across
   queries** (only the cheap score+gather re-runs per query, not the 14-layer re-encode).
3. **Code touchpoints.** `models/retention.py`: extend `LearnedTokenScorer.__init__` to accept
   `query_dim`/`query_mode`; add `compute_learned_scores(hidden_states, h_q)`; thread `h_q` through
   `score_and_select` (new kwarg `query_hidden`). `LearnedTokenScorer` is the only trainable component (+~0.79M
   params: the `3073→256` projection vs current `1536→256`). Backbone frozen; LoRA-r4 reader unchanged. Eval
   harness (`scripts/eval_selector_panel_w1.py`, `evaluation/niah_trials.py`) must pass the probe/question
   tokens so `h_q` can be pooled (already available — the probe text exists in every trial).
4. **Training signal.** Reformat the existing PG19-grounded needle corpus as `(context, question, gold-span)`
   so the *same document yields a different kept set per query*; BCE target now depends on `q`. **Generic, not
   task-fitting:** the *architectural change* (query enters scoring) is supervision-agnostic; it is validated
   in the headline by pairing it with the A2 generic target (no needle labels). A needle-labeled A1 is the
   *contrast* arm only.
5. **Expected effect.** Move HASTE off the query-agnostic rate-distortion point toward `D*(R|q)`
   ([nagle2024-limits] Remark 1: query-awareness reached sub-uncompressed distortion at ~70% fewer tokens vs
   ~40% query-agnostic). Target: LV-Eval KPR `0.000 → ≥ 0.29` (BM25 band); multi-key contribution toward `0.817`.
6. **Evaluation.** F21 selector-swap panel cells (NIAH, 3 seeds) for no-regression; LV-Eval factrecall 16K/32K
   (KPR, N=100 fixed); RULER mv/vt/mk @4K–32K. Paired McNemar + bootstrap CI; oracle & label-free rows on the
   same cells.
7. **Risk & kill-criterion.** Risk: the W4→O3 lesson — naive query-awareness (attention-voting) collapsed to
   ~0.25 ([F22](FINDINGS.md)). Kill if A1 **regresses NIAH below δ=0.05** vs current learned, or fails to move
   LV-Eval off 0.000. Mitigation: A1 is a *learned fusion*, not raw voting.
8. **Dependencies.** Prerequisite for A6, B4, query-aware C1/C4. Independent of B/C otherwise. Composes
   multiplicatively with B1.
9. **Prior art.** `query-aware-selection-for-haste.md` P1; [jiang2023-longllmlingua] (77.2→42.1 ablation),
   [li2024-snapkv], [tang2024-quest], [nagle2024-limits], [liu2023-lostinthemiddl].

#### A2 ★★★ Downstream-likelihood self-distillation target (the generic headline)

1. **Targets.** O1/O11/W1 (supervision), DEC14, F28 (mechanistic disjointness), O10c/F25. This is the signal
   that earns H\*.
2. **Mechanism.** Label each candidate span by the frozen decoder's *measured* answer-likelihood delta:
   `Δ_i = log p(y | span_i, q) − log p(y | ∅, q)`, mined with the existing 1.5B Qwen backbone. Train the A1
   query-conditioned scorer with BCE/regression on `Δ_i` (thresholded or soft). No needle template, no NIAH
   labels — `y` is the *next continuation* of generic PG19 text given a synthesized question, so "is this span
   worth keeping?" is answered by the model's own end-task likelihood.
3. **Code touchpoints.** New `scripts/mine_downstream_labels.py` (frozen backbone forward passes over PG19
   train; writes per-span Δ). `training/train_selector.py` gains a `--target downstream_delta` mode.
   `models/retention.py` scorer unchanged structurally (uses A1 head). Trainable: A1 head only. **Cacheable:**
   labels are mined offline, once; inference uses the frozen head.
4. **Training signal.** **Generic by construction:** the target is `log p(y|span,q)` over generic corpus, never
   "detect the synthetic needle." **Disjointness gate — see §A.4 / §E (R2, authoritative):** the gate is the
   **code-enforced** five-anchor, upper-CI **< 0.3**, fail-closed, verdict-symmetric gate (not the obsolete
   two-anchor `< 0.5` shorthand); log it in the training JSON `_meta` and machine-check via
   `assert_disjointness_gate`. This is precisely the "mechanistically disjoint" arm the F28 negative left open.
5. **Expected effect.** H1: NIAH/RULER parity with needle-supervised within δ=0.05. H2: LV-Eval KPR off 0.000.
   If it clears the ~0.27 label-free floor, it is the first generic signal in the project to do so — the
   architecture-over-supervision claim becomes *earnable*.
6. **Evaluation.** The ablation ladder (§D): same architecture with {needle-supervised [contrast], A2 generic
   [headline], label-free [floor], oracle [bound]} on identical cells; Holm-McNemar + paired bootstrap; ≥2
   *training* seeds for A2 (per [O11](OPEN_QUESTIONS.md) limitation).
7. **Risk & kill-criterion.** Risk: floors at ~0.27 like F28 → H\* refuted (still publishable as a sharp
   negative localizing supervision). **Kill from headline** if it fails the disjointness gate (then it is an
   uninformative replication, not a result). Secondary risk: `log p(y|·)` is dominated by fluency not facts —
   mitigate by contrastive `Δ` (with vs without span).
8. **Dependencies.** Requires A1. Multiplies with B1 (H3). A2 vs A4 are both candidate generic targets; use A2
   as primary target, A4 as auxiliary feature (not mutually exclusive as features).
9. **Prior art.** `query-aware-selection-for-haste.md` P4; [xu2024-recomp] (`log p(y|cand,x)`),
   [wu2024-repoformer] (downstream-quality-delta), [fang2024-whatiswrongwit]; F28/DEC14.

#### A3 ★★ Contrastive-PMI cacheable feature

1. **Targets.** O10c/F25, W7/O4 (must stay cheap/cacheable).
2. **Mechanism.** Append the LongLLMLingua contrastive score
   `s_i = ppl(x_i | x_{<i}) − ppl(x_i | x^{que}, x_{<i})` (= conditional PMI(token, question)) as a scalar
   feature to each token before the scorer. Compute the **query-independent term once per document** (cacheable)
   and only the conditioned term per query.
3. **Code touchpoints.** `models/retention.py`: new `compute_pmi_feature(...)`; concatenate to scorer input
   (A1 input becomes `3073 + 1`). Frozen backbone produces the ppls; scorer head trainable.
4. **Training signal.** Generic feature (PMI is corpus-general, not needle-specific). Argument: PMI spikes on
   the answer span where raw ppl is near-random ([jiang2023-longllmlingua]) — a query-localized prior with no
   task labels.
5. **Expected effect.** Reinforces A1's off-family lift; in LongLLMLingua, removing question-awareness cost
   77.2→42.1 — the single largest ablation. Marginal expected lift over A1 alone; included as cheap insurance.
6. **Evaluation.** Ablation feature-on/off within the A1+A2 arm on LV-Eval + RULER-mk.
7. **Risk & kill-criterion.** The conditioned ppl term adds per-query cost; kill the *per-query* term if it
   pushes throughput materially below the A7-gated budget. Bag-of-words PMI can over-score literal-match
   distractors ([modarressi2025-nolima]) — keep it a *feature*, not a target.
8. **Dependencies.** Composes with A1 (feature concat). Independent of B/C.
9. **Prior art.** `query-aware-selection-for-haste.md` P2; [jiang2023-longllmlingua].

#### A4 ★★ Retrieval-head-alignment saliency prior

1. **Targets.** O7, O10/F25 (a diagnostic *and* a fix), O11/F28 (a disjoint generic signal), O9 (per-head).
2. **Mechanism.** Offline, identify Qwen2.5-1.5B's retrieval heads ([wu2024-retrievalheadm]; the repo already
   has `retrieval_heads_qwen25_1.5b.json` and `scripts/identify_retrieval_heads.py`). Use the copy-paste
   activation pattern of those heads as (a) an **input feature/prior** to the selector, and (b) a **diagnostic**:
   after the 14-layer re-encode of LV-Eval facts, check whether the retrieval heads re-activate — if not, the
   0.000 is a re-encoding-manifold failure, not a selection failure.
3. **Code touchpoints.** `models/retention.py` already has `load_retrieval_heads`, `register_attn_hooks`,
   `compute_retrieval_head_scores` — extend these to emit a per-token *prior* feature rather than a standalone
   strategy. No new params for the diagnostic; small fusion weight if used as a feature.
4. **Training signal.** **Mechanistically disjoint generic prior** (sparse causal copy-heads, *not* aggregate
   attention mass) — the disjointness gate (§A.4) decides feature vs target. Generic: heads are intrinsic and
   within-family stable (base↔variant r>0.8), measured on generic text, no needle labels.
5. **Expected effect.** As a diagnostic: localizes F25's 0.000 (selection vs manifold). As a feature: lifts the
   label-free floor and informs C4 per-head budget. Caution: F28 showed an attention-derived target can floor —
   hence feature-first.
6. **Evaluation.** Diagnostic run on LV-Eval (re-activation y/n); ablation as a feature in the A1+A2 arm.
7. **Risk & kill-criterion.** Kill as a *target* if it fails the Spearman gate; retain as diagnostic regardless.
8. **Dependencies.** Enables C4. Auxiliary to A2. Independent of B.
9. **Prior art.** `off-family-multihop-generalization.md` P5; [wu2024-retrievalheadm], [fu2024-notallheadsmat].

#### A5 ★★ IN²-style heterogeneous *generic* training corpus (+ reasoning-retrieval target)

1. **Targets.** O10/F25, O10/F24 (multi-hop), O9, O11 (clean generic contrast).
2. **Mechanism.** Replace the narrow single-fact forward-retrieval corpus with an [an2024-makeyourllmful] IN²
   mixture synthesized over **PG19 train**: (a) single-segment *awareness* (one 128-tok segment anywhere), (b)
   multi-segment *integration* over ≥2 far-apart shuffled segments, plus backward/bi-directional retrieval
   (VAL Probing grid). Optionally adopt the [fu2024-notallheadsmat] `(r, c1, c2)` reasoning-retrieval format
   (reason over `r`, keep correct `c2`, reject distractor `c1`) with whole-span soft-weighted scoring.
3. **Code touchpoints.** `evaluation/synthetic.py` / new `evaluation/in2_corpus.py` generator;
   `training/train_selector.py` data path. Scorer head trainable; backbone frozen.
4. **Training signal.** Generic: PG19-grounded, heterogeneous; never NIAH/RULER/LV-Eval/BABILong templates.
   **Anti-hacking:** templates must be held disjoint from `RULER_FAMILY_TEMPLATES` (the F21 `CLEAN_TEMPLATES`
   discipline) and the corpus must be reported as the *only* training data for the headline arm.
5. **Expected effect.** FILM flattened the position gap 56.2→13.9 on a frozen architecture; expected to give
   the multi-key budget (C1) the right label source (keep co-dependent segments together) and attack F24.
6. **Evaluation.** BABILong qa1/qa2 dual-background (PG19 + non-PG19, contamination-symmetric); RULER-mk; the
   F21 panel for no-regression.
7. **Risk & kill-criterion.** Heterogeneous training could *dilute* single-needle saturation; kill if NIAH
   single regresses >δ. Cross-family transfer must be *tested*, not assumed ([liu2023-lostinthemiddl] warns
   query-awareness barely moved multi-doc QA).
8. **Dependencies.** Feeds A2 (richer `y` distribution), C1, A6. Independent of B.
9. **Prior art.** `off-family-multihop-generalization.md` P2/P4; [an2024-makeyourllmful], [fu2024-notallheadsmat],
   [yuan2024-lveval] (CFI/KPR hard negatives).

#### A6 ★★ Draft-conditioned second selection pass (multi-hop)

1. **Targets.** O10/F24 (multi-hop), O9, O10c.
2. **Mechanism.** Run HASTE once → first-pass draft `d`; form a new query `[q ; d]`; run a *second*
   query-conditioned selection (A1) and re-read. The draft surfaces the bridge entity so a non-query-similar
   second hop scores high ([zhang2023-repocoder]: recall 86.0→90.3 training-free).
3. **Code touchpoints.** Eval-loop change (`scripts/eval_babilong.py`, a new two-pass wrapper); reuses A1 head
   + LoRA reader. No new trainable params. **Cacheability:** the document's re-encoded cache is reused; only
   score+gather re-runs (cheap).
4. **Training signal.** None new (inference-time iteration). Generic: it is an architectural loop, not a
   task-fitted label.
5. **Expected effect.** Recover BABILong qa2 chains (currently floored); gate with A7 so single-hop skips it.
6. **Evaluation.** BABILong qa2/qa3 dual-background; LV-Eval. Report extra-pass cost.
7. **Risk & kill-criterion.** Doubles forward cost on the hard case; kill from default path if no qa2 lift.
   NoCha-type global reasoning may be unfixable by any selection ([karpinska2024-onethousandand]) — A7 routes
   those to full attention.
8. **Dependencies.** Requires A1. Composes × C1 (re-select over per-key budget). Gated by A7.
9. **Prior art.** `off-family-multihop-generalization.md` P3; `hybrid-raw-soft-compression.md` P5;
   [zhang2023-repocoder], [lee2024-ahumaninspired], [kuratov2024-babilong].

#### A7 ★ Self-route answerability skip-gate

1. **Targets.** W7/O4 (efficiency), F14/F24 (scope guard).
2. **Mechanism.** A tiny head on the frozen decoder's existing forward over `[q ; recent-window]` predicts
   `p(answer in-window)`; only invoke selection + 14-layer re-encode (+ A6) when below threshold. Provides a
   principled fallback to full attention on global-reasoning queries.
3. **Code touchpoints.** Small gate module (new `models/gate.py`), wired in the eval loop; ~few-thousand params.
4. **Training signal.** Repoformer-style: train on whether re-encoding raises answer quality by >T —
   **calibrate on HASTE's own task mix** (Repoformer's "retrieval rarely helps" *inverts* on NIAH where the
   fact is out-of-window by construction). Generic (downstream-quality), not template detection.
5. **Expected effect.** Recovers part of the 0.636× deficit on in-window queries; bounds claims to where HASTE
   can win.
6. **Evaluation.** Throughput on mixed in/out-of-window queries; accuracy no-regression.
7. **Risk & kill-criterion.** Mis-routing out-of-window facts to "skip" is catastrophic for recall; kill if
   gate false-negative rate on out-of-window > 2%.
8. **Dependencies.** Wraps A6, A1, B, C. Independent otherwise.
9. **Prior art.** `query-aware-selection-for-haste.md` P5; `off-family-multihop-generalization.md` P6;
   [wu2024-repoformer], [li2024-retrievalaugme].

---

### Direction B — A real decoder read channel

#### B1 ★★★ Per-layer cross-attention readout (CEPE/YOCO)

1. **Targets.** mandate (b) thin read channel; O2/F27; O10/F25; W5/F7 (gives the soft lane a channel). The
   strongest architecture-over-supervision lever and the H3 experiment.
2. **Mechanism.** Move from one-shot prefix prepend to a **per-layer cross-attention read**: the re-encoded
   k=256 facts (and any non-raw lane) are read by the frozen decoder through a thin cross-attention block
   inserted at a few layers, instead of being concatenated once at the embedding level. Evidence computed once,
   read many times ([sun2024-youonlycacheon]).
3. **Code touchpoints.** This is **already scaffolded**: `models/injectors/kv_per_layer.py` (per-layer KV
   injection via `past_key_values`), `models/injectors/lora_cross.py`, `models/injectors/multi_layer.py`. Swap
   the injector type in `HASTEModel.__init__` (registry `build("injector", "kv_per_layer")`). Trainable: the
   per-layer projections + LoRA-r4 (kept). **Param budget:** kv_per_layer adds `num_layers × (kv_dim
   projections)` — measure; this is the main new cost. Backbone frozen. **Cacheability preserved:** the
   per-layer KV for a document is computed once and reused across queries.
4. **Training signal.** Interface loss (fact-QA + NTP) + CEPE's **copy-warmup** and **KL distillation to the
   frozen truncated-context teacher** (label-free, [yen2024-longcontextlan] — critical for QA/summarization).
   Generic: distillation target is the model's own full-context behavior, not task labels.
5. **Expected effect.** H3: shrink the `learned − generic` gap (currently 0.989 − 0.267). If a strong read
   channel lets even the A2 generic selector succeed, that is the central architecture-over-supervision result.
   Also expected to lift generative LongBench (0.142) and off-family prose.
6. **Evaluation.** Re-run the F28/O11 control (generic vs needle-supervised) **under B1** — the decisive H3
   cell. NIAH/RULER no-regression; LongBench; PPL within-backend.
7. **Risk & kill-criterion.** Adds compute → deepen the 0.636× hole (pair with Y1/Y2). Kill if it does not
   shrink the H3 gap AND does not lift any off-family/generative cell. Re-validate F4 (manifold landing) since
   the read path changes.
8. **Dependencies.** Multiplies with A2/A4 (H3). Enables B2/B4. `B2 ⊗ old soft prepend`.
9. **Prior art.** `hybrid-raw-soft-compression.md` P2; [yen2024-longcontextlan] (CEPE), [sun2024-youonlycacheon]
   (YOCO), [zhang2025-beacon].

#### B2 ★★ KV-activation carrier replacing the inert soft-prompt lane

1. **Targets.** F7/W5/F26 (inert gist), O2/F27, O12.
2. **Mechanism.** Replace the m=64 *soft-prompt* lane with a Beacon/UniGist-style **per-layer KV-activation
   carrier**: compress each re-encoded chunk into a few activation slots read via B1's cross-attention, instead
   of a single soft state prepended once. The strong members of the compression family live in KV-activation
   space, not soft-prompt space.
3. **Code touchpoints.** `models/injectors/kv_per_layer.py` (carrier), `models/encoders/*` (the chunk→slots
   compressor), `models/haste_model.py` `enable_two_lane`/`set_memory_dropout` (the gist-on/off control must
   still work for the F26 ablation). Trainable: carrier projections + LoRA. Backbone frozen.
4. **Training signal.** B3's reconstruction + distillation (never the old generic gist-QA loss).
5. **Expected effect.** Re-test whether the lane stays inert when given capacity + a real channel. **Must beat
   fact-only 0.982** (DEC3/F26 bar) to earn a place; otherwise it stays a control.
6. **Evaluation.** Two-lane vs fact-only on NIAH (the 0.982 bar) + LV-Eval/LongBench (where the raw lane fails).
   Gist-on/off toggle (the F26 machinery, fail-closed `INVALID_NOOP_TOGGLE` guard).
7. **Risk & kill-criterion.** **Highest-risk in B.** Kill from headline if it does not beat 0.982. Counter-evidence:
   Beacon/UniGist won at ×4–×8 with full-param training; HASTE runs at 25.6–102× with rank-4 LoRA — the regime
   may not transfer ([lester2021-prompttuning]: soft fails at 1.5B).
8. **Dependencies.** Requires B1. `⊗` old soft prepend. Composes with B4.
9. **Prior art.** `hybrid-raw-soft-compression.md` P2/P4; [zhang2025-beacon], [deng2025-unigist], [ge2024-icae].

#### B3 ★★ Reconstruction + distillation objective for the revived lane

1. **Targets.** W5/F7, O2 hardening; closes the "generic-objective trap."
2. **Mechanism.** Train any revived lane (B2/B4) with: ICAE's **AE + continuation** mix; Deng's **snippet-local
   AE** (each slot reconstructs its own span via a deliberately weak decoder, +21.4 abs synthetic recall @r4);
   CEPE **KL distillation** to the frozen truncated-context teacher. Optionally cycle-consistency
   ([wang2025-r3mem]).
3. **Code touchpoints.** `models/icae.py` (AE machinery already exists), `training/` loss assembly. Reuse PG19
   chunks; no new corpus.
4. **Training signal.** Reconstruction/reversibility — generic, label-free, **not** gist-QA. Argument: directly
   tests whether *reversibility* (not capacity) is what makes soft memory non-inert, while avoiding the F28/
   generic-ICAE-0.000 trap.
5. **Expected effect.** Convert "inert" into a *mechanistic* claim (Deng's reconstruction probe: even a full
   decoder recovers <40% tokens @r8, 10% @r32). Either rescues the lane (beats 0.982) or hardens F7/F26.
6. **Evaluation.** Deng reconstruction probe on the m=64/KV lane; then the 0.982 bar.
7. **Risk & kill-criterion.** Kill the lane (not the probe) if reconstruction stays at floor.
8. **Dependencies.** Required by B2/B4 to be admissible.
9. **Prior art.** `hybrid-raw-soft-compression.md` P1/P4; [deng2024-gistfailures], [ge2024-icae],
   [yen2024-longcontextlan], [wang2025-r3mem].

#### B4 ★★ xRAG-style query-aware evidence slot (off-family prose)

1. **Targets.** O10/F25 (the 0.000), F14 (generative).
2. **Mechanism.** Inject a single [xu2024-xrag]-style projected dense (SBERT) embedding of the query-relevant
   span through a 2-layer MLP, *alongside* the raw tokens, read via B1. The raw lane dies off-family because the
   selector mis-fires under KPR/CFI; a query-grounded soft slot recalls *without* the selector firing.
3. **Code touchpoints.** New `models/encoders/xrag_slot.py`; injected through B1 channel. Trainable: 2-layer
   MLP projector + LoRA. SBERT frozen (already used in baselines `evaluation/baselines.py`).
4. **Training signal.** Existing needle data + LV-Eval-style off-family synthetic; self-distill from the
   full-context teacher (xRAG pattern). Query-grounded retrieval signal (mandate-acceptable), not needle labels.
5. **Expected effect.** xRAG added +16.2% at 178× compression — directly targets the prose/relational signal
   the raw lane drops. Target: LV-Eval KPR off 0.000 even when A1 alone is insufficient.
6. **Evaluation.** LV-Eval 16K/32K, LongBench; ablation slot-on/off.
7. **Risk & kill-criterion.** A soft slot risks the same inertness (F26). Kill if it does not move LV-Eval/
   LongBench. It is query-grounded (xRAG's own positive control), which differentiates it from the inert PG19
   gist-QA lane.
8. **Dependencies.** Requires A1 (`h_q`) + B1. Composes with B2.
9. **Prior art.** `hybrid-raw-soft-compression.md` P3; [xu2024-xrag], [reimers2019-sbert].

#### B5 ★★ Compact-position re-indexing of injected facts  *(= X1) — [R2: DOCUMENTED-NULL AUDIT/CONTROL, not an active lever]*

> **R2 SUPERSEDED.** The M1 audit (verified) shows the default `prepend_hybrid` + `inherited_rope` path
> **already** assigns compact `arange` positions at both re-encode (`haste_model.py:265`) and injection
> (`prepend_hybrid.py:78-80`); `retained_position_ids` is ignored there. So the premise below ("injection
> position ids currently carry original document positions") is **false on the default path**, and
> `retained_position_ids = arange(k)` is a **no-op**. B5/X1 is retained as a **documented-null ablation row**
> (M1), not a claimed architectural lever; the real s_niah@32K fix is selection-side (boundary-overlap + dedup).

1. **Targets.** O12, mandate (d) position-OOD, F23 (s_niah@32K 0.994→0.833).
2. **Mechanism.** Assign the re-encoded top-256 facts **contiguous monotone position ids 0…255** inside the
   trained RoPE window (protect first ~4 as sink anchors) instead of their original 0…32K span ids; re-rotate at
   compact angles before the 14-layer re-encode/inject so frozen retrieval heads see in-distribution offsets.
3. **Code touchpoints.** `models/haste_model.py` `_reencode_retained` / `_reencode_with_full_context` use
   `torch.arange(S)` already for the re-encode pass — but the **injection** position ids
   (`retained_position_ids` passed to the injector) currently carry original document positions. The position
   schemes live in `models/position/` (e.g. `epl.py`, `relative_window.py`, `inherited_rope.py`). Add a
   `compact` position scheme or set `retained_position_ids = arange(k)` at injection. **Training-free** position-id
   remap (optional cheap LoRA refresh).
4. **Training signal.** None (position remap). Architectural, not task-fitting.
5. **Expected effect.** Lift s_niah@32K back toward 1.0 by removing the length-induced OOD component —
   *separating ratio from length* in the O12 confound.
6. **Evaluation.** RULER s_niah/mv/vt @4K–32K; ablation remap-on/off (the clean O12 lever).
7. **Risk & kill-criterion.** SelfExtend grouping has a precision ceiling at extreme length; kill if remap
   *hurts* in-window cells. Validate on retrieval, not PPL ([peng2023-yarn]: low PPL ≠ retrieval).
8. **Dependencies.** Orthogonal (⟂) to everything; compose freely. Pairs with X2 to fully separate the confound.
9. **Prior art.** `scaling-haste-past-32k.md` P1; [jin2024-llmmaybelonglm], [zhao2025-epl], [ding2024-longrope].

---

### Direction C — Budget & memory architecture

#### C1 ★★★ Cluster-then-allocate per-key sub-budgets

1. **Targets.** O9 (multi-key 0.300 vs full 0.817), O8.
2. **Mechanism.** Before top-k, cluster candidate tokens by the selector MLP's penultimate 256-d embedding into
   ~K groups (K = expected #keys or via an online threshold); allocate each cluster a floor of `256/K` slots +
   an importance-proportional bonus (HeadKV Eq. 4: `b = (b − b/β) + S·B`). The H2O-style partition applied to
   *distinct keys* instead of recency — one global argmax can no longer let one dense key monopolize the budget.
3. **Code touchpoints.** `models/retention.py` `merge_buffer` / `select_tokens` — insert a clustering +
   per-cluster top-k before the global `topk`. Reuse existing needle-trained MLP scores as importance `S`. No
   backbone touch, no new supervision (clustering on existing embeddings).
4. **Training signal.** None new (uses existing scores) — pure allocation architecture. Generic: a budget
   mechanism, not a label.
5. **Expected effect.** Move multi-key `0.300 → toward 0.817`. (Counter: more budget alone *hurts* at nk≥4 via
   attention dilution — partition, not enlargement, is the fix.)
6. **Evaluation.** RULER mk_niah @4K–32K (HASTE 0.483→0.300 baseline); the C-proposal multi-key probe;
   needle-blind control (Proposal C6-control) to scope allocation-vs-supervision.
7. **Risk & kill-criterion.** Per-segment/per-head budgets *hurt* paged-attention throughput via fragmentation
   ([cai2024-pyramidkv] App. R) — check FlashAttention compatibility (pair with C3/Y1). Kill if mk does not
   improve or throughput regresses past the Y-budget.
8. **Dependencies.** Composes with C2, C5, C4, A6. Independent of B.
9. **Prior art.** `fixing-haste-multi-key.md` P1; [zhang2024-h2o], [mohtashami2023-landmarkattent],
   [fu2024-notallheadsmat].

#### C2 ★★ Anti-redundancy saturation cap

1. **Targets.** O9, O7 (learned→oracle gap).
2. **Mechanism.** After scoring, before top-k, discount near-duplicate evidence for an already-covered key:
   maintain running per-cluster mass and apply `score · (τ/(τ + mass_key))` (BM25 tf-saturation idea) +
   optional IDF rarity weighting so distinctive needle tokens outrank filler.
3. **Code touchpoints.** `models/retention.py` (a few lines in the selection path); params `τ`, IDF table; no
   training.
4. **Training signal.** None (parameter-light). Generic anti-redundancy.
5. **Expected effect.** Spread the 256 slots across distinct keys; narrow the learned→oracle gap (0.989→0.993).
6. **Evaluation.** RULER mk; ablation cap-on/off.
7. **Risk & kill-criterion.** Could discount legitimate repeated evidence; kill if mv_niah (which needs many
   values of one key) regresses.
8. **Dependencies.** Requires C1 (per-cluster mass). Composes with C5.
9. **Prior art.** `fixing-haste-multi-key.md` P3; [robertson2009-bm25].

#### C3 ★★★ Contiguous block selection (NSA l'=64)  *(= Y1 kernel)*

1. **Targets.** O9 (keep spans intact), W7/O4/F20 (kernel), O12.
2. **Mechanism.** Replace flat top-k of *scattered individual tokens* with selection of **contiguous 64-token
   blocks** (top-n blocks summing to ~256), à la NSA `l'=64` / InfLLM-style blocks; re-encode under a
   block-sparse FlashAttention kernel. Simultaneously: keeps multi-key passages intact *and* turns the
   "dynamic fine-grained" worst-case kernel pattern into a block-form, FlashAttention-skippable one.
3. **Code touchpoints.** `models/retention.py` selector emits block scores (mean of per-token logits) + a
   block-pooling layer; `models/haste_model.py` `_reencode_retained` runs a block-sparse kernel. Re-train the
   selector with a **block-coverage loss** so blocks don't bisect needles. Backbone frozen; LoRA unchanged.
4. **Training signal.** Same needle/generic corpus at block granularity — *architecture* change (granularity),
   not new task labels.
5. **Expected effect.** Multi-key recovery (contiguous keys survive) + re-encode IO drops `∝ s` — potentially
   flipping 0.636× to a speedup at ≥32K.
6. **Evaluation.** RULER mk + s_niah@32K (fragmentation helps 0.994→0.833); measured throughput vs
   FlashAttention full-attention baseline.
7. **Risk & kill-criterion.** **Coarse blocks could blunt the precision that makes HASTE win** (selection is
   the causal asset, F5/F21). Kill if NIAH/mk regress >δ. Mitigation: keep a small fine-grained branch (NSA's
   own fix) if needed.
8. **Dependencies.** Same change as Y1. Enables C6 (clean streaming segments). Composes with C1.
9. **Prior art.** `making-haste-fast.md` P2; `scaling-haste-past-32k.md` P4; [yuan2025-nativesparseat],
   [jiang2024-minference10], [dao2022-flashattention], [xiao2024-infllm].

#### C4 ★★ Per-head / retrieval-head budget allocation

1. **Targets.** O9, O7, O10/F25.
2. **Mechanism.** Allocate the k=256 budget so each *active retrieval head*'s queried span is covered (weaker
   heads each hold a fragment), instead of one flat global top-k. Per-head, per-query block retrieval
   ([mohtashami2023-landmarkattent]) is the natural budget multiplier.
3. **Code touchpoints.** `models/retention.py` budget allocator keyed on the A4 retrieval-head map. Frozen
   backbone; allocation logic only.
4. **Training signal.** None (allocation by head role). Generic.
5. **Expected effect.** Multi-key + off-family fragment survival.
6. **Evaluation.** RULER mk; LV-Eval; per-head coverage diagnostic.
7. **Risk & kill-criterion.** Per-head selection forces loading the *union* of heads' picks (FA-hostile unless
   group-shared, [yuan2025-nativesparseat]). Kill if throughput regresses; prefer GQA-group-shared blocks.
8. **Dependencies.** Requires A4. Composes with C3 (group-shared blocks).
9. **Prior art.** `off-family-multihop-generalization.md` P5; `fixing-haste-multi-key.md`;
   [mohtashami2023-landmarkattent], [wu2024-retrievalheadm], [xiao2024-duoattention].

#### C5 ★ Density-adaptive per-segment k

1. **Targets.** O8, O9, O12.
2. **Mechanism.** Partition context into segments; score each by summed selector logit; give the top-25% densest
   segments 2× the per-segment budget of the bottom-50% while holding global 256 fixed (AdmTree allocation,
   minus the soft substrate).
3. **Code touchpoints.** `models/retention.py` allocator; uses existing scores; no training.
4. **Training signal.** None. Generic allocation; decouples budget from raw length (helps O12).
5. **Expected effect.** Budget concentrates where needles cluster; +2.4 LongBench pts in AdmTree's ablation
   (mechanism transfer, not magnitude).
6. **Evaluation.** RULER mk/mv; O12 ratio-vs-length probe.
7. **Risk & kill-criterion.** AdmTree is all-soft, ROUGE-L scored, no multi-key numbers — borrow mechanism
   only; kill if exact recall regresses.
8. **Dependencies.** Composes with C1/C2.
9. **Prior art.** `fixing-haste-multi-key.md` P5; `scaling-haste-past-32k.md`; [li2025-admtree].

#### C6 ★ Bounded compressive/associative memory side-lane  *(HIGHEST RISK — DEC3 tension)*

1. **Targets.** O10/F24 (cross-segment, multi-hop), O12 (length-decoupled), scaling ≥32K.
2. **Mechanism.** Swap the dead m=64 gist lane for a small Infini/Titans/ARMT-style **constant-size
   compressive/associative memory** (one LoRA-learned per-head gate β fusing re-encoded raw facts vs a memory
   read-out) that accumulates over segments while the k=256 selector still extracts exact facts. The memory
   carries *non-needle* cross-segment context the raw lane misses.
3. **Code touchpoints.** `models/accumulators/neural_memory.py` / `multi_timescale.py` (already present!),
   `models/injectors/kv_per_layer.py`, a per-head gate. Backbone frozen, LoRA + gate trainable.
4. **Training signal.** Interface loss + per-head gate; reconstruction (B3), never gist-QA. Generic.
5. **Expected effect.** Streaming path toward 32K–1M and multi-hop; holds summary length-constant (clean O12
   lever).
6. **Evaluation.** **Must clear F26's bar: beat fact-only 0.982 on NIAH** before earning a headline slot;
   BABILong qa2; the gist-on/off toggle.
7. **Risk & kill-criterion.** **Directly contradicts DEC3/F26** — the m=64 soft lane is already inert/harmful,
   and Titans/Infini *trained* the memory (HASTE freezes). **Kill from the paper** unless it beats 0.982 *and*
   adds an off-family/multi-hop cell. This is explicitly the highest-risk item; report a negative as confirming
   F26 at higher capacity.
8. **Dependencies.** Best after C3 (clean streaming segments) + B1/B2 (read channel). `⊗` DEC3 raw-only.
9. **Prior art.** `scaling-haste-past-32k.md` P6; [munkhdalai2024-infini], [sun2024-titans], [rodkin2024-armt],
   [bulatov2022-rmt].

#### C-control ★ Needle-blind multi-key probe (scopes the win)

1. **Targets.** W1/O11, validates C1–C5.
2. **Mechanism.** Run the winning budget machinery (C1) with clustering driven by **accumulated attention**
   (needle-blind), not the supervised MLP. If budget architecture alone clears the multi-key bar without needle
   labels, that extends the architecture-over-supervision story; if it collapses, supervision is load-bearing
   here too.
3. **Code touchpoints.** `models/retention.py` (swap the cluster driver). No training.
4. **Training signal.** None (label-free control).
5. **Expected effect.** Quantifies how much of the O9 gain is allocation vs supervision.
6. **Evaluation.** RULER mk, paired vs the supervised C1.
7. **Risk & kill-criterion.** N/A (a control; both outcomes informative).
8. **Dependencies.** Requires C1.
9. **Prior art.** `fixing-haste-multi-key.md` P6; [mohtashami2023-landmarkattent], F28.

---

### Cross-cutting lever 1 — Position & ≥32K scaling

**X1 = B5** (compact-position re-indexing) — see card B5. *[R2: documented-null audit/control, not an active
lever — positions are already compact on the default path; the s_niah@32K fix is selection-side (M1
boundary-overlap).]*

#### X2 ★★ DCA/YaRN-extended-base control

1. **Targets.** O12 (separate fixed-budget win from base collapse), O6.
2. **Mechanism.** Run the *full unchanged* HASTE pipeline on a DCA- or YaRN-extended Qwen2.5-1.5B that holds
   flat PPL to 32K–128K (training-free, FlashAttention-compatible, zero added params). If HASTE's Δ+0.383/+0.250
   *shrinks* once the base no longer collapses, the "fixed-budget accuracy" framing tightens to mv/vt.
3. **Code touchpoints.** Eval-time base wrapper (DCA position rewrite / YaRN config); selector + re-encode +
   LoRA unchanged. New `scripts/eval_ruler_dca.py` variant.
4. **Training signal.** None (eval-time base swap). Pure control.
5. **Expected effect.** Disentangles O12; pre-empts the O6 cross-backbone challenge.
6. **Evaluation.** RULER mv/vt/s @32K on extended vs vanilla base; **validate on retrieval, not PPL**.
7. **Risk & kill-criterion.** A position-extended base may look competent on PPL yet still fail retrieval
   (confound only partly resolved). Report honestly.
8. **Dependencies.** ⟂ all. Pairs with X1.
9. **Prior art.** `scaling-haste-past-32k.md` P2; [an2024-trainingfreelo], [peng2023-yarn], [ding2024-longrope].

### Cross-cutting lever 2 — Efficiency

**Y1 = C3 kernel** — block-sparse FlashAttention re-encode (see C3).

#### Y2 ★ SSD chunked re-encode kernel
1. **Targets.** W7/O4/F20, O12. 2. **Mechanism.** A/B-test the dense 14-layer SDPA re-encode against Mamba-2
SSD block-decomposition (matmul-friendly, ~6× FA-2 at 16K). 3. **Code.** `models/haste_model.py`
`_reencode_retained` kernel swap; re-validate F4 manifold landing on NIAH first. 4. **Signal.** None.
5. **Effect.** Sub-quadratic re-encode. 6. **Eval.** Throughput + NIAH no-regression. 7. **Kill** if F4 breaks.
8. **Deps.** ⟂. 9. **Prior art.** `making-haste-fast.md` P3; [dao2024-mamba2].

#### Y3 ★ DuoAttention head split under the frozen read
1. **Targets.** W7/O4. 2. **Mechanism.** Route the full-context frozen read through retrieval/streaming head
split (O(1) sink+recent for streaming heads), ~1.7–2.2× prefill, FA-2 compatible, decoder frozen. 3. **Code.**
read pass in `models/haste_model.py`; fit few-thousand per-head gates. 4. **Signal.** Output-deviation gate fit
on synthetic passkey, decoder frozen. 5. **Effect.** Speeds the dominant read overhead. 6. **Eval.** Throughput
+ NIAH. 7. **Kill** if near-lossless fails. 8. **Deps.** Informs C4. 9. **Prior art.** `making-haste-fast.md`
P4; [xiao2024-duoattention].

#### Y4 ★ KV quantization (3-bit) to make ≥32K runnable
1. **Targets.** W7/O4 memory leg, O12. 2. **Mechanism.** KVQuant 3-bit per-channel pre-RoPE (4.8×, <0.1 PPL) on
the frozen backbone during the full-context read. 3. **Code.** read pass; post-hoc, 16-sample calibration.
4. **Signal.** None. 5. **Effect.** Removes the OOM wall so the F23 accuracy edge is measurable at real 32K.
6. **Eval.** Peak memory + accuracy. 7. **Kill** if PPL/recall degrades. 8. **Deps.** ⟂; enables X2/C6 at 32K.
9. **Prior art.** `making-haste-fast.md` P5; [hooper2024-kvquant].

#### Y5 ★ Honest Θ(k²) vs Θ(N²) framing
1. **Targets.** W7/O4 framing. 2. **Mechanism.** Report "one fused full-length read + a tiny Θ(k²) re-encode",
benchmark TTFT/throughput **against sparse prefill** (Minference 3.2–4.3× TTFT), not only dense. 3. **Code.**
analysis only (DEC4). 4. **Signal.** None. 5. **Effect.** Honest narrative satisfying "no speed claim beyond
measured." 6. **Eval.** Reported FLOPs/IO model + measured numbers. 7. **Kill** N/A. 8. **Deps.** ⟂.
9. **Prior art.** `making-haste-fast.md` P1/P6; [dao2022-flashattention], [jiang2024-minference10].

---

## C+. POST-DEC18 OPTION EXPANSION (2026-06-29 deep-research; full note: `research/design_notes/research_directions_post_dec18.md`)

After the five sharp negatives ([F28]/[F30]/[F31]/[F32]/[F33]) + [DEC18], an 8-region wiki mine (98 mechanisms
→ 9 candidates → 18-lane adversarial verify) reframed the frontier. **The wall is one number to move:**
`value-in-top-256 = P(needle ∈ retained 256) = 0` at 16–32K (ambient PG19 long-range tokens swamp ONE global
pool). Every candidate sits on exactly one of **three axes**, each with a characteristic honest failure:
- **SCORE** (reweight the per-token score — M3b/A1, S7 query-PMI, S8 hard-negative recipe): lifts the needle
  *in the same pool* → the wall **RELOCATES** (needle still loses one global competition; [F22] precedent).
- **MECHANISM** (partition the budget with FLOORS / coarse-to-fine / per-head / learned allocator — S1/C7,
  S9, S3): needle competes *locally* inside a routed block → wall relocates **one level deeper** (to routing);
  any query/attention routing score is **§A.4-HIGH-risk**.
- **READ / decode-time DISSOLVE** (per-layer / per-step re-selection — S10; larger read tier — S2→M5): the only
  axis that *dissolves* rather than relocates the one-shot single pool (read-wall/[M5] territory; per-step
  re-encode unaffordable; 7B→1.5B transfer unverified, [O6]).

**D0 ★★★ — the cheap diagnostic battery (M2.5; do FIRST, ZERO training GPU; gates every expensive build).**
An inference-only `value-in-top-256` probe on the frozen checkpoints + the 4 D1 cells, under four regime
perturbations — the union of the Step-0 pre-checks of S1/S9/S10/S3: **(a)** floored per-segment reallocation of
the existing scores (G∈{16,32,64}) → is the wall the global POOL or the SCORE?; **(b)** budget-size K-sweep
{256,512,1024} → is multi-key collapse a size or allocation problem ([O9])?; **(c)** per-layer re-score the kept
set against the live query (EM-LLM-style) → is `=0` a ONE-SHOT-selection artifact?; **(d)** retrieval-head
needle-firing pre-check at 16–32K. **Branch logic:** (a)>0 ⇒ MECHANISM live (fund S1/S9); (c)>0-only-per-layer
⇒ one-shot artifact (fund S10, compose [M5]); **ALL stay 0 ⇒ [DEC18] sharpens to "selection-at-length needs
supervision even under per-segment floors, larger budgets, and decode-time query conditioning"** — a strictly
stronger consolidated negative + the cleanest **W1** rebuttal. **H\*-validity:** arms reusing the needle scorer
are CEILING probes; the H\*-valid versions drive the within-segment score from the **A2 target** (run both).
~2–6 GPU-h, no training.

**New cards (full spec + wiki grounding + falsifiable tests in the design note):**
- **C7 (S1) ★★★** — query-aware coarse-to-fine budget with per-block reserved FLOORS (fine-select tokens
  *within* routed blocks; distinct from the closed C3/[DEC16]). The strongest selection-axis regime-changer;
  composes with M3b/A1. Honest caveat: relocates the wall to Stage-0 routing. H\*-valid leg = the needle-BLIND
  floored-partition control (a hard dissociation vs the query-aware arm).
- **Decode-time branch (S10) ★★★** *(NEW)* — per-layer / per-decode-step query-conditioned re-selection
  (EM-LLM/InfLLM). The only lever that *dissolves* the single pool. Affordable form = a per-layer KV read tier
  (= the re-scoped S2) → most likely earns an **[M5]/read-channel** claim, not a selection headline. Lead with
  the D0(c) probe.
- **S9 ★★** — learned differentiable query-conditioned budget ALLOCATOR (first to vary the *mechanism*, not the
  score; per-segment floors + straight-through top-k). Its D0(a) local-vs-global decomposition is the decisive
  cheap asset; learned allocator is the upside.
- **A8 (S8) ★★** *(NEW, Direction A)* — hard-distractor / negative-aware contrastive TRAINING recipe on M3b
  (CFI/NoLiMa/IN² negatives, no needle template). The cleanest **W1** rebuttal; **query-aware SUPERVISION-recipe
  H\* leg (NOT label-free)**; NECESSARY-NOT-SUFFICIENT (must compose with a regime-changer). Score-axis.
- **A3=S7 ★** — query-PMI feature for the M3b head (the query-conditioned twin of refuted TIE); a FEATURE only.
- **S3 ★** — query-conditioned retrieval-head per-head floored budget (§A.4-HIGH → contrast/localizer; D0(d) first).
- **S5/C1 ★** — cluster-then-allocate per-key sub-budgets — an **[O9] multi-key lever ONLY, NOT a [DEC18] escape**.

**Re-files:** S2 (two-tier read) → the **[M5]/B1 read leg** + S10's affordable build-out (its Step-1 = the
[O17] budget-swamp diagnostic = D0(b)). S6 (xRAG slot) → an M7-gated read lane (LV-Eval floored → re-target a
non-floored generative cell). Larimar adaptive-K → D0(b).

**What NOT to try (exhausted rungs; see the note §"What NOT to try"):** EpiKV / any query-BLIND
representation-change/surprise/PPL/TIE/downstream-Δ selector (DEC18 class — gate-passing ≠ sufficiency); raw
attention-voting as a target (W4/[O3]/[F22] + §A.4-fail); soft gist as the exact-fact carrier (DEC3/[F27]);
position-only RoPE rescaling as a SELECTION fix; depth-pyramid (across-LAYER, not across-pool) budget; importing
7B+ instruct end-to-end numbers as transfer evidence (borrow MECHANISMS, never numbers).

**Sequencing (the note's ranking):** **D0 first** (it sequences + is itself a publishable localization) → then,
if an axis is live: S1/C7, S10, S9 (Tier 1) → S4, A8, S7, S3, S5 (Tier 2). Honest priors lean
SCOPED/6th-negative-that-localizes; EARNED not assumed. This expansion is a DIRECTION note, not yet ratified
milestones (each card runs the normal gate-FIRST + R3 verdict + F27 parity before any headline).

---

## C++. POST-[F36]/[DEC19] SFT-RECOVERY REFRAME (2026-06-30 user directive; full note: `research/design_notes/sft_recovery_directions_post_dec19.md`)

The §C+ expansion (and the whole H\* program, DEC15) chased a **label-free** match to needle-supervision — now
**CLOSED, five+ ways** ([F28]/[F31]/[F32]/[F33]/[F34]/[F35]). **But every negative held supervision OFF** ([F35]
floored on a LABEL-FREE A2 target despite a query-aware architecture). The user reframes the goal: **HOLD FIRM
that a method/architecture recovers ORIGINAL HASTE (NIAH/RULER ≈ 0.987–0.989, [F21]/[F27]) WITH SFT — and the
contribution is its W1-CLEAN form.** SFT is the one un-refuted axis ([F21]'s `learned` 0.989 PROVES a supervised
score ranks the needle; [F34] CEILING 0.88–0.95). [F36] licenses it: the needle is content-reachable in a large
tier (T≥1024) but query-INVARIANT (`actual−wrong=+0.000`) → **supervision supplies the missing query-extraction.**

**THE DISCIPLINE SHIFT (the crux; the panel rules on it at the E0 design).** For an **openly-supervised** leg,
the **§A.4 disjointness gate is NOT the admissibility bar** (the method is *admittedly* supervised — correlating
with needle/attention anchors is the point, not smuggling). §A.4 still BINDS any leg that CLAIMS label-free
([DEC15] symmetric clause). The bars that REPLACE it for supervised legs:
- **RECOVERY = F27 parity** (match the needle-supervised selector on NIAH/RULER @16–32K, δ≤0.05);
- **W1 = off-family TRANSFER** (trained on a HETEROGENEOUS, eval-family-blind, hard-negative corpus with NO NIAH
  templates; demonstrating LV-Eval-KPR / BABILong / NoLiMa generalization, 10-gram-filtered) — *the W1 KILL is
  transfer*;
- **CAPACITY control = the de-id / KPR-rename / NoLiMa-lexical-decoupled dissociation** (discrimination vs
  eval-family-template memorization — replaces the [F35] h_q-ablation).

Two published existence proofs of W1-clean supervised recovery on a FROZEN base (engineer-verified to the wiki):
**DuoAttention** (synthetic-recall distillation ≫ LM loss, frozen weights, 40.21 vs 40.08 LongBench, MMLU 79.35
vs 79.38) and **IN²/FILM** (a data recipe on a frozen arch flattens the position gap 56.2→13.9, MMLU 59.3→59.2).

**Cards (full spec in the note):** **E0 ★★★** — the cheapest-decisive FIRST experiment: ONE M3b-budget run of the
**A8** head on an eval-family-blind no-NIAH corpus, scored on F27 parity AND the held-out transfer battery (the
union of the recovery + W1 questions; design `REQ_2026-06-30_05_e0-a8-sft-recovery`, in panel). **A8 (lead)** —
hard-negative contrastive SUPERVISED selector (the ratified A1 head; NEW corpus + margin loss; corpus = LOCAL/
programmatic, NO external API). **M5-SUP** — the [F36]-motivated SUPERVISED per-layer read (the [DEC19] M5
objective swapped from label-free to the A8 target — escapes M5's pessimistic prior). **C7-SUP** — supervised
floored routing (NSA-grounded). **IN²-SEL** — the off-family TRANSFER engine (fund if A8 clears parity but
transfer lags). Tier 2: S3-SUP (the (r,c1,c2) reasoning-retrieval TARGET), S9 (supervised allocator), S4
(draft-conditioned 2nd pass), S7 (query-PMI feature). **NOT to try:** any label-free selection signal (closed);
a NAIVE needle-on-NIAH selector (recovers but W1-vulnerable by construction — the whole point is the W1-clean
form); calling a supervised leg "label-free" (false). Honest priors are **conviction-forward**: parity-LIKELY
(it is supervision), TRANSFER the genuine unknown — even the worst case (parity ✔, no transfer) kills W1 the most
directly available way. Direction note, not yet ratified milestones; E0's design is in the all-Claude panel.

---

## D. Staged implementation & training pipeline

**Discipline:** cheapest-decisive-first (the project's probe-sequence norm). Each milestone names the code
change, the training run (**headline arms train on PG19 train / generic only**), the pre-registered gate, and
the comparison artifact against existing results. **Every learned-component milestone runs the ablation ladder.**

### The ablation ladder (run at every selector/read-channel milestone)

The *same architecture* evaluated with four selector/supervision arms on identical cells:

| Arm | Role | Training signal | Decision use |
|---|---|---|---|
| **needle-supervised** | contrast (labeled-adaptation) | synthetic needle BCE (current `learned`) | upper anchor; NOT headline |
| **generic / self-supervised** | **HEADLINE** | A2 `log p(y\|span,q)` (+A4/A5), PG19 only | the claim |
| **label-free** | floor / control | NER / passage-anomaly / leverage (existing) | the floor; EM-best = **0.327** (`passage_anomaly`), random ≈ 0.267 |
| **oracle** | upper bound | ground-truth needle positions | ceiling |

Pre-registered decision rule (mirrors the project's): **HASTE_CLEARS / MATCHES / INDETERMINATE**, **δ=0.05 EM**,
δ_ret=5pp full-needle retention, **paired-bootstrap CI + Holm-corrected McNemar**, 3 *trial* seeds (42/137/2024),
≥2 *training* seeds for new learned components. Predeclare the rule before seeing eval numbers.

### Milestone sequence

**M0 — Plumbing & re-measurement (zero/low training).**
- Code: thread `h_q` (question tokens) through `eval_selector_panel_w1.py` + `niah_trials.py`; confirm both
  added passes are FlashAttention-backed and re-measure throughput vs a **FA full-attention** baseline (Y5/Y1
  audit); regenerate `paper_results_haste_eager.json` `_meta` (the O5 hygiene follow-up).
- Gate: corrected throughput baseline recorded; harness emits `h_q`. Artifact: re-measured W7 number.

**M1 — Boundary-overlap selection fix + compact-position NO-OP audit (training-free).** *Cheapest decisive fix.*
*(R2: re-scoped — the audit shows positions are already compact, so the literal compact scheme is a
documented-null ablation row; the real s_niah@32K cause is chunk-boundary answer-bisection in the flat top-k
selector, fixed selection-side.)*
- Code: boundary-overlap selection windows (`sequence[c*C : c*C + C + overlap]`) so a boundary-straddling needle
  is visible in ≥1 window, **with position-keyed dedup in `merge_buffer`** (currently no dedup) so overlap
  tokens count once against k=256; + a unit test. The `compact` scheme lands as a verified no-op row.
- Gate (R2 numeric, machine-checked by `scripts/analyze_m1_overlap.py`; chunk size C=2048): **HASTE_CLEARS**
  iff (1) every depth=0.5 @32K per-trial that failed under overlap=0 recovers **in every seed**, (2) the F26
  mechanism check holds (the recovered prediction contains the full gold answer — bound to the verdict), (3)
  **no per-trial 1→0 flip** on any in-window cell (depths 0.1/0.3/0.7/0.9 @32K + s_niah @4K/8K/16K), and (4)
  the `compact` arm reproduces overlap=0 per-trial @32K (the verified null). Retrieval EM, not PPL; McNemar
  reported for sensitivity only. Arms (overlap0/overlap64/overlap32/compact) are distinct stamped runs.
  Artifact: per-arm RULER JSONs + the verdict JSON, extending `paper_results_ruler32k_o10_stats.json`.
  The F23/O12 position-OOD→boundary-bisection re-attribution is a **separate ingestion (F29)**, not DEC15.

**M2 — C3/Y1 contiguous block selection (1 selector retrain).** *Accuracy + speed in one change; architecture-pure.*
- Train: selector at block granularity + block-coverage loss, PG19 generic corpus (+ needle contrast arm).
- Gate: mk_niah improves vs 0.300 AND measured throughput ≥ FA full-attention at ≥16K, NIAH no-regression.
  Artifact: multi-key + throughput panel.

**M3 — A1 query-conditioning head (1 retrain, both target arms).** *The query-blind fix; first decisive
SELECTION-lever test (NOT the integrated H\* verdict — that waits for M5/B1).*
- Train: A1 head; **headline = A2 generic target** (with the §A.4 disjointness gate logged + machine-checked,
  and the trained-scorer-output ex-post correlation), contrast = needle-supervised, plus label-free + oracle
  rows. **≥3 training seeds** for the headline generic arm (≥2 for contrast/floor).
- Gate: **H1** (per-cell paired non-inferiority, lower bound ≥ −0.05; saturated cells non-informative; ≥4
  non-saturated cells) **and H2** (KPR CI-lower>0 AND point ≥ 0.29; BABILong qa2 non-floored). Renders a
  **provisional selection-lever** verdict (`MATCHES`/scoped); the integrated H\* `earned`/`refuted` verdict is
  rendered at/after M5. Artifact: the headline ablation-ladder table on NIAH/RULER/LV-Eval.

**M4 — C1 (+C2) per-key budget (allocation only, optional retrain).**
- Code: cluster-then-allocate + saturation in `retention.py`; run the C-control needle-blind arm.
- Gate: multi-key toward 0.817; C-control quantifies allocation-vs-supervision. Artifact: O9 panel.

**M5 — B1 per-layer read channel (read-channel retrain).** *The strongest architecture-over-supervision lever.*
- Train: swap injector to `kv_per_layer`; copy-warmup + KL distillation; LoRA kept.
- Gate: **H3** — re-run the F28/O11 control under B1; the `learned − generic` gap must shrink materially vs
  0.722. Artifact: the H3 panel (generic vs needle-supervised, pre/post read-channel).

**M6 — A5/A2 generic corpus hardening + A6 draft pass + A7 gate (off-family/multi-hop).**
- Train: IN²-style generic corpus; A2 re-mined over it; A6/A7 inference loops.
- Gate: BABILong qa2 non-floored, LV-Eval off 0.000, throughput protected by A7. Artifact: off-family panel.

**M7 — B4 xRAG slot + B2/B3 revived lane (gated, high-risk).**
- Train: xRAG projector + KV carrier with reconstruction+distillation.
- Gate: **must beat fact-only 0.982** (B2) and move LV-Eval/LongBench (B4). Artifact: hybrid-lane panel +
  Deng reconstruction probe.

**M8 — X2 DCA/YaRN control + Y2/Y3/Y4 kernels + C6 (highest-risk, last).**
- Gate: X2 disentangles O12; C6 only enters if it beats 0.982 *and* adds an off-family cell. Artifacts: O12
  base-swap panel; efficiency panel; C6 verdict (likely confirms F26).

**Cheapest-decisive ordering rationale.** M1–M2 are (near) training-free and architecture-pure, fixing position
and the kernel/multi-key together. M3 is the decisive selection-lever H\* test. M5 is the decisive read-channel
H3 test. High-risk soft/recurrent items (M7/M8 C6) are last and gated by the 0.982 bar.

---

## E. Evaluation & pre-registration protocol

**Benchmarks & cells (reuse existing artifacts/harness):** NIAH single (teacher-forced per-digit EM, n=150/seed,
the canonical protocol) + full-needle retention %; RULER mv/vt/mk/s @4K/8K/16K/32K (generation EM, `eval_ruler_official.py`,
18K cap lifted); LV-Eval factrecall KPR @16K/32K (N=100 fixed, `eval_lveval.py`); BABILong qa1/qa2 dual-background
(PG19 + non-PG19, paired by `payload_id`, `eval_babilong.py`); LongBench (generative); PPL within-backend;
**measured** throughput (no unmeasured speed claims).

**Seeds.** 3 trial seeds 42/137/2024; ≥2 training seeds for every new learned component (A1/A2/A5/B1/B2/C3).

**Statistics.** Paired bootstrap 95% CI + Holm-corrected McNemar on per-trial arrays; max-statistic permutation
secondary for the selector panel. Saturated/floor cells flagged (no fine capability estimate).

**Headline rows on every H\* cell:** generic-headline (the claim) · needle-supervised (contrast) · label-free
(floor) · oracle (bound). Per [O10] panel-scope, also put an **oracle/control row on the mv_niah/vt @32K cells**
where HASTE beats full, so the "targeted-retention-beats-a-degraded-base, not circularity" reading is shown for
the RULER headline as it was for single-NIAH (F21).

**Decision rules (predeclared; R2-reconciled — these match `REQ_2026-06-26_01`/DEC15 and supersede any earlier
phrasing).**
- **H1 parity (non-inferiority):** per cell, the 95% paired-bootstrap lower bound of `EM_generic − EM_needle`
  ≥ **−0.05**; **saturated cells (1.000±0.000) are non-informative** (never positive evidence); a positive H1
  requires **≥4 non-saturated informative cells** (else INDETERMINATE); seed-conservative form = **min-over-seeds
  generic vs max-over-seeds needle** on **≥3 training seeds** (headline arm).
- **H2 off-family:** generic LV-Eval KPR **CI-lower > 0 AND point estimate ≥ 0.29** (BM25 band lower edge;
  CI-lower>0 but point<0.29 → INDETERMINATE); BABILong qa2 **non-floored** (EM ≥ max(base-1.5B qa2 floor + 0.05,
  0.10), McNemar by `payload_id`).
- **H3 gap-closure:** `(learned−generic)` under B1 < `(learned−generic)` without B1, CI-separated — computed
  **only against the M3 generic arm that passed the §A.4 gate**.
- **H\* verdict (full architecture, at/after M5):** **earned/`HASTE_CLEARS`** iff gate_pass ∧ H1 ∧ H2 under the
  full architecture (incl. B1); **M3 renders only a provisional selection-lever verdict (`MATCHES`/scoped), never
  `earned`.** **scoped/`MATCHES`** if only H3, or while integrated verdict pending. **refuted/published-negative**
  if a gate-passing generic arm cannot clear the **0.327** label-free floor (`passage_anomaly`) under the full
  architecture. **A gate-FAILING generic target → `INDETERMINATE` only** (uninformative F28 replication), never
  scoped/refuted/earned — on every cell incl. H3/M5.

**Anti-hacking checks (inherit project norms / DEC9 / DEC14).**
1. **No train-on-eval-family.** Headline selector trained on PG19 generic / IN² synthetic only; templates held
   disjoint from `RULER_FAMILY_TEMPLATES` (the `CLEAN_TEMPLATES` discipline) — enforced by the committed pre-GPU
   gate `scripts/check_template_disjointness.py` (fatal on overlap); no LV-Eval/BABILong labels.
2. **Frozen headline selector** runs all O10-style new-benchmark cells; any retrained-on-benchmark selector is a
   separate supervised-adaptation study, never headline ([DEC12](DECISIONS.md)).
3. **§A.4 disjointness gate (code-enforced):** upper-CI Spearman **< 0.3** vs **all five** anchors
   {`attn_h2o`, `attn_snapkv`, `attn_mass_mean`, `needle_supervised_target`, `recency_prior`}; logged pre-panel
   and machine-checked by `evaluation/paper_artifact.assert_disjointness_gate` (+ `verify_paper_artifact.py`),
   fail-closed; eval-JSON `_meta` carries the full-training-JSON hash + `gate_pass`; symmetric across all
   verdicts; trained-scorer output also gated ex-post.
4. **Held-out** PG19 `test` for eval, `train` for training (F17 leak discipline); fresh base reload per
   condition; `DROPOUT_SCHEDULE_CLEAN`; `_meta` provenance on every JSON; `--out`/no-clobber.
5. **Predeclare the decision rule** before seeing eval numbers; report `oracle` + label-free on the same cells.

---

## F. Risk register & honest-failure plan

The scientific payload is *where and why* a generic selector breaks, not just headline numbers. For each
direction, the negative outcome and how it is reported:

| Direction / item | Negative outcome | What it means | How reported (respecting DEC3/DEC14) |
|---|---|---|---|
| **A2 generic target** | floors at ~0.27 like F28 | supervision is irreducible *in this regime*; H\* refuted on the selection lever | a sharp, pre-registered negative localizing supervision; only valid if the disjointness gate passed (else uninformative replication) |
| **A1 query head** | regresses NIAH / no LV-Eval lift | query-awareness via learned fusion insufficient at 1.5B | report as the W4→O3 lesson extended; scope claims to where it helps |
| **B1 read channel** | H3 gap does not shrink | the one-shot prepend was not the bottleneck; supervision dominates | strong evidence *against* the architecture-over-supervision thesis — report prominently |
| **C1/C3 budget** | multi-key unmoved / throughput regresses | allocation is not the multi-key lever, or kernel cost dominates | C-control attributes gain to allocation vs supervision; report block-precision tradeoff |
| **B2/C6 soft/recurrent lane** | does not beat 0.982 | confirms F7/F26 at higher capacity/channel | hardens DEC3; the Deng reconstruction probe makes "inert" *mechanistic*, not anecdotal |
| **X1/X2 position** | s_niah@32K unmoved / win shrinks under DCA | wins were base-collapse, not retention | tightens the F23 framing to mv/vt; honest O12 disentanglement |

**Honest framing constraints carried throughout:** "generalizes" never smuggles in untested task-family
transfer; every proposal's counter-evidence (each synthesis article has a Counter-Evidence section) is carried
into its card's risk row; raw-token retention stays core (DEC3); the fact cache stays reusable across queries
wherever possible (A1/A6/B5 preserve it); efficiency cost must be earned (Y-lever pairing).

---

## G. Open questions deliberately left for HASTE v3

1. **Global synthesis / aggregation** (NoCha-type, RULER-CWE/FWE): the [karpinska2024-onethousandand] ceiling
   suggests a global-reasoning bottleneck no selector or read-channel obviously fixes; v2 routes these to full
   attention via A7 rather than solving them.
2. **True ≥64K / 1M streaming** at exact-retention quality: out of scale at 1.5B ([DEC12](DECISIONS.md)); the
   C6 memory side-lane is the contested seed but DEC3-tense.
3. **Cross-backbone transfer under the unified protocol** ([O6](OPEN_QUESTIONS.md)) for the v2 architecture
   (held; v2 changes the selector/read channel, so transfer must be re-checked).
4. **The mechanistically-disjoint supervision question in full generality**: even if A2 succeeds, whether *any*
   generic objective class suffices, or only downstream-likelihood-style targets, is left open.
5. **A learned, end-to-end-differentiable budget allocator** (vs the heuristic C1/C5): trainable budget
   partition under the frozen-decoder constraint.
6. **Generative-task parity** (LongBench, F14): v2's B-channel may narrow but is not expected to close the gap
   to BM25/SBERT; a generation-from-evidence head is v3 scope.

---

## Appendix — pointers (code & spine)

- Selector: `models/retention.py` (`LearnedTokenScorer`, `TokenRetainer.score_and_select`).
- Read/inject: `models/haste_model.py` (`_reencode_retained`, `forward_chunk`); injectors
  `models/injectors/{prepend_hybrid,kv_per_layer,lora_cross,multi_layer,gated_cross}.py`; positions
  `models/position/{epl,relative_window,inherited_rope,nope,learned_embed}.py`.
- Learned-compression baseline: `models/icae.py` (AE + full-FT modes).
- Harness: `evaluation/{niah_trials,ruler,longbench,paper_artifact}.py`,
  `scripts/eval_{selector_panel_w1,ruler_official,lveval,babilong}.py`, `scripts/analyze_*`,
  `scripts/verify_paper_artifact.py`.
- Spine: [FINDINGS.md](FINDINGS.md) (F1–F28), [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) (O1–O12),
  [DECISIONS.md](DECISIONS.md) (DEC1–DEC14); synthesis `haste-wiki/wiki/synthesis/*`; map
  `haste-wiki/wiki/haste-integration.md`.
