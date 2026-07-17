# RESEARCH PROMPT — a PAQ variant that BEATS ColQwen2 on longdocurl (training / architecture / maths / algorithms)

You are a research agent. Your mission: find a **variant or extension of PAQ** that **beats ColQwen2 on the
LongDocURL cell** of our long-document visual-QA benchmark, measured as a **doc-cluster paired-bootstrap
LB95 > 0** on accuracy. This is hard and has resisted several attempts; the person commissioning this believes a
successful variant exists and wants you to find it by going **beyond training-free selection** — into **training,
architecture, model maths, parameters, and algorithms**. Produce a research document with clear, ranked,
*implementable* extensions. Explore our internal wikis AND the public literature (you have internet access).

**This is an IDEATION + LITERATURE + DESIGN task. Do NOT run GPU jobs, do NOT touch git, and NEVER read or use the
sealed held-out pin `research/paqb_fresh_pin.json`.** Analyze existing artifacts, read the wikis, search the web,
and write the design document.

---

## 1. What PAQ is (the method you are extending)

**PAQ-KV, "prefill-once, ask-many":** for answering *many* queries about *one* long visual document with a frozen
**Qwen3-VL-8B** reader:
1. **Prefill** the entire document (all page images, ~30K–200K visual tokens) into a KV cache **once**.
2. **Per query**, score the retained KV blocks by the reader's own **question→content attention**, and **re-select**
   the most relevant **below-page 64-token KV blocks** (~5% of the document).
3. **Decode** the answer under a **restricted-attention 4D mask** over the *retained full-context* KV cache — the
   selected blocks are visible, the rest masked. No gathering/re-indexing → this **sidesteps M-RoPE** position issues
   and is **distinct from page-level selection** (e.g. CAPS) and from external retrieval (ColQwen2).
- The **mechanistic contribution** is **REVERSIBILITY**: re-selecting per query beats committing one selection for
  the whole document. This is confirmed on both cells and is the paper's crown jewel.
- Code: `scripts/paqc_spike.py` (the below-page harness: `preview_tok_scores` scorer, `block_scores_from_tokens`,
  `select_blocks`, `allowed_from_blocks`, `restricted_decode`), `scripts/paq.py` (the frozen `cluster_lb95`
  significance instrument — the ONLY valid one), `scripts/paqc_seg.py` (fresh-process GPU driver).

## 2. What is already PROVEN (the assets — build on these, don't re-litigate)

- **PAQ BEATS ColQwen2 on mmlongdoc** (dispersed multi-fact QA): paqkv@5% **0.404 vs 0.325**, delta **+0.079**,
  doc-cluster **LB95 +0.041**, 80 docs / 444 q — powered and adversarially audited (query-specific: a wrong-question
  control collapses it, ruling out leakage; reversible; below-page beats page-level). It **matches** the gold-page
  oracle at 5% budget.
- **Reversibility** (re-select > commit-once) is real on both cells (confirmatory 903/907 q; isolation LB95 +0.187).
- So a below-page reversible KV selector is a genuine method that beats a SOTA retriever **on the right regime**.
  The open problem is **the other regime, longdocurl**.

## 3. The longdocurl WALL — the precise target and WHY it resists (read carefully)

- longdocurl: paqkv@5% **0.5315** vs ColQwen2 **0.5124** → delta **+0.019**, **LB95 −0.019 (does NOT clear)**,
  80 docs / 463 q. full-context 0.5141; gold-page oracle **0.609**.
- **The real significance bar is delta ≥ ~+0.039** (doc-cluster bootstrap SE ≈ 0.020 at 80 docs; ≥ +0.040 at the
  sealed 73-doc cell). A convincing beat needs a **large** effect, not just more docs (clearing by docs alone needs
  ~320 docs for a discounted +0.02).
- **Why selection has little leverage here (measured):**
  - Only **~10%** of queries are *selection-capturable* (oracle correct, paqkv wrong). The whole selection-side
    headroom is concentrated there.
  - **~40%** of queries fail **even when the reader is given the gold pages at native resolution** — a
    **reader-CONVERSION wall**, not a selection wall. The reader cannot turn correct evidence into a correct answer.
  - High **per-doc variance**; large documents are a low-selection-leverage "dead zone" where every arm ≈ 0.48.
  - longdocurl is a **dense report/table** corpus (financial reports, manuals): evidence is 2-D and structural
    (a table cell needs its header; a figure needs its caption) — unlike mmlongdoc's atomic dispersed facts.

## 4. DEAD ENDS — do NOT propose these; we already killed them (learn from the failure modes)

1. **Pure-selection tweaks are exhausted.** Every pure-selection *oracle ceiling* (perfect per-query chooser) is at
   best **knife-edge**: a two-scorer union (V0 diffuse ∨ V1 sharp head) clears only at LB95 ≈ **+0.003** and needs an
   *undeployable* per-query oracle chooser + 2× compute. Scorer-ensemble, per-query budget-gate, and tile-vs-stripe
   geometry all have ceilings ≈ +0.02–0.024. **No deployable pure-selection rule is expected to clear.**
2. **A learned per-head selection MIXTURE (LoRA "B" lane) = STOP** — an off-benchmark 1152-head attention mixture
   **overfit** and did worse on transfer than a single external head. (Byproduct: a single head **L21.H18** transfers
   off-benchmark — a usable, if weak, asset.)
3. **Swapping in the sharp expert head L21.H18 as the block scorer (V1) = NO-GO** — it did NOT beat the diffuse
   scorer on longdocurl and it **HURT** mmlongdoc. **Lesson: recall-optimized selection ≠ accuracy-optimized.**
4. **Read-resolution (reading selected content at higher DPI) = structurally DEAD** — the corpus is JPG already at
   native resolution ≥ the prefill per-page pixel cap; there is no higher-DPI source. Do not revisit.
5. **A ColQwen2-hybrid ROUTER is off-limits as the headline claim.** The only *comfortably*-clearing lever we found
   is a router that *also runs ColQwen2* (paqkv∪ColQwen2 ceiling LB95 +0.061) — but that is an **ensemble/wrapper**,
   not a standalone PAQ method. Two independent reviewers judged "PAQ+ColQwen2 beats ColQwen2" ≠ "PAQ beats ColQwen2"
   and would reject it. **Your variant must be a method that beats ColQwen2 on its own** (you may *compare against*
   ColQwen2, and may use ColQwen2-style ideas, but the deliverable cannot be "add ColQwen2").

## 5. The FRONTIER to explore (we deliberately never went here — PAQ was training-FREE)

Because ~40% of longdocurl misses are **reader-conversion** failures and selection is near its ceiling, the untapped
levers are **on the reader and the reading process, not the selector**. Explore aggressively and concretely:

- **Training the reader for evidence→answer CONVERSION.** A small **LoRA / adapter** on Qwen3-VL-8B (trained
  strictly **off-benchmark**, e.g. on MP-DocVQA/DUDE, hashed against our eval docs; a fresh held-out doc set is
  reserved) that improves *reading fragmented/tabular evidence into answers* — attacking the conversion wall
  directly. Consider: instruction-tuning for grounded extraction; training under the **restricted-attention mask**
  so the reader learns to answer from sparse blocks; contrastive/consistency objectives.
- **Test-time training / test-time adaptation** on the single prefilled document (per-instance TTT) — the reader
  adapts to *this* document's layout/vocabulary before answering. (There is prior long-context TTT work; see the
  literature.)
- **Architecture of the restricted-attention decode / the mask.** Learned or structured masks; soft/graded masks;
  attention-temperature or logit adjustments on retained-vs-selected blocks; **layout/structure-aware** block
  selection and unmasking (promote a block's page/row-band/header/caption with it — "select evidence *with its
  structure*"); 2-D tile geometry tuned for tables.
- **Algorithmic reading:** **iterative / multi-hop re-selection** (draft an answer → re-score blocks conditioned on
  the draft → re-decode; reversibility applied *within* a query), confidence-gated second passes, agentic
  read-verify loops — for longdocurl's multi-page/multi-hop evidence (paqkv underperforms its own oracle most on
  ≥2-gold-page queries: 0.462 vs 0.535).
- **The maths of the scorer:** the question→content attention aggregation (which layers/heads, pooling, calibration,
  query representation), position/M-RoPE effects on below-page scoring, budget/threshold as a learned per-query
  function of document + query features.
- **Parameters/scale:** does a larger or differently-tuned reader convert better? Is the conversion wall
  model-capacity-bound? (Keep it a *method*, not just "use a bigger model" — but a reader-training recipe that a
  smaller model can run is fair game.)
- Invent your own directions. The goal is a PAQ variant with a plausible path to **delta ≥ +0.04** on longdocurl.

## 6. Resources to use

- **Internal wikis** (read these — curated, with math/synthesis/entities):
  `BASED/based-wiki/wiki/` (index.md, overview.md, papers/, concepts/, math/, synthesis/, comparisons/, log.md;
  already-ingested relevant papers include **han2026-star-kv**, **ni2026-refreekv**, **wang2025-mmlongbench**).
  Also skim `HASTE/haste-wiki/wiki/` (KV-cache / long-context compression & selection) and `LAGOM/lagom-wiki/wiki/`.
- **Program artifacts:** `BASED/research/design_notes/paqc_longdocurl_extensions_2026-07-17.md` (the CPU-analysis
  shortlist and failure taxonomy — supersedes it with training/architecture ideas it did not cover),
  `BASED/research/reviews/paqc_streamD_2026-07-17/sol_verdict.txt` (a reviewer's cross-family critique),
  the verdict JSONs (`paqc_*_verdict.json`, `paq_verdict.json`), and the retros in `BASED/retro/`.
- **The public literature (search the web):** recent work on long-document / multi-page **visual** QA, **KV-cache
  selection/compression** for VLMs, **visual document retrieval** (ColPali/ColQwen family), **test-time training**
  for long context, **layout-aware** document reading, **evidence-to-answer conversion / grounded extraction**, and
  **iterative/agentic retrieval-reading**. Cite specific papers; distinguish what is genuinely novel for PAQ.

## 7. Constraints & discipline (the mandate)

- **The mandate (non-negotiable):** submit a **method that BEATS ColQwen2** on accuracy with doc-cluster **LB95 > 0**.
  No boundary/parity paper; no ColQwen2 wrapper as the headline. Your variant must stand on its own.
- **Significance instrument:** doc-cluster paired bootstrap (`cluster_lb95`). Effect-size realism is mandatory —
  every proposed extension must state a plausible projected delta vs the **+0.04 bar** and a **cheap go/no-go gate**
  (what measurement would kill it fast). Rank cheapest-decisive-first.
- **Off-benchmark training only**, provenance-clean (hash any training data against our eval docs); a fresh held-out
  doc set is reserved for the final test — never tune on it.
- **Compute:** one **RTX PRO 6000 Blackwell 96 GB**; Qwen3-VL-8B; inference-only budgets have been ~1–3 GPU-hr per
  probe. Training must be feasible at this scale (LoRA/adapters, not full fine-tunes of huge models).

## 8. Deliverable

A research document (markdown) with:
1. A short synthesis of the **conversion-wall** framing and what the literature says about beating it.
2. A **ranked shortlist** of concrete extensions (training / architecture / algorithm / maths / params). For EACH:
   mechanism; **why it can crack longdocurl specifically** (tie to the conversion wall / structure / multi-hop /
   variance); **concrete implementation steps** (and a training recipe if it trains — data, objective, off-benchmark
   provenance, held-out plan); a **cheap falsification-first go/no-go gate**; an **honest projected effect size vs
   +0.04**; estimated cost; novelty + key related-work citations.
3. A recommended **cheapest-decisive-first probe** and an honest p(clears the +0.04 bar).
4. Explicitly flag any idea that would collapse into a wrapper or a known dead end, and how yours avoids it.

Be skeptical, quantitative, and concrete enough to implement. The bar is a *real, deployable, standalone* PAQ
variant with a credible path to a significant longdocurl beat.
