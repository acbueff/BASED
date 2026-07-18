# Track B — scoped one-cell mmlongdoc paper: prereqs plan (two-track hedge, 2026-07-18)

**Authorized:** human, 2026-07-18 ("Yes — two-track hedge"): run these IN PARALLEL with the longdocurl chase
(Track A), because the scoped **mmlongdoc-beat** paper (`BASED-PAQ-paper/paq_aaai.tex`) is the MODAL outcome
(~40-50%; honest full-both-cell mandate now ≤0.10-0.15) and these prereqs are needed for the deliverable
**regardless** of how the chase resolves.

**What the paper already has (in hand):** the confirmed, audited win — paqkv@5% **0.4042 vs ColQwen2 0.3254,
+0.079, doc-cluster LB95 +0.041** on mmlongdoc (80 docs/444 q); matches (not beats) the gold-page oracle at
5% budget; `paq_aaai.tex` (7pp) + `paq_living.tex` written & Sol-reviewed (~20-25%). **Sol's meta-review gap
list = exactly this note's scope:** sealed test + CAPS/BM25/2nd-reader baselines + systems eval.

**Reusable assets (do NOT rebuild):** `scripts/paq_efficiency.py` (systems eval), `paq_retrieval_arms.py` /
`run_baselines.py` / `eval_{kv,llmlingua,icae}_baseline*.py` (baseline arms), `paq_t_readeval.py` (expert-head
page select+read = the CAPS mechanism), `paq.py:cluster_lb95` (the ONLY significance instrument). Cached:
`paq_results.jsonl` (ColQwen2/full/oracle per q), `paq_retrieval_scores.json` (ColQwen2 per-page). All eval is
inference-only on the mmlongdoc cell (30-80 docs) → cheap GPU.

## Prereqs, priority-ordered (cheapest-decisive / highest-value first)

1. **CAPS baseline (REUSE — the KEY comparison; cheap).** CAPS (ACL 2026) = single-query attention page
   selection, which is PAQ-T's expert-head page-routing WITHOUT the multi-query amortization. Reuse
   `paq_t_readeval.py`: a CAPS arm = fresh per-query expert-head page-select + read @5% budget, no cache reuse.
   The paper's novelty rests on **paqkv ≥ CAPS on accuracy AND the amortization advantage** (one prefill,
   N reversible per-query re-selections). Must show paqkv is not just "CAPS with a cache."
2. **Systems / efficiency eval (REUSE `paq_efficiency.py`; cheap).** Prefill-once-ask-many amortization:
   wall-time / FLOPs / peak-mem of PAQ (1 coarse prefill + N cheap reversible decodes) vs ColQwen2
   (N per-query re-encodes) as a function of queries-per-doc N. This is the deployment story that makes the
   accuracy win matter; report the crossover N.
3. **2nd-reader generality (NEW build; strong claim).** Run paqkv@5%-selected content through a DIFFERENT
   reader (Qwen3-VL-32B, or a non-Qwen VLM) → show the selection helps a reader it was never tuned on →
   "the selection signal is reader-agnostic, not a Qwen3-VL-8B artifact." Fable build.
4. **BM25 lexical baseline (NEW build; honest-completeness).** Needs a per-page OCR text pass (none cached) →
   BM25 rank pages by query → read top-b. Expected weak on visual docs, but a required honest lower-anchor
   baseline (reviewers will ask). Fable build (OCR prep + BM25 index + read-eval arm).
5. **Sealed-test HARNESS (build now, RUN held).** Build + DEV-dry-run the one-touch confirmatory harness on
   the sealed 73/45 pin. **The actual sealed run stays HELD** (config freeze + Sol sign-off + ColQwen2 parity
   audit + human authorization; adversarial imputation per the frozen sealed protocol). Do NOT read the pin.

## Dispatch plan (economize: reuse arms = orchestrator runs; new builds = Fable)
- Orchestrator (me), under GPU lock, after the Track-A falsifier: CAPS arm (via `paq_t_readeval`) + systems
  eval (via `paq_efficiency`) on mmlongdoc — reuse, freeze bars first.
- Fable (ONE batched dispatch, after the falsifier result so both tracks' Fable needs go together): the two
  NEW builds — (a) 2nd-reader read-eval harness, (b) BM25-OCR baseline — each with a frozen bar + CPU selftest
  before GPU. Sealed-harness build can ride along (CPU + DEV-dry-run only).
- Every accuracy claim → `cluster_lb95` doc-cluster; mmlongdoc-only (the confirmed cell); off-meter Sol/codex
  review before believing any positive; sealed pin UNTOUCHED.

## Open framing calls (HELD for human)
- Which 2nd reader (32B same-family = capacity control; non-Qwen = strongest generality claim)?
- Sealed one-touch timing (only after the strongest config freezes — likely AFTER Track A resolves).
