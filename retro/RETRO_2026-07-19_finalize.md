# RETRO — 2026-07-19 (BASED-MM PAQ; red-team → N1 kill → scoped-paper finalize → headline scare cleared)

Frame: `retro/RETRO_FRAME.md`. Mandate (human): a NOVEL method that BEATS ColQwen2-fresh on ACCURACY, doc-cluster
LB95>0. The both-cell {longdocurl, mmlongdoc} mandate is exhausted; the scoped **mmlongdoc-only** result stands and is
being finalized. Session ran long + autonomous (human authorized "automate the remaining research" then disconnected).

## 1. What I accomplished
- **Onboarded cleanly** as the new orchestrator: resolved the coordination hazard (the prior orchestrator was still
  finishing — I held all writes until it committed, then took over on clean history) and got the governing unknown —
  **deadline = WEEKS+** (chase licensed, but low-p → cheapest-first + hedge).
- **Red-teamed the "one-more-idea" ideation** (`paqc_longdocurl_newattack_2026-07-18.md`): off-meter Sol + codex + my
  independent §1.2 recompute → **6 convergent catches**; both reviewers → a **corrected probe ladder** (falsifier-first,
  CI-gated) and, later, **FINALIZE / defer the X0-N2 probe**.
- **Killed N1 (the top new idea) cheaply + decisively** — a nomination falsifier (inference-only, 41 GPU-min):
  all-gold page-recall@8 = **0.767 < 0.85** bar; multi-gold collapse (≥3-gold = 0.245). Confirmed Sol's catch that
  P0's 0.906 was NOT top-K all-gold recall. Killed before building any `append_prefill` plumbing.
- **Two-track hedge (human): built + ran the scoped-paper baseline set** — BM25 **+0.193 [LB95 +0.152]**; CAPS
  **+0.048 [+0.009]** (after the recovered-rows fix → complete 444/444, missingness fragility resolved; renamed
  "training-free CAPS-style expert-head control"); PAQ budget-robust (beats ColQwen2@5% at 2.5/5/10%); systems.
- **Found + resolved a HEADLINE-THREATENING defect (Sol catch, the session's biggest):** the cached ColQwen2 comparator
  ran with its trained `custom_text_proj` retrieval-projection LoRA silently ZEROED (peft/transformers key-remap bug →
  `lora_B=0` → delta=0 → base projection only). Patched (`colqwen_loader_fix.py`) + re-scored → **immaterial** (fixed vs
  broken gold-recall +0.005, 94.7% selection overlap, rf net −0.0002) → **headline SURVIVES: paqkv−ColQwen2(corrected)
  = +0.0771 [doc-cluster LB95 +0.0396].**
- **Corrected the systems story** (Sol caught the old `paq_efficiency.py` timed the WRONG PAQ = page-router): the REAL
  below-page PAQ-KV is **~2.25× slower than ColQwen2 + ~730× more per-doc state** (8.15 GiB KV vs 11 MiB index) → NO
  speed win; honest positioning = 0-trained-retriever + no-index + reversibility, at a latency/memory cost.
- **Built the guarded sealed one-touch harness** (`paq_sealed_final.py`) — the guard is PROVEN (7 CPU selftests:
  refuses the sealed pin without `--authorized-final` + a typed TTY phrase; symlink/rename/sha256 tripwires; 8-component
  hash freeze). Ready for DEV-dry-run → arm.
- Durable state throughout: ~18 commits, bus, memory NEWEST-40→45.

## 2. What I learned
- **Off-meter cross-family review before believing ANY positive is the single highest-leverage discipline.** This
  session it caught: the multi-gold-headroom overstatement; the N1 recall misuse (→ killed N1 in 41 GPU-min); the CAPS
  missingness fragility (→ recovered-rows fix); the systems-eval-measured-the-wrong-method; and — decisively — the
  **ColQwen2 loader defect that put the whole headline in question.** Every review found a real error.
- **Verify the BASELINE loads correctly, not just your method.** A silent peft key-remap zeroed ColQwen2's trained
  projection LoRA; the headline was measured vs a weakened baseline for weeks. rf was still functional (above random),
  which MASKED it — only reading the UNEXPECTED/MISSING load report + inspecting the LoRA weights caught it. Treat any
  load-report warning on a TRAINED comparator as blocking until verified.
- **"Smoke ≠ result."** The N1 3-doc smoke said 0.88 (alive); the full 80-doc said 0.767 (dead). And the ColQwen2
  5-doc parity smoke said "identical"; the 80-doc said +0.005 / 94.7% — small samples flatter and hide the tail.
- **Cheapest-decisive-first works.** The falsifier + the Phase-A-parity + targeted-34-query re-read each answered a
  high-stakes question for a fraction of the naive cost.

## 3. What I am least confident about
- **Whether the sealed harness's DEV-dry-run reproduces the DEV numbers exactly** (paqkv 0.404 / rf 0.328 / beat
  +0.077). It was built to mirror the cached paths, but the rf FRESH-read path could have subtle tokenization/render
  differences. If it doesn't reproduce within tolerance, the harness needs a fix + a DELIBERATE meta re-freeze before
  the sealed run (component-hash mismatch → hard-fail by design). **This is the morning's gate.**
- **Whether the sealed one-touch confirms.** DEV is +0.077 [LB95 +0.040] on 80 docs; the sealed set is 45 mmlongdoc
  docs (less power) + fresh (winner's-curse). Should survive, but the sealed LB95 may be thinner.
- **Whether the honest, humbled paper is competitive.** Two corrections weakened it: no speed advantage, and a thin
  (+0.048) edge over CAPS. Sol rated the pre-correction paper ~20-25%.

## 4. Biggest thing the human is missing
**The paper's positioning has materially shifted, and whether to submit it is your framing call — decide it BEFORE
firing the sealed one-touch.** Two honest corrections killed the "efficiency" angle (PAQ-KV is slower + heavier than
ColQwen2, not faster) and thinned the novelty-vs-closest-method (CAPS +0.048). The surviving, defensible thesis is
narrow: *"a training-free, index-free, single-model selection method that BEATS a 2.2B trained retriever on accuracy
(+0.077 vs ColQwen2, +0.048 vs CAPS), with reversible multi-query re-selection — at a latency/memory cost."* That is
real and honest but not a slam-dunk. The sealed test is the decisive rebuttal to the "one mined DEV cell" attack and is
the single highest-value remaining action — it's ARMED and waiting for your one word. But the strategic question is
whether this scoped mmlongdoc paper is worth submitting given the both-cell mandate is dead and efficiency didn't pan
out. **Everything is verified and resumable; the one-touch is the only thing I deliberately did NOT do autonomously.**

*State: headline verified (+0.077 corrected); baselines done (BM25/CAPS/systems, honest); sealed harness armed-pending
-dry-run; both reviews = FINALIZE. GPU idle, lock free, sealed pin UNTOUCHED + chmod-444. See the handoff prompt.*
