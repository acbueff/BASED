# HANDOFF — BASED-MM PAQ scoped-paper FINALIZE (2026-07-19 morning)

You are the **orchestration agent** (Opus 4.8, 1M ctx) resuming the BASED-MM PAQ program. Read this, the retro
`retro/RETRO_2026-07-19_finalize.md`, and the last ~20 bus entries (`research/MM_LANES/CROSS_LANE_LOG.md`), then act.

## 0. OPERATING MODEL (unchanged — see `research/HANDOFF_PROMPT_2026-07-18_PAQ_extensions.md` §0 for full rules)
Fable = heavy engineering (economize; org Claude spend CONSTRAINED). Cross-family review = **off-meter** Sol/codex via
`/home/andbu/.local/bin/cursor-agent -p -f --trust --output-format text --model gpt-5.6-sol-xhigh "<prompt>"` (or
`gpt-5.3-codex-high`), NON-MAX. **You own** git, the GPU lock (`/home/andbu/Documents/autoresearch/.haste_gpu.lock` —
write PID before GPU, self-clear), the bus, monitors. Env: host **fenhabbanis**, 1× RTX PRO 6000 96GB; python
`/home/andbu/miniconda3/envs/ml/bin/python`; force IPv4; cached loads `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`
**EXCEPT ColQwen2 needs `HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1`** + IPv4; Qwen3-VL processor ignores max_pixels (resize
PIL). All committed locally, UNPUSHED. Trailer: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## 1. MANDATE & where it stands
Both-cell {longdocurl, mmlongdoc} mandate is **EXHAUSTED** (5 attacks dead incl. N1 gather-and-reread, killed
2026-07-18 by the nomination falsifier). **STANDS = the scoped mmlongdoc result, now being finalized.** Both off-meter
reviews (2026-07-18) = **FINALIZE the scoped paper, DEFER the X0/N2 probe.** Human authorized the full finalize.

## 2. VERIFIED RESULT (all mmlongdoc DEV, corrected ColQwen2 loader, doc-cluster LB95)
- **Headline: paqkv@5% 0.4042 vs ColQwen2-fresh(CORRECTED) 0.3282 = +0.0771 [LB95 +0.0396]** (`paq_colqwen_corrected_beat.json`).
  The cached ColQwen2 had a mis-loaded `custom_text_proj` LoRA (delta=0) — **verified IMMATERIAL** (fixed vs broken:
  gold-recall +0.005, 94.7% selection overlap, rf net −0.0002). **All final/sealed numbers MUST use
  `scripts/colqwen_loader_fix.py:load_colqwen_fixed`, never raw `ColQwen2.from_pretrained`.**
- **BM25** `PAQKV_BEATS_BM25` +0.193 [+0.152] (`paq_bm25_verdict.json`).
- **CAPS** ("training-free CAPS-style expert-head control") +0.048 [+0.009], complete 444/444 (`paq_caps_verdict.json`).
- **PAQ budget-robust**: beats ColQwen2@5% at 2.5/5/10% (`paq_budget_sweep_verdict.json`).
- **Systems (REAL PAQ-KV path, n=8, `paq_systems_paqkv.json`)**: HONEST — PAQ-KV online 1.04s/q vs ColQwen2 0.46s
  (~2.25× slower), per-doc state 8.15 GiB KV vs 11 MiB index (~730×), peak VRAM 44.5 vs 21.8 GiB, NEVER beats ColQwen2
  latency, crosses full-context at N≈1.07. Win = 0 trained-retriever params + no index + reversibility, **NOT speed.**

## 3. THE MORNING SEQUENCE (finalize; the ONE-TOUCH is HELD for the human)
1. **DEV-dry-run the sealed harness (the correctness gate)** — `scripts/paq_sealed_final.py` (guard PROVEN by 7
   selftests). Cheap first: `python scripts/paq_sealed_final.py --dev-validate --limit 8` (~20-30 min, informational);
   then the FULL gate `python scripts/paq_sealed_final.py --dev-validate` (~2-3 GPU-h) which HARD-asserts reproduction
   (paqkv∈[.394,.414], rf∈[.318,.338], beat∈[.06,.09]). If it does NOT reproduce → fix the harness, then DELIBERATELY
   re-freeze the meta (`chmod u+w research/paq_sealed_final_mm_frozen_meta.json && rm it && --write-meta`) — else the
   sealed run hard-fails on component-hash mismatch (exit 14, by design).
2. **When DEV reproduces → the harness is ARMED.** **BRING THE HUMAN THE FRAMING DECISION FIRST** (retro §4: the paper
   lost its efficiency angle + CAPS edge is thin — is the scoped mmlongdoc paper worth submitting, or re-scope?).
3. **Sealed one-touch — HUMAN AUTHORIZATION ONLY** (irreversible, one-shot). After the framing go + a final off-meter
   Sol sign-off on the frozen config: `python scripts/paq_sealed_final.py --pin research/paqb_fresh_pin.json --cell
   mmlongdoc --authorized-final` then type `RUN THE SEALED MMLONGDOC FINAL ONCE` (~1.2-2 GPU-h). VERDICT = MANDATE_CONFIRMED
   iff LB95>0. **Do NOT fire this autonomously.**
4. **Paper update** (`/home/andbu/Documents/autoresearch/BASED-PAQ-paper/paq_aaai.tex`): fold the corrected numbers +
   the simplicity(NOT-speed) reframe (Sol wording: "no separately trained retriever checkpoint + reversible query-time
   selection"; "not statistically distinguishable from oracle"; "same nominal 5% selection fraction"). Route framing
   decisions to the human / off-meter Sol.
5. **Off-meter Sol sign-off** on the assembled paper + all corrected numbers before submission.

## 4. REMAINING robustness controls (non-blocking; from the reviews — do if time / if a reviewer would demand)
- **Full budget sweep**: rf(corrected) re-reads at 2.5/10% on all 80 docs (only the PAQ side is done free). Reuse
  `colqwen_rescore_read.py` + `paq_colqwen_fixed_scores.json` (has fixed ColQwen2 page scores) to select+read at other budgets.
- **BM25 OCR-all recall check** (Sol #6): OCR the 2098 upstream-text pages (currently OCR is fallback-only) → union →
  re-rank → recall check; if ~0.348, BM25 0.211 is source-robust. Reuse `paq_bm25_baseline.py` pagetext logic.
- **Minimal 2nd-reader transfer control** (codex #5): the strongest reviewer attack is "single reader". Selections +
  8B identity-gate are banked (`paq_reader2_selections.json`, `paq_reader2_generality.py`); a non-Qwen reader is the
  strongest claim (Qwen3-VL-32B was deferred as 66GB/6.5h/memory-tight).

## 5. KEY PATHS (all under `/home/andbu/Documents/autoresearch/BASED/`)
Scripts (built this session): `colqwen_loader_fix.py` (THE corrected ColQwen2 loader — use everywhere), `colqwen_rescore.py`
/`colqwen_rescore_read.py` (parity + corrected-beat), `paqc_nomgate.py` (N1 falsifier), `paq_bm25_baseline.py`,
`paq_systems_paqkv.py` (real PAQ-KV systems), `paq_reader2_generality.py`, **`paq_sealed_final.py` (the armed one-touch)**.
Verdicts (`research/`): `paq_colqwen_corrected_beat.json`, `paq_bm25_verdict.json`, `paq_caps_verdict.json`,
`paq_budget_sweep_verdict.json`, `paq_systems_paqkv.json`, `paqc_nomgate_verdict.json`. Reviews: `research/reviews/paqc_newattack_2026-07-18/`
+ scratchpad `sol_trackB_OUT.txt`/`codex_trackB_OUT.txt` (Track-B baseline reviews). Frozen metas: `paq_*_frozen_meta.json`
(chmod-444). Sealed pin `paqb_fresh_pin.json` (chmod-444, sha `1def7439…`, UNTOUCHED). Paper `../BASED-PAQ-paper/paq_aaai.tex`.
Memory: `project_based_state.md` NEWEST-45. GPU idle, lock free, HEAD `4364e81`, all committed unpushed.
