# P-P01-docfinqa — PIXLEDGER cheap-kill re-run on DocFinQA (human-ratified substrate) — log

**Agent:** P-P01-docfinqa · **Date:** 2026-07-07 · **Rig:** fenhabbanis (`ml` env) · **GPU-SIGNOFF:** GRANTED
(scoped to this single ≤1–2 GPU-day DocFinQA cheap-kill probe). **Precondition:** P-P01 session-2 SUBSTRATE-BLOCKED
on LongDocURL (prose evidence, oracle unmeasurable); human chose DocFinQA-first (Fable's DocFinQA/CiteVQA ladder).

## Why this session (the human DEC)
P-P01's LongDocURL attempt died on SUBSTRATE UNFITNESS: `detailed_evidences` are prose reasoning traces, not
region-typed operand records → the P0 oracle was UNMEASURABLE. The human chose **DocFinQA** (2026-07-07) as the
cheapest unblock: native gold FinQA-derived arithmetic PROGRAMS = a CLEAN executable oracle, no VLM needed. Bars
are FROZEN + substrate-independent; I did NOT touch the meta (pin_ok:true `0b772117…` throughout).

## What I built (CPU-first)
- `scripts/pixledger_docfinqa.py` — DocFinQA loader (test.json) + safe restricted-namespace program executor +
  gold-operand extraction (document literals; excludes const_*/scaling constants; identifier-boundary regex so
  YEAR digits in variable names are NOT harvested — the LongDocURL pollution trap, caught+fixed) + P0 oracle
  (execute gold program) + VALUE-based key-agnostic matcher + program-re-execution question check +
  machine-readable **gold-cleanliness assertion** (`assert_gold_clean`: raises UNFIT unless program-fraction
  ≥0.30 AND exec-round-trip ≥0.85 — LongDocURL prose would fail, DocFinQA passes at 0.997).
- `scripts/eval_pixledger_kills.py` — `--docfinqa` mode: `_run_docfinqa` + `run_{oracle,eater,verify}_docfinqa`
  + `build_real_arms_docfinqa` (Qwen2.5-7B-Instruct TEXT reader; read-once coverage chunk-sweep extractor with
  single-channel span-grounding; thinking-reader eater on a frozen truncation).
- `scripts/pixledger_core.py` — generalized `record_pr/question_correct/summarize_p1` with optional
  `match_fn`/`qcorrect_fn` (defaults preserve LongDocURL/region behaviour byte-for-byte; SCC regression green).
- `scripts/test_pixledger_cpu.py` — +7 DocFinQA CPU tests. **30 PIXLEDGER CPU tests PASS; SCC regression 14 PASS.**

## Substrate-fitness AUDIT (the P-P01/LV-P01 lesson — validate BEFORE trusting the oracle)
On the SHIPPED test.json: 684/922 (74.2%) rows carry a gold Program (dev ships ~0 → USE TEST; the comparator is
also test-set → no split mismatch). Gold programs EXECUTE to the gold Answer at 0.9985 (0.997 under the loader's
answer-match). Median operand k=3; 646/681 in-scope rows have k≥2 (genuine cross-fact); 92.4% of gold operands
appear verbatim in the 26k–244k-word Context. In-scope N=**681 ≥120** → DocFinQA subset primary (no pooling).

## Fable INSTANTIATION review (pre-GPU, model:fable) → **FAITHFUL-WITH-CAVEATS — PROCEED** after 2 BLOCKER folds
Fable read the code and caught two gaming vectors (both FOLDED before the GPU run):
- **BLOCKER-1**: operand matching at rel_tol=1e-2 launders a wrong-year/adjacent-row misread (5790≈5829).
  → operand identity is now EXACT-after-normalization (`OPERAND_REL_TOL=1e-4`); loose tol reserved for the
  final answer only.
- **BLOCKER-2**: the question-level check re-executed the GOLD program on gold literals (vacuously true).
  → `execute_with_extracted` now substitutes the EXTRACTED operand values into the gold program and executes it.
- **M1** collision/ubiquity instrument (question_level_bijective sensitivity + gold-collision + verbatim
  ubiquity), **M2** truncation-confound reporting (within-window frac + eater-within-window), **M3** fail-closed
  `assert_instantiation_frozen` (refuses to run if the operand matcher was relaxed). All wired + tested.
Fable ruling: a P1 SURVIVAL here is **necessary-not-sufficient** (single-channel span-grounding is strictly
easier than the dual-channel-on-images gate) but MAY escalate to CiteVQA carrying a DESCOPE flag; a P1 KILL here
is decisive (failure on easy text ⇒ failure on images).

## Honest DESCOPE (recorded, deferred — NOT gamed)
DocFinQA is long financial TEXT: NO page images, NO bbox → the dual-channel OCR×VLM VISUAL verification + the
pixel-span-CITATION product are DESCOPED (deferred to CiteVQA if P1 survives). On text the verify GATE degrades
to single-channel span-grounding; `gold_region_RECALL` instantiates as gold-FACT recall. Full-context EATER is
INFEASIBLE at ≤9B (docs 26k–244k words ≫ 128k tokens) → eater on a frozen 30k front-truncation, infeasibility
REPORTED.

## GPU run
Lock: claimed `.haste_gpu.lock` (empty/free, no compute procs). Pin: pin_ok:true. Comparator 0.250 (Mistral-7B,
DocFinQA test, FT ColBERT; arXiv:2401.06915 Table 3, verified). Smoke (2 items) ran end-to-end (P0=1.0,
eater=0.0, P1 KILL) — caught + fixed a missing `import re`. Diagnostic (3 docs) CONFIRMED the P1=0 is genuine
extraction failure (matching verified correct; the model surfaces other numbers / finds nothing / operands not
verbatim), not a harness bug. Full ladder: N=150 (≥120 power floor), first-kill-stops.

## Result (N=150 evaluated of 681 in-scope; first-kill-stops)
- **P0 oracle = 1.000** vs comparator 0.250 → headroom **+0.750** ≫ +0.15 → PASS.
- **P0b eater = 0.000** → oracle−eater **+1.000** ≫ 0.05 → PASS. M2: within-window frac 0.26, eater-within-window
  **0.000** (kill NOT a truncation artifact).
- **P1 SCC-gate: precision 0.162 (bar 0.95) / gold-FACT recall 0.256 (bar 0.90) / yield 0.800 (bar 0.70) /
  question_level 0.047 (bar 0.80, DECISIVE)** → 3 legs FAIL by 0.64–0.79 → **KILL_SCC_GATE**.
- M1: question_level_bijective 0.040 ≈ observed 0.047 (NOT collision-inflated); collisions 15/150; operand
  ubiquity mean 104 (max 4946 — can only inflate recall, yet recall 0.256 → conservative-safe). errors_correlated
  False (0.047 ≈ independent 0.056). Floor: delivered 0.037; P3 reachable only if panel < −0.06 → arithmetically
  dead. operand_rel_tol 1e-4 (BLOCKER-1 honored); pin_ok:true throughout; NO bar/meta edit.

## Fable VERDICT-LEAF review (model:fable) → **KILLED (clean) → PARK; do NOT build CiteVQA**
All three P1 legs miss by ≫ the ±0.03 band; every false-SURVIVAL (M1/M2) + false-KILL (M4) instrument closes
kill-safe. The text descope made the gate strictly EASIER than dual-channel-on-images; the diagnostic shows a
selection/ranking failure in the shared 7B bottleneck (verbatim operands out-ranked), NOT lost table structure —
so a KILL here is a-fortiori decisive and CiteVQA (the P3 substrate) must NOT be built. Kill formally SCOPED to
the ≤9B question-conditioned coverage-sweep + span-grounding + program-execution class (a materially
different/stronger extractor = a NEW probe with fresh cheap-kill sign-off, never an un-kill), but the ~0.75
decisive-gate margin forecloses in-class variants.

── HANDOFF FOOTER ─────────────────────────────
STEP: P-P01-docfinqa   STATUS: DONE  (KILLED — KILL_SCC_GATE; NOT survived, NOT substrate-blocked)
RAN: fetched kensho/DocFinQA dev+test.json (IPv4); validated gold cleanliness on real test.json (exec round-trip
  0.9985, 74.2% gold programs) BEFORE trusting the oracle; built the DocFinQA loader + safe program executor +
  gold-operand extraction (anti-pollution boundary regex) + P0 oracle + cleanliness assertion + value-matcher +
  program-re-execution question check + `--docfinqa` harness mode + real arms (Qwen2.5-7B-Instruct coverage-sweep
  extractor + truncated eater). Fable INSTANTIATION review (FAITHFUL-WITH-CAVEATS) → folded BLOCKER-1 (exact
  operand tol 1e-4) + BLOCKER-2 (execute-with-extracted) + M1/M2/M3. Smoke (2) + diagnostic (3) confirmed wiring
  and that P1=0 is genuine. Full N=150 ladder on GPU (lock claimed then RELEASED empty; ~55 min).
RESULT: P0 oracle 1.000 / comparator 0.250 (+0.750 PASS) ▶ P0b eater 0.000 (+1.000 PASS; M2 eater-within-window
  0.000) ▶ **P1 KILL** (precision 0.162 / recall 0.256 / yield 0.800 / question_level 0.047). VERDICT LEAF =
  **KILLED / KILL_SCC_GATE** (Fable-adjudicated). PIXLEDGER PARKED; CiteVQA NOT built (P1 did not survive).
FROZEN-META: research/pixledger_frozen_meta.json — FROZEN (chmod 444, pin_ok:true 0b772117…); bars touched: NONE.
ARTIFACTS:
  - scripts/results_pixledger_pp01_docfinqa.json — full numbers + verdict + M1/M2 instruments.
  - research/design_notes/pixledger_docfinqa_result_2026-07-07.md — result note (leaf + caveats).
  - research/pixledger_docfinqa_substrate_2026-07-07.md — substrate + comparator (0.250) + instantiation side-file.
  - scripts/pixledger_docfinqa.py (NEW) + edits to eval_pixledger_kills.py / pixledger_core.py / test_pixledger_cpu.py.
  - data at /home/andbu/Documents/autoresearch/data/docfinqa/{dev,test}.json.
CPU-TESTS: 30 PIXLEDGER CPU tests PASS (+7 DocFinQA) ; SCC regression 14 PASS ; verdict + frozen-meta pin PASS.
GPU-RUN-CMD (reproduce): cd scripts ; PIXLEDGER_EATER_MAX_CTX=30000 python eval_pixledger_kills.py --run \
  --docfinqa /home/andbu/Documents/autoresearch/data/docfinqa/test.json --limit 150 \
  --published-comparator 0.250 --out results_pixledger_pp01_docfinqa.json   (force IPv4; hold .haste_gpu.lock).
SPINE-DELTAS-PROPOSED:
  - F?: PIXLEDGER cheap-kill re-run on the human-ratified DocFinQA substrate → **KILL_SCC_GATE**. On a CLEAN
        executable oracle (gold FinQA programs, exec round-trip 0.997; no VLM needed for gold), the aggregation
        crux is fully bypassable (oracle 1.0, a plain reader 0.0) but verified/coverage-guaranteed ≤9B extraction
        of the gold operands from a 26k–244k-word filing lands at precision 0.16 / recall 0.26 / question-level
        0.05 — the SCC 0.78 wall recurs under execution-amplification. The binding P1 risk (lane P≈0.10) fired
        exactly as pre-registered. (Companion to LV-P01's KILL_P1b — same extraction-wall family, different
        modality.)
  - F?: The attempt-#1 substrate-block was institutionally fixed — `assert_gold_clean` (machine-readable
        facts+program + exec-round-trip ≥0.85) would reject LongDocURL's prose; DocFinQA passes at 0.997. The
        cheap-kill ladder is now substrate-portable with a gold-fitness gate on load.
  - O?: (RESOLVED for this instantiation) does dual-channel/coverage-guaranteed verification lift a ≤9B reader to
        ≥0.95 precision / ≥0.80 question-level on long-doc cross-fact numeric aggregation? — NO (SCOPED to the
        ≤9B extractor class; a categorically different mechanism = a new probe).
  - DEC?: PIXLEDGER PARKED (KILLED at the binding P1 gate). CiteVQA (the P3 visual substrate) is NOT built. If a
        categorically different extractor is ever proposed, it needs a fresh cheap-kill sign-off, not an un-kill.
BLOCKERS: none. Substrate CLEAN (validated), bars untouched, pin green, GPU lock released empty.
CAVEATS (Fable, carried): (1) M4 — 7.6% of DocFinQA gold operands non-verbatim → span-grounding recall ceiling
  ~0.924 (immaterial here; any future probe on this substrate must adjust the recall bar or extend matching).
  (2) "dual-channel-on-images would also fail" is an a-fortiori inference through the shared 7B bottleneck, not an
  on-images measurement. (3) eater on 30k front-truncation (full infeasible ≤9B); P0b pass secured by M2.
  (4) comparator 0.250 is dated (Mistral-7B FT-ColBERT) — headroom gate only, not a SOTA gap. (5) 15/150 collision
  rows; bijective 0.040 confirms the 0.047 question-level is not collision-inflated.
HANDOFF → X-CONS / human: PIXLEDGER is a decisive KILL on a clean executable substrate — a strong datum for the
  "methods hunt exhausted → audit paper" picture (BASED state). P1b/P-RUN stay BLOCKED (P-P01 did not survive);
  the lane is KILLED, not merely blocked. No further GPU for this lane.
NOVELTY-WATCH: (carried, MONITOR) DocScope/MAGE-RAG (June-2026) unchanged; moot for a killed lane.
───────────────────────────────────────────────
