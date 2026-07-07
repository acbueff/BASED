# PIXLEDGER P-P01 re-run on DocFinQA — result (2026-07-07)

**Agent:** P-P01-docfinqa · **Rig:** fenhabbanis (`ml` env) · **Reader:** Qwen2.5-7B-Instruct (text; non-annotator).
**Substrate:** DocFinQA test split (human DEC 2026-07-07, DocFinQA-first / CiteVQA-second ladder). Bars FROZEN +
substrate-independent (`pixledger_frozen_meta.json`, pin_ok:true `0b772117…`, untouched). Visual dual-channel +
pixel-span citations DESCOPED (DocFinQA is text, no images) → deferred to CiteVQA IF P1 had survived.

## Verdict leaf (Fable-adjudicated, model:fable)

**KILLED (clean) — `KILL_SCC_GATE`. PARK PIXLEDGER. Do NOT build CiteVQA.** All three failing P1 legs miss by
0.64–0.79 (an order of magnitude beyond any ±0.03 review band), and every false-SURVIVAL / false-KILL
instrument closes in the kill's favour. This is the pre-registered modal death (the SCC 0.78 wall recurring
under execution-amplification). NOT SUBSTRATE-BLOCKED — the substrate was validated CLEAN before the run.

## The ladder (first-kill-stops, N_evaluated = 150 of 681 in-scope)

| gate | bar | measured | pass? |
|---|---|---|---|
| P0 oracle headroom | oracle − comparator ≥ +0.15 | 1.000 − 0.250 = **+0.750** | PASS |
| P0b eater | oracle − eater ≥ 0.05 (else KILL) | 1.000 − 0.000 = **+1.000** | PASS |
| P1 precision | ≥ 0.95 | **0.162** | FAIL (−0.788) |
| P1 gold-FACT recall | ≥ 0.90 | **0.256** | FAIL (−0.644) |
| P1 yield | ≥ 0.70 | 0.800 | pass |
| P1 question-level (decisive) | ≥ 0.80 | **0.047** | FAIL (−0.753) |

Comparator = 0.250 (Mistral-7B, best ≤9B open on DocFinQA test, FT ColBERT; arXiv:2401.06915 Table 3). P0
oracle = execute the gold program → answer.

## Substrate validated before trusting the oracle (the P-P01/LV-P01 lesson)

- In-scope N = 681 (executable gold program + ≥1 document operand); ≥120 → DocFinQA subset primary (no pool).
- Gold cleanliness (anti-LongDocURL, machine-checked): program fraction 0.742, exec round-trip **0.997** → CLEAN
  (LongDocURL prose would fail the ≥0.85 exec bar; DocFinQA is facts + executable program). This is the
  institutional fix for the attempt-#1 trap — `assert_gold_clean` would have rejected LongDocURL.
- Median operand count k = 3 (mean over evaluated 2.4); multi-operand (k≥2) = 646/681; gold operands verbatim
  in Context 92.4%; Context 25,830–243,919 words.

## Why the kill is genuine, not gamed (Fable BLOCKER-1/2 + M1/M2/M4 instruments)

- **BLOCKER-1 (folded):** operand identity is exact-after-normalization (OPERAND_REL_TOL=1e-4), so a within-1%
  adjacent-row misread is NOT credited. **BLOCKER-2 (folded):** question-level executes the gold program on the
  EXTRACTED operand values (not the gold literals).
- **M1 (false-SURVIVAL):** question_level_bijective (one-to-one strict re-score) = 0.040 vs observed 0.047 → NOT
  collision-inflated. Gold-internal collision rows = 15/150 (10%). Operand ubiquity mean = 104 verbatim
  occurrences (max 4946) — ubiquity can only INFLATE recall, yet recall is 0.256 → the recall kill is
  conservative-safe.
- **M2 (false-SURVIVAL on P0b):** within-window frac = 0.26; eater-within-window = **0.000** — even on the 26%
  of docs whose gold operands all fall inside the 30k eater window, the plain reader recovers nothing. The
  oracle−eater headroom (+1.0) is a genuine, meaningful pass, not a truncation artifact.
- **Correlated-error escape hatch:** absent (question_level 0.047 ≈ independent-error prediction 0.056) → the
  only regime where 0.95×0.90 per-record can co-hold with a ≥0.80 question-level does not occur; the decisive
  gate fails by ~0.75.
- **Floor arithmetic:** delivered accuracy 0.037; P3 (+0.10 vs run-panel) reachable only if the panel scores
  below −0.06 → arithmetically dead.
- **Pre-run diagnostic (3 docs):** matching verified correct (gold operands verbatim in-context for reachable
  cases); the 7B extractor surfaces OTHER numbers / finds nothing → a real selection/ranking failure in the
  shared 7B bottleneck, not a harness bug and not lost table structure.

## Reading

The aggregation crux is NOT the bottleneck (oracle 1.0; a plain reader recovers 0.0 → the mechanism had 0.75 of
room). The residual is EXTRACTION, and verified/coverage-guaranteed ≤9B extraction of the gold operands from a
26k–244k-word financial filing lands at precision 0.16 / recall 0.26 / question-level 0.05 — the SCC-gate that
killed SCC-on-Loong recurs under execution-amplification. On DocFinQA (a CLEAN executable oracle, no VLM needed
for gold), the binding P1 risk fired exactly as pre-registered (lane P≈0.10, binding constraint = P1). The text
descope made the gate strictly EASIER than the dual-channel-on-images product; a KILL here is a-fortiori
decisive, so PIXLEDGER does not escalate to CiteVQA.

## Fable calls

- **Instantiation review (pre-GPU): FAITHFUL-WITH-CAVEATS — PROCEED** after folding BLOCKER-1 (exact operand
  matching) + BLOCKER-2 (execute the gold program on EXTRACTED values) + M1/M2/M3. All folded + tested before
  the GPU run. A P1 SURVIVAL would have been necessary-not-sufficient (single-channel span-grounding is strictly
  easier than dual-channel-on-images) and could escalate to CiteVQA with a DESCOPE flag; a P1 KILL is decisive.
- **Verdict-leaf review (post-run): KILLED (clean) → PARK; do NOT build CiteVQA.** The text descope does not
  rescue: the diagnostic shows a selection/ranking failure in the shared 7B bottleneck (verbatim operands
  out-ranked), not lost table structure — adding a harder perception layer on a 0.16-precision selector cannot
  raise it toward 0.95. Kill formally **SCOPED** to the ≤9B question-conditioned coverage-sweep + span-grounding
  + program-execution class (a materially stronger/different extractor = a NEW probe with fresh cheap-kill
  sign-off, never an un-kill), but the ~0.75 decisive-gate margin forecloses in-class variants (prompt tweaks,
  more sweep passes, 8B-vs-7B).

## Caveats (Fable, to carry forward)

1. **M4 recall-ceiling inheritance:** 7.6% of DocFinQA gold operands are non-verbatim → structurally unreachable
   by span-grounding (recall ceiling ~0.924). Immaterial here (recall 0.256), but any FUTURE probe on this
   substrate must adjust the recall bar or extend matching or inherit a ~0.08 false-KILL bias.
2. **A-fortiori, not measured:** "dual-channel-on-images would also fail" is an inference through the shared 7B
   selection bottleneck, not an on-images measurement. If future evidence shows visual structure materially
   changes 7B ranking, that is a NEW probe, not a contradiction of this leaf.
3. **Eater config:** P0b ran on a frozen 30k front-truncation (full-context infeasible ≤9B); the pass is secured
   by M2 (eater=0 within-window), not by full-context evidence. eater=0 within-window means the substrate is
   genuinely hard, not that the mechanism works.
4. **Comparator vintage:** the +0.750 P0 headroom is vs Mistral-7B + FT-ColBERT (arXiv Table 3) — a dated
   comparator, fine for a headroom gate; must NOT be quoted as a SOTA gap.
5. **Collision bookkeeping:** 15/150 gold-internal collision rows (10%); bijective re-score 0.040 confirms no
   inflation of the 0.047 question-level.

## Artifacts

- `scripts/results_pixledger_pp01_docfinqa.json` — full numbers + verdict + M1/M2 instruments (reproducible).
- `scripts/{pixledger_docfinqa.py, eval_pixledger_kills.py (--docfinqa), pixledger_core.py, test_pixledger_cpu.py}`.
- `research/pixledger_docfinqa_substrate_2026-07-07.md` — substrate + comparator + instantiation side-file.
- Data: `/home/andbu/Documents/autoresearch/data/docfinqa/test.json` (dev.json ships ~empty programs; unused).
