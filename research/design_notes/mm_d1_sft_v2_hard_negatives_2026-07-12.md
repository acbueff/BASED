# MM-D1-SFT-v2 — hard-negative follow-up (2026-07-12)

Human funded fork (b) after CP-A. Builds directly on the CP-A diagnosis; Fable gate-#4 specified the fix.

## 1. The diagnosis this fix targets (from CP-A, all verified)
The v1 first LoRA (β=1.5, ~960 whole-video UnAV examples) produced, on the pinned 505:
- recall 0.582 (≥0.51 ✓), Q 0.444 (≥0.25 ✓), gold-only precision 0.985 — **the metrics moved hard.**
- BUT decoy false-emission 0.669 → decoy-incl precision 0.849 (< 0.90) → **KILL**.
- **The over-emission is SFT-INDUCED, not a base ceiling:** base decoy fe 0.231 → trained 0.669.
- Abstention is content-gated at the VIDEO level (null recall 0.052) but NOT the EVENT level (decoy 0.669).

Two causes, both fixable: (a) the **β=1.5 recall tilt** (vs the honest anchor ~0.5) over-rewarded emission;
(b) the **training negatives were the WRONG SHAPE** — absent-CLASS (query a class absent from the whole video)
+ same-stream wrong-label, but NEVER **same-video absent-event SUB-WINDOWS** (a span of an on-topic video
where the queried event is absent). v1 also trained on WHOLE videos while the eval is per-gold-SPAN — a
granularity mismatch that plausibly compounds the over-emission.

## 2. The v2 recipe (the fix)
1. **Temporal hard negatives (the headline change):** for a UnAV video with a VISUAL event E localized at
   spans S_E, cut a sub-window [a,b] that is DISJOINT from every span in S_E (E absent in [a,b]) but overlaps
   OTHER events (on-topic content) → query E → target **NONE**. This is the EXACT training analogue of the
   decoy the model failed. (Skip (E,video) if E spans the whole video — no E-absent sub-window exists.)
2. **Sub-window POSITIVES (granularity match):** a positive = a sub-window [a,b] CONTAINING ≥1 instance of E
   → target = the instances of E in [a,b]. This matches the eval's per-gold-SPAN within-span protocol
   (v1 trained on whole videos — a train/eval granularity mismatch).
3. **β < 1 (precision-protecting):** the DEV β pilot sweep is NO LONGER deferred — run it over a grid that
   INCLUDES β<1 {0.5, 0.75, 1.0, 1.5} (the honest anchor at the negative surplus was ~0.5). Q-aware
   selection (select_beta_ratio) on the frozen DEV split. If the sweep is over-budget, fix β=0.75.
4. **Negative mix:** raise the temporal-hard-negative share; keep some absent-class + wrong-label. Frozen
   rate pinned in the v2 config.
5. **2-4× examples** (~2000-3000) — v1's ~960 was deliberately modest; v2 gets more depth.
6. Everything else HELD from v1 (Qwen2.5-VL-7B, language-only LoRA r16/α32, 12f no-audio, gc REQUIRED,
   PROMPT_STANDARD_COUNT, greedy eval; SHOULD_10 fail-closed; MF-5 hygiene). Substrate = UnAV-100 train split
   (disjoint from the 505; the decoy builder's SHAPE is the training-negative spec, but built from UnAV, NOT
   the 505 — the 505 stays eval-only).

## 3. CP-A′ pre-registration (FROZEN before the v2 run; Fable-ratified gate-#4 thresholds)
Greedy within-span read on the pinned 505 at the MF-6 config + decoys + paired wrong-input null (same
run_cpa). **CONTINUE-to-CP-B iff ALL:**
- within-span recall ≥ **0.58** (HOLD v1's recall — the fix must not regress it),
- decoy-INCLUDED precision ≥ **0.90** (the leg v1 failed),
- decoy false-emission < **0.15** (the induced over-emission must be largely fixed),
- count Q ≥ **0.40** (hold ~v1's Q),
- paired wrong-input null recall < **0.15** (LIFT held),
- control decode coverage ≥ 0.80 (else INVALID — complete the null first this time).
Else KILL D1 (now a MATCHED-hard-negative kill = decoy-precision certified as a genuine wall, not a data-mix
artifact — a stronger negative than v1). These thresholds are FROZEN here + in the v2 config; do NOT tune.

**Null data-rot fix:** re-download the ~55 uncached wrong-input videos BEFORE CP-A′ so the null decodes ≥0.80
(v1's CP-A was INVALID on null coverage). Peek budget: CP-A′ is a fresh pre-registered read of a NEW arm
(the v2 adapter) — allowed (v1's adapter is frozen/done); logged.

## 4. Sequencing (same discipline as v1 — the pre-GPU review caught a BLOCKER)
build the v2 code delta (temporal hard negatives + sub-span realize_frames + sub-window positives) CPU-first
+ tests → pre-GPU adversarial review of the DELTA (workflow) → freeze the v2 config + CP-A′ → re-download the
missing null videos → GPU smoke the sub-span path → β sweep (DEV) → v2 LoRA → CP-A′ → Fable gate-#4 leaf.

## 5. What each outcome means (both strengthen the paper)
- **CP-A′ CONTINUE** (fe fixed, recall/Q/precision all hold): the mechanism is real → CP-B (bar-i cert + the
  ratified rider re-freeze; pin the blind-floor ambiguity 0.503 vs 0.45). P(bar-i)≈0.10, P(DEC1)≈0.03-0.04.
- **CP-A′ KILL** (fe still ≥0.15 or recall regressed): matched hard negatives + β<1 could NOT buy abstention
  without tanking recall → decoy-precision is a genuine working-scale wall (a certified, citable negative).
