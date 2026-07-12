# CP-A' result summary (MM-D1-SFT-v2 hard-negative follow-up, 2026-07-12)

**Adapter:** data/sft_runs/v2_lora/adapter_best (step 125, DEV-selected; DEV gold-subwindow P=1.0/R=0.897/
Q=0.906). β=0.75, ~2000 examples (pos 2437 / neg_temporal 581 / neg_absent 1459), sub-window training.
Config sha 725b788c (FROZEN). Trial integrity OK (n=505). Thresholds = FROZEN CP-A' (0.58/0.90/0.40/0.15/0.15).

**FORMAL VERDICT: INVALID_INSTRUMENT (controls-not-decoded)** — null decoded 0.61 (< 0.80); the ~55 uncached
wrong-input videos are DEAD (link-rot; prefetch ok=0), UNFIXABLE. Per Fable's v1 reasoning, undecoded null
can't raise null recall (decoded null recall 0.011 -> LIFT held robustly); the substantive verdict rides on
the fully-decoded decoy + gold legs.

**THE TWO-ARM PRECISION/RECALL FRONTIER (the headline result):**
| leg | v1 (β=1.5, recall-tilt) | v2 (β=0.75, precision-protect + hard-neg) | CP-A' gate |
|---|---|---|---|
| within-span recall | 0.582 | **0.397** | ≥0.58 |
| decoy-incl precision | 0.849 | **0.907** | ≥0.90 |
| decoy false-emission | 0.669 | **0.256** | <0.15 |
| count Q | 0.444 | **0.257** | ≥0.40 |
| gold-only precision | 0.985 | 0.988 | — |
| null recall (LIFT) | 0.052 | 0.011 | <0.15 |

**Interpretation (REVISED per Fable gate-#4 — my initial "frontier wall" framing OVER-CLAIMED):** the hard
negatives + β<1 removed the SFT-INDUCED over-emission — but only DOWN TO the BASE abstention floor, not below
it: **v2 fe 0.256 ≈ base 0.231 (n.s., z≈0.9); v2 recall 0.397 ≈ base 0.42 (n.s.).** So v2 REVERTED to ~the
base operating point, and the fe<0.15 gate demands abstention STRICTLY BELOW base — which NO arm (or the
base) has ever shown. This is more precisely "reversion to the base floor" than "movement along a frontier."
Substantively a KILL (recall + Q + fe all fail). Clean **citable claims** (verified): (1) recall-tilted SFT
INDUCES event-level over-emission (v1 fe 0.669 vs base 0.231, attributed); (2) matched temporal hard negatives
+ β<1 REMOVE the induced over-emission but only to the base floor (0.256≈0.231); (3) sub-window-trained recall
FAILS to transfer UnAV→EC-Bench (DEV 0.897 → 505 0.397) where whole-video-trained recall transferred cleanly
(v1 DEV 0.60 → 505 0.58). v2 is NOT blind-passable (recall 0.397/Q 0.257 vs blind floor 0.147/0.087, ~2.7-3×).

**IN-DOMAIN fe RESULT (research/countledger_indomain_fe.json): 0.821** (n=229 held-out DEV temporal hard
negatives, step-125 adapter) — vs 505 decoy fe 0.256, base-505 0.231. This is HIGHER than the 505, refuting a
clean transfer-wall (in-domain the model over-emits MORE, not less). The four operating points (recall,
false-emission) — base (0.42, 0.23), v1 β=1.5 (0.58, 0.67), v2-505 (0.40, 0.26), v2-DEV (0.90, 0.82) — are
MONOTONE: recall and false-emission move TOGETHER. Read: a single global EMISSION DIAL (set by β / checkpoint
/ OOD-suppression); the model cannot decouple emit-when-present from abstain-when-absent → an EVENT-LEVEL
EMISSION-DISCRIMINATION wall; the (recall≥0.58, fe<0.15) corner sits far off the recall↔fe curve. The 505's
low fe (0.26) is OOD emission-suppression (recall 0.40), not learned abstention. Caveat (Fable): step-125 was
picked by a gold-only negative-blind DEV metric (the high-recall end); the coupling is 4 points, not a traced
curve (a checkpoint sweep would trace it). HEADLINE finalization -> Fable (resumed). Do NOT write "the ≤9B
extractor provably cannot"; write "recall and false-emission are coupled; the corner is off the curve."

**CONFOUND to weigh (Fable):** v2 DEV gold-subwindow recall 0.897 vs 505 recall 0.397 = a large OOD-transfer
drop (UnAV sub-windows -> EC-Bench 505). v1's DEV→505 gap was small (0.60→0.58). So v2's recall collapse is
partly OOD-transfer, not purely the β/hard-neg tradeoff — the "frontier" claim must account for it. Also: v2
DEV recall was VOLATILE across steps (0.90→0.60→0.28→0.77) = training instability; the best-by-DEV peak
(step 125) may not transfer. And the intermediate β (~1.0) is unmapped (the deferred DEV-negative-aware sweep).

---

## FABLE GATE-#4 RULING (2026-07-12, claude-fable-5) — numbers verified vs raw JSON
- **FORMAL: ACCEPT INVALID_INSTRUMENT.** Null coverage 0.61; the ~55 videos are PERMANENTLY dead (prefetch
  ok=0) so this null arm can NEVER pass 0.80 — report with the coverage caveat + the mechanical LIFT
  robustness (undecoded null cannot generate → cannot raise null recall; decoded null 0.011, 13× under bar).
  Future runs need the null re-frozen from live videos or the denominator re-pinned to the decodable subset.
- **SUBSTANTIVE: KILL certified; the "extractor wall" interpretation DOWNGRADED to a confounded two-arm
  bracket.** KEY: v2 reverted to the BASE operating point (fe 0.256≈base 0.231; recall 0.397≈base 0.42) —
  the induced over-emission was removed but below-base abstention was NEVER achieved. The bracket proves the
  corner was UNREACHED by two pre-registered arms, NOT UNREACHABLE. Confounds: OOD-transfer (DEV 0.897→505
  0.397, and in-domain fe unmeasured); training instability (DEV recall 0.90→0.28→0.77, gold-only negative-
  blind checkpoint selection); v1/v2 differ in 3 factors (not a frontier sweep; interior β unmapped).
- **P (DOWN):** P(bar-i | one more experiment) ≈ 0.05 (from 0.10) — dominated by the fe<0.15 sub-gate
  requiring BELOW-base abstention at recall≥0.58, which the best-matched fix just showed recovers base, not
  sub-base. P(DEC1) ≈ 0.01-0.02 (from 0.03-0.04). The modal post-v1 outcome (a citable trained-negative /
  mechanism result) is realized.
- **D1 is DONE at the gate.** REC (ranked): (~0.65) ACCEPT the KILL + a ~1-2 GPU-h inference-only close-out
  diagnostic (v2 in-domain fe on DEV temporal negatives — picks capacity-vs-transfer headline) + write the
  two-arm trained-negative paper; (~0.25) optionally ONE interior-β mapping run for a 3-point frontier figure
  (descriptive, NOT gate-reopening); (~0.10) full gate-reopening retraining — NOT recommended (result-chasing;
  fe<0.15 structurally out of reach). Resolving the OOD confound is cheap + changes the HEADLINE, not the rec.
- **Accuracy flags folded:** the reframing (reversion-to-base, not frontier); blind-floor beat added;
  training-mix discrepancy (run log 2437/581/1459 is authoritative vs the frozen meta's 2472/595/1410 —
  same seed/frac, differs due to a construction edit between the pre-freeze measurement and the run; the RUN
  mix governs); null-recall denominator (n_null_spans 475 per-trial vs ~1180 decoded per-span) to pin;
  precision margin thin (0.9066 ≈ +10 emissions over the 0.90 bar of ~1488).

## FABLE HEADLINE FINALIZATION (2026-07-12) — in-domain fe 0.82 resolves the fork
- **HEADLINE (confirmed, stronger than transfer/capacity):** at ≤9B/12f the model **cannot independently set
  its emit-when-present and emit-when-absent rates** on this counting task — recall and false-emission are
  COUPLED along one monotone curve driven by a global emission propensity (moved by β / checkpoint / domain);
  the (recall≥0.58, fe<0.15) corner sits OFF that curve. The in-domain fe 0.82 kills the benign transfer-wall
  (a transfer wall needed in-domain LOW fe; observed 0.82 = over-emits on the exact negative shape trained 595×
  to abstain on → abstention NEVER learned). The 505's low fe 0.26 is global emission-suppression under domain
  shift (drags recall to 0.40). Word it "insufficient/too-weak event-level discrimination," not "none."
- **Confounds INFLATE the 0.82 (neither rescues the corner/transfer-wall):** DEV-neg hardness (busy on-topic
  E-absent gaps — but trained-shape, seen 595×, so a floor on the problem) + boundary-leakage (fuzzy UnAV
  boundaries may clip real E). Cite "in-domain fe HIGH (≫0.26, ≫0.15)", not the precise 0.82.
- **D1 DONE + accept-and-write REINFORCED + SHARPENED.** P(bar-i)→~0.03, P(DEC1)→~0.01.
- **Checkpoint sweep RECOMMENDED (cartographic pre-write figure, NOT gate-reopening):** re-score saved v2
  checkpoints (step 125/250/375; DEV recall 0.90/0.60/0.28 already logged) on the DEV temporal negs → in-domain
  fe per checkpoint → a controlled SINGLE-RUN recall↔fe curve (retires the step-125 selection confound; tests
  the discrimination hedge). ~2 GPU-h, inference-only, no retrain, peek-safe. Optional-but-recommended; the
  accept-and-write verdict does not depend on it.

## CHECKPOINT SWEEP (in-domain, controlled) — the coupling holds WITHIN a single run
Two saved v2 checkpoints, same adapter family + same DEV domain, varying only the checkpoint:
- step-125 (adapter_best): in-domain recall 0.897, in-domain fe 0.821
- step-500 (adapter_step): in-domain recall 0.792, in-domain fe 0.490
As recall drops 0.897→0.792, fe drops 0.821→0.490 — recall and false-emission move TOGETHER **within a single
run** (retires Fable's confound that the cross-adapter scatter mixes adapters/domains). Full coupling now:
controlled in-domain (v2/DEV) {(0.90,0.82),(0.79,0.49)} + cross-adapter 505 {base(0.42,0.23), v1(0.58,0.67),
v2(0.40,0.26)} — all monotone. LIMITATION: only 2 in-domain points survived (train() overwrote adapter_step
each eval; steps 250/375 lost — now FIXED via per-eval `adapter_eval_{step}` saving for any future run). The
(recall≥0.58, fe<0.15) corner sits off every version of the curve. D1 verdict + the mandate are unchanged.
