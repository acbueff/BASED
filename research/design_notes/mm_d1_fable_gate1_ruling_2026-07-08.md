# Fable ruling — Gate #1 PLAN ADOPTION: D1 COUNTLEDGER (2026-07-08)

Captured by the orchestrator from the Fable (`claude-fable-5-thinking-high`, readonly) plan-adoption review.
MM-D1-FREEZE must encode MUST-FIX #1–#6 verbatim into `countledger_frozen_meta.json` and fold SHOULD #7–#11.
Pair this with MM0's corrected AV-Reasoner number (see `mm0_release_verification_2026-07-08.md` +
`agent_logs/MM0.md`): **AV-Reasoner-7B CG-AV-Counting Long-Acc = 22.30** (the `interface_long_acc.py` setting);
the **35.83 is Ref Acc** (reference-clue-clip setting — easier, localization-leaking) and must NEVER be the
comparator for a Long-Acc run.

## VERDICT: ADOPT-WITH-CHANGES  (PAPER-FEASIBLE P ≈ 0.12–0.15 for the full DEC1 win)

## MUST-FIX (blocks freeze)

1. **Declare conjunction semantics.** Freeze verbatim: *"A DEC1 win requires bars (ii) AND (iii) to pass. Bar
   (i) is a necessary mechanism gate; passing (i) alone is a mechanism result, not a win."*

2. **Bar (ii)'s max must include AV-Reasoner-7B.** Amend to
   `COUNTLEDGER − max(cascaded+LRM, E2E-full-7B, RAG, Frame, SnapKV, AV-Reasoner-7B) ≥ +0.10` on EC-Bench count,
   McNemar/paired-bootstrap 95% CI > 0, AV-Reasoner run from the verified HF checkpoint on identical trials.

3. **Bar (i): matched inference config + delta floor.** Freeze: *"Trained and frozen arms run at identical
   inference configuration (frames/span, audio track, prompt, decoding). The frozen control is the best
   zero-train cell from the probe. The recall condition is within-span recall ≥ max(0.70, best-zero-train-cell
   + 0.10)."* (Delta floor stops dense sampling alone from pre-clearing the absolute 0.70.)

4. **Pin the trial set before training.** Freeze a seeded, download-verified EC-Bench count-subset item-ID list
   BEFORE any SFT; all paired comparisons (bars i and ii) run on exactly that list. Quote N + binomial/bootstrap
   CI with every threshold (at N≈47 the 0.45 bar is noisy; expand the pinned set if feasible before freezing).

5. **Bar (iii): margin + CI + identical trials + scope.** Amend: *"CG-AV-Counting Long-Acc > AV-Reasoner-7B
   re-run on identical trials AND > caption+LRM on identical trials, both with paired-test 95% CI > 0."*
   Pre-declare scope now: FULL Long-Acc with per-category (event/object/attribute) breakdown reported —
   otherwise the spatial-counting failure-mode note becomes a post-hoc rescope hatch. (Comparator = 22.30
   Long-Acc re-run, not a quoted leaderboard number.)

6. **Decision rule → MECE (fill the middle band).** Pre-register: *"If 0.55 < best cell < 0.85: GREENLIGHT SFT
   with bar (i) re-anchored per change #3 (delta over best zero-train cell)."* State clause precedence: the
   family-switch clause (non-Qwen ≥ +0.15 at matched sampling) composes with whichever band fires — it
   redirects the extractor, it does not override GREENLIGHT/RESCOPE.

## SHOULD (fold before freeze, not blocking)

7. **Encode the wrong-query control in a bar + add a trivial-prior arm.** Require the shuffled-question
   COUNTLEDGER run to collapse to ≤ comparator level; add a constant/mode-count arm to the panel (median gold
   counts ~4–5 make a constant guess nontrivial on exact-integer match).
8. **Within-span precision floor ≥0.90 in bar (i)** — the recall-first objective spends precision surplus;
   gate the "exhaustive, not hallucinating" claim directly.
9. **Pin load-bearing external numbers at freeze** (Gemini 2.5 Pro 40.8, human ≈85, AV-Reasoner numbers) with
   source URL + date — the why-use-this repair rests on them ([PAPER]-tagged).
10. **Contamination clause:** synthetic-composition + UnAV-100 training data verified disjoint from
    EC-Bench/CG-AV source videos.
11. **Cap the probe:** the 2×2 (+enumeration-prompt arm) is the whole probe; new cells require a new freeze
    (the retro's "one more cheap probe" expansion guard).

## PER-BAR RULING
- **Bar (i): FAITHFUL-WITH-CHANGE** (changes #1, #3, #8).
- **Bar (ii): FAITHFUL-WITH-CHANGE** (changes #2, #4, #7).
- **Bar (iii): GAMEABLE as written** → fixable per change #5; then the strongest bar in the set.

## DECISION-RULE RULING
**AMEND** — thresholds defensible (0.85 ≈ where q-level 0.45 becomes reachable: 0.85^5 ≈ 0.44; 0.55 leaves modest
headroom over frozen 0.488; +0.15 family jump reasonable), pre-commitment holds, but not MECE until change #6 is
folded (middle band + clause precedence). Freeze the bar-(i) FORMULA pre-probe; fill the best-zero-train-cell
constant from the probe by formula afterward (pre-committed, non-gameable).
