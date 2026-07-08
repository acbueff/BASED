# MM-D1-FREEZE-v2 — D1 COUNTLEDGER gate#2 repin (ENGINEER)

**Date:** 2026-07-08. **Role:** ENGINEER (MM-D1-FREEZE-v2). **Working dir:** `.../BASED`. NO GPU.
Repinned the D1 COUNTLEDGER frozen contract after Fable gate#2 + cross-family gate#2 rulings
(`research/design_notes/mm_d1_fable_gate2_ruling_2026-07-08.md`). Did NOT ingest the spine, did NOT push.

## What changed (gate#2 edit checklist)

### Fable R1–R3 (`scripts/countledger_verdict.py`)
- **R1:** `family_switch_delta` within ±0.03 of 0.15 → `HUMAN` band (not silent no-fire); ≥0.18 fires; ≤0.12
  no-fire. Self-test asserts at 0.15/0.16.
- **R2:** Probe constants land in `research/countledger_probe_pins.json` (separate hashed artifact); frozen meta
  null `_VALUE` fields removed/replaced by `probe_pins_artifact` reference. Verdict tree pins
  `PROBE_PINS_SHA256` and enforces `trial_id_hash` / `best_zero_train_cell` from pins.
- **R3:** `--results`, `--decision-rule`, and default CLI paths call `_require_pins()` (fail closed on missing OR
  mutated meta/pins). `--selftest` fails closed on missing meta (no skip).

### Cross-family 5 bar edits (`research/countledger_frozen_meta.json`)
1. Bar (ii) significance: primary paired bootstrap (method/resamples=10000/seed=42); PASS iff CI lower > 0;
   secondary McNemar must agree; no post-hoc switching.
2. Bar (ii) panel: added caption+ASR(+OCR)+LRM cascade arm + keyframe-aware retrieval arm; freeze model
   IDs/prompts/budgets pre-SFT.
3. Bars (ii)+(iii): trial integrity — `trial_id_hash`, `N`, `manifest_hash` must match probe_pins; mismatch →
   `INVALID_TRIAL_INTEGRITY`.
4. Bar (iii): AV-Reasoner rerun integrity vs anchor 22.30; drift >2.0 pts → `HOLD_AVR_DRIFT`.
5. Decision rule: HUMAN band (incl. family-switch ±0.03) → one pre-registered repeat (seed+offset), average two
  best-cell recalls, apply thresholds mechanically.

### Additional leaf fix (R3)
- `MECHANISM_ONLY` terminal now emitted on bar_i-pass + bar_ii/iii-fail path (was dead constant).

## Freeze mechanics — discharged
1. `rm` root-owned frozen meta; rewrote `countledger_frozen_meta.json` (`MM-D1-FREEZE-v2`).
2. Authored scaffold `research/countledger_probe_pins.json`.
3. `git commit` (meta + pins scaffold).
4. `chmod 444` frozen meta.
5. sha256 meta pin = `8f5b28b39023b63ed29d5cd870fe51fcdf4280a3ca84a7f63e986d487436e30a`; probe_pins pin =
   `463ff44688398eaba63436c289e98e655c614bd5cb22758bdc820683e8381aff` — both pinned in verdict tree.
6. `python3 scripts/countledger_verdict.py --selftest` → **PASS** (all leaves + both pins MATCH).
7. `git commit` (verdict tree + logs + ORCHESTRATION_MM).

## Self red-team
- **R1 band at 0.18:** closed at upper boundary into fire (≥0.18), matching 0.85/0.55 convention.
- **Probe pins scaffold:** null values skip trial-integrity enforcement until MM-D1-PROBE fills; integrity
  self-tested with mock pins. Probe completion will require a legitimate re-pin of `PROBE_PINS_SHA256`.
- **McNemar:** `mcnemar_agrees` defaults True for backward-compat self-test base; eval must supply explicit field.

── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-FREEZE-v2          STATUS: DONE
RAN: gate#2 repin — rewrote research/countledger_frozen_meta.json (5 cross-family bar edits + probe_pins ref),
     authored research/countledger_probe_pins.json scaffold, updated scripts/countledger_verdict.py (R1 family-switch
     HUMAN, R2/R3 pin enforcement, trial integrity, AVR drift HOLD, MECHANISM_ONLY leaf), chmod 444 meta, both
     sha256 pins MATCH, CPU self-test green. No GPU, no spine edit, no push.
RESULT: REPINNED — meta pin **8f5b28b3…** + probe_pins pin **463ff446…**; verdict leaves include DEC1_WIN,
        MECHANISM_ONLY, INVALID_TRIAL_INTEGRITY, HOLD_AVR_DRIFT, HUMAN_REVIEW, decision_rule HUMAN at family-switch
        0.15/0.16. Fable cadence gate #2 folded.
FROZEN-META: research/countledger_frozen_meta.json — status FROZEN (chmod 444); bars amended per gate#2 ruling.
ARTIFACTS:
  - research/countledger_frozen_meta.json — READ-ONLY (chmod 444) D1 bar contract v2.
  - research/countledger_probe_pins.json — probe constant landing zone (hashed; MM-D1-PROBE fills).
  - scripts/countledger_verdict.py — code-bound MECE verdict tree, dual sha256-pinned, CPU self-tested.
  - research/agent_logs/MM-D1-FREEZE-v2.md — this log.
CPU-TESTS: self-test PASS; --check-pin PASS (meta + probe_pins).     GPU-RUN-CMD: N/A.
BLOCKERS: none for MM-D1-PROBE GPU release (repin committed; GPU-SIGNOFF may flip GRANTED).
HANDOFF → MM-D1-PROBE: fill countledger_probe_trials.json + countledger_probe_pins.json (best_zero_train_cell,
     trial_id_hash, N, manifest_hash) by formula; then legitimate re-pin of PROBE_PINS_SHA256. Run frozen 2×2,
     feed decision_rule(). Do NOT move bars.
HANDOFF → Fable#3: apply pre-registered decision rule to probe numbers once MM-D1-PROBE returns.
───────────────────────────────────────────────
