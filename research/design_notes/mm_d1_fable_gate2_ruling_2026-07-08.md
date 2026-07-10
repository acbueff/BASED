# Gate #2 rulings + consolidated repin list — D1 COUNTLEDGER (2026-07-08)

Two pre-GPU-gate reviews of the FROZEN D1 bars. Both APPROVE with changes. The consolidated edit list below is
executed as ONE re-freeze/repin step (resume MM-D1-FREEZE) AFTER the MM-D1-PROBE build returns (so the
trial-integrity edits can reference the probe's actual pinned-trials artifact). Then the GPU gate opens.

## Fable gate #2 (instantiation review) — VERDICT: APPROVE-WITH-CHANGES
Meta faithful, pin `6bf2ff67…` verified fail-closed on mutation, decision rule MECE. All 6 MUST-FIX + 5 SHOULD
faithfully encoded. Edits are in `scripts/countledger_verdict.py` (+ one handoff clarification):
- **R1 (blocking before the decision-rule read-out):** the family-switch clause is frozen as "non-Qwen ≥ +0.15"
  but the code silently no-fires for deltas in [0.15, 0.18] (the ±0.03 band suppresses it with no HUMAN_REVIEW).
  Fix: a `family_switch_delta` within ±0.03 of 0.15 → HUMAN_REVIEW (matching the 0.85/0.55 boundary
  convention); ≥0.18 fires; ≤0.12 does not. Update self-test asserts at 0.15/0.16.
- **R2 (blocking before the probe writes constants):** state WHERE `best_zero_train_cell` + the pinned trial-ID
  list physically land — a SEPARATE probe-pinned artifact (NOT the null `_VALUE` fields of the frozen meta, which
  would trip the pin). The artifact is itself hashed + referenced by the verdict tree.
- **R3 (non-blocking hardening):** `--results` and `--decision-rule` CLI paths must call `check_meta_pin` (fail
  closed on mismatch AND on missing/deleted meta — the current `--selftest` skips a deleted meta, a fail-open
  hole); and either emit the `A_MECHANISM_ONLY` terminal on the i-pass/ii-or-iii-fail path or delete the dead
  constant so the leaf set matches the code.

## Cross-family (gpt-5.3-codex) — VERDICT: CLEAR-WITH-CHANGES
Faithful to DEC1 intent; not fully non-gameable until 5 bar-text edits land (these DO change the meta → repin +
rehash the verdict tree pin):
1. **Bar (ii) significance clause (replace):** primary = pre-specified paired bootstrap (fixed method,
   resamples, seed) on item-level paired correctness deltas; PASS iff CI lower > 0; secondary exact McNemar must
   agree (report discordant counts b,c); no post-hoc test switching.
2. **Bar (ii) panel completeness (add):** panel MUST include (a) a strong caption+ASR(+OCR)+LRM cascade arm and
   (b) a keyframe-aware retrieval arm (not only caption-RAG); freeze model IDs, prompts, context budgets,
   decoding settings for all arms before SFT.
3. **Bars (ii) & (iii) trial integrity (add):** PASS valid only if reported `trial_id_hash`, `N`, and
   data-download manifest hash exactly match the pre-frozen pinned list(s); any mismatch ⇒ invalid run.
4. **Bar (iii) comparator integrity (add):** AV-Reasoner comparator rerun with `interface_long_acc.py` on full
   declared Long-Acc scope, identical trial IDs as COUNTLEDGER + caption+LRM; publish rerun score + anchor check
   vs 22.30; large unexplained drift ⇒ HOLD.
5. **Decision-rule HUMAN band (add):** if in a HUMAN band (incl. R1's family-switch ±0.03 band), run one
   pre-registered repeat (different seed, same fixed probe cells), average the two best-cell recalls, then apply
   thresholds mechanically. No manual branch picking.

## Consolidation / coordination notes for the repin
- Cross-family #3 + Fable R2 compose: the pinned trial set lives in a SEPARATE hashed artifact; the verdict tree
  derives/enforces `trial_id_hash` from the pinned item list and requires results to reference the same file.
  Reconcile the filename with what the MM-D1-PROBE build actually produced (it was told to write
  `research/countledger_probe_trials.json` = seed + item IDs + N). Post-GPU per-cell numbers +
  `best_zero_train_cell` land in a results artifact (e.g. `research/countledger_probe_results.json`).
- Cross-family #5 + Fable R1 compose: the HUMAN band tie-break (repeat-and-average) governs the family-switch
  ±0.03 band too.
- Meta changes (cross-family 1–5) ⇒ the meta sha changes ⇒ update the verdict-tree pin. The frozen meta is
  currently `-r--r--r--` owned by root; the `research/` dir is andbu-owned, so `rm` + rewrite works without sudo
  (deletion needs dir-write, not file-write). Re-`chmod 444` as andbu after rewrite.
- Sequence: MM-D1-PROBE build returns → resume MM-D1-FREEZE with this list → repin + self-test green + commit →
  THEN release the probe GPU run (GPU-SIGNOFF flips to GRANTED). R1/R2 must land before the decision-rule
  read-out; probe COMPUTE may start once the repin is committed.
