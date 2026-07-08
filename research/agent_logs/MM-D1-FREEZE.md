# MM-D1-FREEZE — D1 COUNTLEDGER bar freeze (ENGINEER)

**Date:** 2026-07-08. **Role:** ENGINEER. **Working dir:** `.../BASED`. NO GPU, NO model calls, NO training.
Authored + FROZE the D1 COUNTLEDGER pre-registered bar contract (`research/countledger_frozen_meta.json`) and
its code-bound MECE verdict tree (`scripts/countledger_verdict.py`), sha256-pinned. Did NOT ingest the spine,
did NOT push, did NOT move any other lane's bar.

## What I did
1. Read the load-bearing inputs (Fable gate#1 ruling, deep-research §3-D1, MM0 footer + release-verification
   note, ORCHESTRATION §0/§3 + ORCHESTRATION_MM board) and mirrored the frozen-meta / verdict-tree pattern of
   `ledger_v_frozen_meta.json` + `scripts/ledger_v_verdict.py`.
2. Encoded the contract with **every MUST-FIX #1–#6 VERBATIM** and **every SHOULD #7–#11 folded**, plus the
   **MM0-corrected bar-(iii) comparator** (AV-Reasoner-7B CG-AV-Counting Long Acc = **22.30** on
   `interface_long_acc.py`; the **35.83 Ref Acc is FORBIDDEN** as the Long-Acc comparator).
3. Built the code-bound MECE verdict tree; ran the CPU self-test; froze via ORCHESTRATION §0 rule d.

## What is encoded (the contract)
- **win_condition (MUST-FIX #1, verbatim):** *"A DEC1 win requires bars (ii) AND (iii) to pass. Bar (i) is a
  necessary mechanism gate; passing (i) alone is a mechanism result, not a win."* → `dec1_verdict()` evaluates
  bar_i (necessary, terminal on fail) → bar_ii → bar_iii; `DEC1_WIN` iff all three pass; bar_i-pass-only with a
  later fail = `MECHANISM_ONLY`/`NO_WIN`.
- **Bar (i)** `necessary_not_sufficient` (MUST-FIX #3 verbatim + SHOULD #8): matched inference config,
  within-span recall ≥ **max(0.70, best_zero_train_cell + 0.10)** (FORMULA frozen now; the constant is filled
  by MM-D1-PROBE by formula — pre-committed, non-gameable), within-span precision ≥ **0.90**, EC-Bench count
  question-level ≥ **0.45**.
- **Bar (ii)** (MUST-FIX #2 + #4 verbatim, SHOULD #7): COUNTLEDGER − max(cascaded+LRM, E2E-full-7B, RAG, Frame,
  SnapKV, **AV-Reasoner-7B**, **trivial-prior**) ≥ **+0.10** on the EC-Bench count subset, paired 95% CI > 0, on
  a **pinned seeded download-verified item-ID list fixed BEFORE any SFT**; report N + CI with every threshold;
  **wrong-query shuffled control must collapse to ≤ comparator**.
- **Bar (iii)** (MUST-FIX #5 verbatim): CG-AV-Counting Long Acc > **AV-Reasoner-7B re-run (ref 22.30,
  `interface_long_acc.py`)** AND > **caption+LRM** on identical trials, both paired 95% CI > 0; scope = **FULL
  Long Acc with event/object/attribute per-category breakdown** (no post-hoc subset rescope).
- **DECISION RULE (MUST-FIX #6, verbatim middle band) — MECE:** ≥0.85 → RESCOPE; 0.55<c<0.85 → GREENLIGHT SFT
  (bar (i) re-anchored to delta-over-best-zero-train); ≤0.55 → GREENLIGHT SFT; **family-switch** (non-Qwen ≥
  +0.15 at matched sampling) **COMPOSES** with whichever band fires (redirects the extractor, does NOT override).
- **SHOULD #9/#10/#11 folded:** pinned external numbers with source+date (Gemini 2.5 Pro 40.80, human 85.00,
  AV-Reasoner Long 22.30 / Ref 35.83); contamination clause (synthetic + UnAV-100 disjoint from EC-Bench/CG-AV
  source videos); probe-cap clause (the 2×2 + enum-prompt arm IS the whole probe; new cells need a new freeze).

## Freeze mechanics (ORCHESTRATION §0 rule d) — discharged
1. Wrote `countledger_frozen_meta.json` with `"status": "FROZEN"`. 2. `git commit` (f9e5737). 3. `chmod 444`.
4. sha256 = `6bf2ff673c4f180d5174d667ce093e2135947482aaa4f3b6eefa8f08eb2f7b3d` pinned into
`scripts/countledger_verdict.py`; self-test run → pin MATCHES + all leaves green. 5. `git commit` the verdict
tree (3bf3292). A bar mutation now flips the sha256 → the self-test fails CLOSED.

## Self red-team
- **Is bar (i)'s formula gameable?** No — the FORMULA `max(0.70, best_zero_train_cell + 0.10)` is frozen now;
  only the numeric `best_zero_train_cell` constant is filled from the probe by formula (MM-D1-PROBE), and the
  probe-cap clause forbids adding cells to lower it. The delta floor stops dense sampling alone from
  pre-clearing the absolute 0.70.
- **Is bar (iii) still gameable (the Fable flag)?** Fixed per MUST-FIX #5: full-scope Long Acc + per-category
  breakdown pre-declared (no rescope hatch), comparator is the **re-run** 22.30 on the SAME interface, and the
  Ref-Acc 35.83 is explicitly FORBIDDEN as the Long-Acc comparator.
- **Is the decision rule MECE?** Yes — bands closed at 0.85 (RESCOPE) and 0.55 (GREENLIGHT-low), open middle
  (0.55,0.85) GREENLIGHT-mid, exhaustive over [0,1]; family-switch composes, precedence stated (does not
  override). ±0.03 band on any boundary → HUMAN_REVIEW.
- **win_condition:** bar (i) is necessary (fail → forecloses the win + the mechanism claim); (ii)∧(iii) are the
  sufficiency pair; (i)-pass-only is `MECHANISM_ONLY`. Ordering tested (first-fail terminal).

── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-FREEZE            STATUS: DONE
RAN: authored + FROZE research/countledger_frozen_meta.json (3 bars + MECE decision rule; MUST-FIX #1–#6 verbatim, SHOULD #7–#11 folded; MM0-corrected bar-iii comparator 22.30 on interface_long_acc.py) and built + sha256-pinned scripts/countledger_verdict.py; CPU self-test green. No GPU, no training, no spine edit, no push.
RESULT: ENCODED — win_condition (ii∧iii; i necessary_not_sufficient) + bar (i) matched-config diff-in-diff [recall≥max(0.70, best_zero_train_cell+0.10) AND precision≥0.90 AND EC-Bench count q-level≥0.45] + bar (ii) decisive panel [+0.10 over max(cascaded+LRM,E2E-full-7B,RAG,Frame,SnapKV,AV-Reasoner-7B,trivial-prior), paired 95% CI>0, pinned pre-SFT trial set, wrong-query collapse] + bar (iii) external SOTA [Long Acc > AV-Reasoner-7B re-run (22.30, interface_long_acc.py) AND > caption+LRM, both CI>0, full-scope per-category] + MECE decision rule [RESCOPE≥0.85 / GREENLIGHT-mid 0.55–0.85 re-anchored / GREENLIGHT-low ≤0.55 / family-switch composes]. Verdict-tree leaves: DEC1_WIN, NO_WIN_MECHANISM_GATE_FAILED, MECHANISM_ONLY, NO_WIN_BARII, NO_WIN_BARIII, HUMAN_REVIEW; decision bands RESCOPE/GREENLIGHT_MID/GREENLIGHT_LOW/HUMAN. **PIN sha256 = 6bf2ff673c4f180d5174d667ce093e2135947482aaa4f3b6eefa8f08eb2f7b3d** (pin MATCHES). CPU-TESTS: self-test PASS (all leaves + bar_i→bar_ii→bar_iii ordering + decision_rule MECE bands + family-switch composition + pin check).
FROZEN-META: research/countledger_frozen_meta.json — status FROZEN (chmod 444); bars touched: authored bar (i)/(ii)/(iii) + win_condition + decision rule (this is the freeze; no prior bar moved).
ARTIFACTS:
  - research/countledger_frozen_meta.json — READ-ONLY (chmod 444) D1 bar contract; MUST-FIX verbatim + SHOULD folded + pinned external numbers + gold shapes + released-substrate map.
  - scripts/countledger_verdict.py — code-bound MECE verdict tree (dec1_verdict + decision_rule), torch-free, sha256-pinned, CPU self-tested (--selftest / --check-pin / --results / --decision-rule).
  - research/agent_logs/MM-D1-FREEZE.md — this log.
CPU-TESTS: 1 self-test suite PASS (0 fail); pin MATCHES.     GPU-RUN-CMD: N/A (freeze step; no GPU).
SPINE-DELTAS-PROPOSED:
  - F?: bar (iii) "beat the published 7B SOTA on Long Acc" is a WEAK bar — AV-Reasoner-7B Long Acc 22.30 is flat vs its Ola-7B base (17.92) and below Gemini 2.5 Pro (40.80)/GPT-4.1 (27.17); the meaningful frontier reference for the win-story is Gemini 2.5 Pro 40.80 ≪ human 85.00 (reported-not-gated context, per MM0's O?).
  - O?: should the DEC1 headline anchor on the frontier gap (Gemini 40.80 ≪ human 85.00) rather than on "> AV-Reasoner-7B 22.30"? (Carried from MM0; bar (iii) keeps 22.30 as the gate, reports the frontier gap.)
BLOCKERS: none. Non-blocking downstream prereqs (from MM0): (a) CG-AV video bytes need a logged-in HF account that accepted the auto-gate + HF_TOKEN; (b) EC-Bench media via yt-dlp ~50 KB/s + 4-id skiplist. The bar (i) `best_zero_train_cell` constant + the bar (ii) pinned trial-ID list are filled by MM-D1-PROBE by formula (pre-committed).
HANDOFF → Fable#2 + cross-family (gpt-5.3-codex): review the FROZEN bars for instantiation-faithfulness BEFORE the GPU gate. Frozen meta = `research/countledger_frozen_meta.json`; pin sha256 = `6bf2ff673c4f180d5174d667ce093e2135947482aaa4f3b6eefa8f08eb2f7b3d` (verify with `python scripts/countledger_verdict.py --check-pin`). Confirm win_condition + all three bars + the MECE decision rule instantiate the ruling faithfully (esp. bar-iii Long-Acc-not-Ref-Acc + the bar-(i) frozen formula).
HANDOFF → MM-D1-PROBE: the exact --smoke-ready probe intent is the FROZEN 2×2 {12-frame vs 48-frame+audio} × {Qwen2.5-VL-7B vs InternVL3.5-8B} + the single enumeration-first-prompt arm (probe-cap clause: this IS the whole probe; new cells need a new freeze). The probe (a) fills bar (i)'s `best_zero_train_cell` constant by formula = best-cell within-span recall, (b) pins the seeded, download-verified EC-Bench count-subset item-ID list BEFORE any SFT (bars i and ii run on exactly that list), (c) feeds `decision_rule(best_zero_train_cell, family_switch_delta)` → GREENLIGHT / RESCOPE (+ family-switch). Do NOT move a bar; a bar change is a human/Fable DEC.
NOVELTY-WATCH: none new this step (freeze only; MM0's VCBench-404 / LAT-Chronicle-trap re-confirmations stand).
───────────────────────────────────────────────
