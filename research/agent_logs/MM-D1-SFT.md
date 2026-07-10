# MM-D1-SFT — recall-first, precision-preserving perceiver LoRA (ENGINEER, plan phase)

**Date:** 2026-07-10. **Role:** ENGINEER (plan). **Working dir:** `.../BASED`. **GPU-SIGNOFF:** within the
standing D1-ladder GPU-AUTONOMY (≤~20 GPU-h), but **NOT yet dispatched** — the plan is under Fable review and
the SFT mini-config must be frozen (git + chmod 444 + sha256 + cross-family) before any GPU.

## State
- **Upstream:** MM-D1-PROBE GREENLIGHT_LOW (gate #3, Fable) + **repin-505 DONE** (pins `d05438f8…`,
  `trial_id_hash c5a4587c…`, manifest `e9faac93…`; both selftests PASS). Human pre-GPU beat GRANTED:
  "proceed SFT, cheap-kill-first" (2026-07-10).
- **Plan of record:** `research/design_notes/mm_d1_sft_plan_2026-07-10.md` (drafted this session).
- **Fable plan-review:** DISPATCHED (background, claude-fable-5-thinking-high) — the plan/architecture gate.
  Awaiting ruling (ADOPT / ADOPT-WITH-CHANGES / REVISE + MUST-FIXes). Next-gate cadence: #4 (verdict-tree
  leaves) begins at CP-A.

## Plan summary (full detail in the design note)
- Base Qwen2.5-VL-7B (family HELD); LoRA on the segment perceiver; reuse `countledger_probe_gpu.py` decode +
  `exhaust_set.py` asymmetric set loss + `forge_compose.py` synthetic gold.
- **Objective corrected for the precision wall:** the §3-D1 "spend the precision surplus (0.984)" premise is
  STALE — fresh 505 Qwen precision is 0.66–0.73, no surplus. Objective = asymmetric (omission>hallucination)
  with an ENFORCED precision-budget β floor, NOT recall-only. F1-redux risk is live and explicitly tracked.
- **Cheap-kill-first:** CP-A within-span recall+precision+ext/gold on the 505 right after the first LoRA
  (the OOD transfer read) → CP-B full bar (i) diff-in-diff vs the MF-D frozen Qwen control → CP-C 8-arm panel
  (bars ii/iii) only if CP-B passes. Each checkpoint = a Fable gate #4 leaf; any bar PASS also needs
  cross-family gate #5 (gpt-5.6-sol-xhigh concept / gpt-5.3-codex-high code) before banking.
- **Guards:** MF-C (precision + ext/gold every checkpoint; ext/gold>1.25 = red flag), MF-D (matched-config
  frozen control), MF-E (enum-first quarantined), SHOULD_10 disjointness check before training, trial
  integrity on every bar run.

## Deliverables planned (CPU-first, GPU-gated)
1. `scripts/countledger_sft.py` (LoRA loop; CPU `--selftest` before GPU).
2. `scripts/countledger_sft_eval.py` (CP-A/CP-B read + MF-D control; feeds `dec1_verdict()`).
3. Frozen SFT mini-config (LoRA r/α, β, data mix, paraphrase set) — git+chmod+sha256 + cross-family review.
4. This log + HANDOFF footer.

── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-SFT            STATUS: PLAN drafted; Fable plan-review dispatched; NOT built, NO GPU yet
RAN: nothing on GPU; wrote the plan design note; dispatched Fable (background) for the plan/architecture gate.
RESULT: plan of record = design_notes/mm_d1_sft_plan_2026-07-10.md. Objective re-designed around the precision
        wall (no surplus on the 505); cheap-kill-first sequencing (CP-A/B/C) with Fable gate #4 at each leaf.
FROZEN-META: countledger_frozen_meta.json UNCHANGED (pin 8f5b28b3…). Repin touched only the pins artifact
        (d05438f8…) — bars NOT moved.
NEXT: fold Fable's ruling → freeze the SFT mini-config (git+chmod+sha256+cross-family) → dispatch ENGINEER
        build (CPU-first `countledger_sft.py` + eval; Opus-4.6 code review) → GPU: first LoRA → CP-A kill-check.
BLOCKERS: Fable plan-review ruling pending; SFT mini-config freeze pending; NO GPU until CPU selftests green +
        config frozen.
SPINE-DELTAS-PROPOSED: none yet (plan phase).
───────────────────────────────────────────────
