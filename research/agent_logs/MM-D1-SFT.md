# MM-D1-SFT — recall-first, precision-preserving perceiver LoRA (ENGINEER, plan phase)

**Date:** 2026-07-10. **Role:** ENGINEER (plan). **Working dir:** `.../BASED`. **GPU-SIGNOFF:** within the
standing D1-ladder GPU-AUTONOMY (≤~20 GPU-h), but **NOT yet dispatched** — the plan is under Fable review and
the SFT mini-config must be frozen (git + chmod 444 + sha256 + cross-family) before any GPU.

## State
- **Upstream:** MM-D1-PROBE GREENLIGHT_LOW (gate #3, Fable) + **repin-505 DONE** (pins `d05438f8…`,
  `trial_id_hash c5a4587c…`, manifest `e9faac93…`; both selftests PASS). Human pre-GPU beat GRANTED:
  "proceed SFT, cheap-kill-first" (2026-07-10).
- **Plan of record:** `research/design_notes/mm_d1_sft_plan_2026-07-10.md` (drafted this session).
- **Fable plan-review:** DONE (2026-07-10) — **ADOPT-WITH-CHANGES**, 6 pre-GPU MUST-FIXes + CP-0, all folded
  into the design note's operative-spec section. **P(bar i honest) ≈ 0.20; P(DEC1 win) ≈ 0.06–0.10.** Fable
  MEASURED a blocker: the bar (i) within-span instrument is BLIND-PASSABLE (emit-1-per-shown-window → recall
  0.613 / prec 0.990 / q-level 0.503, zero perception; ext/gold guard never fires). Fixes are gate-#4 VALIDITY
  controls — no frozen bar moves. Next-gate cadence: #4 (verdict-tree leaves) begins at CP-0/CP-A.

## CP-0 cross-family BLOCKER (2026-07-10)
The CP-0 gate config (`countledger_cp0_gate_meta.json`) was authored + sent for a cross-family design review
(GPT-5.6-Sol-xhigh, the concept slot). **Sol BLOCKED it:** count scoring is label-only, so the timestamp-
cluster union is a timestamp-diversity PUMP — a count-prior + spread timestamps scores ~1.0/1.0 with zero
perception (blind policy 0.613/0.990 sits next to the 0.65/0.90 greenlight). **This is the SECOND blind-passable
D1 instrument** (Fable: bar (i); Sol: CP-0). Config → `BLOCKED_PENDING_REDESIGN`; full review +
program-standard fix (gold-timestamp grounding + paired wrong-input null + calibration/locked split for
greenlight) in `research/design_notes/cp0_xfamily_sol_review_2026-07-10.md`. Fable (R-7 author) to adjudicate.
Engineer CP-0 build (background) will finish producing reusable scaffolding (sample-k extractor + runner +
clustering + selftest); its label-only scorer will be reworked to the grounded+null metric on redesign.
**Surfaced to the human** (the pattern is strategically material at P(win)~0.08). **Human chose (A): fix CP-0
+ Fable adjudicates + run** (not pivot). **CP-0 v2 spec proposed** (`design_notes/cp0_redesign_v2_2026-07-11.md`):
from the verified gold model, Sol fix #1 (gold-timestamp grounding) is LARGELY INFEASIBLE in the within-span
protocol (`oracle_records` gives every instance `t=span-start`, no sub-span times; the protocol pre-restricts
to the shown gold span), so Sol fix #2 (**paired WRONG-INPUT null, gate on the correct−null LIFT**) carries the
load — it defeats the content-agnostic-emission pump the exact way the program's wrong-query control does.
**Fable dispatched to adjudicate R-7 vs Sol + bless/revise v2** (7 open Qs incl. null construction, greenlight
optimism control, LIFT thresholds, still-worth-running). Engineer seams (`cp0_gate.count_fn`, null-frontier
second arm) are ready to build the blessed v2 on. NO GPU until v2 blessed + config re-frozen.

**Fable v2 adjudication (2026-07-11): BLESS-WITH-CHANGES / GO.** Conceded R-7's flaw fully (and owned that its
own plan-review missing-item #2 already flagged label-only matching — it failed to propagate it); confirmed
gold-grounding infeasible (EC-Bench has NO per-instance timestamps — verified in `ecbench_data.py`). **Reversed
the v2 draft's kill polarity:** KILL core = ABSOLUTE label-only frontier failure (upper bound → robust
evidence-of-absence); the LIFT gates the GREENLIGHT + vetoes a false-kill. Delivered a full executable predicate
+ frozen keys (kill: K1 abs-corner-fail ∧ K2 plateau ∧ K3 CI ∧ K4 lift-veto, both arms; greenlight: held-out-
half m-selection + LIFT≥0.20 + CI-lo90>0.10 + QLIFT≥0.10 + stability + TAU-invariance; HUMAN reason-codes incl.
`pump-dominated-pass` = the pump-share-of-bar-(i) finding that OUTRANKS CP-0). Null: density-matched +
label-excluded wrong-input (C2); wrong-query demoted to a 60-q report-only spot-check. **C6 precondition
VERIFIED by orchestrator** (93 videos, all multi-question). **Config rewritten to v2**
(`countledger_cp0_gate_meta.json`); **engineer resumed to build v2** on its scaffolding. ~9–12.5 GPU-h, GO.
NEXT: engineer v2 build → Opus-4.6 code review → freeze (chmod+sha256) → run → Fable gate-#4 leaf (+ Sol
cross-family if GREENLIGHT) → beat.

**CP-0 v2 EXECUTION (2026-07-11).** Engineer built v2 (`6ca5eea`) → cross-family **codex** code review
(core math CONFIRMED: bootstrap/held-out/pooling/predicate; 2 BLOCKER + 4 MAJOR + 1 MINOR, all latent/
happy-path-safe) → engineer folded all 8 (`28fefc1`: n_lift=0 false-KILL guard + single-arm guard + end=None
fix + leading-gate codification + `insufficient-null`/`incomplete-arms` reason codes + near-dup synonyms +
null-reuse report + companion-file split, config 1 MB→15 KB) → orchestrator re-verified (verify-keys 19/19,
all selftests green) → **FROZEN** (`0505d03`, chmod-444; config sha `5aa2f54d…`, companion `2d04e951…`). Null
coverage 475 full / 12 partial / 18 none over 505; 3/925 null spans reused >20× (flagged, non-blocking).
**GPU smoke GREEN** (both models load, both arms run, scorer clean, no falsy-0.0; 2q → HUMAN(insufficient-null)
= the guard firing correctly). **FULL RUN LAUNCHED** 2026-07-11 (pid 2464976, cache-warm pure inference,
checkpoint+resume, watcher `bo8800ve1`); GPU lock held. ~9–12.5 GPU-h. Three exits: KILL (scoped, citable neg)
/ pump-dominated-pass→HUMAN (bar-(i)-metric finding, outranks CP-0) / lift-gated GREENLIGHT (real perception).
Result → Fable gate-#4 leaf; a GREENLIGHT also needs Sol cross-family before banking.

## CP-0 v2 RESULT (2026-07-11) — VERDICT = HUMAN_FABLE_LEAF / mixed
Run finished clean (~12 GPU-h wall incl. a session boundary the nohup'd run survived; per-question checkpoint;
memory cleanup worked — peaked ~92 GB, recovered to ~52; GPU lock released). Both arms (12f_qwen, 48fa_qwen),
n=505, n_lift=475, **null VALID** (null union recall ~0.06–0.08 ≪ 0.50), tau-invariant {1,2,4}, wrong-query
spotcheck no-contradict. `research/cp0_v2_results.json` (verdict) + `.raw.json` (records, re-scorable via
`cp0_gate.py --score`).

Vote-m frontier (12f_qwen; 48fa within ±0.02):
```
 m   R      P      Q       LIFT     QLIFT
 1   0.712  0.384  0.099   +0.671   +0.091   (union)
 2   0.550  0.731  0.160   +0.553   +0.152
 3   0.420  0.908  0.176   +0.427   +0.171   (precision elbow)
 4   0.308  0.977  0.133   +0.314   +0.131
union recall by k: 0.397 / 0.520 / 0.635 / 0.712  (k=1/2/4/8; CLIMBING, not plateaued)
bestfeas (max R @ P>=0.85) = 0.420 / 0.401;  reaches (R>=0.65 & P>=0.90) = False
```
Legs (both arms): K1=T, **K2=F** (union not plateaued), K3=T, **K4=F** (significant LIFT), G0–G3=F, m*=null,
reaches_abs_corner=F → not KILL, not GREENLIGHT → HUMAN/mixed.

**Substantive read (three hypotheses adjudicated):** (1) count-prior/emission PUMP **REFUTED** — LIFT +0.67
(union) / +0.43 (elbow) over a valid null ~0.06; the model genuinely perceives the queried events. (2)
perception-ceiling KILL **REFUTED** — union recall 0.71 at k=8 and climbing → events ARE in the base's output
distribution, surfaceable by sampling. (3) NO greenlight — single-decode frontier tops at ~(0.42, 0.91); no
(0.65, 0.90) point. Classic "does under sampling, not greedily"; union ceiling 0.71 ≈ recall bar 0.70 (zero
margin), q-level peaks ~0.18 vs bar 0.45. Updates modestly TOWARD the SFT (precision-preserving concentration
of the sampling coverage) vs the prior P(DEC1)≈0.06–0.10, but the q-level gap + zero recall-margin are the risks.
**Fable gate-#4 leaf dispatched** (interpret + P re-estimate + SFT go/no-go + bless the leading-gate ordering).
The verdict is HUMAN (not GREENLIGHT) so Sol gate-#5 not yet triggered.

### FABLE GATE-#4 RULING (2026-07-11) — verdict FAITHFUL (bit-identical re-score); GO-STAGED
Fable re-scored from raw (bit-identical), verified both hashes, and **corrected the orchestrator's over-claim**:
- **Pump REFUTED = the strong, real result** (LIFT +0.67/+0.43 over a valid null; content-agnostic pump dead).
- **BUT "union 0.71 reachable" OVER-CLAIMED:** at union@8 the model emits **1.85× gold** clusters (spray);
  label-only min-cap converts query-conditioned timestamp SPRAY into fake coverage, which the wrong-input null
  is structurally blind to (null video lacks the events → LIFT stays huge). Honest samplable coverage ∈
  **[0.42, 0.71], top end optimistic**; K2=F means "can't kill on plateau," NOT "0.71 is in-distribution."
  48fa ≈ 12f (no input-side headroom).
- **Q-leg is the binding wall** (I under-weighted it): Q 0.176→0.45 exact-count; oracle ceiling ~0.68
  (160/505 under-emit even at union@8; only 50/505 land exactly-N now). Strictly harder than the recall leg.
- **Re-estimates (DOWN): P(bar i honest) ≈ 0.04–0.05; P(DEC1 win) ≈ 0.02 (0.01–0.03)**, contra my "updates
  toward." What updated UP is interpretability/info-value (a trained result is readable; SFT trains on real
  signal). **P(MECHANISM_ONLY) ≈ 0.08–0.10 = the modal positive** (but MECHANISM_ONLY is NOT a DEC1 win).
- **GO — STAGED, not the unstaged 20 GPU-h:** **CP-A after the first LoRA (~5–7 GPU-h) is the next kill** — eval
  greedy on the 505 at matched config + re-run the paired null; KILL unless (a) greedy recall @P≥0.85 closed
  ≥1/3 of the 0.42→0.70 gap (**≥~0.51**), (b) **Q ≥ 0.25**, (c) LIFT held (null recall < 0.15). Pre-register
  exact CP-A numbers (MF-4) before GPU.
- **RIDER (Fable DEC, HUMAN to ratify):** bar-(i) certification REQUIRES the paired wrong-input LIFT control,
  **BINDING not report-only** (floor: null recall ≤ 0.15 at the certification decode, else bar (i) = INVALID) —
  the S8/A8 asymmetric loss pushes toward over-emission that label-only precision can't police. This AMENDS the
  frozen bar (i) → a deliberate re-freeze of `countledger_frozen_meta.json` iff the human ratifies.
- **Leading-gate ordering (incomplete-arms→insufficient-null→null-anomaly, fail-closed before KILL/GREENLIGHT):
  BLESSED** (fixes a real defect in Fable's original trailing placement; `pending` tag superseded by this
  ruling — recorded here; the frozen config is left as the immutable pre-registration record).
- **Bookkeeping (non-blocking):** run_log `sections_ok 2077/fail 55` vs cache `2104/2104` — reconcile the
  section arithmetic in the run record (verdict inputs unaffected: n=505/505, n_lift=475 exact); spotcheck ran
  58/60 (report-only, fine); null_reuse_max=33 on 3 spans immaterial to the K4-veto/anomaly role here.

**DECISION → HUMAN:** fund the staged SFT (CP-A first-LoRA kill + ratify the rider) vs pivot to M8 vs write-up
now. At P(DEC1)≈0.02 with a cheap definitive staged path + a citable pump/ceiling adjudication regardless.

### HUMAN DECISION (2026-07-11): FUND THE STAGED SFT (CP-A first-kill). Rider RATIFIED.
- **CP-A first-LoRA kill — PRE-REGISTERED NOW (before any training; MF-4):** after the first LoRA checkpoint,
  eval GREEDY on the pinned 505 at the SFT's matched inference config + re-run the paired wrong-input null.
  **CONTINUE only iff all three:** (a) greedy within-span recall @P≥0.90 ≥ **0.51** (closes ≥⅓ of the frozen
  0.42→0.70 gap), (b) EC-Bench count **Q ≥ 0.25**, (c) **LIFT held** (null within-span recall < 0.15). Else
  KILL D1 (a complete trained-negative). These thresholds are FROZEN here; the SFT build pins the matched config.
- **Wrong-input rider RATIFIED (applies at bar-(i) CERTIFICATION, not CP-A):** bar (i) certification REQUIRES
  the paired wrong-input LIFT control, BINDING — null within-span recall ≤ 0.15 at the certification decode,
  else bar (i) = INVALID (not failed). This AMENDS the DEC1 frozen bar (i) → a deliberate re-freeze of
  `countledger_frozen_meta.json` (chmod-444 root:root: rm+rewrite+re-chmod+repin verdict sha) done AT
  certification time, only if CP-A passes. Recorded ratified now; applied later.
- **NEXT ARC = MM-D1-SFT build** (S8/A8 asymmetric-loss LoRA per `design_notes/mm_d1_sft_plan_2026-07-10.md`
  + its 6 MUST-FIXes) → first LoRA → CP-A kill. See `HANDOFF_PROMPT_2026-07-11_MM_ORCHESTRATOR_v4.md`.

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
NEXT (revised per Fable): freeze the CP-0-gate mini-config → build CP-0 code (sample-k union/vote on frozen
        Qwen; CPU-selftest) → run CP-0 (~4–6 GPU-h, near-free zero-train KILL gate) → human beat with CP-0
        result → iff survives: freeze FULL SFT mini-config (6 MUST-FIX) + build countledger_sft.py+eval
        (Opus-4.6 review) → LoRA → CP-A(decoy-hardened) → CP-B(blind-floor + MF-D) → CP-C(bar ii then iii).
BLOCKERS: CP-0-gate config freeze pending; NO GPU until CP-0 config frozen + its CPU selftest green. LARGE
        training spend gated on CP-0 survival + a human beat.
SPINE-DELTAS-PROPOSED: none yet (plan phase).
───────────────────────────────────────────────
