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

## MM-D1-SFT BUILD (2026-07-11, Opus 4.8 orchestrator/engineer) — Option A, CPU-first (STOP at GPU gate)
**Architecture fork resolved (human-ratified).** Reading the reuse modules surfaced a genuine spec gap: the
plan says "reuse exhaust_set's set loss" AND "greedy-decode at CP-A via countledger_probe_gpu + PROMPT_STANDARD_
COUNT (MF-6)." Those are incompatible — exhaust_set's augmented-Hungarian set loss is a STRUCTURED SlotHead loss
that cannot backprop through generated text; and for CP-A ("greedy decode") to test the TRAINED LoRA, training
MUST move the greedy TEXT output, i.e. a token-CE SFT. Surfaced to the human (AskUserQuestion) → chose **Option A:
Generative CE + structural β** (recommended). exhaust_set's gIoU/Hungarian/Poisson-binomial is reused for
canonical target ordering + scoring ONLY.

**Built (all CPU-selftest GREEN; GPU parts lazy-gated, 505 never read):**
- `scripts/countledger_sft.py` (7/7): `precision_budget_to_beta_v2` (SFT-MF-3 re-derivation — monotone, ratio=1
  at zero surplus, ratio<1 at the true negative surplus 0.726-vs-0.90, caps at 4.0 not the buggy [10,30] band;
  kills the stale 0.984/0.85 anchor) + `select_beta_ratio` (PRE-REGISTERED DEV-only grid selection, recall-first
  under the 0.90 precision floor + ext/gold≤1.25 anti-pump, precision-first fallback); target construction with
  round-trip fidelity through the eval parser (`_records_from_text`); `build_sft_examples` (SFT-MF-2 negatives —
  neg_absent + neg_wrong — at the frozen 0.35 rate via bounded retry; positive windows anchored on a real target
  instance); `paraphrase_query`/`paraphrase_vocab_ok` (SFT-MF-5 hygiene, gold-label-only); `masked_weighted_ce`
  (next-token-shift CE, ignore_index prompt mask, per-example asymmetric weight = β ratio); `within_span_pooled`
  (MF-C DEV read: precision/recall/q/ext_gold). GPU-gated: `build_lora_model` (Qwen2.5-VL-7B + PEFT LoRA on the
  language/cross-modal projections, vision tower frozen), `realize_frames`, `train()`.
- `scripts/countledger_sft_eval.py` (9/9): `cpa_metrics` (DECOY-INCLUDED precision = Fable's blocker fix +
  gold-only recall/q + LIFT null recall + blind-floor diagnostic); `cpa_verdict` (FROZEN ordered predicate:
  decoy red-flag → recall≥0.51 ∧ decoy-incl precision≥0.90 → Q≥0.25 → null recall<0.15); `cpb_bari_verdict`
  (bar-(i) certification: numeric legs 0.70/0.90/0.45 → the ratified BINDING wrong-input rider + decoy red-flag
  + SFT-MF-1b blind-floor as INVALID gates; blind-floor binds HERE not at CP-A because 0.613 > the 0.51 CP-A
  gate); `build_decoy_windows` (machine-exact zero-count decoys from the same cached videos: same video,
  label-disjoint question, non-overlapping E's exhaustive gold). GPU-gated: `run_within_span_505`,
  `run_null_greedy` (reuses the FROZEN cp0_null_assignment.json), `run_decoys`, `run_frozen_control` (MF-D).
- `research/countledger_sft_meta.json` (status **DRAFT_PENDING_XFAMILY_REVIEW**): the pre-registration of record
  — MF-6 primary arm 12f_qwen + PROMPT_STANDARD_COUNT verbatim + greedy; LoRA r16/α32/drop0.05 on q/k/v/o+MLP,
  vision frozen; the re-derived β map + DEV selection; MF-2 rates; MF-5 hygiene; DEV split; the FROZEN CP-A
  thresholds; the CP-B rider; SHOULD_10 disjointness; MF-4 peek budget. Verified CONSISTENT with the module
  constants. NOT chmod-444/sha256-frozen yet (freeze is AFTER the cross-family review, per the protocol).
- Regressions intact: exhaust_set 6/6, forge_compose 6/6, ledger_v 20, mm_common 6/6.

**Cross-family review DONE + FOLDED (before freeze, HANDOFF §3):** gpt-5.3-codex-high (code) + gpt-5.6-sol-xhigh
(design/config) via cursor-agent from an isolated dir; both self-ID'd non-Claude (OpenAI).
- **codex = BLOCK** (1 BLOCKER + 3 MAJOR + 1 MINOR), ALL folded: within_span_pooled zip-without-length-check
  (→ fail-loud assert); silent negative→positive fallback (→ counted + WARN); decoy None-endpoint bypass
  (→ conservative unbounded extents); one-decoy-per-Q not enforced (→ enforced); unescaped newline/pipe in
  description (→ sanitised). Confirmed OK: β map, DEV selection, weighted-CE shift/mask, verdict ordering.
- **Sol = BLOCK**, all CPU-testable findings folded: RAW-metric decisions (no 4dp gaming); non-empty
  control-COVERAGE gate (empty decoy/null → INVALID, no auto-pass); **Q-AWARE DEV β selection** (Q is the
  binding wall); grid coherence (<1 ratios in, 5.0>cap out); label-disjoint decoy = content-stem overlap (not
  exact-question equality) + skip None video_id; MF-5 hygiene checker INVOKED at construction; fail-closed
  `disjointness_gate` + media fingerprints; **honest relabel** (recall-tilted example-weight, NOT record-level
  β) + count_scale lever; CP-A header blind-floor wording; one-checkpoint CP-A peek. Sol DEFERRED (its
  "executable paths"): the GPU train/eval runners + real UnAV bank + artifact/SHOULD_10/MF-5 real-data checks —
  the GPU-dispatch phase. **Sol: do NOT freeze/fund until those are built.** Post-fold selftests: sft 8/8,
  eval 10/10; regressions intact. Reviews: scratchpad/sft_review/{codex_review.txt,sol_review.txt}.

## GPU-DISPATCH BUILD (2026-07-12, Opus 4.8, GPU permissions GRANTED) — data + runners + pre-GPU workflow
**Human: "Continue, you have GPU permissions."** Built the GPU-executable phase (Sol's gate) CPU-first + verified.
- **Substrate = UnAV-100 (ttgeng233/UnAV-100, 66GB raw-video tar + parquet).** Two decisive facts: (a) **SHOULD_10
  PASS** — UnAV videos are DISJOINT from the EC-Bench 505 (0 overlap vs 158 EC youtube ids); (b) **UnAV videos are
  already ≤60s** (max 60, median 44) → each video IS a segment-scale window; train DIRECTLY on real UnAV (the forge
  render pipeline is deferred to optional augmentation). 100 labels; **74 visual after filtering 26 audio-primary**
  (the 12f arm is no-audio + CP-0 showed 48fa≈12f, so filtering positives to visual events MATCHES the eval).
- **MF-5 report PASS** (`research/countledger_contamination_check.json`): 0 verbatim EC questions in training
  queries; shared bigrams are only the generic count scaffold; no event-specific phrasing leakage.
- **Code:** `countledger_sft.py` (+UnAV loader/`build_unav_examples`/`realize_frames`/split; `build_lora_model`
  [Qwen2.5-VL-7B + PEFT LoRA on language proj, vision frozen]; `train()` [masked weighted-CE, checkpoint/resume,
  DEV within-span eval + best-ckpt selection]; `beta_pilot_sweep`; `disjointness_gate` wired into `_prepare_data`;
  CLIs --smoke/--sweep/--train). `countledger_sft_eval.py` (`run_cpa` reusing the FROZEN `cp0_null.load_pinned_rows`
  + null assignment for exact trial integrity; per-arm decode logs; CLI --cpa). 2607 CP-0 video sections cached →
  CP-A eval cache-warm.
- **Pre-GPU adversarial verification WORKFLOW (Ultracode; wf_0df5565d-813, 20 agents, 6 dims → verify each):** 14
  raw, 3 refuted, **11 CONFIRMED — ALL FOLDED.** **BLOCKER:** the recall-tilt was a NO-OP — `masked_weighted_ce`
  normalised by `w.sum()` which CANCELS the weight at B=1 (the real call site); s5 masked it by using B=4. Fixed
  (`denom=has_tok.sum()`) + a B=1 regression guard. **MAJORs:** optimizer-state discarded on resume; DEV empty-read
  KeyError crash; `disjointness_gate` was dead code (now fail-closed in `_prepare_data`); control-coverage checked
  CONSTRUCTED not DECODED spans → a link-rotted null arm auto-passed LIFT vacuously (now per-arm decode-fraction
  gate → INVALID); `trial_ok` computed but never enforced → immutable verdict on a subset read (now fail-closed
  raise); `best` not persisted across resume → `adapter_best` (what CP-A reads) clobbered (now persisted). **MINOR:**
  run_cpa write had no makedirs + print-after-write. Post-fold: sft 9/9, eval 10/10, regressions intact.
- **NEXT:** extract videos (66GB, ~85% down) → GPU smoke (2-step train + 2-window CP-A) → β pilot sweep (DEV) →
  freeze config → first LoRA → CP-A. GPU lock FREE; offline flags + IPv4 + one job.

## GPU SMOKE + FREEZE + FIRST-LORA LAUNCH (2026-07-12)
- **GPU smoke GREEN** (both paths). Train smoke caught a REAL bug: LoRA target suffix list `gate/up/down_proj`
  matched the VISION tower MLP too → OOM. Fixed = language-ONLY LoRA regex (`.*language_model.*`) + gradient
  checkpointing + a hard 0-vision-adapter assert (392 lang / 0 vision adapters, 56.8GB peak). CP-A smoke green
  (within-span + decoys + null + decode-coverage + verdict + JSON write).
- **Timing measured:** train 10.6s/micro-step (gc REQUIRED — gc-off OOMs at ~94GB), greedy gen 3.24s. At this
  rate the funded ~5-7h buys ~960 training examples + CP-A ~1.7h. Held resolution/12f at the frozen-probe
  default (faithfulness to the 0.42 base). Single **β=1.5** for the cheap first LoRA; the DEV β sweep DEFERRED
  to pre-CP-B (a ~100-example/ratio sweep at 10.6s/ex = noise; training depth > β-tuning for a fair first kill).
  **Undertraining caveat recorded** (Fable gate-#4 must weigh it).
- **CONFIG FROZEN** `research/countledger_sft_meta.json` (sha256 `8ea37d3d…`, chmod-444, status
  FROZEN_PRE_FIRST_LORA_2026_07_12; CP-A predicate immutable + code-bound). Results go in separate files.
- **FIRST LORA LAUNCHED:** steps 240 × accum 4 = ~960 examples, β=1.5, DEV eval every 60 → best-by-(q,recall)@P
  checkpoint feeds CP-A. Detached + checkpoint/resume; .haste_gpu.lock held; offline + IPv4.

## CP-A RESULT + FABLE GATE-#4 (2026-07-12)
**First LoRA** completed (best step 120, DEV P=1.0/R=0.60/Q=0.64). **CP-A** ran on the pinned 505 (trial
integrity OK, cache-warm). `research/countledger_cpa_result.json` + `..._summary.md`.
- **FORMAL VERDICT: INVALID_INSTRUMENT** (controls-not-decoded) — the paired wrong-input NULL arm decoded only
  0.61 (< 0.80); ~759/1938 null spans uncached wrong-input videos (DATA-ROT; ~51 re-downloadable). The exact
  coverage gate the pre-GPU workflow added (F5) fired.
- **SUBSTANTIVE: a KILL on decoy over-emission**, robust to the null coverage (the KILL legs live on the
  100%-decoded DECOY arm). Metrics: recall **0.582** (≥0.51 ✓, base 0.42), Q **0.444** (≥0.25 ✓, base 0.18;
  just under bar-i 0.45), gold-only precision **0.985**, decoy-incl precision **0.849** (<0.90 ✗), decoy
  false-emission **0.669** (≥0.10 red-flag), null recall **0.052** (LIFT held ✓). **The wall MOVED from Q
  (CP-0) to PRECISION-ON-ABSENT-WINDOWS**: abstention is content-gated at the VIDEO level (null 0.052) but not
  the EVENT level (decoy 0.669). Recall + Q both moved HARD on a ~960-example undertrained LoRA — far more than
  P(DEC1)≈0.02 implied.
- **FABLE GATE-#4 (claude-fable-5, numbers re-verified vs raw JSON):** accept INVALID formally (don't waive the
  gate); a null completion → clean KILL, NEVER CONTINUE (peek-safe). Substantive KILL, pump-free, instrument
  NOT blind-passable. **P(bar-i | hard-negative follow-up) ≈ 0.10 (up from 0.04-0.05); P(DEC1) ≈ 0.03-0.04;
  P(MECHANISM_ONLY) ≈ 0.15-0.20.** Caught my causal over-claim → **base-model decoy read MANDATORY** before the
  fork (SFT-induced vs pre-existing base over-emission; the failed leg is the one the β=1.5 tilt was biased
  AGAINST). **Rec:** ~1.5 GPU-h close-out (null completion + base-decoy) → FORK: (b) fund hard-negative
  follow-up (same-video absent-event negatives + deferred β sweep + 2-4× examples, ~6-10 GPU-h; Fable lean
  ~0.55) vs (a) accept the citable trained-negative (~0.40). CP-B blind-floor ambiguity (0.503 vs 0.45) to pin.
- **Base-decoy read DONE (attribution):** base decoy fe **0.231** vs trained **0.669** → the SFT **INDUCED**
  the over-emission (tripled it), NOT a base ceiling. Well below Fable's 0.6 "deep-wall" threshold → the
  hard-negative fork (b) is well-supported; the recall-tilt (β=1.5 vs anchor 0.5) + weak negatives are the
  culprit. **Sharpened finding:** recall-tilted SFT buys recall at the cost of event-level over-emission;
  video-level abstention survives, event-level degrades (0.23→0.67). GPU lock released; all reads done.

## v2 RESULT + CP-A' + FABLE GATE-#4 (2026-07-12) — D1 DONE at the gate
Human funded fork (b). Built the v2 hard-negative recipe (581-595 temporal same-video hard negatives +
sub-window training + β=0.75 precision-protect) → pre-GPU workflow (BLOCKER: CP-A' thresholds unwired, fixed
+ e11) → v2 LoRA (DEV gold-subwindow P=1.0/R=0.897/Q=0.906) → **CP-A'** on the pinned 505.
- **CP-A' = INVALID_INSTRUMENT (null coverage 0.61; the ~55 wrong-input videos are PERMANENTLY dead —
  prefetch ok=0) / substantive KILL.** v2 vs v1: recall 0.582→**0.397** (<0.58 ✗), decoy-incl precision
  0.849→**0.907** (≥0.90 ✓), decoy fe 0.669→**0.256** (<0.15 ✗), Q 0.444→**0.257** (<0.40 ✗), null 0.052→0.011.
- **Fable gate-#4 (claude-fable-5, verified):** KILL certified; my "F1/extractor wall / frontier" framing
  OVER-CLAIMED. KEY reframe: **v2 REVERTED to the BASE operating point** (fe 0.256≈base 0.231 n.s.; recall
  0.397≈base 0.42 n.s.) — the hard negatives removed the SFT-INDUCED over-emission but only to the base
  abstention floor; below-base abstention was NEVER shown. The two arms BRACKET the corner (v1 exhaustive/
  over-emits; v2 abstains/under-recalls) but that proves it UNREACHED, not UNREACHABLE. Confounds: OOD-transfer
  (v2 DEV 0.897→505 0.397 vs v1 0.60→0.58; in-domain fe UNMEASURED), training instability, unmapped interior β.
  **P(bar-i|one more exp)≈0.05 (down from 0.10); P(DEC1)≈0.01-0.02.** 3 clean citable claims (induced
  over-emission; matched-hard-negs revert to base; sub-window recall fails UnAV→EC transfer). v2 NOT
  blind-passable (0.397/0.257 vs 0.147/0.087).
- **D1 DONE at the gate.** Fable REC: (~0.65) ACCEPT the KILL + a ~1-2 GPU-h inference-only close-out (v2
  IN-DOMAIN fe on DEV temporal negs — picks the capacity-vs-transfer HEADLINE; RUNNING) + write the two-arm
  trained-negative paper; (~0.25) one interior-β frontier figure (descriptive); (~0.10) gate-reopening (NOT
  rec). Then a HUMAN beat. Summaries: research/countledger_cpa_prime_summary.md + countledger_cpa_summary.md.

## CP-A RESULT + FABLE GATE-#4 (2026-07-12)  [v1 — see above for v2]
── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-SFT            STATUS: v2 CP-A' ruled (KILL / reverted-to-base, D1 DONE at the gate); in-domain fe diagnostic running; HUMAN fork (accept+write vs interior-β figure)
RAN (GPU, funded first-LoRA+CP-A ~5-7h envelope): first LoRA (~960 ex, β=1.5, ~2.8h) → CP-A on the pinned
        505 (~1.7h) → Fable gate-#4 leaf → base-decoy attribution read (running). Pre-GPU: Ultracode workflow
        (11 findings folded incl. the inert-recall-tilt BLOCKER) + GPU smoke (fixed a vision-LoRA OOM).
RESULT: CP-A = INVALID_INSTRUMENT (null data-rot coverage) / substantive KILL on decoy over-emission. BUT the
        training WORKED: recall 0.42→0.58, Q 0.18→0.44 (both passed CP-A), gold precision →0.985. The wall
        MOVED from Q to precision-on-absent-windows (video-level abstention intact 0.052, event-level fails
        0.669). Fable: P(bar-i|hard-neg follow-up)≈0.10 (up), P(DEC1)≈0.03-0.04 (up). A citable, informative
        trained-negative — NOT a recall/Q ceiling.
FROZEN-META: countledger_frozen_meta.json UNCHANGED (pin 8f5b28b3…). Mini-config FROZEN (sha 8ea37d3d, 444).
NEXT: HUMAN FORK (attribution FAVOURS b — base 0.23 << trained 0.67, SFT-induced/fixable): (b) fund a
        hard-negative follow-up (same-video absent-event negatives + β<1 / deferred sweep + 2-4× examples,
        ~6-10 GPU-h NEW; Fable lean ~0.55, now well-supported) vs (a) accept the citable trained-negative KILL
        (~0.40). Optionally complete the null (~1 GPU-h) for a formally clean KILL. If (b)/CP-B: pin the
        blind-floor ambiguity (0.503 vs 0.45) in the rider re-freeze. AWAITING the human's fork call.
BLOCKERS: the hard-negative follow-up = NEW funding beyond the ~5-7h envelope → HUMAN beat required. The FULL
        panel (bars ii/iii) still needs a separate human beat.
SPINE-DELTAS-PROPOSED: none yet (build/kill phase; PROPOSE-only per HANDOFF §6). CP-A = a trained-negative
        finding candidate for F-id assignment by MM-XCONS at ingest.
───────────────────────────────────────────────
