# MM-D1-SFT plan — recall-first, precision-preserving perceiver LoRA (2026-07-10)

*Draft plan of record for the D1 COUNTLEDGER perception SFT, for Fable plan-review (gate: plan/architecture).
Builds on `deep_research §3-D1` (plan of record) + the FROZEN bars (`countledger_frozen_meta.json`, pin
`8f5b28b3…`) + gate #3 (GREENLIGHT_LOW / Qwen / repin-505). Bars are READ-ONLY; this plan does not restate or
move them. Human pre-GPU beat: GRANTED "proceed SFT, cheap-kill-first" (2026-07-10).*

## 0. One-line
LoRA-fine-tune the Qwen2.5-VL-7B **segment perceiver** to be exhaustive-within-a-≤60 s-window under an
**asymmetric set loss with an ENFORCED precision floor** (not a "spend the precision surplus" objective — see
§2, the surplus does not exist on the repinned 505), feeding the already-built executable LEDGER-V aggregator;
prove bar (i) on the pinned 505 with a diff-in-diff vs a matched-config frozen Qwen control, gated cheap-kill-
first by an OOD within-span read BEFORE the ~2 GPU-day panel.

## 1. What is fixed (do not re-litigate)
- **Base = Qwen2.5-VL-7B** (family-switch HELD; the +0.204 InternVL delta was a verified over-emission
  artifact). NOT InternVL, NOT Omni-3B.
- **Trial set = the repinned 505** (`countledger_probe_pins.json`, pin `d05438f8…`, `trial_id_hash c5a4587c…`,
  manifest `e9faac93…`). Bars i/ii/iii all run on EXACTLY this list; trial integrity enforced by the verdict
  tree.
- **Bar (i) re-anchor:** within-span recall ≥ **0.70**, within-span precision ≥ **0.90**, EC-Bench count
  question-level exact ≥ **0.45** — all on the 505, trained arm vs frozen control at IDENTICAL inference config.
- **best_zero_train_cell = 0.539** (family-agnostic); enum-first (0.725) QUARANTINED (MF-E) — not a target,
  not a prompt regime, without a new freeze.

## 2. The honest read the objective MUST be built around (the precision wall)
On the CHOSEN base (Qwen) on the repinned 505, zero-train is: **recall ~0.40, precision ~0.66–0.73, q-level
~0.17–0.19** (12f_qwen 0.396/0.726/0.190; 48fa_qwen 0.335/0.661/0.170). Bar (i) needs 0.70 / 0.90 / 0.45.

**The §3-D1 objective rationale is stale.** It says "the measured failure is under-recall at precision 0.984,
so buy recall with the precision surplus." That 0.984 was the original LEDGER-V leg; **the fresh 505 probe does
NOT reproduce it — Qwen precision is 0.66–0.73.** There is **no precision surplus to spend.** Consequence:
- The SFT must lift **recall (+~0.30), precision (+~0.20), and q-level (+~0.26) simultaneously**, and recall vs
  precision are in tension (recall-pumping raises ext/gold and tanks precision — exactly the InternVL failure).
- Therefore the objective is **asymmetric (omission priced above hallucination) but with a HARD precision
  floor** — β tuned so dev precision holds ≥ 0.90, NOT a recall-only reward. This is MF-C made structural.
- **F1-redux risk is live:** this may re-derive F1 ("the ≤9B record-extractor is the wall") on a new substrate.
  The cheap-kill-first sequencing (§5) exists to detect that for a few GPU-h, not a full panel-day.

## 3. Method
- **Perceiver LoRA** on Qwen2.5-VL-7B (attn + MLP proj; r/α/dropout to be pinned in the config; target the
  language+cross-modal projection, freeze the vision tower first, unfreeze-tower ablation as a follow-up).
  Reuse the loading/decode path already wired in `countledger_probe_gpu.py` (12/48-frame + section audio, IPv4,
  section-only download) and the LoRA scaffolding pattern in `run_lora_adaptation.py`.
- **Task framing:** "list EVERY instance of {query event} in this ≤60 s window with timestamps" → typed records
  → LEDGER-V executor (unchanged; oracle 1.000). Training is at **segment scale (≤60 s)** — no long-context
  training; the ledger carries length.
- **Objective (the crux):** the **asymmetric augmented-Hungarian set loss** already implemented + CPU-certified
  in `exhaust_set.py` (M2: gIoU-1D matching, β-from-precision-budget, count calibration). Reuse its loss, do
  NOT rebuild. Prices omission > hallucination with an explicit precision-budget β; add open-vocab **query
  paraphrasing** at train time (the OOD mitigation from §3-D1.6).
- **Recall-first decoding arm (zero-train ablation):** sample-k enumerations → union/vote before aggregation
  (§3-D1.1d). Cheap; also an honest baseline for "did training beat decode-time tricks?"

## 4. Data + contamination (SHOULD_10, load-bearing)
- **Substrate:** UnAV-100 (hosted, ungated) + **self-generated synthetic composition** via `forge_compose.py`
  (M6: machine-exact gold counts/timestamps/prefix subtotals, confusability dial, boundary-artifact
  discriminator). DESED/AudioSet-Strong for the audio track where hosted.
- **Disjointness check (BEFORE training, report it):** UnAV-100 + synthetic source videos share NO source
  videos with the EC-Bench count 505 or CG-AV-Counting eval set. EC-Bench QA is newly annotated (no answer
  leak) but **video familiarity is the contamination axis**; CG-AV videos are HF-hosted — check ids against
  UnAV-100. A failed check blocks the SFT.

## 5. Sequencing — CHEAP-KILL-FIRST (bounds the downside; each checkpoint is a Fable gate #4 leaf)
- **CP-A (cheapest kill, ~first LoRA + inference on 505 gold spans):** after the first LoRA, compute bar (i)
  **within-span recall + precision + ext/gold** on the pinned 505 (EC-Bench is OOD vs the UnAV/synthetic
  training data — this IS the held-out transfer test, §3c). **KILL signals:** recall not moving toward 0.70,
  OR precision collapsing < ~0.90, OR ext/gold > 1.25 (MF-C anti-pump — recall bought by emission volume is
  moving AWAY from the bar). → Fable gate #4 leaf BEFORE any panel build.
- **CP-B (full bar (i)):** full within-span recall + precision + q-level on the 505, **diff-in-diff vs the
  frozen Qwen control re-run at the trained arm's EXACT inference config** (frames/span, audio, prompt, decode —
  MF-D). → Fable gate #4 leaf. Bar (i) is NECESSARY-not-sufficient; passing it alone is MECHANISM_ONLY.
- **CP-C (panel, bars ii/iii — only if CP-B passes):** the full frozen 8-arm panel on EC-Bench count (bar ii)
  + CG-AV-Counting Long-Acc vs AV-Reasoner-7B rerun (bar iii), **wrong-query control mandatory**, paired
  bootstrap + McNemar. ~2 GPU-days + CG-AV ~100 GB download (run AQ-13a first). Any bar PASS → Fable gate #4
  leaf + **cross-family gate #5** (gpt-5.6-sol-xhigh concept + gpt-5.3-codex-high code) BEFORE banking.

## 6. Guards (verbatim from gate #3 MUST-FIX; non-negotiable)
- **MF-C (anti-pump, load-bearing):** report within-span precision AND ext/gold at EVERY checkpoint from step 0.
  ext/gold > 1.25 on dev = red flag, not progress.
- **MF-D:** frozen Qwen control at the trained arm's exact inference config on the repinned 505.
- **MF-E:** enum-first quarantined; not a target/prompt regime without a new freeze.
- Trial integrity: report `trial_id_hash`/`N`/`manifest_hash` matching the pins on every bar run.

## 7. Compute + risk
- LoRA on 7B ≤ ~20 GPU-h on the 96 GB rig (7B inference already ran here). Detached, checkpointed, memory-guard
  + dead-skip pattern reused from `countledger_probe.py`. One GPU job on `.haste_gpu.lock` (currently FREE;
  don't preempt HASTE-v3).
- **Open risks for Fable:** (a) precision-wall / F1-redux (§2) — is the asymmetric-floor objective the right
  bet, or should CP-A be even cheaper?; (b) whether open-vocab paraphrasing is enough for EC/CG OOD transfer
  (the AV-Reasoner OOD negative); (c) data-rot — 505 is today's N and shrinking (reproducibility liability no
  bar captures); (d) is a subset-of-505 fast read acceptable for CP-A, or must CP-A use the full 505 for
  trial-integrity cleanliness (current plan: full 505, no sub-pinning).

## 8. Deliverables (CPU-first where possible, GPU-gated)
1. `scripts/countledger_sft.py` — LoRA training loop (reuse `countledger_probe_gpu` decode + `exhaust_set` loss
   + `forge_compose` data); CPU `--selftest` on a tiny fixture before any GPU.
2. `scripts/countledger_sft_eval.py` — CP-A/CP-B within-span + ext/gold read on the 505 + MF-D frozen control;
   feeds `dec1_verdict()`.
3. Freeze the SFT mini-config (LoRA r/α, β precision-budget, data mix, paraphrase set) per protocol
   (git + chmod 444 + sha256) BEFORE the GPU run; cross-family review of the config bar.
4. `agent_logs/MM-D1-SFT.md` — the run log + HANDOFF footer.

---

## FABLE PLAN-REVIEW RULING (2026-07-10) — ADOPT-WITH-CHANGES (operative spec; supersedes §5/§8 above)

Verdict **ADOPT-WITH-CHANGES**; every §2 number verified against raw artifacts. **P(bar (i) passes honestly)
≈ 0.20; P(DEC1 win) ≈ 0.06–0.10** (below gate #1's 0.12–0.15 — the vanished precision surplus is real bad
news; the plan is honest about it). The spine (stale-surplus diagnosis, asymmetric+floor objective, cheap-
kill-first, full-505 at CP-A) is verified-correct. Six pre-GPU MUST-FIXes + CP-0; **no frozen bar moves** — the
instrument fixes are gate-#4 VALIDITY controls, same pattern as the gate-#3 family-switch artifact ruling.

**BLOCKER Fable measured (not hypothesized): bar (i)'s within-span instrument is BLIND-PASSABLE.** Matching
(`ledger_v.py::event_precision_recall`) is multiset count-capped on the normalized event LABEL only (no
timestamp); the query supplies the label; the within-span protocol shows only gold (all-positive) windows.
`gold_n == n_gold_spans` for 50.3% of the 505, so the zero-perception policy "emit exactly one queried-label
record per shown window" scores **recall 0.613 / precision 0.990 / q-level 0.503** — clears the decisive
q-level (≥0.45) and the precision floor, at ext/gold ≈ 0.62 so **the ext/gold>1.25 guard NEVER fires** (guards
the over-emission side only). MF-C alone does NOT cover this. The SFT corpus as specified (windows built around
events → always ≥1 instance) would TRAIN this prior.

### The six MUST-FIXes (all pre-GPU; all land in the chmod-444 SFT mini-config BEFORE any GPU)
- **SFT-MF-1 (instrument hardening — decoy windows + blind-floor control):**
  (a) Add **zero-count decoy windows** to the within-span read — cross-question sections from the SAME cached
  videos (all 505 sit on multi-question videos: 93 videos × ~5–6 q → **zero new downloads**; machine-exact
  negatives because EC-Bench count gold is exhaustive per question). Pre-register a decoy false-emission
  red-flag (**≥0.10 → CP-A ambiguous-kill**); decoy-INCLUDED pooled precision must also hold ≥0.90.
  (b) Report the **blind 1-per-span floor (0.613/0.990/0.503)** beside CP-B as a gate-#4 VALIDITY control: a
  bar-(i) "pass" that does NOT beat the blind floor on recall AND q-level, or trips the decoy red-flag, is
  **INVALID_INSTRUMENT, not PASS** (frozen bar text untouched).
- **SFT-MF-2 (training negatives):** the forge_compose/UnAV mix MUST include, at a FROZEN rate, (a) target-
  absent windows (confusable event present, queried event absent → gold NONE) and (b) wrong-label queries over
  positive windows (→ NONE). Else P(count=0 | window) ≈ 0 is learned and SFT-MF-1 kills at CP-A.
- **SFT-MF-3 (re-derive the stale β map — bug in the mandated-reuse module):**
  `exhaust_set.py::precision_budget_to_beta` is anchored to `MEASURED_PRECISION=0.984 / TARGET=0.85` (lines
  64–65) and clips β to a floor of 10 → at the true (NEGATIVE) surplus (0.726 measured vs 0.90 target) it still
  prices misses ≥10× over false-alarms = exactly the recall-only objective we forswear; its docstring also says
  "NOT tuned on dev" (contradicts β-on-dev). Reuse the matching/count machinery (gIoU-1D, Hungarian, Poisson-
  binomial — all fine); **re-derive the β map for (measured 0.726, target 0.90, surplus<0), discard the [10,30]
  clip band**, and write the β-selection procedure (pre-registered, DEV-only, NEVER the 505) into the config.
- **SFT-MF-4 (505 peek budget + numeric CP-A kills):** pre-register — CP-A reads ≤2 checkpoints; ALL selection
  (checkpoint, β, data mix, paraphrase set) on DEV; the 505 is **kill-only until CP-B**; CP-B runs once per
  frozen config; extra reads logged as adaptive exposure (protects bars ii/iii too). Freeze **numeric** CP-A
  thresholds (proposed: kill if recall<0.55 OR precision<0.85 OR ext/gold>1.25 OR decoy-emission≥0.15 — exact
  values mine to set, pre-GPU + immutable).
- **SFT-MF-5 (paraphrase text-axis hygiene):** SHOULD_10 covers only the VIDEO axis — extend to TEXT. The
  paraphrase set is generated from UnAV/synthetic gold labels ONLY; NO EC-Bench/CG-AV question text, templates,
  or event vocabulary in any data-construction prompt (no EC-Bench few-shots to the paraphrasing LLM). Run +
  report an n-gram/vocab overlap check vs EC-Bench question text beside the §4 disjointness check.
- **SFT-MF-6 (pin the eval inference config):** the frozen config pins frames/audio arm (pre-declare the
  PRIMARY), decode params, and eval prompt = `PROMPT_STANDARD_COUNT` **verbatim** (no COUNT-scaffold / enum-
  style eval prompt without a new freeze; TRAINING prompts free). MF-D's control runs at exactly this config.

### CP-0 (R-7, strongly recommended — the only kill that costs ZERO training; run FIRST)
Zero-train **sample-k union/vote** on frozen Qwen over the 505 (~4–6 GPU-h, no training; small extension of the
existing `countledger_probe` harness). Probes the 25–31% question-level SILENCE mass: if union-of-k within-span
recall **plateaus ≤ ~0.55–0.60**, the events are not in the base model's output distribution at this frame
budget → a perception ceiling SFT on the same base/budget is unlikely to break → **KILL before ANY training.**
The vote/intersection direction is simultaneously the zero-train precision-lift read. **Pre-register CP-0's spec
+ numeric kill threshold in the mini-config BEFORE running** (it IS a 505 read → counts against the peek
budget); **quarantine its numbers exactly like enum-first** (diagnostic + honesty baseline; NOT
best_zero_train_cell, NOT a bar anchor — stays clean of SHOULD_11).

### Sequencing upgrades (revise §5)
- **CP-0 before any LoRA** (above).
- **Split CP-C:** run the **EC-Bench panel (bar ii) BEFORE** the CG-AV ~100 GB download + AV-Reasoner rerun
  (bar iii) — bars are conjunctive, so a bar-ii fail makes CG-AV moot; saves ~1 GPU-day + the download on the
  most likely CP-C failure. (CG-AV OOD transfer is the only kill that inherently waits to CP-C — acceptable.)

### Four missing items to add (revise §8)
1. **Define + freeze a video-disjoint UnAV/synthetic DEV split** — β-tuning, checkpoint selection, and the
   precision floor all depend on it; it is currently undefined (required by MF-3/MF-4).
2. **Timestamp honesty:** matching is LABEL-only → bar (i) certifies COUNT fidelity, not localization. Add a
   report-only timestamp-fidelity diagnostic at CP-B (on synthetic dev, timestamps machine-exact); keep the
   paper claim to counting/enumeration-by-count unless it passes (conservative-claims discipline).
3. **Data-rot artifact (actionable now, CPU):** tar + sha256 the 2118 cached sections as the reproducibility
   artifact for the 505.
4. **Mini-config freeze list (§8.3):** eval prompt+arm (MF-6), DEV split, numeric CP-A kills + peek budget
   (MF-4), decoy spec + blind-floor control (MF-1), training-negative rates (MF-2), re-derived β procedure
   (MF-3), CP-0 spec + kill threshold (R-7). ALL in the chmod-444 config BEFORE GPU; cross-family review before
   freeze (gpt-5.3-codex-high for the code-bound verdict/β semantics; gpt-5.6-sol-xhigh for the design).

### Operative sequencing (lean cheap-kill-first)
freeze CP-0-gate config → build CP-0 code (CPU-selftest) → **run CP-0** (near-free) → [survives?] → freeze the
FULL SFT mini-config → build `countledger_sft.py`+eval (CPU-first, Opus-4.6 review) → LoRA → **CP-A** (decoy-
hardened) → **CP-B** (blind-floor control + MF-D diff-in-diff) → **CP-C: bar ii then bar iii**. Human beat
before the LARGE training spend (post-CP-0).
