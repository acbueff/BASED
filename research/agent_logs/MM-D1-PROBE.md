# MM-D1-PROBE — D1 COUNTLEDGER zero-train 2×2 probe harness (ENGINEER, build phase)

**Date:** 2026-07-08. **Role:** ENGINEER (build). **Working dir:** `.../BASED`.
**GPU-SIGNOFF:** PENDING — built + CPU self-test + trial-set pinning only; STOP at GPU gate.

## What I did
1. Read load-bearing inputs: `countledger_frozen_meta.json` (READ-ONLY), `MM-D1-FREEZE.md` footer,
   `LV-P01.md` (section-only yt-dlp ~50 KB/s + skiplist), `mm_d1_fable_gate2_ruling_2026-07-08.md`
   (probe constants → separate artifact, NOT frozen meta `_VALUE` fields), and reused
   `ledger_v.py` / `ledger_v_gpu.py` / `ecbench_data.py` extraction metrics.
2. Built `scripts/countledger_probe.py` — the FROZEN 2×2 `{12-frame vs 48-frame+audio} ×
   {Qwen2.5-VL-7B vs InternVL3.5-8B}` + single `enum_first_12f_qwen` arm; mockable segment
   extractors; RAW per-cell recall/precision/question_level + per-question JSON (no bar thresholds);
   `--pin-trials` / `--selftest` / `--run` entry points.
3. Built `scripts/countledger_probe_gpu.py` — lazy GPU wiring (Qwen2.5-VL-7B + InternVL3.5-8B-HF,
   12 vs 48-frame decode, optional section ASR for audio cells, enum-first prompt variant); reuses
   `ledger_v_gpu` section-download + pyav decode (IPv4, section-only).
4. Pinned the EC-Bench count trial set: `--pin-trials --hf` → `research/countledger_probe_pins.json`
   (+ mirror `countledger_probe_trials.json`). yt-dlp metadata fetchability probe over 146 unique
   YouTube ids (134 ok / 12 fail); 20 skiplist question_ids excluded; `manifest_hash` left null
   (filled post-GPU download-verify).

## Probe cells (pre-registered; probe-cap clause)
| cell_id | sampling | model | prompt |
|---------|----------|-------|--------|
| `12f_qwen` | 12-frame | Qwen2.5-VL-7B-Instruct | standard |
| `12f_internvl` | 12-frame | InternVL3.5-8B-HF | standard |
| `48fa_qwen` | 48-frame+audio | Qwen2.5-VL-7B-Instruct | standard |
| `48fa_internvl` | 48-frame+audio | InternVL3.5-8B-HF | standard |
| `enum_first_12f_qwen` | 12-frame | Qwen2.5-VL-7B-Instruct | enum-first (supplementary) |

Decision rule reads **2×2 best-cell within-span recall only** (+ family-switch delta at matched sampling).

## Pinned trials (pre-SFT)
- **N = 821** EC-Bench Counting `question_id`s (seed=0; all non-skiplist rows).
- **trial_id_hash** = `c45e33018533a0b9ed74e67178f167b1be69ae4826652bb56572ac0ce8e5c0f9`
- **artifact_sha256** = `bf75070e7e2620bef63f7a5b0deebba657013fa4a23c27fd36b363989ae66f4e`
- **manifest_hash** = null (placeholder until GPU section-download verify pass).

## Self red-team
- **Gameable pin expansion?** No — probe-cap clause fixes the cell set; pins file holds trial IDs only.
- **Skiplist bypass?** `enrich_row_availability()` resolves YouTube id from `video_url` (integer
  `video_id` alone does not hit the 4-id skiplist).
- **Bar thresholds in probe output?** Deliberately omitted — RAW metrics only; `countledger_verdict.py`
  applies bars after GPU.
- **Pin vs verdict-tree pin?** Frozen meta sha256 mismatch observed (`8f5b28b…` on disk vs pinned
  `6bf2ff67…`) — MM-D1-FREEZE-v2 Gate#2 repin in flight; probe does NOT edit frozen meta.

---

## UPDATE 2026-07-08 (v2 session, Opus 4.8 orchestrator) — SMOKE BUG FIXED, GPU smoke GREEN ×2

**Root cause of the smoke crash (`rows_for_pins`: "pinned item_ids missing ['1003','1005',…]"):** a
**double-filter**. `main()` under `--run --smoke` filtered rows to the pinned 821, sliced `rows[:2]`,
then passed the FULL `pins` to `run_probe()`, which called `rows_for_pins()` AGAIN on just the 2 sliced
rows → 819 "missing". The full-set filter at line ~547 succeeds; the crash was purely the re-filter on
the sliced smoke rows. Reproduced on the CPU fixture before fixing.

**Fix (committed):**
1. `subset_pins(pins, keep_ids)` — `--smoke` now slices the pin list to the SAME K rows it loads, so
   run_probe's internal re-filter stays consistent. Preserves `full_trial_id_hash`/`full_N`, sets
   `smoke_subset=True`, recomputes the subset `trial_id_hash` (a smoke results file can never be mistaken
   for a decision-grade N=821 result). Added `--smoke-k` (default 2).
2. `run_cell` now extracts each row's segments **ONCE** (was TWICE — a redundant second GPU inference
   pass; decode is deterministic, `do_sample=False`) and reuses `extracted` for both the per-question
   detail and the aggregate summary. Halves the compute-bound cost; identical numbers verified (best-cell
   recall 0.1935 before/after).
3. `download_coverage(rows, log)` — additive **effective-N accounting** (download_complete/partial/none
   per question, sections_ok/fail, `manifest_hash`) threaded via a per-run `log`; GPU extractor now records
   `download_ok` (already recorded `download_fail`). Does NOT alter RAW metrics — lets Fable's gate #3
   choose whether the decision rule reads all-N or the download-complete subset, and sets the manifest.
4. CPU self-test extended: smoke-path regression + download_coverage regression. `--selftest` PASS;
   verdict `--check-pin` → meta_pin_ok:true, probe_pins_pin_ok:true (FREEZE-v2 repin confirmed landed).

**GPU smoke ×2 GREEN** (fenhabbanis, RTX PRO 6000, `ml` env, IPv4, held `.haste_gpu.lock`): both models
load (Qwen2.5-VL-7B + InternVL3.5-8B-HF); N=2 pinned questions (`1`,`1001`) × 5 cells end-to-end; RAW
per-cell recall {12f_qwen 0.194, 12f_internvl 0.065, 48fa_qwen 0.032, 48fa_internvl 0.065}, enum-first
arm **0.581**; `download_coverage` = 2/2 complete, 17 sections OK / 0 fail. Numbers are n=2 — NOT
decision-grade; smoke only validates the harness. `decision_rule_preview` band = GREENLIGHT_LOW (preview
only; gate #3 is Fable's on the FULL 2×2).

**Cache reality:** only 11 unique videos cached (LV-P01 `_p1b` + smoke `_probe`); pinned set spans 146
YouTube ids → most need fresh section downloads. Retro warned ~50 KB/s / ~47-per-week, but the smoke
pulled 17 sections in ~3 min, so throughput may have recovered. FULL 821 run launched detached; effective
N will be whatever `download_coverage` records — the decision rule should read the download-complete
subset (Fable to ratify at gate #3). `countledger_probe_pins.json` `manifest_hash` stays null until the
FULL run's coverage manifest is folded in.

---

## UPDATE 2026-07-10 (v2 session cont.) — first full run STALLED; RESILIENT harness rebuilt + relaunched

**First full 821 run (launched 2026-07-08 13:47) was KILLED at ~41 h.** Two failure modes, both
predicted at launch:
- **Dead-video download stall:** progress collapsed to ~151 sections in the last 23 h (~0.1/min) —
  it was grinding on unreachable YouTube videos, each burning up to 600 s × 3 retry timeouts *per
  span*. Reached ~2107/3248 sections (~65%).
- **GPU memory ratchet toward OOM:** 34 GB (9 h) → 46 GB (18 h) → 77 GB (41 h), monotonic; would have
  hit the 97 GB ceiling and OOM-crashed. **No checkpoint** → an OOM would have lost all 41 h of
  inference. Human DEC: kill + rebuild resilient (the 2107 downloaded sections are cached + preserved).

**Resilient harness (committed 7c055af), reuses the cached sections:**
1. **Per-video dead-skip** — after a video hard-fails a download, its remaining spans are skipped for
   the rest of the run (shared across all cells via the run `log`): one dead video = one timeout, not
   one-per-span.
2. **Fail-fast downloads** — `LEDGER_V_DL_TIMEOUT`/`LEDGER_V_DL_RETRIES` env (flags `--dl-timeout 120
   --dl-retries 2`); dead links cost ~4 min, not ~30.
3. **Memory fix** — `_cuda_cleanup()` (gc + `torch.cuda.empty_cache`) every `--cleanup-every` (10)
   questions; smoke confirmed GPU frees to 165 MiB on exit.
4. **Per-cell atomic checkpoint + auto-resume** (`<out>.ckpt`; `--fresh` restarts; dropped on success)
   + `--progress-every` heartbeats — a crash now resumes at the last completed cell, never losing all.
5. **`cache_coverage()`** — authoritative, resume-proof effective-N read straight from the on-disk
   section cache (run-log kept as `run_download_log` diagnostics).

CPU self-test extended (checkpoint round-trip + cache_coverage). **GPU smoke k=4 GREEN**: 4/4
download-complete, 26/26 sections, 0 dead videos, per-cell checkpoints + heartbeats, GPU 165 MiB on
exit. **FULL resilient run relaunched 2026-07-10 07:09** (pid 3692404, `--out
countledger_probe_results.json`, checkpoint at `.ckpt`); watcher re-armed. Smoke recall previews
(n≤4, NOT decision-grade): best 2×2 ≈ 0.25 (12f_qwen), enum-first ≈ 0.75.

---

## RESULT 2026-07-10 13:01 — resilient full 2×2 COMPLETE; scored; gate #3 dispatched to Fable

Resilient run finished cleanly in ~6 h (no stall, no OOM; GPU freed to 175 MiB; checkpoint auto-dropped
on success). `research/countledger_probe_results.json` written (821 questions × 5 cells, RAW).

**Effective N (cache_coverage, authoritative):** 505 download-COMPLETE / 6 partial / **310 none**
(undownloadable YouTube videos) of the pinned 821; 2118/3248 gold sections cached; run manifest_hash
`e9faac93…` (pinned manifest was null at freeze). The all-821 pooled recall is deflated (~0.03–0.05) by
the 310 zero-match undownloadable questions in the denominator.

**Decision-grade numbers — canonical pooled within-span recall on the 505 download-complete subset**
(reconstructed to match `summarize_extraction` pooling; probe-week frozen reference was 0.488):
| cell | recall | precision | q-level |
|---|---|---|---|
| 12f_qwen | 0.396 | 0.726 | 0.190 |
| 12f_internvl | 0.512 | 0.403 | 0.051 |
| 48fa_qwen | 0.335 | 0.661 | 0.170 |
| **48fa_internvl (best 2×2)** | **0.539** | 0.354 | 0.044 |
| enum-first_12f_qwen (supp.) | 0.725 | 0.497 | 0.101 |

- `decision_rule(0.539, +0.204)` → **band = HUMAN** (0.539 within ±0.03 of the 0.55 GREENLIGHT-low
  boundary); **family_switch = TRUE** (InternVL−Qwen at 48f+audio = +0.204).
- **Three load-bearing issues escalated to Fable (gate #3):** (1) HUMAN-band + the frozen seed-repeat
  tiebreak is degenerate under greedy decoding; (2) effective-N validity (821→505; null→new manifest;
  bar ii/iii trial integrity reconciliation / possible repin); (3) **family-switch gameability** — the
  InternVL recall win is precision-collapsing (0.354 prec / 0.044 q-level) vs Qwen 12f (0.726 / 0.190),
  i.e. multiset recall inflated by over-generation; is the +0.204 real perception or a precision trade?
- Substantive direction regardless of band technicality: **GREENLIGHT SFT (low band)**; RESCOPE (≥0.85) far
  off. **BUT the family-switch is very likely an ARTIFACT** (CPU diagnostic post-scoring): InternVL emits ~3×
  the records of Qwen (mean extracted_n 8.5–10.3 vs 3.4–3.7; ext/gold ratio 1.3–1.5 vs Qwen 0.5; 28–33% of
  InternVL questions emit >2× gold vs ~4% Qwen). Multiset count-recall is inflated by over-generation →
  InternVL's +0.204 recall edge is a precision-trade, not perception. Family-switch should likely HOLD on
  Qwen; raw-text audit (parse-bug vs genuine-spam) is the last confirm. Fed the qualitative concern to Fable;
  will hand the quantitative ratios on fold. Then repin `best_zero_train_cell`/`manifest_hash`, GPT-5.5
  x-family check before banking.

## GATE #3 RULING (Fable, 2026-07-10) — GREENLIGHT_LOW / Qwen / repin-to-505

Fable verified all numbers from the raw artifacts + ran diagnostics I hadn't. Ruling:
- **(a) Band: HUMAN-resolved-to-GREENLIGHT_LOW.** decision_rule(0.539) routes to HUMAN (|0.539−0.55|=0.011);
  the seed-repeat tiebreak is degenerate under greedy decode. Resolved by re-anchor invariance: bar-(i) recall
  bar = max(0.70, 0.539+0.10) = **0.70** in BOTH adjacent bands (and across the bootstrap CI [0.483,0.596]).
  Recorded as a Fable DEC (bar-adjacent interpretation, not a bar edit); tiebreak text to be amended for future
  lanes (deterministic-decode → trial-resampling bootstrap + re-anchor-invariance instead of seed-repeat).
- **(b) Family-switch: HELD → Qwen2.5-VL-7B.** The +0.204 fires mechanically (CI [0.153,0.256]) but is a
  precision-traded over-emission artifact: count-recall = min(extracted_n, gold_n)/gold_n is monotone in
  emission volume; InternVL emits 1.5×/gold vs Qwen 0.5×; on the 267 non-over-generating questions the delta
  is **+0.036** (no-fire), on the 238 over-generating ones +0.454. Pooled F1 + q-level both favor Qwen; the
  12-frame matched read (+0.116) is a clean no-fire. Clause to be amended (new-freeze): void recall-only family
  comparisons when the higher-recall family's ext/gold > 1.
- **(c) Effective-N: proceed on 505; REPIN REQUIRED pre-SFT.** The 821-pin violated MUST-FIX #4 (never
  download-verified; manifest was a PLACEHOLDER) — repinning to the download-verified 505 FULFILLS the contract.
  All-821 pooled recall is meaningless (two pathological gold_n=30000/3000 items, ~10× the 505 gold mass, live
  in the dropped set). Bias check: median gold_n 5 (complete) vs 4 (dropped) — no gross skew.
- **(d) 5 MUST-FIX (pre-SFT unless noted):** A repin to 505 (N, new trial_id_hash, manifest e9faac93…, update
  PROBE_PINS_SHA256, log the 316 drop); B gold_n sanity cap on the pinned set (repinned 505 max is 77 — clean);
  C anti-pump — SFT reports precision + ext/gold every checkpoint from step 0 (ext/gold>1.25 on dev = red flag,
  not progress); D frozen Qwen control re-run at the trained arm's exact config on the repinned 505; E enum-
  first (0.725, same over-emission signature) quarantined — must not leak into best_zero_train_cell or the SFT
  prompt regime without a new freeze.
- **(e) GPT-5.5 cross-family: NOT needed to bank** (probe-cap SHOULD #11; a frontier model is ineligible as
  best_zero_train_cell for the matched-config diff-in-diff; family-switch settled by internal evidence).

`best_zero_train_cell` = **0.539** (family-agnostic best 2×2 cell; re-anchor invariant to it).

## REPIN 2026-07-10 (orchestrator, claude-code) — N=821 → 505 download-verified (MUST-FIX A/B/E)

Executed the gate #3-ratified repin (handoff v3 §3a). Deterministic `scratchpad/repin_505.py` built the new
pins with the SAME module functions the verdict tree verifies with (`countledger_probe.trial_id_hash` /
`pins_file_hash`); cross-checked `countledger_verdict.derive_trial_id_hash` agrees. **The chmod-444
`countledger_frozen_meta.json` bars were NOT touched** (meta pin stays `8f5b28b3…`).

- **Source of truth:** `countledger_probe_results.json::download_coverage.download_complete_ids` (505),
  `manifest_hash = e9faac93…` (was `null` PLACEHOLDER — the MUST-FIX #4 violation this repin cures).
- **New pins:** `N=505`, `trial_id_hash = c5a4587c…`, `manifest_hash = e9faac93…`,
  `best_zero_train_cell = 0.539`, `artifact_sha256(internal) = 5670d167…`. Mirror `countledger_probe_trials.json`
  rewritten identically.
- **Verdict pin updated:** `PROBE_PINS_SHA256` (raw file-bytes) `a182180d…` → **`d05438f8…`** in
  `countledger_verdict.py`. `--check-pin` → `meta_pin_ok:true` (unchanged) + `probe_pins_pin_ok:true`;
  `countledger_verdict.py --selftest` PASS; `countledger_probe.py --selftest` PASS.
- **316 dropped** (310 download-none + 6 partial) — dropped ids recorded in `pins.repin_provenance.dropped_item_ids`.
- **MUST-FIX B (gold_n sanity):** repinned 505 gold_n median=5 mean=6.73 **max=77 (CLEAN)**; the pathological
  `gold_n=30000/3000` items are in the dropped 310-none set. Bias audit: dropped-none median gold_n=4 (mean 114
  inflated only by the two pathologies) — **no difficulty skew on the robust median (5 vs 4)**, so 0.539 is not
  an optimistic-denominator artifact (resolves the retro's open worry). Recorded in `repin_provenance`.
- **MUST-FIX E (enum-first quarantine):** enum-first 0.725 is NOT `best_zero_train_cell` (same over-emission
  signature); `best_zero_train_cell_note` in the pins states this explicitly. Must not leak into the SFT prompt
  regime without a new freeze.
- MUST-FIX C (anti-pump precision/ext-gold) + D (frozen Qwen control at matched config) are SFT-time guards —
  carried into the MM-D1-SFT plan, not this repin.

── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-PROBE            STATUS: DONE — gate #3 CLEARED: GREENLIGHT_LOW (Qwen; bar-i re-anchor 0.70; repin-to-505 pre-SFT; 5 MUST-FIX)
RAN: extended LEDGER-V harness → scripts/countledger_probe.py (+ countledger_probe_gpu.py); CPU --selftest PASS; --pin-trials --hf pinned N=821 EC-Bench count question_ids (trial_id_hash c45e3301…, manifest_hash null); no GPU, no training, no frozen-meta edit, no spine edit, no push.
RESULT: BUILD GREEN — harness ready for zero-train 2×2 + enum-first arm on pinned gold spans. RAW per-cell JSON schema wired; decision_rule preview computed from mock self-test only (best_cell=12f_internvl recall=1.000 on fixture). Awaiting MM-D1-FREEZE-v2 repin (verdict-tree pin) + GPU-SIGNOFF before compute.
FROZEN-META: research/countledger_frozen_meta.json — UNCHANGED (READ-ONLY chmod 444); bars touched: none. On-disk sha256 currently 8f5b28b… (FREEZE-v2 repin pending; verdict pin still 6bf2ff67…).
ARTIFACTS:
  - scripts/countledger_probe.py — CPU-first probe harness (--selftest / --pin-trials / --run); mockable cells; RAW metrics.
  - scripts/countledger_probe_gpu.py — GPU extractors (Qwen2.5-VL-7B + InternVL3.5-8B, 12/48-frame+audio, enum-first).
  - research/countledger_probe_pins.json — pinned trial set (seed=0, N=821, item_ids, trial_id_hash, manifest_hash placeholder, fetchability audit).
  - research/countledger_probe_trials.json — mirror of pins (Gate#2 reconciliation alias).
  - research/agent_logs/MM-D1-PROBE.md — this log.
CPU-TESTS: countledger_probe --selftest PASS (1 suite); countledger_verdict pin WARNING (FREEZE-v2 repin in flight).
GPU-RUN-CMD (after MM-D1-FREEZE-v2 repin committed + GPU-SIGNOFF GRANTED; fenhabbanis, ml env, IPv4 forced in-script, hold .haste_gpu.lock — do NOT preempt HASTE-v3):
  # Step 0 — CPU gate (must be green)
  cd /home/andbu/Documents/autoresearch/BASED/scripts
  /home/andbu/miniconda3/envs/ml/bin/python countledger_verdict.py --check-pin   # expect pin_ok:true AFTER repin
  /home/andbu/miniconda3/envs/ml/bin/python countledger_probe.py --selftest
  # Step 0.5 — confirm lock free, then claim
  test ! -s /home/andbu/Documents/autoresearch/.haste_gpu.lock && touch /home/andbu/Documents/autoresearch/.haste_gpu.lock
  # Step 1 — GPU SMOKE (2 pinned questions × all 5 cells)
  nohup /home/andbu/miniconda3/envs/ml/bin/python countledger_probe.py --run --smoke --hf \
    --pins ../research/countledger_probe_pins.json \
    --out ../research/countledger_probe_results_smoke.json \
    > ../research/countledger_probe_smoke.log 2>&1 &
  # Step 2 — FULL detached probe (~1 GPU-day; section-only downloads per LV-P01 discipline)
  nohup /home/andbu/miniconda3/envs/ml/bin/python countledger_probe.py --run --hf \
    --pins ../research/countledger_probe_pins.json \
    --out ../research/countledger_probe_results.json \
    > ../research/countledger_probe_full.log 2>&1 &
  # Poll: tail -f ../research/countledger_probe_full.log
  # Post-run: fill manifest_hash in countledger_probe_pins.json; feed best_zero_train_cell + family_switch_delta
  #           to `python countledger_verdict.py --decision-rule <best_cell> --family-switch-delta <delta>`
SPINE-DELTAS-PROPOSED:
  - O?: N=821 pinned count trials (expanded from LV-P01's N=47 subsample) — bar (ii) 0.45 q-level may be less noisy; confirm Fable accepts full available set vs ~47 subsample before SFT.
  - F?: metadata fetchability probe: 12/146 unique YouTube ids failed yt-dlp --skip-download (may need transient-503 retry at GPU like LV-P01).
BLOCKERS: GPU-SIGNOFF PENDING; MM-D1-FREEZE-v2 repin must land before decision-rule read-out (Gate#2 R1/R2). Do NOT run GPU until both clear.
HANDOFF → MM-D1-FREEZE-v2: reconcile pins filename (`countledger_probe_pins.json` + mirror `countledger_probe_trials.json`); wire verdict-tree `trial_id_hash` enforcement per Gate#2 R2/R3; repin frozen meta + verdict sha256; then release GPU.
HANDOFF → GPU runner (post-repin): run smoke → full probe cmds above; write `research/countledger_probe_results.json` with RAW per-cell metrics; fill `best_zero_train_cell` by formula into probe results artifact (NOT frozen meta null fields); Fable applies decision_rule.
NOVELTY-WATCH: none new this step (build only).
───────────────────────────────────────────────
