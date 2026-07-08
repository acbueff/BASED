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

── HANDOFF FOOTER ─────────────────────────────
STEP: MM-D1-PROBE            STATUS: PARTIAL (built; awaiting repin+GPU release)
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
