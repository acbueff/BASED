# LV-P01 — LEDGER-V cheap-kill GPU run (2026-07-07)

Agent: LV-P01. Lane: LEDGER-V (verified-executable-ledger METHOD on long video, EC-Bench). GPU-SIGNOFF granted
(scoped, ≤~1-2 GPU-day). Rig: fenhabbanis, RTX PRO 6000 Blackwell 96GB, `ml` env, IPv4 forced.

## What I did
1. **Step-0 CPU gate GREEN**: `ledger_v_verdict.py --check-pin` → pin_ok:true (267d151…); `test_ledger_v_cpu.py`
   → 20/20. GPU lock free (no compute apps) → CLAIMED.
2. **Substrate validated** (the P-P01 lesson): pulled EC-Bench annotations (HF vai-org/EC-Bench, split=`train`,
   1699 rows) IPv4. EC-Bench gold spans are **genuine `[H:MM:SS,H:MM:SS]` temporal intervals** (NOT prose
   traces). Gold-span-restricted **oracle round-trip reproduces gold at 1.000 on the FULL 1699-item benchmark**
   (both subsets). NOT substrate-blocked.
   - **Fixed a real LV1a span-parser bug**: `ecbench_data.parse_clips` returned `[]` for EC-Bench's dominant
     multi-clip form `[a,b], [c,d]` (1080/1699 = 64% of rows), silently breaking gold-span restriction. Fixed
     to extract each bracketed interval. Post-fix: 12/1699 rows with 0 spans; **count≠#clips = 48.4%** (exactly
     the LV0 ~48% audit → parser-trap reproduces). 20/20 CPU tests still green; pin intact.
3. **Wired `build_real_arms`** (`ledger_v_gpu.py`, delegated from `ledger_v.build_real_arms`): Qwen2.5-VL-7B
   per-segment event extractor + Qwen3-VL-8B thinking-mode eater (list-then-count). yt-dlp section-download
   (force-IPv4, ffmpeg + node-26 JS runtime, 3× retry on transient 503s) + pyav frame decode.
   - Bandwidth on this box is a hard **~50 KB/s** cap (nsig-solved with node 26; a real rate limit, not the
     JS-throttle) → SECTION-ONLY downloads: P1b fetches only gold windows; eater uses K=24 uniform 1-2s clips
     across the whole video (a faithful, feasible "uniform frame sampling").
   - **Count-cardinality P1b for counting**: `ledger_v._count_labels` → one shared canonical label (a real
     VLM's free-text per-instance descriptions cannot string-match per-instance gold labels), so counting P1b
     precision/recall = the over/under-count multiset (the intended FP-compounding instrument). Test-safe;
     20/20 green; NO bar/pin/meta touched.
4. **GPU smoke** (2 items) green end-to-end (both models load, download + decode + generate). Then the full
   ladder per task-type (Counting → Enumeration), `--arms oracle eater p1b` (P1b = the ~1-day falsifier, run
   before P1a per the frozen order).
5. **Download-completeness control** (unconfounding recall): transient googlevideo 503s left gold-span gaps
   that would fake under-recall. Added retries + recovered all transient gaps; ONE video (**AeEYQ62t8hA**)
   503'd persistently this session → **excluded** (download-unavailable, transient-availability exclusion,
   distinct from the LV0 link-rot skiplist). Re-ran both subsets on the **download-complete** subsets (pure
   cache-hits) → clean, unconfounded P1b.

## Result — VERDICT LEAF: KILL_P1b_WITHIN_SPAN (both subsets)
Download-complete subsets (seeded seed-0, per-question span-cost-capped 200 s):

| gate | bar | COUNTING (N=47) | ENUMERATION (N=39) |
|------|-----|-----------------|--------------------|
| LV_P01_ORACLE | oracle−comparator ≥ +0.15 | 1.000−0.1141 = **+0.886** PASS | 1.000−0.1949 = **+0.805** PASS |
| LV_P01_EATER | oracle−max(panel) ≥ +0.10 | eater 0.021; gap **+0.886** PASS (no fire) | eater 0.051; gap **+0.805** PASS |
| LV_P1b precision | ≥ 0.90 | **0.984** PASS | **0.443** FAIL |
| LV_P1b question_level | ≥ 0.45 (DECISIVE) | **0.298** FAIL | **0.000** FAIL |
| → terminal | | **KILL_P1b_WITHIN_SPAN** | **KILL_P1b_WITHIN_SPAN** |

(P1b recall: counting 0.488, enum 0.265; mean gold-instances/q 5.45 / 4.15. First-pass w/ 503 gaps:
counting q_level 0.250 / enum 0.000 — same leaf, deflated by the download confound.)

**Fable (model:fable) adjudicated: clean KILL_P1b_WITHIN_SPAN, PARK — NOT HUMAN_REVIEW.** Bars gate on
metrics not mechanisms; the counting leg alone is a decisive, apples-to-apples, download-complete
question_level fail on EC-Bench's own exact-integer count metric. LV1b stays BLOCKED.

## Four recorded points (Fable)
1. **Mechanism divergence**: the death is within-span **UNDER-RECALL** (counting recall 0.488, precision
   0.984), NOT the pre-registered false-positive compounding. observed question_level 0.298 < the precision-only
   independent prediction 0.919; errors_correlated=False → misses, not phantoms.
2. **Kill is SCOPED to the frozen Qwen2.5-VL-7B extractor arm.** A recall wall (unlike an FP wall) is in
   principle relievable by a stronger extractor — but that is a NEW probe with a new frozen meta, NOT grounds
   to un-kill this one.
3. **Enum leg = SUPPORTING, strictness-confounded**: per-event precision matches free-text VLM labels vs
   gold-item strings under normalization (strict); exact-set-match question_level is harsher than EC-Bench's
   own enum scoring (Qwen3-VL-8B 0.1949). The kill rests on **counting** (exact-integer = EC-Bench's metric).
4. **Run deviations**: (a) span-parser fix; (b) AeEYQ62t8hA exclusion (persistent 503) → download-complete
   P1b; (c) seeded subsample N=47/39 + 200 s span cap + K=24-clip bandwidth-forced eater (eater passed by
   margin, unaffected).

── HANDOFF FOOTER ─────────────────────────────
STEP: LV-P01          STATUS: DONE (KILLED)
VERDICT-LEAF: KILL_P1b_WITHIN_SPAN (both Counting and Enumeration). Lane PARKED. LV1b NOT unblocked.
NUMBERS vs each bar (download-complete subsets):
  LV_P01_ORACLE: oracle 1.000 (both) → headroom +0.886 (count) / +0.805 (enum) ≥ +0.15  → PASS
  LV_P01_EATER : eater 0.021 (count) / 0.051 (enum); using max(eater, published) the gap ≥ ~+0.80 ≥ +0.10 → PASS (no fire)
  LV_P1b       : COUNT precision 0.984 (≥0.90 PASS) but question_level 0.298 (<0.45 FAIL, DECISIVE) → KILL
                 ENUM  precision 0.443 (<0.90 FAIL) AND question_level 0.000 (<0.45 FAIL) → KILL (supporting)
  LV_P1a / LV_RUN: not reached (first-fail terminal at LV_P1b).
FABLE: clean KILL_P1b_WITHIN_SPAN, PARK (not HUMAN_REVIEW); death = under-recall (not FP-compounding);
  kill scoped to the Qwen2.5-VL-7B extractor; enum leg supporting/confounded; counting carries the clean kill.
ARTIFACTS:
  - scripts/results_count_clean.json, scripts/results_enum_clean.json — download-complete P1b (PRIMARY).
  - scripts/results_ledger_v_count_firstpass.json, ..._enum_firstpass.json — first-pass (w/ 503 gaps).
  - scripts/ledger_v_gpu.py — GPU wiring (section download + retry + pyav + Qwen VLM arms).
  - scripts/ecbench_data.py — parse_clips multi-clip fix. scripts/ledger_v.py — _count_labels + build_real_arms.
  - research/design_notes/ledger_v_result_2026-07-07.md — result note.
FROZEN-META: research/ledger_v_frozen_meta.json UNCHANGED (chmod 444; sha256 pin 267d151… still MATCHES).
  NO bar / verdict-pin edits.
GPU: lock claimed at start, RELEASED (emptied) at end. EC-Bench videos cached under the scratchpad vids/.
SPINE-DELTAS-PROPOSED (NOT ingested — human/Fable DEC):
  - F?: LEDGER-V KILLED at LV_P1b (within-span recognition). Aggregation is NOT the wall (gold-span oracle =
        1.000 on all 1699 items; eater cannot fire, ~0.88 headroom). The two-legged 7-8B extraction fails:
        COUNT precision 0.984 but question_level 0.298 (<0.45) driven by within-span UNDER-RECALL (0.488) —
        NOT the pre-registered false-positive compounding. ENUM fails precision+q_level (supporting; metric-
        strict). The verified-executable-ledger perception engine is the wall, now shown in VIDEO (extends the
        SCC/PIXLEDGER lineage: the record-extractor, not the Python aggregation, is where these lanes die).
  - O?: is the P1b under-recall wall relievable by a STRONGER per-segment extractor (larger/native-video VLM,
        or ASR-augmentation for the audio-event counts)? That is a NEW probe + new frozen meta, not an un-kill.
  - DEC?: PARK LEDGER-V (KILL_P1b). Three live BASED lanes now: PIXLEDGER SUBSTRATE-BLOCKED (human substrate
        pick pending), C1-TTT, and the "Panel Is the Ceiling" audit-paper proposal. LEDGER-V joins LEDGER/
        QRHEAD-A as method-killed/parked.
DEVIATIONS (all disclosed, none touch bars/meta/pin): span-parser bug fix; _count_labels canonical-label
  change (test-safe); AeEYQ62t8hA persistent-503 exclusion; bandwidth-forced section-only downloads + K=24
  eater; seeded subsample (N=47 count / 39 enum) with 200 s per-question span cap (full oracle ran on 1699).
BLOCKERS: none (lane KILLED cleanly). Substrate was FIT (oracle round-trip 1.000) — this is a genuine method
  KILL, not a P-P01-style substrate block.
───────────────────────────────────────────────
