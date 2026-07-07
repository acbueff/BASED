# LEDGER-V LV-P01 result — KILLED at LV_P1b (within-span recognition), 2026-07-07

**Agent:** LV-P01 · **Rig:** fenhabbanis · **GPU:** RTX PRO 6000 Blackwell 96 GB (lock claimed + released).
**Models wired (real):** Qwen2.5-VL-7B-Instruct (per-segment event extractor) + Qwen3-VL-8B-Instruct
(A5 thinking-mode eater, list-then-count decomposition). Real EC-Bench videos self-downloaded from YouTube.

## Verdict leaf (first-kill-stops, ordered tree)

**KILLED — `KILL_P1b_WITHIN_SPAN`.** Both task-types clear LV_P01_ORACLE and LV_P01_EATER decisively and
then **fail LV_P1b**: the method's own 7-8B VLM, restricted to the gold [start,end] evidence windows, cannot
recover instances well enough for exact-match counting/enumeration. LV1b is **NOT unblocked**.

**Fable adjudication (synchronous, model:fable): clean KILL_P1b_WITHIN_SPAN, PARK — NOT HUMAN_REVIEW.** The
frozen bars gate on *metrics, not mechanisms*; the counting leg alone is a decisive, apples-to-apples,
download-complete fail (question_level 0.298 vs 0.45, far outside the ±0.03 HUMAN band, on EC-Bench's own
exact-integer count metric), so neither the mechanism divergence nor the enum metric-strictness caveat can
flip a first-fail-terminal ladder. Four items recorded (below): (1) mechanism divergence — under-recall, not
FP-compounding; (2) **the kill is SCOPED to the frozen Qwen2.5-VL-7B extractor arm** — a recall wall (unlike an
FP wall) is in principle relievable by a stronger extractor, but that would be a NEW probe with a new frozen
meta, NOT grounds to un-kill this one; (3) the enum leg is SUPPORTING and strictness-confounded (kill rests on
counting); (4) the three run deviations (span-parser fix, AeEYQ62t8hA exclusion, seeded subsample + K=24 eater).

## Numbers vs each frozen bar (download-complete subset; AeEYQ62t8hA excluded, see §Substrate)

| gate | bar | Counting (N=47) | Enumeration (N=39) | leaf |
|------|-----|-----------------|--------------------|------|
| LV_P01_ORACLE | oracle − comparator ≥ +0.15 | 1.000 − 0.1141 = **+0.886** ✅ | 1.000 − 0.1949 = **+0.805** ✅ | PASS |
| LV_P01_EATER | oracle − max(panel) ≥ +0.10 | 1.000 − max(0.10-ish eater, 0.1141) = **+0.886** ✅ | +0.805 ✅ | PASS (eater does NOT fire) |
| LV_P1b precision | ≥ 0.90 | **0.984 ✅** | **0.443 ❌** | see below |
| LV_P1b question_level | ≥ 0.45 (DECISIVE) | **0.298** < 0.45 ❌ | **0.000** < 0.45 ❌ | **FAIL → KILL** |
| LV_P1a recall | ≥ 0.90 | not reached (P1b terminal) | not reached | — |

(P1b within-span recall: counting **0.488**, enum **0.265**; mean gold instances/question
counting **5.45**, enum **4.15**.)

## The decisive finding: the wall is within-span RECALL, not the pre-registered false-positive compounding

The frozen meta pre-registered the modal death as **counting-side false-positive compounding** (phantom
within-span instances at ~0.95 precision over 60+ segments). **That is not what killed it.** On counting the
7B extractor's precision is **excellent (0.984 ✅)** — it does not hallucinate instances. It **misses**
them: within-span recall is only **0.488**, so exact-match counts fall short and question-level exact
lands at **0.298** (≪ 0.45). `errors_correlated=False` and the observed question-level sits *below* the
precision-only independent prediction, confirming the failure is driven by misses (a recall term the
precision model ignores), not phantoms. The verified-executable-ledger machinery (records → Python
count/enumerate) is exact **given** correct records — the oracle round-trip reproduces gold at 1.000 — but the
7-8B perception engine cannot *produce* correct records even when handed the exact gold evidence window.

Enumeration fails the same LV_P1b gate on **both** legs (precision **0.443 ❌** < 0.90 and question-level
**0.000**), but with two metric caveats (below): its precision is depressed by free-text-label vs
gold-item string mismatch, and exact-set-match is stricter than EC-Bench's own enumeration scoring. The
**counting** leg is the clean, apples-to-apples kill (exact-integer match = EC-Bench's own count metric).

## Substrate validation (the P-P01 lesson, applied)

Unlike PIXLEDGER/LongDocURL, EC-Bench's gold spans are **genuine `[H:MM:SS,H:MM:SS]` temporal intervals**, not
prose reasoning traces. The gold-span-restricted **oracle round-trip reproduces gold at 1.000 on the FULL
1699-item benchmark** (both subsets) — the substrate cleanly instantiates the frozen probe. NOT
substrate-blocked. Two harness/substrate items handled:
1. **Span-parser bug fixed** (`ecbench_data.parse_clips`): the LV1a parser returned `[]` for EC-Bench's
   dominant multi-clip form `[a,b], [c,d]` (1080/1699 rows, 64%), which silently broke gold-span restriction.
   Fixed to extract each bracketed interval. Post-fix: only 12/1699 rows have 0 spans; **count≠#clips =
   48.4%**, exactly matching the LV0 audit's ~48% (parser-trap reproduces). 20/20 CPU tests still green, pin
   intact.
2. **Transient CDN 503s.** yt-dlp section downloads hit intermittent googlevideo 503s. Added a 3× retry; all
   transient gaps recovered EXCEPT one video (**AeEYQ62t8hA**, 25 spans) that 503'd persistently this session.
   Those questions were **excluded** (download-unavailable this session — a transient-availability exclusion,
   distinct from the LV0 link-rot skiplist) so the P1b number is **download-complete and unconfounded**. The
   KILL is robust: even giving the method its fairest fully-downloaded subset, question-level stays ≪ 0.45.

## Methodology notes / honest caveats

- **Bandwidth-forced design.** Sustained YouTube throughput on this box is ~50 KB/s (nsig-solved with node 26;
  it is a real rate cap, not the JS-throttle). So downloads are SECTION-ONLY: P1b fetches only the gold
  windows; the A5 eater uses K=24 uniform 1-2s clips across the whole video (a faithful, feasible "uniform
  frame sampling"). The eater is therefore weaker than a full-frame eval (it scored ~0.02-0.10 < the published
  Qwen3-VL-8B 0.1141/0.1949); this is immaterial — the eater check uses `max(eater, published comparator)` and
  the oracle gap is ~0.88, so the eater cannot fire regardless.
- **Counting precision/recall = count-cardinality multiset** (all instances share one canonical label): a
  real VLM's free-text per-instance descriptions cannot string-match per-instance gold labels, so counting P1b
  is scored as over/under-count — exactly the intended compounding instrument. (`_count_labels` changed to a
  single repeated canonical label; test-safe, 20/20 green, no bar/pin touched.)
- **Enumeration precision + exact-set-match are strict** (normalized free-text label match). This under-credits
  semantically-correct-but-differently-worded labels and is harsher than EC-Bench's own enumeration scoring —
  so the enum leg is directional, and the **counting leg carries the clean kill**.
- Sample: seeded (seed 0), skiplist-honored, per-question span-cost-capped at 200 s; 7 video types (counting)
  / 5 (enum); gold-instance median 4 (counting) / 3 (enum). Full oracle round-trip run on all 1699 items.

## Bottom line (for the spine — SPINE-DELTAS-PROPOSED in the log, NOT ingested)

The LEDGER-V cheap-kill fires exactly where LV0/Fable priced the binding risk (P≈0.16, extraction wall): the
verified-ledger *aggregation* is not the wall (oracle = 1.000), and no panel arm closes the oracle gap (eater
does not fire) — but the **two-legged 7-8B extraction fails at leg P1b (within-span recognition)**, and the
mechanism is **under-recall**, not the pre-registered false-positive compounding. A verified, coverage-
guaranteed executable event ledger over long video does not clear the extraction-fidelity gate at working
scale on EC-Bench. **PARK the lane** (consistent with the SCC/PIXLEDGER lineage: the perception engine is the
wall, now demonstrated in video).

## Artifacts
- `scripts/results_count_clean.json`, `scripts/results_enum_clean.json` — download-complete P1b (primary).
- `scripts/results_ledger_v_count_firstpass.json`, `..._enum_firstpass.json` — first-pass (with the 503 gaps).
- `scripts/ledger_v_gpu.py` — GPU wiring (yt-dlp section download + retry + pyav decode + Qwen VLM arms).
- Harness edits: `ecbench_data.parse_clips` (multi-clip fix), `ledger_v._count_labels` + `build_real_arms`.
- No frozen-meta / bar / verdict-pin edits. GPU lock released.
