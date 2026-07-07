# P1a — MINIMAL PIXLEDGER kill harness (CPU-first) — log

**Agent:** P1a · **Date:** 2026-07-07 · **GPU:** none (CPU build + self-tests; STOP at the GPU gate)
**Precondition:** P0d PAPER-FEASIBLE: YES (read `agent_logs/P0d.md` footer) · frozen meta sha256 verified
`9962656b411b516d56df7e8bdef0814f1cc8de33eaf8a5e0ad31ceab715a2f6d` (chmod 444).

## What I built (ONLY what P-P01 needs — NOT the 6-arm panel, NOT the parser arm)

Mirrors the SCC precedent (`scc_data`→`scc_core`→`eval_scc_ladder`→`scc_verdict`→`test_scc_cpu`) and REUSES
`scc_core` (`_prf`/set arithmetic + the record→Python-aggregation crux discipline) and `loong_common.norm_title`.

1. **Doc loader** — `scripts/pixledger_data.py`
   - `load_longdocurl(path)` (PRIMARY oracle benchmark). Schemas **audited from source 2026-07-07** (HF
     dataset viewers, not memory): LongDocURL fields `question/answer/question_type/task_tag/subTask/
     evidence_pages/evidence_sources/answer_format/detailed_evidences(<box>(x1,y1,x2,y2)</box>)/start_end_idx/
     images/total_pages/pdf_path`. Parses gold **region-bbox** records from `detailed_evidences`; derives an
     aggregation `op`; marks `is_in_scope` = multi-page ∧ table/text-only ∧ derivable numeric op ∧ ≥1 gold
     record. **Every exclusion is COUNTED** (chart/figure, single-page, op-undecidable, no-gold-record) — no
     silent caps.
   - `load_mmlongbench(path)` (HEADLINE generalization). Fields `doc_id/question/answer/evidence_pages/
     evidence_sources/answer_format`. **Confirmed NO within-page bbox** → every row `needs_manual_label=True`
     (its P0 oracle needs the pre-registered manual gold-value labeling step; it is NOT the region oracle).
   - `choose_primary(...)` — the FROZEN **N≥120-or-pool** power rule (Fable BLOCKER-C), branch taken
     automatically from the in-scope N measured on load; `benchmark_fixed_effect` flagged when pooled.
   - `detect_bbox_frame(...)` — the **bbox coordinate-frame / render-DPI check** (Fable Q2):
     normalized_unit / normalized_1000 / pixel / degenerate / empty, with a per-frame scoring note; P-P01
     must confirm the frame matches the render pipeline BEFORE scoring pixel-span citations.
   - `verify_schema(...)` — on-load schema assertion (LongDocURL MUST carry `<box>` in detailed_evidences;
     MMLongBench-Doc MUST NOT) so a renamed/missing field fails closed, never silently degrades the oracle.
   - **Charts/figures EXCLUDED** on load (`is_table_text_only`): any chart/figure evidence source → out of the
     pre-registered headline scope.

2. **Dual-channel (OCR×VLM) verifier** — gate in `scripts/pixledger_core.py`, runner in the harness.
   `dual_channel_accept(ocr, vlm, region_text)` ACCEPTS a typed record ONLY IF the two **independent**
   channels **agree** on the value AND the OCR literal span is **grounded** in the region (the machine-verified
   pixel-span citation reduced to text). `summarize_p1(...)` instruments the four FROZEN P1 legs
   (precision / recall / yield / question-level) **plus** the pre-registered **error-correlation** instrument
   (observed question-level vs the independent-error prediction `p_rec**k`, mean k, `errors_correlated` flag) —
   the honest test of whether within-question errors cluster enough for 0.95×0.90 per-record to co-hold with a
   ≥0.80 question-level gate. Abstention/missing record ⇒ question WRONG (Fable BLOCKER-A discipline).

3. **Python cross-page aggregation** — `pixledger_core.aggregate_numeric` (SUM/DIFF/MAX/MIN/MEAN/COUNT/
   COMPARE_MAX/COMPARE_MIN/LOOKUP) over the typed value column (cross-page is implicit); `oracle_answer(row)`
   = gold-region records → Python → answer (the P0 crux; an **UPPER BOUND**, annotation-optimistic).
   `numeric_match` (relative+absolute tolerance, normalized-string fallback for label answers).

4. **Thinking-VLM-on-full EATER arm (P0b)** — `eval_pixledger_kills.run_eater(rows, vlm_full)`; the model call
   is **injected** (mock in tests; real VLM wired by P-P01 in `build_real_arms`). Frozen config, no
   under-prompting.

5. **Minimal verdict tree** — `scripts/pixledger_min_verdict.py`, MECE + ORDERED (P0 → P0b → P1, first-fail
   terminal), code-bound to the FROZEN bars and **sha256-PINNED** to the meta (ORCHESTRATION global rule d):
   a bar mutation flips the pin and fails the self-test. Reports the floor-arithmetic coupling
   (delivered = yield×question_level; P3 reachable only if the run-panel ≤ delivered − 0.10). `--check-pin`
   CLI. (The FULL P2/P3 tree stays `scripts/pixledger_verdict.py`, built by P1b.)

6. **Harness** — `scripts/eval_pixledger_kills.py`: arms `oracle` (pure CPU) / `eater` / `verify`; `--selftest`
   (CPU, no model, no data); `--run [--smoke]` (GPU, lazy model load, IPv4). Panel-fairness knobs `READER_ID`/
   `OCR_ID` are single env-driven values the whole program shares (frozen rule).

## CPU tests (all green, no GPU, no downloaded data — models mocked, loaders on in-memory fixtures)
- `python test_pixledger_cpu.py` → **23 tests PASS** (numeric parse/match, 9 aggregators incl. key-filter,
  oracle round-trip crux, dual-channel gate, P1 legs + error-correlation, charts-excluded, N-branch, bbox
  frame ×5, schema check, MMLongBench manual-label flag, verdict self-test, **sha256 pin MATCHES**).
- `python pixledger_min_verdict.py --selftest` → PASS (every terminal branch + floor arithmetic + P0→P0b→P1
  ordering + pin).
- `python eval_pixledger_kills.py --selftest` → PASS (oracle=1.00; perfect-verify legs 1.00/1.00/1.00/1.00;
  channel-disagreement→reject→question-wrong; false-accept→precision<1; end-to-end→verdict KILL/SURVIVED).
- Regression: `python test_scc_cpu.py` → 14 + verdict PASS (my `scc_core` import added no regression).

## The CPU-first boundary handed to P-P01
`build_real_arms()` raises `NotImplementedError` on purpose: P1a builds the harness + ALL scoring + the
verdict; **P-P01 (the GPU agent) wires the concrete VLM/OCR calls** into the three injection points
(`vlm_full`, `ocr_channel`, `vlm_channel`) against the loaded model, then runs. Same pattern as S1a's mocked
EATER. Data (LongDocURL QA json with `detailed_evidences` + page images) is **not on this box** — P-P01 fetches
it (HF `dengchao/LongDocURL` / github `dengc2023/LongDocURL`) and sets `$PIXLEDGER_LONGDOCURL`.

── HANDOFF FOOTER ─────────────────────────────
STEP: P1a            STATUS: DONE
RAN: built the MINIMAL PIXLEDGER kill harness (CPU) — LongDocURL region-bbox + MMLongBench-Doc cross-page
  loaders (schemas source-audited 2026-07-07) + N≥120-or-pool branch + bbox-frame/DPI check + on-load schema
  assert; the dual-channel (OCR×VLM) record GATE + P1 legs + error-correlation instrument; the Python
  cross-page numeric aggregation + gold-region oracle; the thinking-VLM-on-full EATER arm (mockable); the
  minimal P0/P0b/P1 verdict tree (sha256-pinned). CPU self-tests green.
RESULT: N/A (no GPU numbers yet — this is the harness). Verdict tree exercised on synthetic runs: strong-eater
  → KILL_EATER (P0b); walled-eater + perfect-verify → SURVIVED. sha256 pin MATCHES the frozen meta.
FROZEN-META: research/pixledger_frozen_meta.json — status FROZEN (chmod 444, sha256 verified); bars touched: NONE.
ARTIFACTS:
  - scripts/pixledger_core.py — numeric ops + numeric_match, gold-region oracle, dual-channel gate, P1 metrics
    + error-correlation (the scc_core analogue; REUSES scc_core._prf + loong_common.norm_title).
  - scripts/pixledger_data.py — LongDocURL + MMLongBench-Doc loaders, charts-excluded scoping, N-branch,
    bbox coordinate-frame/DPI check, on-load schema verification.
  - scripts/eval_pixledger_kills.py — the P-P01 harness (oracle/eater/verify arms; mockable channels; --selftest).
  - scripts/pixledger_min_verdict.py — MECE ordered P0/P0b/P1 verdict tree, sha256-pinned, self-tested.
  - scripts/test_pixledger_cpu.py — 23 CPU self-tests (no GPU/model/data).
  - research/agent_logs/P1a.md — this log.
CPU-TESTS: 23 pass / 0 fail (+ 3 module self-tests pass; scc regression 14 pass).
GPU-RUN-CMD (P-P01 — after wiring build_real_arms; hold .haste_gpu.lock, check HASTE-v3 not holding it, ml env):
  # 0) fetch data (P-P01): download LongDocURL QA json (with detailed_evidences) + page images; export path.
  export PIXLEDGER_LONGDOCURL=/path/to/LongDocURL.json
  export PIXLEDGER_READER=Qwen/Qwen2.5-VL-7B-Instruct   # a documented NON-annotator VLM (contamination rule)
  export PIXLEDGER_OCR=PaddleOCR                         # SAME OCR engine every panel arm will share (fairness)
  cd /home/andbu/Documents/autoresearch/BASED/scripts
  python pixledger_min_verdict.py --check-pin            # MUST print pin_ok:true before any run
  # 1) SMOKE (2 items/arm) — confirms the wired VLM/OCR path + bbox frame end-to-end:
  python eval_pixledger_kills.py --run --smoke --longdocurl "$PIXLEDGER_LONGDOCURL" \
      --out results_pixledger_pp01_smoke.json
  # 2) FULL kill ladder (first-kill-stops via the verdict tree). Supply the P0 published comparator =
  #    max published working-scale (<=8-9B) end-task acc on the closest LongDocURL split (P0d P0_published_
  #    comparator_FROZEN; the 55.3/68% recall anchors bound RETRIEVAL, not the end-task comparator):
  python eval_pixledger_kills.py --run --longdocurl "$PIXLEDGER_LONGDOCURL" \
      --published-comparator <MAX_PUBLISHED_WORKINGSCALE_ACC> --out results_pixledger_pp01.json
  # 3) verdict is embedded in the results JSON (terminal leaf = KILL_* or SURVIVED). Consult Fable on the leaf.
SPINE-DELTAS-PROPOSED:
  - F?: PIXLEDGER kill harness built CPU-first — the P0 gold-region oracle round-trips (crux plumbing green on
        synthetic data); the dual-channel gate + P1 error-correlation instrument operationalize the frozen
        SCC-gate; NO bar moved (sha256 pin intact).
  - O?: On real LongDocURL, does the in-scope multi-page table-numeric N clear 120 (subset primary) or fall to
        the pool branch? — measured at P-P01 load, not decidable on this data-less box.
  - O?: (carried from P0d) does dual-channel verification lift 7-8B to ≥0.95 precision / ≥0.80 question-level,
        or recur the SCC 0.78 wall under execution-amplification? — the binding P1 kill, run at P-P01.
BLOCKERS: NONE for the CPU build. GPU gate: P-P01 must (a) wire build_real_arms, (b) fetch LongDocURL, (c) pin
  the P0 published comparator, (d) hold the machine-global .haste_gpu.lock (HASTE-v3 may contend), (e) confirm
  the bbox frame matches the render DPI before trusting citation scores. GPU is human-gated (GPU-SIGNOFF).
HANDOFF → P-P01: read this footer + pixledger_frozen_meta.json (FROZEN). First actions: `--check-pin` must be
  true; wire the 3 injection points in build_real_arms; run the SMOKE cmd; then the FULL ladder with the pinned
  comparator. First-kill-stops. STOP at P1's leaf; if SURVIVED → unblock P1b.
NOVELTY-WATCH: (carried, MONITOR — this lane's window decays fastest) DocScope 2605.08888 + MAGE-RAG 2606.15906
  surfaced in the June-2026 sweep; a single "dual-channel verification + executable aggregation on long docs vs
  a composed panel" paper collapses the ~2-3mo exclusive window. No NEW scoop found this step (no web sweep run).
───────────────────────────────────────────────
