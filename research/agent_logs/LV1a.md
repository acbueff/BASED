# LV1a — LEDGER-V minimal cheap-kill harness (CPU-first build, 2026-07-07)

Agent: LV1a. No GPU, no training. Lane: LEDGER-V (verified-executable-ledger METHOD on long video, EC-Bench).
Precondition confirmed: LV0 footer PAPER-FEASIBLE=YES (conditional on the P1b gate); frozen meta status
FROZEN (chmod 444, sha256 267d151224a2…). No bar moved.

## What I built (ONLY what LV-P01 needs — NOT the LV1b panel)

1. **`scripts/ecbench_data.py`** — HF `vai-org/EC-Bench` loader (`load_ecbench` local .json/.jsonl +
   `load_ecbench_hf` lazy datasets) + the `[H:MM:SS,H:MM:SS]`→seconds span parser (`parse_span`/`parse_clips`,
   handles wrapped/list/pair forms) + the enum/count subset scoping (out-of-scope task_types dropped +
   COUNTED) + the FROZEN **sparse-event ≤2/video stratum flag** (`is_sparse`) + the **link-rot skiplist**
   (the 4 dead ids `Aiem1w_TvaA, CgvJqGxzRfE, NfkaggRL52Y, S8vPx-u9p_A`; rows KEPT but `video_available=False`
   so LV-P01 accounts for them) + a `ytdlp_command` builder that returns `None` for skiplisted ids + the
   per-row `bracket_count_wrong` flag (count≠#clips evidence).
2. **`scripts/ledger_v.py`** — question-conditioned open **event-record schema** + deterministic
   `aggregate_count`/`aggregate_enumerate` (the crux) + **gold-span-restricted oracle round-trip**
   (`oracle_records`/`oracle_answer`, per-INSTANCE not bracket-count) + the **parser-trap** `bracket_count`
   control + **read-once EXHAUSTIVE coverage** (`read_once_segments`/`coverage_complete`/`span_covered`, the
   anti-omission mechanism) + judge-free extraction metrics (`event_precision_recall` multiset,
   `question_correct` exact-match, `summarize_extraction` P1b/P1a legs + the **counting-side
   false-positive-compounding instrument**) + the arms (`run_oracle` pure-CPU; `run_eater` = the A5
   thinking-VLM mock; `run_extract` gold-span-restricted **P1b** vs read-once **P1a**) + `build_real_arms`
   GPU stub (raises `NotImplementedError` — the LV-P01 wiring point; targets Qwen2.5-VL-7B extractor +
   Qwen3-VL-8B thinking eater).
3. **A5 thinking-VLM EATER arm** — `ledger_v.run_eater` behind an injected `vlm_thinking(row)` mock (FROZEN
   `eater_config`: thinking mode + list-then-count decomposition); no real VLM called.
4. **`scripts/ledger_v_verdict.py`** — MECE + **ORDERED** kill tree, first-fail terminal, ORDER =
   `LV_P01_ORACLE → LV_P01_EATER → LV_P1b(gold-span-restricted, RUN FIRST) → LV_P1a(coverage) → LV_RUN`,
   **sha256-pinned** to the frozen meta (`267d151224a2…`; a mutated bar fails the self-test CLOSED). Bars
   mirrored exactly: oracle headroom +0.15, eater 10pt, P1b precision 0.90 + question_level 0.45 (decisive),
   P1a recall 0.90, LV_RUN +0.05 & McNemar p<0.05. LV-P01 terminates at `SURVIVED_TO_LV1b`.
5. **`scripts/eval_ledger_v_kills.py`** — the LV-P01 run entry point (mirrors `eval_pixledger_kills.py`):
   injected arms (CPU-mockable), `--selftest`, `--run/--smoke`, `--task-type` (per-subset comparator),
   `--sparse-only`, IPv4 forcing, GPU wiring via `build_real_arms`.
6. **`scripts/test_ledger_v_cpu.py`** — 20 CPU tests (span parser, gold parse, strata/skiplist, aggregators,
   oracle round-trip + parser-trap, read-once coverage, P1b/P1a metrics + compounding instrument, verdict
   self-test + pin, harness self-test).

## Result vs the frozen bars
CPU self-tests: **20/20 PASS** (`test_ledger_v_cpu.py`); verdict self-test PASS (all terminal branches +
ordering); frozen-meta sha256 pin **MATCHES** (`--check-pin` pin_ok:true). NO bar moved. The crux round-trip
is green (perfect gold-span records → Python → exact gold, for both a count-2-in-one-span item and a 3-item
enumeration). The parser-trap fires as pre-registered (1 clip, count 2 → bracket-count WRONG). Verdict-tree
leaf on the CPU synthetic SURVIVED_TO_LV1b (walled eater + perfect legs) and KILLs at LV_P01_EATER (strong
eater) — wiring proven end-to-end. No GPU run (STOPPED at the gate).

── HANDOFF FOOTER ─────────────────────────────
STEP: LV1a            STATUS: DONE
RAN: CPU-first build of the LEDGER-V minimal cheap-kill harness (EC-Bench loader + event ledger core +
  gold-span-restricted oracle round-trip + read-once coverage + A5 eater mock + MECE ordered verdict tree),
  all model calls mocked. No GPU.
RESULT: 20/20 CPU tests PASS; verdict self-test PASS; sha256 pin MATCHES (bars intact). Oracle round-trip
  green (the crux); parser-trap fires (bracket-count≠gold). Verdict leaf on synthetic = SURVIVED_TO_LV1b
  (and KILL at LV_P01_EATER under a strong eater). NO bar moved. STOPPED at the GPU gate.
FROZEN-META: research/ledger_v_frozen_meta.json — status FROZEN (chmod 444); bars touched: NONE
  (mirrored + sha256-pinned in ledger_v_verdict.py = 267d151224a2…).
ARTIFACTS:
  - scripts/ecbench_data.py — EC-Bench loader + span parser + link-rot skiplist + enum/count subset +
    sparse-event≤2 stratum flag + yt-dlp command builder.
  - scripts/ledger_v.py — event-record schema + count/enumerate aggregators + gold-span-restricted oracle
    round-trip + parser-trap control + read-once exhaustive coverage + P1b/P1a extraction metrics +
    compounding instrument + arms (oracle/eater-mock/extract) + build_real_arms GPU stub.
  - scripts/ledger_v_verdict.py — MECE ordered kill tree (oracle→eater→P1b→P1a→LV_RUN), sha256-pinned.
  - scripts/eval_ledger_v_kills.py — LV-P01 run entry point (mockable arms, --selftest/--run/--smoke,
    per-subset comparator, GPU wiring point).
  - scripts/test_ledger_v_cpu.py — 20 CPU self-tests (all green).
  - research/agent_logs/LV1a.md — this log.
CPU-TESTS: 20/20 PASS (test_ledger_v_cpu.py) + verdict self-test PASS + pin MATCHES.
GPU-RUN-CMD (LV-P01; ml env, force IPv4, check .haste_gpu.lock first; run --smoke BEFORE the full run):
  # Step 0 — CPU, no GPU: verify the pin + regressions (must be green before any GPU)
  cd /home/andbu/Documents/autoresearch/BASED/scripts
  python ledger_v_verdict.py --check-pin        # expect pin_ok:true
  python test_ledger_v_cpu.py                   # expect 20/20 PASS
  # Step 0.5 — wire build_real_arms() in ledger_v.py (Qwen2.5-VL-7B segment_extractor over decoded
  #            window frames; Qwen3-VL-8B thinking vlm_thinking with list-then-count decomposition).
  # Step 0.6 — fetch videos (honors the 4-id skiplist): iterate ED.ytdlp_command(vid,url,VID_DIR).
  # Step 1 — GPU SMOKE (2 items/arm, proves the model path end-to-end):
  conda run -n ml python eval_ledger_v_kills.py --run --smoke --ecbench <ECBENCH.json> \
      --task-type Counting --published-comparator 0.1141 --out results_ledger_v_smoke.json
  # Step 2 — Fable ~1-day FALSIFIER, run P1b FIRST (KILL before building anything heavier):
  conda run -n ml python eval_ledger_v_kills.py --run --ecbench <ECBENCH.json> \
      --task-type Counting --published-comparator 0.1141 --arms oracle eater p1b \
      --out results_ledger_v_lvp01_count_p1b.json
  #   (repeat --task-type Enumeration --published-comparator 0.1949 for the enum subset)
  # Step 3 — if P1b clears (precision>=0.90 AND question_level>=0.45), add P1a coverage:
  conda run -n ml python eval_ledger_v_kills.py --run --ecbench <ECBENCH.json> \
      --task-type Counting --published-comparator 0.1141 --arms oracle eater p1b p1a \
      --out results_ledger_v_lvp01_count.json
  # then: python ledger_v_verdict.py --results results_ledger_v_lvp01_count.json  → terminal leaf
SPINE-DELTAS-PROPOSED:
  - F?: LEDGER-V minimal harness built CPU-first (20/20 tests); the crux (gold-span records→Python→exact
        count/enum) reproduces gold, so the aggregation leg is not the wall — the residual is the two-legged
        extraction (P1b within-span recognition + P1a read-once coverage), as pre-registered.
  - O?: does read-once EXHAUSTIVE coverage beat query-driven SEARCH (A8/HPP) on the sparse-event stratum
        (≤2/video)? — the harness flags this stratum for the separate LV-RUN margin report.
  - DEC?: LV-P01 runs P1b (gold-span-restricted) FIRST as the ~1-day falsifier; the modal death is
          counting-side false-positive compounding (precision over 60+ segments), instrumented in
          summarize_extraction.
BLOCKERS: none. (Build is turnkey; the only open work is GPU-side: wire build_real_arms + fetch videos +
  human GPU-SIGNOFF + check .haste_gpu.lock. No bar looked wrong; frozen meta untouched.)
HANDOFF → LV-P01: read this footer + ledger_v_frozen_meta.json (FROZEN). FIRST run Step 0 (--check-pin must be
  pin_ok:true, tests 20/20), THEN wire build_real_arms, fetch videos (skiplist honored), get GPU-SIGNOFF +
  free .haste_gpu.lock, then Step 1 smoke → Step 2 P1b falsifier (count 0.1141 / enum 0.1949) → Step 3 P1a.
  Verdict via `ledger_v_verdict.py --results`. STOP + report the terminal leaf; LV1b builds the A1-A8 panel
  ONLY if LV-P01 = SURVIVED_TO_LV1b.
NOVELTY-WATCH: HPP (2606.21734) remains the closest METHOD scoop (window ~2-4mo, closing) — it is arm A8 in
  the LV1b panel; no new scoop found during this CPU build (no web access used). CoMET-Bench (2606.15320)
  still UNRELEASED.
───────────────────────────────────────────────
