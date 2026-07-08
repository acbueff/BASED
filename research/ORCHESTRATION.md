# ORCHESTRATION — three-paths probe-week (2026-07-07)

Coordination hub for the multi-agent execution of the LEDGER / QRHEAD-A / PIXLEDGER program
(`design_notes/three_paths_program_2026-07-07.md`). **Read this first if you are any agent in the program.**

Each agent works ONE step (dev + experiment + review + consolidate-to-log) in ONE session, then STOPs. Agents
do not share a context window — they coordinate through three shared artifacts:

1. **This file** = the DAG + status board + the single spine-id counter.
2. **`research/agent_logs/<step-id>.md`** = each agent's append-only log with a structured HANDOFF footer
   (the async message bus; the next agent reads the previous agent's footer).
3. **`research/<lane>_frozen_meta.json`** = the pre-registered, READ-ONLY bar contract.

---

## 0. Global rules for every agent (do not violate)

- **The hard rule (DEC1 + endgame directive):** a lane wins only if a buildable ≤8–9B method **beats the
  composed panel** (BM25 + dense + cross-encoder reranker + IRCoT + full-context) on a **real public
  benchmark**. Thinking-reader-on-full is the **eater-check**, not the gate. No "beats vanilla-full but loses
  to a reranker," no "matches retrieval," no "you wrote a parser."
- **Frozen metas are READ-ONLY** once `"status": "FROZEN"`. **Freezing is enforced, not conventional** (Fable
  MAJOR-9): the de-risk agent freezes by (a) writing final bars, (b) `git commit`, (c) `chmod 444` the meta,
  (d) pinning the bars' sha256 inside the lane's verdict tree so a RUN agent that mutates a bar fails its
  self-test. You may not move a bar. If a bar is wrong, record it under `BLOCKERS` and STOP — a bar change is a
  human/Fable DEC, not an agent edit.
- **Commit at STOP.** Every agent `git commit`s its artifacts + log + status-row edit before stopping, so the
  status board and logs survive any concurrent clobber (append-only logs protect the logs, not this file).
- **GPU arbitration:** HASTE-v3 may hold the machine-global `.haste_gpu.lock` on the same rig. Before any GPU
  step, check the lock; if held, queue and record `BLOCKED: gpu-lock-held` — do not preempt.
- **Never edit the spine** (`research/{FINDINGS,OPEN_QUESTIONS,DECISIONS,JOURNAL}.md`). Propose deltas in your
  log's `SPINE-DELTAS-PROPOSED` section. Only **X-CONS** (or the human) assigns final F/O/DEC ids and stages
  the spine. This prevents id collisions across parallel agents. **Next-free ids: F1 / O2 / DEC3** (counter
  below — only X-CONS/human increments it).
- **GPU is human-gated.** Build + self-test on CPU. STOP at the GPU gate and print the GPU-run command for the
  human. Do NOT launch a GPU run unless your prompt contains the token `GPU-SIGNOFF: GRANTED`. When granted:
  hold the machine-global `.haste_gpu.lock`, force IPv4, run detached + poll (rig = fenhabbanis, `ml` env —
  NOT `pii-autoresearch`).
- **Consult source, not memory.** Validate every arXiv id / benchmark claim against the primary source.
- **Token hygiene:** read only the files your prompt names. Do NOT read `deep_research_result_*.md` or the
  full `path{1,2,3}.md` unless your prompt says to — the design note + your frozen meta are the digest. If you
  approach your budget, write your log footer with `STATUS: PARTIAL` + a precise `HANDOFF` and STOP; the
  continuation agent resumes from your footer.
- **Consult Fable at forks** (Agent `subagent_type: claude`, `model: fable`) for any go/no-go interpretation,
  exactly as prior BASED steps did.

---

## 1. The DAG (waves; within a wave, steps are parallel)

**Restructured per Fable BLOCKER-1: the eater fires on MINIMAL infra before the heavy build.** The old plan
built the entire audio stack (incl. the LEDGER-only re-listen primitive + coverage guarantee) before any
eater-check — a ~40% chance of building expensive infra for a dead lane. The kill order now drives the DAG.

```
WAVE A  (no GPU — de-risk + freeze; 3 parallel)
  L0   LEDGER de-risk & pre-registration ─┐
  Q0   QRHEAD-A de-risk & pre-registration ├─▶ each freezes its <lane>_frozen_meta.json (git commit + chmod 444
  P0d  PIXLEDGER de-risk & pre-registration┘   + sha256-pin) + design note + log footer

WAVE B0  (CPU — MINIMAL eater harness only; no panel arms, no re-listen, no headscore)
  S1a  vg_data (captions loader) + ledger transform + EATER arm (Qwen3-8B-thinking) + LEDGER verdict tree
       [needs L0 green] — builds ONLY what L-P01 needs.
  P1a  doc loader + dual-channel verifier + P0/P1 harness (NO panel arms yet) [needs P0d green]

WAVE C0  (GPU-light — the cheap decisive kills; human GPU-SIGNOFF)
  L-P01  LEDGER P0 oracle ▶ P1 EATER (absolute-residual bar). KILL here ⇒ LEDGER dead, skip its heavy build.
  P-P01  PIXLEDGER P0 oracle ▶ P1 EATER (moved early) ▶ SCC-gate. KILL here ⇒ PIXLEDGER dead.
  Q-G012 QRHEAD-A G0 lane-premise (cascade≈full? ⇒ dead) ▶ G1 heads ▶ G2 recall-race. KILL here ⇒ dead.

WAVE B1  (CPU — heavy infra, built ONLY for lanes that SURVIVED C0)
  S1b  audio loader + composed panel arms (incl. CLAP windowed-retrieval) + re-listen-verify + headscore +
       QRHEAD verdict tree.  [built iff (L-P01 survived) OR (Q-G012 survived) — degrade to the surviving lane]
  P1b  doc panel arms (incl. PARSER-ONLY trap arm) [iff P-P01 survived]

WAVE C1  (GPU — realized runs; human GPU-SIGNOFF; audio lanes share the week)
  L-RUN  LEDGER P2 record fidelity+coverage ▶ P3 realized vs FROZEN panel   [needs S1b; PARTIAL boundary at P2→P3]
  Q-RUN  QRHEAD-A G3 readout ▶ G4 realized vs FROZEN panel                    [needs S1b]
  P-RUN  PIXLEDGER P2 parser-gate ▶ P3 realized                              [needs P1b]

WAVE D  (consolidation)
  X-CONS  collect logs ▶ dedup ▶ assign F/O/DEC ids ▶ stage spine ▶ Fable final review ▶ paper/merge call
```

**Kill-cheapest-first is now enforced by the DAG, not by convention:** the eater-checks (L-P01/P-P01) and the
head/recall gates (Q-G012) live in Wave C0 on minimal infra; the heavy Wave-B1 build is reachable only for a
lane that already survived its eater. A lane that fails C0 is dead — its realized arm is never built. Design
note §5 ladder.

---

## 2. Status board (each agent updates ONLY its own row)

| Step   | Lane                       | Depends on                       | GPU?       | Status  | Agent log                   | Verdict                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------ | -------------------------- | -------------------------------- | ---------- | ------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| L0     | LEDGER                     | —                               | no         | DONE    | agent_logs/L0.md            | **BLOCKED-lane** (VoiceGiraffe data unreleased: repo 404, no HF, no timeline; no fallback substrate). PAPER-FEASIBLE=YES **parked** (release-watch). Bars ratified-conditional; meta BLOCKED (not frozen). QRHEAD-A shares blocker → pivot audio lead to PIXLEDGER/C1.                                                                                                                                                                                                                     |
| Q0     | QRHEAD-A                   | —                               | no         | DONE    | agent_logs/Q0.md            | **BLOCKED_data** (shares VG blocker w/ L0; no fallback preserves hour-scale headline — AudioMarathon ≤5min, BLAB speech-only). PAPER-FEASIBLE=YES (Fable GO, P≈0.20) **parked**. Bars RATIFIED-CONDITIONAL (WRITABLE, no chmod; Fable-arbitrated flip FROZEN→BLOCKED). Novelty exclusive+scoop NOT tripped (~2–3mo, tightening). Interim: authorized time-boxed **non-Qwen G1 existence KILL-CHECK** (interpretability-only, VG-independent) else park → PIXLEDGER/C1 priority. |
| P0d    | PIXLEDGER                  | —                               | no         | DONE    | agent_logs/P0d.md (pending) | **FROZEN** + human-ratified (LongDocURL primary, precision 0.95). Independent of VG → the only fully-clean runnable lane. P≈0.12.                                                                                                                                                                                                                                                                                                                                                               |
| S1a    | LEDGER (min)               | L0 green                         | no (CPU)   | BLOCKED | agent_logs/S1a.md           | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| P1a    | PIXLEDGER (min)            | P0d green                        | no (CPU)   | DONE    | agent_logs/P1a.md           | **BUILT (CPU-first, 23 tests green).** LongDocURL region-bbox + MMLongBench-Doc cross-page loaders (schemas source-audited 2026-07-07), charts-excluded scoping, N≥120-or-pool branch, bbox-frame/DPI check, on-load schema assert; dual-channel (OCR×VLM) record GATE + P1 legs (P/R/yield/question-level) + error-correlation instrument; Python cross-page numeric aggregation + gold-region oracle (round-trip crux green); thinking-VLM-on-full EATER (mockable); minimal P0/P0b/P1 verdict tree (sha256-pinned, pin MATCHES). NO bar moved. **STOP at GPU gate** → P-P01 (wire build_real_arms, fetch LongDocURL, pin P0 comparator, GPU-SIGNOFF). GPU-RUN-CMD in the log footer. |
| L-P01  | LEDGER                     | S1a + GPU-SIGNOFF                | YES(light) | BLOCKED | agent_logs/L-P01.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| P-P01  | PIXLEDGER                  | P1a + GPU-SIGNOFF                | YES(light) | KILLED (DocFinQA) | agent_logs/P-P01.md ; agent_logs/P-P01-docfinqa.md | **SESSION 2 (2026-07-07): re-dispatched, all 3 prior blocks cleared (pin_ok:true, GPU-SIGNOFF GRANTED, lock free). Ladder self-terminated on the PURE-CPU P0 rung → no GPU/model needed. Fetched LongDocURL (2325 Qs, IPv4). In-scope numeric N=584 (≥120→subset primary). bbox frame = normalized_unit (9/734 flat boxes trip detector; NO DPI issue). P0 oracle = 0.118 auto / 0.192 charitable vs bar 0.552 — but UNMEASURABLE as specified: LongDocURL `detailed_evidences` are PROSE reasoning traces, NOT region-typed records (answer stated inline 74.1%; 24.0% of harvested gold_records are page-refs; only 401/584 rows carry a bbox; aggregation crux trivially correct by hand-check). P0b/P1 also uncomputable (same polluted gold). ⇒ VERDICT LEAF = HUMAN_REVIEW / SUBSTRATE-BLOCKED (Fable-adjudicated, model:fable): NOT KILL, NOT SURVIVED — a literal KILL would enter a false "no aggregation headroom" finding; the frozen-meta / P0d premise that LongDocURL ships text-type-bbox triples is FALSIFIED. Kill ladder stays LIVE for the substrate the human picks. build_real_arms left unwired (correct); NO bar/meta edit; GPU lock released unused. **HUMAN DECISION NEEDED**: pick the P0-oracle re-run substrate — DocFinQA FIRST (native gold facts + executable arithmetic programs = clean CPU oracle, cheapest), CiteVQA second (element bboxes, needs a validated record-builder). Artifacts: scripts/results_pixledger_pp01.json + research/design_notes/pixledger_result_2026-07-07.md. P1b stays BLOCKED (P-P01 not survived — but lane NOT killed).** <br>**SESSION 3 — DocFinQA re-run (2026-07-07, human-ratified substrate): KILLED — `KILL_SCC_GATE` (Fable-adjudicated model:fable = clean kill, PARK, NOT human-review).** DocFinQA test split (kensho/DocFinQA); gold FinQA arithmetic PROGRAMS = a CLEAN executable oracle (validated BEFORE trusting: 74.2% rows carry a program, exec round-trip **0.997** — anti-LongDocURL `assert_gold_clean` on load; would reject LongDocURL prose). N_in_scope=681 (≥120→subset primary). VISUAL dual-channel + pixel citations DESCOPED (text, no images) → gold_region_RECALL := gold-FACT recall; deferred to CiteVQA IFF P1 survived. Fable INSTANTIATION review = FAITHFUL-WITH-CAVEATS → folded BLOCKER-1 (exact operand tol 1e-4, not the 1% answer tol) + BLOCKER-2 (execute gold program on EXTRACTED values) + M1/M2/M3 instruments before GPU. Ladder (N=150, Qwen2.5-7B text reader): **P0 oracle 1.000 vs comparator 0.250 (+0.750 PASS)** ▶ **P0b eater 0.000 (+1.000 PASS**; M2 eater-within-window 0.000 → not a truncation artifact) ▶ **P1 FAIL** — precision **0.162** / gold-FACT recall **0.256** / yield 0.800 / question_level **0.047** (3 legs miss by 0.64–0.79). M1 bijective 0.040≈0.047 (not collision-inflated); errors uncorrelated; floor delivered 0.037 (arithmetically dead). Genuine EXTRACTION wall (aggregation crux fully bypassable: oracle 1.0, plain reader 0.0) — the SCC 0.78 wall recurs under execution-amplification, exactly the pre-registered binding P1 death (lane P≈0.10). Kill SCOPED to the ≤9B question-conditioned coverage-sweep+span-grounding+program-exec class (stronger/different extractor = NEW probe, never an un-kill); ~0.75 decisive-gate margin forecloses in-class variants. **PIXLEDGER PARKED; CiteVQA NOT built (P1 did not survive); P1b/P-RUN stay BLOCKED — lane KILLED.** NO bar/meta/pin edit (pin_ok:true 0b772117…); GPU lock released empty. Artifacts: scripts/results_pixledger_pp01_docfinqa.json + research/design_notes/pixledger_docfinqa_result_2026-07-07.md + research/pixledger_docfinqa_substrate_2026-07-07.md + scripts/pixledger_docfinqa.py (30 CPU tests green). |
| Q-G012 | QRHEAD-A                   | Q0 green + S1a-ish + GPU-SIGNOFF | YES(light) | BLOCKED | agent_logs/Q-G012.md        | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| S1b    | audio (shared)             | L-P01 OR Q-G012 survived         | no (CPU)   | BLOCKED | agent_logs/S1b.md           | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| P1b    | PIXLEDGER                  | P-P01 survived                   | no (CPU)   | BLOCKED | agent_logs/P1b.md           | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| L-RUN  | LEDGER                     | S1b + GPU-SIGNOFF                | YES        | BLOCKED | agent_logs/L-RUN.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Q-RUN  | QRHEAD-A                   | S1b + GPU-SIGNOFF                | YES        | BLOCKED | agent_logs/Q-RUN.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| P-RUN  | PIXLEDGER                  | P1b + GPU-SIGNOFF                | YES        | BLOCKED | agent_logs/P-RUN.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| T0     | C1-TTT                     | —                               | no         | DONE | agent_logs/T0.md | **FROZEN** + Fable GO-WITH-CHANGES (5 amendments folded). PAPER-FEASIBLE=YES (conditional on the qTTT LongBench-v2 replication gate). Deflated P(clears §0)=**0.12** (harness 0.30; Fable 0.10). qTTT 8B EXISTS but margin-over-thinking only +6.1pp (headline +12.6 is over ICL), NEVER run on OOLONG or vs a retrieval panel, NO public code (re-implement). EASE-TTT narrows novelty to the F22-target-vs-retriever-target diff-in-diff. 2 FREE pre-build kill checks (OOLONG panel-ceiling + EASE-ablation) can end the lane before any GPU. → T1a unblocked. |
| T1a    | C1-TTT (min)               | T0 green                         | no (CPU)   | DONE    | agent_logs/T1a.md           | **BUILT (CPU-first, 11 test groups green).** OOLONG-synth loader + **official synth scorer ported from source** (NUMERIC 0.75^\|d\| partial credit) + MuSiQue-O13 loader + pre-draw manifest; composed panel arms (bm25 pure; dense/reranker/ircot/full/FLOP-matched-thinking injected) + paired McNemar/bootstrap readout; qTTT-at-8B arm (q_proj-only AdamW loop, oracle-span ceiling arm, wrong-query control, held-out LR sweep, `T_think=2·N·k=8192` FROZEN); `c1_ttt_verdict.py` MECE+ordered kill ladder (PRE1 panel-ceiling → PRE2 EASE → REP → EAT → WQ → OOL → MUS → ORC → SURVIVED), **sha256-pinned to the frozen meta** (pin MATCHES). NO bar moved. `eval_c1_ttt.py --smoke` proves the wiring end-to-end. **STOP at GPU gate** → T-P01 (complete build_real_arms' 3 flagged pieces + PASS the LongBench-v2 replication gate, GPU-SIGNOFF). GPU-RUN-CMD in the log footer. |
| T-P01  | C1-TTT                     | T1a + GPU-SIGNOFF                | YES        | DONE    | agent_logs/T-P01.md         | **NOT SURVIVED / lane-triage negative — leaf `PRE2_EASE_ABLATION` → HUMAN** (Fable model:fable: STOP lane, T-RUN BLOCKED, off-ladder qTTT vetoed). PRE1 panel-ceiling PASSES: OOLONG-synth @16K n=100, max(panel)=**0.269**<0.50 (bm25 0.269 > ircot 0.231 > dense 0.180 > reranker 0.179 > full 0.161; thinking terminated-incomplete, bounded ≤1.0 can't change branch) → low-ceiling premise HOLDS, headroom exists. PRE2 TRIPS: EASE-TTT (2606.06906) evidence-supervision over query-only = +1.2/+1.9/+0.5pp (sub-2B), NO size >+2.0pp ≤ frozen bar → HUMAN (C1's F22 evidence-SOURCE differentiator at risk). REP = feasibility BLOCKER for EAT (published qTTT@8B LBv2=48.8; LBv2 median ~75K tok → replication within 2pp exceeds ≤1–2 GPU-day; per meta e1 no EAT kill on unreplicated baseline). EAT/WQ/OOL/MUS/ORC NOT REACHED. Substrate FIT (fixed a T1a OOLONG_ANSWER_TYPES schema bug, harness-only). Frozen meta + pin UNTOUCHED. **T-RUN stays BLOCKED; STOP.** |
| T-RUN  | C1-TTT                     | T-P01 survived + GPU-SIGNOFF     | YES        | BLOCKED | agent_logs/T-RUN.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| DS0    | all lanes (substrate hunt) | —                               | no         | DONE    | agent_logs/DS0.md           | **NOT-CERTAIN** (2 independent sweeps, all survivors source-verified). Native AUDIO = CERTAIN nothing revives it (VoiceGiraffe uniquely required, still 404; BLAB=speaker-count/YouTube-URLs, LAT=contaminated). Under-priced: (1) LEDGER *method* revivable TODAY on released VIDEO — **EC-Bench** 2603.29943 (enum+count+gold-spans+~50pt oracle gap, panel-applies; CoMET-Bench task-superior but UNRELEASED; LVOmniBench=omni audio-first-class); (2) **PIXLEDGER**: **CiteVQA** 2605.12882 (bbox+numeric cross-page, MIT) beats LongDocURL on oracle granularity; DocScope/FinMMDocR runner-ups. C1=CERTAIN OOLONG stays (LongBench-Pro no gold-span oracle). Q-G1x: BLAB adds hour-scale arm. 3 meta-amendments PROPOSED (human ratifies; no frozen-meta edits). See dataset_sweep_2026-07-07.md §4/§5. |
| Q-G1x  | QRHEAD-A (side)            | DS0 substrate + GPU-SIGNOFF      | YES(light) | BLOCKED | agent_logs/Q-G1x.md         | —                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| LV0    | LEDGER-V (NEW LEAD)        | —                               | no         | DONE    | agent_logs/LV0.md           | **FROZEN** + Fable GO-WITH-CHANGES (3 bar changes folded). PAPER-FEASIBLE=YES (conditional on the P1b gate). **Data audit PASSES from source**: EC-Bench released, self-downloads (**2.7% link-rot**, 146/150 live), **100% gold spans**, whole benchmark = enum 858 + count 841 = 1699 / 150 videos, ~50-65pt oracle gap. **Key findings:** count≠#gold-clips in ~48% → oracle = gold-span-restricted VLM (not bracket-count), extraction wall is **TWO-legged**; never-happens family absent (9/1699) → scoped out. HPP (2606.21734) = closest scoop → arm A8. Panel A1-A8 frozen. P(clears §0)=**0.16** (harness 0.18 / Fable 0.15). → LV1a unblocked. |
| LV1a   | LEDGER-V (min)            | LV0 green                       | no (CPU)   | DONE    | agent_logs/LV1a.md          | **BUILT (CPU-first, 20 tests green).** EC-Bench loader (`ecbench_data.py`: `[H:MM:SS,H:MM:SS]` span parser + enum/count subset + 4-id link-rot skiplist + FROZEN sparse-event≤2 stratum flag + count≠#clips flag + yt-dlp cmd builder); event ledger core (`ledger_v.py`: open event-record schema + count/enumerate aggregators + **gold-span-restricted oracle round-trip** [per-INSTANCE, NOT bracket-count] + parser-trap control + **read-once EXHAUSTIVE coverage** + P1b/P1a extraction metrics + counting-side false-positive-compounding instrument + arms); A5 thinking-VLM EATER behind a mock; `ledger_v_verdict.py` MECE+ordered tree (oracle→eater→P1b[FIRST]→P1a→LV_RUN, sha256-pinned `267d151224a2…`, pin MATCHES); `eval_ledger_v_kills.py` LV-P01 entry (mockable arms, per-subset comparator). Crux round-trip green; parser-trap fires. NO bar moved. **STOP at GPU gate** → LV-P01 (wire build_real_arms, fetch videos, GPU-SIGNOFF, run P1b falsifier first). GPU-RUN-CMD in the log footer. |
| LV-P01 | LEDGER-V                  | LV1a + GPU-SIGNOFF              | YES(light) | KILLED  | agent_logs/LV-P01.md        | **KILLED — `KILL_P1b_WITHIN_SPAN`** (Fable-adjudicated model:fable = clean kill, PARK, NOT human-review). Wired real arms (Qwen2.5-VL-7B extractor + Qwen3-VL-8B thinking eater), self-downloaded EC-Bench videos (~50KB/s cap → section-only DL + K=24 eater). **Substrate FIT** (P-P01 lesson applied): gold spans are genuine temporal intervals, gold-span oracle round-trip = **1.000 on all 1699 items**; fixed a real LV1a `parse_clips` bug (multi-clip `[a,b],[c,d]` = 64% of rows → []) → post-fix count≠#clips 48.4% matches LV0; 20/20 CPU tests green, pin intact. Ordered ladder: ORACLE +0.886/+0.805 PASS ▶ EATER (eater 0.021/0.051, no fire) PASS ▶ **LV_P1b FAIL**. Download-complete subsets (AeEYQ62t8hA excluded, persistent 503): **COUNT N=47** precision 0.984 (PASS) but **question_level 0.298 <0.45** (DECISIVE FAIL) — death = within-span **UNDER-RECALL** (0.488), NOT the pre-registered FP-compounding; **ENUM N=39** precision 0.443 + q_level 0.000 (supporting, metric-strict). Kill SCOPED to the Qwen2.5-VL-7B extractor (a stronger extractor = NEW probe, not an un-kill). LV1b NOT unblocked. NO bar/meta/pin edit; GPU lock released. |
| LV1b   | LEDGER-V (heavy)          | LV-P01 survived                 | no (CPU)   | BLOCKED | agent_logs/LV1b.md          | — |
| LV-RUN | LEDGER-V                  | LV1b + GPU-SIGNOFF             | YES        | BLOCKED | agent_logs/LV-RUN.md        | — |
| X-CONS | all                        | all RUN/killed                   | no         | DONE    | agent_logs/X-CONS.md        | **DONE — probe-week CLOSED. Fable FINAL review = ENDORSE-WITH-CHANGES (model:fable, 2026-07-08; 2 framing corrections folded, no STOP overturned).** All 5 lanes negative/blocked (LEDGER-V KILLED LV_P1b; PIXLEDGER KILLED SCC-gate/DocFinQA; C1-TTT lane-triage negative; LEDGER+QRHEAD-A data-BLOCKED). Fallback ladder → the cross-modal "Panel Is the Ceiling" audit paper (3 PENDING rows now RESOLVED-NEG). STAGED spine deltas **F1–F6 / O2–O4 / DEC3–DEC5** (NOT ingested — human gate; all findings tagged `[CONFIRMED-INTERNAL]` pending cross-family review); next-free after ingest **F7 / O5 / DEC6**. Fable folded: F1 Qwen-extractor-family confound inline (+O2 non-Qwen replication as cheapest disambiguator); F2 within-span 12-frame/span sampling + softened attribution + N=47/39; F5 panel=5-arm; F3 `--limit 150` head-slice (not seeded) methodology note. Human handoff: **research/HANDOFF_PROMPT_2026-07-07_RESULTS.md**. NO spine/meta/pin edit; nothing pushed. Housekeeping: removed smoke JSON leftover. |

**Lane status (2026-07-07, updated after T0/P1a/DS0 + reallocation-2 DEC):** **LEDGER-V ACTIVE — NEW LEAD**
(EC-Bench video revival of the verified-ledger method, P≈0.22 provisional > both other live lanes; LV0 de-risk
next). **PIXLEDGER ACTIVE** (BUILT; **P-P01 next** on LongDocURL — CiteVQA ratified as the P3 headline/
generalization substrate, DocScope logged in the novelty firewall). **C1-TTT ACTIVE but weakest** (FROZEN,
deflated to P≈0.10–0.12; T1a next, which runs the 2 FREE pre-build kills — EASE-ablation read + OOLONG
panel-ceiling — before any build). LEDGER (native-audio) + QRHEAD-A **PARKED** (VoiceGiraffe 404; DS0 confirms
CERTAIN-blocked; weekly release-watch). Q-G1x = optional interpretability side-probe (BLAB hour-scale arm +
AudioMarathon, per the ratified amendment). Active probe-set = **LEDGER-V ∥ PIXLEDGER ∥ C1-TTT**.
**DS0** (no-GPU dataset-exhaustiveness sweep + a required Fable investigation leg; run on Opus 4.8) runs
alongside to settle "are we certain no released substrate revives a parked lane / beats an active one." **Q-G1x**
is the Q0-authorized interpretability-only G1 head-existence kill-check on released data (AudioMarathon + AF3),
keeping the audio bet warm without waiting on VoiceGiraffe.

Status values: `PENDING → IN_PROGRESS → PARTIAL(handoff) → DONE(verdict) → KILLED(reason)`. **Note (Q-G012):**
its G1/G2 need windowed attention scoring, so S1a should also stub `vg_headscore` OR Q-G012 carries a minimal
scorer — L0/Q0 decide the cheapest split and record it in their footers.

### Spine-id counter (ONLY X-CONS or the human increments)

`live next-free: F1 / O2 / DEC3` — the live spine tails (`research/{FINDINGS,OPEN_QUESTIONS,DECISIONS,JOURNAL}.md`)
remain **authoritative and UNCHANGED** because the spine is NOT yet ingested (human gate).

**X-CONS STAGED (2026-07-08, not ingested):** F1–F6 / O2–O4 / DEC3–DEC5 (full blocks in `agent_logs/X-CONS.md`
§2). **On human ingest, the counter moves to `next-free: F7 / O5 / DEC6`.** Until then the live counter stays
`F1 / O2 / DEC3`.

---

## 3. The agent-log footer schema (the message bus)

Every agent, before STOP, appends this block to its `agent_logs/<step-id>.md`:

```
── HANDOFF FOOTER ─────────────────────────────
STEP: <id>            STATUS: DONE|PARTIAL|KILLED
RAN: <one line: what was built/run>
RESULT: <numbers vs the frozen bar; verdict-tree leaf reached>
FROZEN-META: <path> — status FROZEN|DRAFT; bars touched: <none, or which>
ARTIFACTS: <files created/edited, with 1-line purpose each>
CPU-TESTS: <pass/fail counts>     GPU-RUN-CMD: <exact cmd, or N/A>
SPINE-DELTAS-PROPOSED:
  - F?: <candidate finding, one line>          (id assigned by X-CONS)
  - O?: <candidate open question>
  - DEC?: <candidate decision>
BLOCKERS: <what stopped me / what a human must decide>
HANDOFF → <next step id>: <exactly what the next agent needs to read/do first>
NOVELTY-WATCH: <any last-30-day scoop risk found>
───────────────────────────────────────────────
```

The continuation/next agent's FIRST action is to read the upstream step's footer(s).

---

## 4. Per-step agent prompts

Copy the matching block verbatim into a fresh Agent/session. Fill `GPU-SIGNOFF: <...>` only when the human
has granted it. All prompts assume cwd `/home/andbu/Documents/autoresearch/BASED`.

### ── L0 — LEDGER de-risk & pre-registration (no GPU) ──

```
You are the L0 agent for the BASED three-paths program. Working dir: /home/andbu/Documents/autoresearch/BASED.
READ FIRST (only these): research/ORCHESTRATION.md §0–§3; research/design_notes/three_paths_program_2026-07-07.md
§2–§5; research/path1.md (full — this is your lane); research/ledger_frozen_meta.json (DRAFT).
GOAL: de-risk the LEDGER lane and FREEZE its kill-probe bars. No GPU, no model training.
DO:
 1. Data-release audit: confirm VoiceGiraffe (arXiv:2605.27976) actually releases per-clip captions AND
    gold evidence timestamps that P0 (caption→ledger→Python) and P2 (record fidelity) depend on. If not
    released, LEDGER's P0/P2 change — record the fallback (ChronosAudio/AudioMarathon/BLAB) and flag it.
 2. Last-30-day novelty sweep (WebSearch): any audio verified-cascade / executable-event-ledger / re-listen
    method posted since ~2026-06-07. Position LEDGER vs LA-RAG (2602.14612), StructRAG, MemAgent,
    Chain-of-Agents, and anything new. Record the exclusive-window estimate.
 3. Ratify or amend the P0–P3 bars in ledger_frozen_meta.json from path1.md §7 (oracle upper bound, eater-check
    P1, record-fidelity P2, realized-run P3), including the non-Qwen perception-engine contamination rule and
    the pre-registered expected-loss set (pitch-dependent items). You MUST discharge every item in the meta's
    "derisk_MUST_freeze_in_L0" list (truncation scheme, eater config, P2 question-level threshold, P0 published
    comparator, human-labeling ruling, caption-source symmetry). Set "status":"FROZEN" only if the data audit
    passes AND that list is fully resolved; else "status":"BLOCKED" with the reason. Freeze mechanics: write
    bars → git commit → chmod 444 the meta (the verdict tree sha256-pin happens in S1a).
 4. Self red-team (write it in the log): is P1 (thinking-reader eater) really the first decisive kill? Is the
    oracle biased by the caption-generation pipeline? Is any bar gameable?
 5. Consult Fable (Agent model:fable) for a go/no-go on PAPER-FEASIBLE.
DELIVERABLES: frozen ledger_frozen_meta.json; research/design_notes/ledger_derisk_2026-07-07.md;
agent_logs/L0.md with the HANDOFF footer (schema in ORCHESTRATION §3), setting PAPER-FEASIBLE: YES|NO and the
S1 handoff (which LALM to target, which VoiceGiraffe subset, which files S1 must load).
Then update ONLY the L0 row of the ORCHESTRATION status board. STOP. Do not build S1's harness.
```

### ── Q0 — QRHEAD-A de-risk & pre-registration (no GPU) ──

```
You are the Q0 agent for the BASED three-paths program. Working dir: /home/andbu/Documents/autoresearch/BASED.
READ FIRST (only these): research/ORCHESTRATION.md §0–§3; research/design_notes/three_paths_program_2026-07-07.md
§2–§5; research/path2.md (full — your lane); research/qrhead_a_frozen_meta.json (DRAFT); and skim
scripts/identify_retrieval_heads.py (the owned F22 head-detection code you will transplant).
GOAL: de-risk QRHEAD-A and FREEZE Gate1–Gate4. No GPU.
DO:
 1. Novelty firewall (the lane lives or dies on this): precisely differentiate QRHEAD-A from arXiv:2606.11400
    (steering redirects temporal attention), 2603.06854 (audio-specialist heads for steering), 2605.27243
    (multimodal retrieval heads in VLMs), QRHead 2506.09944 (text), LA-RAG 2602.14612. Write the exact
    "what is new" sentence: attention-head RETRIEVAL readout (no steering vectors) + cross-window calibration
    + localize→zoom→answer system vs the composed panel at hour scale. Estimate the exclusive window.
 2. Confirm VoiceGiraffe single-hop tiers ship gold evidence timestamps (needed for Gate1 head detection +
    Gate2 recall race). Record fallback if not.
 3. Ratify/amend Gate1–4 bars in qrhead_a_frozen_meta.json from path2.md §6 (Gate1 head existence; Gate2
    recall-race ≥10-pt margin over CLAP/caption-dense/BM25; Gate3 gold-span readout ≥0.65 per sub-task or
    excluded; Gate4 realized +8 acc paired McNemar). Discharge "derisk_MUST_freeze_in_Q0" (G1 multiplier+
    wrong-query drop, G2 named-k + audio-seconds budget-match, the what-is-new sentence, the scoop-tripwire
    check) and add the G0 lane-premise eater. Set status FROZEN|BLOCKED; freeze mechanics: bars→commit→chmod 444.
 4. Self red-team: is the "caption-dense + re-listen" baseline the real threat to the mechanism claim (Gate2
    must be a separate gate from Gate4)? Is 10 pts the right margin (QRHead's ~5-pt margins evaporated)?
 5. Fable go/no-go on PAPER-FEASIBLE.
DELIVERABLES: frozen qrhead_a_frozen_meta.json; research/design_notes/qrhead_a_derisk_2026-07-07.md;
agent_logs/Q0.md with footer (PAPER-FEASIBLE + S1 handoff: which LALM exposes usable heads, which tiers,
what the head-scoring harness must compute). Update the Q0 row. STOP.
```

### ── P0d — PIXLEDGER de-risk & pre-registration (no GPU) ──

```
You are the P0d agent for the BASED three-paths program. Working dir: /home/andbu/Documents/autoresearch/BASED.
READ FIRST: research/ORCHESTRATION.md §0–§3; three_paths_program_2026-07-07.md §2–§5; research/path3.md (full —
your lane); research/pixledger_frozen_meta.json (DRAFT).
GOAL: de-risk PIXLEDGER and FREEZE P0–P3. No GPU. This is the CONTINGENCY lane (lowest P) — keep it cheap.
DO:
 1. Data audit: confirm MMLongBench-Doc has a usable cross-page evidence bucket with gold region annotations;
    confirm LongDocURL / UniDoc-Bench / DocFinQA availability. Verify the 55.3% ColBERT/ColPali Recall@10 and
    68% Gemini-2.5-Pro evidence-page recall claims against source.
 2. Novelty firewall: differentiate from DocVAL (training-time single-page validator), M3DocRAG, DocLens,
    MDocAgent, TALENT. The reviewer's "validation-in-DocVQA exists" citation is the danger — write the
    inference-time + long-doc + dual-channel + executable-aggregation differentiator.
 3. Ratify/amend P0 (oracle +15), P1 (the SCC gate: dual-channel verified extraction precision ≥0.9 at ≥70%
    yield — the probable point of death), P2 (parser-only-arm gate: if parser matches verified-VLM, LLM is
    removable → concede), P3 (eater + realized +10). Pre-register charts-out-of-scope. Set status FROZEN|BLOCKED.
 4. Discharge "derisk_MUST_freeze_in_P0d" (P1 question-level threshold, precision 0.9-vs-0.95, P0 published
    comparator, charts-out-of-scope). Self red-team + Fable go/no-go on PAPER-FEASIBLE (be honest: ~0.12–0.15).
    Freeze mechanics: bars→commit→chmod 444.
DELIVERABLES: frozen pixledger_frozen_meta.json; design_notes/pixledger_derisk_2026-07-07.md; agent_logs/P0d.md
footer (PAPER-FEASIBLE + P1b handoff). Update the P0d row. STOP.
```

### ── S1a — MINIMAL LEDGER eater harness, CPU-first (no GPU) ──

```
You are the S1a agent. Working dir: /home/andbu/Documents/autoresearch/BASED. PRECONDITION: L0 PAPER-FEASIBLE:
YES (read agent_logs/L0.md footer; if NO/BLOCKED, STOP). READ FIRST: that footer; ledger_frozen_meta.json
(FROZEN — obey exactly); ORCHESTRATION §0–§3. Reuse: scripts/scc_core.py, scc_verdict.py, loong_common.py.
GOAL: build ONLY what L-P01 (P0 oracle + P1 eater) needs — NOT the panel arms, NOT re-listen, NOT headscore.
BUILD (CPU self-tests, mockable model calls): (1) scripts/vg_data.py — VoiceGiraffe Event-Tracking loader +
released captions; (2) scripts/vg_ledger.py — question-conditioned open schema + Python executable aggregation +
the scc-style oracle round-trip test (NO re-listen yet); (3) the EATER arm (captions→Qwen3-8B-thinking, config
frozen by L0) behind a mock; (4) scripts/vg_ledger_verdict.py — MECE+ordered tree encoding the FROZEN
P1_eater_ABSOLUTE bar, sha256-pinned to the meta, self-tested (pattern: e0_a8_verdict.py).
DELIVERABLES: scripts + tests green; git commit; agent_logs/S1a.md footer with the exact L-P01 GPU-RUN-CMD
(--smoke first). Update the S1a row. STOP at the GPU gate.
```

### ── P1a — MINIMAL PIXLEDGER kill harness, CPU-first (no GPU) ──

```
You are the P1a agent. PRECONDITION: P0d PAPER-FEASIBLE: YES. READ FIRST: agent_logs/P0d.md;
pixledger_frozen_meta.json (FROZEN); reuse scc_core.py. GOAL: build ONLY what P-P01 needs — doc loader
(cross-page evidence + gold regions), the dual-channel (OCR×VLM) verifier, the Python cross-page aggregation,
the thinking-VLM-on-full EATER arm, and a verdict tree pinned to P0/P0b/P1 — NOT the 6-arm panel, NOT the
parser arm yet. CPU self-tests, mockable models, git commit. DELIVERABLES: scripts + tests; agent_logs/P1a.md
footer with the P-P01 GPU-RUN-CMD. Update the P1a row. STOP at the GPU gate.
```

### ── L-P01 — LEDGER cheap kills: P0 oracle + P1 eater (GPU-light) ──

```
You are the L-P01 agent. GPU-SIGNOFF: <GRANTED|PENDING>. If PENDING, STOP + print smoke+run cmds. PRECONDITION:
S1a DONE (read agent_logs/S1a.md). READ FIRST: ledger_frozen_meta.json (FROZEN). Rig: fenhabbanis, ml env, hold
.haste_gpu.lock (check HASTE-v3 isn't holding it), IPv4, detached+poll. RUN, first-kill-stops:
 P0 oracle: released-captions→ledger→Python on Event Tracking (UPPER BOUND — caption-gen bias; compare to the
   L0-frozen published cascade comparator).
 P1 EATER (absolute residual): KILL iff P0_oracle − max(all panel arms incl. Qwen3-8B-thinking eater) < 10 pts.
   The eater config is frozen (no under-prompting). This is the ~0.4 decisive kill.
Consult Fable on the leaf. DELIVERABLES: results JSON + agent_logs/L-P01.md footer: SURVIVED (→ unblocks S1b) or
KILLED (→ LEDGER dead; QRHEAD-A becomes the audio lead). Update the L-P01 row. STOP. Do NOT build S1b.
```

### ── P-P01 — PIXLEDGER cheap kills: P0 oracle + eater + SCC-gate (GPU-light) ──

```
You are the P-P01 agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: P1a DONE. READ FIRST:
pixledger_frozen_meta.json (FROZEN); agent_logs/P1a.md. RUN, first-kill-stops: P0 oracle (+15 bar) → P0b eater
(thinking-VLM-on-full within 5 pts of oracle ⇒ KILL) → P1 SCC-gate (dual-channel precision≥0.9 AND recall≥0.9 AND
question-level ⇒ probable death). Charts excluded. Fable on the leaf. DELIVERABLES: agent_logs/P-P01.md footer:
SURVIVED (→ unblocks P1b) or KILLED. Update the P-P01 row. STOP.
```

### ── Q-G012 — QRHEAD-A cheap kills: G0 premise + G1 heads + G2 recall-race (GPU-light) ──

```
You are the Q-G012 agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: Q0 PAPER-FEASIBLE: YES + a minimal head
scorer exists (S1a stub or carry your own per Q0's footer). READ FIRST: qrhead_a_frozen_meta.json (FROZEN);
agent_logs/Q0.md. Rig discipline as L-P01. RUN, first-kill-stops:
 G0 premise-eater: caption-cascade vs end-to-end on single-hop; if cascade≈full ⇒ 'cascades lossy' false ⇒ KILL.
 G1 head detection: top-1% heads' gold-span mass ≥3× mean AND wrong-query drops ≥50%; no separation ⇒ KILL
   (interpretability negative, not a method).
 G2 recall-race: QR-head recall@k beats best of {CLAP, caption-dense, BM25} by ≥10 pts at a NAMED k with
   audio-seconds MATCHED across systems; <10 ⇒ KILL. Also record the mechanism-vs-system readout (caption-dense
   within 10 pts of QR-head ⇒ mechanism claim dead).
Fable on the leaf. DELIVERABLES: agent_logs/Q-G012.md footer: SURVIVED (→ unblocks S1b) or KILLED. Update the
Q-G012 row. STOP.
```

### ── S1b — HEAVY shared AUDIO infra, CPU-first (no GPU) ──

```
You are the S1b agent. PRECONDITION: (L-P01 SURVIVED) OR (Q-G012 SURVIVED) — read both footers; build ONLY for
the surviving lane(s) (Fable MAJOR-4 single-lane degrade: skip vg_headscore if QRHEAD dead; skip re-listen if
LEDGER dead). READ FIRST: agent_logs/{L-P01,Q-G012}.md; the two frozen metas; ORCHESTRATION §0–§3. Reuse
identify_retrieval_heads.py, eval_g0_gate.py (panel patterns). BUILD (CPU self-tests, mockable): audio loader;
composed panel arms — LALM-full (frozen truncation), cascade-captions, CLAP windowed-retrieval (Fable MAJOR-6),
map-reduce, transcript-text-panel (Whisper→BM25/dense/rerank/IRCoT); re-listen-verify primitive + read-once
coverage guarantee (LEDGER); vg_headscore.py windowed scoring + zoom + wrong-query control (QRHEAD);
vg_qrhead_verdict.py pinned to the FROZEN gates. git commit. DELIVERABLES: scripts + tests; agent_logs/S1b.md
footer with the L-RUN + Q-RUN GPU-RUN-CMDs (--smoke first). Update the S1b row. STOP at the GPU gate.
```

### ── P1b — HEAVY PIXLEDGER panel, CPU-first (no GPU) ──

```
You are the P1b agent. PRECONDITION: P-P01 SURVIVED (read agent_logs/P-P01.md). READ FIRST:
pixledger_frozen_meta.json (FROZEN). BUILD the remaining panel arms (OCR-text→BM25/dense/rerank/IRCoT/8B-reader;
ColQwen-page-retrieval+VLM; full-context VLM; map-reduce; PARSER-ONLY trap arm — mandatory) + finalize the
verdict tree for P2/P3. CPU self-tests, mockable, git commit. DELIVERABLES: scripts + tests; agent_logs/P1b.md
footer with the P-RUN GPU-RUN-CMD. Update the P1b row. STOP at the GPU gate.
```

### ── L-RUN — LEDGER realized run: P2 + P3 (GPU; needs GPU-SIGNOFF) ──

```
You are the L-RUN agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: S1b DONE + L-P01 SURVIVED. READ FIRST:
agent_logs/S1b.md; ledger_frozen_meta.json (FROZEN). Rig discipline as L-P01. RUN:
 P2 fidelity+coverage (~200 records vs gold: precision≥0.9 AND coverage/recall≥0.9 AND question-level bar). If
   L0 flagged P2 needs human labeling, take a PARTIAL boundary here and hand off (natural 2nd GPU sign-off).
 P3 realized: NON-Qwen perception engine (contamination rule) vs the FROZEN composed panel (incl. CLAP arm),
   paired McNemar; diff-in-diff isolating verification-delta AND execution-delta separately; caption-source
   symmetry per L0.
SELF-REVIEW: wrong-query fired? pitch items excluded? numbers trace? Fable on the leaf. DELIVERABLES: results
JSON + research/design_notes/ledger_result_2026-07-xx.md; agent_logs/L-RUN.md footer with verdict +
SPINE-DELTAS-PROPOSED. Update the L-RUN row. STOP. Do NOT ingest the spine.
```

### ── Q-RUN — QRHEAD-A realized run: G3 + G4 (GPU; needs GPU-SIGNOFF) ──

```
You are the Q-RUN agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: S1b DONE + Q-G012 SURVIVED. READ FIRST:
qrhead_a_frozen_meta.json (FROZEN); agent_logs/S1b.md. RUN: G3 gold-span readout ≥0.65 per sub-task (else
exclude that sub-task); G4 localize→zoom→answer vs the FROZEN panel, +8 paired McNemar. Wrong-query control
mandatory. Fable on the leaf. DELIVERABLES: results JSON + qrhead_a_result note; agent_logs/Q-RUN.md footer with
verdict + spine deltas + the MERGE-PATH readout (do heads-propose→verify→ledger compose?). Update the Q-RUN row.
STOP.
```

### ── P-RUN — PIXLEDGER realized run: P2 + P3 (GPU; needs GPU-SIGNOFF) ──

```
You are the P-RUN agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: P1b DONE + P-P01 SURVIVED. READ FIRST:
pixledger_frozen_meta.json (FROZEN); agent_logs/P1b.md. RUN: P2 parser-gate (parser-only matches verified-VLM ⇒
concede "you wrote a parser") → P3 realized +10 paired McNemar on in-scope table-numeric items. Charts excluded.
Fable on the leaf. DELIVERABLES: results + note; agent_logs/P-RUN.md footer. Update the P-RUN row. STOP.
```

### ── T0 — C1-TTT de-risk & pre-registration (no GPU) ──

```
You are the T0 agent for the BASED three-paths program (C1-TTT lane, un-parked 2026-07-07). Working dir:
/home/andbu/Documents/autoresearch/BASED. READ FIRST (only these): research/ORCHESTRATION.md §0–§3;
research/design_notes/three_paths_program_2026-07-07.md §0+§5; research/c1_ttt_frozen_meta.json (DRAFT); and the
C1 entry in research/deep_research_result_longcontext_methods_2026-07-06.md §3 (that ONE candidate block only).
GOAL: de-risk C1-TTT and FREEZE its bars. No GPU, no training. This lane is text — where D1 + SCC already died —
so be adversarial about the 0.30.
DO:
 1. DEFLATE the 0.30: fetch qTTT (arXiv:2512.13898) primary source — confirm the +12.6/+14.1pp is vs
    FLOP-matched thinking tokens, at what base size (headline 4B), and whether an 8B result exists. Re-estimate
    P(clears §0) using BASED's OWN reranker+IRCoT experience (the panel arm C1 has never faced). Record the
    deflated number.
 2. Novelty firewall: fetch + position vs qTTT, EASE-TTT (2606.06906), TTT-NTP (2606.21803 — UNVERIFIED, fetch),
    RAH (2606.13643 — UNVERIFIED, fetch; its OOLONG-synth 81-90% is FRONTIER-backbone — does it pre-empt the
    aggregation regime at 7-8B?). Write the "what is new" sentence (F22 attention-head evidence targets + first
    composed-panel confrontation + aggregation regime).
 3. Confirm buildability: OOLONG public harness (github.com/abertsch72/oolong) runs on Qwen3-8B; the qTTT recipe
    is reproducible; HoloBench oracle-SQL harness exists. Note the O13/SCC panel harness reuse
    (eval_o13_arms.py, eval_scc_ladder.py, loong_common.py).
 4. Discharge "derisk_MUST_freeze_in_T0" (FLOP-matching protocol, OOLONG subset+n, qTTT reproducibility, T-P01
    no-harm MuSiQue bar, RAH/TTT-NTP positioning, deflated P). Ratify/amend the T-P01 + T-RUN bars. Set status
    FROZEN (bars→commit→chmod 444) or BLOCKED with reason.
 5. Self red-team + Fable go/no-go on PAPER-FEASIBLE (be honest: is this qTTT+F22, or is qTTT@8B a mirage?).
DELIVERABLES: frozen c1_ttt_frozen_meta.json; research/design_notes/c1_ttt_derisk_2026-07-07.md; agent_logs/T0.md
footer (PAPER-FEASIBLE + T1a handoff: which OOLONG subset, the qTTT recipe pointer, the panel-harness reuse map).
Update the T0 row + git commit. STOP. Do not build T1a.
```

### ── T1a — C1-TTT minimal probe harness (CPU-first where possible) ──

```
You are the T1a agent. PRECONDITION: T0 PAPER-FEASIBLE: YES (read agent_logs/T0.md). READ FIRST: that footer;
c1_ttt_frozen_meta.json (FROZEN); ORCHESTRATION §0–§3. Reuse: scripts/eval_o13_arms.py, eval_scc_ladder.py,
loong_common.py (composed-panel arms), and the qTTT public recipe pointer from T0. GOAL: build what T-P01 needs
— OOLONG-synth + MuSiQue loaders; the composed panel arms (BM25/dense/bge-reranker/IRCoT/full/thinking-FLOP-
matched); the qTTT-at-8B arm (public recipe, NO F22 evidence alignment yet); the wrong-query control; a
c1_ttt_verdict.py MECE+ordered tree sha256-pinned to the FROZEN bars, self-tested (pattern e0_a8_verdict.py).
CPU self-tests with mockable model calls; the qTTT inner loop itself is GPU (flagged for T-P01, not run here).
DELIVERABLES: scripts + CPU tests green; git commit; agent_logs/T1a.md footer with the exact T-P01 GPU-RUN-CMD
(--smoke first) + FLOP-matching protocol as frozen. Update the T1a row. STOP at the GPU gate.
```

### ── T-P01 — C1-TTT cheap kill: qTTT-at-8B vs the full panel (GPU) ──

```
You are the T-P01 agent. GPU-SIGNOFF: <GRANTED|PENDING>. If PENDING, STOP + print smoke+run cmds. PRECONDITION:
T1a DONE (read agent_logs/T1a.md). READ FIRST: c1_ttt_frozen_meta.json (FROZEN). Rig: fenhabbanis, ml env, check
+ hold .haste_gpu.lock, IPv4, detached+poll. RUN the T-P01 kill: qTTT-at-8B (public recipe, no F22 yet) vs the
FULL composed panel (incl. FLOP-matched thinking arm) on n=100 OOLONG-synth + n=100 MuSiQue. PASS iff qTTT-arm
>= max(panel)+0.05 on OOLONG (paired McNemar p<0.05) AND >= max(panel)-0.02 on MuSiQue (no-harm). Wrong-query
shuffled control MUST NOT gain. IF qTTT-at-8B fails to beat the thinking arm -> KILL the whole TTT lane (do NOT
build the F22 variant). Fable on the leaf. DELIVERABLES: results JSON + design_notes/c1_ttt_result note;
agent_logs/T-P01.md footer: SURVIVED (→ unblocks T1b/T-RUN: build the F22 evidence-aligned variant) or KILLED +
SPINE-DELTAS-PROPOSED. Update the T-P01 row. STOP. Do NOT ingest the spine.
```

### ── T-RUN — C1-TTT realized run: F22 evidence-aligned variant (GPU) ──

```
You are the T-RUN agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: T-P01 SURVIVED. READ FIRST:
agent_logs/T-P01.md; c1_ttt_frozen_meta.json (FROZEN). Build + run the F22 attention-head-target evidence-aligned
TTT variant vs the FROZEN panel: PASS iff >= max(panel)+0.05 on OOLONG AND >= the qTTT-arm (the F22 mechanism
must ADD over plain qTTT), paired McNemar; diff-in-diff isolating the evidence-alignment delta from the generic-
TTT delta (FILM discipline). Wrong-query control. Fable on the leaf. DELIVERABLES: results + note;
agent_logs/T-RUN.md footer with verdict + spine deltas. Update the T-RUN row. STOP.
```

### ── DS0 — long-context dataset/benchmark exhaustiveness sweep (no GPU; run on Opus 4.8) ──

```
You are the DS0 agent for the BASED three-paths program. Working dir: /home/andbu/Documents/autoresearch/BASED.
Model: Opus 4.8. The question you exist to answer, adversarially: "Are we CERTAIN there is no released
long-context dataset we could use to (a) REVIVE a parked lane — above all the hour-scale AUDIO
aggregation/localization substrate LEDGER + QRHEAD-A need but VoiceGiraffe hasn't released — or (b) strengthen
/ re-anchor an ACTIVE lane (C1-TTT text aggregation; PIXLEDGER long visual documents)?" Default assumption is
"we are NOT certain" — your job is to make the search exhaustive enough to justify a certain answer either way.

READ FIRST (only these): research/ORCHESTRATION.md §0–§3; research/design_notes/three_paths_program_2026-07-07.md
§2–§5; the four frozen metas (ledger/qrhead_a/pixledger/c1_ttt) — specifically each lane's `benchmark`,
`kill_probe_bars`, and (for audio) `released_substrate_findings_2026_07_07` + `fallback_ladder`. These encode
what's ALREADY been checked — do NOT re-tread them; find what they MISSED.

ALREADY-VERIFIED (do not re-derive; extend beyond): VoiceGiraffe 2605.27976 (UNRELEASED), AudioMarathon
2510.07293 (<=5min, released), ChronosAudio 2601.04876 (<=20min), BLAB (speech-only), LongSpeech 2601.13539
(minutes, speaker-counting), LongAudio-XL/nvidia-LongAudio (TRAINING set, contaminated), LA-RAG/CASTELLA
2602.14612 (synthetic/5min), OOLONG 2511.02817 + HoloBench 2410.11996 + SummHay + Loong (text), MMLongBench-Doc
2407.01523 + LongDocURL 2412.18424 + UniDoc-Bench + DocFinQA (docs), HourVideo + LV-Haystack + LongVALE (video).

DO:
 1. Broad hunt (WebSearch + HF hub + arXiv-listing + PapersWithCode-style leaderboards) for long-context
    datasets across AUDIO (priority), text, document, and omni/video modalities, 2024–2026. For the audio
    priority: specifically hunt for hour-scale, sparse-event / exhaustive-coverage / "which-never-happens" /
    temporal-localization-with-gold-spans benchmarks that are DOWNLOADABLE NOW.
 2. VERIFY EACH FROM SOURCE (the VoiceGiraffe discipline — a real paper is NOT a released dataset): is the data
    downloadable TODAY (check the actual repo/HF, not the paper's promise)? license? scale/duration? task
    family (aggregation/localization/multi-hop vs perception/transcription)? gold-evidence granularity? Is it a
    TRAINING set (contamination risk)? Does a composed panel (BM25/dense/reranker/IRCoT/full/thinking) even
    apply?
 3. MAP each surviving candidate to a lane's need + that lane's frozen-meta bars: does it revive a PARKED lane
    (esp. does anything give the hour-scale audio aggregation oracle-headroom that VoiceGiraffe would), or beat
    the ACTIVE lanes' current substrate (OOLONG for C1; LongDocURL for PIXLEDGER)?
 4. FABLE INVESTIGATION (required): dispatch a Fable agent (Agent subagent_type:claude, model:fable,
    run_in_background:false) with an INDEPENDENT copy of the question — its own web sweep + an adversarial
    red-team of your shortlist for the three traps: (i) "real paper, unreleased data" (VoiceGiraffe), (ii)
    "narrow/short regime" (the HASTE trap — minutes-scale re-anchor that only wins where the base is weak),
    (iii) "training-set contamination". Fable must return either a dataset you MISSED or an argued
    "exhaustive — nothing better exists" verdict. RECONCILE Fable's findings with yours; where you disagree,
    record both and the tie-breaker.
 5. VERDICT per lane: (a) a dataset that revives LEDGER/QRHEAD-A's hour-scale headline on RELEASED data → a
    proposed meta amendment (human ratifies; do NOT edit frozen metas yourself — propose in your log); (b) a
    better substrate for C1/PIXLEDGER → proposed amendment; (c) "exhaustive, nothing beats current" → state it
    with the search coverage that justifies "certain".
DELIVERABLES: research/design_notes/dataset_sweep_2026-07-07.md with a table [dataset × downloadable-now ×
scale/duration × task-family × gold-granularity × contamination × lane-served × VERDICT] + the reconciled
Fable findings; agent_logs/DS0.md footer with SPINE-DELTAS-PROPOSED + any meta-amendment proposals + a one-line
"CERTAIN / NOT-CERTAIN" answer with justification. Update the DS0 row + git commit. STOP. Do NOT edit frozen
metas, do NOT ingest the spine, no GPU.
```

### ── Q-G1x — QRHEAD-A G1 existence kill-check on released data (GPU-light; Q0-authorized side-probe) ──

```
You are the Q-G1x agent. GPU-SIGNOFF: <GRANTED|PENDING>. This is the Fable-authorized, TIME-BOXED,
INTERPRETABILITY-ONLY G1 existence kill-check (qrhead_a_frozen_meta.json → AUTHORIZED_cheap_side_probe_G1_
existence). It is NOT the funded beat-the-panel paper — log the outcome as an interpretability result.
PRECONDITION: a released substrate confirmed by DS0 (default = AudioMarathon 2510.07293, temporal-grounding
subset) + a NON-Qwen LALM that exposes attentions (default = Audio-Flamingo-3; MiMo-Audio-7B backup; verify
eager/output_attentions per target_LALM_recommendation_for_S1). READ FIRST: qrhead_a_frozen_meta.json
(AUTHORIZED_cheap_side_probe + kill_probe_bars_RATIFIED_CONDITIONAL G1 + released_substrate_findings);
agent_logs/DS0.md. Rig: fenhabbanis, ml env, check+hold .haste_gpu.lock, IPv4, detached+poll.
RUN ONLY G1: on >=20 dev items with gold evidence units, does a small head-set (top-1%) concentrate gold-span
attention mass >=3x the mean-all-heads mass AND does the wrong-query control drop it >=50% (relative)? The
wrong-query control is MANDATORY — without it this is not an existence test.
HARD-STOP AT G1: do NOT run G2/G4 on a <=5min substrate (proves nothing about the panel; courts the hard rule).
Outcome: heads exist (mechanism banked for the VG-release day; interpretability finding) OR no separation
(QRHEAD-A mechanism dead in audio → stop the release-watch on this lane). Fable on the leaf.
DELIVERABLES: results JSON + agent_logs/Q-G1x.md footer (EXISTS/ABSENT + SPINE-DELTAS-PROPOSED, logged as
interpretability). Update the Q-G1x row + git commit. STOP.
```

### ── LV0 — LEDGER-V de-risk & pre-registration (no GPU) ──
```
You are the LV0 agent for the BASED program (LEDGER-V = the NEW LEAD, opened 2026-07-07 after DS0 found the
verified-ledger method revivable on released video). Working dir: /home/andbu/Documents/autoresearch/BASED.
READ FIRST (only these): research/ORCHESTRATION.md §0–§3; research/design_notes/three_paths_program_2026-07-07.md
§0+§5 (the reallocation-2 DEC + EC-Bench pivot rung); research/ledger_v_frozen_meta.json (DRAFT); the LEDGER
section of research/path1.md (the method, ignore the audio benchmark); research/design_notes/
dataset_sweep_2026-07-07.md §4/§5 (EC-Bench + the caveats). This is the SCC/LEDGER verified-executable-ledger
method on video — reuse the mechanism, not the audio substrate.
GOAL: de-risk LEDGER-V on EC-Bench and FREEZE its bars. No GPU, no training.
DO:
 1. Data audit (the VoiceGiraffe discipline): confirm EC-Bench videos actually self-download (YouTube link-rot
    rate on a sample), gold [start,end] spans are released, and count the enum/count subset size + how many
    items permit zero/never-happens answers. Check LVBench-derived pretraining-exposure (QA is new; sample
    overlap). If download/spans fail, record the fallback (LVOmniBench; CoMET-Bench watch-list).
 2. Freeze the COMPOSED VIDEO PANEL (derisk_MUST_freeze): uniform-sampling VLM, keyframe selection, Video-RAG
    (2411.13093), full-context VLM, thinking-video-VLM eater, map-reduce, AND the ASR+caption text-RAG legs
    (BM25/dense/rerank/IRCoT) so the DEC1 retrieval panel is honored. Freeze the eater config + the LV_P01
    published comparator + the LV_P1 question-level threshold.
 3. Novelty firewall: position vs Video-RAG (caption-RAG, no verify/coverage/execution), DATE/TASS/T* (frame
    sampling/search), EC-Bench (benchmark), CoMET-Bench (unreleased), the SCC/LEDGER lineage. Write the
    "what is new" sentence. Pre-register the parser-trap answer (video event recognition needs the VLM).
 4. Discharge derisk_MUST_freeze_in_LV0; re-estimate P(clears §0) against source + the panel-ceiling. Set
    status FROZEN (bars→git commit→chmod 444) or BLOCKED.
 5. Self red-team + Fable go/no-go on PAPER-FEASIBLE (be honest about the LV_P1 video-extraction-fidelity wall —
    it is the same class that gates PIXLEDGER; the edge here is the cleaner counting target + the huge oracle gap).
DELIVERABLES: frozen ledger_v_frozen_meta.json; research/design_notes/ledger_v_derisk_2026-07-07.md;
agent_logs/LV0.md footer (PAPER-FEASIBLE + LV1a handoff: EC-Bench loader spec, the frozen panel, which VLM).
Update the LV0 row + git commit. STOP. Do not build LV1a.
```

### ── LV1a — LEDGER-V minimal probe harness (CPU-first) ──
```
You are the LV1a agent. PRECONDITION: LV0 PAPER-FEASIBLE: YES (read agent_logs/LV0.md). READ FIRST: that footer;
ledger_v_frozen_meta.json (FROZEN); reuse scripts/scc_core.py (verified-record + coverage + Python-aggregation).
GOAL: build ONLY what LV-P01 needs — EC-Bench loader (videos + gold spans + enum/count subset); the video event
ledger (per-segment verified event records → read-once coverage → Python enumeration/counting) with the
scc-style oracle round-trip test; the thinking-video-VLM EATER arm (mockable); and a ledger_v_verdict.py
MECE+ordered tree sha256-pinned to the FROZEN bars, self-tested. NOT the full video panel (LV1b). CPU
self-tests, mockable VLM calls; the actual VLM extraction is GPU (flagged for LV-P01). git commit.
DELIVERABLES: scripts + CPU tests green; agent_logs/LV1a.md footer with the LV-P01 GPU-RUN-CMD (--smoke first).
Update the LV1a row. STOP at the GPU gate.
```

### ── LV-P01 — LEDGER-V cheap kills: oracle + eater + extraction-fidelity (GPU-light) ──
```
You are the LV-P01 agent. GPU-SIGNOFF: <GRANTED|PENDING>. PRECONDITION: LV1a DONE. READ FIRST:
ledger_v_frozen_meta.json (FROZEN); agent_logs/LV1a.md. Rig: fenhabbanis, ml env, check+hold .haste_gpu.lock,
IPv4, detached+poll. RUN, first-kill-stops: LV_P01 oracle (gold-spans→Python count/enumerate; UPPER BOUND) →
LV_P01 eater (thinking-video-VLM absolute-residual: KILL iff oracle − max(panel) < 10pt — unlikely to fire given
EC-Bench's ~50pt gap) → LV_P1 extraction-fidelity (the method's OWN 7-8B VLM per-segment records: precision≥0.9
AND recall≥0.9 AND question-level — THE probable death). Fable on the leaf. DELIVERABLES: results JSON +
design_notes/ledger_v_result note; agent_logs/LV-P01.md footer: SURVIVED (→ unblocks LV1b) or KILLED +
SPINE-DELTAS-PROPOSED. Update the LV-P01 row. STOP. (LV1b heavy video panel + LV-RUN realized run follow the
PIXLEDGER B1/RUN pattern, built only on survival.)
```

### ── X-CONS — consolidation & spine staging (no GPU) ──

```
You are the X-CONS agent. Working dir: /home/andbu/Documents/autoresearch/BASED. READ FIRST: every
agent_logs/*.md HANDOFF footer; the three *_result_* design notes; ORCHESTRATION §2 status board + id counter;
the current spine tails (FINDINGS/OPEN_QUESTIONS/DECISIONS/JOURNAL).
GOAL: consolidate all lane verdicts into ONE staged spine update + a paper/merge recommendation. You are the
ONLY agent that assigns spine ids.
DO:
 1. Collect every SPINE-DELTAS-PROPOSED across logs; dedup semantically; assign final ids from the counter
    (F1…, O2…, DEC3…); write them as STAGED spine deltas (a patch block in agent_logs/X-CONS.md AND, if the
    human pre-authorized, into the spine files — otherwise leave staged for human ingest).
 2. Resolve the fallback ladder (design note §5): which lane cleared §0, if any? Is the MERGE path live
    (LEDGER + QRHEAD-A both passed)? If all died, upgrade the cross-modal audit paper.
 3. Fable FINAL review of the consolidated verdict + the paper recommendation (Agent model:fable).
 4. Write research/HANDOFF_PROMPT_2026-07-xx.md for the human: the decision, the staged spine deltas, the
    recommended paper(s)/venue, next-free ids.
DELIVERABLES: agent_logs/X-CONS.md; the human handoff; staged spine deltas. Update the X-CONS row + the id
counter (this is the one place it moves). STOP. Do NOT auto-ingest the spine unless the human's dispatch says so.
```

---

## 5. Spine-collection & inter-agent-communication strategy (summary)

- **Async message bus = append-only agent logs.** No two agents write the same file section, so parallel Wave-A
  and cross-lane runs never conflict. The next agent's first act is to read the upstream footer(s).
- **Contract = frozen metas.** Bars are set once (Wave A) and read-only after; verdict trees are code-bound to
  them, so no RUN agent can silently move a goalpost.
- **Single writer for the spine.** Agents only *propose* F/O/DEC deltas; X-CONS (or the human) is the sole
  id-assigner and stager → zero id collisions even with three lanes running.
- **Status board = the DAG.** Each agent edits only its own row; `BLOCKED` rows tell a dispatcher what is
  runnable. GPU rows stay BLOCKED until the human writes `GPU-SIGNOFF: GRANTED` into the RUN prompt.
- **Live concurrency (optional):** if two RUN agents run as live background agents simultaneously and one needs
  the other's artifact, use SendMessage to the agent id; default is sequential-with-handoff-logs (cheaper,
  token-safe).
- **Human checkpoints:** (a) after Wave A — ratify the three frozen metas + kill any BLOCKED lane; (b) the GPU
  gate before Wave C; (c) X-CONS spine ingest. Fable reviews at plan-time (done), each Wave-A go/no-go, each
  RUN verdict leaf, and X-CONS.
