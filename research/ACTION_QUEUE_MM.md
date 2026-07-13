# ACTION QUEUE — BASED-MM (compiled 2026-07-10)

*The explicit, gated action queue for the multimodal long-context methods program. Compiled from the
three plan-of-record research docs — `deep_research_result_multimodal_longcontext_methods_2026-07-08.md`
(D1–D6), `novel_methods_proposals_multimodal_longcontext_2026-07-09.md` (M1–M7),
`cache_then_search_multimodal_longcontext_2026-07-10.md` (M8 ICEBERG) — plus the reorg memo
(`REORG_2026-07-10.md`). This file is the **dispatch index**; `ORCHESTRATION_MM.md` remains the live
status board (agents update their own rows there). Global rules: `ORCHESTRATION.md §0` binds every
action below verbatim (frozen bars, commit-at-STOP, never push, never ingest the spine, GPU gating,
token hygiene, Fable at forks).*

**How the orchestrator uses this file.** Take the highest-priority action whose DEPENDS-ON is
satisfied AND whose AUTHORITY is green. AUTHORITY values: `GRANTED` = inside the standing
GPU-AUTONOMY scope recorded in `ORCHESTRATION_MM.md` (the D1 ladder + the shared D2/D3 G1 probe);
`HUMAN` = requires a new human sign-off (new-direction GPU or a strategic pick) — prepare, then STOP
and ask; `CPU-OK` = no GPU needed, but if it opens a NEW direction it still needs the human pick
first. Before any GPU action: bar frozen (git + chmod 444 + sha256 pin), cross-family review of
load-bearing bars (gpt-5.3-codex-high per the panel-model note), `.haste_gpu.lock` free, `ml` env,
IPv4 forced, run detached with checkpointing. Every action ends with: commit at STOP + board-row
update + HANDOFF footer.

---

## §A LIVE (no dispatch)

| ID | Action | Status |
|---|---|---|
| AQ-0 | **MM-D1-PROBE full 2×2 run** (821 pinned EC-Bench count trials; 5 cells; resilient harness w/ per-cell checkpoint) | Launched 2026-07-10 07:09; **COMPLETED + SCORED same day (~13:01) — see the board (`ORCHESTRATION_MM.md §1/Program state`) for the live thread**: effective N 505, best cell 0.539 (48fa_internvl), HUMAN band + family-switch fires, gate #3 with Fable in flight. AQ-1 is that thread. |

## §B ON PROBE LANDING (pre-authorized: the D1 ladder)

| ID | Action | Depends-on | Authority | Cost | Source |
|---|---|---|---|---|---|
| AQ-1 | **Score the 2×2 + Fable gate #3.** EVALUATOR scores RAW per-cell within-span recall on the download-complete subset; Fable applies the PRE-REGISTERED decision rule in `countledger_frozen_meta.json` (pin 8f5b28b3…) → GREENLIGHT / RESCOPE / SWITCH-FAMILY / KILL (middle band → HUMAN, per gate-1 MECE fix). Fold + repin `best_zero_train_cell` / `manifest_hash`. | AQ-0 lands | GRANTED | CPU only | board row MM-D1-PROBE; deep doc §3-D1.5 |
| AQ-2 | **Branch GREENLIGHT → MM-D1-SFT**: recall-first LoRA SFT of the ≤3B segment perceiver (UnAV-100 + DESED/AudioSet-Strong + synthetic composition; asymmetric omission-priced objective). **The held-out EC-Bench gold-span transfer test runs immediately after the first LoRA, BEFORE any pipeline build** (the OOD kill risk). | AQ-1 = GREENLIGHT | GRANTED (≤~20 GPU-h) | ≤20 GPU-h | deep doc §3-D1.1/.6; board row MM-D1-SFT |
| AQ-3 | **Branch KILL → MM-D2D3-G1**: shared audio head-existence probe on AudioMarathon — do query-conditioned retrieval heads in Qwen2.5-Omni-3B rank gold task-relevant spans AUC ≥ 0.75 with wrong-query AUC ≤ 0.55? One GPU-day; gates D2 + D3 + M3 (and informs M8-P1) at once. | AQ-1 = KILL | GRANTED | <1 GPU-day | deep doc §3-D2.5/§6.5; board row MM-D2D3-G1 |
| AQ-4 | **MM-D1-EVAL**: full panel eval vs frozen bars (i)/(ii)/(iii) — CG-AV-Counting headline (AV-Reasoner-7B Long-Acc bar = 22.30 re-encoded per MM0, NOT 35.8), EC-Bench count subset, caption+LRM / E2E-full / RAG / Frame / SnapKV / AV-Reasoner arms, wrong-query control mandatory. Any bar PASS → Fable verdict-leaf review + cross-family review BEFORE it is banked (a Claude-judged win is not a win). | AQ-2 done | GRANTED | ~2 GPU-days (+CG-AV ~100 GB download: run AQ-13a first) | deep doc §3-D1.4/.5; board row MM-D1-EVAL |
| AQ-5 | **Branch RESCOPE / SWITCH-FAMILY**: follow the frozen verdict tree — SWITCH-FAMILY = swap extractor family (InternVL3.5-8B), re-freeze affected pins, repeat the probe cell; RESCOPE (recall ≥ 0.85 zero-train) = the wall was sampling artifact → paper shrinks to system+analysis → return to HUMAN with the re-scoped framing. R1 family-switch ±0.03 band → HUMAN. | AQ-1 = RESCOPE/SWITCH | GRANTED for the probe repeat; HUMAN for the re-scoped paper | ≤1 GPU-day | `countledger_frozen_meta.json`; gate-2 ruling |

## §C PROBE PORTFOLIO (cheap kill-tests; each ≤1 GPU-day; run order = de-risk value)

All are NEW directions ⇒ AUTHORITY = HUMAN for GPU (and for opening the lane at all), except where a
branch above already covers them. Every probe: freeze its mini-bar first; result is reportable
regardless of outcome. Shared-cost notes matter — pick probes that gate several directions at once.

| ID | Probe | Kills/greenlights | Cost | Source |
|---|---|---|---|---|
| AQ-6 | **M1 collision probe**: frozen CLAP/SigLIP embeddings + D=8192 random features, zero-train — does the linear count readout reproduce gold counts ±10% on gold-span windows? Plus gate-on/off double-count rate on composed streams. | The M1 TALLYFLOW flagship (and the M1+M2+M6 system pick) | ~0.5 GPU-day | M-doc §2.1.5, §4.2 |
| AQ-7 | **M2 head-only training probe**: slot head on frozen 3B, UnAV-100-only training; within-span recall on held-out EC-Bench gold spans must move ≥ +0.10 over the frozen 0.488 floor. Uses AQ-0's result as its floor measurement. | M2 EXHAUST-SET (is the wall objective-shaped?) | ~1 GPU-day | M-doc §2.2.4 |
| AQ-8 | **M8-P1 AV attention census** (MMRetHead recipe ported to Qwen2.5-Omni; AudioMarathon spans + AV-NIAH needles; null-question + wrong-query controls; audio-sink check). KILL: audio top-5% of tokens < 50% of mass under query conditioning → M8 rescopes to video+AV or dies. **Citable standalone; also de-risks D2 and M3.** | M8 ICEBERG (Headline 1) + D2 + M3 | ~1 GPU-day | cache doc §4.6-P1 |
| AQ-9 | **M8-P2 oracle budget curves** incl. counting cells at budgets {0.5,1.5,5,15}% — AFTER the full-cache competence screen. Decides the coverage/SNIS leg: oracle top-k matching full cache on counting = dispersion story dead in AV. | M8 Headline 2b; the (e) leg | ~1 GPU-day | cache doc §4.6-P2 |
| AQ-10 | **M8-P3 representative fidelity under M-RoPE** (Quest bound tightness per modality; mean-key sinc loss; modality-pure vs mixed pages) and **M8-P4 recallable-vs-evicted quick check** (AudioMarathon RACE Q2-after-Q1 at matched budget). P4 is the D2-collision tiebreak — check D2/G1 results FIRST (cache doc risk 1). | M8 defaults + the D2-cannibalization question | ~0.5 GPU-day each | cache doc §4.6-P3/P4, §4.8-1 |
| AQ-11 | **M4 oracle-allocation probe** (100 CG-AV items: audio-only / video-only / 50-50 / oracle-modality at matched budget; oracle ≤ uniform +2 pts → M4 dead) and **M7 oracle-VOI probe** (compute true KL for 50 items × 20 segments; does top-VOI 20% restore ≥90% of full fidelity?). | M4 AV-ARBITER; M7 EARSHOT ceilings | ≤1 GPU-day each | M-doc §2.4.3, §2.7 |
| AQ-12 | **M5 encoder linear-probe** (CPU): does the frozen audio encoder linearly carry F0/speaker/emotion at 1 Hz pooling at all? Plus the D5 gold-attribute-augmented caption probe (if captions+attributes close the ER/SAR/SER gap, the connector story dies). | M5 PRISM / D5 | CPU-day | M-doc §2.5.3; deep doc §3-D5 |
| AQ-13 | **CPU/network prep (no GPU):** (a) CG-AV-Counting download-smoke (auto-gate, needs HF token) — prerequisite for AQ-4; (b) LVOmniBench (275 mp4) + AudioMarathon pulls; (c) pin installed `transformers` against the v5 Cache API surface; (d) pin down the "RotaryDelta" FLAG + Kamera camera-ready scope before any positioning-novelty sentence; (e) draft AV-NIAH splicing on the existing composition loaders. (a) is GRANTED (D1 ladder prep); (b)–(e) are M8 prep → HUMAN pick first. | Unblocks AQ-4 / M8 week-1 | network/CPU | deep doc §6.2; cache doc §8.4–5 |

## §D HUMAN DECISION QUEUE (no agent may take these; prepare-then-STOP)

| ID | Decision | Prepared material |
|---|---|---|
| H-1 | **Ingest the staged phase-1 spine block** (F1–F6 / O2–O4 / DEC3–DEC5) — ready-to-paste in `agent_logs/X-CONS.md §2`; cross-family review of the staged findings still outstanding (they are `[CONFIRMED-INTERNAL]`). Ingesting re-baselines the id counters (MM ids reserved from F7/O5/DEC6 either way). | X-CONS §2; ORCHESTRATION_MM §3 |
| H-2 | **Audit-paper go/no-go + timing** ("The Panel Is the Ceiling"; analysis-track). Note D-R2: its text section cites HASTE + the annex, never restates. | `design_notes/panel_is_the_ceiling_proposal_2026-07-06.md`, `..._draft_outline_2026-07-07.md` |
| H-3 | **DECIDED 2026-07-13 → (c) M8 / LVOmniBench lane** (after D1 DONE + the de-risk pair: M1-alive SPLIT [static DEAD / query-conditioned ALIVE], cross-family red-team convergence). Reframed as DISCRIMINATION/option-scoring + hypothesis-conditioned AV RELATIONAL TEMPORAL-JOIN retrieval on Qwen2.5-Omni-7B. **A1 prior-art pass DONE** (`design_notes/derisk_pair_results_2026-07-12.md §5`): lane SURVIVES with a sharpened novelty (first-class query-conditioned AUDIO path + relational temporal join); **video-SALMONN S (2510.11129) is now a MANDATORY 7-8B baseline** (its prompt-dependent reader is flat + bypasses audio; the handoff's "unclaimed AV-cache" is refuted). Next = A2 data prep → A3 build+CPU-test the oracle-join ceiling harness → A4 freeze → A5/A6 GPU ceiling probe (beat/no-beat before training). Options (a)/(b)/(d) shelved. | design_notes/derisk_pair_results_2026-07-12.md §4-5; this queue §C (AQ-8/AQ-9/AQ-13b) |
| H-4 | **Ratify the 2026-07-10 reorg** (REORG_2026-07-10.md D-R1…D-R6) and assign it a DEC id at next spine ingest. Includes confirming the annex placement in the AAAI paper repo. | `REORG_2026-07-10.md`; annex README |
| H-5 | **`based-wiki/` tracking**: currently a plain untracked directory inside BASED (no .git). Track in git, or leave untracked by policy? | — |

## §E Standing protocol (by reference)

`ORCHESTRATION.md §0` (global agent rules) + `ORCHESTRATION_MM.md §2` (Fable review cadence: gate #3
is next) + `HASTE_V2_RESEARCH_METHOD.md` (methodology). Non-negotiables inherited by every action
above: pre-registered frozen bars before runs; oracle gates; paired-bootstrap/McNemar; **wrong-query
controls on anything claiming query-awareness** (the F36/O13 lesson); full-cache/full-context
competence screens before crediting a selection method; cross-family review before believing any
Claude-judged positive; one GPU job via `.haste_gpu.lock`; commit at STOP; never push; never ingest
the spine; never move a frozen bar.

## §F Code (built 2026-07-10 — CPU cores COMPLETE + self-tested; GPU/data halves gated)

**Full map + interfaces + fixture-limit notes: `CODE_MAP_MM.md`.** One-command validation:
`cd scripts && /home/andbu/miniconda3/envs/ml/bin/python test_mm_cpu.py` (12/12 pass, ~80 s,
GPU-job-polite). DRAFT bars per probe: `mm_probe_bars_DRAFT.json` (freeze at dispatch).

| Action | Code |
|---|---|
| AQ-3 / G1 | `scripts/mm_census.py::g1_head_existence_gate` (+ gated `extract_attn_qwen_omni`) |
| AQ-6 | `scripts/tallyflow.py --collision-probe` (synthetic arm done; real embeddings gated) |
| AQ-7 | `scripts/exhaust_set.py` (SlotHead + asymmetric set loss + count calibration) |
| AQ-8 / P1 | `scripts/mm_census.py` (census + kill-condition evaluator; extractor gated) |
| AQ-9 / P2 | `scripts/iceberg_probes.py` (oracle curves + competence screen + dispersion signature) |
| AQ-10 / P3+P4 | `scripts/iceberg_probes.py` (sinc/bound-tightness; recallable-vs-evicted) |
| AQ-11a | `scripts/av_arbiter.py::oracle_allocation_probe` |
| AQ-11b | `scripts/earshot_voi.py` (oracle VOI + ceiling gate + fold-into-D2 check) |
| AQ-12 | `scripts/prism_probe.py` (layer probes + D5 caption scaffold) |
| M3 gate | `scripts/scout_scanner.py` (O(T) scanner; doc gate PASSES on the smooth fixture) |
| D2 | `scripts/query_keep.py` (retention policy + arms + Pareto + validity check) |
| M8 core | `scripts/iceberg_cache.py` (paged lossless store; 100%-budget acceptance test green) |
| M6 substrate | `scripts/forge_compose.py` (exact-gold composer + UCB1 curriculum + losses) |
