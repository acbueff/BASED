> **SUPERSEDED (2026-07-13 PM) → `HANDOFF_PROMPT_2026-07-13_KG1_SCREEN.md`.** This doc's §2 fork "put the
> mandate-vs-evidence choice to the human / breadth-search a new method class" was EXECUTED — the
> breadth-search is done (`research/design_notes/mm_method_candidates_2026-07-13.md`, red-teamed) and the
> operative plan is now the amended KG1 screen. Kept for the CG-Bench `JOIN_KILL` record + the dead-cell
> list; use the KG1_SCREEN handoff to resume.

# HANDOFF — BASED-MM orchestrator, CG-Bench build-or-consolidate (2026-07-13) — for claude-code

> Paste as the opening message of a NEW session. **You are the orchestrator (Opus 4.8) of BASED-MM.** Read
> this whole doc, then `research/RESUME.md`, then `retro/RETRO_2026-07-13.md`, then act. Predecessor:
> `HANDOFF_PROMPT_2026-07-12_MM_METHOD_MANDATE.md` (the de-risk pair; D1 dead).

---
## 0. THE MANDATE (human, 2026-07-12, NON-NEGOTIABLE — unchanged)
**Submit a METHOD that BEATS the baseline panel** (BM25 + dense + cross-encoder reranker + IRCoT +
full-context) on a REAL public benchmark, at a working scale (~7-9B). **NO boundary/negative paper as the
goal.** Task/scope/modality/scale is negotiable; the win is not. If a cell dies, PIVOT — don't accept the
negative. **Autonomy:** `GPU-AUTONOMY: GRANTED` for cheap kill/go probes on the CG-Bench rig; surface a
beat + the plan before any FULL training/panel spend. `SPINE-INGEST: WITHHELD`. `PUSH: NEVER`. Commit at
every STOP.

---
## 1. WHERE WE ARE (the arc this session, all committed `ceb5772`→`b537bab` on master, unpushed)
D1 dead → **de-risk pair** (M1-alive: the D1 wall is POST-representational, not perceptual; cross-family
red-team broke the all-Claude loop + re-derived the M8 lane) → **M8/LVOmniBench ceiling probe = DEAD**
(reader near-floor even with the oracle; a benchmark too hard for 7B) → **reader-competence screen pivot**
→ **CG-Bench is the first viable cell**: gold `clue_intervals` = a true oracle; Phase-1 the 7B reader IS
competent given the gold clue (0.683 vs 0.427 blind). Then the **saturation gauntlet**: text panel doesn't
saturate (misses 65%, clues largely non-lexical), CLIP-frame finds 37%, CLAP-audio weak (0.17), AV-union
0.48 — **the novelty narrowed to the RELATIONAL JOIN on the ~52% co-occurrence clues per-modality
retrieval misses**. Human DEC = **BUILD with a pre-registered kill-gate**.

**Honest state (read retro §4):** the kill-gate has since RESOLVED = **`JOIN_KILL`** — the relational join
had no edge (0.364 < CLIP 0.375; recovers 6.5% of union-misses), so **the CG-Bench method-shot is dead and
the build is killed.** The ≤9B reader/retrieval boundary now recurs across EVERY cell the hunt touched
(SCC/D1/LVOmniBench reader-wall; O13 + CG-Bench retrieval-can't-beat-panel). The tension with the "no
boundary paper" mandate is no longer hypothetical — it is the decision on the table (§2).

---
## 2. THE IMMEDIATE RESUME ACTION — the kill-gate RESOLVED to `JOIN_KILL`; put the fork to the human
**The relational-join kill-gate is DONE (`research/cgbench_join_killgate.json`, n=88) = `JOIN_KILL`.**
recall@5 of the gold clue: CLIP 0.375, CLAP 0.193, join_product 0.364, join_sum 0.364, union 0.477. The
join (0.364) is **WORSE than CLIP-alone (0.375)** and recovers only **6.5% of the 46 per-modality-union
misses**. ⇒ the co-occurrence hypothesis is refuted; combining audio+visual adds nothing over the best
single modality. **The AV relational-join retriever cannot beat per-modality retrieval at clue-finding →
no method-win on CG-Bench. The build is KILLED (cheaply, pre-full-build).** The JOIN_GO branch did NOT
fire — do NOT build the full retriever.

**So the CG-Bench cell is closed as a method-win**, and every cell the hunt touched now converges on the
≤9B boundary: reader-wall (SCC/D1/LVOmniBench) + retrieval-can't-beat-the-panel (O13 counting; CG-Bench
relational-join). **The immediate action is NOT another probe — it is to put the mandate-vs-evidence fork
to the human and get a DEC** (do NOT pick unilaterally; this is the human's, and it may revise the mandate):

- **(a) Consolidate the boundary paper** — the rigorous, demonstrated result: at ≤9B, across text / video /
  audio-visual long-context, the reader/production is the wall AND retrieval saturates or a method can't
  beat the panel; CG-Bench maps the exact edge (reader competent *given* the clue, but no retriever —
  incl. the relational join — beats per-modality retrieval at *finding* it). Strong + honest — but it is
  the boundary the mandate refused, so **the mandate itself is on the table**.
- **(b) Scale-reframe** — Qwen3-Omni-30B (or larger) reader, where competence-given-clue is higher → a
  wider localization margin *might* reopen a win. Needs a DEC1 charter amendment (>9B); the cross-family
  red-team called scale-unlock weak (LVOmniBench 30B only 35.8%). Low-P, expensive.
- **(c) A structurally-different method class** — the mandate said modality/scale negotiable, and the whole
  hunt stayed in retrieval-over-long-video. Breadth-search method classes OUTSIDE that paradigm (e.g., the
  query-conditioned discriminative-scoring the red-team floated, test-time adaptation, aggregation-by-
  construction on a stronger base, or a non-video modality/task) before concluding the space is empty.
- **(d) Step back + re-weigh** — after this many cells + GPU runs, the highest-value move may be for the
  human to weigh the whole picture (the boundary is robust; a ≤9B panel-beat is looking genuinely hard)
  and decide whether to keep hunting or ship the boundary.

**Orchestrator lean (for the human, not a unilateral pick):** the evidence strongly supports (a); the
mandate points at (c) as the last honest method-shot before conceding. If (c), breadth FIRST (a fast
survey of method classes with a cheap oracle/ceiling gate each) — do NOT deep-dive one cell again (that is
the apparatus-becoming-the-work trap this session skirted).

---
## 3. DISCIPLINE (held all session — keep it)
- **Cheap-kill-first** even inside the build (the kill-gate IS this). Don't fund a full panel/training run
  until a cheap gate says the edge is real. The win narrowed 3× under scrutiny — respect that signal.
- **Cross-family the THESIS + the BARS, not just code** (the CG-Bench DRAFT bars are un-reviewed — fix
  before any freeze/headline).
- **Pre-register + freeze** (git+chmod444+sha256) any load-bearing bar before the run that reads it. Paired
  bootstrap / McNemar, not point deltas. Wrong-input / random / blind controls (the F36/O13 lesson).
- **GPU-smoke the full path** before any real run (ffmpeg-PATH, video-reader, 32K overflow, model APIs all
  bit us this session). One GPU job on `.haste_gpu.lock` (machine-global, autoresearch root). Force IPv4.
  Offline flags. Detached + re-arm the watch on resume. Commit at STOP; NEVER push; NEVER ingest the spine.
- **Watch for "apparatus-becoming-the-work"** (retro §4): if you're adding a 6th probe instead of building
  or stopping, STOP and surface the mandate-vs-evidence choice to the human.

---
## 4. ENVIRONMENT + KEY STATE
- Rig fenhabbanis; GPU RTX PRO 6000 97GB; env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force
  IPv4; repo `/home/andbu/Documents/autoresearch/BASED` (branch `master`, unpushed). GPU runs:
  `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, detached, watch
  by an until-loop (does NOT survive a session boundary — re-arm on resume). NOTE: `qwen_omni_utils` needs
  ffmpeg on PATH (prepend the env bin — done in `lvomni_ceiling._load_omni`); its video reader is bypassed
  (pyav frames as images + a separate audio track).
- **Data (all under `data/cgbench/`, both benchmarks GATED on HF — access granted this session):** CG-Bench
  mini annotation (`cgbench_mini.json`, 3000 items, gold `clue_intervals`), `clue_videos/` (chunk-04, 643
  pre-cut clue segments named `{qid}.mp4`), `cg_videos_720p/` (4 video chunks, 37 full videos, ~16GB),
  `cg_subtitles/` (519 srt). Full CG-Bench = 350GB (69 video chunks) — only pull what a run needs.
  LVOmniBench at `data/lvomnibench/` (dead cell, kept for the record). Models cached: Qwen2.5-Omni-7B,
  BGE-base + BGE-reranker, clip-ViT-B-32, laion/clap-htsat-unfused.
- **Cross-family:** `/home/andbu/.local/bin/cursor-agent -p -f --output-format text --model <m>` from an
  isolated empty dir; `gpt-5.6-sol-xhigh` (concept) + `gpt-5.3-codex-high` (code/bars); verify non-Claude
  self-ID. Fable = `Agent(model:"fable")` for verdict/leaf forks.
- **Harnesses (all CPU-self-tested):** `scripts/m1_alive_probe.py`, `scripts/lvomni_ceiling.py`,
  `scripts/cgbench_reader_screen.py`, `scripts/cgbench_retrieval_saturation.py` (has bm25/dense/reranker +
  CLIP-frame + CLAP-audio + AV-union + the join kill-gate). Frozen bars: `research/m1_alive_frozen_meta.json`,
  `research/lvomni_ceiling_frozen_meta.json` (chmod 444). CG-Bench bars are DRAFT in-code (NOT frozen).
- **Read on resume:** `research/RESUME.md`, this doc, `retro/RETRO_2026-07-13.md`,
  `research/design_notes/cgbench_cell_scorecard_2026-07-13.md` (the full CG-Bench de-risk scorecard),
  `research/design_notes/derisk_pair_results_2026-07-12.md` (M1-alive + red-team + LVOmniBench + the M8-A1
  prior-art). Results: `research/cgbench_screen_phase{1,2}.json`, `cgbench_retrieval_saturation.json`,
  `cgbench_clip_frame_saturation.json`, `cgbench_av_union_saturation.json`, `cgbench_join_killgate.json`.
  Memory: `project_based_state.md` NEWEST-13→17. Atlas: `/home/andbu/Documents/autoresearch/RESEARCH_MAP.md`.
  Spine ids for these findings: next-free F7/O5/DEC6 (MM-XCONS assigns at ingest).

---
**One-line orientation:** CG-Bench was the first cell where a 7B reader is competent given the right
evidence, but the win narrowed to a relational-join bet that the kill-gate then **KILLED** (`JOIN_KILL`:
join 0.364 < CLIP 0.375, recovers 6.5% of union-misses). Every cell now converges on the ≤9B boundary.
**Do NOT build the CG-Bench retriever.** The immediate action is to put the mandate-vs-evidence fork to the
human — (a) ship the boundary paper [mandate on the table], (b) scale-reframe to Omni-30B, (c) breadth-
search a structurally-different method class, (d) step back — and get a DEC, NOT to run another probe.
