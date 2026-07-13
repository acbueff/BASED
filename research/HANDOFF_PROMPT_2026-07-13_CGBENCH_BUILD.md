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

**Honest state (read retro §4):** the win is THIN and CONTINGENT (reader-competence 0.51-0.68 caps a
+0.10-0.28 ceiling; the join must recover the missed co-occurrence clues). The ≤9B reader/retrieval
boundary has now recurred across 4 cells (SCC/D1/LVOmniBench + CG-Bench-to-its-edge). The build is the
best available shot AND the tension with the "no boundary paper" mandate is real — force the human to weigh
it, don't bury it.

---
## 2. THE IMMEDIATE RESUME ACTION — read the in-flight kill-gate, then branch
**IN-FLIGHT at handoff:** the relational-join kill-gate is RUNNING
(`scripts/cgbench_retrieval_saturation.py --join-killgate --n 120` → `research/cgbench_join_killgate.json`).
It was launched at session end and may still be running (re-arm the watch: it's not survived across the
session boundary). It measures: does the join (CLIP×CLAP co-occurrence) recall@5 of the gold clue BEAT the
best single-modality retriever (CLIP 0.375) at matched top-5 budget, AND recover some of the ~52%
per-modality-union misses?

**FIRST: read `research/cgbench_join_killgate.json` (or re-run the command if it died). Then branch:**

- **`JOIN_GO`** (join recall@5 ≥ 0.375+0.05 AND recovers union-misses) → the join has a measured edge →
  **proceed to the FULL build**, cheap-kill-first, in this order:
  1. **Cross-family review the CG-Bench bars FIRST** (they are DRAFT + un-reviewed: T_competent=0.55,
     T_sat/T_room, the kill-gate margin — see retro §3). Freeze the eval bar (git+chmod444+sha256) only
     after review. Use `gpt-5.3-codex-high` per the panel-model note.
  2. **Build the full query-conditioned AV relational-join retriever**: per (question, answer-hypothesis)
     retrieve joined windows (audio+visual co-occurrence / before-after / overlap), feed top-k joined
     clips + timestamps to the Qwen2.5-Omni-7B Thinker, score the MC options. Reuse the primitives in
     `lvomni_ceiling.py` + `cgbench_retrieval_saturation.py` (CLIP/CLAP sims, frame/audio extraction,
     `_score_mc_letters`). CPU-build + self-test, then GPU-smoke (the M5 lesson — env bugs live here).
  3. **The eval that decides the mandate**: CG-Bench (clue-grounded → white-box retrieval-recall) answer
     accuracy, method vs the FULL panel (BM25+dense+reranker+IRCoT+full-context) + CLIP-frame + CLAP-audio
     **+ video-SALMONN S (the 7-8B incumbent, A1 — the HARDER bar, so far untouched)**. Beat them all on a
     paired test = the method-win. Surface the beat before the big spend.
- **`JOIN_KILL`** (join ≈ per-modality) → no method edge on CG-Bench → **STOP the build; return to the
  human with a re-decision** (this is a mandate-vs-evidence fork — present it, don't pick unilaterally):
  (a) **consolidate the boundary** (the ≤9B reader/retrieval wall across SCC/D1/LVOmniBench + CG-Bench
  mapped to its exact edge — a rigorous paper, but the boundary the mandate refuses → the mandate itself
  is on the table); (b) **scale-reframe** (Qwen3-Omni-30B reader, where competence-given-clue is higher →
  a wider localization margin; needs a DEC1 charter amendment; the red-team called scale weak); (c) a
  **structurally-different method class** (the mandate said modality/scale negotiable — retrieval-over-
  long-video may be exhausted; e.g., the query-conditioned discriminative-scoring reframe the red-team
  proposed, or something outside retrieval entirely).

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
**One-line orientation:** CG-Bench is the first cell where a 7B reader is competent given the right
evidence, but the win narrowed to a thin relational-join bet; a kill-gate is IN-FLIGHT. Read its verdict —
`JOIN_GO` → cross-family-review the DRAFT bars, build the full AV relational-join retriever, eval vs the
panel **+ video-SALMONN S**; `JOIN_KILL` → stop and put the mandate-vs-evidence choice (build is exhausted /
boundary paper / scale-reframe / new method class) to the human. Cheap-kill-first; freeze bars; GPU-smoke;
don't bury the honest tension that the boundary keeps recurring.
