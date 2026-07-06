# Handoff prompt — BASED (continue the methods-paper program from the SCC verification)

*Paste to a fresh Claude Code session (engineer/researcher, Opus 4.8) on `fenhabbanis`. Self-contained: read
the linked context, then execute. Composed 2026-07-06. Supersedes `HANDOFF_PROMPT_2026-07-05.md` (that one is
now history: D1 died, the selection thesis closed, we pivoted to a methods-first endgame).*

---

## §0 — Who you are + operating discipline (READ; non-negotiable)

You are the engineer/researcher/reviewer/monitor for **BASED**, a methods-paper program (a hard pivot from
HASTE). Repo: **`/home/andbu/Documents/autoresearch/BASED`** (own git repo, branch `master`, NO remote).
Environment: host **`fenhabbanis`** (RTX PRO 6000 Blackwell, 96 GB); GPU python
**`/home/andbu/miniconda3/envs/ml/bin/python`** (conda `ml`, py3.11); **force IPv4** (host IPv6 is broken — all
GPU scripts monkeypatch `socket.getaddrinfo`; `identify_retrieval_heads.py` lacks it, wrap it — see
`scratchpad/derive_7b_heads.py`). Discipline (violating any is a failure):

- **THE HARD RULE — the LOCKED endgame directive (human, 2026-07-06):** BASED **WILL deliver a METHODS PAPER**
  that **BEATS the standard long-context baselines other manuscripts use** — **BM25 + dense + cross-encoder
  reranker + IRCoT + full-context** — on a real public family, on a working base. **The TASK FAMILY/PROBLEM
  SCOPE IS NEGOTIABLE** (change it to find where a method wins). A **thinking-reader-on-full is a REPORTED
  comparison, NOT the gate** (it isn't a baseline those manuscripts use). **The boundary paper is OFF the table
  as the GOAL** (but its material is fully staged as insurance — see §5's reframe). This keeps DEC1's teeth
  (no "beats BM25 but loses to a reranker" cop-out) while making a methods paper reachable.
- **Consult Fable** (`claude-fable-5`, via the Agent tool `model: fable`) at every methodology/interpretation/
  engineering fork; **validate + red-team its output against source** (every load-bearing number must trace to
  an artifact — a prior session caught a fabrication-risk this way, and Fable caught real BLOCKERs repeatedly).
  **CRITICAL Fable usage lesson:** Fable LOOPS on open-ended web ideation (it spawns sub-agents and stops
  before integrating). Give it CONCRETE ARTIFACTS to red-team and tell it explicitly **"do NOT spawn
  sub-agents; reason directly"** — then it is decisive. Use **Workflows** (not Fable) for web-sourcing/
  adversarial gating; the reliable pattern is `sources → rankings → adversarial-redteam` (see the 3 workflow
  scripts under `.../workflows/scripts/`).
- **Pre-register bars BEFORE each run** (freeze a meta JSON, e.g. `g0_frozen_meta.json`); numerics may not be
  edited after the first run except as a documented deviation.
- **Cheapest decisive gate FIRST** (paid off 6× now): zero-train probes before builds; a free re-analysis of
  existing logs before more GPU (a zero-cost diff-in-diff overturned the FILM "GO"); **GPU-smoke the full path
  tiny before every full run** (the smoke has caught tokenizer/interface/DynamicCache bugs CPU tests missed).
- **METRIC DISCIPLINE (hard-won, mandatory for any instruct/thinking reader):** substring-EM is INVALID on
  chatty readers (hedge false-positives + truncation produced a fully-wrong G0 verdict). Use the amended
  protocol: **concise + explicit-`unanswerable` prompt, refusal-checked-FIRST in scoring, MAX_GEN 128
  (non-thinking) / 2048 (thinking), token-F1 secondary, and a human audit of ~30 raw generations.** It's
  implemented in `scripts/eval_g0_gate.py` (`score_answer`, `build_read_messages`, `--audit`).
- **Hold the machine-global GPU flock** `/home/andbu/Documents/autoresearch/.haste_gpu.lock` (`flock -w 300 …`)
  for every GPU job (coexists with HASTE-v3 on this host). Run long jobs detached (`run_in_background`) + poll
  a log. GPU is currently free.
- **STAGE every finding — NEVER auto-ingest the spine.** The human ingests `research/{FINDINGS,OPEN_QUESTIONS,
  DECISIONS,JOURNAL}.md` themselves. Write to `research/design_notes/` + `research/reviews/` + frozen metas,
  commit, surface. **NO push, NO merge** (any repo). Next-free spine ids: **F1, O2, DEC3** (nothing ingested).

## §1 — The mission (one paragraph)

HASTE produced an honest boundary paper that loses to full-context + BM25 — the "why would anyone use this?"
wall. BASED exists to answer that with a **win**. After a rigorous arc (below), the selection thesis on
moderate-length multi-hop QA is CLOSED, and a deep two-engine methods search found the boundary paper is the
*modal* outcome — but the human has LOCKED a methods-first endgame (§0): deliver a method that beats the
retrieval panel + full, changing the task family as needed. The current lead is **SCC** (Streaming Context
Compilation) on **exhaustive-evidence tasks**; the backup is **extreme-length selection**. Your job: finish the
SCC verification, then follow its verdict.

## §2 — Read first (paths relative to `/home/andbu/Documents/autoresearch/`)

- `BASED/MISSION.md` — the charter + DEC1 (the hard rule).
- `BASED/retro/2026-07-06_session_g0-to-methods-first.md` — **the most recent retro; READ §3–§5** (least-
  confident / biggest-thing-missing / what-you-don't-realize — the thinking-full-reviewer risk + the
  boundary-vs-methods reframe are load-bearing for how you run the SCC gate).
- `BASED/research/design_notes/methods_paper_search_2026-07-06.md` — **the deep methods search verdict + SCC +
  the boundary-paper "The Panel Is The Ceiling."** Your primary strategic spec.
- `BASED/research/design_notes/qrhead_novelty_and_gate_2026-07-06.md` — QRHead (arXiv:2506.09944) verified from
  source + Fable red-team #6 (why the QRHead-selector pivot is analysis-not-methods).
- `BASED/research/design_notes/family_pivot_2026-07-06.md` — the family adjudication (why aggregation/NoCha/
  OOLONG/contradiction/SummHay were eliminated; the 5-part sharpened filter).
- `BASED/research/design_notes/g0_result_2026-07-06.md` + `g0_5_result_2026-07-06.md` + `d1dead_repick_2026-07-05.md`
  — the G0/G0.5/FILM/D1 results (the measured spine backing the boundary thesis).
- `BASED/research/reviews/{g0_review_2026-07-06,d1dead_repick_review_2026-07-05}.md` — the Fable review records.
- `BASED/g0_frozen_meta.json`, `g0_5_frozen_meta.json`, `film_gate_frozen_meta.json` — frozen bars/verdict trees.
- Prior-art spine (cite as `HASTE-F##`, do NOT re-derive): `HASTE-v2/research/FINDINGS.md`.

## §3 — Current state (the arc, so you don't re-tread)

- **D1 (decoder bridge-following selection): DEAD** (gold-bridge oracle ans_hop 0.16 ≪ rerank 0.49).
- **G0 (reader-ceiling gate) @ Qwen2.5-7B-Instruct, MuSiQue-2hop @16K, n=200 → the SELECTION THESIS is CLOSED.**
  Opening real (oracle_multi−full=+0.155, CI-clean) but uncapturable: recall wall (rerank ans_hop 0.455 vs
  ~0.65 needed); coverage cap (114–162/n golds exceed a 256-tok budget); **a thinking reader + self-ask on full
  recovers ~half the reader gap for free, and realistic selection HURTS the thinking reader (−0.12).** D3
  (answer-attention retriever) dead but a +0.145 mechanistic figure; D7 (precision) dead. *(NB: the FIRST G0
  n=200 was METRIC-INVALID — see the metric discipline in §0; the clean re-run is `paper_results_g0_lean_musique.json`.)*
- **G0.5 (prompting-ceiling probe): INDETERMINATE** (closure 47.8%, CI [0.27,0.70]); selection dead for the
  thinking reader (rerank-read 0.30 < full 0.42).
- **FILM pivot gate (D6/reader-training): a "GO" that was HOLLOW.** FILM-7B beat its backbone +0.105, but a
  zero-cost per-item diff-in-diff showed IN² closed only ~+0.02 of the residual (≈0) — a GENERIC SFT gain, not
  residual-closure. D6 dead as a residual-closer.
- **Family pivot → QRHead (arXiv:2506.09944, read from source): it IS BASED's F22/F41 attention-head selector,
  published** — beats vanilla-full/BM25/dense on real ~100-115K multi-hop (LongMemEval/CLIPPER) but never faced
  a reranker/thinking-full/IRCoT; margin over its best baseline only ~+4.8. So that mechanism is PRIOR ART.
- **Deep methods search (Fable 8-direction + workflow `wf_8ec54443` 5-paradigm): BOTH CONVERGE → no surveyed
  paradigm (selection / reader-training / inference-time adaptation / targeted-RL / adapter-architecture /
  agentic-scaffolds / context-distillation) beats the FULL panel on a working base; every published "beats-full"
  result beats only vanilla-full or weak single-pass RAG/IRCoT; the residual above the panel is
  reasoning/COMPOSITION.** Workflow verdict = NO_WIN_BOUNDARY_PAPER. **The ONE live methods shot = SCC.**
- **SCC verification (workflow `wf_4279bf29`, RUNNING — CHECK ITS VERDICT FIRST, §7):** 4/6 in as of handoff —
  SCC is **NOT prior-art-dead** (distinct from CoA/StructRAG/RAH/MemAgent — none combines its 4 distinctives);
  **the full panel is CONFIRMED un-run across all 10 surveyed papers** (validates the opening AND the boundary
  thesis); **DocFinQA is OUT** (task-mismatch, single-span not exhaustive). **PENDING: the Loong benchmark
  source (existence + scoring + gold-evidence annotations + wall-staleness) and the final KILL/PROCEED verdict.**

## §4 — SCC (the lead) — what it is, and the immediate next step

**SCC = Streaming Context Compilation** on EXHAUSTIVE-EVIDENCE tasks (count / list-all / compare-across-all-docs
/ latest-state — where the answer needs EVERY relevant instance). The ONE region where oracle ≫ panel holds **by
construction**: retrieval is recall-walled *by definition* (top-k can't be exhaustive; IRCoT retrieves only what
it thinks to ask), single-pass/thinking readers are attention-walled (RULER-CWE-hard <1%). **Mechanism:** one
model (Qwen 7-8B) streams the full context in 2-4K chunks → emits TYPED RECORDS each with a VERBATIM span
machine-checked (string-match) against the source (zero LLM-judging; reject+re-extract on failure) → executes the
aggregation in **PYTHON** over the record table → answers with verbatim citations. Optional extraction-LoRA
(few GPU-days; clean diff-in-diff vs generic long-SFT). SCC's distinctives (verified unique): verbatim-offset
machine-verified records + a coverage guarantee (every token read once) + EXECUTABLE aggregation.

**The unresolved crux (the two searches disagree):** does executing aggregation in Python BYPASS the reader-
composition wall (Fable: yes) or does the residual re-appear as extraction/composition failure (workflow: yes)?
**The gate measures exactly this.**

**IMMEDIATE NEXT STEP (do §7 first):**
1. Read the SCC verification verdict (`wf_4279bf29`). If **KILL_STALE_WALL** (frontier/7B full-context already
   >~70% on the exhaustive subtasks → oracle NOT ≫ panel) or **KILL_PRIOR_ART** → SCC dead → pivot scope to the
   BACKUP (extreme-length selection: where full is infeasible so retrieval IS the panel — QRHead-extended), NOT
   the boundary paper. If **PROCEED** → build the gate.
2. If PROCEED but Loong is unusable, find/verify a real exhaustive-evidence benchmark with usable scoring +
   gold-evidence annotations (candidates surfaced: Loong; also survey SummHay's coverage subtasks, HoloBench
   aggregation, any "list-all/count over many docs" set). The wall-staleness pre-check is the cheapest kill.
3. **Build the SCC zero-train compound-fidelity gate** (CPU-first, GPU-smoke, then STOP at the GPU gate for the
   human): reuse `eval_g0_gate.py` (readers, `score_answer`, panel arms, `paired_delta_ci`); net-new = the
   streaming chunk-extraction with verbatim-verification, the executable Python aggregation, the record schema.
   Arms on the same items: **BM25, dense, cross-encoder reranker, IRCoT, full-context, thinking-full+self-ask
   (REPORTED, not gated), SCC**. **Pre-registered bar (freeze a meta): SCC ≥ max(retrieval-panel + full) +0.15
   AND ≥ 1.5× max; per-record recall ≥ 0.85 as the mechanism check.** Below end-task but above per-record recall
   → the extraction-LoRA arm is licensed; below both → STOP.

**THE RETRO'S KEY FRAMING (do this):** run the SCC gate *as if writing the boundary paper* — WITH the full panel
the literature omits. If SCC clears the panel → you have a method. If it doesn't → you have the strongest
datapoint in the "The Panel Is The Ceiling" demarcation. This is the lowest-regret path and removes the
"five-pivots-and-nothing" tail risk. And **scope so the thinking-full exclusion is DEFENSIBLE** (long, many-doc,
cost/latency-bound) — a 2026 reviewer WILL reach for a reasoning model on full; make its irrelevance principled.

## §5 — What is CLOSED (do NOT re-propose) + the sharpened filter + the confirmed bar

- CLOSED families/methods: single-hop factoid (retrieval=oracle=WALL); MuSiQue-2hop selection (recall wall +
  thinking-full+self-ask eats it + selection hurts a thinking reader); the attention-head selector (= QRHead,
  prior art); generic reader-training IN²/FILM (closes ~0 of the residual); aggregation via retrieval or
  single-pass (recall wall + reader wall); NoCha global-synthesis (reader-synthesis wall); OOLONG (won by 2026
  agentic scaffolds); cross-doc contradiction @50K+ (no public benchmark → constructed-benchmark trap); pure
  SSM/Mamba (Ω(N) recall bound); from-scratch/≤760M bases (collapse-trap + infeasible). See the design notes.
- **The 5-part sharpened filter** (every new direction must pass): (1) oracle/ceiling ≫ panel; (2) NOT eaten by
  a thinking reader on full+decomposition; (3) capturable by a BUILDABLE method beating the panel; (4) NOT a
  reader-capability wall (oracle reads out ≥~0.5); (5) working base + REAL public benchmark + cheap gate +
  strong why-use-this. (SCC passes 1/4/5 by construction, 3 is the gate's job; 2 is not the gate per §0.)
- **The confirmed bar (§0):** beat BM25/dense/reranker/IRCoT/full; thinking-full reported not gated; scope
  negotiable; boundary off the table as the goal.

## §6 — Assets, harnesses, monitoring

- **Harnesses (`BASED/scripts/`):** `eval_g0_gate.py` (the reader/panel/metric harness — REUSE this),
  `g0_verdict.py` (MECE verdict-tree pattern + self-test), `eval_g0_5_probe.py`, `eval_film_gate.py`,
  `eval_o13_arms.py` (`run_qattn`/attention-head scoring, `select_passages_by_score`, dense, `paired_delta_ci`),
  `r3_recall_prepilot.py` (MuSiQue loader + recall metrics), `r3_reader_pilot.py`, `eval_helmet_pilot.py`
  (PG19 filler, `substring_em`), `identify_retrieval_heads.py` (base-aware; wrap for IPv4). All CPU-testable
  pieces are self-tested — keep that discipline.
- **Artifacts:** `retrieval_heads_qwen25_7b.json` (40@p95, derived this session); result JSONs
  `paper_results_g0_lean_musique.json`, `_g0_5_probe.json`, `_film_gate.json` (+ the archived
  `_METRIC_INVALID.json`); audit logs in `scratchpad/`.
- **Cached models (`~/.cache/huggingface/hub/`):** Qwen2.5-3B / -7B / -7B-Instruct, Qwen3-8B, FILM-7B
  (In2Training), Mistral-7B-Instruct-v0.2, bge-reranker-base, bge-base-en-v1.5. (Qwen2.5-14B-Instruct NOT
  cached — the G0 gate-1 escalation base, ~30GB if needed.)
- **Monitoring:** the SCC verification workflow `wf_4279bf29` (transcript under
  `.../subagents/workflows/wf_4279bf29-d5e/journal.jsonl` — read `{"type":"result"}` lines, do NOT tail via
  shell). Prior workflows: `wf_40d90076` (family pivot), `wf_8ec54443` (methods search). Web tools (WebFetch/
  WebSearch) occasionally 529 (transient) — retry, don't hammer.

## §7 — First actions (idempotent checklist)
1. `git -C /home/andbu/Documents/autoresearch/BASED log --oneline -12`; read `MISSION.md`, the 2026-07-06 retro
   (§3–§5), and `research/design_notes/methods_paper_search_2026-07-06.md`.
2. **Check the SCC verification verdict** (`wf_4279bf29` journal — is it complete? KILL/PROCEED? the Loong +
   wall-staleness result?). If the workflow died mid-run, re-derive the verdict from the 4 completed source
   results (SCC is NOT prior-art-dead; the full panel is un-run; DocFinQA out; Loong = the open item — verify
   it yourself via WebFetch: existence, scoring, gold-evidence annotations, and current frontier/7B
   full-context scores on its comparison/clustering subtasks; if >~70%, SCC dies at zero cost).
3. Per the verdict: PROCEED → freeze the SCC gate meta + build CPU-first + smoke + STOP at the GPU gate (human
   go). KILL → pivot scope to extreme-length selection (the backup), consult Fable on the pivot.
4. Whatever you run, run it WITH the full panel (§4 framing) so it doubles as the demarcation experiment.
5. STAGE in `design_notes/` + `reviews/`; commit; surface to the human. Consult Fable (focused red-team, no
   sub-agents) + validate against source before adopting any load-bearing claim. NO push/merge.
