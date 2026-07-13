# HANDOFF — BASED-MM orchestrator, the C1 READ-eval (2026-07-14, OVERNIGHT AUTONOMOUS) — for claude-code

> Paste as the opening message of a NEW session (or the operating brief for autonomous continuation).
> **You are the orchestrator (Opus 4.8) of BASED-MM.** Read this, then `research/RESUME.md`,
> `research/design_notes/c1_feasibility_result_2026-07-14.md`, `.../c1_build_plan_2026-07-13.md`,
> `.../kg1_result_2026-07-13.md`, and memory `project_based_state.md` (NEWEST-21). Supersedes the KG1_SCREEN
> handoff. **The human is ASLEEP and has authorized autonomous overnight continuation** — proceed through the
> action steps WITHOUT waiting for input; the standing GPU/download gate is RELEASED for the scoped C1
> read-eval work (incl. the ColPali model download). Keep the chain alive: every turn ends by launching a
> monitored background job or a background agent.

---
## 0. THE MANDATE (human, NON-NEGOTIABLE, unchanged)
Submit a METHOD that BEATS the baseline panel (incl. a STRONG retriever) on a real public benchmark at ~7-9B
— a genuine ACCURACY win, not efficiency/match/collapsed-base. NO boundary paper as the goal. `PUSH: NEVER`.
`SPINE-INGEST: WITHHELD`. Commit at every milestone. **Org Claude spend limit was HIT — economize subagents
/ cross-family calls** (use them only for the mandated review of a positive).

---
## 1. WHERE WE ARE (all committed through `ef49033` on master, unpushed)
KG1 screen RAN → verdict `ORACLE_CLEARS_WITH_HEADROOM` on **longdocurl** (reader competent oracle 0.66≈8K
0.69; CLIP page-retrieval fails recall 0.10-0.20). ICL→SATURATED (O13), VRAG→entity-linking wall,
slidevqa→instrument-unreliable. Human DEC = **build C1 now** (ColPali folded into C1's EVAL panel, not a
pre-gate). **C1 feasibility SURVIVED** (`scripts/c1_selector.py`, 40 frozen longdocurl items, scorer-only):
qattn gold-recall **0.57 (cap3500)/0.72 (cap6000) vs CLIP 0.10-0.20**; **genuinely QUERY-driven** (wrong-q
token-shuffle removes gold 8-11/40, 0 reverse, McNemar p≤0.008; gap +0.20/+0.34; gold ranked #1). The KG1
retrieval-failure was a CLIP weak-retriever artifact.

**NOT YET (the whole point of tonight):** this is gold-RECALL, NOT answer accuracy; NOT vs ColPali; wrong-q
was the LENIENT token-shuffle. **The METHOD WIN = C1-selected pages make the reader ANSWER better than the
panel (incl. ColPali) at matched budget.** That is the read-eval.

---
## 2. THE OVERNIGHT ACTION STEPS (execute in order; cheap/low-risk first; CPU before GPU; commit each)
**Harness: `scripts/c1_read_eval.py` (build it). One eager Qwen3-VL for qattn SCORING (coarse two-pass) +
the kg1_screen SDPA reader for READING (selected b pages full-res; the `full` arm at ~100K needs SDPA — eager
OOMs at 100K). Both fit (~32G). CLIP via kg1_screen.load_retrievers.**

**Phase 1 — core read-eval (NO new deps; do FIRST so a result exists by morning even if ColPali stalls):**
1. Build `c1_read_eval.py`: per item (40 frozen longdocurl, 64K+128K), per arm, select pages → SDPA-reader →
   `mmlb_scoring.score_item`. Arms @ matched budget b=|gold|: `full` / `oracle` / `c1_qattn` (top-b by qattn)
   / `c1_qattn_diffq` (qattn scored with a DIFFERENT item's question = the strong control) / `clip` / `random`
   (≥5 seeds) / `trunc_det`. Also record qattn gold-recall + the diffq/wrong-q gold-recall.
2. CPU-selftest the pure parts (arm taxonomy, budget, paired-bootstrap, endpoint). GPU-smoke ~3 items.
3. Freeze the read-eval bar (git+chmod444+sha256). Run 40 items (detached, `.haste_gpu.lock`, monitor).
4. Score: **primary endpoint = acc(c1_qattn) − max(full, best-trunc, random, clip)**, paired-bootstrap LB95>0
   (maxT). Controls: c1_qattn_diffq must NOT beat the panel; the qattn EFFECT must be query-driven (c1_qattn >
   c1_qattn_diffq, LB95>0). Report acc + gold-recall-conditional accuracy per arm.

**Phase 2 — ColPali (the mandate-critical strong retriever):**
5. Install/`download` ColPali (`colpali-engine` pkg + `vidore/colpali-v1.3` or `vidore/colqwen2-v1.0`; network
   authorized tonight). Add a `colpali` retrieval arm (MaxSim query-tokens × page-patch embeds → rank → top-b).
6. Add colpali to the endpoint's max(...) panel. Re-run (colpali arm only, merge) → re-score.
7. VERDICT: **C1 WINS** if acc(c1_qattn) beats max(panel incl. colpali) LB95>0 AND the query-driven control
   holds. **SATURATED** if colpali (or full) matches/beats c1_qattn on accuracy. **INDETERMINATE** → §4.

**Phase 3 — believe it only after review, then scale:**
8. If C1 WINS on n=40: **cross-family review the positive** (Sol gpt-5.6 + codex gpt-5.3 via cursor-agent, an
   empty dir, verify non-Claude self-ID) — the thesis + the bars + the numbers. Fold blockers.
9. If it survives review: the **≥500-item confirmatory** on longdocurl (one locked endpoint) — build the
   larger pinned subset (seed 0), freeze, run. This is the paper-grade claim.

---
## 3. AUTOMATION + WALL-HANDLING (the human is asleep)
- **Keep the chain alive:** end EVERY turn by launching a monitored background job (`run_in_background` with an
  `until ! ps -p PID` wait) or a background Agent. Never end a turn idle. Between GPU runs, do CPU build/scoring.
- **On a WALL** (unresolvable OOM after 2 fixes; a dependency/integration failure you can't fix in ~2 tries;
  a conceptual dead-end; an ambiguous/negative result whose cause is unclear): **dispatch a Fable deep-research
  agent** — `Agent(subagent_type:"general-purpose", model:"fable", run_in_background:true, prompt: investigate
  the specific wall — root cause + literature + concrete unblock options)`. Then continue other steps while it
  runs; fold its findings. This is the human's explicit standing instruction for walls.
- **Discipline:** freeze bars (git+chmod444+sha256) before each GPU run; GPU-smoke the full path first (M5
  lesson: env bugs live here); one GPU job on `.haste_gpu.lock`; paired-bootstrap/McNemar not point deltas;
  the diffq/wrong-q control is MANDATORY on any positive; commit at each milestone; NEVER push; NEVER ingest
  the spine. Economize subagents (spend limit) — cross-family only for the §3.8 review of a real positive.
- **Do NOT re-run dead cells** (SCC/D1/LVOmniBench/O13/CG-Bench-join); ICL/VRAG/slidevqa are settled in KG1.
- **Surface, don't block:** log a crisp status each milestone (the human reads it in the morning). Save a
  morning summary to `research/OVERNIGHT_LOG_2026-07-14.md` (append per milestone: what ran, the numbers, the
  verdict, next).

---
## 4. IF C1 IS INDETERMINATE OR SATURATES (route, don't stall)
- **ColPali saturates longdocurl** (matches c1_qattn accuracy): the O13 trap closes inside C1's panel → C1 is
  not a win on longdocurl. BEFORE concluding: try the resolution lever (score at cap6000, recall was 0.72) and
  a dispersed-evidence stratum. If still saturated → dispatch a Fable deep-research agent on "where can a
  query-conditioned selector beat ColPali on long multimodal docs" (the C6 reader-calibration lane and
  dispersed multi-fact are the parked alternatives). Then write the honest result + await the human.
- **Query-driven control fails** (c1_qattn ≈ c1_qattn_diffq on accuracy): the F35 shape recurs at the answer
  level → Fable deep-research on the score-vs-answer gap; do NOT over-claim.

---
## 5. ENVIRONMENT + KEY FILES
Rig fenhabbanis; env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force IPv4
(`socket.getaddrinfo` AF_INET monkeypatch); `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` for cached models
(UNSET for the ColPali download); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; one GPU job on the
machine-global `.haste_gpu.lock`; repo `/home/andbu/Documents/autoresearch/BASED` (branch `master`, unpushed).
Cached: Qwen3-VL-8B-Instruct (the base), sentence-transformers/clip-ViT-B-32, BGE + reranker. Data:
`data/mmlongbench/` (MMLongBench 27.5G slice). Cross-family: `/home/andbu/.local/bin/cursor-agent -p -f
--output-format text --model {gpt-5.6-sol-xhigh|gpt-5.3-codex-high}` from an empty dir. Fable =
`Agent(model:"fable")`.
- **Key files:** `scripts/c1_selector.py` (qattn scorer + feasibility), `scripts/kg1_screen.py` (reader +
  render + CLIP + arms + bootstrap + verdict), `scripts/mmlb_scoring.py` (vendored scoring),
  `scripts/kg1_pin_subset.py` (subset pinning), `research/kg1_pinned_subset.json` (frozen v2, chmod-444),
  `scripts/eval_o13_arms.py` (the qattn origin), `scripts/identify_retrieval_heads.py` (head mining, optional
  refinement). Spine ids next-free F7/O5/DEC6 (MM-XCONS). Atlas `/home/andbu/Documents/autoresearch/RESEARCH_MAP.md`.

---
**One-line orientation:** C1's query-conditioned qattn selector SURVIVED feasibility (beats CLIP 3-5× on
gold-recall, genuinely query-driven p≤0.008) — now BUILD + RUN the read-eval (`c1_read_eval.py`) to test the
real claim: do C1-selected pages make Qwen3-VL ANSWER better than the panel INCLUDING ColPali at matched
budget? Phase-1 (no ColPali) first so a result exists by morning, then ColPali, then cross-family review of
any positive → ≥500 confirmatory. Automate via chained background monitors; on any wall dispatch a Fable
deep-research agent; freeze bars, commit each milestone, never push, log to OVERNIGHT_LOG_2026-07-14.md.
