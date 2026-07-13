# RESEARCH PROMPT — find a novel MM long-context METHOD that beats the baselines + panel (2026-07-13)

> Paste as the opening message of a NEW session. You are a BASED-MM **research + ideation** agent (Opus 4.8).
> This is NOT an execute-the-next-GPU-run brief — it is a **breadth-search for a buildable method**. Read
> this whole doc, then `research/HANDOFF_PROMPT_2026-07-13_CGBENCH_BUILD.md`, then `retro/RETRO_2026-07-13.md`,
> then `based-wiki/CLAUDE.md` + `based-wiki/wiki/overview.md`, then act.

---
## 0. THE MISSION
Find a **METHOD** that BEATS the standard **visual OR audio long-context baselines AND our panel**
(BM25 + dense + cross-encoder reranker + IRCoT + full-context, or the modality-appropriate analogue) on a
REAL public benchmark at a working scale (~7-9B) — a genuine **accuracy** win (not efficiency-only, not a
match, not beating only a collapsed base). Output = a **methods paper**. The task/modality/scale is
negotiable; the win is not. **You may also conclude the PANEL itself needs adjusting** — for visual/audio
long-context the text panel's analogue is under-defined; if you propose a panel change, JUSTIFY it from the
literature (a panel a reviewer would accept as "the standard baselines," not a strawman). Discovering the
method via **autoresearch** (a deep-research workflow / the deep-research skill / a multi-agent survey) is
encouraged.

**Your PRIMARY job is BREADTH.** The prior sessions searched ONE method paradigm — retrieval-over-long-video
— exhaustively, and it died. The retro's biggest-miss (§4): *"I optimized for where retrieval can win and
may be missing a structurally different method class."* So: **survey method CLASSES widely, then go deep
only where a cheap gate says a win is plausible.** Do not re-deepen the dead cells.

---
## 1. THE HONEST STATE (what's dead, what's alive — do NOT re-run the dead)
Every cell the hunt touched converges on the **≤9B reader/retrieval boundary** (full detail in the retro +
`research/design_notes/{derisk_pair_results_2026-07-12,cgbench_cell_scorecard_2026-07-13}.md`):
- **DEAD — reader/production wall:** SCC (text extraction), D1 COUNTLEDGER (video counting), LVOmniBench
  (the 7B AV reader is near-floor even given the ORACLE clue). The ≤9B reader can't PRODUCE the structured
  answer even when it perceives / is handed the evidence.
- **DEAD — retrieval can't beat the panel:** O13 (a training-free selector can't beat dense retrieval on
  entity-anchored counting); CG-Bench (the relational-join retriever `JOIN_KILL`: join recall@5 0.364 <
  CLIP-alone 0.375, recovers 6.5% of per-modality-union misses — combining audio+visual adds nothing over
  the best single modality).
- **The ONE live positive signal (build on this):** the **M1-alive** probe showed a frozen 7B model's
  **query-CONDITIONED** contextual feature linearly separates present/absent at **AUC 0.884**, while its
  **static** per-segment feature is at chance (0.525). ⇒ the query-conditioned representation CARRIES the
  signal; the wall is downstream (production / ranking / budget). This is the thread: **a query-conditioned
  SELECTION / COMPRESSION / SCORING mechanism has real signal to exploit** — the dead attempts read a
  static feature or tried to beat retrieval at lexical clue-finding.
- **CG-Bench nuance:** the 7B reader IS competent GIVEN a short gold clue (0.68) — so a method that
  DELIVERS the right evidence to a length-degrading reader has an accuracy target; it just can't be a
  retriever that only re-finds what BM25/dense/CLIP already find.

**Reframe the opening:** the win is likely NOT "retrieve better than the panel," but "**make the frozen
≤9B reader ANSWER better on a long input than it does with full-context**, via a query-conditioned
selection/compression/memory mechanism the panel doesn't have" — i.e., beat **full-context** (and the
retrieval panel) in the **length-degradation / position-dilution regime** where full-context is feasible
but LOSSY. That is an accuracy axis the exhausted retrieval-vs-panel framing missed.

---
## 2. SEED DIRECTIONS (starting points, not a fixed plan — extend our methods + find new classes)
Our current method inventory (extend these; docs in `research/{deep_research_result_multimodal_longcontext_
methods_2026-07-08,novel_methods_proposals_multimodal_longcontext_2026-07-09,cache_then_search_multimodal_
longcontext_2026-07-10}.md`): **M1 TALLYFLOW** (aggregation-by-construction — dead as a STATIC readout),
**M2 EXHAUST-SET**, **M6 forge** (data), **M8 ICEBERG** (cache-then-search), **D2 QUERY-KEEP** (KV
retention). Plus the **query-conditioned discriminative scorer** the M1-alive result points to.

**Ingest + mine these 3 papers FIRST (the human flagged them; §3 for the wiki mechanics):**
- **STaR-KV (arXiv 2606.01790)** — spatio-temporal **query/subspace-conditioned KV-cache re-weighting** for
  VLMs (UI-TARS-7B): "spatial specialization lives at the attention-subspace level and migrates across
  layers." A concrete **query-conditioned selection mechanism** for visual KV — the mechanism family the
  M1-alive signal says should work. (Currently framed as efficiency — your job is to find its ACCURACY win.)
- **ReFreeKV (arXiv 2502.16886)** — **threshold-free adaptive KV-budget** allocation (text): "lifts the
  threshold constraints ... adaptively adjust budget allocation while preserving full-cache performance." An
  adaptive per-input budget mechanism that could port to MM and, if it de-noises diluted context, WIN on
  accuracy (not just memory).
- **MMLongBench (arXiv 2505.10610)** — **the visual long-context benchmark** (13,331 ex, 5 tasks incl Visual
  RAG + Many-Shot ICL, standardized **8K–128K** lengths, 46 models; "cross-modal tokenization of vision
  patches + text tokens"). This is the **A2** target and the length-sweep that exposes full-context
  degradation — a natural home for a "beat full-context on long visual input" accuracy claim + a
  well-defined multimodal panel (Visual-RAG is literally a baseline in it).

**Candidate synthesis to pressure-test (illustrative — generate more):** a **query-conditioned KV-selection /
compression for a frozen ≤9B VLM** that beats **full-context + Visual-RAG** on MMLongBench's long/diluted
cells — marrying (a) the M1-alive finding (query-conditioned features carry the answer signal), (b)
STaR-KV/ReFreeKV mechanisms (query/subspace-conditioned, threshold-free budget), (c) D2/M8 (retention /
cache). The accuracy thesis: at 64-128K a frozen VLM degrades (lost-in-the-middle); a query-conditioned
selection can beat full-context by DROPPING the diluting tokens — an accuracy win the retrieval panel
(which re-encodes retrieved chunks) achieves differently and may not match. **Cheap-kill it first**
(§4). Also breadth-scan other CLASSES: test-time adaptation/memory (video-SALMONN-S-style, but for
accuracy), aggregation-by-construction on a STRONGER base (if scale is amended), discriminative
option-scoring, positional extension (VideoRoPE/TMRoPE/YaRN) that generalizes to unseen length.

---
## 3. ASSETS — online + the BASED wiki (and INGEST the 3 papers)
- **Online:** arXiv, HF (models/datasets/leaderboards), paperswithcode. Verify claims from source; flag
  recent-preprint numbers as "verify." US-only web search.
- **BASED wiki:** `/home/andbu/Documents/autoresearch/BASED/based-wiki` — read `CLAUDE.md` (schema),
  `wiki/overview.md` (the A#-frontier + baseline/benchmark/OPENINGS catalog), `wiki/based-integration.md`,
  `wiki/index.md`. Mine it for the current baseline/method map before proposing — many neighbors are
  already catalogued (video-SALMONN S, OmniZip, StreamKV, ReKV, SnapKV/TOVA/FastV/DART, IceCache…).
- **INGEST the 3 papers into the wiki (check first — MMLongBench may already be an entity):** per the
  `CLAUDE.md` schema — a per-paper `.md` in the right themed subdir (`wiki/papers/efficiency-compression/`
  for STaR-KV + ReFreeKV; `wiki/papers/benchmarks-eval/` for MMLongBench) with the YAML frontmatter (type,
  title, authors, year, arxiv, source_url, tags, modality, based_relevance, based_connection) + TL;DR +
  Key Contributions + an **"Ideas for BASED"** section citing the A#-frontier ids (A2/A3/A5 here) + add any
  new `entities/` stub (MMLongBench benchmark) + append a line to `wiki/log.md`. Keep the "efficiency-only
  doesn't count" rule front-of-mind: for each, write the ACCURACY-win angle, not just the memory saving.

---
## 4. METHOD + DISCIPLINE (what kept the hunt honest — keep it)
- **Cheap-kill-first ideation:** for EACH candidate method, define the CHEAPEST decisive gate that could
  KILL it BEFORE any training/build — an oracle ceiling (does the mechanism's UPPER bound beat full-context
  + the panel?), a frozen-feature separability probe (à la M1-alive), or a zero-train read. A method earns
  a build only after it passes a cheap gate. Most of this can be DATA-only or a single frozen forward.
- **Beat the RIGHT bar:** full-context AND the retrieval panel (or your justified panel) on ACCURACY, on a
  real benchmark, at ~7-9B. Not efficiency-only (the wiki's hard rule); not a collapsed base; not a match.
- **Cross-family the THESIS, not just code** (the loop-break that repeatedly paid off): `cursor-agent`
  `gpt-5.6-sol-xhigh` (concept) + `gpt-5.3-codex-high` (rigor), from an empty dir, verify non-Claude
  self-ID. Ask them to attack "why won't this ALSO die on the ≤9B wall / get saturated by the panel?"
- **Pre-register** any bar you'll run (git + chmod 444 + sha256; paired bootstrap / McNemar, not point
  deltas; wrong-query / random / blind controls). **GPU-smoke** the full path before any real run.
- **Don't fight the WALL** (short-clip single-domain classification ~saturated; efficiency-only). **Aim at
  the OPENINGS** (multi-hop / sparse-event aggregation, long-range memory, temporal localization,
  paralinguistic perception, position-dilution).
- **autoresearch:** you MAY use the deep-research skill or a Workflow to breadth-survey method classes /
  mine the literature for the unclaimed slot — but only the human opts into large multi-agent spend; a
  focused deep-research pass on "method classes that beat full-context on long-MM accuracy" is in scope.

---
## 5. DELIVERABLE (then STOP for a human pick — no big GPU spend unprompted)
A design note `research/design_notes/mm_method_candidates_2026-07-13.md` with a **ranked shortlist of 3–5
candidate methods** (novel extensions of M1/M2/M6/M8/D2/the query scorer + any genuinely new class), each with:
1. the **mechanism** (1 paragraph) + which current method / which of the 3 papers it extends;
2. **why it could beat the baselines AND the panel** on ACCURACY (or the panel adjustment, justified) — and
   the specific benchmark + base + regime (e.g., MMLongBench 64-128K vs full-context + Visual-RAG);
3. the **cheapest decisive KILL-GATE** (data-only / frozen-feature / oracle-ceiling — runnable before any
   build) + its pre-registered pass/fail;
4. the honest **why-it-might-die** (which of the known walls it must dodge: reader-production, retrieval-
   saturation, efficiency-only, scale).
Plus: the 3 papers ingested into the wiki; `wiki/log.md` + memory (`project_based_state.md`) updated; a
one-paragraph recommendation of which candidate's kill-gate to run FIRST. Then STOP and put the shortlist +
the first kill-gate to the human (GPU / new-benchmark download = a human DEC).

---
## 6. GUARDRAILS + ENV
Rig fenhabbanis; env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force IPv4; offline flags for
cached models; one GPU job on the machine-global `.haste_gpu.lock`; commit at every STOP; **NEVER push;
NEVER ingest the research spine** (human's checkpoint); never move a frozen bar. Repo
`/home/andbu/Documents/autoresearch/BASED` (branch `master`, unpushed). Cross-family = cursor-agent; Fable
= `Agent(model:"fable")` for verdict forks. Read on resume: this doc, the handoff, the retro, the wiki
schema + overview, and the 3 method-plan docs in `research/`. Cached models available: Qwen2.5-Omni-7B,
Qwen2.5-VL-7B (via prior work), BGE-base + BGE-reranker, clip-ViT-B-32, CLAP. Atlas:
`/home/andbu/Documents/autoresearch/RESEARCH_MAP.md`.

**One-line orientation:** the retrieval-over-long-video paradigm is exhausted (every cell hit the ≤9B
boundary), but the M1-alive signal says a QUERY-CONDITIONED selection/compression/scoring mechanism has
real signal — breadth-search method classes (starting from STaR-KV / ReFreeKV / MMLongBench, ingested into
the wiki), reframe the win as "beat full-context + the panel on long-MM ACCURACY in the position-dilution
regime," cheap-kill each candidate before any build, and deliver a ranked shortlist + first kill-gate to
the human. Cross-family the thesis; don't re-run the dead cells; don't fight the WALL.
