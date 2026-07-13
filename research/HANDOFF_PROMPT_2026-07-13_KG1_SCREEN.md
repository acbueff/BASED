# HANDOFF — BASED-MM orchestrator, the KG1 screen (2026-07-13 PM) — for claude-code

> Paste as the opening message of a NEW session. **You are the orchestrator (Opus 4.8) of BASED-MM.** Read
> this whole doc, then **`research/design_notes/mm_method_candidates_2026-07-13.md` (§7 GOVERNS over §§2-6)**,
> then `research/RESUME.md` + `retro/RETRO_2026-07-13.md`. Supersedes
> `HANDOFF_PROMPT_2026-07-13_CGBENCH_BUILD.md` (whose "put the fork to the human / breadth-search a new
> method class" fork has now been EXECUTED — this doc is its result).

---
## 0. THE MANDATE (human, NON-NEGOTIABLE — unchanged)
Submit a METHOD that BEATS the baseline panel (BM25 + dense + reranker + IRCoT + full-context, or the
justified multimodal analogue) on a REAL public benchmark at ~7-9B — a genuine **accuracy** win (not
efficiency-only, not a match, not beating only a collapsed base). NO boundary paper as the goal.
Task/modality/scale negotiable; the win is not. `SPINE-INGEST: WITHHELD`. `PUSH: NEVER`. Commit at STOP.
**GPU + any dataset download = a HUMAN DEC** (this doc STOPS at that gate).

---
## 1. WHERE WE ARE (all committed through `4bd8a4e` on master, unpushed)
D1 dead → de-risk pair (M1-alive: the ≤9B wall is POST-representational; the query-conditioned last-token
feature separates at **0.884**, static at chance — the program's one live positive) → M8/LVOmniBench
ceiling **DEAD** → CG-Bench relational-join **`JOIN_KILL`** → **breadth-search DONE** (the research prompt's
mandate). Result: a red-teamed ranked shortlist + a shared amended kill-gate, **STOPPED at the human DEC**.

**Dead cells — do NOT re-run:** SCC, D1 COUNTLEDGER, LVOmniBench (reader near-floor even w/ the oracle), O13
(dense retrieval saturates entity-anchored QA), CG-Bench relational-join.

**The breadth-search's reframe (survived the literature + a cross-family red-team):** the win is NOT
"retrieve better than the panel"; it is **"make a frozen ≤9B VLM ANSWER better on a long input than its own
64K-128K full-context inference, via a query-conditioned selection/adaptation the panel lacks"** — in the
position-dilution regime. **Verified-open slot (2 citation sweeps):** NO selection / compression /
recalibration / TTT method has EVER been evaluated on **MMLongBench** (2505.10610), the one benchmark with
standardized 8K→128K multimodal buckets, where a frozen 7-9B VLM degrades hugely (Qwen2.5-VL-7B ICL
95.6→46.2). Exceed-full-context existence proofs are all text-side/efficiency-framed (ReFreeKV +2.63%,
GUI-KV +4.1%, STRING +3.0 RULER@128K, text-TTT +12.6pp@4B) — none query-conditioned + panel-faced + on
MMLongBench.

**Ranked shortlist (POST-red-team; design-note §7 governs):** **C1** query-conditioned threshold-free
KV/token selection (flagship) > **C6** query-conditioned reader-calibration adapter (red-team-contributed;
the LEAD if the reader gate fails) > **C3** per-instance TTT port (gate = oracle-LoRA realizability) >
**C2** M-RoPE STRING-remap (DEMOTED to a C1 ablation) > **C4** AudioMarathon selection (**KILLED** —
HeadRouter 2604.23717 already ~103% of vanilla) > **C5** memory-write (parked). C1/C2/C3/C6 all hang off
ONE pinned MMLongBench screen + ONE ~1-1.5 GPU-day inference-only run.

---
## 2. THE IMMEDIATE ACTION — get the human DEC on the amended KG1 screen, then run it
**Nothing to decide unilaterally and no probe to invent — the plan is designed and red-teamed. The next
step is the human GO on the amended KG1 screen** (§7/§8 of the design note is authoritative). On GO, execute
in this order (cheap-kill-first, CPU before GPU):

1. **CPU/network (no GPU):** download **MMLongBench** (EdinburghNLP release — NOT yet on disk); pin the
   ~150-item screen subset (seed 0, stratified over the primaries × {64K,128K}); run the **KG2 M-RoPE
   under-training census** (data-only — if 128K M-RoPE inference doesn't visit under-trained relative
   distances, C2 dies here for free). Verify Qwen3-VL-8B loads + its native long-context path.
2. **Freeze the KG1 bar** (git + chmod 444 + sha256): the pinned subset, the arms, the eligibility gates,
   the primary endpoint, the controls — per §7. NO bar-tuning after the freeze.
3. **GPU-smoke** the full Qwen3-VL-8B long-context path on ~3 items (the M5 lesson — env bugs live here:
   ffmpeg-PATH, video reader, context length, model API all bit prior sessions).
4. **Run the amended KG1 screen** (~1-1.5 inference-only GPU-days, hold `.haste_gpu.lock`, detached):
   arms = full-context / **oracle-evidence** / **executed** retrieve-then-read (BGE+BM25+reranker; ColPali-
   class for doc pages; kNN/prototype for ICL) / random+deterministic truncation (≥10 seeds).
5. **Score + route** (the decision tree, §7/§8): **saturated** (panel gold-recall high / oracle ≯ panel) →
   the honest boundary evidence strengthens → back to the human; **reader-fails** (oracle-evidence < 0.60
   or not within 5 of the 8K score) → **C6 (reader-calibration) becomes the lead**; **oracle-clears-with-
   headroom** → **C1 build** (training-free arm first), then the **two-stage confirmatory** (≥500 examples
   for a +5pt claim / ≥1400 for +3pt, ONE locked endpoint). Surface the screen verdict before any build.

**The amended KG1, precisely (from §7 — these are the corrections that OVERRIDE the pre-red-team §§2-6):**
- **Base = Qwen3-VL-8B-Instruct** (native long-context; **CACHED, 17G**). NOT Qwen2.5-VL-7B (Sol's catch:
  it is native-32K, so YaRN@128K would make any fix a BOUNDARY fix the mandate excludes; keep it only as a
  replication arm).
- **Primaries = LongDocURL, SlideVQA (multi-page), Stanford-Cars + iNaturalist ICL.** **VRAG is a
  SATURATION CONTROL ONLY** (entity-linking in disguise = O13's dead regime).
- **Per-cell eligibility gates** (a cell is primary only if ALL hold): (a) oracle-evidence score ≥ 0.60 AND
  within 5pts of that cell's 8K score (reader gate — kills the LVOmniBench shape); (b) panel gold-recall at
  the method's realized budget ≤ 0.85, 95%-CI upper < 0.90 (retrieval-headroom gate — kills the O13 shape;
  needs n≈84+/cell for the bound); (c) LB95(oracle − best panel) ≥ +5.
- **Primary endpoint = the truncation defense** (selection-vs-selection, NOT vs full-context): at 128K,
  `C1 − max(full, best deterministic truncation, random over ≥10 seeds, strongest retrieve-then-read)`,
  every compressed baseline given C1's exact realized budget, simultaneous LB95>0 (maxT), aggregate ≥ +3,
  no >1pt drop at 64K, effect across evidence-position terciles with a **late-evidence split (gold forced
  into the 96K-128K third) as the headline stratum**. (Truncation ALREADY "beats full-context" at 128K, so
  "beats full-context" is free and NOT the claim.)
- **n=150 is SCREENING ONLY** (MDE ≈ 9pts pooled). The confirmatory run (≥500/≥1400) is a separate,
  post-screen, human-gated spend.
- **The panel is EXECUTED, not cited** (both reviewers, decisive): full-context + retrieve-then-read +
  matched-budget compression (SnapKV/LOOK-M/MEDA/FastV) + random-at-budget + wrong-query control + one REAL
  agentic map-reduce/reading-agent arm + STRING/DySCO/LongLLMLingua arms + oracle-evidence/oracle-position
  rows + retrieval-recall reported alongside accuracy-conditional-on-recall. Pre-register the single
  strongest panel member on dev; the confirmatory claim is beating THAT on test (LB95>0).

---
## 3. DISCIPLINE (held all program — keep it)
Cheap-kill-first (the KG1 screen IS this — it kills/licenses C1, C2-ablation, C3-via-KG3′, and C6 in ONE
run). Cross-family the THESIS + the BARS (Sol+codex via cursor-agent, verify non-Claude self-ID) — already
done for this shortlist; do it again for any post-screen build + before believing any positive. Pre-register
+ freeze bars; paired-bootstrap/McNemar not point deltas; wrong-query/random/blind controls. GPU-smoke the
full path. Do NOT re-run the dead cells. Don't fight the WALL (short-clip classification; efficiency-only).
**Watch for apparatus-becoming-the-work** (retro §4): the next move is the human GO + the KG1 run, NOT a 7th
probe. **Org monthly Claude spend limit was HIT this session (a survey agent died on it) — economize
subagents / cross-family calls.**

---
## 4. ENVIRONMENT + KEY FILES
Rig fenhabbanis; env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force IPv4; offline flags for
cached models; one GPU job on the machine-global `.haste_gpu.lock`; repo `/home/andbu/Documents/autoresearch/
BASED` (branch `master`, unpushed). Cached models: **Qwen3-VL-8B-Instruct (17G, the KG1 base)**, Qwen2.5-VL-7B
+ Qwen2.5-Omni-7B (prior lanes), BGE-base + BGE-reranker, clip-ViT-B-32, CLAP. MMLongBench = NOT downloaded
(EdinburghNLP HF release — CPU step 1). Cross-family: `/home/andbu/.local/bin/cursor-agent -p -f
--output-format text --model {gpt-5.6-sol-xhigh|gpt-5.3-codex-high}` from an empty dir; Fable =
`Agent(model:"fable")`.
- **Read on resume (authoritative):** `research/design_notes/mm_method_candidates_2026-07-13.md` **(§7/§8
  govern)**; `research/reviews/mm_candidates_redteam_2026-07-13__{sol,codex,brief}.md`; `research/RESUME.md`;
  `retro/RETRO_2026-07-13.md`; the wiki entries `based-wiki/wiki/papers/{efficiency-compression/han2026-
  star-kv,efficiency-compression/ni2026-refreekv,benchmarks-eval/wang2025-mmlongbench}.md` +
  `based-wiki/wiki/overview.md` (A#-frontier); memory `project_based_state.md` NEWEST-19. Prior handoffs:
  `HANDOFF_PROMPT_2026-07-13_CGBENCH_BUILD.md` (superseded), `..._2026-07-12_MM_METHOD_MANDATE.md`. Atlas:
  `/home/andbu/Documents/autoresearch/RESEARCH_MAP.md`. Spine ids next-free F7/O5/DEC6 (MM-XCONS assigns).

---
**One-line orientation:** the breadth-search is DONE and red-teamed — C1 (query-conditioned threshold-free
KV/token selection on a native-long **Qwen3-VL-8B**, MMLongBench 64K/128K) is the flagship, C6
(reader-calibration) the reader-gate contingency, C3 the TTT shot, C2 a C1 ablation; C4 killed, C5 parked.
The immediate action is the **human GO on the amended KG1 screen** (§7/§8 govern), then: download MMLongBench
+ pin the ~150-item subset + KG2 census (CPU) → freeze the bar → GPU-smoke → the ~1-1.5-GPU-day inference-
only KG1 run → route (saturated→boundary / reader-fails→C6 / clears→C1 build + the ≥500 confirmatory).
Execute the panel, don't cite it; VRAG is a saturation control; n=150 is a screen; cheap-kill-first; don't
re-run the dead cells.
