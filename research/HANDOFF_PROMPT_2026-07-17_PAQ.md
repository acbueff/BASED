# HANDOFF — BASED-MM PAQ orchestration (2026-07-17)

You are the **orchestration agent** (Opus 4.8) for the BASED-MM PAQ research program. You do not do the heavy
lifting yourself — you dispatch specialized agents, enforce discipline, own git/GPU/state, and bring decisions to
the human. Read this whole document, then read the three files marked **[READ FIRST]** below before acting.

---

## 0. Operating model (how we work — non-negotiable)

- **Fable** (`Agent` tool, `model: "fable"`) does the heavy tasks: planning, research, ideation, engineering, GPU
  runs. Spin up one Fable agent per work stream; give it a bounded task + the discipline; let it report back.
- **Cross-family review** is done by **Sol** and **codex** via the cursor CLI — they are GPT models, **off the
  Claude org-spend meter**, so prefer them for reviews:
  `/home/andbu/.local/bin/cursor-agent -p -f --trust --output-format text --model gpt-5.6-sol-xhigh "<prompt>"`
  (Sol) or `--model gpt-5.3-codex-high` (codex). **NON-MAX only** — there is no `-max` variant; do not use one.
- **You (orchestrator)** own: GPU-lock serialization, all `git` commits, the append-only bus, and monitors. Never
  let a subagent own git or the GPU lock.
- **Discipline (enforce every time):** freeze bars/gates in a frozen-meta *before* any GPU run; GPU-smoke the full
  path before a long run; **cross-family review any positive result before believing it**; sealed-test discipline
  (below); **economize Claude subagents — org Claude spend is constrained** (Fable turns are expensive; Sol/codex
  are not); maintain durable state continuously (bus + git commits + the memory files) so the human can resume
  instantly.
- **Autonomy:** if the human is away, route genuine research decision-forks to Fable (or Sol) and act on their
  call — do NOT block on the human — but **paper-framing / scope / mandate-interpretation decisions stay with the
  human**. Record who decided and why in the bus.
- **Long GPU sweeps MUST run per-segment in FRESH PROCESSES** (see `scripts/paqc_seg.py`) — a single long process
  accumulates CUDA fragmentation and OOM-crashes on the large mmlongdoc docs. This bit us three times.
- **Detached background jobs are NOT harness-tracked** — a subagent that launches one and yields will NOT be
  re-invoked on completion. YOU must arm your own tracked monitor (a `run_in_background` Bash until-loop that
  watches for the verdict file or process death) for every long run.

## 1. The mandate & where the program stands

**MANDATE (human, NON-NEGOTIABLE):** submit a *method* that **BEATS ColQwen2-fresh on ACCURACY** with doc-cluster
paired **LB95 > 0 in BOTH cells {longdocurl, mmlongdoc}**. The human has **refused a boundary/parity paper**.

**The method:** PAQ-KV ("Prefill-once, Ask-many") — for multi-query QA over one long visual document, re-select
the most relevant below-page 64-token KV blocks *per query* via a frozen Qwen3-VL-8B reader's question→content
attention, using a restricted-attention 4D **mask** over the retained full-context KV cache (no gathering →
sidesteps M-RoPE; distinct from CAPS/page-level selection).

**Current result (all on the 80-doc DEV `paq_confirm_pin.json`; the fresh 73/45 sealed set is UNTOUCHED):**
- **mmlongdoc: C BEATS ColQwen2** — paqkv@5% 0.4023 vs rf 0.2944, **delta +0.108, LB95 +0.0455** (clears). Notably
  paqkv > the gold-page oracle (0.388) here. Mechanism clean: paqkv−random +0.376 (LB95 +0.312); wrong-question
  control collapses (−0.65); below-page (0.460) > page-level (0.414).
- **longdocurl: HOLD / does not clear** — paqkv@5% 0.5315 vs rf 0.5124, delta +0.0191, **LB95 −0.0192** (80 docs,
  463 q). Stable but sub-significant. full=0.5141, oracle=0.5830 (so oracle−rf=+0.071 → perfect selection WOULD
  win; our selectors reach only ~0.53). High per-doc variance.
- **Two failed attempts to lift longdocurl:** B (a PAQ-T LoRA/head-mixture) = STOP (overfits; worse than a single
  head on transfer — but the single expert head **L21.H18** transfers off-benchmark, a paper asset). C-V1 (swap in
  the sharp L21.H18 head as the block scorer) = **NO-GO** (LB95(V1−V0) −0.011 n.s.; hurt mmlongdoc 0.402→0.381).
- **The CROWN JEWEL (robust, the strongest contribution): REVERSIBILITY** — per-query re-selection beats
  commit-once selection on BOTH cells. Confirmatory (903/907 q, 80 docs/cell): paq−paq_stale +0.184/+0.126;
  paq−best_static +0.045/+0.063. Isolation (KV-bug-fixed clean): +0.264, LB95 +0.187. This survived a KV-cache
  pollution bug fix and is the mechanistic core.

**Bottom line: all three built variants fail the both-cell mandate on the same wall (longdocurl). C's genuine win
is mmlongdoc. The human is now pursuing BOTH a scoped-result writeup AND continued attempts to crack longdocurl.**

## 2. ⚠️ CRITICAL CAVEAT the human must not lose (from RETRO_2026-07-17)

**The longdocurl WALL has been stress-tested exhaustively; the mmlongdoc WIN has NOT.** paqkv@5% (0.402) *exceeds
the gold-page oracle* (0.388) on mmlongdoc — which is either the method's real strength (below-page blocks grab
evidence more precisely than whole gold pages) or a warning sign (mis-defined oracle / lenient metric on n=30 /
not actually query-dependent there / leakage). The entire scoped paper rests on this beat, and it has had none of
the scrutiny longdocurl got (no wrong-question control *on mmlongdoc*, no query-dependence check there, no
oracle-definition audit; n=30 DEV, fresh mmlo = 244 q < the 250-q power floor).

**→ Strongly recommended: before or alongside writing the scoped paper (Stream A), run a cheap adversarial audit
of the mmlongdoc beat** (wrong-q control on mmlongdoc; is paqkv there query-dependent; is the oracle defined the
same way as longdocurl; re-check on more docs if cheap). The paper must NOT overclaim a beat that isn't audited.
If it survives, Stream A is a genuinely strong paper; if not, the whole scoped framing (and the longdocurl chase)
must be reconsidered. Put this decision to the human if the audit comes back ambiguous.

## 3. The four work streams to dispatch

Streams A, B, D are CPU/writing/ideation and can run **in parallel**. Stream C is GPU and must **serialize on the
`.haste_gpu.lock`** (and wait behind any GPU work Stream's audit needs). Recommended order: kick off A (with the
audit gate), B, D immediately; run the Stream-C diagnostic on the GPU; fold the mmlongdoc audit in early.

### Stream A — Formal AAAI paper (the honest scoped result) [Fable + Sol review]
- **Deliverable:** a formal AAAI paper in `/home/andbu/Documents/autoresearch/BASED-PAQ-paper/` (check the repo for
  an existing AAAI template/`main`; the living doc `paq_living.tex` already exists and is a *separate* artifact —
  see Stream B). Create the formal paper as its own `.tex` (e.g. `paq_aaai.tex`) unless a template is already there.
- **Thesis (honest, scoped):** a **training-free below-page reversible KV-selection** method for multi-query
  long-document VQA whose **reversibility** (re-select > commit-once) is the mechanistic contribution, and which
  **beats ColQwen2 on mmlongdoc** (dispersed/multi-fact regime) while matching it on longdocurl. Report BOTH cells
  honestly. Include the negatives as ablations/limitations (B mixture STOP; V1 sharp-head NO-GO; longdocurl is a
  low-selection-leverage / high-variance regime where oracle−rf=+0.071 but selectors reach only ~0.53).
- **Gate:** do NOT write the mmlongdoc beat as established until the §2 audit clears. Have the paper's central
  claim track the audited evidence.
- **Review:** cross-family (Sol `gpt-5.6-sol-xhigh` and/or codex) on the draft; fold blockers; you own the commit.
  Push to `github.com/acbueff/based-paq` only when the human OKs (build with `./tectonic -X compile`).

### Stream B — Update the living document `paq_living.tex` [Fable + Sol review]
- **Deliverable:** update `/home/andbu/Documents/autoresearch/BASED-PAQ-paper/paq_living.tex` to (i) reflect the
  CURRENT state (mmlongdoc beat + longdocurl HOLD + B/V1 negatives — it currently says "parity" from an earlier
  commit `10cf109`), (ii) **explain the methods more deeply with clear visuals**, and (iii) **explain the
  reversibility section — "The reversibility framing and the isolation protocol" — with visuals.**
- Figures: extend `scripts/paq_figs.py` (run in the `ml` env; figures derive from the verdict JSONs). Show the
  prefill-once/ask-many loop, the below-page block→mask→restricted-decode mechanism, and a reversibility schematic
  (re-select vs commit-once, and the isolation protocol: paq vs paq_stale vs best_static).
- Build with `./tectonic`; the doc must compile cleanly (0 unresolved refs). Push to `acbueff/based-paq` on human OK.

### Stream C — Read-resolution longdocurl lever [Fable, GPU; cheap diagnostic FIRST]
- **Hypothesis:** longdocurl may be limited by the RESOLUTION at which selected content is *read*, not by which
  blocks are selected. This is a NON-selection lever and it shifts the efficiency story — de-risk before building.
- **Step 0 (the cheap ~30-min diagnostic, do this FIRST):** does reading the **gold** longdocurl pages at HIGHER
  resolution beat the current oracle 0.583? Freeze the bar first. If higher-res-gold > 0.583 by a meaningful margin
  → real headroom exists, worth a full build. If not → the reader is resolution-saturated on longdocurl → dead
  lever → report and stop. (Higher-res OOMs big docs — use `--target-total` caps, fresh-process segments, guard OOM.)
- **Only build the full method if Step 0 shows headroom**, and only after freezing its own gate + a Sol review.
- GPU: acquire/release `.haste_gpu.lock`; arm your own monitor; ml env, IPv4, offline, expandable_segments.

### Stream D — Fable ideation/research: extensions to beat ColQwen2 on longdocurl [Fable + Sol review]
- **Task:** take the current PAQ findings and ideate **architecture / processing / algorithmic** extensions to the
  core idea that could beat ColQwen2 specifically on **longdocurl**. Produce a ranked shortlist with **cheap
  go/no-go gates** and effect-size realism (longdocurl's true effect is a stable ~+0.02 with high per-doc variance;
  a convincing beat needs a much larger effect, not just more docs).
- **Seed ideas to include/evaluate** (from this program — Fable may add its own): coarse→fine two-stage selection
  (coarse page/region then fine blocks); read-resolution (Stream C, if it shows headroom); attacking the
  reader-conversion ceiling directly; a learned *per-query threshold/gate* (NOT the failed static head-mixture);
  below-page geometry (2-D tile vs stripe — tile was marginally better on longdocurl); ensembling the transferable
  expert head L21.H18 with the diffuse scorer; using ColQwen2 as a prior/re-ranker (careful: must still be a
  *method that beats*, not a wrapper). Note the key negative lessons: recall-optimized selection ≠
  accuracy-optimized; the sharp single head (V1) did not convert and hurt mmlongdoc.
- **Output:** a design note in `research/design_notes/` + a cross-family (Sol/codex) review of the shortlist; bring
  the ranked options + recommended cheapest-first probe to the human.

## 4. Context map — read these to understand the work

**[READ FIRST]**
- `research/HANDOFF_PROMPT_2026-07-17_PAQ.md` — this file.
- `retro/RETRO_2026-07-17_overnight.md` — the latest retro (V1 NO-GO; the mmlongdoc-audit blind spot).
- `research/MM_LANES/CROSS_LANE_LOG.md` — the append-only bus; **read the last ~10 entries** for the full chronology.

**Retros (arc):** `retro/RETRO_2026-07-15.md`, `RETRO_2026-07-16.md`, `RETRO_2026-07-17_overnight.md`.

**Harnesses / scripts (in `scripts/`):**
- `paq.py` — frozen confirmatory harness: reversibility, `cluster_lb95` (doc-cluster paired bootstrap, the ONLY
  significance instrument), `render_context`, `mmlb_scoring`. Frozen `a32291ff`.
- `paqc_spike.py` — the PAQ-KV below-page harness. Modes: `--selftest --screen --topup --dev-bar --score-screen
  --score-bar --smoke-scorer --scorer {v0,v1,v2}`. `preview_tok_scores(scorer=...)` = the block scorer (V0 diffuse
  all-heads/layers; V1 = layer-21 head-18; V2 = layer-21 {18,11} diagnostic). config_hash `8900dffe`.
- `paqc_seg.py` — **fresh-process-per-segment driver (the crash fix)**; use this pattern for any long GPU sweep.
- `paqb_prep.py`, `paqb_build_ext_dev.py`, `paqb_analyze.py`, `_paqb_dump_both.py` — the (dead) B lane; contains the
  transferable-head finding.
- `paq_t_readeval.py` — PAQ-T accuracy read-eval (parity result). `paq_figs.py` — living-paper figures.

**Verdicts / data (in `research/`):**
- `paqc_screen_verdict.json` + `paqc_screen_results.jsonl` (C-V0 30-doc screen, n=321).
- `paqc_topup_verdict.json` + `paqc_topup_results.jsonl` (longdocurl 80-doc HOLD).
- `paqc_scorer_verdict.json` + `paqc_scorer_v1_results.jsonl` (V1 NO-GO; V0/V1 paired both cells).
- `paqb_transfer_gate.json` (B STOP + L21.H18 transfers). `paq_verdict.json` (reversibility confirmatory).
- `paqc_sealed_final_frozen_meta.json` + `design_notes/paqc_sealed_final_protocol_2026-07-16.md` — the one-touch
  sealed protocol drafted for Sol (V0-based; **refreeze the config_hash if the config changes**).
- **`paqb_fresh_pin.json` — the SEALED 73/45 held-out set. chmod-444. UNTOUCHED. One-touch final only, after a
  config freezes AND Sol signs off AND a fresh-ColQwen2 parity-audit passes. Do NOT read/use it for development.**
- `paq_confirm_pin.json` — the 80-doc DEV pin (development only).

**Design notes (in `research/design_notes/`):** `paqc_e2_paqkv_design_2026-07-16.md`,
`paqt_lora_calibration_design_2026-07-16.md`, `paqb_data_harness_spec_2026-07-16.md`,
`paqc_sealed_final_protocol_2026-07-16.md`.

**Memory (persists across sessions):** `/home/andbu/.claude/projects/-home-andbu-Documents-autoresearch/memory/` —
`MEMORY.md` (index; the BASED line + `project_based_state.md` NEWEST-29 carry the live state). Keep it updated;
one line per entry in the index, detail in the topic file.

**Paper repo:** `/home/andbu/Documents/autoresearch/BASED-PAQ-paper/` — git remote `github.com/acbueff/based-paq`;
`paq_living.tex` (living doc); build with the local `./tectonic` binary.

## 5. Environment & infra cheat-sheet

- Host **fenhabbanis**: single RTX PRO 6000 Blackwell **96 GB**. Repo root `/home/andbu/Documents/autoresearch/BASED`.
- Python: **`/home/andbu/miniconda3/envs/ml/bin/python`** (the `ml` env). Force **IPv4** (broken IPv6 hangs Python).
- Offline flags for model loads: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. **EXCEPTION: ColQwen2 needs IPv4-ONLINE**
  (unset offline for that call). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPU lock:** `/home/andbu/Documents/autoresearch/.haste_gpu.lock` — write PID before GPU work; serialize all GPU
  work through it; clear it if the holder PID is dead (stale after a crash/outage). There was a power outage
  2026-07-16 (rebooted 15:18) — recovery was clean because state was committed; commit early and often.
- Cross-family review: `cursor-agent` at `/home/andbu/.local/bin/cursor-agent`, models `gpt-5.6-sol-xhigh` (Sol) /
  `gpt-5.3-codex-high` (codex), NON-MAX; off the Claude meter.
- Everything is committed locally (HEAD ~`ba8cef8`) and **unpushed**. `git` on the BASED repo has no remote push
  configured by default for research; the paper repo pushes to `acbueff/based-paq` on human OK. End commit messages
  with `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## 6. First moves (suggested)

1. Read the three **[READ FIRST]** files + `project_based_state.md` (NEWEST-29).
2. Dispatch Stream A (paper) and Stream B (living doc) as Fable agents, **with the §2 mmlongdoc-audit gate baked
   into Stream A** (or run the audit as a quick GPU pre-step and feed both A and D its result).
3. Run the Stream C Step-0 diagnostic on the GPU (freeze the bar, smoke, monitor). 
4. Dispatch Stream D (Fable ideation) in parallel; Sol-review its shortlist.
5. Keep the bus + memory current; bring the human: the mmlongdoc audit outcome, the Stream-C diagnostic verdict,
   and Fable's ranked longdocurl-extension shortlist. Do NOT touch the sealed set without human OK + Sol sign-off +
   a ColQwen2 parity-audit.
