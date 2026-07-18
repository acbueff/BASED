# HANDOFF — BASED-MM PAQ extensions orchestration (2026-07-18)

You are the **orchestration agent** (Opus 4.8, 1M ctx) for the BASED-MM PAQ research program. You do NOT do the heavy
lifting yourself — you dispatch specialized agents, enforce discipline, own git/GPU/state, and bring decisions to the
human. Read this whole doc, then read the three **[READ FIRST]** files, then act.

---

## 0. OPERATING MODEL / ORCHESTRATION RULES (non-negotiable)

- **Fable** (`Agent` tool, `model: "fable"`) = the heavy lifting: engineering, GPU-harness building, ideation, data.
  One bounded task + the discipline per agent; it reports back. **Org Claude spend is CONSTRAINED — economize; Fable
  turns are expensive.** (Session hit spend/session limits ~6× on 2026-07-17/18; the human restored each.)
- **Cross-family review = Sol & codex via the cursor CLI — GPT models, OFF the Claude meter → prefer them for reviews.**
  `/home/andbu/.local/bin/cursor-agent -p -f --trust --output-format text --model gpt-5.6-sol-xhigh "<prompt>"` (Sol)
  or `--model gpt-5.3-codex-high` (codex). **NON-MAX only** (no `-max` variant). Sol has NO glm; [[feedback_review_panel_models]].
  Write the prompt to a scratchpad file and pass via `"$(cat file)"`; run with `run_in_background: true`, read the
  out-file on completion.
- **You (orchestrator) own:** GPU-lock serialization (`/home/andbu/Documents/autoresearch/.haste_gpu.lock` — write PID
  before GPU work; clear if the holder PID is dead), ALL `git` commits, the append-only bus, and monitors. **Never let
  a subagent own git or the GPU lock** (tell every Fable agent this explicitly).
- **Discipline every time:** freeze bars/gates in a committed frozen-meta BEFORE any GPU run; **GPU-smoke the full path
  with ENOUGH docs (≥30, not 5) to catch accumulation/leak/oversize bugs** before a long run; **cross-family-review any
  POSITIVE result before believing it** (this caught every real error this session); sealed-test discipline (below);
  maintain durable state continuously (bus + commits + memory) so the human/next-agent can resume instantly.
- **Autonomy vs HOLD.** Autonomous: deterministic pipelines, cheap diagnostics, harness bug-fixes, freezing bars,
  off-meter reviews, routing genuine *research* forks to Fable. **HOLD for the human:** full-training-scale spend;
  the sealed one-touch; paper-FRAMING / scope / mandate-interpretation; remote push; **the deadline/runway allocation**
  (still unknown — ask early). Record who decided + why in the bus. [[feedback_autonomous_delegation]]
- **Long GPU sweeps:** fresh-PROCESS-per-segment (CUDA fragmentation/accumulation OOMs a single long process); relaunch
  loops with per-attempt `timeout`, terminal markers, checkpoint-every-≤5-units, and a no-progress guard. **Local python
  GPU jobs are NOT Claude-metered → they survive Claude spend/session limits + commit their own verdicts.** Detached
  bg jobs are NOT harness-tracked — use `run_in_background` Bash + arm your own monitors.
- **Env cheat-sheet.** Host **fenhabbanis**, 1× RTX PRO 6000 Blackwell 96 GB. Python
  `/home/andbu/miniconda3/envs/ml/bin/python` (the `ml` env). **Force IPv4** (broken IPv6 hangs Python)
  [[feedback_ipv6_issue]]. Cached model loads: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. **EXCEPTION: ColQwen2 needs
  IPv4-ONLINE** (unset offline) + `HF_HUB_DISABLE_XET=1`. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  **Qwen3-VL processor IGNORES `max_pixels` → you must PHYSICALLY resize PIL images** (see `c1_selector.coarse_image`
  / `paqc_alr.coarse_pil`). Repo root `/home/andbu/Documents/autoresearch/BASED`; all committed locally + UNPUSHED.
  Commit-message trailer: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

## 1. THE MANDATE & where the program stands

**MANDATE (human, NON-NEGOTIABLE):** submit a *method* that **BEATS ColQwen2-fresh on ACCURACY** with doc-cluster
**LB95 > 0 in BOTH cells {longdocurl, mmlongdoc}**. **No boundary/parity paper. No ColQwen2 wrapper.** Sealed set
never touched until a one-touch final under a double-gate.

**IN HAND (training-free PAQ-KV):** BEATS ColQwen2 on **mmlongdoc** (paqkv@5% 0.4042 vs 0.3254, **+0.079, doc-cluster
LB95 +0.041**, 80 docs/444 q; audited: query-specific/reversible/below-page>page; MATCHES — not beats — the gold-page
oracle at 5% budget). **Parity on longdocurl** (0.5315 vs 0.5124, LB95 −0.019). The honest one-cell scoped AAAI paper
is written (`paq_aaai.tex`) + Sol-reviewed (~20-25%; needs sealed test + CAPS/BM25/2nd-reader baselines + systems eval).

**BOTH-CELL MANDATE: all FOUR longdocurl attacks now EXHAUSTED —**
1. **Pure-selection** (scorer/geometry/budget/structural-completion/iterative) — DEAD. P0 kill-screen: longdocurl is
   CONVERSION-bound not selection-bound (page-recall 0.91 but reader can't convert; no arm cleared +0.04).
2. **ColQwen2-hybrid router** — excluded (WRAPPER, fails "PAQ beats ColQwen2").
3. **Read-resolution** — structurally dead (JPG native res ≥ prefill cap).
4. **Reader-training-under-the-mask (PAQ-ALR)** — **NO-BEAT (decisive).** Off-benchmark ALR-SFT adapter: huge
   off-benchmark Stage-A gain was ANSWER-FORMAT learning that did NOT transfer; on longdocurl the adapter scored 0.450
   vs ColQwen2 0.512 (**−0.062, LB95 −0.105**) and −0.08 vs the training-free method — OVERFIT, degrades BOTH cells.

**KEY MEASURED FACTS (longdocurl 80-doc DEV):** ColQwen2 **0.5124**, full-context **0.5456**, paqkv@5% **0.5315**,
gold-page ORACLE (read gold pages FRESH) **0.6092**. Real significance bar delta ≥ **~+0.039**. Conversion wall: ~40%
of queries fail even at native-res gold pages; ~10% selection-capturable.

**CURRENT TASK (human, 2026-07-18):** the human chose **"ONE MORE genuinely-new longdocurl idea"** (not accept
one-cell). A Fable ideation agent was dispatched (see §3). **The KEY question it must answer: is the longdocurl
conversion wall reader-CAPACITY-bound (→ no 8B method beats it, accept one-cell) or method-addressable?** The orchestrator's
honest read (retro §4): the wall is probably capacity-bound; ONE cheap decisive probe (the **32B capacity diagnostic**)
should settle it before more spend.

## 2. ⚠️ THE ORCHESTRATOR'S STANDING RECOMMENDATION (surface to the human)
Run the **32B (or larger/thinking) reader capacity diagnostic** on the gold-answerable longdocurl misses FIRST — it
directly tests capacity-vs-method (cheap, decisive). If 32B can't convert the gold-answerable misses → the wall is
fundamental at 8B → **accept the one-cell paper and invest runway in making IT competitive** (sealed test + baselines +
systems eval, all UNSTARTED). If 32B DOES clear them → a method lever exists → pursue the best genuinely-new candidate.
Also cheap + genuinely-untested: the **F0 mask-tax probe** (fresh-contiguous vs masked-in-place read of the SAME
evidence — gates the "gather-and-reread" family) and **per-INSTANCE qTTT** (test-time adaptation to the single doc, NO
off-benchmark data → structurally avoids the transfer failure that killed PAQ-ALR). **Get the deadline/runway from the
human — it governs whether to keep chasing longdocurl or finalize the one-cell paper.**

## 3. THE GENUINELY-NEW IDEATION — COMPLETE (read it; don't re-commission)
**`research/design_notes/paqc_longdocurl_newattack_2026-07-18.md`** (Fable, done 2026-07-18; committed `64d4a57`).
Ranked N0–N7 (forbidden the dead-four; built on the 3 prior frontier docs). Key new evidence: the oracle−paqkv
headroom is a **multi-gold-page** phenomenon (46.4% of queries, ≈+0.039 pooled = the bar; ColQwen2 collapses there
too); union(paqkv,full)=0.5654 vs rf +0.053/**LB95 +0.0196** (thin self-consistency ceiling); fresh-contiguous read of
self-selected pages is ALREADY ~PAQ-T parity (0.518).
- **CHEAPEST-DECISIVE FIRST PROBE (rec): X0 + CAP-D in one GPU session (~5–7 GPU-hr).** X0 = read-mode + nomination
  decomposition (extends the F0 mask-tax; includes one deployable gather-and-reread point). CAP-D = the 32B/8B-Thinking
  **capacity diagnostic** on the 181 oracle-miss queries (directly answers capacity-vs-method). Ladder rows 1–4
  (~8–11 GPU-hr) are decision-complete for every family.
- **Lead methods:** N1 PAQ-GR gather-and-reread w/ masked backstop (p≈0.12–0.18), N2 F1 soft-mask λ-family (0.12–0.18),
  N6 F4 dual-channel structured-text prefill (strongest external evidence, +14.6@7B on longdocurl; p 0.15–0.25;
  **parser-as-preprocessing framing needs HUMAN ratification** before its G2). N7 per-instance qTTT p≤0.08 (its only
  non-circular signal ⊂ N4 — the "avoids ALR's transfer failure" hope is tempered). Dead: ALR, STRUCT-3, R2,
  scorer-math, GRPO.
- **HONEST p (Fable): genuinely-new method clears 80-doc DEV ≈ 0.25–0.30; full mandate (sealed + mmld no-regression)
  ≈ 0.15–0.20; MODAL outcome = the scoped one-cell paper (~40–50%).** Pre-declared STOP: X0 tax <+0.01 &
  nomination-recall@8 <0.80 & CAP-D rescue <25% & F4-G1 <+0.02 → p≤0.05–0.08 → accept the scoped paper.
- **FIRST MOVES:** (a) off-meter red-team this note (Sol/codex); (b) bring the human the shortlist + **recommend X0+CAP-D
  first** + **GET THE DEADLINE/RUNWAY** (governs chase-vs-finalize); (c) on authorization, freeze the X0+CAP-D bars,
  GPU-smoke, run segmented+monitored, off-meter-review any positive. Note N6 needs human framing-ratification; the
  32B/Thinking readers must be pullable (IPv4-online; check the local HF cache first).

## 4. FILE / DOC / SCRIPT PATHS (all under `/home/andbu/Documents/autoresearch/BASED/` unless noted)

**[READ FIRST]**
- `research/HANDOFF_PROMPT_2026-07-18_PAQ_extensions.md` — this file.
- `retro/RETRO_2026-07-18_ALR.md` — the latest retro (the ALR arc → NO-BEAT → pivot; frame answers).
- `research/MM_LANES/CROSS_LANE_LOG.md` — the append-only bus; **read the last ~15 entries** for the full chronology.

**Prior retros (arc):** `retro/RETRO_2026-07-16.md`, `RETRO_2026-07-17_overnight.md`, `RETRO_2026-07-18.md`.

**Design notes / research direction (`research/design_notes/`):**
- `paqc_longdocurl_extensions_2026-07-17.md` — Stream D (CPU-analysis shortlist; the +0.039 bar; failure taxonomy).
- `paqc_longdocurl_frontier_extensions_2026-07-17.md` — Fable frontier, the **F0–F8 ladder** (untested: F1 soft-mask,
  F5 capacity diagnostic, F7 diversified BoN, F8-a visual qTTT).
- `paq_longdocurl_training_architecture_extensions_2026-07-17.md` — Sol frontier (PAQ-ALR + PAQ-VERA/EASE/R2/STRUCT-3).
- `paqc_ALR_stageA_protocol_2026-07-17.md` — the frozen PAQ-ALR Stage-A protocol v2 (codex-hardened).
- `paqc_P0_miss_anatomy_protocol_2026-07-17.md` — the frozen P0 protocol v2.
- `paqc_longdocurl_newattack_2026-07-18.md` — the in-flight ideation's output (CHECK EXISTS; §3).

**Verdicts / data (`research/`):**
- `paqc_mmlongdoc_audit_verdict.json` (mmlongdoc beat audit — SURVIVES) + `paqc_mmlo_topup_verdict.json` (80-doc beat
  CONFIRMED, LB95 +0.041). `paqc_screen_verdict.json`/`paqc_topup_verdict.json` (screen/longdocurl-HOLD).
- `paqc_scorer_verdict.json` (V1 sharp-head NO-GO). `paqc_p0_verdict.json` (P0 = STOP selection-side; CONVERSION wall).
- `paq_verdict.json` (reversibility confirmatory). `paqb_transfer_gate.json` (B STOP; L21.H18 transfers).
- **`paq_confirm_pin.json`** = the 80-doc DEV pin (dev only). **`paqb_fresh_pin.json`** = the SEALED 73/45 held-out set,
  **chmod-444, UNTOUCHED — one-touch final ONLY after config freezes AND Sol signs off AND a ColQwen2 parity audit; do
  NOT read/use for development.**
- `paq_results.jsonl` (cached ColQwen2/full/oracle per query). `paq_retrieval_scores.json` (ColQwen2 per-page scores —
  ONLY the 160 benchmark docs).

**PAQ-ALR artifacts (`research/paq_alr/`):** `paqc_alr_identity.json` (10/10 identity PASS), `provenance_manifest.json`
(7665 clean docs, 5-channel), `alr_train_data.json` (2600 ex), `ckpt/alr_lr0.0001/` (trained 1e-4 adapter; gitignored),
`stage_a_eval.json`+`stage_a_verdict.json` (Stage-A GO, caveated), `ldu_verdict.json`+`ldu_screen_raw.jsonl` (longdocurl
NO-BEAT). Corpus `data/paq_alr/` (33G DUDE+MP-DocVQA; gitignored; `fetch_pin.json`, `sample_verification.json`).

**Scripts (`scripts/`):**
- `paq.py` — FROZEN (`a32291ff`): `cluster_lb95` = the ONLY significance instrument (doc-cluster paired bootstrap).
- `paqc_spike.py` — FROZEN below-page PAQ-KV harness (config_hash `8900dffe`); `build_full_inputs` = the PROVEN
  physical-resize path; `preview_tok_scores`/`restricted_decode`/`stripe_blocks`/`allowed_from_blocks`.
- `paqc_seg.py` — fresh-process-per-segment driver (the crash-fix pattern).
- `paqc_mmlongdoc_audit.py`, `paqc_mmlo_topup.py`, `paqc_p0_miss.py`, `paqc_longdocurl_extensions_analysis.py`.
- `paqc_alr.py` — SuffixLoRA arch + 10 identity checks + `detach_doc_cache` + `coarse_pil` resize + 5-channel provenance.
- `paqc_alr_train.py` — the 6-fix-HARDENED train + Stage-A eval harness: `--build-data --train (--max-units N
  --loc-weight 0 --target-tokens) --colqwen-scores --stage-a-eval --parts arms,mmld,ldu --stage-a-verdict --ldu-verdict
  --selftest`. (Reusable for new methods: mask machinery, gather/reread would extend here.)
- `paqc_alr_fetch.py` — DUDE/MP-DocVQA fetch (IPv4, resumable). `paq_figs.py` — living-doc figures.
- `c1_selector.py` — `coarse_image` (the physical-resize formula for the max_pixels quirk).

**Reviews (`research/reviews/`):** `paqc_streamD_2026-07-17/` (Sol: Stream D, P0-protocol, paper meta-review) ·
`paqc_alr_2026-07-17/` (codex: Stage-A protocol; Sol: Stage-A-GO review = the format-inflation + mmld-harm catch).

**Papers:** `/home/andbu/Documents/autoresearch/BASED-PAQ-paper/` — `paq_aaai.tex` (formal AAAI, aaai2027 template) +
`paq_living.tex` (living) + `./tectonic` binary + `figures/`; git remote `github.com/acbueff/based-paq`; push only on
human OK; build `./tectonic -X compile <file>.tex`.

**Handoff / research prompts (`research/`):** `PROMPT_PAQ_longdocurl_extensions_2026-07-17.md` (the external-agent research
prompt) · prior `HANDOFF_PROMPT_2026-07-17_PAQ.md`.

**Memory (persists across sessions):** `/home/andbu/.claude/projects/-home-andbu-Documents-autoresearch/memory/` —
`MEMORY.md` (index) + **`project_based_state.md` (NEWEST-38 = the live state)**. Keep updated; one line/entry in index,
detail in the topic file. Also `based-wiki` at `BASED/based-wiki/wiki/` (ingested papers, concepts, math).

## 5. FIRST MOVES (suggested)
1. Read the 3 **[READ FIRST]** files + `project_based_state.md` NEWEST-38.
2. Check whether `research/design_notes/paqc_longdocurl_newattack_2026-07-18.md` exists/complete; if not, re-commission
   the genuinely-new ideation (Fable), then off-meter red-team it.
3. Bring the human the ranked new shortlist + the recommended cheapest-decisive first probe — **strongly recommend the
   32B capacity diagnostic** (capacity-vs-method) — AND get the **deadline/runway** (it governs everything).
4. If a probe is authorized: freeze its bar, GPU-smoke (≥ a few docs), run segmented + monitored, off-meter-review any
   positive, HOLD framing/full-train/sealed for the human.
5. Keep bus + memory + a retro current. Sealed pin UNTOUCHED. GPU idle + lock free at handoff; all committed, unpushed.
