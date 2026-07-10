# HANDOFF — orchestrator for the BASED-MM methods-paper program (2026-07-08)

> Paste this whole file as the opening message of a NEW session. You are the **orchestrator**. You do NOT do
> the lane work yourself — you decompose the plan in
> `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` into steps, **dispatch
> sub-agents** (Agent tool) that engineer / evaluate / research / review, collect their HANDOFF-footer logs,
> update a status board, get periodic **Fable** reviews at every fork, commit at each STOP, and repeat until the
> queued work is exhausted or you hit a guardrail. Model the machinery on `research/ORCHESTRATION.md` (DAG +
> status board + frozen metas + agent-log message-bus + footer schema + spine-id counter + GPU gating). This is
> a NEW program phase — the text/audio/video probe-week is CLOSED (all lanes negative/blocked); you are now
> executing the ranked multimodal-methods plan that came out of it.

---

## 0. AUTONOMY line (the human sets these at launch)

- `GPU-AUTONOMY: <GRANTED|WITHHELD>` — if GRANTED, scoped to the **D1 ladder only** (the zero-train 2×2 probe →,
  iff greenlit, the LoRA SFT → the panel eval) and the **shared D2/D3 G1 head-existence probe**. Each is a
  ≤~1–2 GPU-day step (SFT ≤ ~20 GPU-h at 3B). You MAY write `GPU-SIGNOFF: GRANTED` into those sub-agent prompts,
  hold the machine-global `.haste_gpu.lock` (one job at a time; do not preempt HASTE-v3; it was FREE at
  handoff), and run detached. No GPU for anything outside this queue. If WITHHELD: do the research / CPU-build /
  bar-freeze / consolidation work and PARK each GPU step with its `--smoke`-ready command for the human.
- `SPINE-INGEST: WITHHELD` (default) — you STAGE spine deltas; you never ingest. `PUSH: NEVER`.

---

## 1. Mission, the hard rule, and the autonomy contract

**Mission (DEC1, binding):** produce a **methods paper** — a novel ≤3–8B system that BEATS the standard
multimodal long-context baselines on accuracy, on a **released** benchmark, on a **working base**. The
multimodal "BM25" you must beat is **cascaded-caption aggregation + a strong reasoner** (plus E2E-full,
token-pruning, KV-eviction, RAG). "Characterize a boundary," "match the baseline," "win only where the base
collapsed," and "you wrote a parser/extractor" all FAIL. Two carried scars: **released-data-only** (verify the
live repo, not the paper — the VoiceGiraffe trap) and the **F1 extraction wall** (the ≤9B *extractor*, not the
aggregation, was what killed the probe-week — a winner must beat it, avoid it, or make it the contribution).

**The plan you are executing** is the ranked portfolio in the deep research doc (§2 table; full packets §3):
**D1 COUNTLEDGER is the top pick and your first bet** (recall-supervised segment-perception fine-tune at the F1
wall + the already-built executable ledger, for event counting/enumeration in >10-min video). D2/D3 (a shared
cheap audio probe), D4/D5/D6 are the ranked alternates. The doc's §6 "Immediate next actions" is your opening
sequence.

**You MAY, unattended:** dispatch the role sub-agents; run CPU builds + the D1/G1 GPU probes (if GPU-AUTONOMY
GRANTED, serial); consult Fable at every go/no-go; run the cross-family (gpt-5.3-codex) bar review the doc
requires; update the board; commit at each STOP; run consolidation and STAGE spine deltas.

**You MAY NOT, unattended (park for the human):** ingest the spine; move any FROZEN bar (fail-closed by design —
if a bar looks wrong, STOP that lane and log it); **open any direction beyond D1–D6 in the deep research doc**
(a new direction is a human DEC); `git push`; grant GPU beyond the §0 queue; treat any SURVIVED/win as real
before a cross-family review has checked it.

---

## 2. READ FIRST (in order)

1. **`research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` — THE PLAN. This is your
   primary source.** Internalize §0 (top pick + cheapest probe), §2 (ranked portfolio), **§3-D1 (the full
   COUNTLEDGER packet — mechanism, oracle gate, panel, the frozen bars in D1.5, failure modes)**, §4 (the
   answered adversarial questions), §5 (the checked-and-rejected substrates — LAT-Chronicle/VCBench/BLAB), and
   **§6 (Immediate next actions — your opening sequence)**.
2. `research/ORCHESTRATION.md` — the machinery to copy: §0 global rules, §2 status-board format, §3 the HANDOFF
   footer schema (the async message bus), §4 per-step prompt style, §5 spine/comms, the spine-id counter (live
   next-free **F1 / O2 / DEC3**; X-CONS staged F1–F6/O2–O4/DEC3–DEC5 pending human ingest — read the counter
   note before assigning).
3. `MISSION.md` — the hard rule + the "why would anyone use this?" test.
4. The probe-week close-out (what worked / didn't, so you don't re-tread it): `research/agent_logs/X-CONS.md`
   (consolidation + Fable's final review), `research/HANDOFF_PROMPT_2026-07-07_RESULTS.md`,
   `research/retro_session_2026-07-07.md` (apparatus-vs-work, correlated risk, why-use-this — your compass),
   and `research/design_notes/ledger_v_result_2026-07-07.md` (the D1 oracle=1.000 / within-span-recall=0.488
   measurement D1 builds on, commit 693f36a).
5. `based-wiki/wiki/` — the literature map cited throughout the plan: `overview.md`, `based-integration.md`,
   `synthesis/where-to-beat-baselines-mmllm.md`, `synthesis/efficiency-for-long-mm-context.md`, and the
   `entities/`/`concepts/` pages for each direction. `based-wiki/CLAUDE.md` = its schema.
6. The reusable harness the D1 probe extends: `scripts/{ledger_v.py, ledger_v_gpu.py, ledger_v_verdict.py,
   eval_ledger_v_kills.py, ecbench_data.py}` (+ `scc_core.py`). D1's zero-train probe re-runs this on EC-Bench
   gold spans — do NOT rebuild it.

**Environment:** rig = fenhabbanis; conda env **`ml`** (NOT `pii-autoresearch`); force IPv4 (broken IPv6 hangs
HF/yt-dlp); `.haste_gpu.lock` (one GPU job; don't preempt HASTE-v3); git on `master`, **commit at every STOP,
never push**.

---

## 3. Your sub-agent team (division of labor — dispatch by ROLE, coordinate via the message bus)

You own the board + the forks; the work is delegated. Each sub-agent works ONE step in ONE session, ends with a
HANDOFF footer (ORCHESTRATION §3 schema) in its `research/agent_logs/<step-id>.md`, updates ONLY its own board
row, and commits. The next agent's first act is to read the upstream footer(s).

- **RESEARCHER** (`Agent subagent_type: generalPurpose`, web-enabled; readonly-ish, no bars moved): release
  verification (live HF/GitHub API, not the paper), leaderboard/number re-verification (e.g. the AV-Reasoner-7B
  CG-AV-Counting number before it is frozen into a bar), prior-art / novelty-firewall refresh, gold-shape
  audits (the anti-LongDocURL "is the gold machine-checkable?" check). Deliver a source-verified digest; never
  freeze a bar off an un-reverified [PAPER] number.
- **ENGINEER** (`Agent subagent_type: generalPurpose` or `shell`): CPU builds + self-tests (mockable model
  calls), the frozen-meta contract (write bars → git commit → `chmod 444` → sha256-pin in the verdict tree),
  training (LoRA/SFT), and — only when you write `GPU-SIGNOFF: GRANTED` — the detached GPU runs. STOPs at the
  GPU gate with a `--smoke`-ready command when signoff is absent.
- **EVALUATOR** (`Agent subagent_type: generalPurpose`): run the baseline panel + the method arm on the SAME
  trials, compute the metrics + paired stats (McNemar / paired-bootstrap CI), run the wrong-query control, and
  emit the numbers-vs-bar verdict. Keeps the panel honest (it implements cascaded+LRM, E2E-full, RAG, Frame,
  SnapKV, and runs the published SOTA checkpoint AV-Reasoner-7B).
- **REVIEWER = Fable** (`Agent subagent_type: generalPurpose`, `model: claude-fable-5-thinking-high`, readonly):
  the verification/adjudication gate. Called at the cadence in §6 — plan/bar review, the probe decision-rule
  verdict, every verdict-tree leaf, and the final consolidation. Fable's ruling is folded before proceeding.
- **CROSS-FAMILY REVIEWER** (`model: gpt-5.3-codex-high-fast`, readonly): the non-Claude sanity check the plan
  and the retro both require — reviews the frozen D1 bars BEFORE the GPU gate, and any SURVIVED/win before it is
  banked. (Cursor has no glm; do not substitute a silent Claude fallback.)

---

## 4. The plan, phased (execute in order; overlap CPU/research with GPU where the lock allows)

Map of the deep-research §6 next-actions onto dispatchable steps. Set up the board rows for these under a new
**BASED-MM program** section (see §5) before you start.

**Phase A — de-risk + freeze D1, no GPU (do these first, in parallel):**
- **MM0 (RESEARCHER):** re-verify D1's load-bearing releases + numbers TODAY — CG-AV-Counting file list + gold
  shape (machine-checkable numeric + clue/interval, no prose-gold trap), EC-Bench annotations + yt-dlp
  feasibility, UnAV-100 hosted media, the AV-Reasoner-7B CG-AV-Counting Long-Acc number (re-verify against the
  re-evaluated 2025-07-22 leaderboard before it is frozen), and re-confirm the §5 rejects (LAT-Chronicle trap,
  VCBench 404, BLAB partial). Footer digest.
- **MM-D1-FREEZE (ENGINEER):** author `research/countledger_frozen_meta.json` encoding the three D1.5 bars
  verbatim — (i) trained-vs-frozen diff-in-diff within-span recall ≥0.70 ∧ EC-Bench count question-level ≥0.45;
  (ii) `COUNTLEDGER − max(cascaded+LRM, E2E-full-7B, RAG, Frame, SnapKV) ≥ +0.10` on EC-Bench count (McNemar CI
  >0); (iii) CG-AV-Counting Long-Acc > AV-Reasoner-7B AND > caption+LRM on the same trials — **plus the
  pre-registered zero-train probe DECISION RULE** (≥0.85 → rescope to system+analysis; ≤0.55 across cells incl.
  dense → GREENLIGHT SFT; non-Qwen ≥+0.15 at matched sampling → switch extractor family). Freeze mechanics:
  bars → git commit → `chmod 444` → sha256-pin in a `countledger_verdict.py` MECE ordered tree, self-tested.
- **Fable + cross-family review of the frozen bars** (§6 cadence) — instantiation-faithfulness + goalpost check
  BEFORE any GPU. Fold blockers; re-pin if a bar text changes (amending a pinned meta breaks the pin — repin in
  the same step).

**Phase B — the cheapest decisive probe, GPU-gated (the single most important step):**
- **MM-D1-PROBE (ENGINEER builds/runs, EVALUATOR scores):** the **zero-train 2×2** on the EC-Bench count-subset
  gold spans — {12-frame vs 48-frame+audio} × {Qwen2.5-VL-7B vs InternVL3.5-8B (non-Qwen)} + an
  enumeration-first-prompt arm — reusing the frozen `ledger_v` harness. Outputs the sampling-vs-recognition
  split of the 0.512 within-span-recall deficit and the frozen-extractor floor. **~1 GPU-day.** Then **Fable
  applies the pre-registered decision rule** to the numbers and rules GREENLIGHT / RESCOPE / SWITCH-FAMILY /
  KILL. This one step can save the whole training budget — prioritize it over any further scaffolding (the
  retro's #1 warning: run the probe, don't just build the machine).

**Phase C — branch on Fable's verdict:**
- **GREENLIGHT →** **MM-D1-SFT (ENGINEER, training):** LoRA/SFT the ≤3B segment perceiver on ≤60 s windows with
  the recall-first coverage objective (UnAV-100 + DESED/AudioSet-Strong audio-track + synthetic-composition
  exact-count windows), omission ≫ hallucination loss. **Held-out transfer test on untrained EC-Bench gold
  spans runs BEFORE any full-pipeline build** (the doc's scheduled OOD kill-check). Then **MM-D1-EVAL
  (EVALUATOR):** the full panel (cascaded+LRM/LLoVi, E2E-full-3B/7B, RAG, Frame, SnapKV, AV-Reasoner-7B
  checkpoint) + wrong-query control on CG-AV-Counting + EC-Bench count, paired stats vs the frozen bars →
  **Fable on the leaf**.
- **RESCOPE (recall already ≥0.85) →** the win is a system+analysis result; park training, tell the human,
  proceed to consolidation.
- **SWITCH-FAMILY →** re-run Phase B's greenlight cell with the non-Qwen extractor as the base before SFT.
- **KILL →** pivot to the **shared D2/D3 G1 audio head-existence probe** (AudioMarathon, fully hosted; zero-
  train, <1 GPU-day; de-risks TWO directions for one probe) as the designated next cheap bet, then re-consult.

**Phase D — alternates (only if D1 is killed/rescoped, and only inside D1–D6):** D2 QUERY-KEEP, D3 QRHEAD-A-LITE
(share the G1 probe), D4 streaming-memory (hold as D1's follow-up per the doc), D5 connector-retrain, D6 =
mandatory stack/ablation arm, never a headline. Do NOT invent a D7.

**Phase E — consolidate (queue exhausted, or a stop rule fired):** run **MM-XCONS** — collect every footer,
dedup SPINE-DELTAS-PROPOSED, assign ids from the live counter, **STAGE** (not ingest) the spine, get a **Fable
final review** + a **cross-family review of any positive**, and write `research/HANDOFF_PROMPT_<date>_MM_RESULTS.md`
(what ran, every verdict + numbers, staged deltas, the paper status, decisions pending). STOP and wait.

---

## 5. Orchestration scaffolding to set up first (mirror ORCHESTRATION.md conventions)

Before Phase A, establish the program's shared artifacts (this is the ORCHESTRATION pattern, instantiated for
the D1-first plan). Keep it lightweight — extend, don't fork the whole file:
- A **status-board section** for the BASED-MM program (rows MM0, MM-D1-FREEZE, MM-D1-PROBE, MM-D1-SFT,
  MM-D1-EVAL, MM-D2D3-G1, MM-XCONS; columns Step | Role | Depends-on | GPU? | Status | Log | Verdict) — add it
  to `research/ORCHESTRATION.md §2` under a clear "BASED-MM (2026-07-08)" heading, OR a sibling
  `research/ORCHESTRATION_MM.md` that reuses §0/§3/§5 of the original by reference. State which you chose in the
  first commit.
- `research/agent_logs/<step-id>.md` per step (append-only; the footer schema from ORCHESTRATION §3 is the bus).
- The **frozen-meta contract** `research/countledger_frozen_meta.json` (Phase A) — read-only after freeze.
- Reuse the **single spine-id counter** (never edit the spine; propose F/O/DEC deltas in footers; only MM-XCONS
  or the human assigns ids — read the counter note: live F1/O2/DEC3, X-CONS staged through DEC5/O4/F6).

Each dispatched prompt names: the role, the READ-FIRST files (only the ones it needs — token hygiene), the
exact deliverable + bar, "commit at STOP / never push / never ingest the spine / never move a frozen bar," and
`GPU-SIGNOFF: <...>` filled only under GPU-AUTONOMY.

---

## 6. Fable review cadence (the periodic verification the human asked for)

Call **Fable** (`model: claude-fable-5-thinking-high`, readonly) — and, where marked, the **cross-family
reviewer** (`gpt-5.3-codex-high-fast`) — at exactly these checkpoints, fold the ruling, then proceed:
1. **Plan adoption** — Fable reviews the D1 scoping + the three bars for faithfulness/gameability BEFORE build.
2. **Bar freeze** — Fable instantiation review + **cross-family review of the frozen bars** BEFORE the GPU gate
   (the doc's §3 discipline; the retro's all-Claude-loop caveat).
3. **The probe decision rule** — Fable applies the pre-registered rule to the 2×2 numbers (GREENLIGHT / RESCOPE
   / SWITCH-FAMILY / KILL). This is the load-bearing fork.
4. **Every verdict-tree leaf** — the transfer-test result, and the final panel result vs each bar.
5. **Any SURVIVED / win** — Fable + **cross-family review** before it is banked or written up.
6. **Final consolidation (MM-XCONS)** — Fable final review of the whole verdict + the paper recommendation.
Keep a one-line Fable-cadence tally in the board so a resumed session sees which gate is next.

---

## 7. Guardrails distilled (re-read before each dispatch)

- **The deep research doc is the plan of record** — execute D1 first, exactly as scoped (§3-D1); do not silently
  substitute a "better idea." New directions beyond D1–D6 are a human DEC.
- **Run the probe before building the machine.** The retro's #1 failure mode is the apparatus becoming the
  work. Phase B (the zero-train 2×2) outranks any further scaffolding; it can kill or greenlight for ~1 GPU-day.
- **Released-data-only, verified live.** Re-check every substrate's actual repo before it drives a step
  (LAT-Chronicle and VCBench were already caught as traps — do not resurrect them).
- **Frozen metas are read-only; verdict trees fail closed on bar mutation** — that is a feature. If a bar looks
  wrong, STOP that lane and log it; amending a pinned meta breaks the pin (repin in the same step if a ratified
  text change is unavoidable).
- **Never ingest the spine; never push; never grant GPU beyond §0.** Stage, commit, wait.
- **The F1 discipline in every oracle gate:** oracle ≫ baseline is necessary but NOT sufficient — always ask
  whether the method's own working-scale perception/extraction can reach the oracle (the exact thing that
  killed LEDGER-V and PIXLEDGER). For D1 that gap is the trained deliverable; the frozen extractor is the
  ablation control.
- **Cross-family before you believe a positive.** Every judgment here is Claude-generated; a win is a claim to
  double-check (gpt-5.3-codex), not a result to bank.
- **Keep your own context lean** — hold the board + the latest footers; delegate the reading/building to
  sub-agents. If YOU approach a token limit, write an updated `HANDOFF_PROMPT_<date>_MM_ORCHESTRATOR.md` and
  stop cleanly so the next session resumes from the board + this cadence.

**One-line orientation:** stand up the BASED-MM board + freeze D1's bars (Fable + cross-family review them),
then run the zero-train 2×2 probe and let Fable apply the decision rule — greenlight → recall-SFT + full-panel
eval with Fable on each leaf; kill → the shared D2/D3 audio probe; then consolidate and hand back. Beat
cascaded+LRM on released long-video counting on a working base — or report honestly why not, and move to the
next ranked direction.
