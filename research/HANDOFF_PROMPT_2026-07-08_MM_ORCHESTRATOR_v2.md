# HANDOFF — BASED-MM orchestrator, continuation (2026-07-08, v2)

> Paste this whole file as the opening message of a NEW session. You are the **orchestrator** (Opus 4.8) of the
> BASED-MM methods-paper program. Phase A is DONE (D1 COUNTLEDGER bars are FROZEN + reviewed); Phase B (the
> decisive zero-train 2×2 probe) is built but its GPU smoke run FAILED on a data-loader bug. Your first job is to
> fix that, run the probe, and let Fable apply the pre-registered decision rule. You decompose, dispatch role
> sub-agents, collect their HANDOFF footers, keep the board + Fable-cadence tally current, commit at each STOP,
> and never push / never ingest the spine / never move a frozen bar. The original program spec is
> `research/HANDOFF_PROMPT_2026-07-08_MM_ORCHESTRATOR.md` (§1 mission, §4 phases, §6 cadence, §7 guardrails) —
> this v2 is the resume point + the model-role strategy the human has since set.

---

## 0. AUTONOMY (already set — carry forward)

- `GPU-AUTONOMY: GRANTED`, scoped to the §0 queue: the D1 ladder (zero-train 2×2 probe → iff greenlit, LoRA SFT
  ≤~20 GPU-h → panel eval) + the shared D2/D3 G1 head-existence probe. One job at a time on `.haste_gpu.lock`
  (don't preempt HASTE-v3), detached. No GPU outside this queue; a new direction beyond D1–D6 is a human DEC.
- `SPINE-INGEST: WITHHELD` — stage deltas, never ingest. `PUSH: NEVER`. Commit at every STOP.
- GPU is FREE (RTX PRO 6000 Blackwell, 97 GB); the stale smoke lock has been released.

---

## 1. Model-role strategy (the human's token-efficient, role-based workflow — apply it)

Do NOT use every model for every task. Keep shared context compact (board + latest footers + design notes +
diffs, never the whole repo). Assign by role:

- **Fable (`claude-fable-5-thinking-high`) — high-leverage reasoning only.** The load-bearing forks:
  plan/architecture, bar-faithfulness/gameability review, **the probe decision-rule verdict (gate #3)**, every
  verdict-tree leaf, conceptual blockers, and any redesign. Do NOT use Fable for routine edits or minor review.
- **Opus 4.8 (you, `claude-opus-4-8-thinking-high`) — orchestrator + primary engineer.** Maintain the board,
  break work into steps, do/dispatch implementation, keep continuity, prepare compact review packets. Escalate to
  Fable only when the direction is unclear, an approach is failing repeatedly, or a new subsystem needs design.
- **Opus 4.6 (`claude-4.6-opus-high-thinking`) — conservative code reviewer.** Give it focused packets (intended
  behavior + relevant files + diff), not the repo. Ask it to critique (correctness, regressions, edge cases,
  overengineering, plan-alignment), not rewrite. Use for: the probe harness + verdict-tree code, SFT training
  code, eval-panel code.
- **GPT-5.5 (`gpt-5.5-medium`) — second-pass reasoning/architecture auditor + the non-Claude cross-family check.**
  Use for: skeptical review of any SURVIVED/win before it is banked, "does this satisfy the DEC1 requirement /
  hidden assumptions" audits, architecture decisions. This is now the **cross-family reviewer** role at the
  cadence gates (the retro's all-Claude-loop guard). (`gpt-5.3-codex-high-fast` remains an acceptable substitute
  for code-heavy cross-family review; do not silently fall back to a Claude model for a cross-family slot.)
- **composer-2.5-fast — cheap bulk implementation** when a build is well-specified and a stronger model isn't
  needed (this session used it successfully to rebuild the probe harness + the repin after a usage-limit death).

Escalation: 4.8 → Fable when stuck/ambiguous/new-design; 4.8 → (Opus 4.6 | GPT-5.5) review when a diff is ready,
a leaf is reached, or a positive is about to be banked. Keep a one-line note of which model did what in the log.

---

## 2. READ FIRST (only these — token hygiene)

1. `research/ORCHESTRATION_MM.md` — the board (rows MM0…MM-XCONS), the Fable-cadence tally (gates #1/#2 done;
   **#3 = the probe decision rule is next**), the spine-id counter note. **This is your primary state.**
2. `research/agent_logs/MM-D1-PROBE.md` (footer) — the probe build + the exact GPU-RUN-CMD + the smoke failure.
3. `research/countledger_frozen_meta.json` (FROZEN, chmod 444, pin `8f5b28b3…`) + `scripts/countledger_verdict.py`
   (the code-bound MECE verdict tree; dual-pinned; `decision_rule()` is what Fable's gate #3 consumes) +
   `research/countledger_probe_pins.json` (pin `a182180d…`, N=821, trial_id_hash `c45e3301…`).
4. `research/design_notes/mm_d1_fable_gate1_ruling_2026-07-08.md` + `..._gate2_ruling_2026-07-08.md` — the folded
   review rulings (what the bars mean + why).
5. `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` — §3-D1 (the plan of record) +
   §6 (next actions). Treat [PAPER] numbers as re-verify-before-use (MM0 already found one wrong: AV-Reasoner
   comparator is **Long-Acc 22.30**, not 35.83).
6. `retro/2026-07-08_session_mm-orchestrator-d1-freeze.md` — this session's retro (what's uncertain).
7. Harness: `scripts/{countledger_probe.py, countledger_probe_gpu.py, ledger_v.py, ledger_v_gpu.py,
   ecbench_data.py, scc_core.py}`.

**Environment:** rig = fenhabbanis; conda env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`, NOT
`pii-autoresearch`); force IPv4; `.haste_gpu.lock` = one GPU job; git on `master`, commit at every STOP, never push.

---

## 3. IMMEDIATE next action — fix the probe, then run it (FIX-FIRST, then NUMBERS)

The zero-train 2×2 probe is the single most important step (retro's #1 lesson: run the probe, don't just build
the machine). It is ~1 GPU-day and can KILL or GREENLIGHT the whole D1 premise before any training.

1. **Fix the smoke bug (ENGINEER — Opus 4.8 or composer-2.5-fast).** GPU smoke failed in
   `countledger_probe.py::rows_for_pins()`: `pinned item_ids missing from loaded rows: ['1003','1005',…]`. Both
   models loaded fine (Qwen2.5-VL-7B + InternVL3.5-8B). Root cause is an id-key / subset mismatch between the
   `--pin-trials` load path (pinned 821) and the `--run` load path (loads a different/smaller row set), possibly
   with `--smoke` not subsetting the pin list. Diagnose from source; the fix is likely (a) make `--smoke` slice
   the pin list to the K rows it actually loads, and/or (b) make `--run` load the same count-subset superset
   `--pin-trials` used before filtering, and/or (c) reconcile `item_id(row)` keying. Keep the probe output RAW
   (per-cell recall/precision/question-level; no bar thresholds — the decision rule is applied separately).
   Re-run CPU self-test; commit.
2. **Confirm the real N.** The retro flags that N=821 is "pinned by fetchability metadata" but the probe-week
   only got N≈47 download-complete at ~50 KB/s, and `manifest_hash` is still null. Decide + record the effective
   downloadable N; a real download-verify pass sets the manifest hash. Every downstream CI depends on this.
3. **Re-run GPU smoke → then the full detached 2×2** (hold `.haste_gpu.lock`, IPv4, `ml` env; GPU-RUN-CMD is in
   the MM-D1-PROBE footer). EVALUATOR scores the RAW per-cell numbers.
4. **Fable gate #3 (decision rule) — high-leverage, load-bearing fork.** Feed Fable the 2×2 numbers; it applies
   the pre-registered MECE rule via `countledger_verdict.py decision_rule()`: **RESCOPE** (best cell ≥0.85) /
   **GREENLIGHT** (0.55<cell<0.85, bar-i re-anchored / or ≤0.55) / **SWITCH-FAMILY** (non-Qwen ≥+0.15 composes) /
   **KILL**. Fold the ruling; fill `best_zero_train_cell` into `countledger_probe_pins.json` by formula and repin.

## 4. Then branch (Phase C — original handoff §4)

- **GREENLIGHT →** MM-D1-SFT (ENGINEER: LoRA/SFT the ≤3B segment perceiver, recall-first objective; UnAV-100 +
  synthetic-composition; omission≫hallucination). **Held-out transfer test on untrained EC-Bench gold spans
  BEFORE any full-pipeline build** (scheduled OOD kill-check). Then MM-D1-EVAL (EVALUATOR: full panel + wrong-
  query control on CG-AV-Counting + EC-Bench count, paired stats vs the frozen bars). Fable on each leaf; Opus
  4.6 reviews the training/eval code; GPT-5.5 audits any positive before it is banked.
- **RESCOPE (recall already ≥0.85) →** system+analysis result; park training; tell the human; go to consolidation.
- **SWITCH-FAMILY →** re-run the greenlight cell with the non-Qwen extractor as base before SFT.
- **KILL →** pivot to the shared **D2/D3 G1 audio head-existence probe** (AudioMarathon, fully hosted; zero-train,
  <1 GPU-day; de-risks two directions), then re-consult. Do NOT invent a D7; alternates live only inside D1–D6.

## 5. Consolidate (Phase E — when the queue is exhausted or a stop-rule fires)

Run **MM-XCONS**: collect every footer, dedup SPINE-DELTAS-PROPOSED, assign ids from the live counter (from
F7/O5/DEC6, treating the X-CONS staged block as reserved), **STAGE** (not ingest) the spine, get a Fable final
review + a GPT-5.5 cross-family review of any positive, and write `research/HANDOFF_PROMPT_<date>_MM_RESULTS.md`.
STOP and wait for the human.

---

## 6. Guardrails (re-read before each dispatch)

- **Run the probe before building more machine.** Numbers from the 2×2 outrank any further scaffolding.
- **The deep-research doc is a prior, not ground truth** — re-verify [PAPER] numbers live before they anchor a
  bar or the write-up (MM0 already caught the 35.83→22.30 error).
- **Frozen metas are read-only; the verdict tree fails closed on bar mutation.** If a bar looks wrong, STOP that
  lane and log it; a ratified text change requires a deliberate repin in the same step (the chmod-444 meta is
  `root:root` — `rm`+rewrite, the dir is user-owned, then re-`chmod 444` + repin the sha256 in the verdict tree).
- **Cross-family before you believe a positive** (now GPT-5.5): every judgment here is Claude-generated; a win is
  a claim to double-check, not a result to bank.
- **Released-data-only, verified live.** Never ingest the spine; never push; never grant GPU beyond §0.
- **Keep your context lean.** Hold the board + latest footers; delegate reading/building. If you near a token
  limit, write an updated `HANDOFF_PROMPT_<date>_MM_ORCHESTRATOR_v3.md` and STOP cleanly.

**One-line orientation:** fix the probe's `rows_for_pins` loader bug → run the zero-train 2×2 → Fable applies the
decision rule (gate #3) → greenlight: recall-SFT + full-panel eval with Fable on each leaf and GPT-5.5/Opus-4.6
review; kill: the shared D2/D3 audio probe; then consolidate and hand back. Beat cascaded+LRM on released
long-video counting on a working base — or report honestly why not.
