# HANDOFF — BASED-MM orchestrator, continuation (2026-07-11, v4) — for claude-code

> Paste as the opening message of a NEW session. **You are the orchestrator (Opus 4.8) of the BASED-MM
> methods-paper program in claude-code.** Phases done: D1 bars FROZEN (gate #1/#2), zero-train 2×2 probe →
> GREENLIGHT_LOW (gate #3), repin→505, and the decisive **CP-0 v2 zero-train gate has RUN + been ruled**
> (gate #4). **The human has FUNDED the staged SFT.** Your job (Phase C, staged): build **MM-D1-SFT**
> (a recall-first, precision-preserving asymmetric-loss LoRA) → first LoRA → the pre-registered **CP-A**
> first-LoRA kill → iff it passes,
> the panel eval with the ratified wrong-input rider. Predecessors: `..._v3.md` (repin→SFT leg), `..._v2/_.md`.

## 0. AUTONOMY (carry forward)
- `GPU-AUTONOMY: GRANTED`, scoped to the D1 ladder. The human funded the STAGED SFT: first LoRA + CP-A kill
  (~5–7 GPU-h) is authorized; the FULL panel eval is a further step after CP-A passes. One GPU job on
  `.haste_gpu.lock` (currently FREE, lock removed 2026-07-11), detached, checkpointed, `ml` env, offline flags.
- `SPINE-INGEST: WITHHELD`. `PUSH: NEVER`. Commit at every STOP. Surface a beat before the full panel-eval spend.

## 1. STATE — what CP-0 established (internalize)
CP-0 v2 (paired-wrong-input-null perception gate; frozen `research/countledger_cp0_gate_meta.json` sha
`5aa2f54d…`, companion `2d04e951…`) ran on the 505 both Qwen arms → **HUMAN_FABLE_LEAF / mixed**. Fable gate #4
(FAITHFUL, bit-identical re-score):
- **Pump REFUTED (the strong result):** LIFT +0.67 (union) / +0.43 (elbow) over a VALID null ~0.06 — the model
  genuinely perceives the queried events. Not a count-prior artifact.
- **But the base is short of the bar in a single decode:** frontier tops at ~(0.42 recall, 0.91 precision); no
  (0.65,0.90) point. Union 0.71 was **SPRAY-inflated** (1.85× over-emission; label-only cap → fake coverage) —
  do NOT read "union 0.71 ≈ bar 0.70" as reachability. **Q-leg is the binding wall** (0.176→0.45, oracle ceiling
  ~0.68). **P(bar i honest) ≈ 0.04–0.05; P(DEC1 win) ≈ 0.02; P(MECHANISM_ONLY) ≈ 0.10 (modal positive, NOT a
  DEC1 win).** Full ruling: `agent_logs/MM-D1-SFT.md` (FABLE GATE-#4 RULING block) + `design_notes/
  cp0_redesign_v2_2026-07-11.md` + `cp0_xfamily_sol_review_2026-07-10.md`.

## 2. IMMEDIATE next actions (in order)
### 2a. BUILD MM-D1-SFT (ENGINEER; Fable already plan-reviewed, ADOPT-WITH-CHANGES — do NOT re-dispatch the
plan review; Fable's next role is the CP-A leaf)
Plan of record = `design_notes/mm_d1_sft_plan_2026-07-10.md` (the "FABLE PLAN-REVIEW RULING" block is the
operative spec — the 6 MUST-FIXes SFT-MF-1..6). Base **Qwen2.5-VL-7B** (family HELD). **PRIMARY ARM (MF-6):
pre-declare `12f_qwen`** (12 frames, no audio) — CP-0 showed 48fa ≈ 12f everywhere (union 0.709 vs 0.712) so
audio+4× frames buy nothing, and 12f is cheaper + had marginally better greedy P/R; this is also CP-A's matched
eval config. **Recall-first, precision-PRESERVING** asymmetric set loss (reuse `scripts/exhaust_set.py`;
**re-derive the β map — the stale 0.984/0.85 anchor is a bug, SFT-MF-3**). Substrate UnAV-100 + synthetic composition (`scripts/forge_compose.py`),
with **training negatives (SFT-MF-2)** + **paraphrase text-axis hygiene (SFT-MF-5)** + a frozen **DEV split**.
Reuse the decode path in `scripts/countledger_probe_gpu.py`, LoRA pattern in `scripts/run_lora_adaptation.py`.
CPU-first (`--selftest`), Opus-4.6/codex code review before GPU. Report precision + ext/gold every checkpoint
(SFT-MF-1/MF-C anti-pump; the frontier proves precision is the wall).

### 2b. CP-A — the first-LoRA KILL (PRE-REGISTERED already; MF-4)
After the first LoRA: eval GREEDY on the pinned 505 at the SFT's matched config + re-run the paired wrong-input
null. **CONTINUE iff ALL:** (a) greedy within-span recall @P≥0.90 **≥ 0.51**, (b) EC-Bench count **Q ≥ 0.25**,
(c) **LIFT held** (null recall < 0.15). Else KILL D1 (a complete, citable trained-negative). Fable rules the
CP-A leaf (gate #4). Reuse `scripts/cp0_run.py`/`cp0_gate.py` for the null re-run. Thresholds are FROZEN in the
SFT log — do not tune them to the result.

### 2c. If CP-A passes → panel eval (bars i/ii/iii) — surface a beat first
Apply the **RATIFIED wrong-input RIDER** at bar-(i) certification: bar (i) REQUIRES the paired wrong-input LIFT
control, BINDING (null within-span recall ≤ 0.15 at the certification decode, else bar (i) = INVALID). This
AMENDS the DEC1 frozen bar (i) → a deliberate re-freeze of `countledger_frozen_meta.json` (chmod-444 root:root:
rm+rewrite+re-chmod+repin `PROBE_PINS`/verdict sha) done at certification. Then the full frozen panel per
`countledger_frozen_meta.json` bars (ii)/(iii) — Fable gate-#4 leaves + Sol cross-family (gate #5) before banking.

## 3. Model-role strategy (verified + validated this program)
Fable (`claude-fable-5-thinking-high`) — plan/verdict/leaf forks. Opus 4.8 (you) — orchestrator+engineer.
**Cross-family via `cursor-agent` (`/home/andbu/.local/bin/cursor-agent`, not on PATH):** concept/leaf audits →
**`gpt-5.6-sol-xhigh`** (retires 5.5); code review → **`gpt-5.3-codex-high`** (no 5.5/6 codex exists). Terra NOT
reachable. Invoke `-p -f --output-format text --model <m>` from an isolated empty dir; silent-fallback guard
(verify non-Claude self-ID). Both slots earned real catches (Sol: the label-only CP-0 BLOCKER; codex: 3 latent
scorer bugs). Opus-4.6 not selectable here → codex covers code review. Full note: `ORCHESTRATION_MM.md §2`.

## 4. Guardrails
- **Precision + Q are the walls, not recall** — the frontier proves it. The anti-pump ext/gold + the binding
  wrong-input LIFT rider are load-bearing; the asymmetric loss pushes toward the exact over-emission label-only
  precision can't police.
- Frozen artifacts read-only (`countledger_frozen_meta.json` DEC1 bars; `countledger_cp0_gate_meta.json` +
  companion CP-0). Bar changes = a Fable/human DEC (rm+rewrite+re-chmod+repin). Released-data-only; never push;
  never ingest the spine; commit at every STOP; one GPU job on `.haste_gpu.lock`.
- Data-rot: 505 is today's N (62% downloadable); tar+sha256 the ~2118 cached sections as the repro artifact
  (Fable missing-item #3, still open).
- Non-blocking reconcile: CP-0 run_log `sections_ok 2077/fail 55` vs cache `2104/2104` (verdict inputs
  unaffected: n=505/505, n_lift=475 exact).

## 5. Environment
Rig fenhabbanis; GPU RTX PRO 6000 97 GB (FREE); env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force
IPv4; repo `/home/andbu/Documents/autoresearch/BASED` (branch `master`). GPU runs: offline flags
`HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1`, `num_return_sequences=k` shared prefill, per-question checkpoint+resume,
`_cuda_cleanup` (memory peaked ~92→52 GB on CP-0 — bounded), a completion watcher (Bash `until`-loop by PID —
does NOT survive a session boundary; re-arm or check the live process on resume).

## 6. Live commit tail (this session, unpushed on master)
`b4af42e` gate-#4 ruling · `60bc667` CP-0 result · `0505d03` CP-0 freeze · `28fefc1` codex fold · `dc3d654`
CP-0 build · `ddb6576`/`9bc6d5c`/`8154409` v2 spec+Fable · `dc35b70` repin-505. Spine ids still PROPOSE-only
(MM-XCONS assigns from F7/O5/DEC6). CP-0 raw records `cp0_v2_results.json.raw.json` (7.5 MB) left uncommitted
(re-scorable via `cp0_gate.py --score`).

**One-line orientation:** CP-0 proved the model perceives (pump dead) but can't produce it precisely
(frontier ~(0.42,0.91), Q-wall) → P(DEC1)≈0.02; human funded the STAGED SFT → build the recall-first,
precision-preserving asymmetric-loss LoRA (6 MUST-FIXes, primary arm 12f_qwen) → the PRE-REGISTERED CP-A
first-LoRA kill (recall≥0.51@P≥0.90 ∧ Q≥0.25 ∧ LIFT
held) → iff pass, panel eval with the ratified binding wrong-input rider. Cheap, staged, definitive; a clean
CP-A kill is itself a strong trained-negative.
