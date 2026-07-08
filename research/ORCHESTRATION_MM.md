# ORCHESTRATION — BASED-MM methods-paper program (2026-07-08)

Coordination hub for the **multimodal long-context methods-paper** program that opened after the text/audio/video
probe-week closed (all lanes negative/blocked — see `ORCHESTRATION.md` + `agent_logs/X-CONS.md`). The plan of
record is `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` (D1 COUNTLEDGER first;
D2–D6 ranked alternates). This file is a **sibling** of `ORCHESTRATION.md` and **reuses its §0 (global rules),
§3 (HANDOFF footer schema), and §5 (spine/comms strategy) by reference** — read those there; only the
program-specific board, cadence, and counter note live here. (Choice recorded per handoff §5: sibling file, not
a fork of the closed probe-week record.)

**Environment:** rig = fenhabbanis; conda env **`ml`** (`/home/andbu/miniconda3/envs/ml/bin/python`, NOT
`pii-autoresearch`); force IPv4; `.haste_gpu.lock` (one GPU job; don't preempt HASTE-v3 — FREE + lock absent at
launch); GPU = RTX PRO 6000 Blackwell, 97 GB, FREE at launch; git on `master`, **commit at every STOP, never push,
never ingest the spine**.

**AUTONOMY (set at launch 2026-07-08):**
- `GPU-AUTONOMY: GRANTED` (human: "permission to use GPU whenever it works for you") — held scoped to the §0
  queue: the D1 ladder (zero-train 2×2 probe → iff greenlit, LoRA SFT ≤~20 GPU-h → panel eval) + the shared
  D2/D3 G1 head-existence probe. One job at a time on `.haste_gpu.lock` (don't preempt HASTE-v3); detached; no
  GPU outside this queue (a new direction / GPU beyond D1–D6 remains a human DEC).
- `SPINE-INGEST: WITHHELD` (default) — stage deltas, never ingest. `PUSH: NEVER`.

---

## 1. Status board (each agent updates ONLY its own row)

| Step | Role | Depends-on | GPU? | Status | Log | Verdict |
| ---- | ---- | ---------- | ---- | ------ | --- | ------- |
| MM0 | RESEARCHER | — | no | DONE | agent_logs/MM0.md | **All D1 substrates release-clean (LIVE 2026-07-08): CG-AV-Counting ✅ auto-gate (33 video parts + ref clips + numeric-count gold, no prose-gold trap; ⚠️bytes need HF token+gate), EC-Bench ✅ 1699-row annotations (841 count/858 enum, yt-dlp media), UnAV-100 ✅ raw video+parquet. Rejects still traps: LAT-Chronicle❌ (figs only), VCBench❌ (GH 404), BLAB⚠️ (audio unhosted). BAR-CRITICAL: AV-Reasoner-7B CG-AV Long Acc = 22.30 (re-eval 2025-07-22), NOT 35.8 — the doc's "35.8" is the Ref Acc (35.83, easier reference-clip metric). Bar (iii) must be re-encoded → see MM0 footer.** |
| MM-D1-FREEZE | ENGINEER | MM0 (bar iii number) | no | DONE | agent_logs/MM-D1-FREEZE.md | **FROZEN — D1 COUNTLEDGER bar contract + code-bound MECE verdict tree.** `research/countledger_frozen_meta.json` (chmod 444) encodes win_condition (ii∧iii; i necessary_not_sufficient) + bar (i) matched-config diff-in-diff [recall≥max(0.70, best_zero_train_cell+0.10), precision≥0.90, EC-Bench count q-level≥0.45] + bar (ii) decisive panel [+0.10 over max(cascaded+LRM,E2E-full-7B,RAG,Frame,SnapKV,AV-Reasoner-7B,trivial-prior), CI>0, pinned pre-SFT trial set, wrong-query collapse] + bar (iii) external SOTA [Long Acc > AV-Reasoner-7B re-run **22.30 on interface_long_acc.py** (NOT Ref Acc 35.83) AND > caption+LRM, CI>0, full-scope per-category] + MECE decision rule [RESCOPE≥0.85 / GREENLIGHT-mid re-anchored / GREENLIGHT-low ≤0.55 / family-switch composes]. MUST-FIX #1–#6 verbatim, SHOULD #7–#11 folded. `scripts/countledger_verdict.py` sha256-**PINNED 6bf2ff67…** (fails closed on bar mutation), CPU self-test PASS (all leaves + ordering + pin MATCH). → Fable#2 + cross-family review of the frozen bars before the GPU gate; MM-D1-PROBE fills best_zero_train_cell + the pinned trial set. |
| MM-D1-PROBE | ENGINEER (build/run) + EVALUATOR (score) | MM-D1-FREEZE + Fable#2 + x-family + GPU-SIGNOFF | YES (~1 GPU-day) | BLOCKED | agent_logs/MM-D1-PROBE.md | — |
| MM-D1-SFT | ENGINEER (training) | MM-D1-PROBE GREENLIGHT + GPU-SIGNOFF | YES (≤~20 GPU-h) | BLOCKED | agent_logs/MM-D1-SFT.md | — |
| MM-D1-EVAL | EVALUATOR | MM-D1-SFT + GPU-SIGNOFF | YES (~2 GPU-day) | BLOCKED | agent_logs/MM-D1-EVAL.md | — |
| MM-D2D3-G1 | ENGINEER (build/run) + EVALUATOR | MM-D1-PROBE KILL + GPU-SIGNOFF | YES (<1 GPU-day) | BLOCKED | agent_logs/MM-D2D3-G1.md | — |
| MM-XCONS | (orchestrator + Fable + x-family) | queue exhausted / stop-rule | no | BLOCKED | agent_logs/MM-XCONS.md | — |

Status values: `PENDING → IN_PROGRESS → PARTIAL(handoff) → DONE(verdict) → KILLED(reason)`.

**Program state:** Phase A (de-risk + freeze D1, no GPU) — MM0 + MM-D1-FREEZE. Nothing GPU-gated may run until
Fable#2 + the cross-family bar review clear AND `GPU-AUTONOMY` is set.

---

## 2. Fable review cadence (fold each ruling before proceeding; keep this tally current)

Fable = `model: claude-fable-5-thinking-high` (readonly). Cross-family = `model: gpt-5.3-codex-high-fast` (readonly).

1. [x] **Plan adoption** (2026-07-08) — **ADOPT-WITH-CHANGES** (P≈0.12–0.15). 6 MUST-FIX + 5 SHOULD amendments; bar (iii) GAMEABLE as written; decision rule not-MECE (middle band). Full ruling: `design_notes/mm_d1_fable_gate1_ruling_2026-07-08.md`. Folded into MM-D1-FREEZE.
2. [ ] **Bar freeze** — Fable instantiation review + **cross-family review of the frozen bars** BEFORE the GPU gate.
3. [ ] **Probe decision rule** — Fable applies the pre-registered rule to the 2×2 numbers (GREENLIGHT / RESCOPE / SWITCH-FAMILY / KILL). Load-bearing fork.
4. [ ] **Every verdict-tree leaf** — transfer-test result; final panel result vs each bar.
5. [ ] **Any SURVIVED / win** — Fable + cross-family before it is banked.
6. [ ] **Final consolidation (MM-XCONS)** — Fable final review of the whole verdict + paper recommendation.

**Next gate due:** #2 Bar freeze (Fable instantiation + cross-family) — after MM-D1-FREEZE writes the frozen meta.

---

## 3. Spine-id counter note (ONLY MM-XCONS or the human assigns ids)

The live spine tails are UNCHANGED (spine not ingested — human gate). Live counter from `ORCHESTRATION.md` §2:
`live next-free F1 / O2 / DEC3`, **but X-CONS already STAGED F1–F6 / O2–O4 / DEC3–DEC5** (pending human ingest).
To avoid collision with that staged set, **MM agents only PROPOSE deltas in their footers**; MM-XCONS assigns
final ids **from F7 / O5 / DEC6 onward** (treating the X-CONS staged block as reserved) unless the human ingests
first and re-baselines the counter.

---

## 4. Footer schema & per-step prompt style

Use the HANDOFF footer schema in `ORCHESTRATION.md §3` verbatim (the async message bus). Each dispatched prompt
names: role, READ-FIRST files (only what it needs — token hygiene), exact deliverable + bar, "commit at STOP /
never push / never ingest the spine / never move a frozen bar," and `GPU-SIGNOFF: <...>` filled only under
GPU-AUTONOMY. The next agent's first act is to read the upstream footer(s).
