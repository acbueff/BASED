# ORCHESTRATION — BASED-MM methods-paper program (2026-07-08)

Coordination hub for the **multimodal long-context methods-paper** program that opened after the text/audio/video
probe-week closed (all lanes negative/blocked — see `ORCHESTRATION.md` + `agent_logs/X-CONS.md`). The plan of
record is `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` (D1 COUNTLEDGER first;
D2–D6 ranked alternates). This file is a **sibling** of `ORCHESTRATION.md` and **reuses its §0 (global rules),
§3 (HANDOFF footer schema), and §5 (spine/comms strategy) by reference** — read those there; only the
program-specific board, cadence, and counter note live here. (Choice recorded per handoff §5: sibling file, not
a fork of the closed probe-week record.)

**2026-07-10 additions:** the plan of record now spans THREE research docs (D1–D6 deep-research;
M1–M7 novel proposals `novel_methods_proposals_multimodal_longcontext_2026-07-09.md`; M8 ICEBERG
`cache_then_search_multimodal_longcontext_2026-07-10.md`), compiled into the dispatch index
**`ACTION_QUEUE_MM.md`** — orchestrators pick next actions there (this board stays the live status of
dispatched steps). Program-scope decisions (BASED = multimodal-only; text lane annexed to the HASTE
AAAI paper repo; no KASED repo — M8 is a BASED lane): **`REORG_2026-07-10.md`**.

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
| MM-D1-FREEZE | ENGINEER | MM0 (bar iii number) | no | DONE | agent_logs/MM-D1-FREEZE.md → **v2:** agent_logs/MM-D1-FREEZE-v2.md | **FROZEN-v2 (gate#2 repin)** — D1 COUNTLEDGER bar contract + dual-pinned verdict tree. `research/countledger_frozen_meta.json` (chmod 444) + `research/countledger_probe_pins.json` (probe constants, hashed separately). Gate#2 folds: bar (ii) bootstrap+McNemar significance, caption+ASR+OCR+LRM + keyframe-retrieval panel arms, trial integrity (trial_id_hash/N/manifest), bar (iii) AVR drift HOLD, HUMAN-band repeat-and-average; R1 family-switch ±0.03→HUMAN. Meta pin **8f5b28b3…** + probe_pins pin **463ff446…**; CPU self-test PASS. |
| MM-D1-PROBE | ENGINEER (build/run) + EVALUATOR (score) | MM-D1-FREEZE-v2 repin + GPU-SIGNOFF GRANTED | YES (~1 GPU-day) | **DONE — GREENLIGHT_LOW (Qwen; gate#3 2026-07-10)** | agent_logs/MM-D1-PROBE.md | **Smoke bug ROOT-CAUSED + FIXED (v2 session):** double-filter — `main --run --smoke` filtered to pinned 821, sliced `rows[:2]`, then passed FULL pins to `run_probe`→`rows_for_pins` re-filtered on the 2 sliced rows → 819 "missing". NOT a loader mismatch (full-set filter succeeds). Fix: `subset_pins` (smoke slices pin list too; `smoke_subset` flag preserves full hash), `run_cell` single-pass (was 2× GPU inference), additive `download_coverage` effective-N accounting (+`manifest_hash`), `--smoke-k`. CPU `--selftest` PASS; `--check-pin` meta+probe_pins OK. **GPU smoke ×2 GREEN**: both models load, N=2 × 5 cells end-to-end, RAW recall {12f_qwen .194 / 12f_internvl .065 / 48fa_qwen .032 / 48fa_internvl .065}, enum-first .581, coverage 2/2 complete 17 sect OK. **FULL 821 2×2 launched detached** (cache=11 vids of 146; effective N per coverage). Opus-4.6 code review folded (CLEAR-WITH-CHANGES, bc7d133). **UPDATE 07-10:** first full run stalled at ~41 h (dead-video DL timeouts + GPU mem ratchet to OOM, no checkpoint) → killed (human DEC); **resilient harness rebuilt** (dead-skip, fail-fast DL, cuda empty_cache, per-cell checkpoint+resume, resume-proof cache_coverage; 7c055af) + smoke k=4 green → **FULL 2×2 RELAUNCHED 07-10 07:09** (pid 3692404, reuses 2107 cached sections, checkpoint at `.ckpt`, watcher armed). |
| MM-D1-SFT | ENGINEER (training) | MM-D1-PROBE GREENLIGHT ✅ + repin(505) ✅ + GPU-SIGNOFF | YES (CP-0v2 ~9–12.5 GPU-h; SFT ≤~20 GPU-h) | IN_PROGRESS — CP-0 **v2 Fable-BLESSED (GO)**: absolute-frontier KILL + LIFT-gated greenlight (paired wrong-input null), full executable predicate frozen into `countledger_cp0_gate_meta.json`; C6 verified (93 vids, all multi-q); **engineer building v2** on `cp0_gate.py`/`cp0_run.py`. NEXT: Opus-4.6 review → freeze → run → Fable leaf (+Sol if GREENLIGHT). NO GPU until built+frozen. | agent_logs/MM-D1-SFT.md | Base = **Qwen2.5-VL-7B** (family-switch HELD). Objective = recall-first LoRA on ≤3B perceiver, UnAV-100 + synthetic-composition, omission≫hallucination. Bar (i) re-anchor: within-span recall ≥ 0.70, precision ≥ 0.90, q-level ≥ 0.45. MF-C: report precision + ext/gold every checkpoint (anti-pump); MF-D: frozen Qwen control at matched config. Held-out OOD kill-check on untrained EC-Bench gold spans BEFORE full-pipeline build. |
| MM-D1-EVAL | EVALUATOR | MM-D1-SFT + GPU-SIGNOFF | YES (~2 GPU-day) | BLOCKED | agent_logs/MM-D1-EVAL.md | — |
| MM-D2D3-G1 | ENGINEER (build/run) + EVALUATOR | MM-D1-PROBE KILL + GPU-SIGNOFF | YES (<1 GPU-day) | BLOCKED | agent_logs/MM-D2D3-G1.md | — |
| MM-XCONS | (orchestrator + Fable + x-family) | queue exhausted / stop-rule | no | BLOCKED | agent_logs/MM-XCONS.md | — |

Status values: `PENDING → IN_PROGRESS → PARTIAL(handoff) → DONE(verdict) → KILLED(reason)`.

**Program state:** Phase B (zero-train 2×2 probe) — **PROBE COMPLETE + SCORED (2026-07-10 13:01)**; gate #3 in flight. First full run stalled at 41 h → resilient harness rebuilt (dead-skip, checkpoint, mem fix) → resilient full run finished clean in ~6 h. Effective N = 505 download-complete / 310 none (of 821). Decision-grade pooled within-span recall (505-subset): best 2×2 = **0.539 (48fa_internvl)**, family_switch **+0.204** → `decision_rule` = **HUMAN band + family-switch fires**. **Gate #3 CLEARED (Fable, 2026-07-10): GREENLIGHT_LOW.** Bar-(i) re-anchor 0.70; **family-switch HELD → Qwen** (the +0.204 InternVL delta is a verified over-emission artifact — collapses to +0.036 off over-generating items); proceed on the 505 download-complete subset with a **mandatory repin pre-SFT** (821-pin never download-verified). Honest read: recall headroom is modest and **precision is the binding wall** (no zero-train cell ≥0.90 precision; q-level ≤0.19) — the SFT's job is to lift precision AND recall past bar (i). NEXT (pending human go): repin → MM-D1-SFT (recall-first LoRA, Qwen base, MF-C anti-pump guard, held-out OOD kill-check). GPU FREE, lock released. **UPDATE 2026-07-10 (claude-code orchestrator): REPIN-505 DONE + verified** (pins `d05438f8…`, meta pin `8f5b28b3…` untouched, both selftests PASS, 316 dropped, gold_n bias audit clean median 5 vs 4). MUST-FIX A/B/E discharged; C/D carried into the SFT plan. **The ~20 GPU-h SFT is a large-spend fork with the retro's precision-is-the-wall / F1-redux caveat live → surfaced to the human for a pre-GPU beat before dispatch** (handoff §0).

---

## 2. Fable review cadence (fold each ruling before proceeding; keep this tally current)

Fable = `model: claude-fable-5-thinking-high` (readonly).

**Cross-family (non-Claude) reviewer — TWO slots, updated 2026-07-10 (claude-code; verified live via
`cursor-agent --list-models`):**
- **Concept / hidden-assumptions / verdict-leaf audits → `gpt-5.6-sol-xhigh`** (newest non-Claude general
  reasoner, 1M ctx; use `-high` for routine, `-xhigh` for load-bearing DEC1-satisfaction / gameability leaves).
  Upgraded from gpt-5.5 — 5.6-Sol supersedes it for the concept slot.
- **Code-heavy review (SFT/eval harness) → KEEP `gpt-5.3-codex-high`** — the code-specialized *codex* line has
  NOT advanced past 5.3 (no 5.5/5.6 codex exists); it remains the strongest non-Claude code model. Do NOT swap
  code review to Sol on recency alone; if tempted, A/B it on a real code packet first.
- **gpt-5.6-Terra: NOT reachable** on this account (`--list-models` shows only Sol) — do not plan a Terra lane
  until it appears; flag to the human if a lane needs it.
- **Invocation:** `cursor-agent -p -f --output-format text --model <m>` from a fresh empty dir, packet inline,
  with an explicit "review only — do not write files or run shell" instruction (`-p` grants tool access).
  Binary at `/home/andbu/.local/bin/cursor-agent` (not on the default shell PATH).
- **Silent-fallback guard (memory scar: glm-5.2 fell back to Claude):** Sol verified 2026-07-10 to self-ID as
  "GPT-5.6 Sol, built by OpenAI" (real route). Still glance every review for non-Claude character; if a model
  answers as Claude/Anthropic, treat it as a fallback, discard, and flag — never let Claude occupy this slot.

1. [x] **Plan adoption** (2026-07-08) — **ADOPT-WITH-CHANGES** (P≈0.12–0.15). 6 MUST-FIX + 5 SHOULD amendments; bar (iii) GAMEABLE as written; decision rule not-MECE (middle band). Full ruling: `design_notes/mm_d1_fable_gate1_ruling_2026-07-08.md`. Folded into MM-D1-FREEZE.
2. [x] **Bar freeze** (2026-07-08) — Fable instantiation **APPROVE-WITH-CHANGES** + cross-family **CLEAR-WITH-CHANGES**. Ruling: `design_notes/mm_d1_fable_gate2_ruling_2026-07-08.md`. Folded into MM-D1-FREEZE-v2 repin (meta pin 8f5b28b3…).
3. [x] **Probe decision rule** (2026-07-10) — **GREENLIGHT_LOW** (best 2×2 0.539 on the 505 download-complete
   subset; HUMAN band resolved by re-anchor invariance — degenerate seed-repeat under greedy decode noted as a
   Fable DEC). **Bar-(i) re-anchor = 0.70** (max(0.70, 0.539+0.10); band-invariant). **Family-switch HELD →
   Qwen2.5-VL-7B**: the +0.204 InternVL delta is a verified over-emission artifact (collapses to +0.036 on
   non-over-generating questions; ext/gold 1.5 vs Qwen 0.5; F1 + q-level both favor Qwen). **Effective N: proceed
   on 505; REPIN REQUIRED pre-SFT** (821-pin was never download-verified — manifest was a placeholder; two
   pathological gold_n=30000/3000 items live in the dropped 316). 5 MUST-FIXes (repin; gold_n sanity cap;
   anti-pump precision/ext-gold guard on SFT; frozen-control config; enum-first quarantine). No GPT-5.5 check
   needed to bank. Full ruling in the MM-D1-PROBE log + Fable transcript.
   • **[x] SFT PLAN-REVIEW** (plan/architecture gate, 2026-07-10) — **ADOPT-WITH-CHANGES** (6 pre-GPU MUST-FIX
     + CP-0; folded into `design_notes/mm_d1_sft_plan_2026-07-10.md`). Fable MEASURED a blocker (bar-(i)
     within-span instrument is BLIND-PASSABLE: emit-1-per-window → 0.613/0.990/0.503, zero perception) →
     decoy-window + blind-floor VALIDITY controls (no frozen bar moves). **P(bar i honest) ≈ 0.20; P(DEC1 win)
     ≈ 0.06–0.10.** Also: re-derive the stale 0.984-anchored β map in `exhaust_set.py`; 505 peek budget;
     paraphrase text-axis hygiene; pin eval prompt/config; CP-C split (bar ii before CG-AV bar iii).
4. [ ] **Every verdict-tree leaf** — CP-0 kill read; transfer-test (CP-A/CP-B); final panel result vs each bar.
5. [ ] **Any SURVIVED / win** — Fable + cross-family before it is banked.
6. [ ] **Final consolidation (MM-XCONS)** — Fable final review of the whole verdict + paper recommendation.

**Next gate due:** #4 (verdict-tree leaves), starting with the **CP-0 near-free kill read**. Gate #3 CLEARED
(GREENLIGHT_LOW / Qwen / repin-505 — DONE); SFT PLAN-REVIEW CLEARED (ADOPT-WITH-CHANGES, folded). **Immediate
next actions (claude-code orchestrator, 2026-07-10):** freeze the CP-0-gate mini-config (sample-k union/vote
spec + numeric kill threshold; quarantine per SHOULD_11) → build CP-0 code (small `countledger_probe`
extension, CPU-selftest) → run CP-0 (~4–6 GPU-h zero-train) → **human beat with CP-0 result before the LARGE
training spend.** Full SFT mini-config (6 MUST-FIX) + `countledger_sft.py` build only iff CP-0 survives.
**Honest read sharpened: P(DEC1 win) ≈ 0.06–0.10** — the ladder is front-loaded with cheap kills so the
expected GPU cost stays modest even though P(win) is low; a clean KILL is itself a citable methods result and
evidence-bases the H-3 pivot.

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
