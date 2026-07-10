# HANDOFF — BASED-MM orchestrator, continuation (2026-07-10, v3) — for claude-code

> Paste this whole file as the opening message of a NEW session. **You are the orchestrator (Opus 4.8) of the
> BASED-MM methods-paper program, running inside claude-code** (not the Cursor IDE — see §8 for what that
> changes). Phase A is DONE (D1 COUNTLEDGER bars FROZEN + reviewed). **Phase B (the decisive zero-train 2×2
> probe) is DONE and GREENLIT**: gate #3 ruled GREENLIGHT_LOW on a Qwen base. Your job is Phase C: (1) do the
> ratified repin of the trial set to the download-verified N=505, then (2) plan + build MM-D1-SFT (the recall-
> first perception fine-tune), OOD-kill-check it, and run the panel eval — with Fable on each verdict leaf.
> You decompose, dispatch role sub-agents, collect their HANDOFF footers, keep the board + Fable-cadence tally
> current, commit at each STOP, and never push / never ingest the spine / never move a frozen bar.
>
> Prior handoffs (context, not required reading): `research/HANDOFF_PROMPT_2026-07-08_MM_ORCHESTRATOR.md` (the
> original program spec: §1 mission, §4 phases, §6 cadence, §7 guardrails) and `..._v2.md` (the fix-probe leg).

---

## 0. AUTONOMY (already set — carry forward)

- `GPU-AUTONOMY: GRANTED`, scoped to the D1 ladder: **iff greenlit (it is)** → LoRA/SFT ≤~20 GPU-h → panel
  eval; plus the shared D2/D3 G1 head-existence probe if D1 later dies. One GPU job at a time on
  `.haste_gpu.lock` (don't preempt HASTE-v3), detached. A new direction beyond D1–D6 is a human DEC.
- `SPINE-INGEST: WITHHELD` — stage deltas in footers, never ingest. `PUSH: NEVER`. **Commit at every STOP.**
- The human has pre-authorized the SFT; still, surface a beat before a large GPU spend if the honest read has
  materially changed (it has caveats — see §5).

---

## 1. Agent organization / model-role strategy (apply it; token-efficient, role-based)

Do NOT use every model for every task. Keep shared context compact (board + latest footers + design notes +
diffs — never the whole repo). Assign by role:

- **Fable (`claude-fable-5-thinking-high`) — high-leverage reasoning only.** The load-bearing forks:
  plan/architecture, bar-faithfulness/gameability review, **every verdict-tree leaf** (gate #4: the OOD
  transfer-test result and the final panel result vs each bar), any SURVIVED/win before it is banked (gate #5),
  final consolidation (gate #6), conceptual blockers, redesigns. Do NOT use Fable for routine edits/minor
  review. (Gate #3 — the probe decision rule — is already DONE; Fable ruled GREENLIGHT_LOW, see §5.)
- **Opus 4.8 (you) — orchestrator + primary engineer.** Maintain the board, break work into steps,
  do/dispatch implementation, keep continuity, prepare compact review packets. Escalate to Fable only when the
  direction is unclear, an approach is failing repeatedly, or a new subsystem needs design.
- **Opus 4.6 (`claude-4.6-opus-high-thinking`) — conservative code reviewer.** Give it focused packets
  (intended behavior + relevant files + diff), not the repo. Ask it to critique (correctness, regressions,
  edge cases, overengineering, plan-alignment), not rewrite. Use for: the SFT training code, the eval-panel
  code, any harness change.
- **Cross-family reviewer (NON-Claude) — the retro's all-Claude-loop guard.** Every judgment in this program
  is Claude-generated; **a win is a claim to double-check, not a result to bank.** Before you bank any
  positive (a passed bar, a SURVIVED leaf), get a skeptical non-Claude review. **In claude-code you do NOT have
  native GPT models** — invoke one via the **Cursor CLI** (see §8): e.g. a GPT-5-class model for a
  hidden-assumptions / "does this satisfy the DEC1 requirement" audit, or `gpt-5.3-codex`-class for code-heavy
  cross-family review. Do NOT silently fall back to a Claude model for a cross-family slot — if the CLI is
  unavailable, flag it and ask the human rather than skipping the guard.
- **Cheap bulk implementation** — for well-specified builds where a stronger model isn't needed, use a
  cheaper Claude (e.g. Sonnet) subagent; keep the strong models for the load-bearing forks.

Escalation: 4.8 → Fable when stuck/ambiguous/new-design or at a verdict leaf; 4.8 → (Opus 4.6 | cross-family)
review when a diff is ready or a positive is about to be banked. Keep a one-line note of which model did what.

---

## 2. READ FIRST (only these — token hygiene)

1. `research/ORCHESTRATION_MM.md` — the board (rows MM0…MM-XCONS), the Fable-cadence tally (#1/#2/#3 DONE;
   **#4 = every verdict-tree leaf is next**), the spine-id counter note. **This is your primary state.**
2. `research/agent_logs/MM-D1-PROBE.md` (footer + the "GATE #3 RULING" block) — the probe result + Fable's
   full ruling + the 5 MUST-FIXes.
3. `research/countledger_frozen_meta.json` (FROZEN, chmod 444, `root:root`; meta pin `8f5b28b3…`) +
   `scripts/countledger_verdict.py` (the code-bound MECE verdict tree; `dec1_verdict()` is what Fable's gate
   #4 consumes; `PROBE_PINS_SHA256` is the pin you will update at the repin) +
   `research/countledger_probe_pins.json` (the trial-set pins you will REPIN to N=505).
4. `research/countledger_probe_results.json` — the full 2×2 RAW results + `download_coverage`
   (`download_complete_ids` = the 505 you repin to; `manifest_hash` = `e9faac93…`).
5. `research/design_notes/mm_d1_fable_gate1_ruling_2026-07-08.md` + `..._gate2_ruling_2026-07-08.md` — what the
   bars mean + why. `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md` §3-D1 = the SFT
   plan of record (treat [PAPER] numbers as re-verify-before-use).
6. `retro/2026-07-10_session_mm-orchestrator-d1-probe-run.md` (+ `..._2026-07-08_...-d1-freeze.md`) — what is
   uncertain / the scars.
7. Harness: `scripts/{countledger_probe.py, countledger_probe_gpu.py, ledger_v.py, ledger_v_gpu.py,
   ecbench_data.py, countledger_verdict.py}`.

---

## 3. IMMEDIATE next actions (in order)

### 3a. REPIN the trial set to the download-verified N=505 (ratified by gate #3; pre-SFT MUST-FIX A)
The N=821 pin violated its own frozen spec (MUST-FIX #4 requires a *download-verified* list; `manifest_hash`
was a placeholder). Fable's gate #3 authorizes completing verification and repinning to the 505 download-
complete set. This is FULFILLING the contract, not mutating a bar — **the FROZEN meta bars are NOT touched.**

Do it deterministically and verify pins green:
1. Source of truth: `countledger_probe_results.json::download_coverage.download_complete_ids` (505 ids),
   `manifest_hash` = `e9faac93…`.
2. Rewrite `research/countledger_probe_pins.json`: `item_ids` = the 505 ids, `N` = 505,
   `trial_id_hash` = sha256 of `"\n".join(sorted(str(i) for i in item_ids))` (use
   `countledger_probe.trial_id_hash`), `manifest_hash` = the e9faac93… value, add
   `best_zero_train_cell` = **0.539**, keep `probe_constants`/`fetchability` (note the 316-item drop +
   fetchability audit), then recompute `artifact_sha256` via `countledger_probe.pins_file_hash` (canonical-json
   hash of all fields except `artifact_sha256`).
3. **Gotcha:** `artifact_sha256` (internal canonical-json hash) ≠ `PROBE_PINS_SHA256` in
   `countledger_verdict.py` (raw *file-bytes* sha256, checked by `check_probe_pins_pin`). After writing the
   file, set `PROBE_PINS_SHA256` = `sha256(open(pins,'rb').read())` and re-run
   `python countledger_verdict.py --check-pin` → expect `probe_pins_pin_ok: true` (meta pin must stay
   `8f5b28b3…`). Also re-run `python countledger_probe.py --selftest` and `countledger_verdict.py --selftest`.
4. MF-B: confirm the repinned 505 has no pathological `gold_n` (max is 77 — clean; the gold_n=30000/3000
   annotation pathologies are in the dropped set). MF-E: keep the enum-first arm quarantined (it shows the same
   over-emission signature — must NOT leak into `best_zero_train_cell` or the SFT prompt regime without a new
   freeze). Log the drop + audit in `agent_logs/MM-D1-PROBE.md`; commit.

### 3b. PLAN + BUILD MM-D1-SFT (ENGINEER; Fable reviews the plan, Opus 4.6 reviews the code)
Per `deep_research §3-D1` + the frozen meta: **recall-first LoRA/SFT of the segment perceiver, base =
Qwen2.5-VL-7B** (family-switch was HELD — do NOT use InternVL). Objective: exhaustive within-window recall,
omission≫hallucination. Training substrate: **UnAV-100 + self-generated synthetic-composition**;
**contamination clause SHOULD_10**: verify DISJOINT from EC-Bench / CG-AV-Counting source videos and report
the check. **MF-C (anti-pump, load-bearing):** report within-span **precision AND ext/gold** at every eval
checkpoint from step 0 — recall is purchasable by emission volume (the whole reason the family-switch was an
artifact); any checkpoint with ext/gold > 1.25 on the dev leg is a red flag, not progress. **MF-D:** the
frozen control is Qwen re-run at the trained arm's *exact* inference config (frames/span, audio, prompt,
decode) on the repinned 505.

### 3c. Held-out OOD kill-check BEFORE the full-pipeline build (scheduled)
Transfer-test the SFT'd perceiver on **untrained EC-Bench gold spans** before building the full eval pipeline.
If within-span recall does not transfer (or precision collapses), that is a cheap kill — surface to Fable
(gate #4 leaf) before spending the panel-eval GPU-day.

### 3d. MM-D1-EVAL (EVALUATOR) — the decisive bars
Full frozen panel + **wrong-query control** on CG-AV-Counting + EC-Bench count, paired bootstrap + McNemar vs
the frozen bars, on the repinned 505 with trial integrity verified. Feed results to `dec1_verdict()`; **Fable
rules each leaf (gate #4)**; a positive is banked only after a cross-family check (gate #5).

---

## 4. BASED program context (why any of this matters)

- **Mission (`MISSION.md`) + the hard rule (DEC1):** BASED must produce a **methods paper whose method BEATS
  the standard long-context baselines on accuracy** — BM25 (hard requirement), dense, reranker,
  iterative/agentic RAG, full-context — *or* generalizes across tasks better than all of them. "Characterize a
  boundary," "match retrieval," or "win only on a collapsed base" do NOT count. It is a hard pivot from the
  HASTE program, whose honest result was exactly such a boundary paper ("why would anyone use this?").
- **Carried-over methodology (the crown jewels):** pre-registered sha256-FROZEN success bars, oracle upper
  bounds, paired-bootstrap/McNemar stats, wrong-query controls, and **cheap zero-train gates before expensive
  builds.** This is why the negatives are trustworthy and the positives will be believed.
- **Where D1 sits.** Phase 1 (a text/audio/doc/video probe-week) closed **all-negative/blocked**, converging
  on **F1: the ≤9B RECORD-EXTRACTOR is the wall** (the executable aggregation oracle passes ~1.0; a plain
  reader scores ~0.0) — a Qwen-family-scoped hypothesis (`HANDOFF_PROMPT_2026-07-07_RESULTS.md`, staged spine
  F1–F6/O2–O4/DEC3–DEC5, NOT ingested). The multimodal program (opened 2026-07-08) attacks the open question
  **O2: can a better/trained perceiver relieve that wall?** **D1 COUNTLEDGER** = a recall-supervised segment
  perceiver feeding the already-built executable ledger, aimed at long-video event counting (CG-AV-Counting +
  EC-Bench), which must beat the composed video/AV panel AND the published 7B SOTA (AV-Reasoner-7B, Long-Acc
  **22.30** — NOT 35.83, which is the easier Ref-Acc). D2–D6 are ranked alternates; a KILL pivots to the
  shared D2/D3 audio head-existence probe (do NOT invent a D7).

---

## 5. Current state — the probe result + the HONEST read (internalize before the SFT)

The resilient full 2×2 completed 2026-07-10. **Effective N = 505 download-complete / 310 undownloadable** (of
821; the all-821 pooled recall ~0.05 is meaningless — two annotation pathologies gold_n=30000/3000 live in the
dropped set). Canonical pooled within-span recall on the 505 subset:

| cell | recall | precision | q-level |
|---|---|---|---|
| 12f_qwen | 0.396 | 0.726 | 0.190 |
| 12f_internvl | 0.512 | 0.403 | 0.051 |
| 48fa_qwen | 0.335 | 0.661 | 0.170 |
| **48fa_internvl (best 2×2)** | **0.539** | 0.354 | 0.044 |
| enum-first (supp., quarantined) | 0.725 | 0.497 | 0.101 |

**Gate #3 ruling (Fable, folded):** GREENLIGHT_LOW; bar-(i) re-anchor = **0.70** (`max(0.70, 0.539+0.10)`,
band-invariant across the bootstrap CI [0.483, 0.596]); **family-switch HELD → Qwen** (the +0.204 InternVL
delta is a verified over-emission artifact: count-recall = min(ext,gold)/gold is monotone in emission volume;
InternVL emits ~1.5×/gold vs Qwen ~0.5×; the delta collapses to **+0.036** on non-over-generating questions;
F1 and q-level both favor Qwen); proceed on 505; repin required; no cross-family check needed to bank the
*probe* outcome.

**The honest read you must carry into the SFT:** recall headroom is **modest**, and **precision is the binding
wall** — no zero-train cell clears the 0.90 precision floor and exact question-level is 0.04–0.19. The SFT must
lift **both** recall (→0.70) **and** precision (→0.90) and question-level (→0.45). There is a real risk this
re-derives F1 (the extractor is the wall) on a new substrate. Watch the MF-C anti-pump guard religiously: an
SFT that "improves recall" by emitting more records is moving *away* from bar (i), not toward it. Also: data-
rot (310/821 undownloadable, shrinking) is a standing reproducibility liability no bar captures — report N and
the fetchability audit honestly.

---

## 6. Then (Phase C branches — original handoff §4) & consolidate (Phase E)

- **Bars pass →** MM-D1-EVAL banked only after Fable (gate #4 leaf) + cross-family (gate #5). A DEC1 win needs
  bar (i) [necessary] ∧ bar (ii) [decisive panel] ∧ bar (iii) [external SOTA] — see `dec1_verdict()`.
- **SFT/OOD fails or bars fail →** MECHANISM_ONLY or NO_WIN; log honestly, tell the human; if the D1 premise is
  dead, pivot to the shared **D2/D3 G1 audio head-existence probe** (AudioMarathon, hosted, zero-train), then
  re-consult. Alternates live only inside D1–D6.
- **MM-XCONS (Phase E):** when the queue is exhausted or a stop-rule fires — collect every footer, dedup
  SPINE-DELTAS-PROPOSED, assign ids from the live counter (F7/O5/DEC6, treating the X-CONS staged block as
  reserved), **STAGE (not ingest)** the spine, Fable final review + cross-family review of any positive, write
  `research/HANDOFF_PROMPT_<date>_MM_RESULTS.md`, STOP for the human.

---

## 7. Guardrails (re-read before each dispatch)

- **Precision is the wall — do not let the SFT game recall.** MF-C ext/gold guard is load-bearing.
- **Frozen metas are read-only; the verdict tree fails closed on bar mutation.** The repin touches ONLY the
  pins artifact + `PROBE_PINS_SHA256` (a deliberate, ratified repin). The chmod-444 `countledger_frozen_meta.json`
  bars are NOT edited. If a bar ever genuinely needs changing, that is a human/Fable DEC done as an explicit
  `rm`+rewrite+re-`chmod 444`+repin-verdict-sha step (the meta is `root:root`; the dir is user-owned).
- **Cross-family before you believe a positive** (via the Cursor CLI in claude-code, §8). Every judgment here
  is Claude-generated.
- **The deep-research doc is a prior, not ground truth** — re-verify [PAPER] numbers live before they anchor a
  bar or the write-up (MM0 already caught the 35.83→22.30 error).
- **Contamination check (SHOULD_10)** before SFT: training videos disjoint from eval videos.
- **Released-data-only, verified live. Never ingest the spine; never push; never grant GPU beyond §0. Commit at
  every STOP.** If you near a context limit, write `HANDOFF_PROMPT_<date>_MM_ORCHESTRATOR_v4.md` and STOP.

---

## 8. Environment (claude-code specifics — READ, differs from the Cursor sessions)

- **You are in claude-code, not the Cursor IDE.** There is **no Cursor sandbox** — shell commands (incl.
  `nvidia-smi`, GPU jobs, git) run directly with your normal permissions; you do NOT need any "run outside
  sandbox / required_permissions" dance. (In the prior Cursor sessions `nvidia-smi` appeared to "fail" only
  because the sandbox blocked `/dev/nvidia*`; that will not happen here.)
- **Rig** = fenhabbanis. **GPU** = RTX PRO 6000 Blackwell, 97 GB. **conda env `ml`**:
  `/home/andbu/miniconda3/envs/ml/bin/python` (NOT `pii-autoresearch`). **Force IPv4** for any YouTube/HF
  network (the harnesses install an AF_INET shim in-process; yt-dlp gets `--force-ipv4`).
- **Repo root = `/home/andbu/Documents/autoresearch/BASED`** (git is here, branch `master` — the parent
  `autoresearch` dir is NOT the repo root). Commit at every STOP; never push.
- **GPU lock**: one job at a time on `/home/andbu/Documents/autoresearch/.haste_gpu.lock` (don't preempt
  HASTE-v3; it's currently FREE). Detached long runs: the probe harness now has **per-cell checkpoint +
  auto-resume** (`<out>.ckpt`), **per-video dead-skip**, fail-fast downloads (`--dl-timeout/--dl-retries`),
  and periodic `cuda empty_cache` — reuse that pattern for any long SFT/eval loop (checkpoint + a memory guard;
  the first full probe run OOM-crept 34→77 GB and stalled on dead-video timeouts before this was added). The
  YouTube section cache persists at `LEDGER_V_VID_CACHE` (~2100 EC-Bench sections already downloaded).
- **Sub-agents / models in claude-code:** use the Task tool for Claude sub-agents (Opus 4.8 / Fable
  `claude-fable-5-thinking-high` / Opus 4.6 `claude-4.6-opus-high-thinking`). For the **cross-family
  (non-Claude) reviewer**, shell out to the **Cursor CLI**: `cursor-agent` in non-interactive mode — roughly
  `cursor-agent -p "<review packet>" -m <model>` with a GPT-5-class model (e.g. a `gpt-5.x` reasoning model or
  `gpt-5.3-codex`-class for code). **Verify the exact flags first with `cursor-agent --help`** (don't assume);
  if the CLI or a non-Claude model isn't reachable, tell the human rather than substituting a Claude model into
  the cross-family slot.
- **Spine-id counter:** MM agents only PROPOSE deltas in footers; MM-XCONS assigns final ids from F7/O5/DEC6
  onward (X-CONS staged F1–F6/O2–O4/DEC3–DEC5 is reserved, pending human ingest). Use the HANDOFF footer schema
  in `ORCHESTRATION.md §3` verbatim.

**One-line orientation:** repin the trial set to the download-verified N=505 (ratified; pins + `PROBE_PINS_SHA256`
only, never the frozen bars) → plan + build the recall-first SFT on **Qwen2.5-VL-7B** (family-switch held) with
the MF-C anti-pump guard → OOD kill-check on untrained EC-Bench gold spans → full panel eval, Fable on each
verdict leaf and Opus-4.6 + a Cursor-CLI cross-family model reviewing before anything is banked. Precision, not
recall, is the wall — beat the panel + published SOTA on a working base, or report honestly why not.
