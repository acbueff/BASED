# BASED — multimodal long-context METHODS research

*BASED is a research **program** (not a library): the goal is a strong methods paper on multimodal
long-context understanding whose method **beats** the standard baselines. This README orients a new
collaborator; the authoritative, version-controlled state lives in `MISSION.md` and the
`research/` spine described below.*

**Status (2026-07-14):** actively worked on. Current live method thread: **PAQ** ("Prefill-once,
Ask-many"), frozen at HEAD with an underpowered isolation gate awaiting a pin expansion.

---

## 1. Research context

BASED was founded **2026-07-05 as a hard pivot from the HASTE program** (text long-context
compression/selection, sibling repo). HASTE ended as an honest *boundary/characterization* paper
about a method that loses to full-context and BM25 outside a narrow collapse regime; a reviewer's
one-line dismissal — *"why would anyone use this?"* — is the reason BASED exists.

**The one hard rule (DEC1, binding on everything):** BASED produces a **methods paper whose method
beats the standard long-context baselines on accuracy** — in particular **BM25** (hard
requirement), and also dense retrieval, a cross-encoder reranker, iterative/agentic RAG, and
full-context — or generalizes across long-context tasks better than any of them. "Characterize a
boundary", "match retrieval", or "win only where the base model collapsed" **do not count**.
Reinforced 2026-07-14: no boundary paper; on a panel loss, either research a genuinely new idea or
rescope the claim to a baseline family that is actually beaten.

**Scope (human directive, 2026-07-10): multimodal only.** The battleground is audio / video /
audio-visual / documents-as-images long context; the baseline panel is instantiated per modality
(cascaded-caption+LRM, E2E full-context, RAG, pruning/eviction, published trained SOTA). **The
text lane is CLOSED in BASED** — its evidence is annexed to the HASTE AAAI-2027 paper repo; text
boundary work continues only in HASTE.

**What BASED inherits from HASTE** (the crown jewel is the methodology): pre-registered success
bars, oracle upper bounds, paired-bootstrap/McNemar statistics, wrong-query controls, and cheap
zero-train gates before expensive builds — plus the measured map of where retrieval is beatable:

- **THE WALL** (HASTE F41/O13): on single-hop factoid QA, dense retrieval = the oracle; no
  selector can win there. Do not fight on this ground.
- **THE OPENINGS** (HASTE R3): single-pass retrieval misses the 2nd-hop answer paragraph 47–81%
  of the time; multi-hop, aggregation/coverage, dispersed evidence and global synthesis are where
  oracle ≫ retrieval.
- **Closed dead-ends** (HASTE F28–F35): query-blind salience, pooled-query MLP scorer, high-ratio
  soft compression, the gist lane. Do not re-propose.

**Substrates:** Qwen-family working-scale models (Qwen2.5-VL-7B, Qwen3-VL-8B, Qwen2.5-Omni-3B/7B);
benchmarks include MMLongBench-Doc, LongDocURL, MM-NIAH, EC-Bench, CG-Bench/CG-AV-Counting,
UnAV-100, AudioMarathon, LVOmniBench (plus inherited RULER/HELMET/MuSiQue/HotpotQA text loaders).
Hardware: one RTX PRO 6000 (~96 GB), conda env `ml`, single GPU job machine-wide via
`.haste_gpu.lock`.

## 2. Progress so far

**Phase 1 — cross-modal probe week (2026-07-05→07, text + first MM probes): all negative, staged.**
Findings F1–F6 are `[CONFIRMED-INTERNAL]`, staged for human spine ingest (pending):

- **F1** — the cross-modal *extraction wall*: the aggregation step is not the bottleneck, the ≤9B
  record-extractor is (gold-span oracle ≈ 1.0 vs plain reader ≈ 0.0 in both video and docs).
  Caveat: all extractors were Qwen2.5-family, so this is a working-scale hypothesis, not a law.
- **F2** — LEDGER-V killed (EC-Bench video; oracle 1.000, count q-level 0.298 < bar 0.45).
- **F3** — PIXLEDGER killed at the gate (DocFinQA; extractor q-level 0.05 vs oracle 1.000).
- **F4** — LongDocURL prose-substrate trap (+ `assert_gold_clean` institutional fix).
- **F5** — C1-TTT lane triage negative. **F6** — hour-scale native-audio headline blocked on data
  (VoiceGiraffe unreleased; parked on release-watch).
- Earlier text-lane closures: SCC NO-GO, G0/G0.5 reader-ceiling gates, D1-text bridge-following DEAD.
- Base-case deliverable from this phase: the **"Panel Is the Ceiling"** cross-modal audit paper
  (drafted in the sibling `BASED-panel-ceiling/` repo; go/no-go pending).

**Phase 2 — BASED-MM method lanes:**

- **D1 COUNTLEDGER** (EC-Bench counting, zero-train 2×2 probe): GREENLIGHT_LOW; the follow-up
  CP-0 kill-read refuted the pump mechanism → gate verdict GO-STAGED with P(DEC1 win) ≈ 0.02–0.10,
  surfaced to the human before large GPU spend.
- **Breadth hunt + overnight 4-lane program (2026-07-13→14): six method variants killed** —
  C1-selection (loses to full-context), coverage/counting (BM25 saturates at fair budget), qTTT-LM,
  QSELECT-isolated, and C6 reader-calibration (both distill and supervised hurt held-out).
  Robust priors: selection can't beat full+retrieval at ≤9B; cheap narrow LoRA degrades a
  competent base.
- **PAQ ("Prefill-once, Ask-many") — the current live thread.** Exploit multi-query benchmarks
  (MMLongBench-Doc ~8 q/doc): prefill once, retain full KV, re-select per query; the property under
  test is *reversibility*. PAQ v1 gated GO (first non-receding positive of the program) but the
  result-review disbelieved it as a weak-baseline artifact; **PAQ v2** (isolation belief-gate with
  `paq_stale` + `best_static` arms) is **FROZEN at HEAD** and currently reads
  `INSUFFICIENT_POWER` — directionally positive (LB95 +0.27/+0.33) but only ~17 queries completed.

## 3. Current state and next steps

- **Open edge:** bring the PAQ v2 reversibility-isolation gate to power — expand the pin
  (≥50 complete queries, ≥15 docs/cell, both vision cells) and investigate OOM skips, then
  re-gate. The confirmatory run (≥500 q) is explicitly HELD until isolation clears.
- **Pending human gates** (`research/ACTION_QUEUE_MM.md` §D): H-1 ingest the staged F1–F6 /
  O2–O4 / DEC3–DEC5 spine block; H-2 audit-paper go/no-go; H-3 (decided 2026-07-13) the
  M8 / LVOmniBench audio lane on Qwen2.5-Omni-7B; H-4 ratify the 2026-07-10 reorg; H-5 whether to
  track `based-wiki/` in git.
- **Queued probes** (each ≤1 GPU-day, human-gated): M1 TALLYFLOW, M2 EXHAUST-SET, M8 ICEBERG
  P1–P4, M4/M7 oracle probes, M5 PRISM — see `research/ACTION_QUEUE_MM.md` and the live board
  `research/ORCHESTRATION_MM.md`.

## 4. Repo layout

| Path | What it is |
|---|---|
| `MISSION.md` | Program charter: the DEC1 hard rule + the 2026-07-10 multimodal scope amendment. Read first. |
| `AGENTS.md` | Operating rules for agents: the file-based review loop (inherited from HASTE). Read second. |
| `research/` | **The spine + all live coordination.** `FINDINGS.md` / `OPEN_QUESTIONS.md` / `DECISIONS.md` / `JOURNAL.md` (source of truth), `ORCHESTRATION.md` §0 (global agent rules), `ORCHESTRATION_MM.md` (live board), `ACTION_QUEUE_MM.md` (dispatch queue), plan-of-record docs (D1–D6, M1–M7, M8), `design_notes/`, `agent_logs/`, `reviews/` + `meta_prompts/` (review loop), status docs (`RESUME.md`, morning briefings, overnight logs), frozen-meta pins and result JSONs. |
| `scripts/` | ~200 harnesses: MM probes (`paq.py`, `countledger_probe*.py`, `kg1_screen.py`, …), inherited eval/stat tooling, `review_handoff.sh`. |
| `models/`, `evaluation/` | HASTE-inherited model code and matched-budget + oracle eval harnesses (prior-art to adapt). |
| `based-wiki/` | Literature digest / knowledge base (tracking in git is open question H-5). |
| `retro/` | Per-session retrospectives. |
| `constants.py`, `requirements.txt` | Pinned environment (torch ≥ 2.10, transformers ≥ 5.5, peft, vllm; conda env `ml`). |
| Top-level `*_frozen_meta.json`, `paper_results_*.json` | Pre-registered bar pins and gate results kept for provenance. |

**Gitignored (regenerate; never committed):** `data/` (~300 GB of benchmark downloads),
`checkpoints/`, `logs/`, `scratchpad/`, `paper/` (nested manuscript repo), `*.pt/*.pth/*.npz`,
new `paper_results_*.json` / corpora / label JSONs, `.haste_gpu.lock`. Dataset downloads are
human-gated; ask before pulling data.

## 5. How we work here (read before contributing)

1. **The spine is the source of truth.** Read `research/FINDINGS.md`, `OPEN_QUESTIONS.md`,
   `DECISIONS.md` before acting. Never contradict a `[CONFIRMED]` finding or reopen a settled
   DECISION without new evidence; never re-run dead cells or re-propose closed dead-ends.
2. **Spine ingestion is human-only.** Agents stage deltas; only the human ingests them. Never
   edit spine files directly; never renumber IDs (MM ids start at F7/O5/DEC6).
3. **Pre-registration discipline.** Freeze the bar before any run (commit + `chmod 444` +
   sha256-pinned `*_frozen_meta.json`); oracle gates; paired-bootstrap/McNemar; mandatory
   wrong-query controls for any query-awareness claim; GPU-smoke the full path first. Never move
   a frozen bar.
4. **File-based review loop with a manual trigger.** Reviews are commissioned as
   `research/meta_prompts/REQ_<key>.md` and dispatched by a *human* running
   `scripts/review_handoff.sh`; reviewer outputs land as `research/reviews/REV_<key>__<role>.md`.
   Positive results need cross-family (non-Claude) review before belief. See `AGENTS.md`.
5. **GPU discipline.** One GPU job machine-wide via `.haste_gpu.lock`; new-direction GPU spend is
   a human decision. Commit at every STOP with a handoff note.
6. **Coordination between collaborators:** work on your own branch (`<name>/<topic>`), open a PR
   rather than pushing to `master`; the spine-ingest and frozen-bar rules above apply to human
   collaborators' agents too.

## 6. Getting started

```bash
git clone <this-repo> BASED && cd BASED
conda activate ml            # or: pip install -r requirements.txt
python scripts/test_mm_cpu.py   # CPU self-test, no GPU/data needed
```

Then read, in order: `MISSION.md` → `AGENTS.md` → `research/ORCHESTRATION_MM.md` (live board) →
`research/RESUME.md` (latest state). Benchmark data under `data/` is not in the repo; ask for the
download scripts/instructions for the lane you're working on.

## 7. Related repos

- **HASTE** (`github.com/acbueff/HASTE`) — the parent text long-context program; branch
  `v2-m0-m3` is the active frontier. BASED cites its findings as prior art.
- **BASED-panel-ceiling** (`github.com/acbueff/aaai_based`) — the "Panel Is the Ceiling"
  cross-modal audit paper draft (BASED phase-1 deliverable).
- The AAAI-2027 text boundary manuscript lives in a nested repo inside HASTE
  (`HASTE/paper/aaai_2027/`, gitignored by the HASTE repo).
