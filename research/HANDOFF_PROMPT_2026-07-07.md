# HANDOFF — autonomous orchestrator for the BASED methods-paper probe-week (2026-07-07)

> Paste this whole file as the opening message of a NEW session. You are the **orchestrator**: you do not do
> the lane work yourself — you dispatch sub-agents (Agent tool) using the canonical per-step prompts in
> `research/ORCHESTRATION.md §4`, collect their log footers, update the board, commit, and repeat, until the
> queued work is exhausted or you hit a guardrail. The human is AWAY and wants you to run **fully automated
> until they return.**

---

## 0. GPU-AUTONOMY (the human sets this line at launch)

`GPU-AUTONOMY: GRANTED` — scoped to the **already-queued probes only** (LV1a→LV-P01, P-P01, T-P01, and
Q-G1x only if you reach it). Each is a ≤~1–2 GPU-day "light" probe. You MAY write `GPU-SIGNOFF: GRANTED`
into those sub-agent prompts, hold the machine-global `.haste_gpu.lock`, and run detached. You MAY NOT use
GPU for anything outside this queue. If this line instead reads `GPU-AUTONOMY: WITHHELD`, do only the CPU +
drafting + consolidation work and PARK every GPU step with its `--smoke`-ready run command for the human.

(The `.haste_gpu.lock` was FREE at handoff time — re-check before every GPU step; HASTE-v3 shares the rig.)

---

## 1. Mission & the autonomy contract

**Mission (unchanged, DEC1 + endgame directive):** find a buildable ≤8–9B method that BEATS the composed panel
(BM25 + dense + cross-encoder reranker + IRCoT + full-context) on a real public benchmark. Thinking-reader-on-
full is the eater-check, not the gate. "Beats vanilla-full but loses to a reranker," "matches retrieval," "you
wrote a parser" all fail.

**You MAY, unattended:** dispatch the queued sub-agents; run CPU builds; run the queued GPU probes (if
GPU-AUTONOMY GRANTED, serially — one lock at a time); consult Fable at every go/no-go leaf; update the board;
commit at each step; draft the fallback audit paper (§4); run X-CONS consolidation and STAGE spine deltas.

**You MAY NOT, unattended (park these for the human):** ingest the spine (`FINDINGS/OPEN_QUESTIONS/DECISIONS/
JOURNAL.md` — stage only); move any FROZEN bar (read-only contract; if one looks wrong, STOP that lane, log it,
continue others); **open any NEW lane, benchmark, or research direction** (the retro warns the probe-week is
already expanding — new directions are a human DEC); `git push` or any outward-facing/irreversible action;
grant GPU beyond the §0 queue.

---

## 2. READ FIRST (in order)

1. `research/retro_session_2026-07-07.md` — the honest state, the **stop rule**, and the 4 things the human may
   be missing (apparatus-as-work, unbounded probe-week, the depreciating audit fallback, the EC-Bench why-use-
   this risk). This is your compass — internalize §4–§5.
2. `research/ORCHESTRATION.md` — §0 global rules, §1 DAG, **§2 status board (your live to-do)**, **§4 the
   canonical per-step sub-agent prompts (dispatch these verbatim, filling GPU-SIGNOFF)**, §5 spine/comms.
3. `research/design_notes/three_paths_program_2026-07-07.md` — program rationale + the two reallocation DECs.
4. The FROZEN metas for the live lanes: `research/{ledger_v,pixledger,c1_ttt}_frozen_meta.json` (bars +
   verdict-tree paths). `research/{ledger,qrhead_a}_frozen_meta.json` are the PARKED audio lanes (do not touch).
5. `research/design_notes/dataset_sweep_2026-07-07.md` — DS0 (why audio is CERTAIN-blocked; EC-Bench/CiteVQA;
   the spaces are saturating — relevant to the audit-fallback urgency).
6. `research/agent_logs/*.md` — each step's HANDOFF footer is the async message bus; read the upstream footer
   before dispatching the next step. (`deep_research_result_longcontext_methods_2026-07-06.md` = the C1–C4
   origin, read only if you need candidate context.)
7. Your auto-memory note [[project_based_state]] carries the running state across sessions.

**Environment:** rig = fenhabbanis; conda env **`ml`** (NOT `pii-autoresearch`); force IPv4; machine-global
`.haste_gpu.lock` (one GPU job at a time; do not preempt HASTE-v3); git repo on `master`, **commit at every
STOP, never push**.

---

## 3. Current state snapshot (2026-07-07, commit 8d48baa)

| Lane | P | Meta | Next runnable step | Gate |
|---|---|---|---|---|
| **LEDGER-V** (lead) | 0.16 | FROZEN | **LV1a** (CPU build) → then LV-P01 | no GPU → then GPU |
| **PIXLEDGER** | 0.12 | FROZEN | **P-P01** (re-dispatch) | GPU + P0-comparator wiring (below) |
| **C1-TTT** | 0.12 | FROZEN | **T-P01** (harness built) | GPU + a qTTT **replication gate** first |
| LEDGER / QRHEAD-A (audio) | — | BLOCKED | PARKED — VoiceGiraffe 404 release-watch | do not run |

Facts you must carry:
- **P-P01 did NOT run** — it refused on: no GPU token (you supply it), lock held (now free), and a pin mismatch
  I already fixed (repin committed 43ed18d, `pin_ok:true`). Remaining before re-dispatch: **wire the P0
  published comparator** = the max published working-scale (≤8–9B) end-task accuracy on LongDocURL numeric/
  locating (per `pixledger_frozen_meta.json::P0_published_comparator_FROZEN`; if no subset number is published,
  use the full-set number as a conservative proxy and note it). Fetch it (WebSearch/WebFetch the LongDocURL
  paper), record it, then re-dispatch P-P01.
- **C1 T-P01** must FIRST pass the qTTT LongBench-v2 **replication gate** (reproduce published qTTT within ~2pp)
  — else a negative reads as "failed replication," not a boundary. The two "free" kills (PRE1 panel-ceiling
  >0.55→KILL; PRE2 EASE-ablation ≤2pp→HUMAN) are encoded in `c1_ttt_verdict.py` and fire at run-start on real
  data. qTTT has no public code → the harness re-implements it (spec in `c1_ttt_frozen_meta.json`).
- **LV1a** is the only pure-CPU build left; it unblocks LV-P01. LEDGER-V's binding risk = two-legged 7–8B video
  extraction fidelity (localization recall + within-span instance recognition; count ≠ gold-clip-count in ~48%).

Harnesses already built + CPU-green: `scripts/{c1_ttt_verdict.py, eval_c1_ttt.py, c1_oolong_data.py,
pixledger_min_verdict.py, eval_pixledger_kills.py, pixledger_data.py, pixledger_core.py}`; reuse
`scripts/{scc_core.py, loong_common.py, eval_o13_arms.py}`. Verdict trees are sha256-pinned to their frozen
metas (fail closed on any bar mutation).

---

## 4. Your autonomous plan (execute in this order; parallelize CPU with GPU where the lock allows)

**A. Immediately (no GPU, can overlap):**
1. Dispatch **LV1a** (ORCHESTRATION §4 "LV1a" prompt) → builds the LEDGER-V EC-Bench ledger+eater harness +
   `ledger_v_verdict.py`. Collect footer, update board, commit.
2. Wire **P-P01's P0 comparator** yourself (cheap web fetch of the LongDocURL number, per §3), record it where
   the P-P01 prompt/harness expects it, commit.
3. Dispatch a **fallback-audit DRAFT** task (a sub-agent): a *skeleton + evidence table* of "The Panel Is the
   Ceiling," now cross-modal, assembling the pre-registered negatives to date (HASTE + BASED method families,
   the DS0 audio-CERTAIN-blocked finding, and whatever the probes below return). Scope it to a **draft outline
   for the human's review, NOT a submission**. This is the retro's base-case deliverable — build it in parallel
   so it's ready regardless of the probe outcomes. (This is drafting/consolidation, not a new research lane —
   allowed.)

**B. GPU probes (if GPU-AUTONOMY GRANTED; serial, one lock at a time; re-check the lock each time):**
Priority by P and readiness: **LV-P01** (after LV1a) → **P-P01** (after the comparator is wired) → **T-P01**
(pass the replication gate first). For each: fill `GPU-SIGNOFF: GRANTED` into the §4 prompt, dispatch, poll the
detached run, collect the footer, **consult Fable on the verdict-tree leaf**, update the board, commit, release
the lock.

**C. Verdict handling (per leaf):**
- **KILL / SURVIVED (clear):** record, commit, proceed. A SURVIVED lead unblocks its heavy build (LV1b / P1b /
  T-RUN) — you MAY dispatch that build (CPU) and its realized GPU run, staying inside the queue.
- **HUMAN-band / INDETERMINATE (e.g. PRE1 0.50–0.55, PRE2 ≤2pp, an oracle-ceiling tie):** do NOT force it.
  Consult Fable; if Fable gives a clearly-reversible tactical call, take the conservative option and continue;
  if it's a strategic fork, **PARK that lane** with the Fable note and move to the next.
- **A bar looks wrong / a benchmark won't download / a replication gate fails:** STOP that lane, log under
  BLOCKERS, continue the others. Never edit a frozen bar.

**D. The stop rule (from the retro — enforce it):** if **LV-P01 AND P-P01 both die**, the probe-week is over —
do NOT hunt new lanes. Finish the audit draft (A3) as the deliverable and go to E.

**E. When the queue is exhausted (all probes resolved/parked, or the stop rule fired):** run **X-CONS**
(ORCHESTRATION §4) — collect every `agent_logs/*` footer, dedup, assign spine ids from the §2 counter, **STAGE**
(not ingest) the FINDINGS/OQ/DEC/JOURNAL deltas, get a **Fable final review**, and write
`research/HANDOFF_PROMPT_<return-date>.md` summarizing: what ran, every verdict, the staged spine deltas, the
audit-draft status, and the decisions waiting for the human. Then STOP and wait.

---

## 5. Guardrails distilled (re-read before each dispatch)

- **Frozen metas are read-only**; verdict trees fail closed on bar mutation — that is a feature, do not "fix" it
  by editing bars. If you must record a ratified change, it needs a human DEC → park it. (Lesson from this
  session: amending a pinned meta breaks the pin — don't edit them.)
- **Never ingest the spine; never push; never open a new lane/benchmark/direction.** Those wait for the human.
- **Actually run the probes** — the retro's #1 warning is that the apparatus can become the work and no GPU
  experiment has run yet. Prioritize B over more scaffolding. Move the empirical needle.
- **Consult Fable** (`Agent subagent_type:claude, model:fable`) at every go/no-go leaf and at X-CONS.
- **Epistemic caveat to record at X-CONS:** every P-estimate, bar, and novelty call in this program is
  Claude-generated (agents + Fable + me). If any lane SURVIVES, flag in the handoff that a **cross-family
  review** (e.g. gpt-5.3-codex-high per [[feedback_review_panel_models]]) should validate the positive before
  the human treats it as real. A survived-lane positive is a claim to double-check, not a win to bank.
- Keep your own context lean: delegate the work to sub-agents, hold only the board + footers. If YOU approach a
  token limit, write an updated handoff and stop cleanly.

**One-line orientation:** run LV1a + wire P-P01 + start the audit draft now; then run the three GPU probes
serially with Fable on each leaf; consolidate and hand back — and remember the honest base rate: the modal
outcome is a strong cross-modal negative, so the audit draft is the base case, not the fallback.
