# HANDOFF — BASED-MM orchestrator, METHOD-WIN MANDATE (2026-07-12) — for claude-code

> Paste as the opening message of a NEW session. **You are the orchestrator (Opus 4.8) of BASED-MM in
> claude-code.** Read this whole doc, then RESUME.md, then act. Predecessor: `..._v4.md` (D1 SFT leg).

---
## 0. THE MANDATE (human, 2026-07-12, NON-NEGOTIABLE — this overrides every prior "modal outcome")
**We are submitting a METHOD that BEATS the current baselines. We will NOT submit another boundary/negative
paper.** The human has explicitly refused the "Panel Is the Ceiling" boundary outcome as the goal. Your job is
to UNCOVER A NOVEL METHOD that beats the full baseline panel (BM25 + dense + cross-encoder reranker + IRCoT +
full-context) on a REAL public benchmark, on a working base — a genuine win, not a boundary characterization,
not a match, not beating vanilla-full, not efficiency-only.

**The TASK / PROBLEM SCOPE / MODALITY / SCALE is NEGOTIABLE (endgame directive, still in force). The WIN is
not.** If a cell keeps dying, PIVOT THE CELL — do not accept the negative as the deliverable. The program's own
history says pivot works: every dead lane was followed by a re-scope, not a surrender.

**Autonomy:** `GPU-AUTONOMY: GRANTED` for cheap kill/go probes on the D1 rig ladder. Surface a beat before any
FULL training/panel spend. `SPINE-INGEST: WITHHELD`. `PUSH: NEVER`. Commit at every STOP.

---
## 1. RETRO — the honest terrain (this is the CONSTRAINT MAP, not a verdict of defeat)
**D1 COUNTLEDGER is DONE at the gate as a trained-negative** (do NOT re-litigate it; USE it). Arc: CP-0 (base
perceives, can't produce; P(DEC1)≈0.02) → v1 LoRA (β=1.5 recall-tilt: recall 0.42→0.58, Q 0.18→0.44, but decoy
over-emission fe 0.67 — SFT-INDUCED, base fe 0.23) → v2 LoRA (β=0.75 + 595 temporal same-video hard negatives +
sub-window training: fe 0.67→0.26 but recall→0.40, Q→0.26) → **the finding: recall and false-emission are
COUPLED along ONE global emission dial (base 0.42/0.23; v1 0.58/0.67; v2-505 0.40/0.26; v2-DEV 0.90/0.82) — the
model has no learned event-level emit/abstain discrimination at ≤9B/12f; the (exhaustive AND abstaining) corner
is off the curve.** Fable (3 leaves, verified): KILL, P(DEC1)≈0.01. Full: `research/countledger_cpa_prime_
summary.md` + `agent_logs/MM-D1-SFT.md`. Code: `scripts/countledger_sft{,_eval}.py` (frozen configs
`countledger_sft{,_v2}_meta.json`). ~13 GPU-h spent. Commits `f4c9c65`→`1b450e6` (unpushed).

**The recurring wall (8-lens grounded assessment, `tasks/whjcgo7s2.output`):** across the TEXT lane
(SCC/C1-TTT/QRHead) and D1, the deaths are largely ONE wall — the **≤9B oracle-vs-realized PRODUCTION/reader
ceiling**: the model localizes/perceives the evidence (oracles pass EVERYWHERE — SCC 1.00, PIXLEDGER 1.00,
LEDGER-V oracle+eater, D1 pump-refuted) but cannot PRODUCE the structured answer (extraction/typing, exact
count, exhaustive enum, emit/abstain discrimination). Two ORTHOGONAL ceilings: retrieval-saturation (O13: a
training-free selector can't beat dense retrieval on entity-anchored QA) and prior-art (QRHead).

**The honest P (all-Claude, see the caveat):** under the CONSTRAINTS we kept fixed (≤9B, the surveyed methods,
entity-anchored counting/QA), P(a panel-beating MM method) ≈ 0.05-0.10 — concentrated almost entirely in M1
conditional on a cheap probe. **BUT that P is CONDITIONAL on constraints the mandate says are negotiable.** The
win, if it exists, is in a cell we have NOT run: a different scale, a different task where the method's structure
beats RETRIEVAL (not the reader), or the genuinely-unclaimed slot. We have exhausted "≤9B production on
counting," NOT the method space.

**META-CAVEAT (load-bearing):** every P, bar, and "wall" in this program — including this retro, Fable's
rulings, and the pre-GPU reviews — is an **all-Claude self-consistent loop**. Cross-family review has only ever
touched CODE, never the central thesis. **Before trusting "where the headroom is," break the loop** (see §3.0).

---
## 2. THE REFRAME — where a METHOD can still win (do NOT re-fight the ≤9B production wall head-on)
The methods died because the reader/PRODUCTION is the wall AND retrieval also fails there → no win over the
panel. A method-win requires a cell where ALL hold: (a) full-context is INFEASIBLE (genuinely long) so retrieval
IS the panel; (b) the METHOD's structure (coverage / by-construction aggregation / recallable cache) beats
RETRIEVAL's recall+precision; (c) PRODUCTION is NOT the bottleneck (short/templated answers, or answers the
oracle shows are easy once the evidence is in-context). Find that cell.

Three ways to escape the production wall (pick by the §3.0 probes, then PIVOT the cell):
- **(i) Aggregation-by-construction (M1 TALLYFLOW):** the ONLY surveyed root attack — an additive kernel-measure
  event memory makes cross-segment counting/enumeration a THEOREM (auditable, length-free), dodging the F1/
  extraction wall. RISK: it reads a frozen ≤9B perceiver — D1's coupling result predicts those features may not
  linearly separate present-vs-absent. The §3.0 probe settles this ~free.
- **(ii) Change the SCALE:** the whole program HELD ≤9B ("working scale"). The recurring wall is a ≤9B
  PRODUCTION ceiling. Does it LIFT at 32B/72B — i.e., is production a scale artifact? If a method's structural
  advantage (coverage/aggregation) only pays off once production works, a larger base may unlock the win. This
  needs a charter amendment (DEC1 says ~7-9B) — SURFACE it to the human as a mandate-justified relaxation.
- **(iii) Change the TASK to a retrieval-can't-saturate, production-easy regime:** O13's one caveat = dispersed
  MULTI-FACT / cross-modal COMPOSITION / non-lexical evidence, where dense retrieval provably can't cover the
  evidence and the answer is short. The genuinely-UNCLAIMED slot (verified 2026-07-09): audio + joint-AV
  KV-cache RETRIEVAL (M8) — reframe it from efficiency to ACCURACY (recallable-vs-evicted beats full-context on
  content the full model can't hold in-window). A cross-modal task where one modality is off-screen (audio event
  with no visual) is a place captions + retrieval both fail and a joint-AV method can win.

Efficiency-only directions (M4 AV-ARBITER; M8-as-efficiency) do NOT satisfy the mandate unless the charter is
amended — flag, don't pursue as the headline.

---
## 3. THE HUNT (immediate → then the funded shot)
### 3.0 De-risk pair FIRST (both ~free; the human approved these) — they aim the hunt
1. **M1-alive probe (~0 GPU / <0.5 GPU-h):** extract FROZEN Qwen2.5-VL window features on the 505 gold windows
   (event present) vs the decoy windows (same-video E-absent; `countledger_sft_eval.build_decoy_windows`), fit a
   linear present/absent probe → held-out AUC. **High AUC → the wall is the DECODER (features carry the signal)
   → M1's by-construction readout is the LIVE method shot. Chance AUC → the wall is REPRESENTATIONAL → M1 dead,
   pivot to (ii)/(iii).** Reuses cached video sections; a frozen forward + logistic regression. (I had queued
   this; it is un-run — RUN IT FIRST.)
2. **Cross-family THESIS red-team (GPU-free):** commission gpt-5.6-sol-xhigh + gpt-5.3-codex-high (cursor-agent,
   see §5) to adversarially attack the central claim "the ≤9B production wall is real + where the headroom is."
   This BREAKS the all-Claude loop (§1 meta-caveat) on the strategic question — the single most important
   de-risk before spending GPU on a re-scoped hunt. Ask them explicitly: is the wall a ≤9B artifact? is there a
   task/scale where a method beats the panel that Claude's self-consistent pessimism is missing?

### 3.1 Then the funded shot (pick by 3.0; cheap-kill-first; pre-register; surface a beat before the big spend)
- If M1-alive → build M1 per `novel_methods_proposals_multimodal_longcontext_2026-07-09.md` §2.1 (reuse the D1
  ledger, `exhaust_set` machinery, `forge_compose` data) → its cheapest decisive probe (AQ-6 collision) → gate.
- Else → pivot the CELL: propose (to the human) a scale-unlock (ii) OR a new task in the retrieval-can't-saturate
  / unclaimed-AV-cache regime (iii), with a fresh oracle≫panel gap check + a cheap zero-train ceiling probe
  BEFORE any training (the discipline that has repeatedly saved GPU). New task/benchmark/base = a human DEC.

---
## 4. DISCIPLINE (non-negotiable — this is what keeps the hunt honest + cheap)
- **Cheap-kill-first:** zero-train / frozen-feature / oracle probes BEFORE any training run; a method earns a
  training spend only after it beats a cheap ceiling gate. (D1 cost ~13 GPU-h to reach a negative the CP-0 probe
  had ~priced at 0.02 — respect the probes.)
- **Cross-family the THESIS, not just the code** (§1 meta-caveat). Every go/no-go on a new cell gets a non-Claude
  red-team of the CLAIM before GPU.
- **Pre-registration:** frozen bars (git+chmod-444+sha256), MECE verdict trees, wrong-input/blind-floor controls,
  no post-hoc bar tuning. Reuse the CP-A/CP-A' instrument pattern (`countledger_sft_eval.py`).
- **Do NOT re-fight the ≤9B production wall head-on** (M2 EXHAUST-SET is a sharper redo of the loss D1 just
  failed — do not rebuild it as the headline). Attack the wall's ROOT (aggregation-by-construction) or AVOID it
  (change the cell).
- Released-data-only; one GPU job on `.haste_gpu.lock`; offline flags; IPv4; detached+checkpointed; commit at
  every STOP; NEVER push; NEVER ingest the spine (human's checkpoint).

---
## 5. ENVIRONMENT + STATE
Rig fenhabbanis; GPU RTX PRO 6000 97 GB (FREE); env `ml` (`/home/andbu/miniconda3/envs/ml/bin/python`); force
IPv4; repo `/home/andbu/Documents/autoresearch/BASED` (branch `master`, unpushed). GPU runs: `HF_HUB_OFFLINE=1
HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, nohup + per-item checkpoint, watch by an
`until`-loop (does NOT survive a session boundary — re-arm on resume).
- **Data:** UnAV-100 extracted at `data/unav100/.../raw_videos` (10790 mp4, ≤60s). EC-Bench 505 pinned
  (`research/countledger_probe_pins.json`); ~2607 cached video sections at the CP-0 VID_CACHE path (see
  `ledger_v_gpu.VID_CACHE`). NOTE the null wrong-input videos are ~40% dead (link-rot) — a known data-rot.
- **Cross-family:** `/home/andbu/.local/bin/cursor-agent -p -f --output-format text --model <m>` from an
  isolated empty dir; `gpt-5.6-sol-xhigh` (concept) + `gpt-5.3-codex-high` (code); verify non-Claude self-ID
  (silent-fallback guard). Fable = `Agent(model:"fable")` for verdict/leaf forks.
- **Read on resume:** `research/RESUME.md`, this doc, `research/countledger_cpa_prime_summary.md` (D1 result +
  3 Fable rulings), `tasks/whjcgo7s2.output` (the 8-lens direction assessment), the mm docs
  (`deep_research_result_multimodal_longcontext_methods_2026-07-08.md`,
  `novel_methods_proposals_multimodal_longcontext_2026-07-09.md`,
  `cache_then_search_multimodal_longcontext_2026-07-10.md`), `ACTION_QUEUE_MM.md`, `/home/andbu/Documents/
  autoresearch/RESEARCH_MAP.md`. D1 CP-A/CP-A' verdicts feed spine ids F7/O5/DEC6 (MM-XCONS assigns at ingest).
- IN-FLIGHT at handoff: a D1 in-domain-fe checkpoint sweep (step-500) may still be finishing; fold it into the
  D1 coupling figure — it does NOT change the D1 verdict or this mandate.

---
**One-line orientation:** the mandate is a METHOD that beats the panel — NO boundary paper. D1 died on the ≤9B
production/emission-discrimination wall (a recurring wall, not a peripheral loss). We have exhausted "≤9B
production on counting," NOT the method space. Run the two ~free de-risk probes (M1-alive frozen-feature
separability + a cross-family THESIS red-team to break the all-Claude loop), then either fund M1 (if the wall is
the decoder) or PIVOT THE CELL (scale-unlock, or a retrieval-can't-saturate / unclaimed-AV-cache task where the
method's structure beats retrieval and production is easy). Cheap-kill-first; pre-register; cross-family the
thesis; do not re-fight the production wall head-on. Find the winning cell.
