# SCC verification verdict — PROCEED (build the gate), on Loong, novelty narrowed to verification+coverage

*Engineer/researcher, 2026-07-06 (Opus 4.8). Consolidates the SCC verification workflow `wf_4279bf29`
(interrupted mid-run, but 5/6 source results recovered from the journal + agent transcripts under
`.claude/.../workflows/wf_4279bf29-d5e/`). All method claims `[EXT]`; every load-bearing number traces to a
workflow agent's `StructuredOutput`. STAGED — not ingested. Next-free spine ids: F1 / O2 / DEC3.*

---

## Bottom line

**PROCEED to the SCC gate.** SCC is **not** prior-art-dead and **not** stale-wall-dead. The full retrieval+
thinking panel is confirmed **un-run** across all 10 surveyed papers (validates both the opening and the
boundary thesis). **Loong (arXiv:2406.17419, EMNLP 2024 Oral) is a usable exhaustive-evidence benchmark** —
Comparison + Clustering subtasks, all-docs-relevant/no-distractor design, frontier full-context tops out at
~54 (Comparison) / ~46 (Clustering) ≪ the 70% stale threshold. **DocFinQA is OUT** (task-mismatch, single-span).

**One threat sharpened, not killed — RAH (arXiv:2606.13643, June 2026):** it already does *executable
aggregation over structured records from chunked reading* and hits **81–90% on OOLONG-synth with FRONTIER
backbones (GPT-5 / Sonnet-4.5)**. That collapses SCC's novelty to a narrow, defensible core — **verbatim-offset
machine-verified records (string-match, zero LLM-judge, reject+re-extract) + a read-once coverage guarantee +
substitution-audited extraction** — which RAH openly lacks. **The gate must therefore prove an ACCURACY win,
not a trust/rigor win**, on a base where RAH's ceiling is not already hit (Qwen 7–8B, which RAH never tested).
This is the make-or-break for the methods-paper mandate and must be built into the gate (see §5).

---

## §1 — The 5 verified results (source-traced)

| # | agent | question | verdict | verified |
|---|---|---|---|---|
| 1 | aa96 | DocFinQA fit | **OUT** — single-span/localized numeric, single gold chunk; retrieval BEATS full (GPT-4 47.5% w/retrieval vs 23.0% full) → contradicts SCC's recall-wall thesis | CONFIRMED |
| 2 | a87c | CoA / StructRAG prior art | **NOT prior art** — neither combines verbatim-machine-verified records + executable Python aggregation; both aggregate in NL via an LLM | CONFIRMED |
| 3 | afba | is the full panel un-run? | **CONFIRMED un-run** — max 1/3 legs in any paper, IRCoT absent lane-wide, never composed; stale-wall NOT triggered (exhaustive subtasks 27–59%) | CONFIRMED |
| 4 | a690 | RAH / MemAgent crowding | **PARTIAL — SCC survives but narrowed** — RAH is sharp partial prior art (executable aggregation over structured records); MemAgent is a clean contrast (RL lossy fixed-memory, no coverage). SCC's defensible novelty = verbatim-verify + coverage + substitution-audit | PARTIAL |
| 5 | a89e | Loong existence/scoring/gold/wall | **USABLE** — exists, exhaustive multi-doc QA, 4 SCC-target task types; LLM-judge scoring; gold-evidence PARTIAL (doc-level complete, structured answers for Clustering/Chain); wall NOT stale | CONFIRMED (content; schema-wrap failed, non-substantive) |

### Key numbers (traced)

- **DocFinQA (OUT):** 7,437 Qs, avg 123K words; single gold chunk per Q (4-gram match); program-execution
  scoring on ONE numeric answer. GPT-4 100K+ case: **47.5% w/retrieval vs 23.0% full-context** (retrieval wins →
  wrong direction for SCC). Not a stale-wall kill, not a prior-art kill — just wrong task family.
- **Loong (target):** 1600 instances (323/564/481/232 across Set1–4), ~11 docs/instance, EN+ZH, 3 domains
  (Financial/Legal/Academic). Scoring = **GPT-4-judge 0–100** (Accuracy/Hallucination/Completeness vs golden)
  → Avg Score + Perfect Rate. Full-context frontier (2024 models): **Comparison** Claude-3.5-Sonnet 54.21 /
  GPT-4o 50.50 / Qwen2-72B 42.38; **Clustering** Claude-3.5 45.77 / GPT-4o 44.29 / Qwen2-72B 36.71 (Perfect
  Rate 0.04–0.09); Set4 (200–250K) collapses (GPT-4o overall ~31). **No published Loong scores for any 2025–26
  frontier model or any Qwen2.5/3 or 7–8B model** → the working-base number is unmeasured and SCC must produce it.
- **RAH (the threat):** OOLONG-synth, GPT-5 backbone (199 samples, up to 4M tokens): full-context 59.22% / RLM
  64.38% / Codex 71.75% → **RAH 81.36%** (CI [76.0, 86.5]); RAH + Sonnet-4.5 = **89.77%**. OOLONG-**real** wall
  persists (GPT-5 = 36.53% @175K). RAH ran **no retrieval panel** (only full/RLM/Codex) → SCC's panel
  contribution is genuinely unoccupied. RAH's own admitted gap: "did NOT run a separate human validation of the
  extraction step" — no verbatim verification, no coverage guarantee (subagents get "relevant excerpts", a
  retrieval-like division, not exhaustive read-once).
- **Panel legs present (of {cross-encoder, IRCoT, thinking-full}):** SummHay 1/3, Loong 0/3, HoloBench 0/3,
  OOLONG 1/3, DocFinQA ~0/3, CoA 0/3, StructRAG 0/3, MemAgent 0/3, RAH 1/3, StrongerBaselines 0/3 → **max 1/3,
  never composed. IRCoT run by nobody in this lane.**

## §2 — Why this is PROCEED, not KILL

The two documented kill conditions (§7 of the handoff) both fail to fire:

- **KILL_STALE_WALL** — NOT triggered. On the exhaustive subtasks the strongest 2024 frontier full-context
  reader tops out ~54 (Comparison) / ~46 (Clustering); the only near-base point (Qwen2-72B, far larger than our
  7–8B target) is 42 / 37. A 7–8B full-context reader will be lower → **oracle ≫ panel headroom is real on the
  working base.** The ~24-point gap to 70% on Clustering makes a frontier-model stale-out on that subtask
  unlikely, though it is the one un-refuted residual (no 2025–26 Loong numbers exist).
- **KILL_PRIOR_ART** — NOT triggered. CoA / StructRAG / MemAgent do not combine SCC's stack; RAH is the closest
  and combines exactly ONE of the four distinctives (executable aggregation). The kill condition (a single
  published method combining verbatim-offset machine-verified records + coverage guarantee + executable
  aggregation + substitution-audited extraction) is **not met by any surveyed method.**

## §3 — What the verification CHANGED (must propagate into the gate)

1. **SCC's novelty is now narrow and specific:** verbatim-span machine-verification + read-once coverage +
   substitution-audit. The "executable aggregation over chunk-extracted records" framing is **no longer novel**
   (RAH owns it). Any writeup must claim exactly the narrowed core, not the broad pattern.
2. **The win must be an ACCURACY win, not a rigor win.** RAH shows the cheap unverified-excerpt version already
   scores 81–90% with a frontier backbone. So the gate must show that **verification + coverage actually buy
   end-task accuracy over an RAH-style cheaper arm** — otherwise SCC is a trust story, which the hard rule
   (§0 / DEC1) rejects. → **The gate needs an RAH-style ablation arm** (unverified excerpts, retrieval-like
   division, NL aggregation) alongside full SCC. This is new vs the handoff's arm list and is the single most
   important design change (see §5, pending Fable red-team).
3. **The base matters.** RAH used only GPT-5 / Sonnet-4.5. On Qwen 7–8B the agentic ceiling is untested — this is
   where SCC's structural guarantees plausibly buy the most (a weaker reader benefits more from offloading
   aggregation to Python and from being forced to read every chunk). Keep the base at Qwen 7–8B (as planned).
4. **Loong scoring is LLM-judge, not string-match.** SCC's verbatim-verification is an *internal mechanism*, not
   the scored metric; the scored win is the judge's rating on the final cited answer. Two consequences: (a) the
   per-record-recall ≥0.85 mechanism check uses Loong's document-level gold + (for Clustering/Chain) the
   structured enumerable gold answer, not a shipped span set; (b) we must run/validate a judge (GPT-4-class) —
   a new dependency vs the string-match G0 harness, and a cost/reproducibility consideration to flag.

## §4 — The crux the two searches still disagree on (what the gate resolves)

Does executing aggregation in **Python** over machine-verified records **bypass** the reader-composition wall
(Fable: yes — a program counts/compares perfectly given the table, so the residual is only per-record
extraction fidelity), or does the residual **re-appear** as extraction/composition failure (workflow: yes — the
composer is still an LLM deciding what to extract and how to type it)? **The gate measures exactly this**, via
the per-record recall mechanism check (≥0.85) sitting *below* the end-task bar.

## §4b — POST-FABLE UPDATE (the gate design is now FINALIZED — read the review)

Fable red-teamed this verdict (`research/reviews/scc_verdict_gate_review_2026-07-06__fable.md`): **PROCEED
upheld** (~20–25% zero-train, ~35–40% with the LoRA leg) with **7 required gate changes + a 3-rung cheap-kill
ladder that runs BEFORE the full build**. I also validated the a89e Loong claim against source (downloaded
`data/loong.jsonl`, read the repo's judge/metric code): **scoring is LLM-judge only, and the gold `answer` is
enumerable/string-checkable for L2/L3/L4** (Comparison=title-set, Clustering=`{Reference,Citation}` lists,
Chain=ordered title list) → a judge-free structured metric is buildable, and aggregation is a deterministic
Python op → the crux resolves structurally in SCC's favour (the wall is recall×typing, not composition). The
finalized gate + ladder live in `scc_gate_frozen_meta.json` and the review. §5 below is the ORIGINAL draft
(superseded on the strawman-arm and the 1.5× bar).

## §5 — The gate (ORIGINAL DRAFT — superseded by §4b + the frozen meta; kept for provenance)

**SCC zero-train compound-fidelity gate**, on Loong Comparison + Clustering (the exhaustive subtasks), Qwen
7–8B base, same items across all arms. Reuse `eval_g0_gate.py` (readers, `score_answer`, `build_read_messages`,
`run_ircot`, `paired_delta_ci`) and `eval_o13_arms.py` (BM25/dense/rerank). Net-new: streaming chunk-extraction
with verbatim string-match verification + reject/re-extract, the record schema, and the executable Python
aggregation.

**Arms (same items):** BM25, dense, cross-encoder reranker, IRCoT, full-context (Qwen non-thinking),
**thinking-full + self-ask (REPORTED, not gated)**, **RAH-style cheap ablation (unverified excerpts + NL
aggregation — NEW, the accuracy-vs-trust discriminator)**, **SCC (full: verified records + Python aggregation)**.

**Pre-registered bar (freeze a meta):** `SCC ≥ max(retrieval-panel + full) + 0.15 AND ≥ 1.5× max`; **per-record
recall ≥ 0.85** as the mechanism check; **SCC − RAH-ablation ≥ some positive margin** (the accuracy-not-trust
test — exact threshold to be set with Fable). Below end-task but above per-record recall → extraction-LoRA arm
licensed. Below both → STOP.

**Metric discipline:** Loong uses an LLM judge; adopt it (validate against a ~30-item human audit) rather than
string-EM, since substring-EM is invalid on chatty readers. Verdict-tree via the `g0_verdict.py` MECE pattern.

**Open design questions for Fable (§ next step):** (1) exact SCC−RAH-ablation margin + is the RAH arm
faithful/fair; (2) does the Python-aggregation-bypass crux need a *decomposed* mechanism check (record recall
vs typing accuracy vs aggregation correctness) rather than one recall number; (3) Loong judge reproducibility/
cost — is there a string-checkable subtask (Clustering's enumerable answer) that avoids the judge for the
mechanism leg; (4) scope so the thinking-full exclusion is DEFENSIBLE (long, many-doc, cost/latency-bound).

## §6 — Provenance & residual risk

- Workflow `wf_4279bf29` (interrupted by user; 4 clean results + Loong content recovered from the failed-schema
  `StructuredOutput`). Sources: DocFinQA arXiv:2401.06915; CoA arXiv:2406.02818; StructRAG arXiv:2410.08815;
  RAH arXiv:2606.13643; MemAgent arXiv:2507.02259; Loong arXiv:2406.17419 (EMNLP 2024, repo MozerWang/Loong).
- **Residual stale-wall risk (un-refuted):** no 2025–26 frontier or Qwen2.5/3 Loong scores exist. Cheapest
  next kill = measure Qwen-7/8B full-context on Loong Comparison/Clustering *first* in the GPU smoke; if it is
  already >~70% the wall is stale and SCC dies at near-zero cost. **Build this as the first GPU step.**
- **RAH is a June-2026 non-peer-reviewed preprint** (a690 verified PARTIAL). Re-verify its extraction/coverage
  claims from source before the writeup leans on "RAH lacks verification."
