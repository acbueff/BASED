# C1-TTT T-P01 cheap-kill probe — result (2026-07-07)

**Agent:** T-P01 · **Rig:** fenhabbanis (`ml` env; Qwen3-8B reader + bge-base-en-v1.5 + bge-reranker-base).
**Frozen meta:** `research/c1_ttt_frozen_meta.json` — pin MATCHES, `chmod 444`, UNTOUCHED (no bar moved).
**Manifest:** `c1_ttt_drawn_ids.json` (pre-drawn logged ids: 100 OOLONG-synth + 100 MuSiQue-2hop).

## Verdict leaf: `PRE2_EASE_ABLATION` → HUMAN_REVIEW
**Disposition (Fable-adjudicated, model:fable): NOT SURVIVED — a "lane-triage negative."** Weaker than
LEDGER-V's clean method-kill, stronger than PIXLEDGER's substrate-block. **STOP the lane; T-RUN stays
BLOCKED** (T-RUN requires SURVIVED). Fable vetoed any off-ladder exploratory qTTT run (manufacture-a-survive
pressure) — not run.

## The ladder terminated at the two FREE pre-build checks, exactly as designed
The `c1_ttt_verdict` ladder is MECE + ORDERED (PRE1 → PRE2 → REP → EAT → …); the two FREE checks fire first
("kill-cheapest-first, before any GPU spend"). Both are decisive here, and the expensive REP/EAT path is
independently infeasible in a cheap-probe budget — so neither a clean EAT kill nor a survive is reachable.

### PRE1 — panel-ceiling on OOLONG-synth (PASSES; notable — panel does NOT saturate)
Composed panel on the 100 OOLONG items (n=100, 8–16K context band), OOLONG official partial-credit scorer:

| arm | mean |
|---|---|
| bm25 | 0.2685 |
| ircot | 0.2310 |
| dense | 0.1800 |
| reranker | 0.1785 |
| full-context Qwen3-8B | 0.1611 |
| FLOP-matched thinking (T_think=8192) | TERMINATED-INCOMPLETE (orchestrator freed the GPU) |

**max(panel) = 0.2685 (bm25) ≪ 0.50 → PRE1 PASSES.** The thinking arm was terminated incomplete, but it is
bounded ≤1.0 and cannot lower the max; even a hypothetical thinking=0.50 reaches only the [0.50,0.55] HUMAN
band, never the >0.55 KILL — so the leaf is robust to the missing arm. **The low-ceiling premise HOLDS: the
composed panel is genuinely weak on dispersed aggregation (retrieval blind, full-context Qwen3-8B lowest at
0.16), so there is nominal headroom** — which is exactly why the lane could only die at PRE2/REP, not PRE1.
Notably bm25 (lexical) > full-context: on counting/frequency aggregation the reader gains nothing from seeing
the whole context. (Retrieval arms saturating would be a KILL; they do not.)

### PRE2 — EASE-TTT ablation (TRIPS → HUMAN)
EASE-TTT (arXiv:2606.06906) — the identified novelty threat (evidence-aligned attention-supervised TTT) —
reports in its own Table 1 that **evidence-supervision over query-only TTT adds +1.2 / +1.9 / +0.5 pp**
(Qwen3-0.6B / 1.7B / Llama-3.2-1B). **NO model size exceeds +2.0pp** → trips the frozen ≤2pp bar → HUMAN.
C1's SOLE differentiator is the evidence *source* (F22 retrieval-head attention vs EASE's within-context
retriever); EASE shows evidence-alignment-in-general buys ≤1.9pp over query-only, so the F22 source-swap is at
risk of being pre-dead. **Caveat for the human:** EASE tested only sub-2B models; whether evidence-supervision
helps more at 8B is untested. Per the frozen bar wording ("in THEIR tables"), the pre-registered reading is
HUMAN.

## REP replication gate — feasibility BLOCKER for the EAT path (not a kill)
Published qTTT@8B LongBench-v2 (fetched from source, results tables): ICL 32.3 / thinking 42.3 / **qTTT 48.8**
avg (gain **+6.5** over FLOP-matched thinking). Faithful qTTT §3.3 = next-token-prediction over a k=128 span,
updating **W_Q only** (K/V frozen). LongBench-v2 (N=503) has **median context 56,579 words (~75K+ tokens),
max 840K; only 13.3% fit ~16K tokens.** Reproducing 48.8 within 2pp requires qTTT (32-step adaptation +
full-context answer) over ~100K-token contexts across all 6 domains — this **exceeds a ≤1–2 GPU-day cheap
probe**, and a ≤16K subset is a different, easier benchmark at unusable per-domain n. Per the meta (Fable e1),
**no EAT method-kill may be reported on an unreplicated baseline.** Hence EAT is not cleanly reachable
regardless of PRE1/PRE2.

## Substrate-fitness pass (done FIRST; a sibling lane just died on it)
OOLONG-synth + MuSiQue load cleanly and instantiate the intended dispersed-aggregation / 2-hop tasks
(gold-as-prediction scores 0.975; task-type diversity LABEL/COMPARISON/NUMERIC/USER/DATE/timeline present).
**Fixed a harness schema bug:** T1a's `OOLONG_ANSWER_TYPES` named STRING/CATEGORICAL/BOOLEAN, which do NOT
occur in the released data (live types: LABEL/COMPARISON/NUMERIC/USER/MONTH_YEAR/DATE) — the fail-closed
schema assert would have crashed on most items. Harness-only fix (`scripts/c1_oolong_data.py`); the ported
OOLONG scorer logic is faithful to source (verified). **No meta/bar change.**

## Context-length + source caveats (pre-registered in the manifest)
The probe ran at 8–16K (feasibility bound for faithful qTTT), whereas OOLONG's headline difficulty (frontier
<50%) is at 128K; PRE1 passing at 8–16K only strengthens toward 128K (panel weakens with length). Single
content-source (imdb) in this band is a documented diversity limitation; task-type diversity is present.

## Numbers vs each frozen bar
- PRE1 panel-ceiling: **max(panel)=0.2685** vs bar (>0.55 KILL / [0.50,0.55] HUMAN / <0.50 pass) → **PASS**.
- PRE2 EASE-adds: **+0.019** (max macro-avg) vs bar ≤0.02 → **HUMAN (terminal)**.
- REP: **INFEASIBLE in budget** → BLOCKER for EAT (not computed, not a kill).
- EAT / WQ / OOL / MUS / ORC: **NOT REACHED** (terminal upstream).

## What a follow-up would need (for the human)
A real EAT/OOL test needs the **efficient KV-cached qTTT** (frozen full-context K/V + span-only W_Q pass) to
run LongBench-v2 (REP) and 128K OOLONG within budget — a distinct build, not a cheap probe. And even a passing
T-P01 would face PRE2: the F22 source-swap must beat an EASE-style within-context-retriever target by >what
EASE's own tables show (≤1.9pp) — a narrow, contested margin.
