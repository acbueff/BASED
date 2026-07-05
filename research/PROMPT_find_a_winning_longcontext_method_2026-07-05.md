# Research prompt — BASED: find a long-context method that BEATS the standard baselines (a METHODS paper)

*Human-directed research-ideation task (2026-07-05), opening the **BASED** program — a HARD PIVOT away from
HASTE's characterization/boundary framing. The human wants a **method that wins**, not another honest boundary.
This prompt asks you (the research agent) to generate, red-team, and RANK concrete long-context method
directions — grounded in the long-context literature (the HASTE wiki + the web) and in what the HASTE program
already MEASURED — under one binding constraint: **the method must beat the standard long-context baselines,
in particular BM25.** STAGED ideation; the engineer validates every load-bearing claim before any build.*

---

## §0 — The mission, and the HARD RULE (non-negotiable; it governs everything below)

**Goal.** Produce a **strong methods paper**: a NEW long-context method that **BEATS all standard long-context
baselines on accuracy — in particular BM25, and also dense retrieval and full-context — OR generalizes across
long-context tasks better than any baseline.** Beating BM25 is a hard requirement, not a nice-to-have.

**THE HARD RULE (repeat it to yourself for every direction you consider):**
> Every direction you propose MUST have a concrete **WIN STORY**: (a) *which* baselines it beats, (b) on *what*
> task family / benchmark, and (c) the **mechanism** by which it beats them — i.e. the thing the baseline
> *structurally cannot do* that the method can. A direction whose most honest outcome is "characterize a
> boundary," "match retrieval," or "win only where the base model has collapsed" is **REJECTED — do not
> propose it.** If you cannot state in one sentence why the method beats BM25 on some real task family, discard
> it before writing it down.

**The "why would anyone use this?" test (apply to every direction).** Answer it in one sentence. If the honest
answer is "you have a weak base that collapses," or "retrieval isn't available," or "it ties retrieval but is
cleaner" — the direction FAILS the test. A passing answer names a task family where the method is measurably
the best available option a practitioner would reach for.

This is the discipline that the prior program lacked at the framing level, and it produced an honest paper that
a reviewer would reject with *"a method that loses to full-context and to BM25 — why would anyone use this?"*
BASED exists to answer that question with a win, or not to exist.

## §1 — What HASTE already MEASURED (the constraints — internalize them; do not repeat the dead ends)

These are empirical results from the predecessor program (`HASTE-v2/research/FINDINGS.md`). They sharply
constrain where a win is even *possible*. Read them as the map of the minefield.

- **THE WALL (F41 / O13) — the single most important constraint.** On **single-hop factoid QA**, dense
  retrieval selects the gold passage **~100% of the time = the ORACLE**. Measured: an oracle that picks the
  gold span does NOT beat retrieval (paired margin ≈ 0, CI ≤ +0.035, ≪ a +0.15 bar), because retrieval already
  achieves the ceiling — even under paraphrase. **Corollary (binding): no selection/retrieval method, however
  perfect, can beat BM25/dense on single-passage factoid QA.** To beat retrieval you MUST operate on a family
  where retrieval does NOT saturate the oracle. If your direction's win is "select better on factoid QA," it is
  already disproven — discard it.
- **WHERE RETRIEVAL IS WEAK (the openings — measured).** In R3 we measured that **single-pass retrieval
  (BM25/dense/even a cross-encoder reranker) MISSES the 2nd-hop answer paragraph on 47–81% of two-hop
  questions** — because that paragraph is reached via a bridge entity, not by matching the query. This is a
  *real, quantified* retrieval failure. By extension, retrieval is structurally weak on: **multi-hop / bridge
  reasoning; aggregation / counting / set queries** (top-k under-recalls dispersed evidence); **global synthesis
  / summarization** (no single query-matchable passage); **cross-passage relevance** (relevance that only
  emerges from combining passages). **These families are where oracle ≫ retrieval — i.e. where a method can
  win. Anchor the search here.**
- **THE COLLAPSE-REGIME TRAP.** HASTE's only wins were where the base model's own attention had *already
  degraded* (NIAH @32K on a 1.5B base). A method that wins only on a collapsed/weak base is uninteresting and
  fails the "why use this" test. **The method must win on a WORKING base** — a 3B (or 7B) model that reads long
  context competently. Winning must come from doing something the working base + retrieval cannot, not from
  propping up a base that can't read.
- **THE EFFICIENCY REALITY.** HASTE had *no* efficiency win (its scoring pass forwards the full context, so
  encode-FLOPs ≥ full attention). The PRIMARY bar for BASED is **accuracy that beats the baselines**; an
  efficiency edge is a bonus, not a substitute. But note the strongest "why use this" stories combine an
  accuracy win with a regime where full-context is infeasible (extreme length) or where iterative retrieval is
  expensive.
- **A LIVE POSITIVE ASSET (F41 / F22).** The frozen decoder's **own attention heads carry a genuinely
  query-DEPENDENT signal** — a training-free selector that scores context tokens by the attention they receive
  from the question tokens (read at the model's retrieval heads) recovers the gold passage on 100% of trials
  with the correct query vs 37–40% with a wrong query. The decoder *knows* what's relevant; the open question
  is turning that into a method that beats retrieval on the families above. This is a seed, not a solution.
- **CLOSED — do NOT re-propose** (these failed under controlled tests; re-proposing them wastes the cycle):
  query-BLIND salience selection (F28–F35: future-attention, surprise, TIE, generic-Δ, block selection all
  floor); a pooled-query MLP scorer over residual-stream states (F35: +0.014 genuine query content); soft
  continuous compression at high ratio (only reaches parity below ~50×); the two-lane "gist" summary lane (dead
  under LoRA). Any new idea must differ MECHANISTICALLY from these.

## §2 — The baselines to beat, and exactly where each is weak (the target)

You must beat these — honestly, not strawmanned. For each, know its weakness (that is your opening):

- **BM25** — query-aware LEXICAL term-matching, passage-level. STRONG: lexical single-passage relevance (its
  home turf; do not try to beat it there — see the WALL). WEAK: semantic paraphrase, multi-hop (bridge not
  query-matchable), aggregation/coverage, any non-lexical relevance.
- **Dense retrieval** (bge / E5 / GTE bi-encoders; ColBERT / late-interaction; SPLADE) — semantic
  single-passage matching. STRONG: paraphrase, semantic single-passage. WEAK: multi-hop, aggregation, global
  synthesis, cross-passage reasoning-to-relevance. **Dense is the "real bar" — beating BM25 but losing to a
  bge-reranker is not a win.** Include a cross-encoder reranker in the panel.
- **Full-context** (the base model reads everything) — STRONG when it fits and the base doesn't collapse (a
  strong 3B/7B reads 32K–128K well). WEAK: extreme length (OOM / cost), lost-in-the-middle degradation, and
  genuinely long-range synthesis. Beating full requires either extreme length or a task full measurably
  struggles with — NOT a length the base handles fine.
- **Iterative / agentic RAG** (IRCoT, self-ask, FLARE, ReAct-retrieval) — the field's answer to multi-hop:
  multi-pass, query-reformulating retrieval. **If you target multi-hop, this is the comparator that matters** —
  beating single-pass BM25 on multi-hop while losing to iterative RAG is NOT a methods-paper win. You must beat
  it on accuracy, or match it while being materially cheaper (fewer forward passes / no re-prefill per hop),
  and say which.
- **Long-context architectures** (the base itself: strong long-context LLMs, and compressive/recurrent memory
  — Titans/TTT, Mamba/SSM, Infini-attention, YOCO). If your method IS an architecture, it competes with these.

## §3 — The methodology discipline (carry over what worked in HASTE — it is the program's crown jewel)

Every direction you propose must come with these, because they are what turns ideation into a defensible paper:

- **The ceiling gate (the O13 lesson, mandatory — stated per direction).** Before any build, establish the
  direction's *achievable ceiling* on the target family and check it clears the baselines:
  - For **selection-class** methods (pick evidence → read it): the oracle = the ideal selection (e.g. the gold
    passages). Does the oracle **beat retrieval on the family**? If not, the direction is DEAD (the O13 wall).
  - For **non-selection / orthogonal-architecture** methods (an SSM/recurrent reader, a test-time-adapted
    memory, a from-scratch retriever, an attention-architecture change): the oracle-selection gate does not
    apply — instead state the analogous ceiling (e.g. the method's own upper bound / a skyline oracle for the
    task) **and** a feasibility check (does the paradigm even run at the target length/scale on 3B@96GB or
    7B@HPC?), and argue why the paradigm can beat full-context AND retrieval on the family. A direction whose
    best conceivable version still ties the baselines is DEAD before any build.
  This one check per direction would have saved the prior program a GPU-day.
- **Cheapest decisive experiment first.** For each direction, the cheapest (ideally zero-train) experiment that
  would KILL or GREEN-LIGHT it — the premise measured before the method is built (the R3 recall-pre-pilot
  lesson: `crux headroom ≤ 1 − retrieval's recall of the needed evidence`).
- **Pre-registered success bar.** A concrete, paired-statistics bar the method must clear to count as a win
  (e.g. `method − max(BM25, dense, reranker, iterative-RAG) ≥ +X`, 95% paired-bootstrap CI > 0, on a named
  benchmark), decided BEFORE the run.
- **Honest, complete baseline panel + wrong-query / ablation controls.** BM25 + dense + reranker + full +
  iterative-RAG + the method's own ablations, all measured on the same trials.
- **Scale.** 3B on the current system (RTX PRO 6000, 96 GB); 7B via HPC if a direction needs it. Win on a
  WORKING base. State each direction's compute cost and where it runs.

## §4 — Seed directions to develop, red-team, and RANK (generate others too; each MUST pass the HARD RULE)

For EACH direction give: the mechanism; the **WIN STORY** (§0); the **oracle gate** (§3); whether it beats
*iterative RAG* and *full*, not just single-pass BM25; the cheapest decisive experiment + pre-registered bar;
the honest failure mode; and the one-sentence "why use this." Then RANK by
`P(beats BM25 on a real family) × P(beats dense + reranker + iterative-RAG + full) × cheapness-to-de-risk ×
methods-paper-strength`.

Seeds (informed by what HASTE measured — develop, red-team, extend, and add your own from the literature):

1. **Decoder-native multi-hop / bridge-following selection (the strongest seed from our OWN data).** R3
   measured that single-pass retrieval misses the 2nd-hop paragraph 47–81% of the time; F41 showed the
   decoder's attention is genuinely query-dependent. Mechanism: use the decoder's own attention (iteratively)
   to follow bridges — attend from the question, surface the bridge entity, re-attend to find the passage the
   query never pointed to — assembling ALL hops into a fixed budget the base then reads. Win story: beats
   single-pass BM25/dense on multi-hop QA (MuSiQue, 2WikiMultihopQA, HotpotQA-bridge) *at a base that can read*;
   competes with iterative RAG but decoder-native (no external re-prefill per hop → potentially cheaper). Oracle
   gate: oracle (all gold hops) ≫ single-pass retrieval — R3 already suggests YES. The hard comparator: must
   beat or undercut iterative RAG. Prior blocker (be honest): a 1.5B base could not DO the multi-hop read even
   given the golds — so this is a 3B/7B direction.
2. **Coverage / aggregation-optimized selection.** For "list all X," counting, and set/aggregation queries,
   retrieval's top-k systematically UNDER-recalls dispersed evidence. Mechanism: selection that optimizes
   RECALL/coverage of the answer set (submodular / diversity-aware / entity-coverage), not top-k similarity.
   Win story: beats retrieval on aggregation benchmarks where the answer requires many passages. Oracle gate:
   oracle (all evidence passages) ≫ retrieval top-k on aggregation — very likely YES. Name the benchmarks.
3. **Selection distilled from the DECODER'S ANSWER signal (query-CONDITIONED, not query-blind).** Distill a
   selector from what the full model actually attends to / needs when *answering* (reader answer-attention à la
   FiD-KD/Atlas; RECOMP `log p(y|s,q)`; leave-one-out passage importance). Win story: captures answer-relevant
   evidence that lexical/dense retrievers miss (multi-hop, cross-passage), beating BM25/dense on semantic +
   multi-hop. Sharp warning: this is where F35 FAILED — but F35 trained on a query-BLIND target; the fix is a
   genuinely query-DEPENDENT, answer-conditioned target. Oracle gate + the F35 contrast are load-bearing here.
4. **Test-time training / adaptation over the context** (the Titans / TTT / test-time-memory line). Mechanism:
   a query-conditioned neural memory that ADAPTS to the specific long context at inference, then answers.
   Win story: could beat retrieval on tasks needing GLOBAL integration (synthesis, cross-document reasoning)
   that no top-k selection captures. Risk: complexity + a real win vs a mere mechanism; must clear the bar on a
   named benchmark, not a toy. (Borrow Titans' *memory*, not its surprise-score — surprise-as-selector is
   closed, F32.)
5. **Long-range / non-extractive tasks where retrieval structurally cannot apply** — long-document
   summarization, book-level QA, code-repository reasoning, long-form synthesis (∞Bench, LongBench-v2,
   NoCha, novel-QA). Retrieval's chunk-then-topk destroys the global structure these need. Win story: a method
   that preserves/exploits global structure beats retrieval AND (at extreme length) full. Oracle gate is
   subtler here (no single gold) — define the ceiling carefully.
6. **Beat FULL-CONTEXT at extreme length on a strong base** (128K–1M), where full is infeasible or
   lost-in-the-middle degrades it. Win story: at lengths full can't fit/handle, a method that keeps the key
   evidence beats full and retrieval. Requires HPC / 7B + extreme length; state the compute honestly.

## §4b — Orthogonal architectures (MANDATORY coverage — the portfolio must NOT be all "frozen-decoder + selection")

The six seeds above lean toward HASTE's lineage (select evidence, read it with a decoder). That lineage is a
*prior*, not a boundary — and over-fitting the search to it is a known failure mode of this program. **You are
REQUIRED to develop at least THREE directions from paradigms OUTSIDE the frozen-decoder-plus-selection family**,
because the winning method may not be a selector at all. Treat these as first-class, held to the same §0 HARD
RULE and §3 ceiling gate, not as afterthoughts. Genuinely orthogonal paradigm families to mine (wiki + web,
2025–2026):

- **Recurrent / state-space / linear-attention readers** — Mamba/Mamba-2, RWKV, RetNet, gated DeltaNet, and
  hybrids (Jamba-style). These read the whole stream in sub-quadratic cost and could beat *full-context* at
  extreme length and *retrieval* on global-integration tasks. Win question: does the recurrence's state carry
  the dispersed/multi-hop evidence that top-k retrieval drops? Feasibility: can it run/train at the target
  length on the hardware?
- **Test-time training / test-time adaptation / neural long-term memory** — TTT-layers, Titans-style
  query-conditioned associative memory (borrow the *memory*, not the closed surprise-score), Memorizing-
  Transformer / kNN-augmented attention. Win question: does adapting to the specific context at inference beat
  retrieving from it?
- **Learned retriever / late-interaction AS the contribution** (not just a baseline) — a ColBERT/SPLADE/DPR
  successor, or a decoder-derived retriever, trained on a query-CONDITIONED, multi-hop-aware signal. Honest
  framing: this competes with the mature dense-retrieval literature — say what is genuinely new (e.g. a
  multi-hop-native or answer-attention-distilled retriever), or don't propose it.
- **Attention-architecture changes** — native sparse attention (NSA-style), landmark/hierarchical attention,
  YOCO, dynamic/learned sparsity, or attention-sink/streaming variants that *change what the model can reach*.
  Win question: does the architecture beat full + retrieval on long-range dependency tasks (RULER-QA, VT, NoCha)?
- **Iterative / agentic / draft-conditioned reading done RIGHT** — if the win family is multi-hop, the honest
  frontier is beating iterative RAG (IRCoT/self-ask) on accuracy OR matching it far cheaper (fewer passes / no
  re-prefill). A decoder-native or single-model version that undercuts multi-pass agentic RAG is a real method.
- **Training-regime / data-centric methods** (not architecture) — long-context curriculum, synthetic-data
  recipes, position-interpolation/length-extrapolation training, or context-ordering to defeat
  lost-in-the-middle. Win question: does the *training/ordering* change beat the baselines with no architecture
  change — a cheap, deployable win?

For each orthogonal direction, still deliver the full §7 packet (win story, ceiling gate, beats-iterative-RAG-
and-full, cheapest decisive experiment + bar, failure mode, "why use this", compute). Do NOT smuggle in a
paradigm that only wins on a collapsed base (the §1 trap) or that merely re-implements a closed dead-end.

**Portfolio requirement:** your ranked deliverable must span **≥3 distinct paradigm families** (i.e. not all
six-seed-style selection methods). If, after honest analysis, the single best direction IS a selection method,
say so and defend it — but you must have *tried* the orthogonal families and shown *why* they rank lower, not
skipped them. And keep mining beyond every list here: the mandate is to find the winning method, wherever it lives.

## §5 — The adversarial meta-questions you MUST answer (be your own harshest reviewer)

For the TOP-RANKED direction especially:
1. **Oracle gate:** does the oracle beat retrieval on the target family? Quote the expected headroom. (If no →
   the direction is dead; say so and move to the next.)
2. **The family is REAL:** name the specific public benchmark(s) (MuSiQue, 2Wiki, HotpotQA, ∞Bench,
   LongBench-v2, RULER, HELMET, NoCha, LV-Eval, BABILong, aggregation sets…). Is the win on a family a reviewer
   accepts as important, or one constructed to favor the method? A constructed-benchmark win is not a win.
3. **Beats the RIGHT baselines:** not just single-pass BM25 — does it beat dense + a cross-encoder reranker +
   **iterative/agentic RAG** + full? If it only beats single-pass retrieval, a reviewer says "just use IRCoT" —
   answer that.
4. **Works on a WORKING base** (3B/7B that reads well), not a collapsed one. Confirm the win is not the
   collapse-regime artifact that sank HASTE.
5. **"Why would anyone use this?"** — the one sentence. If it invokes a weak base or absent retrieval, fail it.
6. **The honest failure mode:** what single result would show this direction does NOT beat the baselines? (The
   cheapest experiment in §3 should target exactly that.)

## §6 — Resources + constraints

- **The HASTE wiki** (`HASTE/haste-wiki/wiki/`): `papers/retrieval-rag/`, `papers/token-selection/`,
  `papers/memory-recurrent/`, `papers/long-context-arch/`, `synthesis/`, `entities/models/` (titans,
  mamba, rwkv, retnet, infini-attention, yoco, perceiver, nsa…). Ground every direction in the literature.
- **The web** — recent (2025–2026) long-context method papers, benchmarks, and leaderboards. Cite specifics.
- **The HASTE spine as prior-art** (`HASTE-v2/research/FINDINGS.md`, `DECISIONS.md`): the WALL (F41/O13), the
  retrieval-weakness openings (R3), the closed dead-ends (F28–F35). Do not contradict measured results.
- **Reusable harnesses** (copied into `BASED/scripts/`, `evaluation/`): the matched-budget + oracle machinery
  (`eval_o13_arms.py`), retrieval baselines (BM25/dense/reranker), RULER/HELMET/MuSiQue/HotpotQA loaders,
  paired-bootstrap stats. A new direction's decisive experiment should reuse these where possible.
- **Scale:** 3B on the current 96 GB GPU (default); 7B via HPC if a direction requires it. Working base only.

## §7 — Deliverable (what you return)

A **ranked list of candidate directions spanning ≥3 distinct paradigm families** (§4b portfolio requirement —
not all selection-over-a-frozen-decoder), each tagged with its paradigm and each with: (1) mechanism; (2) the
WIN STORY (baselines beaten, family, mechanism-the-baseline-lacks); (3) the **ceiling gate** (§3 — for
selection methods: does the oracle beat retrieval, with expected headroom; for orthogonal architectures: the
achievable-ceiling + feasibility argument); (4) whether it beats dense + reranker + iterative-RAG + full — not
just single-pass BM25; (5) the cheapest decisive experiment + a pre-registered success bar; (6) the honest
failure mode; (7) the one-sentence "why use this"; (8) compute cost + 3B-vs-7B (+ HPC if needed). Then: **ONE
top recommendation**, its single cheapest decisive de-risking experiment (ideally zero-train, on the existing
harness where applicable), and the pre-registered bar it must clear. If the top pick is a selection method,
explicitly justify why it out-ranks the orthogonal families you developed (do not skip them). Flag any
direction that collides with a §1 closure or fails the §0 HARD RULE, and say so rather than smuggling it
through. **The engineer validates every load-bearing empirical claim against source before any build.**

---

*Discipline reminders: this is a METHODS paper — a win, not a boundary. Beat BM25 (and dense, reranker,
iterative-RAG, full) on a real family, on a working base, for a reason a practitioner would care about — or
report honestly that a direction cannot, and move on. No direction survives that fails the oracle gate.*
