# Retro — 2026-07-06: G0 reader-ceiling gate → selection closed → deep methods search → methods-first pivot

*Engineer/researcher retro (Opus 4.8, `fenhabbanis`). Honest, to the ANDREAS_LEARNING_PROFILE bar — bottom
line first, hard truths, nothing compressed. Companion to the founding retro
(`2026-07-05_session_based-founded-d1-derisk.md`). Composed at the human's request mid-session (the SCC
verification is still landing — state noted where it's live).*

---

## 1. What I accomplished

Picked up from the D1-derisk handoff and drove a long, decisive arc. Everything staged in
`research/design_notes/` + `research/reviews/` + frozen metas, committed (no push/merge), spine left for the
human. Fable consulted at every fork and validated against source; cheapest-decisive-gate-first throughout.

- **Confirmed D1_DEAD** (validated the negative from the JSONs; the gold-bridge oracle arm gives the mechanism
  its best shot and it still loses to a $0 reranker — robust).
- **Built + ran G0**, the pre-build reader-ceiling gate (`scripts/eval_g0_gate.py` + `g0_verdict.py`, MECE
  self-tested; 7B retrieval heads derived). GPU-smoke caught 3 tokenizer/interface bugs a CPU test couldn't.
- **Caught + fixed a metric-invalidity failure that had produced a fully wrong verdict.** The first n=200 run
  fired gate-1 FAIL, but substring-EM @ MAX_GEN=32 on a chatty instruct model was invalid two ways
  (truncation deflation + hedge false-positives that scored refusals as correct). Fable-ruled invalid; fixed
  the protocol (concise+`unanswerable`, refusal-checked-first, MAX_GEN 128/2048, token-F1 secondary, a human
  audit of raw generations), re-ran clean.
- **G0 clean result → the selection thesis on MuSiQue-2hop is CLOSED.** Opening real (oracle_multi−full=+0.155,
  CI-clean) but uncapturable: recall wall (rerank ans_hop 0.455 vs the ~0.65 a selector needs), coverage cap
  (36–52% of golds exceed a 256-tok budget), and — the killer — a thinking reader + self-ask on full recovers
  ~half the reader gap for free while realistic selection *hurts* the thinking reader (−0.12). D3 (answer-
  attention retriever) dead but a genuine +0.145 mechanistic figure; D7 (precision) dead.
- **G0.5 (prompting-ceiling probe): INDETERMINATE** (closure 47.8%, CI [0.27,0.70]); selection confirmed dead
  even for a thinking reader.
- **FILM pivot gate (D6/reader-training): a "GO" that a zero-cost re-analysis exposed as HOLLOW.** FILM-7B beat
  its backbone +0.105 — but the pre-registered bar fired on the *wrong contrast*: a per-item diff-in-diff
  showed IN² closed only ~+0.02 of the residual (≈0, CI straddles) — a *generic* SFT gain, not the residual-
  closure D6 needs. Fable caught the gate-design error; the free diff-in-diff settled it without more GPU.
- **Two family-pivot ideations (Fable + a web workflow)** → the ~100–128K multi-hop cell, where QRHead
  (arXiv:2506.09944, read from source) is a *published existence proof* of BASED's own F22/F41 mechanism.
  Sharpened the novelty; **Fable's red-team showed the QRHead-pivot is an analysis paper, not a method** (and
  caught a real factual error I'd made — cross-encoders aren't "structurally blind").
- **A deep methods-paper search (Fable 8-direction ideation + a 5-paradigm web workflow)** → **both converge:
  no surveyed paradigm beats the full panel; the boundary paper is the modal outcome; the one live methods shot
  is SCC** (Streaming Context Compilation on exhaustive-evidence tasks — beat BM25 *by construction*).
- **SCC verification launched (running).** So far: not prior-art-dead, DocFinQA task-mismatched, **the full
  panel is un-run across all 10 surveyed papers** (validates both the opening and the boundary thesis); Loong +
  verdict pending.
- **The human locked the endgame directive:** methods paper mandatory, scope negotiable, bar = beat the
  standard baselines other manuscripts use (BM25/dense/reranker/IRCoT/full); thinking-full is a *reported
  comparison*, not the gate; boundary paper off the table as the goal.

Commits: through `9fff15a` (+ the directive + this retro). Nothing pushed/merged.

---

## 2. What I learned (methodological)

- **Validate the instrument before the verdict.** Substring-EM is invalid on chatty instruct/thinking readers —
  it scored refusals-that-name-the-entity as correct *and* truncated real answers, producing a confident-wrong
  G0 verdict until caught. The concise+refusal-first protocol + a human audit of ~30 generations is now
  mandatory for any instruct-model eval. The D1/3B harness only worked because base models emit terse
  completions.
- **A pre-registered gate can fire on the wrong quantity.** FILM's GO was real (FILM > backbone) but measured
  *generic improvement*, not the *residual-closure* the thesis needed. The lesson: the decision statistic must
  be the specific quantity (diff-in-diff), not a proxy a generic gain satisfies — and re-analyzing existing
  logs (zero GPU) can overturn a headline before spending more.
- **The thinking-reader-on-full + decomposition is the baseline that quietly closes the whole field.** Almost
  every published "beats full-context" long-context result beats only *vanilla* full or *weak single-pass* RAG/
  IRCoT — never a thinking reader + reranker + IRCoT together. That single omission is why the space *looks*
  open in the literature and *is* closed under a proper panel. This is the most load-bearing thing I learned.
- **Fable's failure mode is open-ended web ideation** (it spawns sub-agents and stops before integrating) —
  but it is exceptional on *focused analytical red-teams of a concrete artifact*. Give it a document to attack,
  forbid sub-agents, and use workflows for the web-sourcing. This turned Fable from looping to decisive.
- **Cheapest-decisive-gate-first kept paying off:** the free diff-in-diff killed FILM's optimism; the
  zero-GPU SCC verification is adjudicating prior-art/stale-wall *before* any build. Every GPU-day was earned.

---

## 3. What I'm least confident about right now

**Whether SCC clears the bar — and it hinges on things I have not yet measured.** Two specifics: (a) the
*composition-wall crux* the two deep searches openly disagree on — Fable says executing the aggregation in
Python bypasses the reader-composition wall; the workflow says the residual re-appears as extraction/
composition failure. Nobody has a number. (b) SCC's benchmark: DocFinQA is out (task-mismatched), so the whole
shot now leans on **Loong**, whose existence-with-usable-scoring and *wall-staleness* (does frontier/7B
full-context already read its exhaustive subtasks well?) I haven't confirmed — the verdict is still running.
The methods-paper shot rests on a benchmark I can't yet vouch for.

Beneath that: **whether SCC, even if it wins the gate, is *novel enough to publish*.** It is not prior-art-dead,
but its distinctive is narrow (verbatim-machine-verified records + coverage guarantee + *executable*
aggregation) against a crowded 2026 scaffold flood (Chain-of-Agents, StructRAG, RAH, MemAgent). The remaining
risk to a methods paper is looking increasingly like *framing/crowding*, not *capability*.

---

## 4. The biggest thing you're missing about the situation right now

**By relaxing the bar to exclude the thinking-reader-on-full, you've made a methods paper *reachable* — but you
have deferred, not removed, the exact wall that killed HASTE.** A 2026 long-context reviewer will reach for a
reasoning/thinking model on full context as *the* baseline, because that's what practitioners now use — and if
it beats our method, the paper dies in review regardless of the baseline set we chose. You can exclude
thinking-full from the *gate*; you cannot exclude it from the *reviewers*.

The mitigation is not to re-impose the harder bar (that re-closes the space) — it is to **scope to a regime
where the thinking-full read is genuinely *not* the practitioner's option**, so our exclusion is *defensible*,
not merely convenient: extreme length where a full read OOMs, cost/latency-bound deployment where a per-query
100K reasoning pass is infeasible, or exhaustive-evidence over many documents where thinking-full is both
attention-walled *and* prohibitively expensive. SCC on long exhaustive-evidence partly satisfies this — but
**I have not yet nailed the scope so that "we didn't compare to a thinking reader on full" reads as principled
rather than as dodging the strongest baseline.** That framing decision, made now, is what determines whether
the eventual paper survives review — and it matters more than the GPU gate.

---

## 5. What you don't realize

**On the current evidence, you are trading a strong, likely-true, novel *boundary* paper for a weak, uncertain,
crowded *methods* paper — and the directive that mandates the trade is a values choice the evidence does not
support.** Two independent deep searches, plus the entire measured spine (D1/G0/G0.5/FILM), converge on the
same thing: the panel is the ceiling, and *the residual above it is a reader-composition wall no
retrieval-or-selection method touches.* That is a genuine, publishable, field-level demarcation ("The Panel Is
The Ceiling") that nobody has published — arguably a *better* and more certain contribution than the ~25–35%
SCC shot.

You are entitled to say "methods paper or nothing" — that is a legitimate call about what deliverable you want.
But be eyes-open that (a) BASED has now pivoted five times to keep the "we win" thesis alive, which is exactly
the "gate whose modal outcome is *keep going*" pattern Fable flagged; (b) the directive means *if SCC fails,
the rule forces another pivot* rather than the boundary paper the evidence keeps re-surfacing; and (c) the
honest expected outcome of "methods paper mandatory" is a *longer* search ending in either a marginal/crowded
methods paper or eventual capitulation — while the boundary paper sitting on the shelf, fully evidenced, is
both the more likely-true result and the one HASTE's reviewer would have *respected* had it been framed as a
demarcation rather than a failed method.

The non-obvious reframe: **the boundary paper and the methods paper are not either/or.** SCC's own gate — run
with the full panel the literature omits — *is* the boundary paper's central experiment. Whether SCC wins or
loses, running it produces the demarcation. So the lowest-regret path is to run the SCC gate *as if writing the
boundary paper*: if SCC clears the panel, you have a method; if it doesn't, you have the strongest datapoint in
the demarcation. Framing it that way removes the "five pivots and nothing to show" tail risk the directive
otherwise carries — and it's the one thing I'd urge before the next GPU-day.

---

## State at retro time
SCC verification 4/6 (alive/not-prior-art; DocFinQA out; full-panel-un-run confirmed; Loong + verdict pending).
Endgame directive locked (methods-first; beat the retrieval panel + full; scope negotiable; boundary off the
table as the *goal*). Next: the verdict → if PROCEED, build SCC's zero-train compound-fidelity gate (bar = beat
BM25/dense/reranker/IRCoT/full; thinking-full reported), stop at the GPU gate for the human's go; if KILL,
pivot scope to the next BM25-beating method (extreme-length selection is the backup). Boundary-paper material is
fully staged as insurance. Next-free spine ids F1/O2/DEC3.
