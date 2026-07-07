# C1-TTT de-risk & pre-registration (T0, 2026-07-07)

**Lane:** C1-TTT ("TTT-vs-the-Panel") — deep-research RANK 1, un-parked 2026-07-07 as co-lead with PIXLEDGER
after the VoiceGiraffe data blocker stalled the audio lead.
**Agent:** T0. **GPU:** none used (de-risk only). **Status set:** FROZEN (see §7).
**Mandate:** deflate the un-de-risked 0.30, firewall novelty against qTTT/EASE-TTT/TTT-NTP/RAH, confirm
buildability, discharge `derisk_MUST_freeze_in_T0`, ratify/amend the T-P01 + T-RUN bars.

All primary sources fetched 2026-07-07 (arXiv abstracts + qTTT HTML body + OOLONG repo README). This lane is
**text** — where D1 and SCC already died — so the analysis is deliberately adversarial about the headline.

---

## 1. qTTT primary-source read (arXiv:2512.13898) — the deflation

Fetched the arXiv HTML body (§3.3 + results tables), not just the abstract. Verified facts:

| Question the meta asked | Primary-source answer | Direction |
|---|---|---|
| Is the headline only at 4B? Does an 8B result exist? | **8B EXISTS.** Evaluated Qwen3-**1.7B / 4B / 8B**, plus 32B in appendix. "Gains that strengthen with model size." | **↑ (good)** — removes the meta's biggest stated risk (iii) qTTT@8B non-transfer. |
| Is the +12.6pp vs FLOP-matched thinking? | **NO — the +12.6pp is over IN-CONTEXT LEARNING (ICL).** The gain **over thinking tokens is +6.1pp** (Qwen3-4B, LongBench-v2 avg). FLOP-matched. | **↓↓ (bad)** — the real margin over the eater is less than half the headline. |
| Is the thinking comparison FLOP-matched? | **YES.** §3.3 rule `T_think ≈ 2·N_qTTT·k`; defaults `T_think=8192, k=128, N_qTTT=32`. ">20% improvement under matched FLOPs" is a *relative* figure over thinking on a subset. | neutral — protocol is reproducible and we adopt it verbatim. |
| Which benchmarks? Any OOLONG? | **NONE on OOLONG.** Only **LongBench-v2** (6 domains) + **ZeroScrolls** (8 datasets incl. MuSiQue, NarrativeQA, QASPER). | **↓↓ (bad)** — the C1 PRIMARY benchmark is one where qTTT has **zero** evidence, and its mechanism is a mismatch there (see §3). |
| Inner loop | Gradient steps on **query-projection matrices only** (`W_Q^ℓ`), AdamW wd=0.01, LR **swept** over {3e-4…3e-7}, span `k=128`, `N=32` steps, plain NTP loss on the span. | neutral — fully specified, re-implementable. |
| Public code? | **NONE.** No GitHub in the paper; no repo found via search (OpenReview H0bcEdPCoc, ScienceStack, ResearchGate — none link code). | **↓ (bad)** — "qTTT public recipe reproducible" premise is **FALSE**; T1a must RE-IMPLEMENT + re-sweep the LR. |
| Where are qTTT's gains largest? | "Evidence most diffuse" retrieval tasks: Long Dialogue 30.8→43.6, Multi-Doc QA 40.0→46.0 (4B). Multi-hop (MuSiQue/QASPER) "consistently over vanilla thinking." | mixed — diffuse-**retrieval**, not find-all **aggregation**. |

**Bottom line on qTTT:** the mechanism is *query-projection sharpening to raise the target–distractor
attention margin*. That is a **retrieval** mechanism (find the one diffuse span), verified to beat thinking by
**~6pp** (not 12.6) at 4–8B on retrieval-flavoured QA. It has **never** been run on aggregation (OOLONG) and
**never** faced a retrieval panel (BM25/dense/reranker/IRCoT) — only ICL and thinking.

---

## 2. Novelty firewall (fetched all four)

- **qTTT (2512.13898)** — query-conditioned TTT, query-proj only, no evidence alignment, no panel, no
  aggregation. The verified positive that a panel arm (thinking) is beatable at working scale — **but only
  vs thinking, only on retrieval QA, only +6pp.**
- **EASE-TTT (2606.06906, Yuan et al.)** — **the real novelty threat.** Converts retrieved evidence chunks
  into "a **soft attention supervision target over their token positions**," adapts attention params, answers
  from full context. Evaluated vs full-context, retrieval-only, **and qTTT** on 6 LongBench QA tasks; "strongest
  macro-average." Model sizes: "three small decoder-only LMs" (undisclosed; deep-research says sub-2B). **This
  is evidence-aligned attention-supervised TTT already.** C1's mechanism is *identical in shape*; the ONLY
  differentiator is the **evidence source**: EASE-TTT uses within-context retrieval to pick spans; C1 uses the
  decoder's own **retrieval-head (F22/qattn)** attention. Novelty has narrowed to a single swap.
- **TTT-NTP (2606.21803, Ouyang/Cai/Hu)** — TTT with next-token prediction; **has an 8B result** (Llama-3.1-8B,
  Mistral-7B, Qwen3-4B/0.6B) but **modest**: +2.9–4.1 on RULER-13, +3.7–5.6 on LongBench-v2. NTP-target (not
  query-conditioned, not evidence-aligned), no panel, no OOLONG. Positions as a weaker generic sibling — a data
  point that TTT-at-8B works but only modestly, and a control target (generic-NTP-TTT) for the diff-in-diff.
- **RAH (2606.13643, Lumer et al., "Recursive Agent Harnesses")** — OOLONG-synth **81.4% (GPT-5) / 89.8%
  (Claude Sonnet 4.5)** — but **FRONTIER backbones + a full agentic harness** (filesystem, code exec, parallel
  subagents, 4M-token context). Does **not** pre-empt the ≤8B working-scale regime (frontier + massive agentic
  compute, not a buildable 8B method). **BUT** it is a framing/panel threat: (a) it proves OOLONG aggregation is
  *not* impossible, so the "no method has entered the aggregation regime" claim must be scoped to "no
  **working-scale non-agentic** method"; (b) a reviewer will ask "why not run an agentic code-exec scaffold on
  your 8B model?" — an agentic-8B arm is a plausible UNLISTED panel member stronger than IRCoT.

**"What is new" sentence (frozen):** *"An evidence-aligned test-time-training method whose adaptation targets
are derived from the decoder's own retrieval-head attention (the owned F22/qattn mechanism — distinct from
qTTT's query-only projections and EASE-TTT's within-context-retrieval targets), evaluated as the first
composed-panel confrontation of the TTT family and the first TTT entry into the dispersed-aggregation regime
(OOLONG/HoloBench) where retrieval is structurally blind."* Exclusive window: **narrow, ~1–3 months and
tightening** (EASE-TTT June 2026, TTT-NTP June 2026, RAH June 2026 — the evidence-aligned-TTT space is
actively filling in). The novelty rests almost entirely on the **F22-target-vs-EASE-retriever-target
diff-in-diff** proving out; if F22 targets ≈ retriever targets, C1 is incremental over EASE-TTT.

---

## 3. The deepest new risk the harness 0.30 did NOT price: mechanism–regime mismatch

qTTT (and its family) works by **sharpening attention onto the query-relevant span** — raising the
target–distractor margin. OOLONG's aggregation / distributional questions have **no single target span**:
*every* chunk contributes (this is precisely why retrieval is verified blind and frontier readers score <50%).
There is no "distractor" to down-weight. So the mechanism that earns qTTT its +6pp on diffuse-**retrieval** QA
has **no obvious lever** on find-all **aggregation**. The C1 lane bet its PRIMARY benchmark on the one regime
where its base mechanism is least motivated. The F22-target variant faces the same wall: retrieval heads
localize *evidence spans*, but aggregation needs *all* spans weighted, not the top ones.

Counter-consideration (the reason the lane is not dead): OOLONG is also the one place the **panel is weakest**
— retrieval arms are structurally blind, frontier thinking <50%. So the bar "beat max(panel)+5pp" is *easier
to clear* on OOLONG than on factoid QA even for a mediocre method, because the panel ceiling is low. The lane
lives-or-dies on whether **any** weight-adaptation helps aggregation at all, not on qTTT's retrieval margin.

---

## 4. Deflated P(clears §0) — using BASED's OWN reranker+IRCoT experience

The harness 0.30 was dominated by risks (iii) qTTT@8B + (iv) RAH-scaffold. Re-pricing against primary sources
**and** BASED's priors:

**Downward:**
- The real qTTT margin over the eater is **+6.1pp (not +12.6)**, and it was measured **vs thinking/ICL only,
  never vs a reranker/IRCoT panel.** BASED's repeated lesson (D1, SCC, O13): a full-strength **bge-reranker
  saturates the oracle and eats every selection method** on entity-anchored QA. On LongBench-v2's
  retrieval-heavy tasks — exactly where qTTT shines — the reranker is likely the max panel arm, and qTTT has
  *never been shown to beat it.* C1 has faced a panel arm (the composed reranker+IRCoT) that qTTT never has.
- **Zero OOLONG evidence + mechanism–regime mismatch** (§3) on the PRIMARY benchmark.
- **No public code** → re-implementation + LR-sweep reproducibility risk.
- **EASE-TTT narrows novelty** to the F22-target swap (unproven it beats a retriever target).

**Upward:**
- **8B result exists and gains strengthen with size** — removes the single biggest harness risk (iii). This is
  the main reason C1 does not crater to D1/SCC's ~0.12.
- On OOLONG the **panel ceiling is genuinely low** (retrieval blind, thinking <50%), so the +5pp bar is more
  attainable there than anywhere BASED has probed.

**Decomposition of "clears §0":**
- P(T-P01 survives: qTTT@8B ≥ max(full panel)+5pp on OOLONG, McNemar p<.05, + MuSiQue no-harm) ≈ **0.28**
  (mechanism mismatch pulls hard; low panel ceiling pushes back; MuSiQue-no-harm vs a reranker is itself
  untested and could kill even a passing OOLONG cell — O13 showed retrieval *saturates* MuSiQue).
- P(T-RUN clears | survived: F22-target variant ≥ max(panel)+5pp **AND** ≥ plain qTTT) ≈ **0.60** (the F22
  mechanism must ADD over qTTT — the EASE-TTT-shaped bet).

**Deflated P(clears §0) ≈ 0.28 × 0.60 ≈ 0.17 → record 0.18** (range 0.15–0.22). Below the harness 0.30;
roughly PIXLEDGER's level. The 8B existence keeps it above D1/SCC (~0.12); the OOLONG mismatch + reranker prior
keep it well below 0.30.

---

## 5. Buildability

| Component | Status | Note |
|---|---|---|
| OOLONG data | **Public** (HF dataset; benchmark arXiv:2511.02817, Bertsch et al., CMU). | Load the dataset directly; do NOT depend on the harness repo (below). |
| OOLONG public harness (github.com/abertsch72/oolong) | **PARTIAL.** MIT, but **API-only via LiteLLM** and README says "full code and eval scripts release coming soon." | Usable for panel/reader arms via a **vLLM OpenAI-compatible endpoint → LiteLLM**. The **qTTT arm cannot go through an API** (per-query weight updates need direct HF-transformers access). → T1a builds the TTT arm as a **custom HF loop**, and reuses BASED's own `eval_o13_arms.py`/`loong_common.py` for the panel rather than the incomplete OOLONG harness. |
| qTTT recipe reproducible | **RE-IMPLEMENT (no code).** ~50 LOC over HF transformers (query-proj-only grads, AdamW wd .01, k=128, N=32, LR sweep). | Reproducibility risk = the LR sweep + confirming the +6pp-over-thinking replicates **at 8B on OOLONG** (never tested). This replication is itself a T-P01 output. |
| HoloBench oracle-SQL | **Real** (ICLR 2025, Maekawa et al., DB-ops aggregation over text). Oracle-SQL upper bound is **constructible by design** (queries map to SQL). | Public harness link **unverified** from the abstract. Keep **secondary/DEFER**; not on the T-P01 critical path. |
| MuSiQue (adversarial no-harm control) | **Reuse** — already loaded in BASED's O13 harness. | Same items/panel as O13. |
| Composed panel (BM25/dense/bge-reranker/IRCoT/full/thinking) | **REUSE, solid.** `scripts/eval_o13_arms.py`, `scripts/eval_scc_ladder.py`, `scripts/loong_common.py`. | The FLOP-matched thinking arm exists in the O13 harness; add the qTTT FLOP budget `N·k` matching. This is the single biggest de-risk: the panel is already owned + battle-tested. |

**Panel-harness reuse map (for T1a):** `loong_common.py` (loaders + metrics + McNemar) → `eval_o13_arms.py`
(BM25/dense/reranker/IRCoT/full/thinking arms, wrong-query control) → add `c1_ttt_arm.py` (custom HF query-proj
TTT) + `c1_ttt_verdict.py` (MECE tree pinned to the frozen bars, pattern `e0_a8_verdict.py`).

---

## 6. Bars ratified/amended + `derisk_MUST_freeze_in_T0` discharge

All six freeze items discharged:

1. **Deflated P** → **0.18** (§4).
2. **FLOP-matching protocol** → **FROZEN = qTTT's own §3.3 rule**: match TTT compute to thinking compute via
   `T_think ≈ 2·N_qTTT·k`; pre-commit `k=128, N_qTTT=32` (⇒ thinking budget `T_think≈8192`). Report BOTH the
   equal-`N` and the equal-FLOP points so the reviewer cannot contest the matching. Frozen; no post-hoc tuning
   of `N` to win.
3. **OOLONG subset + n** → **FROZEN**: T-P01 = **n=100 OOLONG-synth** (aggregation cells, the retrieval-blind
   regime) **+ n=100 MuSiQue** (O13 items, no-harm). Fixed seed, pre-drawn item ids logged before any run.
4. **qTTT reproducibility** → re-implement (no public code); **frozen recipe** = query-proj-only, AdamW wd .01,
   k=128, N=32, LR **swept on a HELD-OUT dev split only** ({3e-4,3e-5,1e-5,3e-6,1e-6,3e-7}, pick by dev, then
   frozen for test — the sweep must NOT touch the T-P01 test items). This is a bar-relevant amendment: without
   a held-out sweep the LR is a hidden researcher DOF that games the +5pp.
5. **T-P01 no-harm MuSiQue bar** → **RATIFIED**: qTTT-arm ≥ max(panel) − 0.02 on MuSiQue (McNemar), i.e. must
   not LOSE to retrieval where O13 showed retrieval saturates. **Amendment:** the wrong-query/shuffled control
   MUST NOT gain on EITHER benchmark (a gain under shuffled query ⇒ the TTT effect is not query-driven ⇒ KILL).
6. **RAH/TTT-NTP positioning** → written (§2). **Amendment (panel completeness):** because RAH shows an agentic
   scaffold clears OOLONG at frontier scale, T1a SHOULD add an **8B agentic/code-exec reader** arm to the panel
   if cheap (IRCoT is the current proxy); at minimum the paper scopes its claim to "working-scale
   **non-agentic**." Recorded as an OPEN item, not a T-P01 blocker.

**T-P01 bar (ratified, unchanged from meta except the held-out-LR + shuffle-both amendments):** qTTT-at-8B
(no F22) ≥ max(panel incl. FLOP-matched thinking) **+0.05** on OOLONG-synth (paired McNemar p<0.05) AND ≥
max(panel) **−0.02** on MuSiQue (no-harm) AND shuffled-query control does not gain on either. **KILL the whole
TTT lane** if qTTT-at-8B fails to beat the thinking arm here — do not build the F22 variant.

**T-RUN bar (ratified):** F22 evidence-aligned variant ≥ max(panel) **+0.05** on OOLONG **AND** ≥ the plain-qTTT
arm (the F22 mechanism must ADD over qTTT), paired McNemar; **diff-in-diff** isolating the evidence-alignment
delta from the generic-TTT delta (FILM discipline). **Amendment:** add **EASE-TTT-style
within-context-retrieval targets** as a third TTT arm in the diff-in-diff, so the paper can attribute any gain
to the **F22 head source specifically** rather than to evidence-alignment-in-general (this is the exact hostile
"incremental over EASE-TTT" rebuttal). Recorded as a T-RUN design requirement.

---

## 7. Self red-team + status

**Self red-team:**
- *Is T-P01 really the first decisive kill?* Yes — if qTTT@8B can't beat the FLOP-matched thinking arm on
  OOLONG (its untested regime), the F22 variant is almost certainly not going to, and the whole lane dies for
  ~1 GPU-day. Correct ordering.
- *Is the OOLONG bar gameable?* The held-out-LR amendment (item 4) closes the main DOF. The shuffle-both
  control (item 5) closes the "TTT gains from re-reading, not from the query" loophole. Pre-drawn item ids
  close cherry-picking.
- *Is the deflated P honest, or am I anchoring on 0.30?* The primary sources moved it in BOTH directions (8B
  exists ↑; no-OOLONG + no-code + EASE-TTT ↓↓). 0.18 reflects the net; I resisted parking it at 0.30.
- *Biggest residual unknown:* whether **any** weight adaptation helps **aggregation** (§3). This is genuinely
  unknown from the literature — no TTT paper has entered the regime — so T-P01 is a real experiment, not a
  formality. That is also what makes it PAPER-FEASIBLE either way.

**PAPER-FEASIBLE: YES** — the probe yields a publishable result on either branch: a positive ("TTT beats the
composed panel in the aggregation regime, and F22-head targets beat retriever targets") or a clean boundary
("The Panel Is the Ceiling extends to the whole TTT family in the one regime it was built for"), given the
pre-registered bars + diff-in-diff + shuffle controls. **WIN (clears §0) ≈ 0.18.**

**STATUS: FROZEN.** Data audit passes (OOLONG + MuSiQue + panel all runnable now; no data blocker),
`derisk_MUST_freeze_in_T0` fully discharged, bars set with two enforced amendments (held-out LR sweep;
shuffle-both control). Freeze mechanics: bars written to `c1_ttt_frozen_meta.json` → git commit → `chmod 444`.
Verdict-tree sha256-pin happens in T1a (`c1_ttt_verdict.py`), per ORCHESTRATION §0.

## 8. Fable go/no-go (2026-07-07)

**Verdict: GO-WITH-CHANGES.** The probe-week is cheap, the kill is pre-registered, the negative is
program-useful either way — but two zero-cost checks must pass before the T1a build, and three bars change.

- **(a)** GO-WITH-CHANGES. Do not start T1a until the two free pre-build checks pass (below).
- **(b) P too high — Fable says 0.10 (defends 0.08).** My 0.28 for T-P01 survival is generous: a from-scratch
  re-implementation (no code, LR-sweep) of a mechanism whose best *documented* margin is +6.1pp vs
  thinking-only on span-friendly tasks, asked to beat the *full composed panel* +5pp on the regime where the
  mechanism is least motivated → ~0.10–0.15, not 0.28. And 0.60 for "F22 adds over qTTT" ignores BASED's own
  **F35** (a trained query-aware head added only **+0.014**) + EASE-TTT already occupying evidence-aligned
  supervision. **Adopted: I deflate the frozen record to P ≈ 0.12** (meeting Fable's 0.10 most of the way; the
  8B-exists upside holds me a hair above). This is the honest number the mandate demanded.
- **(c) Kill-before-GPU checks (both FREE, inference-only, added as T1a preconditions):**
  1. **Baseline the composed panel + FLOP-matched thinking on OOLONG FIRST**, before any TTT code. The lane
     rests on "panel is weakest here." If max(panel) comes in ≥ ~50–55% (harness/parsing effects routinely
     inflate vs published frontier numbers), the low-ceiling counter-argument evaporates and this is D1/SCC
     again → **kill before build.**
  2. **Read EASE-TTT's ablations.** If evidence-supervision adds ≤2pp over query-only in *their* tables, F22's
     only differentiator is pre-dead and P(T-RUN adds) collapses regardless of T-P01 → **reconsider before build.**
- **(d) PAPER-FEASIBLE = YES, conditionally.** The boundary result is publishable *only if* the qTTT
  re-implementation first reproduces published LongBench-v2 gains within ~2pp; otherwise the negative reads as
  "failed replication," not "Panel-Is-The-Ceiling extends to TTT." Make reproduction a **hard gate.**
- **(e) Three bar changes before freeze (ALL ADOPTED):**
  1. **Replication gate** — T-P01 counts as a kill only after the qTTT re-impl reproduces published LongBench-v2
     gains within ~2pp (else "failed replication," not a boundary).
  2. **Oracle-span TTT arm in T-P01** — supervise with GOLD evidence spans (constructible on OOLONG-**synth**:
     the matching chunks are known by construction). If *oracle* supervision doesn't clear the bar, **no learned
     F22 target can** → kills the F22 build even if query-only qTTT scrapes through. This is the diff-in-diff
     ceiling we need anyway.
  3. **Paired significance** — McNemar/bootstrap on per-item outcomes, not raw point-difference; at OOLONG's low
     absolute scores +5pp on modest n is noise-dominated. (Already in the protocol; now explicit and binding.)

**Disposition:** all five folded into `c1_ttt_frozen_meta.json` before freeze. Net: **deflated P = 0.12**,
PAPER-FEASIBLE = YES (conditional on the replication gate), status FROZEN. The oracle-span arm + the two free
pre-build checks materially *improve* the kill (they can end the lane for near-zero GPU), so freezing with them
is strictly better than the meta's original T-P01.

