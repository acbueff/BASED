# BASED re-pick after D1_DEAD — the pre-build reader-ceiling gate (G0)

*Engineer/researcher synthesis, 2026-07-05 (Opus 4.8, `fenhabbanis`). Inputs: the D1 de-risk run JSONs
(validated), a Fable (`claude-fable-5`) cross-family result-review + re-rank, three independent Claude re-ranks
(distinct priors), an adversarial red-team, and a web-sourced literature pass (primary citations). STAGED — not
ingested into the spine. NO GPU has been run this session; the gate below is human-gated.*

---

## Bottom line (up front)

1. **D1 is dead and the negative is robust** — re-querying the decoder's retrieval-head attention with the
   *exact gold bridge entity* reaches the hop-2 answer passage only **16%** of the time vs a $0 cross-encoder
   reranker's **49%** (MECHANISM −0.33, CI [−0.43,−0.24]). What died is *decoder attention as a passage ranker*,
   **not** "bridges can't be followed." No salvage probe — the best case for a fixed D1 is *matching* a free
   reranker, which fails the hard rule by construction.
2. **The correct next step is NOT to pick D3 vs D6 — it is to run ONE zero-train "reader-ceiling gate" (G0)
   before building anything.** All four independent voices (Fable, three re-ranks, the red-team) converge on
   this. The D1 build cost a full mechanism implementation to learn what a baseline *arm* would have shown; G0
   is one zero-train run that adjudicates the whole portfolio and — critically — measures the two most lethal
   "just use X" baselines that **have never been run in this program: a free thinking-model reader, and
   iterative RAG (IRCoT).**
3. **The reader — not selection — is the binding bottleneck, and it persists past 3B.** Given the gold
   passages, the 3B reader answers only EM 0.26; a *clean single* answer passage reads 0.63; full-16K reads
   0.18. The literature confirms this gap is **~17 pts even at 8B** (a "recognition bottleneck") — so it is not
   purely a 3B-collapse artifact. This points the search reader-side (D6/D7), away from more selection.
4. **The one thing that could kill the whole program is measurable and cheap:** a *thinking* reader
   (Qwen3-8B-Think, already cached locally) reportedly closes the recognition gap **for free**. If G0 shows a
   free thinking model reading full-16K already reaches ~oracle, BASED has no method here → a boundary/negative
   paper. G0 exists to find that out before any GPU-day is spent building.
5. **Honest divergence to surface to you:** Fable ranks **D3** (answer-attention-distilled retriever, amended
   to a *listwise* student) as conditional rank-1; the three Claude re-ranks + the literature rank **D6**
   (reader-side training) rank-1 and demote D3 hard (single-pass answer-attention almost certainly shares D1's
   failure; its real comparator is HippoRAG-2 / ReSCORE / BridgeRAG, not vanilla dense; a *training-free* method
   already beats that bar). G0 resolves this: it de-confounds and measures D3's cheap pre-check directly.

**The one sentence to remember:** D1 died because the decoder is a weak ranker, not because the idea was wrong;
the reader is the real wall, it survives to 8B, but a *free thinking model* might already climb it — so before
building D6/D3/D7 we run one zero-train gate that prices the reader, the thinking-model free-lunch, and IRCoT,
and lets a pre-registered verdict tree pick the direction (or send us to a boundary paper).

---

## §1 — What D1_DEAD licenses (and what it does not)

**Adopt this exact scoping** (Fable's wording, engineer-validated against the JSONs):

> *On MuSiQue-2hop at 3B, decoder retrieval-head attention is a weak passage ranker — below question-only dense
> retrieval — even when handed the gold bridge, and it is dominated by a $0 single-pass cross-encoder.*

The evidence is decisive at the level that matters (all numbers `[OURS]`, validated from
`paper_results_d1_stageB_musique_3b.json`):

| arm | ans_hop (answer-passage recall) | all_golds | EM |
|---|---|---|---|
| two_pass_oracle (re-query w/ **gold** bridge) | 0.16 | 0.43 | 0.19 |
| two_pass_attn (extracted bridge) | 0.07 | 0.19 | 0.10 |
| two_pass_wrong (wrong-bridge control) | 0.10 | 0.25 | 0.13 |
| sp_qattn (single-pass qattn, pass-1 only) | 0.11 | 0.315 | 0.16 |
| bm25 | 0.19 | 0.415 | 0.13 |
| dense | 0.30 | 0.61 | 0.20 |
| **rerank (bge-reranker-base, $0, single-pass)** | **0.49** | **0.69** | **0.26** |

- The failure is in the **ranking signal itself**, not the bridge idea: the gold bridge moved qattn ans_hop only
  0.11 → 0.16; correct−wrong bridge is just **+0.06** [+0.02,+0.11]. Question-*only* dense gets 0.30. A ranker
  that, given the bridge entity verbatim, still finds the (now lexically-present) hop-2 passage 16% of the time
  — *half* of dense's question-only rate — is simply a bad ranker.
- **Extraction is separately broken** (garbage spans: gold "Steve Hillage" → extracted ", Consul of France, was
  the"), but the oracle-bridge arm already firewalls this: the mechanism fails *even with perfect extraction*.
  The negative is safe against "extraction was the problem."
- **Artifact audit (three real biases, none rescuing):** (i) pass-2 picks only the single top non-hop1 passage
  (≈recall@1) while rerank fills the 256-token budget (~2 passages) — correcting to equal-k might lift 0.16 →
  ~0.25-0.32, still ≪ 0.49; (ii) the hop-1 anchor consumes budget on an often-wrong passage (a level effect on
  EM, not a rescue of a −0.33 recall gap); (iii) 42/142 golds were excluded for exceeding the 256-token budget
  — but this caps *all* arms symmetrically and cannot manufacture a paired −0.33. **Verdict: no salvage probe.**

**What is NOT licensed:** "the decoder can't follow bridges." The re-query-with-bridge *framework* was never
tested with a competent scorer; with the gold bridge appended, a BM25/cross-encoder re-query would rank the
hop-2 passage well — **but that just reinvents IRCoT, which is a baseline BASED must beat, not a method.** So:
the framework is alive but belongs to the baselines; the *decoder-native* instantiation is dead.

---

## §2 — Required updates to the measured map (carry into the spine when ingested)

1. **Downgrade the "live positive" (HASTE-F41/F22).** The 100%-vs-40% query-dependence was measured on
   *single-hop*, where ranking is easy. On multi-hop the same signal ranks *below BM25* (sp_qattn ans_hop 0.11 <
   bm25 0.19). Reword: *the decoder's retrieval heads are query-dependent but a weak absolute ranker, dominated
   by a $0 cross-encoder on the one family with headroom.*
2. **Shrink the "opening" (HASTE-R3).** It was stated as "single-pass retrieval misses the hop-2 passage." But a
   $0 cross-encoder finds it 49% of the time (all golds 69%) — its soft matching partially reaches
   "non-query-matched" passages (MuSiQue questions often carry a type descriptor of the hop-2 entity). The true
   residual opening is the **≤51% of hop-2 passages invisible even to a cross-encoder, minus whatever IRCoT eats
   — and IRCoT has never been measured in this program.** The opening is real but *unpriced against a binding
   baseline.*
3. **De-fund decoder-native selection as a family (D1/D2).** Both build on decoder attention as the ranking
   signal, now measured sub-BM25 at 3B. One near-free escape hatch: G0 includes an sp_qattn arm at 7B — re-open
   only if 7B qattn ans_hop ≥ rerank's 0.49 (expected: it won't).
4. **The family's exploitable core is PRECISION, not coverage.** `oracle_answer_only 0.63 > oracle_multi 0.54`
   (hop_necessity **−0.09**) means most answerable MuSiQue-2hop items are answerable from the hop-2 passage
   *alone*, and adding the clean hop-1 passage *hurts*. So the task is "rank the one answer passage the query
   can't reach" — good for a precision method (D7), and it **kills D2** (coverage is the wrong objective; the
   reader punishes it).
5. **The reader is (at least) co-bottleneck, on three independent measurements:** (i) full 0.18 vs
   oracle_answer_only 0.63 (a 16K positional/distraction collapse); (ii) hop_necessity −0.09 (the reader can't
   even compose two *clean* golds and is distraction-sensitive); (iii) the conversion gap — rerank has all golds
   in context 69% of the time yet converts to EM 0.26 (a rough decomposition: if the reader converted rerank's
   hits at the oracle rate, expected EM ≈ 0.49×0.63 + 0.51×0.06 ≈ 0.34; observed 0.26 → ~0.08 EM lost to
   distraction even conditional on evidence present; the sign is robust, the magnitude is an upper-ish estimate).

---

## §3 — The re-rank (with the honest divergence)

### Convergence (Fable + all three Claude re-ranks)
D1 dead, no salvage · **gate-first before any build** · the reader is the binding constraint · decoder-native
selection (D1/D2) closed against a $0 reranker · D4 (Titans/ARMT/TTT, from-scratch ≤760M weak base,
synthetic-only wins) and D5 (SSM-hybrid, Ω(N)-bits recall bound, no off-the-shelf 3B hybrid) remain dead.

### The divergence (D3 vs D6 as the lead build candidate)

**Fable's position — D3 (answer-attention retriever) = conditional rank-1**, with a sharp architectural
amendment I had missed and think is correct:
> A bi-encoder/cross-encoder student scores `(question, passage)` in isolation and *structurally cannot*
> condition on the *other* passage where the bridge lives — so it can only learn corpus priors and converges to
> a slightly-tuned bge-reranker; D3's mechanism story then evaporates. The teacher's joint-context signal is
> only learnable by a **listwise student with cross-passage attention** (a small transformer over passage
> encodings). D3 must be re-specified as listwise before any build.

**The three Claude re-ranks + the literature — D6 (reader training) = rank-1, D3 demoted hard**, for three
web-sourced reasons Fable did not have (see §4 for citations):
- **D3's cheap pre-check is confounded** (red-team BLOCKER, corroborated by ReSCORE): the hop-2 answer passage
  contains the answer *string* by construction, so teacher-forcing the answer and measuring attention to that
  passage measures *lexical answer-presence*, not bridge-following — it will pass "recall ≥ 0.7" for the wrong
  reason, and that signal is unavailable to a deployable query-only student.
- **Single-pass answer-attention almost certainly shares D1's failure:** FiD-KD's own ablation found *more*
  answer-conditioning doesn't help; single-pass attention rerankers get only MuSiQue R@5 ≈ 56 (ICR) / EM 14
  (INTRA); every method that *does* recover the 2nd-hop passage does so by **iteration + bridge-conditioning + a
  relevance filter** (ReSCORE, BridgeRAG, MDR).
- **The comparator is crowded and already beaten:** D3's real bar is HippoRAG-2 (MuSiQue R@5 74.7 / QA F1 48.6),
  and a *training-free* method (BridgeRAG, R@5 0.815 on MuSiQue) already clears it — then a good D3 still feeds
  the 0.26-EM reader.

**A NEW direction the re-ranks surfaced — D7 (training-free minimal-sufficient-context / precision reading):**
rank passages with the $0 reranker, then a *reader-confidence gate* that reads the **fewest** passages, aimed at
the 0.63 clean-passage ceiling instead of recall. Genuinely novel (all RAG chases recall; none optimizes
reader-utility/precision), the cheapest possible method (zero training), but its ceiling is capped by the real
selector's ans_hop (rerank 0.49 → ~0.30-0.35 EM) and it may reverse at 7B+.

### Engineer's reconciliation (honest)
The web-sourced, primary-cited literature is a strong case that **Fable's D3 is a harder, more crowded bet than
Fable credited, and its cheap pre-check is confounded.** But D3 is not dead — the *de-confounded* pre-check
(answer-masked + a question-attention baseline) is exactly the cheap test that adjudicates Fable-vs-panel, and
it is nearly free to fold into G0. **My prior on which build G0 greenlights: D6 > D7 > D3 — but with a
meaningful probability (~25-40%, Fable and the panels agree) that G0 sends BASED to a boundary/negative paper**
(if a free thinking reader closes the gap and IRCoT is not beatable at one prefill). *The gate is the decision;
I do not recommend committing to D3 or D6 before it.*

---

## §4 — The literature (provenance; `[OURS]` = validated from our JSONs, `[EXT]` = web-sourced, primary-cited, NOT independently re-verified)

**Iterative/agentic RAG — the missing binding baseline (strict-EM comparables on MuSiQue):**
- IRCoT: MuSiQue **F1 30.8-36.5** (F1, *not* EM — do not compare to our EM), 2Wiki F1 66-68; cost ~8 retrieval
  calls + ~8 growing-context LLM forward passes/question. `[EXT: Trivedi et al. ACL 2023, arXiv:2212.10509]`
- Search-R1 (RL search-agent, strict EM): Qwen2.5-**7B** MuSiQue **0.142-0.168**, 2Wiki 0.322-0.326;
  Qwen2.5-**3B** MuSiQue 0.105 — *same base family as our D1.* Still uses an external retriever + per-hop
  re-prefill. `[EXT: Jin et al., arXiv:2503.09516]`
- self-ask: MuSiQue EM 13.8-15.2, 2Wiki EM 30.0-40.1. `[EXT: Press et al., arXiv:2210.03350]`
- **No established method is both retriever-free AND re-prefill-free on multi-hop** — the empty niche D1 tried
  and failed to fill. On MuSiQue *every* agentic method is modest (~0.14-0.20 strict EM) even at ~8× cost.

**Strong-reader gap (does the opening survive a working base?):**
- Llama-3.1-8B MuSiQue: **40.45% gold-only → 23.28% in an 18-doc context (~17-pt gap)**, persists to
  Qwen2.5-14B/32B; a "recognition bottleneck" (can't *locate* evidence; reasoning recovers when attention is
  steered to gold). **So the +0.45 headroom is not purely a 3B artifact.** `[EXT: arXiv:2601.12499]`
- **THE THREAT:** Qwen3-8B in **thinking mode matches/exceeds its own gold-only accuracy under 16 distractors**
  (~6× output tokens); non-thinking 14B/32B still show the gap. → *a thinking reader closes the recognition gap
  for free* → BASED must beat a thinking-model full-context baseline, not vanilla full. `[EXT: arXiv:2601.12499]`
- **Selection/compression gains reverse with reader strength** (9/10 settings, p<0.05; a fixed compressor hid
  80% of a reader upgrade, flipped 31% of rankings). → a 3B selection win may shrink/flip at 7B+.
  `[EXT: arXiv:2606.21807]`
- MuSiQue has a real reader-synthesis ceiling: even perfect gold-only reading caps ~40% EM at 8B (human-vs-model
  gap ~3× HotpotQA's). `[EXT: MuSiQue TACL 2022]`

**D6 anchor (IN²/FILM):** FILM-7B = Mistral-7B-Instruct-v0.2 + IN² SFT; MuSiQue **20.8→39.0 F1**, 2Wiki
24.3→47.0, HotpotQA 42.4→62.1; lost-in-the-middle gap 56.2→13.9. Full recipe **~300 GPU-days on 128 A100** → NOT
reproducible locally, but the **checkpoint is released (HF `In2Training/FILM-7B`) and free to evaluate.** Metric
caveat: 39.0 is LongBench F1, *not* our strict-EM MuSiQue-2hop@16K. `[EXT: An et al. NeurIPS 2024, arXiv:2404.16811]`

**D3 comparators:** HippoRAG-2 (single-pass PPR over an OpenIE KG) MuSiQue R@5 74.7 / F1 48.6, 2Wiki R@5 90.4 /
F1 71.0; GraphRAG (38.5) & RAPTOR (28.9) *lose to vanilla dense* (45.7) → dismissable. MDR (Xiong 2021) =
canonical learned *iterative* 2-hop retriever conditioning hop-2's query on hop-1's passage (D1's mechanism,
done right, works: HotpotQA R@2 65.9). Answer-attention teachers: FiD-KD/ReAtt beat DPR **single-hop only** (NQ
EM 54); on multi-hop the winners iterate (ReSCORE R@8 51.6→65.2; BridgeRAG training-free R@5 0.815). Recall→EM
gap reinforces the reader wall (ReSCORE R@8 65.2 → EM 23.4). `[EXT: arXiv:2502.14802, 2009.12756, 2012.04584,
2410.02642, 2505.21250, 2604.03384]`

---

## §5 — The recommendation: G0, the pre-build reader-ceiling gate (zero-train)

**Run ONE zero-train gate that prices the entire portfolio + the two un-run lethal baselines, before building
anything.** It simultaneously: (a) re-establishes the ceiling at a working base (is the opening real, or a 3B
artifact?); (b) runs the **thinking-model free-lunch** baseline (the deadliest "just use X"); (c) runs
**IRCoT/Search-R1** (the binding hard-rule comparator, never measured here); (d) de-risks **D6** via the free
FILM-7B checkpoint; (e) de-confounds and measures **D3's** answer-attention pre-check; (f) diagnoses **D7**
precision and the **decoder-native escape hatch** — each with a pre-registered numeric threshold, reported
separately (no halo).

**Readers.** `R_base` = Qwen2.5-7B-Instruct (cached); `R_think` = Qwen3-8B-Think, thinking mode (cached);
`R_film` = FILM-7B + its backbone Mistral-7B-Instruct-v0.2 (both ~15 GB, to fetch). *(Escalation base
Qwen2.5-14B-Instruct only if the working-base floor fails.)*

**Arms** (per reader, MuSiQue-2hop @16K, **n≥200**, strict EM, budgets **256 and 512** — the 512 arm
de-truncates the 42/142 excluded golds — seed 42, 95% paired bootstrap): `noctx · full-16K · oracle_answer_only
· oracle_multi · bm25 · dense · rerank · rerank-top1 (precision/D7 diagnostic) · IRCoT/Search-R1 (strict EM +
F1) · sp_qattn (decoder-native escape hatch)`.

**Separate attention probe** (de-confounded, `R_base` at 7B, **eager** attention — SDPA returns no weights, the
HASTE-O13 bug — with retrieval heads **re-derived at 7B**, budgeted as a separate pass): answer-attention
ans_hop with an **answer-MASKED control** (strip the answer string from the hop-2 passage — does attention still
localize via the bridge?) **and a question-attention baseline** (so answer-conditioning is a measured *delta*,
not a level). Reframed bar: bridge-reachable localization *without answer leakage*.

**Confirmatory family:** 2WikiMultihopQA (the harder must-beat bar) for any eventual method claim — run in G0
if scope allows, else as the immediate follow-up before a headline.

---

## §6 — The pre-registered MECE verdict tree (freeze BEFORE the run; HASTE `e0_a8_verdict.py` lesson)

Ordered, mutually exclusive. Report the ceiling probe and the attention probe **separately** to prevent a halo.

1. **WORKING_BASE** — `R_base` full-16K EM ≥ 0.35. *Fail →* BASE_STILL_COLLAPSED → escalate to Qwen2.5-14B
   **once**; if still <0.35, count **no wins** here (family may be reader-capacity-bound). *(Guards param-collapse;
   pre-commit to ≤2 bases, then a family-pivot decision — no infinite "one more scale.")*
2. **CONTAMINATION** — `R_base` noctx EM ≤ 0.20 (was 0.06 @3B). *Fail →* leakage suspected → freeze + investigate
   before any verdict.
3. **OPENING_SURVIVES** — `oracle_answer_only − max(R_base full, rerank EM, IRCoT EM) ≥ +0.15`, CI-lo > +0.05.
   *Fail →* OPENING_CLOSED_AT_WORKING_BASE → MuSiQue-2hop is not BASED's family → move to a **new family** (not a
   new method), or a boundary paper.
4. **FREE_LUNCH (the thinking-reader threat)** — is `R_think` full-16K EM ≥ `oracle_answer_only − 0.05`?
   *Yes (gap closed) →* the reader-headroom thesis is a reasoning-free-lunch artifact → **D6/D7 dead**; only a
   direction that beats `R_think` itself survives (likely none on this family) → **BOUNDARY PAPER.**
   *No (gap persists even for a thinking reader) →* headroom is real → proceed.
5. **D6_VIABLE (FILM de-risk)** — `R_film full − R_film-backbone full ≥ +0.05` (IN² transfers to strict-EM
   multi-hop) AND `R_film full > rerank EM` AND `> IRCoT EM` AND `≥ R_think full`. *Pass →* **fund the D6 scaled
   IN² probe** (full recipe is 300 GPU-days → the build is a *scaled* probe; pre-register its own bar). *Fail →*
   IN²-style data can't fix this reader → D6 demoted.
6. **D3_TEACHER (de-confounded)** — `answer-attention(answer-MASKED) ans_hop − question-attention ans_hop ≥
   +0.10` AND `masked-answer-attention ans_hop ≥ 0.70` AND `≥ rerank ans_hop + 0.10`. *Pass →* the answer signal
   genuinely adds bridge-localization beyond the query (contra the literature) → **fund D3 (iterative,
   answer-supervised; must then beat HippoRAG-2/ReSCORE).** *Fail →* single-pass answer-attention shares D1's
   failure (as the literature predicts) → **D3 dead.**
7. **D7_PRECISION (companion)** — `rerank-top1 EM − rerank-at-budget EM ≥ +0.05` (precision beats recall for the
   reader). *Pass →* over-selection distraction is real and exploitable → **D7 is live.** *Fail →* precision
   doesn't help → D7 weak.
8. **DECODER_NATIVE_ESCAPE** — `sp_qattn ans_hop ≥ rerank ans_hop (0.49)`. *Pass (unexpected) →* re-open
   decoder-native selection. *Fail (expected) →* it stays permanently closed.

**Action map:** 3-fail → new family/boundary · 4-free-lunch → boundary · (4-persists ∧ 5-pass) → **build D6** ·
(4-persists ∧ 5-fail ∧ 6-pass) → **build D3-iterative** · (4-persists ∧ 5-fail ∧ 6-fail ∧ 7-pass) → **build D7**
· all build-gates fail → **boundary/negative paper.**

---

## §7 — Cost, feasibility, and the scope choice for the human

- GPU is **free** (HASTE-v3 idle, flock unheld); the gate is **zero-train**, ~1-2 GPU-days of inference + a
  separate eager-attention pass.
- **It is NOT zero-build.** Net-new code: the IRCoT/Search-R1 arm (iterative retrieve→generate with re-prefill),
  the Qwen3-8B thinking-mode arm (enable thinking, parse `</think>`), the FILM-7B + Mistral loaders, the
  de-confounded attention probe (answer-masking + question-attention baseline + eager + re-derived 7B heads),
  rerank-top1, and the MECE verdict script. CPU-first + smoke, per discipline.

**Two scopes (your call):**
- **FULL G0** — all three reader classes + the D3 attention probe + IRCoT + n≥200 + budgets 256/512 + a 2Wiki
  confirm. Most decisive (adjudicates every direction at once); ~a week of careful build + FILM/Mistral download
  (~30 GB) + 1-2 GPU-days.
- **LEAN G0 (MVP)** — `R_base` (Qwen2.5-7B) + `R_think` (Qwen3-8B-Think) — *both already cached, zero download*
  — with oracle_answer_only/oracle_multi/full/rerank/rerank-top1 + a minimal IRCoT-2step, MuSiQue only, n=200.
  Answers the **two portfolio-deciding questions** (does the opening survive a working base? does a thinking
  reader close it for free?) + the D6/D7 preconditions; defers FILM, the D3 attention probe, and 2Wiki to a
  follow-up gated by the result. ~2-3 days build + ~1 GPU-day.

Recommendation: **LEAN G0 first** (it can kill the program cheaply before we invest in the FULL build), then
escalate to FULL only if the opening survives the thinking reader.

---

## §8 — Honest caveats

- **The collapse-trap has mutated, not vanished** (red-team, MEDIUM-HIGH). It is no longer parameter-count
  collapse but **reader-class collapse**: "headroom survives at Qwen2.5-7B" does *not* rule out "a reasoning
  reader closes it for free." The only true escape is putting `R_think` **in** the gate — which G0 does. Second
  face: a FILM/D6 "win" is itself collapse-exposed — FILM's +18 F1 is anchored to a weak Mistral backbone, so
  *FILM-beats-its-backbone is NOT the hard-rule win* (it must beat rerank + IRCoT + the thinking reader). Third:
  MuSiQue-only is a dataset-collapse cousin (it is the one place oracle ≫ retrieval) → pin 2Wiki for any claim.
- **The `[EXT]` numbers are web-sourced with primary citations but NOT independently re-verified by me.** They
  are gate-*design* inputs, not build-gating numbers; each must be re-validated against source before it enters
  the spine or gates a build. The single most decision-critical `[EXT]` claim — the thinking-reader free-lunch —
  is precisely what G0 measures directly, so we do not rely on it, we test it.
- **The meta-risk (partially exposed): "gates forever, never build."** The defense is arithmetic — D1 was a
  build-then-gate that cost a full mechanism to learn what a baseline arm shows; G0 is one zero-train run that
  adjudicates the whole portfolio *including the IRCoT baseline the hard rule names and nobody has measured*. If
  G0's opening + a build-gate both pass, the very next step is a build, with its bar already priced.
- **What I'm least confident about:** whether *any* direction survives a strong thinking reader on this family.
  If G0 says no, the honest output is a boundary/negative paper — and G0 is the cheapest way to learn that.

---

## Provenance
- `[OURS]`: `paper_results_d1_stageA_musique_3b.json`, `paper_results_d1_stageB_musique_3b.json` (n=100 MuSiQue-2hop
  @16K @Qwen2.5-3B, seed 42); loaders/definitions in `scripts/r3_recall_prepilot.py`, `scripts/r3_reader_pilot.py`,
  `scripts/d1_bridge_selector.py`. All Stage-A/B numbers re-derived and confirmed this session.
- Reviews: Fable result-review + re-rank; three independent Claude re-ranks (retrieval-skeptic / reader-side /
  reviewer-novelty priors); adversarial red-team (2 BLOCKERs, 5 MAJORs). Captured in
  `research/reviews/d1dead_repick_review_2026-07-05.md`.
- `[EXT]`: web-sourced this session, primary arXiv citations in §4.
