# BASED kickoff — ranked winning-method directions
*Fable (claude-fable-5), research-ideation lead, 2026-07-05. Staged ideation; the engineer validates every load-bearing empirical claim against source before any build.*

## Provenance convention (for the validation pass)
- **`[OURS-F##]` / `[OURS-R3]`** = measured in HASTE-v2 (`HASTE-v2/research/FINDINGS.md`), verifiable in our own artifacts. Load-bearing for gates.
- **`[EXT — validate]`** = from the literature digest / web; NOT in our spine; the engineer must source before it is load-bearing.
- Every direction is tagged with its **paradigm family**. Portfolio spans **five** families; **four** directions are outside frozen-decoder+selection (§4b satisfied).

## The binding map (internalized, not re-litigated)
- **THE WALL `[OURS-F41/O13]`:** single-hop factoid QA — retrieval selects the gold passage ~100% (bm25 gold-selected 1.000/0.965/0.910 across cells, even under paraphrase), so the gold-span oracle − max(bm25,dense) = −0.005…+0.005, CI upper ≤ +0.035 ≪ +0.15. **No selector wins there.** Any direction whose win is "select better on factoid QA" is dead on arrival.
- **THE OPENING `[OURS-R3]`:** on MuSiQue-2hop, single-pass retrieval misses the **2nd-hop answer paragraph** — answer-hop recall **0.19 / 0.29 / 0.53** (bm25/dense/rerank). The answer paragraph *exists and is readable* but is **not query-matchable** (reached via a bridge entity). This is the one measured place where oracle ≫ retrieval. **HotpotQA-bridge is NOT a valid opening** `[OURS-R3]`: a $0 cross-encoder reranker reaches both hops **87.5% ≥ 0.85** → the reranker saturates it, same as the WALL. **2Wiki/MuSiQue are the live families; HotpotQA is not.**
- **THE POSITIVE ASSET `[OURS-F41/F22]`:** the frozen decoder's own **retrieval heads** (17 p95 heads) give a training-free question→context attention selector that recalls the gold passage **100% with the correct query vs 37–40% with a wrong query** (wrong-query control kills +0.45/+0.47). The decoder *knows* what's relevant. This is passage-level and query-aware — **distinct** from the token-level KV-salience arms (`attn_h2o`/`attn_snapkv` = **0.253** at 1.5B `[OURS-F5/F21]`) and from the closed pooled-MLP head (+0.014 `[OURS-F35]`).
- **CLOSED — not re-proposed** `[OURS-F28–F35]`: query-blind salience (future-attention, surprise, TIE, generic-Δ, block selection — all floor at the ~0.267 label-free level and never rank the needle into budget), pooled-query MLP over the residual stream, high-ratio soft compression (parity only <~50×), the gist lane. Every direction below differs mechanistically from these.
- **COLLAPSE-TRAP guardrail `[OURS-F23/F40]`:** HASTE's wins lived where the 1.5B base had already collapsed (NIAH@32K; MuSiQue full@16K = **0.175**). BASED must win on a **working base**. Every ceiling gate below includes an explicit **oracle − full ≥ +0.15 at 3B/7B** clause so we cannot mistake "base can't read" for a method win.

---

## Ranked portfolio

Ranking score = `P(beats BM25 on a real family) × P(beats dense+reranker+iterative-RAG+full) × cheapness-to-de-risk × methods-paper-strength`.

---

### D1 — Decoder-native iterative bridge-following selection *(paradigm: frozen-decoder + selection)* — **RANK 1**

**(1) Mechanism.** Two (→k) attention passes over the loaded long context, no external retriever. **Pass 1:** render the question, forward the context, read the retrieval-head attention `[OURS-F22/F41 mechanics]` from the question tokens → surface the hop-1 passage AND extract the highest-attended entity/span inside it as the **bridge**. **Pass 2:** re-issue the query as `(question ⊕ bridge)` and read attention again → this now points at the hop-2 **answer** passage that the original query never matched. Assemble all hops into the fixed budget; the base reads the assembled evidence and answers. The bridge comes from the model's *own* attention over its *own* loaded KV — not from an external index. (Alt hop-signal to A/B in the build: a generated draft-as-query, RepoCoder-style `[EXT — validate: recall 86→90 training-free]`.)

**(2) Win story.** Beats single-pass **BM25 / dense / cross-encoder reranker** on MuSiQue-2hop / 2WikiMultihopQA because the 2nd-hop answer paragraph is reached by a bridge, not by query-matching — the exact structural gap we measured (`answer-hop recall 0.19/0.29/0.53` `[OURS-R3]`). The mechanism the baselines lack: **relevance that only becomes computable after the first read reveals the bridge entity.** Against **iterative/agentic RAG (IRCoT/self-ask)** — the comparator that matters here — the win is *decoder-native*: the hop is a second attention pass over the already-loaded KV cache, with **no external vector DB, no retriever training, and no per-hop re-prefill of freshly retrieved documents.**

**(3) Ceiling gate.** The right oracle is **`oracle_answer_only`** (the hidden 2nd-hop answer paragraph), not `oracle_multi`. At 1.5B `[OURS-R3]`: `oracle_answer_only = 0.60 ≫ single-pass retrieval 0.175 = +0.425` headroom — **clears the +0.15 bar by a wide margin.** Crucial nuance the R3 data forces us to confront: at 1.5B `hop_necessity = oracle_multi − oracle_answer_only = −0.125 < 0` (the answer paragraph alone out-reads all golds) → **at 1.5B the family is reader-capacity-invalid** (multi-hop *reasoning* floored; `full@16K = 0.175`). This *reframes the win favourably*: we do NOT need the base to chain hops in-context — we need it to (i) find the query-invisible answer paragraph via the bridge and (ii) read a single passage, which even 1.5B does at 0.60. **The gate is therefore PLAUSIBLE-PASS but must be re-established at a working base** (that is exactly the de-risk in §D). Firm gate to clear before any build: `oracle_answer_only ≥ 0.5` AND `oracle_answer_only − full ≥ +0.15` at 3B/7B.

**(4) Beats dense + reranker + iterative-RAG + full?** Dense/reranker/BM25: yes on the recall crux (that is what R3 measured them failing). **Full:** yes **iff** `oracle_answer_only − full ≥ +0.15` survives at 3B/7B (the working-base clause; if 7B full already reads MuSiQue as well as the answer-paragraph oracle, D1 is demoted). **Iterative RAG:** this is the sharp bar and it is **NOT in our harness** — flag for external sourcing. Beating single-pass alone is explicitly **not** the paper. The defensible claim is **match-or-beat IRCoT accuracy with a single frozen model** (no external retriever, no re-prefill per hop); we must measure IRCoT EM and forward-pass count directly in the build.

**(5) Cheapest decisive experiment + pre-registered bar.** Zero-train; reuse `r3_reader_pilot.py` + `eval_o13_arms.py` (qattn selector, oracle arms) + `r3_recall_prepilot.py` (MuSiQue loader) at `HASTE_BASE_MODEL=Qwen/Qwen2.5-3B`, MuSiQue-2hop @16K, n≥100. See §D for the full protocol and bar.

**(6) Honest failure mode.** Any one kills it: (a) at 3B/7B `oracle_answer_only − full < +0.15` → the working base already reads it (collapse-trap avoided by demoting, not shipping); (b) the pass-2 re-query with the bridge does not lift hop-2 answer-passage recall above single-pass dense/rerank (the second-hop attention step is the *untested* part — F41's 100% recall was measured on single-hop gold, not on a re-queried bridge hop); (c) IRCoT matches accuracy and D1's forward-pass/latency is not materially lower → "just use IRCoT."

**(7) Why use this.** *One frozen model answers multi-hop questions over a long loaded context by following bridge entities through its own attention — no vector DB, no retriever training, no per-hop re-prefill — beating single-pass retrieval exactly where the answer paragraph isn't query-matchable.*

**(8) Compute + scale.** De-risk: a few GPU-hours on 3B@96GB (inference-only, two forwards/trial). Build: still largely training-free (F41 selector is training-free; an optional tiny hop-controller is cheap); IRCoT comparator adds inference cost only. 7B via HPC solely to confirm the reader-capacity/working-base clause if 3B is borderline. **Cost honesty:** two full-context forwards ≈ 2× a single full read — D1 is **not** an efficiency play at lengths full fits; its win is accuracy + single-model deployability, with an efficiency edge over IRCoT only at extreme length / large corpora.

---

### D3 — Answer-attention-distilled, multi-hop-native retriever *(paradigm: learned retriever / late-interaction — orthogonal)* — **RANK 2**

**(1) Mechanism.** Train a retriever (bi-encoder or ColBERT-style late-interaction) whose **target is the full decoder's answer-attention** — which passages the reader attends to when it produces the correct answer (FiD-KD / Atlas-style distillation `[EXT — validate]`) — so the retriever learns to fetch bridge/answer passages that lexical and semantic single-passage matching miss. The retriever *is* the contribution (not a baseline); D1's attention signal, amortized into a reusable index.

**(2) Win story.** A single-pass retriever that natively fetches the query-invisible 2nd-hop passage → beats BM25/dense/reranker on MuSiQue/2Wiki without an iterative loop. What is genuinely new vs the mature dense-retrieval literature: the **answer-attention-distilled, multi-hop-native target** (not a lexical/semantic-similarity target).

**(3) Ceiling gate.** Same oracle as D1 (`oracle_answer_only 0.60 ≫ retrieval 0.175` `[OURS-R3]`, +0.425) — **passes.** The gate here is not the oracle but the **novelty/comparator ceiling**: it competes head-on with HippoRAG-2 / GraphRAG multi-hop retrievers `[EXT — validate]`; the achievable ceiling is "beat a strong graph-RAG retriever's answer-hop recall," which we have not measured.

**(4) Beats dense + reranker + iterative-RAG + full?** Dense/reranker: that is the target. Iterative RAG: a single-pass multi-hop-native retriever that *matches* IRCoT is a cheapness win. Full: as D1. Risk: HippoRAG-2/GraphRAG already do graph-based multi-hop retrieval well — must beat *them*, not just vanilla dense.

**(5) Cheapest decisive experiment + bar.** Zero-train pre-check first (reuse D1's Stage-A recall harness): does the **full decoder's answer-attention** identify the hop-2 answer passage at recall ≥ 0.7 (≫ single-pass 0.19–0.53)? If the teacher signal itself doesn't localize the hidden passage, distillation cannot. **Bar for the pre-check:** decoder answer-attention answer-hop recall − max(bm25,dense,rerank) ≥ +0.20, CI>0. Only then train the student; student bar: student answer-hop recall ≥ 0.80 · teacher, and student − HippoRAG-2 ≥ 0 on MuSiQue.

**(6) Failure mode.** The answer-attention teacher doesn't localize the hidden passage (then D1's pass-2 also fails — shared crux); or the student doesn't beat HippoRAG-2; or the distilled retriever doesn't transfer off the training distribution.

**(7) Why use this.** *A drop-in retriever that fetches the bridge/answer passage single-pass — matching iterative RAG's multi-hop recall at one retrieval call — because it was distilled from what the reader actually needs, not from surface similarity.*

**(8) Compute + scale.** Distillation training is modest (retriever ≪ 3B); teacher answer-attention extraction on 3B@96GB. Feasible entirely on the current system; no HPC needed.

---

### D6 — Information-intensive long-context training to defeat lost-in-the-middle *(paradigm: training-regime / data-centric — orthogonal)* — **RANK 3**

**(1) Mechanism.** Fine-tune the 3B base on synthetic **information-intensive** data (answers require fine info at every depth + cross-segment aggregation), IN²/FILM-style `[EXT — validate: lost-in-the-middle 56.2→13.9; MuSiQue 20.8→39.0]`. No architecture change; the *reader* is retrained to use its whole window.

**(2) Win story.** The retrained full-context reader beats retrieval on multi-hop/dispersed families where its lost-in-the-middle was the bottleneck (MuSiQue 20.8→39.0 is a real, large gain `[EXT]`), and beats the untrained full-context. A cheap-to-deploy win: no inference-time machinery.

**(3) Ceiling gate.** This improves *full-context itself*, so the comparator is "IN²-trained full" vs baselines. It clears the bar iff the retrained reader's MuSiQue EM exceeds top-k retrieval AND IRCoT. The gate risk: it doesn't beat full — it *is* full; a reviewer may call it "just better long-context training." Legit as a data-recipe methods contribution, but the win is over *retrieval*, not over *full*.

**(4) Beats dense+reranker+iterative-RAG+full?** vs retrieval: plausibly (39.0 > single-pass) `[EXT]`. vs IRCoT: borderline (39.0 ≈ typical IRCoT MuSiQue) — must measure. vs full: it is the improved full.

**(5) Cheapest decisive experiment + bar.** Do NOT run the full recipe. Scaled probe: fine-tune 3B on a **small** IN²-style synthetic set (a few GPU-days, not 300) and measure MuSiQue/2Wiki EM vs untrained-full. **Bar:** trained-full − untrained-full ≥ +0.10 AND trained-full − max(retrieval baselines) ≥ +0.10, CI>0. If the scaled-down recipe shows no signal, the full recipe is not worth ~300 GPU-days.

**(6) Failure mode.** The gain needs the full ~300-GPU-day budget to appear `[EXT — validate cost]` (infeasible on one 96GB GPU) → the scaled probe floors; or IRCoT still wins.

**(7) Why use this.** *A retrained long-context reader that reads all of a 32K–128K context and beats top-k retrieval on multi-hop QA with zero inference-time machinery — you just prompt the model.*

**(8) Compute + scale.** Full recipe ≈ 300 GPU-days `[EXT — validate]` → HPC-only and likely out of budget. Scaled probe feasible on 3B@96GB. **Priced honestly as compute-heavy; ranked below D1/D3 for that reason.**

---

### D2 — Coverage/aggregation-optimized selection *(paradigm: frozen-decoder + selection, distinct target)* — **RANK 4**

**(1) Mechanism.** For "list all X" / counting / set queries, replace top-k similarity with **recall/coverage-maximizing** selection (submodular / diversity-aware / entity-coverage) over the decoder's query-aware passage scores, then read the covered set.

**(2) Win story.** Top-k retrieval systematically under-recalls dispersed evidence; coverage selection fetches the whole answer set. RULER CWE-hard is **<1% for all models** `[EXT — validate]` → the aggregation family is genuinely unsolved (nobody, including full-context, wins) — a clean opening *if the reader can use coverage*.

**(3) Ceiling gate — the risk that demotes it.** Oracle (all evidence passages) ≫ retrieval top-k on *recall* — very likely passes. **But** RULER CWE-hard <1% for *all* methods including full means the **reader**, not selection, is the wall there → on that benchmark the oracle does not read out → **gate FAILS.** The direction only survives on an aggregation family where full-context, given the covered evidence, actually produces the answer (some LongBench count/set tasks; a "how many / list all" set where oracle-read ≥ 0.5). We have not identified that family with a passing oracle → **provisional, gate-at-risk.**

**(4) Beats dense+reranker+iterative-RAG+full?** Iterative RAG also under-recalls aggregation (it reformulates but still top-k) → coverage selection could genuinely beat it. Contingent on the reader-aggregation gate.

**(5) Cheapest decisive experiment + bar.** Zero-train oracle gate FIRST on a candidate aggregation set: does full-context reading the *complete* evidence set score ≥ 0.5? **Bar:** oracle-read ≥ 0.5 AND oracle-read − full ≥ +0.15. If the reader floors given full coverage (the CWE-hard pattern), kill it.

**(6) Failure mode.** Reader can't aggregate even with full coverage (RULER CWE <1% everywhere) — selection is not the bottleneck → dead.

**(7) Why use this.** *"List-all" / counting queries over long context, where top-k retrieval structurally drops dispersed evidence and coverage-optimized selection recovers the full answer set.*

**(8) Compute.** Zero-train de-risk on 3B@96GB. Cheap to test, but the gate is the risk.

---

### D4 — Test-time neural memory (ARMT / Titans-style) *(paradigm: recurrent + test-time memory — orthogonal)* — **RANK 5**

**(1) Mechanism.** A query-conditioned associative neural memory that **adapts to the specific context at inference** (Titans/TTT/ARMT `[EXT — validate]`; borrow the *memory*, not the closed surprise-score `[OURS-F32]`), then answers — global integration no top-k captures.

**(2) Win story.** `[EXT — validate]` ARMT solves BABILong 2-hop at **84.4% @10M tokens vs GPT-4+RAG 16%**; Titans reportedly beats Llama-3.1-8B+RAG. Real, large wins on extreme-length global reasoning where retrieval can't integrate and full OOMs.

**(3) Ceiling gate — feasibility fails for us.** The *achievable ceiling* is high, but the **feasibility check is the problem**: ARMT/Titans are **train-from-scratch, ≤760M params, extreme-length** `[EXT — validate]`. Training a Titans-scale memory from scratch at 3B/7B is not a months-scale single-96GB-GPU project, and a ≤760M base is a **weak reader** → collapse-trap risk (the win must be *extreme-length*, which is legitimate, but the base reads poorly at normal lengths). BABILong is also synthetic (bAbI-in-filler) — a reviewer discounts it vs real multi-hop.

**(4) Beats dense+reranker+iterative-RAG+full?** At extreme length: beats full (OOM) and RAG (84.4 vs 16) `[EXT]`. But the base scale/quality and benchmark realism are the liabilities.

**(5) Cheapest decisive experiment + bar.** Zero-build: take an **existing pretrained** memory-augmented checkpoint (ARMT/Titans release, if available `[EXT — validate availability]`) and reproduce one BABILong 2-hop cell vs our BM25/full baselines at a length full can't fit. **Bar:** reproduce ≥ +0.30 over full/RAG at ≥128K on a *non-synthetic* multi-hop set. If only synthetic wins reproduce, do not commit a from-scratch program.

**(6) Failure mode.** No usable pretrained checkpoint → a from-scratch architecture program (out of scope); or wins are synthetic-only; or the small-base reader floors on real tasks.

**(7) Why use this.** *Extreme-length (128K–10M) global reasoning where full-context OOMs and retrieval can't integrate the evidence.*

**(8) Compute.** From-scratch training is HPC-heavy and likely infeasible in budget; only an *inference reproduction* of a released checkpoint is cheap. **Ranked low on resource fit, not on scientific interest.**

---

### D5 — Hybrid SSM+attention long-stream reader *(paradigm: state-space / linear-attention architecture — orthogonal)* — **RANK 6**

**(1) Mechanism.** Jamba/Samba-style hybrid — SSM layers read the whole stream in sub-quadratic cost, a few attention layers preserve exact recall — as a linear-memory long-context reader.

**(2) Win story (attempted).** Beat full-context at extreme length (linear memory) while keeping recall via the attention layers.

**(3) Ceiling gate — largely fails.** **Pure SSM has a proven Ω(N)-bits recall lower bound (the BASED paper `[EXT — validate]`) → pure recurrent readers are DEAD for exact retention** (associative-recall failure). Hybrids mitigate but reintroduce attention cost, and on recall-heavy multi-hop they trail strong transformers. Feasibility: no strong 3B hybrid we can adopt off-the-shelf; training one is a from-scratch program.

**(4) Beats dense+reranker+iterative-RAG+full?** Not on recall-heavy multi-hop (the recall ceiling). Possibly on pure-synthesis at extreme length, but D4 dominates that niche.

**(5) Cheapest decisive experiment + bar.** Inference-only: run an existing hybrid checkpoint `[EXT — validate availability]` on MuSiQue @16K vs our transformer baselines. **Bar:** hybrid − transformer full ≥ 0 on multi-hop recall. Expected to fail per the lower bound.

**(6) Failure mode.** The recall lower bound bites → trails transformers on exactly the families BASED targets.

**(7) Why use this.** *(Weak)* extreme-length streaming where linear memory is mandatory and exact recall is not — a niche D4 covers better.

**(8) Compute.** Inference-only test cheap; a real build is a from-scratch architecture program. **Included to satisfy the portfolio and to explicitly close pure-SSM readers via the recall lower bound.**

---

## Considered and explicitly rejected (do not smuggle back in)
- **Attention-architecture changes for accuracy (NSA / native sparse / landmark / YOCO).** These are **efficiency** methods; the 2025–26 literature does not show an *accuracy* win over full attention on long-context QA `[EXT — validate]`. Fails the HARD RULE (no accuracy win) → not a BASED direction.
- **Pure SSM/Mamba/RWKV readers.** Dead by the Ω(N)-bits recall lower bound (folded into D5).
- **HotpotQA-bridge as the win family.** A $0 reranker saturates it `[OURS-R3]` → it is the WALL, not an opening. Use MuSiQue-2hop / 2Wiki only.
- **All HASTE-closed lanes** `[OURS-F28–F35]`: query-blind salience (future-attention / surprise / TIE / generic-Δ / block), pooled-query residual-MLP scorer, high-ratio soft compression, gist lane. Every direction above is mechanistically distinct.
- **Global-synthesis over-promising** `[EXT — validate]`: NoCha bounds any method (BM25 41.4%, full 55.8%) — selection cannot manufacture what the reader can't synthesize; do not claim a synthesis win without a passing oracle.

---

## TOP RECOMMENDATION — **D1: decoder-native iterative bridge-following selection**

It uniquely combines: a ceiling gate our own data already shows clearing by **+0.425** (`oracle_answer_only 0.60 ≫ retrieval 0.175`) on a **reviewer-real** family (MuSiQue-2hop), a **live positive mechanism we measured** (retrieval heads are query-dependent, 100% vs 37–40%), a **zero-train** de-risk on the **existing harness**, and a "why use this" that names a genuine practitioner need (single-model multi-hop over loaded context, no retriever infra). It out-ranks the orthogonal families because: D3 shares D1's exact crux but adds training and a crowded comparator (HippoRAG-2); D6 is compute-infeasible at our scale and improves *full* rather than beating it; D4/D5 fail the feasibility/recall-ceiling gate on our hardware. D1 is the only direction whose decisive question is answerable this week for a few GPU-hours.

### The single cheapest decisive de-risking experiment (zero-train)
Reuse `r3_reader_pilot.py` (oracle_multi / oracle_answer_only / full / rerank / noctx arms + gate logic), `eval_o13_arms.py` (`run_qattn` retrieval-head selector, wrong-query control, paired-bootstrap), and the MuSiQue-2hop loader in `r3_recall_prepilot.py`. Run at **`HASTE_BASE_MODEL=Qwen/Qwen2.5-3B`**, MuSiQue-2hop @16K, n≥100 (seed 42; escalate to 7B on HPC only if 3B is borderline).

- **Stage A — re-establish the family + ceiling gate (working-base check).** Measure `oracle_answer_only`, `oracle_multi`, `full`.
- **Stage B — the mechanism (zero-train, the untested pass-2).** Implement the two-pass selector: pass-1 qattn → hop-1 passage + top-attended bridge span; pass-2 qattn with `(question ⊕ bridge)` → answer passage. Measure **answer-hop recall** vs single-pass bm25/dense/rerank, and end-to-end EM of [two-pass select → read].
- **Wrong-bridge control:** repeat pass-2 with a wrong/random bridge entity (mirrors F41's wrong-query control) to prove the *bridge*, not generic re-scoring, drives any lift.

### Pre-registered success bar (decided before the run)
D1 is **GREEN-LIT** only if ALL hold on MuSiQue-2hop @16K @3B (n≥100, 95% paired-bootstrap CI):
1. **Ceiling/working-base gate:** `oracle_answer_only ≥ 0.5` AND `oracle_answer_only − full ≥ +0.15` (CI-lower > 0). *(If fails at 3B → one escalation to 7B; if still fails, the working base already reads it → D1 DEMOTED to D3.)*
2. **Selection win:** `two-pass qattn answer-hop recall − max(bm25, dense, rerank single-pass) ≥ +0.15` (CI-lower > 0).
3. **End-to-end win over retrieval:** `EM[two-pass → read] − max(EM[single-pass retrieval → read]) ≥ +0.10` (CI-lower > 0).
4. **Mechanism is the bridge:** `wrong-bridge answer-hop recall` drops by ≥ +0.15 vs the correct bridge (CI-lower > 0).

If 1–4 pass, the **build** proceeds to the paper-defining bar — **match-or-beat IRCoT/self-ask EM with a single frozen model (no external retriever, no per-hop re-prefill)** — with IRCoT/self-ask **externally sourced** (they are not in the harness) and forward-pass count / latency reported. Beating single-pass retrieval alone is explicitly declared **not** a win.

---

## Harshest-reviewer self-audit of D1 (§5)
1. **Oracle beats retrieval on the family?** Yes, with headroom: `oracle_answer_only 0.60 − retrieval 0.175 = +0.425` `[OURS-R3]`, ≫ +0.15. **The reframe is load-bearing and honest:** we win by *finding the query-invisible answer paragraph*, not by chaining hops in-context — which sidesteps the 1.5B multi-hop-reasoning floor (`hop_necessity −0.125`). The gate is nonetheless **UNCONFIRMED at a working base**; Stage A measures it and can kill the direction.
2. **Family is real?** MuSiQue-2hop / 2WikiMultihopQA — accepted, not constructed. HotpotQA is excluded as reranker-saturated `[OURS-R3]`.
3. **Beats the right baselines?** vs dense/reranker/BM25: the recall crux is measured `[OURS-R3]`. vs full: gated by clause 1. **vs IRCoT: NOT yet answerable (not in harness) — the honest weak point.** The de-risk proves only the recall crux; the paper requires the IRCoT comparison, and I flag that beating single-pass alone is a non-win.
4. **Working base, not collapsed?** Clause 1's `oracle_answer_only − full ≥ +0.15` at 3B/7B is exactly the collapse-trap guard; if 7B full already reads MuSiQue, D1 is demoted rather than shipped.
5. **Why would anyone use this?** *One frozen model, no vector DB, no retriever training, no per-hop re-prefill, beating single-pass retrieval on multi-hop QA over a loaded context* — a real practitioner choice, not a weak base or absent retrieval.
6. **The single result that falsifies it:** at 3B/7B, `oracle_answer_only − full < +0.15` (the working base reads the hidden passage unaided) → no headroom → D1 dead, move to D3. Stage A targets precisely this.

**Honest residual concern (not papered over):** the second attention pass (re-query with the bridge → surface hop-2) is the *one unmeasured link* — F41's 100% recall was on single-hop gold, not a re-queried bridge hop; and token-level attention arms floored at 1.5B `[OURS-F5/F21]` (reconciled: those were query-*blind* token-KV, whereas D1 uses the query-*aware* passage-level retrieval heads that F41 showed work — but pass-2 specifically is new). Stage B + the wrong-bridge control are designed to kill D1 cheaply if that link doesn't hold.

---

## Engineer validation addendum (Opus 4.8, 2026-07-05) — VERDICT: ADOPT
Validated every load-bearing `[OURS]` claim that gates the top pick (D1), reproduced EXACTLY from our own artifacts:
- **D1 ceiling gate:** `paper_results_r3_reader_pilot.json` → oracle_answer_only 0.600, rerank 0.175, full 0.175 → **oracle_answer_only − retrieval = +0.425**, oracle_answer_only − full = +0.425 (@1.5B); hop_necessity = 0.475 − 0.600 = **−0.125**. ✓ (Fable exact.)
- **The opening:** `paper_results_r3_recall_prepilot.json` → MuSiQue answer-hop recall **0.19/0.29/0.53** (bm25/dense/rerank); HotpotQA-bridge best all-golds **0.875 → KILL**. ✓ (Fable exact.)
- **The WALL + positive:** O13 verdict (oracle − max(bm25,dense) −0.005/+0.005/+0.000, CI ≤ +0.035; bm25 gold-selected 1.000/0.965/0.910; qattn 100% vs 37–40% wrong-query) — all confirmed in the O13 artifacts. ✓
- `[EXT — validate]` claims (RepoCoder 86→90; ARMT 84.4%@10M; IN²/FILM 56.2→13.9 + MuSiQue 20.8→39.0; HippoRAG-2; Titans; the Ω(N)-bits BASED recall lower bound; NoCha 41.4/55.8; NSA no-accuracy-win) are external and correctly flagged — NOT load-bearing for D1's gate; to be sourced only if/when their direction is built.

Two engineer notes for the D1 de-risk (do not change the ranking): (i) the de-risk is zero-**train** but not zero-**build** — Stage B needs net-new two-pass bridge-extraction logic (identify the top-attended span in the hop-1 passage → map to a bridge string → re-query), ~a day of code + a CPU test, on top of the harness reuse; (ii) the pass-2 bridge re-query is the single UNMEASURED link (F41's 100% recall was single-hop gold), so Stage B + the wrong-bridge control are the crux of the de-risk, not Stage A. Portfolio spans 5 paradigm families, 4 orthogonal to frozen-decoder+selection (§4b satisfied). ADOPT; the human's call on whether to run the D1 Stage-A/B de-risk at 3B next.
