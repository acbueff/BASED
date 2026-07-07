# DEEP RESEARCH BRIEF — Find a long-context method that beats the standard baselines and is A/A*-publishable

> **You are a senior ML research strategist.** Your single deliverable is to uncover a **novel, buildable
> long-context method** that **beats the standard long-context baseline panel on accuracy**, on a real public
> benchmark, on a working (non-collapsed) base model — a result strong and novel enough that an **A / A\***
> venue (NeurIPS / ICML / ICLR / ACL-EMNLP main) would accept it as a methods paper. This is not a survey and
> not a boundary/characterization paper. **A method must be found.** You have no access to the originating
> team's code or notes — everything you need is in this brief. Verify every cited paper from its primary source
> (some arXiv IDs below are recent and must be checked).

---

## 0. The bar (non-negotiable success criteria)

A candidate method **counts as a win only if** it plausibly BEATS, on **accuracy**, the *composed* panel that
strong prior work uses — run **together**, not one at a time:

1. **BM25** (sparse retrieval)
2. **Dense retrieval** (a strong modern embedding model)
3. **A cross-encoder reranker** (run at full strength, not crippled)
4. **IRCoT / iterative-agentic RAG** (iterative retrieve+reason with a generous step budget)
5. **Full-context** (feed everything to a long-context model)
6. **A *thinking / reasoning* reader on full-context + decomposition** (e.g. an o-series / R1-style / Qwen3-thinking model that reasons over the whole context) — this is **reported and must be beaten or principledly excluded**, not ignored.

**What does NOT count** (these are the traps that sank the prior program):
- "Beats vanilla full-context but loses to BM25 or a reranker."
- "Matches retrieval" / "ties the panel."
- "Wins only on a base model that has collapsed / is below its working regime."
- "Wins only where retrieval is structurally inapplicable" (e.g. a task with no query) — unless you *also* beat the strongest **adapted** panel (e.g. an exhaustive cross-encoder used as a classifier) and a **map-reduce** baseline.
- "A trust/rigor story with no accuracy gain."
- A method whose gain is really just **scale** (a bigger model), **supervised fine-tuning of a task classifier**, or **a parser** the LLM could be removed from.
- Re-deriving **published prior art** (see §5) — novelty vs the named methods is mandatory.

**The "why would anyone use this?" test:** you must be able to name a task family where the method is the
option a practitioner would actually reach for — never "because retrieval isn't available" or "because the
base is weak."

**Working scale:** the reference base is a **7–8B open model** (Qwen2.5-7B-Instruct, Qwen3-8B, Mistral-7B,
Llama-3.1-8B class). Winning by scaling to 70B+ or a frontier API is not a methods win. The method should
express a mechanism, not a model-size advantage.

**Methodology discipline (this is why the prior negatives are trustworthy and why a positive will be believed):**
pre-registered success bars frozen *before* each run; **oracle upper bounds** (what perfect selection /
perfect extraction would score); **paired** bootstrap / permutation / McNemar statistics (not CI-overlap);
**wrong-query / shuffled controls**; and the **cheapest decisive gate first** (a zero-train probe or a free
re-analysis of existing logs before any expensive build). Any proposed method must come with such a cheap
kill-probe.

---

## 1. Where this comes from (the program arc — so you don't re-tread it)

Two research programs preceded you, both rigorous, both ending short of a methods win:

- **HASTE** produced an honest **boundary/characterization** paper: its compression/selection method loses to
  full-context and to BM25 outside a narrow regime where the base model had already collapsed. A reviewer's
  one-line rejection — *"why would anyone use this?"* — is the reason the second program began.
- **BASED** was a hard pivot with one hard rule (the §0 bar). After a rigorous search it, too, failed to find a
  method that beats the composed panel at working scale. Its central empirical claim became **"The Panel Is the
  Ceiling"**: across *selection, compression, reader-training, and structured executable aggregation*, every
  published "beats full-context" result beats only **vanilla** full-context or **weak single-pass** RAG/IRCoT —
  **never** the composed panel — and the residual accuracy above the panel is **reasoning / composition** (a
  *reader* wall), which no retrieval-or-selection method touches.

**Your job is to break that ceiling** — by going **more orthogonal** than anything below: novel mathematical
frameworks, different architectures, and **other modalities** (vision-language, audio→text, native audio/Omni),
where the baselines, the walls, and the openings may be entirely different.

---

## 2. Everything already explored, and exactly why each failed (DO NOT re-propose these as-is)

These are **measured, pre-registered negative results** at a 7–8B working base. Treat them as closed unless you
have a *fundamentally* different mechanism.

### 2a. Selection / retrieval-side methods (query→pick passages→read)
- **Single-pass query-focused selection** on multi-hop QA (MuSiQue-2hop, 2WikiMultihopQA): the opening is real
  (oracle-with-perfect-selection − full-context ≈ **+0.155** accuracy) **but uncapturable** — a **recall wall**:
  the best realizable selector (cross-encoder reranker) reaches gold-2nd-hop-passage recall ≈ **0.455** vs the
  ~**0.65** needed; and a **free chain-of-thought prompt on full-context recovers 50–74% of the oracle gap**,
  and **realistic selection HURTS a thinking reader** (≈ −0.12). So selection has no headroom left once you
  allow a thinking reader + decomposition.
- **Decoder-native iterative "bridge-following" selection** (re-query the model's own retrieval-head attention
  with the extracted bridge entity): DEAD — re-querying with the *gold* bridge reaches the answer passage
  **0.16** vs a $0 reranker's **0.49**.
- **Answer-attention retriever** (rank passages by attention from a would-be answer): DEAD as a single-pass
  ranker (de-confounded, answer-masked: 0.405 < reranker 0.455), though it leaves a genuine **+0.145
  mechanistic** attention signal (see §3).
- **Reader-side precision** (read only the top-1 passage): DEAD — precision hurts multi-hop.
- **The training-free attention-head selector** (rank passages by "retrieval head" attention mass): this **is a
  real query-dependent signal (100% vs ~40% gold recall)** — but it is **published prior art** (see QRHead,
  §5), never faced the composed panel, and its margin over its own best baseline is only ~**+4.8**.

### 2b. Compression / KV / "gist" methods (shrink the context, then read)
- **Query-blind salience scoring, pooled-query MLP scorers, high-ratio soft (embedding) compression, and the
  "gist token" lane**: all **closed-negative** (sharp pre-registered failures). Learned gist heads correlate
  ~0.92 with generic future-attention targets → they encode *scope*, not *needle-relevant* content.
- **Soft-prompt / autoencoder context compression (ICAE-style)**: full fine-tuned ICAE reaches parity with the
  method only at 4K–8K and **collapses at 16K** (a length cliff); generic (non-needle-supervised) ICAE ≈ **0.00**
  on the needle task. Compression buys **efficiency, not accuracy** — the ceiling is full attention (a panel
  member).

### 2c. Reader-training (train the reader to use long context better)
- **FILM / IN² ("information-intensive" instruction tuning)**: FILM-7B beats its own backbone by +0.105, **but**
  a zero-cost per-item **diff-in-diff** shows IN² closes only ~**+0.02** of the residual over the panel (≈0) —
  the gain is **generic SFT**, not the residual-closure a methods paper needs, and it is a **substitute** for
  what a thinking reader + decomposition already deliver.

### 2d. Structured executable aggregation ("SCC": stream→typed records→verify→aggregate in Python)
The most recent and most thorough negative. Method = stream the whole context doc-by-doc → emit a **typed
record** per document (a category/attribute) with a **verbatim span machine-verified by string match**
(reject+re-extract on failure) + a read-once **coverage guarantee** → execute the aggregation **in Python** →
answer. Benchmark = **Loong** (exhaustive multi-doc QA, "leave no document behind": every document is relevant).
- **Oracle-table** (feed *perfect* gold records → Python): **1.00** → aggregation is **not** the wall; the
  headroom over full-context (~0.35, and full-context is *infeasible* on 55% of items that exceed the window)
  is real.
- **But the method needs BOTH reliable per-doc extraction AND non-trivial aggregation — and at 7B these do not
  coincide:**
  - **Clustering task** (classify each doc into a category, group): extraction reliable (per-doc typing ≈ 1.0)
    **but** the aggregation is a trivial group-by, so a plain **map-reduce** baseline ties it, **and** retrieval
    is inapplicable (no query) → does not discharge the panel bar.
  - **Comparison task** ("which docs satisfy attribute X"): aggregation is a non-trivial exhaustive filter
    **but** per-doc classification into the fine-grained (61-way) label taxonomy **fails at 7B** (typing 0.78;
    the model picks *related-but-wrong* coarse categories) → the method scores **0.22** and is **beaten by
    BM25 (0.53) and a cross-encoder (0.60)** — the exact failure the bar forbids. The exact Python filter
    *amplifies* every classification error.
  - **Chain task** (longest citation chain, needs longest-path over extracted edges): a **multiplicative
    amplification** trap — a length-k chain needs all k−1 edges at ≥~0.98 per-edge precision/recall; if the
    edges are instead verbatim-string-extractable, the LLM is unnecessary (a regex + Python wins → "you wrote a
    parser").
- **Conclusion:** structured executable aggregation beats the panel only where extraction is reliable AND
  aggregation is non-trivial AND retrieval can't play — a conjunction that does not hold at 7B on real tasks.

### 2e. Deep two-engine methods search (already run — all NO_WIN at working scale)
An 8-direction analytical search **and** an independent web-grounded multi-agent workflow **converged** on
NO-WIN across every surveyed paradigm:
- **inference-time adaptation** (test-time training, PASTA, context-aware decoding, "cartridges"/context
  distillation): beats vanilla-full by +3–6 only; gains = what a thinking reader + IRCoT already give; crowded.
- **targeted RL / agentic search** (Search-R1, R1-Searcher, s3, QwenLong-L1): beats IRCoT but **not** a
  thinking reader on full; the two regimes don't overlap; 20+ papers, saturated.
- **adapter / architecture** (LLoCO, Activation-Beacon, ICAE, H2O, SnapKV): the ceiling *is* full attention (a
  panel member); value is efficiency, not accuracy.
- **context distillation** (Cartridges): *matches* ICL at less memory; owned prior art; residual above panel is
  composition.

**The recurring structural reason:** every "beats-full" long-context result beats only vanilla-full or weak
single-pass RAG/IRCoT; the accuracy residual above the composed panel is **reasoning/composition** — a reader
wall — not retrieval. **Any winning method must attack that reader/composition wall, or move to a regime
(modality/task) where the wall and the baselines are different.**

---

## 3. The openings that ARE real (leverage these — the headroom exists, it just wasn't captured at 7B on text)

- **Oracle headroom is genuine and localizable**: perfect selection beats full by +0.155 (multi-hop);
  perfect records → Python = 1.00 vs full ~0.35 (exhaustive multi-doc). The information is reachable; **the
  conversion mechanism at 7B is what failed.**
- **Full-context is often *infeasible***, not merely weak: 55% of exhaustive multi-doc items exceed a 32K
  window; at 100–250K, full-context DNFs or truncates. A method that is *feasible* where full-context is not,
  **and** more accurate than recall-walled retrieval, has structural room — **if** it can extract/compose
  reliably.
- **The decoder's own attention carries a query-dependent retrieval signal** (100% vs ~40% gold recall; a
  +0.145 mechanistic delta) — under-exploited as anything beyond a passage ranker.
- **Single-pass retrieval misses the 2nd-hop / dispersed evidence 47–81% of the time** → multi-hop,
  aggregation/coverage, dispersed-evidence, and global-synthesis tasks are where oracle ≫ retrieval.
- **The composition/reasoning residual is the prize.** If a method can make a 7–8B reader *compose* over long
  context as well as a thinking model does — cheaply, and better than IRCoT — that is the win.

---

## 4. Your mandate: go far more orthogonal (this is the point of this brief)

Do **not** propose incremental variants of §2. Search widely and explicitly across the following axes, and
beyond them. For each promising direction, judge it against the §0 bar and the §6 filter.

### 4a. Novel mathematical / algorithmic frameworks for text long-context
Investigate frameworks the prior program did **not** try. Non-exhaustive seeds (find better ones):
- **Retrieval-as-inference / latent-variable** formulations: treat evidence selection as posterior inference
  jointly with answer generation (variational, EM, amortized) rather than a feed-forward ranker.
- **Information-theoretic / rate-distortion** objectives for what to keep (minimize task-conditional
  distortion, not reconstruction) — a principled answer to "compress for the *question*, not the text."
- **Optimal-transport / spectral / graph** formulations of multi-hop evidence assembly (evidence as a graph;
  the answer as a path/flow; solve with a differentiable or exact combinatorial routine).
- **Energy-based / test-time optimization** over a candidate answer + its supporting set (verify-and-refine as
  gradient/search, not a single forward pass).
- **Novel attention / state mechanisms** that provably escape the known bounds (e.g. the Ω(N) recall bound that
  kills pure SSM/Mamba on associative recall) — hybrid, structured, or content-addressable memories with a
  *proven* recall guarantee AND a real accuracy win over full attention at feasible length.
- **Program-of-thought / neuro-symbolic composition** that offloads the *reasoning* residual (not just the
  aggregation) to a verifier/solver, targeting the composition wall directly.

### 4b. Different base models / training regimes
- Reasoning-native small models, long-context-native architectures, mixture-of-depths / routing, retrieval-
  augmented pretraining, or a **small method-specific module** trained with a *clean, pre-registered
  diff-in-diff* isolating the mechanism from generic SFT (the FILM failure mode).

### 4c. Cross-modal long-context — VLMs (STRONGLY encouraged: the walls & baselines differ)
Text long-context is saturated; **vision-language long-context may have genuine, less-defended openings.**
Investigate:
- **Long-document / multi-page visual understanding** (documents as images: layout, tables, figures — where a
  text-only pipeline loses information a VLM preserves).
- **Long-video understanding** (hour-scale video QA / temporal grounding / streaming video): frame/token budget
  is the bottleneck; is there a method that beats uniform frame sampling + caption-then-retrieve + a strong
  video-LLM baseline?
- **Interleaved multimodal context** (mixed image+text over long spans).
- Ask the same questions: what is the *panel* here (frame sampling, caption-RAG, full-context VLM, a thinking
  VLM), where is the oracle headroom, and is there a feasibility gap a method can exploit?

### 4d. Audio → text / native audio / Omni models (also strongly encouraged)
- **Long-form ASR + LLM** and **native audio LLMs / Omni models** (speech/audio-native, e.g. long meetings,
  lectures, multi-speaker, hours-scale audio QA).
- Is there a long-audio-context method that beats the standard baseline (chunk-ASR→text-RAG, or a native
  audio-LLM on full) on a real audio-understanding benchmark? Streaming/memory over audio, speaker-aware
  aggregation, and cross-modal grounding are candidate openings with **far fewer strong published baselines**
  than text — a more tractable route to an A/A* methods win.

For **every** modality: identify the standard baseline panel used by top papers *in that modality*, the real
public benchmarks, the oracle upper bound, and the specific mechanism by which your method beats the panel.

---

## 5. Literature you must know and position against (verify each from primary source)

Cite by name; establish novelty against the relevant ones. IDs marked *[recent — verify]* are recent and must
be confirmed from source before you rely on them.

**Long-context method paradigms**
- Search-R1 (arXiv:2503.09516); R1-Searcher (2503.05592); s3 (2505.14146); QwenLong-L1 (2505.17667).
- Cartridges / context distillation (2506.06266); LLoCO (2404.07979).
- Test-time-training for long context *[recent — verify]* (TTT-NTP 2606.21803; EASE-TTT 2606.06906).
- KV/attention compression: H2O, SnapKV, Activation-Beacon, ICAE, LLMLingua / LongLLMLingua.
- Query-aware selection: **QRHead** (2506.09944) — training-free attention-"retrieval-head" passage selector
  (the direct prior art for attention-based selection); RankGPT; Contriever; BGE / bge-reranker / BGE-M3.
- Reader-training: FILM / IN² "information-intensive" instruction tuning (In2Training).
- Iterative RAG: **IRCoT** (Trivedi et al. 2023); FLARE; self-ask; HippoRAG / HippoRAG-2; ReSCORE; BridgeRAG;
  RAPTOR; GraphRAG; RQ-RAG; DOS-RAG; ReadAgent; MemWalker.
- Agentic multi-doc aggregation: **Chain-of-Agents** (2406.02818); **StructRAG** (2410.08815); **MemAgent**
  (2507.02259) *[recent — verify]*; **RAH** ("recursive agent harness", 2606.13643) *[recent — verify]* — the
  sharpest prior art for *executable aggregation over chunk-extracted records* (hits 81–90% on OOLONG-synth
  with frontier backbones; lacks verbatim verification + coverage).
- "Stronger baselines for RAG" style audits; WebDetective (2510.05137) *[recent — verify]* (reasoning-over-
  gold residual ≈ +9.67pp).

**Benchmarks (text long-context)**
- **Loong** (2406.17419, EMNLP 2024) — exhaustive multi-doc QA (Spotlight/Comparison/Clustering/Chain);
  LLM-judge scoring. **DocFinQA** (2401.06915) — long financial single-span numeric reasoning.
- **RULER**, **HELMET**, **NoLiMa**, **ImpliRet**, **BABILong**, **LV-Eval**, **LongBench** (v1/v2).
- Multi-hop QA: **MuSiQue**, **HotpotQA**, **2WikiMultihopQA**.
- **OOLONG** (agentic-scaffold-won long-context reasoning); **NoCha** (global narrative synthesis);
  **HoloBench** (aggregation over structured long context); **SummHay** (coverage/citation over long haystacks);
  **LongMemEval**, **CLIPPER** (~100–115K multi-hop, where QRHead reports wins).

**Models used as bases / baselines in the prior work**
- Qwen2.5-3B/7B-Instruct, Qwen3-8B (thinking mode), Mistral-7B-Instruct-v0.2, Llama-3.1-8B; FILM-7B;
  bge-reranker-base, bge-base-en-v1.5. Frontier baselines cited: GPT-4o, Gemini-1.5-Pro, Claude-3.5-Sonnet
  (and, in the crowding threats, GPT-5 / Claude-Sonnet-4.5 class).

**Architectural / theoretical anchors to engage (for §4a)**
- State-space & recall bounds (Mamba/SSM associative-recall Ω(N) limits); DuoAttention; retrieval-head
  findings (Wu et al. 2024, "retrieval heads"); lost-in-the-middle; attention-sink phenomena.

---

## 6. The sharpened 5-part filter (every candidate must pass all five)
1. **Oracle / ceiling ≫ panel** — perfect execution of the method's mechanism must score far above the composed
   panel (else no headroom to capture).
2. **Not eaten by a thinking reader on full-context + decomposition** — the gain must survive a reasoning model
   reading everything.
3. **Capturable by a BUILDABLE method** that beats the panel at working scale (not just an oracle).
4. **Not merely a reader-capability wall** — the mechanism, given its inputs, must actually read out ≥ ~0.5
   (else you're blocked on base-model capability, not method).
5. **Working base + REAL public benchmark + a cheap zero-train gate + a strong "why-use-this."**

---

## 7. Deliverable (what to return)

A ranked shortlist of **3–6 concrete candidate methods**, each with:
1. **Name + one-sentence mechanism.**
2. **Modality & task family** and the exact **benchmark(s)** to prove it on.
3. **The panel it must beat** in that setting (name every baseline) and the **oracle upper bound**.
4. **Why it beats the panel** — the specific mechanism attacking the reader/composition wall or the modality-
   specific opening; be concrete about the accuracy source.
5. **Novelty** — explicit positioning vs the §5 prior art (what is genuinely new; cite the closest work).
6. **The cheapest decisive pre-registered kill-probe** (zero-train if possible) that would falsify it in
   < ~1–2 GPU-days, with the frozen success bar.
7. **Risks / most-likely failure mode** (be adversarial — how would a hostile A\* reviewer kill it?), and
   **feasibility** at a 7–8B (or modality-equivalent) working base.
8. **A/A\* framing** — the one-line contribution claim and why it clears the acceptance bar.

Rank by **P(clears the §0 bar) × publishability**, and state your honest probability for the top candidate.
Prefer **fewer, deeply-argued, source-verified** candidates over a long shallow list. If a direction is a
restatement of a §2 dead-end or §5 prior art, say so and drop it. **The goal is a methods paper — find one.**
