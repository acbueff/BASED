# PAQ vs ColQwen2 — method-improvement deep research (Fable, 2026-07-15)

*Deep-research agent (web + cached-artifact reasoning only, no GPU, no new computation). Task: find the
strongest feasible route to a defensible win over ColQwen2-fresh (or a genuine complement), grounded in
2024–2026 literature. Inputs: `paq_aaai_review_2026-07-15.md`, `CROSS_LANE_LOG.md` (through the 2026-07-15
pivot entry), `research/paq_verdict.json`, `research/paq_retrieval_scores.json` (cached per-query per-page
ColQwen2 scores — confirmed present, so several kill-gates below are pure-CPU).*

---

## 0. Bottom line up front

**The decisive literature event: CAPS (Zhu, Bao, Chen & Zhu, ACL 2026 Long, pp. 24344–24365, "Attention as
Selector: Unlocking VLM Attention for Long Document Page Retrieval") has already published "VLM attention as
page selector beats ColPali pipelines" — on our exact two benchmarks (MMLongBench-Doc + LongDocURL).** I read
the full PDF. Three consequences:

1. **Existence proof for Lane D.** A lightly-calibrated attention scorer (6.4k contrastive triplets, expert-head
   selection) beats ColPali-based retrieval by +6–9 recall points and +3–8 QA points on MMLongBench/LongDocURL.
   Beating a SOTA trained visual retriever with reader-attention **is possible — but only WITH light training.**
2. **Kill for the training-free hope.** CAPS's own training-free ablation (their Table 5: best zero-shot expert
   head R@5 = 70.92 vs ColPali/M3DocRAG 72.00 on MMLongBench) lands **just below** ColPali even with per-page
   full-resolution scoring and oracle-ish head selection. PAQ (mean-head aggregation, ~70 coarse tokens/page)
   sits far below that ceiling. **No purely training-free scorer tweak plausibly closes our −0.10 to > 0.**
3. **Novelty threat + the wedge.** "Attention-based page selection with light training beats trained retrievers"
   is now occupied. But CAPS scores **every page independently at full res with a separate scoring VLM**
   (11.25 s/query retrieval, their Table 3) and **explicitly concedes the multi-query regime to embedding
   methods** (§4.3: "in the multi-query scenario, embedding-based methods achieve lower retrieval latency by
   leveraging cached page representations"). **PAQ's one-coarse-prefill-many-queries amortization is exactly the
   regime CAPS admits it loses — and the regime our whole reversibility result lives in.** The defensible paper
   is PAQ-T: CAPS-class accuracy at amortized multi-query cost, single deployed model, plus our reversibility
   analysis.

**Honest overall odds that anything here yields LB95(method − ColQwen2-fresh) > 0 end-to-end on our cells:
~30–40%, and only via the trained-calibration route.** Training-free routes close the gap but almost certainly
don't flip the sign. If the trained route fails, the honest outcomes are (a) the union-cascade complement
(ColQwen2+PAQ > ColQwen2, escapes the +0.035 fusion ceiling), or (b) the amortized-efficiency Pareto claim —
both weaker than the mandate wants.

---

## 1. The headroom math (frame everything with these numbers)

From `paq_verdict.json` (confirmatory, 903 q, 80 docs/cell, b=5% unless noted):

| arm | longdocurl | mmlongdoc |
|---|---|---|
| PAQ | 0.3855 | 0.2577 |
| ColQwen2-fresh | 0.5124 | 0.3284 |
| full-context | 0.5456 | 0.3965 |
| **oracle (gold pages only)** | **0.6092** | **0.4314** |
| gold_frequency_static | 0.2778 | 0.1536 |

- **Selection headroom over ColQwen2 EXISTS and is ~+0.10 per cell** (oracle − ColQwen2 = +0.097 / +0.103).
  This is NOT the O13 saturation wall: oracle pages beat full-context by +0.064 / +0.035 (distractor harm is
  real), so a better selector has room above both ColQwen2 and full.
- But to get LB95>0 vs ColQwen2 (doc-clustered CI half-width ≈ 0.03 at n=903) a method needs a point delta of
  ~+0.04–0.05, i.e. **capture roughly half of the entire remaining oracle headroom**. PAQ needs a ~+0.13–0.15
  swing from where it is. That is the size of the ask.
- The +0.035 fusion-oracle ceiling (best-of-{PAQ,ColQwen2} arms) bounds **only** routing/fusion between the two
  fixed b=5% arms. It does NOT bound: (i) a better scorer, (ii) rerank/union over a larger candidate pool,
  (iii) query rewriting that changes ColQwen2's scores, (iv) adaptive budgets. Don't let it kill those.
- **Unknown we must compute first (CPU, cached):** ColQwen2-fresh gold-recall@5% per cell. It decomposes the
  +0.10 oracle gap into recall-misses vs distractor-harm and sets the recall bar every route below is gated on.
  (We know goldrecall(paq) − goldrecall(gfs) = +0.092 from the 07-15 CPU analyses, but not ColQwen2's.)

---

## 2. Literature map (what 2024–2026 actually says)

### 2.1 CAPS — the pivotal paper (read in full)
**"Attention as Selector: Unlocking VLM Attention for Long Document Page Retrieval," Zhu, Bao, Chen, Zhu
(Zhejiang), ACL 2026 Long, pp. 24344–24365** ([PDF](https://aclanthology.org/2026.acl-long.1117.pdf)).
- **Mechanism:** score page p for query q by the attention mass from the **final token** to p's visual tokens,
  at a single layer/head: s(p,q) = Σ_{i∈p} A_final→i^{(l,h)}. Scoring VLM = Qwen2.5-VL-3B or InternVL2.5-2B
  (a *separate, small* model, each page scored independently at standard resolution).
- **Layer/head findings (their Fig. 3):** early layers ≈ zero retrieval capability; capability peaks at ~layer
  27 (of 36) — "the depth at which cross-modal semantic alignment is maximally developed"; deeper layers degrade.
  Within the peak layer, **head-level variance is huge and naive head-averaging dilutes the signal** —
  exactly PAQ's mean-aggregation.
- **Training:** 6.4k contrastive triplets (q, p+, hard p−) built from **MoLoRAG + MP-DocVQA gold evidence
  pages** (i.e., OFF our benchmarks); hard negatives mined by the model's own zero-shot scores (top-scoring
  non-evidence page in the same doc). Logistic loss on the **layer-level** score (τ=0.1, lr 3e-6, full
  fine-tuning of upstream params), then pick the single best post-training **expert head** for inference.
- **Adaptive filtering:** keep pages with s ≥ θ·s_max (θ=0.3) inside top-K — dynamic page count per query;
  boosts precision 36.6→50.5 at R@3 73.6→72.9 and QA 43.85→44.69 (their Table 4).
- **Results (their Tables 1–2):** MMLongBench R@5 **78.89 vs ColPali/M3DocRAG 72.00**, LongDocURL 75.76 vs
  74.32. Downstream QA (top-3 pages, Qwen2.5-VL-7B reader): MMLongBench **44.69 vs 36.18 (M3DocRAG) / 41.01
  (MoLoRAG)**; LongDocURL 53.78 vs 49.03 / 51.85.
- **Training-free ablation (their Table 5, MMLongBench, no filtering):** zero-shot best head R@3 60.44 / R@5
  70.92; second-best head 52.67/63.01. After training: 73.6–73.9 / 80.5–81.0. **Training contributes ~+10
  recall; head choice over layer-mean contributes ~+8 zero-shot.**
- **Two-stage (their Table 3):** CAPS **reranking** MoLoRAG's top-10 → R@5 77.49 vs 72.37 (+5.1) at 6.98 s
  vs CAPS-standalone 11.25 s. Retrieve-then-attention-rerank works and is their answer to their own latency.
- **Conceded weaknesses:** multi-query latency (embedding methods cache page vectors; CAPS re-forwards every
  page per query); fixed-res VLM encoders limit fine text/charts; page-level granularity only.

### 2.2 Attention-as-retrieval precedents (text + multimodal)
- **QRHead** ([arXiv:2506.09944](https://arxiv.org/abs/2506.09944), EMNLP 2025 — already verified in
  `qrhead_novelty_and_gate_2026-07-06.md`): 70 calibration examples → fixed ~16 query-focused heads; QRRetriever
  beats BM25/Contriever on LongMemEval/CLIPPER. Same lesson: **head selection, not mean-agg; tiny calibration
  set suffices for head IDENTIFICATION (no gradient training).**
- **ICR** ([arXiv:2410.02642](https://arxiv.org/abs/2410.02642), ICLR 2025, "Attention in LLMs Yields Efficient
  Zero-Shot Re-Rankers"): attention-based reranking in 2 forward passes, with a **content-free-query calibration**
  (subtract the attention profile of a null query to cancel document-intrinsic attention bias). Beats RankGPT.
  → the cheapest calibration trick PAQ hasn't tried.
- **"Can Retrieval Heads See Images?"** ([arXiv:2605.27243](https://arxiv.org/pdf/2605.27243)): multimodal
  retrieval heads exist in LVLMs; masking top-5% collapses long-context performance. Analysis-only (no
  deployable retriever vs ColPali) — consistent with head-selection headroom, not proof of parity.
- **OCR heads** ([arXiv:2505.15865](https://arxiv.org/pdf/2505.15865), EMNLP 2025) and **CoRe heads**
  ([arXiv:2606.05843](https://arxiv.org/html/2606.05843v1)): further head-specialization evidence; CoRe's
  "Retrieval Attention Mass" metric is a ready-made head-detection statistic.
- Pre-VLM-era: **Self-attention page scoring for MP-DocVQA** ([arXiv:2404.19024](https://arxiv.org/abs/2404.19024))
  — trained Pix2Struct-encoder page scorer to 800 pages; page-selection-then-read is an established pattern.

### 2.3 The retriever side (the bar keeps moving)
- **ColPali/ColQwen2** ([arXiv:2407.01449](https://arxiv.org/abs/2407.01449), ICLR 2025): ~1,024 patch
  embeddings/page (32×32 @448), 128-d, MaxSim late interaction. Trained on ~118k pairs.
- The ViDoRe leaderboard has since moved past ColQwen2: **ColQwen3-4B** (2025), multilingual ColQwen2.5
  variants, **ColModernVBERT** (250M within 0.6 nDCG of ColPali), **NanoVDR** distillation
  ([arXiv:2603.12824](https://arxiv.org/pdf/2603.12824)), **miniReranker**
  ([arXiv:2606.10759](https://arxiv.org/pdf/2606.10759)). **Over-optimism flag: even if we edge ColQwen2, a
  reviewer can ask about ColQwen3.** Any win must be argued as a *mechanism/regime* win (reader-internal,
  amortized, single-model), not a leaderboard win.
- **M3DocRAG** ([arXiv:2411.04952](https://arxiv.org/abs/2411.04952)), **MDocAgent**
  ([arXiv:2503.13964](https://arxiv.org/abs/2503.13964)), **MoLoRAG** (2025): the ColPali-pipeline baselines
  CAPS beat.

### 2.4 Hybrid / headroom studies on MMLongBench itself
- **"Hybrid Retriever Evolution for Multimodal Document Reasoning Agents"**
  ([arXiv:2606.29648](https://arxiv.org/html/2606.29648v1)): on MMLongBench-Doc, ColPali alone 52.8 QA, recall
  77.2% with a 13.9% miss stratum. **Oracle best-per-query-retriever routing: only +0.9. Oracle
  ColBERT∪ColPali top-10 UNION: +6.4.** VLM-based judgment rescues 37.8% of ColPali's misses. Mirrors our
  finding exactly (our fusion oracle +0.035 ≈ their +0.9 routing; their +6.4 union = the escape hatch we have
  not tested). Their evolved multi-tool agent: 62.0 vs 42.4 baseline.
- **Doc-V\*** ([arXiv:2604.13731](https://arxiv.org/pdf/2604.13731)): coarse-to-fine *interactive* multi-page
  DocVQA (iterative page refinement, reader in the loop), evaluated on MMLongBench/LongDocURL; helps most on
  cross-page/multi-hop. (Fetched summary only — verify numbers before citing.)
- **MMLongBench-Doc** itself ([arXiv:2407.01523](https://arxiv.org/html/2407.01523v1)): 33.0% cross-page
  questions; evidence-source labels TXT/LAY/CHA/TAB/IMG; single-page/cross-page/unanswerable labels → the
  stratification metadata for §5 is already in the benchmark.
- Adaptive/feedback RAG precedents (text): **Adaptive-RAG** ([arXiv:2403.14403](https://arxiv.org/abs/2403.14403)),
  **Self-RAG** ([arXiv:2310.11511](https://arxiv.org/abs/2310.11511)), **CRAG**
  ([arXiv:2401.15884](https://arxiv.org/abs/2401.15884)); utility-supervised retrieval: **REPLUG**
  ([arXiv:2301.12652](https://arxiv.org/abs/2301.12652)).

---

## 3. Task 1 — PAQ scorer tweaks (can they close −0.10?)

Ordered by expected value. The common bar: ColQwen2-fresh gold-recall@5% (compute first, CPU).

### 3a. Expert-head / layer selection instead of mean aggregation — **do regardless**
- **Mechanism:** CAPS Fig. 3 + QRHead + CoRe: retrieval capability concentrates at ~2/3-depth layers and in a
  few heads; mean-agg dilutes. CAPS zero-shot: best head R@3 60.44 vs (implied layer-mean) ≈ low-50s; +8ish.
- **Kill-gate (cheap):** one GPU **score-only** pass dumping per-layer/head query→page attention on all 160
  docs (no reread, no generation — hours). Then CPU sweep: best layer/head by gold-recall@5% with held-out-doc
  selection. Gate: recall(best head) − recall(mean-agg) and distance to ColQwen2's recall.
- **Odds:** closes a meaningful chunk (+0.03–0.06 accuracy-equivalent) ~60%; **flips the sign vs ColQwen2
  alone: <10%** (CAPS's zero-shot ceiling is below ColPali at full page res; we're at coarse res).
- **Flag:** head chosen on our benchmark = mild adaptation; use held-out-doc CV or choose on MP-DocVQA.

### 3b. Scoring-resolution bump — **the mechanical fix nobody has ruled out**
- **Mechanism:** PAQ scores from a ~3.5K-token coarse prefill over ~47-page docs ≈ **~70 tokens/page**;
  ColQwen2 uses ~1,024 patches/page; CAPS scores each page at standard VLM res. PAQ is resolution-starved by
  >10× at scoring time — plausibly the single largest chunk of the −0.10. CAPS's limitations section
  explicitly names fixed low res as the failure mode of attention selection on fine text/charts.
- **Kill-gate:** same score-only GPU pass at 2× and 4× coarse tokens (7K/14K — still ≪ full doc, amortization
  preserved since the prefill is per-doc). CPU: recall@5% vs res curve. Gate: does recall approach ColQwen2's?
- **Odds:** substantial recall gain ~55%; combined with 3a reaching ColQwen2 recall parity ~25%; **beating it
  training-free ~10–15%.**
- **Flag:** per-query readout cost scales with prefill length — keep the efficiency table honest; don't slide
  to per-page full-res scoring or PAQ becomes CAPS-with-extra-steps.

### 3c. ICR-style content-free-query calibration — **cheapest single trick**
- **Mechanism:** subtract the attention profile of a null/content-free query (ICR, ICLR 2025) to cancel
  page-intrinsic attention sinks (dense text pages soak attention regardless of query). Complements 3a/3b.
- **Kill-gate:** one extra null-query readout per doc in the same GPU pass; CPU recall compare.
- **Odds:** +0.01–0.03 recall ~50%; sign-flipper alone: ~0%.

### 3d. Light contrastive calibration = **Lane D done right (the only credible sign-flipper)** — see §6 rank 1.

### 3e. Reader-embedding MaxSim (late interaction from the reader's own patch/key states, no extra model)
- **Mechanism:** ColQwen2-style MaxSim but over the frozen reader's per-patch hidden states / key vectors from
  the coarse prefill, query tokens vs page patches. Multi-vector interaction without a second model.
- **Assessment:** no 2024–2026 work shows *untrained* VLM hidden-state MaxSim rivaling trained late interaction
  (anisotropy; every ColPali-family success is contrastively trained; nearest attempts — E5-V, GME, VLM2Vec,
  DSE — all train). Attention (3a) already ≈ query-key dot products at the right head, so 3e is nearly a
  re-parameterization of 3a. **Skip as a separate lane; fold "which layer's q·k" into the 3a sweep. Odds of
  independent value: <10%.**

### 3f. Query expansion / decomposition before scoring
- **Mechanism:** reader rewrites/decomposes the question (sub-questions per hop; or HyDE-style hypothetical
  evidence description — [arXiv:2212.10496](https://arxiv.org/abs/2212.10496)); score pages per sub-query;
  union budgets. Helps where the evidence page isn't surface-similar to the query, and cross-page multi-hop.
- **Kill-gate:** stratify FIRST (CPU, §5): if ColQwen2's misses don't concentrate in cross-page/multi-hop
  strata, skip. If they do: generation of rewrites is cheap; a score-only pass per rewrite.
- **Odds:** +0.02–0.04 on the cross-page stratum ~40%; overall sign-flip alone: <10%. **Flag:** it helps
  ColQwen2 too (feed IT the rewrites) — as a PAQ-only edge it's incoherent; as a *system* edge it belongs in §4.

### 3g. Generated-answer feedback / two-pass selection
- **Mechanism:** answer from top-b, then rescore with the draft answer appended (self-verification /
  answer-conditioned re-retrieval; cf. Self-RAG/CRAG; Doc-V* iterates similarly). Second readout is cheap on
  the cached prefill.
- **Odds:** +0.01–0.03 ~35%; error-compounding risk (confident wrong drafts re-anchor retrieval). Keep as an
  appendix ablation, not the headline.

**Task-1 verdict: 3a+3b+3c together are one cheap score-only GPU pass + CPU sweeps, and plausibly take PAQ from
−0.10 to −0.05…−0.02. Literature says they do NOT flip the sign without 3d.**

---

## 4. Task 2 — Hybrids where PAQ helps ColQwen2

The +0.035 fusion oracle kills score-fusion and best-of-two routing of the fixed b=5% arms (mirrors the +0.9
routing oracle in arXiv:2606.29648). What it does NOT kill:

### 4a. Candidate-union + reader rerank (the CAPS two-stage, upgraded)
- **Mechanism:** ColQwen2 top-K (K≈15–20% of pages) ∪ PAQ top-K → rerank with the (calibrated) reader
  attention → keep b=5%. Draws from a bigger pool than either arm; CAPS+MoLoRAG two-stage gained +5.1 R@5;
  the union oracle in arXiv:2606.29648 gained +6.4 QA over ColPali.
- **Kill-gate (pure CPU, cached scores!):** compute oracle-within-union@5% accuracy/recall from
  `paq_retrieval_scores.json` + PAQ's cached page scores + gold labels. If the union-oracle ceiling over
  ColQwen2-fresh is ≤ +0.04, the whole family dies for free. Only then fund one GPU rerank+reread pass.
- **Odds:** fat ceiling ~50%; realized win with an *untrained* PAQ reranker ~15%; with the 3d-calibrated
  scorer ~30–40%. **This is also the natural "ColQwen2+PAQ > ColQwen2" complement claim if the outright win fails.**

### 4b. Disagreement/sufficiency-triggered cascade with adaptive budget
- **Mechanism:** default = ColQwen2 top-b. The reader's attention concentration + answer confidence over the
  coarse prefill decides: accept / expand budget / re-query (Adaptive-RAG-style, but the signal is free from
  PAQ's prefill). Beats *fixed-budget* ColQwen2 at matched average budget; CAPS's relative-threshold filtering
  (their Table 4: precision 36.6→50.5, QA +0.8) is the same lever, per-query.
- **Kill-gate:** CPU first — does an oracle budget policy (pick best b per query from cached budget-curve
  results 2.5/5/10%) beat fixed 5% ColQwen2 by > +0.04 at matched average cost? We already have per-budget
  arms cached for PAQ; need ColQwen2 at 2.5/10% (score-only, cheap).
- **Odds:** oracle-policy ceiling fat ~45%; a deployable trigger capturing half of it ~30%. **Flag:** this is
  a system claim; reviewers will ask for latency accounting and a tuned-threshold baseline.

### 4c. Reader-side rescue of retrieval's precision problem ("read better, not retrieve better")
- Our own 07-15 CPU analyses: PAQ beats gold_frequency_static at MATCHED recall (+0.049 LB>0) — the reader
  answers better from PAQ-chosen pages. If ColQwen2's recall@5% turns out ≥ PAQ's while its accuracy lead is
  ~proportional, the "reading quality" residual is ColQwen2's too and this dies; if ColQwen2 shows a
  recall-accuracy conversion GAP (high recall, distractor-heavy precision), PAQ-style filtering *within*
  ColQwen2's candidates (4a with K=b·2) attacks exactly that. **CPU-decidable from caches.**

---

## 5. Task 3 — a regime where reader attention structurally beats surface retrieval?

- **Candidate strata (all labels already in the benchmarks):** MMLongBench-Doc cross-page (33% of q),
  evidence source ∈ {LAY, CHA, IMG} (layout/visual-reasoning questions where patch-text MaxSim is weakest),
  unanswerable detection; LongDocURL task types (understanding/locating/reasoning).
- **Literature prior:** ColPali-family is weakest on cross-page multi-hop (M3DocRAG's stated motivation;
  Doc-V* targets it; arXiv:2606.29648's 13.9% residual misses rescued 37.8% by VLM judgment, ~0% by other
  embedding retrievers). Late-interaction MaxSim is a surface-similarity engine; reasoning-mediated relevance
  ("the page with the axes of Fig. 3" when the query never names the entity) is its blind spot — and is
  precisely what reader attention *can* encode (QRHead's multi-hop wins; our own F41 qattn wrong-query kill).
- **BUT our own cheap-kill already caps this:** PAQ rescues only 6% of ColQwen2's 419 errors (~25 q ≈ +0.028
  pooled). Even if ALL rescues concentrate in one stratum, the stratum-level win exists but the pooled method
  win doesn't. **A regime/stratum result is an analysis section, not the submission** (and the human forbids a
  regime paper). Use it to (i) target 4b's trigger, (ii) motivate 3f, (iii) write the paper's "when does
  reader attention matter" section.
- **Kill-gate: pure CPU** — join cached per-query correctness/scores with benchmark metadata; report per-stratum
  PAQ−ColQwen2 with doc-clustered CIs + the rescue-rate heatmap by stratum. Half a day, zero GPU.
- **Odds that a pre-registrable stratum shows PAQ>ColQwen2 LB95>0: ~25%** (cross-page+CHA/IMG is the best bet);
  odds it carries a whole paper: ~0% under the mandate.

---

## 6. Task 4 — the efficiency angle (flag for Sol's lane)

- **Honest accounting:** ColQwen2 amortizes too (page embeddings once per doc; per-query cost = tiny query
  encoding + MaxSim). PAQ's per-query readout = one forward over the 3.5K coarse prefill — *more* per-query
  FLOPs than ColQwen2's query encoding. **PAQ does NOT win per-query FLOPs vs ColQwen2.** What PAQ wins:
  **no second model resident (2–3B + projector), no multi-vector index (~1K×128-d floats/page), one deployed
  artifact, KV of the coarse prefill reused across queries and reusable by the reader.** Vs CAPS, PAQ wins
  outright: CAPS re-forwards every page per query (11.25 s/query; CAPS concedes multi-query latency to
  embedding methods) — PAQ's amortized prefill is the fix for CAPS's own admitted weakness.
- **Verdict:** as a standalone Pareto claim while LOSING accuracy by 0.10 — **weak** (accuracy dominates; a
  reviewer cites NanoVDR/ColModernVBERT shrinking the retriever to 70–250M and the memory argument evaporates).
  As the *secondary axis* of a PAQ-T paper that matches/beats ColQwen2 accuracy — **genuinely strong**, because
  then PAQ-T dominates CAPS on multi-query latency at equal-or-better accuracy and matches ColQwen2 accuracy
  without a retriever stack. Efficiency is a multiplier on route 1, not a route.

---

## 7. Ranked shortlist

### #1 — PAQ-T: expert-head + resolution-bumped + lightly-calibrated reader attention, trained OFF-benchmark, keeping the amortized multi-query architecture (Lane D, upgraded from "probe" to the CAPS recipe)
- **Mechanism:** 3a+3b+3c as the substrate; then CAPS-style contrastive calibration (≈6–10k triplets from
  MP-DocVQA/MoLoRAG gold evidence pages — public, gold page labels, disjoint from MMLongBench/LongDocURL docs;
  hard negatives = own zero-shot top non-evidence page; logistic loss on layer score; pick expert head
  post-training). On our stack: **LoRA on Qwen3-VL-8B enabled only for the scoring forward** (reader stays
  frozen for reading → Finding-2-immune, single deployed model + small adapter), OR a CAPS-clone small scorer
  if LoRA underperforms (weaker story: second model returns, but still amortized-prefill).
- **Why it can beat ColQwen2:** the only route with a published existence proof **on our exact benchmarks**
  (CAPS: +6.9 R@5 and +3.7–8.5 QA over ColPali pipelines). Oracle headroom (+0.10) is there; CAPS shows
  calibration converts attention from "close" to "ahead."
- **Cheapest kill-gate chain:** (i) CPU: ColQwen2 recall@5% bar from caches; (ii) GPU score-only feature dump
  (per-layer/head, 1×/2×/4× res, null-query) → CPU: zero-shot best-head recall curve — **if 4×-res best-head
  zero-shot recall is > ~10 pts below ColQwen2's, stop** (calibration must then add more than CAPS's +10 —
  implausible); (iii) train LoRA-calibration on external data (~1 GPU-day), gate = held-out recall
  LB95 > ColQwen2 recall; (iv) only then one full reread+generation eval.
- **Honest odds:** pass (ii) ~50%; pass (iii) given (ii) ~55%; end-to-end LB95>0 accuracy win given (iii)
  ~70% → **net ~20–25% for the full win; ~35–40% for "statistical parity + dominant efficiency/deployment
  profile,"** which with the reversibility result is still a submittable method paper.
- **Over-optimism flags:** CAPS fully fine-tuned the upstream scorer AND scored each page at standard res —
  our LoRA-at-coarse-res may not replicate their +10; their baseline was ColPali-3B, ours ColQwen2 (stronger);
  their reader was Qwen2.5-VL-7B (weaker reader inflates selection gains); novelty now must be argued as
  *amortized multi-query* + *single-model* + *reversibility*, since "attention selector beats trained
  retriever" is CAPS's claim. Also: training data overlap check (MP-DocVQA vs our doc pins) is mandatory.

### #2 — Candidate-union + calibrated-reader rerank cascade (the complement claim; also the fallback headline)
- **Mechanism:** ColQwen2 top-20% ∪ PAQ top-K candidates → calibrated reader-attention rerank → b=5%, with a
  sufficiency-triggered budget escalator (4a+4b). Escapes the +0.035 fusion ceiling (union oracle in the
  closest published analogue: +6.4).
- **Kill-gate:** **pure CPU on existing caches** — union-oracle@5% and oracle-budget-policy ceilings. If
  ceiling ≤ +0.04 vs ColQwen2: dead for free. This is the cheapest informative computation available today.
- **Honest odds:** ceiling fat ~50%; realized LB95>0 *system* win over ColQwen2-fresh ~25–30% (needs #1's
  scorer to be at least near-parity as the reranker). **Flag:** reads as "agentic pipeline" unless the rerank
  signal (reader attention) is the identifiable novel component; latency accounting mandatory.

### #3 — Training-free maximal PAQ (3a+3b+3c only) + regime stratification as the paper's analysis spine
- **Mechanism/value:** one score-only GPU pass + CPU sweeps; expected to cut the gap to −0.05…−0.02 and
  produce the head/layer/res/calibration ablation table + stratum analysis every reviewer of #1/#2 will demand.
- **Kill-gate:** it IS the kill-gate for #1 step (ii).
- **Honest odds as an outright win: ~10%.** Its EV is as de-risking + paper substance, not as the headline.

## The single highest-EV first move
**The CPU package on existing caches (half a day, zero GPU): ColQwen2-fresh gold-recall@5% per cell +
union-oracle ceiling + oracle-budget-policy ceiling + stratum analysis (cross-page / evidence-source / rescue
heatmap).** It simultaneously prices routes #1, #2, 3f and the regime story before any GPU is spent, from
files already on disk (`paq_retrieval_scores.json`, PAQ score caches, benchmark metadata). Then the one
score-only GPU feature-dump pass (3a/3b/3c sweep = #1's step (ii), reusable by #2's reranker).

## Blunt final assessment
- **Training-free PAQ does not beat ColQwen2. Stop hoping.** Two independent 2026 publications (CAPS Table 5;
  MMRetHeads) put the training-free attention ceiling *at or below* trained late-interaction retrieval even
  under favorable conditions PAQ doesn't have (full-res per-page scoring, oracle head choice).
- **A win is genuinely possible but only via light supervised calibration (PAQ-T), with ~20–25% odds of the
  clean LB95>0 accuracy win and ~35–40% of parity-plus-efficiency-dominance.** The existence proof is
  published, on our benchmarks, with a recipe we can transplant in ~2–3 GPU-days on the 96GB box.
- **The narrative that survives review is NOT "attention beats retrievers" (CAPS owns it) — it is:
  "one coarse prefill, many queries": a single deployed VLM whose own calibrated attention re-selects pages
  per query at near-zero marginal cost, matching/beating a dedicated SOTA retriever while dominating the
  multi-query latency regime that per-page attention selectors (CAPS) concede — plus the reversibility
  isolation we already confirmed.** If PAQ-T reaches only parity, that paper still exists but is weaker;
  if PAQ-T misses parity by >0.03, the mandate's outright-win is dead on this benchmark pair, and the honest
  residuals are the complement cascade (#2, ~25–30%) or a candid return to the human on scope.
- **Deadline realism:** #1's chain is sequential (CPU → dump → train → eval) ≈ 3–5 GPU-days worst case with
  the kill-gates pruning early. The CPU package should run TODAY since it can kill #2 and 3f for free.

## Sources
- CAPS: https://aclanthology.org/2026.acl-long.1117.pdf (read in full)
- QRHead: https://arxiv.org/abs/2506.09944 · ICR: https://arxiv.org/abs/2410.02642
- Can Retrieval Heads See Images?: https://arxiv.org/pdf/2605.27243 · CoRe heads: https://arxiv.org/html/2606.05843v1 · OCR heads: https://arxiv.org/pdf/2505.15865
- ColPali: https://arxiv.org/abs/2407.01449 · M3DocRAG: https://arxiv.org/abs/2411.04952 · MDocAgent: https://arxiv.org/abs/2503.13964
- Hybrid Retriever Evolution: https://arxiv.org/html/2606.29648v1 · Doc-V*: https://arxiv.org/pdf/2604.13731
- MMLongBench-Doc: https://arxiv.org/html/2407.01523v1 · MP-DocVQA page scoring: https://arxiv.org/abs/2404.19024
- NanoVDR: https://arxiv.org/pdf/2603.12824 · miniReranker: https://arxiv.org/pdf/2606.10759
- HyDE: https://arxiv.org/abs/2212.10496 · Adaptive-RAG: https://arxiv.org/abs/2403.14403 · Self-RAG: https://arxiv.org/abs/2310.11511 · CRAG: https://arxiv.org/abs/2401.15884 · REPLUG: https://arxiv.org/abs/2301.12652
- (Fetched-summary-only, verify before citing in the paper: Doc-V*, MMRetHeads, Hybrid-Retriever-Evolution numbers.)
