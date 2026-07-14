# Lane C (Fable) — new method class + cross-lane red-team (2026-07-14)

*Web/reasoning only. Hard priors honored: NOT input-selection-vs-full-context (Finding 1), NOT cheap narrow
LoRA (Finding 2). All claims grounded in 2024–2026 literature; arXiv ids cited inline. No GPU, no commits;
CROSS_LANE_LOG untouched (orchestrator is single writer).*

---
## 1. DELIVERABLE 1 — the ONE new method class

### PAQ: "Prefill-once, Ask-many" — eviction-free multi-query KV inference for long-context VLMs

**One-line claim.** In the multi-query long-document regime (the ACTUAL deployment shape of our benchmarks:
MMLongBench-Doc = 1,091 questions over 135 docs ≈ **8.1 q/doc** [2407.01523]; LongDocURL = 2,325 QAs / 396
docs ≈ 5.9 q/doc [2412.18424]), prefill the document ONCE, retain the full KV cache, and answer each query by
**query-conditioned decode-time top-k KV selection at budget b** — against the DEFINED family of **prefill-time
KV-eviction compressors constrained to the same one-prefill + budget-b regime**: {SnapKV-stale, H2O, FastV,
LOOK-M, KVzip-style query-agnostic eviction, random, trunc}. Full-context-fresh and SnapKV-fresh (re-prefill
per query) are reference rows (different, larger compute class), NOT competitors — so this NEVER needs to beat
full-context (Finding 1 respected) and involves NO training (Finding 2 respected).

### Why this is the structurally right shape given our failure history
1. **The structural property the family lacks: reversibility.** Every evictor must commit to ONE budget-b
   subset before seeing all k queries. With 8 diverse queries/doc (33.7% cross-page in MMLongBench-Doc), the
   union of per-query-relevant KV exceeds any single subset. Retention + per-query re-selection reads a
   DIFFERENT budget-b subset per query. This is a regime property, not a scoring trick — it survives even if
   our scorer is exactly SnapKV's (which milestone 12 says it is).
2. **Text-side precedent says the family LOSES here.** KVzip [2505.23416] showed query-aware eviction
   (SnapKV/H2O/PyramidKV) "exhibits rapid performance decay in multi-query or unseen-query scenarios" — i.e.,
   SnapKV-stale is *known* to degrade cross-query. Quest [2406.10774] showed retention + query-aware page
   selection preserves accuracy where eviction fails (passkey ~99% vs H2O ~0–10% at 1K budget). Our method =
   the retention answer in the regime where eviction is structurally wrong.
3. **It neutralizes milestone 12 (our scorer ≈ SnapKV).** In single-query, in-place qattn ties SnapKV → no
   edge. In multi-query, SnapKV's one-shot compression is the thing being punished — the SAME scorer, applied
   per-query over a retained cache, is a different method class. Our proven primitive (in-place question-row
   attention over the full cache, which milestone 12 showed FINDS the needle) is literally the v1 scorer: the
   question tokens' attention rows over the 128K retained cache give exact relevance; decode then attends only
   top-b. Components already validated on our stack; only the decode-budget restriction + multi-query loop is new.
4. **docQA non-lossiness becomes an asset** (as in the milestone-11 reframe): full = retained ceiling;
   separations appear where the eviction family degrades at aggressive budgets.

### Slot check (novelty, verified 2026-07-14)
- No KV compression/selection method found evaluated on MMLongBench [2505.10610] 64–128K (consistent with our
  3 prior verifications; searched again today — SnapKV/H2O evals live on LongBench/RULER/∞-Bench).
- Nearest neighbors, all distinguishable: **HybridKV** [2604.05887] (Qwen2.5-VL, static-head text-prior prune +
  dynamic-head chunk retrieval; 11 SHORT-context benchmarks, single-query, no MMLongBench) — cite as co-family,
  it is the closest prior; **SinkRouter** [2604.16883] (decode-time sink-skip routing, LLaVA-1.5, speed-framed,
  accuracy-neutral); **MadaKV** [2506.15724] (modality-adaptive EVICTION, MileBench); **PureKV** [2510.25600]
  (prefill spatial-temporal pruning, video); **MEDA** [2502.17599] / LOOK-M [2406.18139] (multimodal eviction,
  MileBench-scale); KVzip is text-only. **Nobody has the multimodal multi-query 64–128K contest.** The novelty
  is NOT "dynamic selection exists" (Quest/HybridKV) — it is: (a) the first eviction-free multi-query inference
  method for long-context VLMs, (b) the first faithful eviction-family contest at MMLongBench scale, (c) the
  reuse-regime result KVzip proved matters, answered with retention instead of query-agnostic eviction.

### Method sketch (v1, training-free, ~1 week on our stack)
- Prefill doc once (chunked prefill, existing harness). Retain full KV. Memory: 128K tokens × ~36 layers ×
  8 KV-heads × 128 dim × K,V × bf16 ≈ **~19 GB** — fits beside the ~17 GB model on 96 GB. (If challenged on
  memory: ShadowKV-style CPU offload + top-k fetch is the documented escape; report both axes.)
- Per query: append question; question-token attention rows over retained cache = exact relevance scores
  (= our in-place qattn primitive); decode steps attend ONLY top-b KV (per KV-head, GQA-aggregated, eager
  attention hook — no kernels needed for the ACCURACY contest).
- **Exact-first methodology:** at eval scale, per-step exact top-k (q·K over 128K keys is one cheap matmul) =
  the UPPER ENVELOPE of the whole dynamic class. If exact top-k can't beat the eviction family, the class is
  dead — cleanest possible kill, zero kernel engineering. Only if it wins do we build the Quest-style page
  approximation (min/max key bounds) and measure the approximation gap + bandwidth story.

### Defined family + endpoints (pre-register before GPU)
- Family (one-prefill, budget-b): SnapKV-stale (compress on q1, answer q2..qk), H2O, FastV, LOOK-M,
  KVzip-style query-agnostic eviction (the honest strongest member — implement faithfully), random, trunc.
- References: full-fresh (ceiling), SnapKV-fresh (accuracy parity target at 1/k prefill compute).
- Budgets: **2.5% / 5% / 10%** (separation lives at aggressive budgets — Quest's lesson; at 10–20% on
  non-lossy docQA everything clusters at the ceiling).
- Endpoint: pooled paired-bootstrap LB95(ours − best-of-family) > 0 at ≥1 budget, with per-cell strata reported;
  AND ours ≥ SnapKV-fresh − 2pp (reuse costs ~nothing at ~1/k prefill compute). n ≥ 100 (doc,query) pairs
  per cell (8 q/doc × ~15–20 docs; power matters — see Lane A endpoint critique).

### Cheapest kill-gate (KG-PAQ, ~0.5–1 GPU-day)
Cells: mmlongdoc/longdocurl multi-query (reuse extracted data; ~15–20 docs × all their questions, 64K bucket
first). Arms: exact-top-k-ours, SnapKV-stale, H2O, random, trunc, full-fresh ref (KVzip port + LOOK-M/FastV
can join the confirmatory run; gate does not need them because SnapKV-stale is the family's best case).
**Gate:** exact-ours beats SnapKV-stale LB95>0 pooled at 5% budget → BUILD (add KVzip + remaining family +
128K + NIAH-counting stress cell). Exact-ours ≈ SnapKV-stale → the within-doc queries are too similar or
answers too short → RESCOPE (below). Prefill amortizes across queries → this gate is cheap by construction.

### Rescope ladder
1. Tie on docQA multi-query → move to **NIAH counting multi-needle** (dispersed evidence punishes eviction
   maximally; BM25's saturation is irrelevant under family framing — retrieval is a reference row).
2. Win only vs query-agnostic members, tie SnapKV-stale → MERGE with Lane A: one compression paper whose
   headline experiment is the multi-query regime (this is also Lane A's escape from its SnapKV-tie problem).
3. Tie everywhere → the multi-query experiment folds into Lane A's contest as an ablation; no separate paper;
   no further GPU beyond the gate.

### Over-optimism flags (explicit)
- **F-1 (highest):** the milestone-12 tie shape can recur — if within-doc questions are semantically similar
  or answers are ~5 tokens, per-query re-selection ≈ SnapKV-stale's one subset. Pre-register a query-diversity
  stratification (embedding dispersion of the doc's questions); the bet is on diverse-question docs.
- **F-2:** KVzip is the real opponent (query-agnostic, reuse-native, holds accuracy to ~70% eviction in text).
  Our room = aggressive budgets (≤10% retained) + multimodal (its reconstruction scoring is unvalidated on
  vision KV). If a faithful KVzip port holds at 5% on mmlongdoc, the accuracy edge may be thin. Do not strawman
  it; if it wins the family, the class claim dies honestly.
- **F-3 (framing):** eviction saves RESIDENT MEMORY; we save per-step attended KV (compute/bandwidth) while
  holding ~19 GB. Reviewers can reject "matched budget." Mitigation: state the axes explicitly; CPU-offload
  variant (ShadowKV precedent) for memory parity; report both.
- **F-4 (slot decay):** HybridKV/SinkRouter show the space moves monthly; re-verify the slot at build time and
  cite both as co-family. The multi-query regime + MMLongBench-scale is our moat, not "dynamic selection."
- **F-5:** short decode lengths mean per-STEP dynamics contribute ~nothing; the claim rests on per-QUERY
  re-selection. Any CoT-arm gains are a bonus, not the claim.

### Lane routing
**Lane A builds v1** (owns the eviction ports, harness, pinned data; the gate reuses its family arms — the two
efforts are the same panel run twice unless merged, so MERGE the runs). **Lane D's v2 hook:** if exact-top-k
shows a ranking gap vs an oracle-from-retained diagnostic, D trains the amortized scorer HEAD (frozen reader —
structurally immune to Finding 2; see §4 Lane D). C brokers and red-teams the result.

---
## 2. Runners-up considered and why not chosen
- **Cross-modal entity binding (the +26.4 finding).** MMLongBench [2505.10610] shows providing entity names
  improves VRAG (largest gain **Gemma3-27B +26.4 @128K**; "varying degrees" elsewhere) → the wall is
  cross-modal BINDING, not evidence delivery. Attractive (it would convert our "VRAG reader-wall" into
  headroom), but two kill risks: (a) the +26.4 is model-specific; our repeated experience is that published
  degradations don't replicate on native-long Qwen3-VL-8B (milestone 8); (b) **circularity** — automatic
  textualization needs a model that KNOWS the entity; if the 8B reader can't name the celebrity, its own
  caption can't either (the published gain used GOLD names = an oracle). Keep as a backup ONLY with a
  1-GPU-hour Stage-0: replicate the entity-substitution ORACLE on Qwen3-VL-8B VRAG (n≈50); kill if <+8pp.
- **Single-query Quest port to VLMs.** Novelty decays to "port of a known principle" (Quest is textbook now;
  HybridKV half-occupies it); and single-query is where milestone 12 says we tie SnapKV. The multi-query
  regime IS the fix — hence PAQ.
- **Amortized learned scorer-head as v1.** Finding-2-immune (reader frozen) but carries the HASTE F35 prior
  (a TRAINED query-aware head added no selection benefit over training-free) and milestone 12 (training-free
  already ≈ SnapKV). Only justified AFTER a measured ranking gap exists. Routed to D as v2.
- **Speculative decoding (TriForce/MagicDec-style) for VLMs.** Lossless → guaranteed "win," but throughput-only;
  fails the mandate's "genuine accuracy" clause.
- **Evidence-grounded verification decoding.** No crisp defined family (decoding baselines are a grab-bag);
  headroom cells are exactly the retrieval-solvable/reader-walled ones. Weak.

---
## 3. RED-TEAM — Lane A (QSELECT-KV compression contest): **REVISE**
1. **Novelty: "query-aware > query-agnostic" is a KNOWN text-side result** — Quest [2406.10774] (page-level
   query-aware vs H2O, passkey ~99% vs 0–10% at 1K budget) and SnapKV [2404.14469] itself established it;
   AttentionPredictor, AdaKV etc. pile on. Lane A's residual novelty = first faithful contest on MMLongBench
   64–128K multimodal (slot re-verified open today). That is a benchmark-transfer contribution — real but thin,
   and one review cycle from "SnapKV ported to VLMs works." **The escape is §1: adopt the multi-query regime as
   the headline** — it gives SnapKV-stale a structural reason to lose instead of a mechanistic tie.
2. **Family-definition landmine (strongest strawman vector).** FastV scores tokens with layer-2 attention that
   INCLUDES the instruction/question; LOOK-M's text-prior eviction uses text→image attention with the prompt
   present [2406.18139]. A reviewer can reclassify BOTH as partially query-aware → the "query-agnostic family"
   collapses to {H2O, random, trunc} → strawman verdict. Fix: define the family by REUSABILITY (query-specific
   vs query-reusable compression) or by mechanism (question-window-conditioned vs position-diluted accumulated
   attention), and pre-register each method's classification with citations.
3. **Faithfulness risks:** H2O's accumulated-attention statistic degrades under chunked prefill at 128K (most
   ports approximate with local windows — that IS the faithless-H2O accusation); FastV was designed for short
   visual contexts; LOOK-M's official code targets MileBench-scale. Requirement: each port must directionally
   reproduce its OWN paper's number on its own benchmark before entering our panel; SnapKV needs an
   observation-window sweep (a bad window = strawman co-family).
4. **Endpoint under-powered:** "LB95>0 per cell" at n≈40/cell needs ~+10pp true delta (binomial); "+4pp on ≥1
   cell" is ~2 items at n=40. Fix: n≥100/cell for headline cells, pooled paired-bootstrap with per-cell strata,
   and state whether "per cell" means ALL cells (brutal) or ≥1 (then the +4pp co-criterion does the work).
5. **Reasoning-text cell:** dense-RAG was +17pp in generous-budget published settings and we NEVER ran dense at
   fair budget there — run it as a reference row BEFORE that cell headlines; expect the Finding-1 exception may
   close.
**Single most important risk:** the contribution collapses to a SnapKV tie (milestone 12 already showed the
mechanistic tie). Without the multi-query regime or another differentiator (e.g., modality-balanced budget
allocation tested by image-token-fraction strata), this is a panel, not a method.

---
## 4. RED-TEAM — Lane B (audio span selection): **KILL as scoped** (rescope exists)
1. **The novelty is already published.** HeadRouter [2604.23717] is **query-conditioned** — it computes a
   position-agnostic QK probe of TEXT→AUDIO attention (text question tokens attending to audio tokens) plus
   entropy-based per-sample head routing; training-free; evaluated on **AudioMarathon** [2510.07293] with
   **Qwen2.5-Omni-3B/7B** (our exact benchmark + model); beats Random/FastV/DART/Frame; **exceeds vanilla at
   70% retention (101.8%/103.0%)**. So "query-conditioned audio span/token selection beats the query-agnostic
   pruning family on AudioMarathon at ≤9B" is, as stated, an existing paper's result. The earlier estimate that
   HeadRouter leaves "little room" UNDERSOLD the problem — it is not just a strong baseline, it is the same
   method class, query-conditioning included.
2. **AudioMarathon is not long-context in token terms:** 90–300 s audio → **2,250–7,500 audio tokens**
   [2510.07293]. No 64–128K analogue, no attention-dilution wall, weak efficiency motivation; the accuracy
   drops with duration are temporal-reasoning drops, not context-length collapse. The reader-wall question is
   almost moot: at 7.5K tokens the reader sees everything cheaply.
3. **Rescopes that could live:** (a) beat HeadRouter HEAD-TO-HEAD at aggressive retention (10%, where it holds
   only ~80.7% of vanilla on 3B) — a real but hard incumbent fight; (b) port PAQ's multi-query reuse regime to
   audio (k questions per recording, prefill-once — no incumbent found); (c) find genuinely long audio
   (>30 min → 50K+ tokens) where a length wall can exist. Any of these requires the audio analogue of the
   3-gate screen BEFORE building.
**Single most important risk:** burning GPU on a viability screen for a method class whose novelty was
published on the identical benchmark+model. Literature positioning must precede the screen, not follow it.

---
## 5. RED-TEAM — Lane D (training recipe): **REVISE**
1. **Distillation-at-scale is compute-dead on our rig.** MMProLong-style gains come from ~5B-token continued
   pretraining [2605.13831]; a 1-week single-96GB budget is 2–3 orders of magnitude short, and 128K-sequence
   training doesn't fit anyway (train ≤32K, eval long). Kill this twist on feasibility alone.
2. **Anti-forgetting curriculum is the direct answer to Finding 2 — but the GAIN side is the trap.** The C6
   kills used narrow single-cell data, zero replay; MMProLong's ablations say balanced-length + retrieval-heavy
   + instruction-formatted long data preserves short-context ability. A ~50–100M-token high-rank-LoRA recipe
   with replay plausibly avoids held-out damage. But Qwen3-VL-8B is NATIVE-long: the headroom MMProLong
   exploited on Qwen2.5-VL (+7.1 long-doc VQA) may not exist on our base, and at 1–2% of their token budget the
   expected gain over the FROZEN base rounds toward zero. "Beats naive-SFT" alone = beating a strawman we
   built (naive-SFT is known-harmful per Finding 2).
3. **The amortized compression/scorer head is the only Finding-2-IMMUNE twist** (new module, reader frozen —
   held-out degradation of the base is structurally impossible; worst case the head is useless). Its priors:
   HASTE F35 (trained query-aware head added nothing over training-free) + milestone 12 (training-free ≈
   SnapKV). Therefore: train it ONLY against a MEASURED gap — i.e., after PAQ's kill-gate, if exact-top-k
   selection shows a ranking gap vs the oracle-from-retained diagnostic, the head has a defined target and a
   defined family (training-free compressors at matched budget). Sequencing: D's v2, not v1.
**Single most important risk:** no trainable headroom on a native-long 8B at feasible token budgets — D must
gate on MEASURED frozen-base headroom per target cell (we already have most of these numbers: docQA ~0
headroom; counting/reasoning walls are mechanism/retrieval-shaped, not capacity-shaped) BEFORE any training run.

---
## 6. Sources
- Quest: Query-Aware Sparsity (MIT-Han-Lab, ICML'24) — arxiv.org/abs/2406.10774
- KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction — arxiv.org/abs/2505.23416
- SnapKV — arxiv.org/abs/2404.14469
- MMLongBench (entity-substitution +26.4 Gemma3-27B@128K; cross-modality retrieval bottleneck) — arxiv.org/abs/2505.10610
- MMLongBench-Doc (1,091 q / 135 docs, 33.7% cross-page, 20.6% unanswerable) — arxiv.org/abs/2407.01523
- LongDocURL (2,325 QAs / 396 docs) — arxiv.org/abs/2412.18424
- HeadRouter: Dynamic Head-Weight Routing for Task-Adaptive Audio Token Pruning — arxiv.org/abs/2604.23717
- AudioMarathon (90–300 s → 2,250–7,500 audio tokens) — arxiv.org/abs/2510.07293
- MMProLong / Training Long-Context VLMs Effectively (5B-token recipe, ablations) — arxiv.org/abs/2605.13831
- HybridKV (static-prune + dynamic chunk retrieval, Qwen2.5-VL, short-context) — arxiv.org/abs/2604.05887
- SinkRouter (decode-time routing, LLaVA, speed-framed) — arxiv.org/abs/2604.16883
- MadaKV (modality-adaptive eviction, MileBench) — arxiv.org/abs/2506.15724
- PureKV (prefill spatial-temporal pruning, video) — arxiv.org/abs/2510.25600
- LOOK-M (text-prior eviction + merging) — arxiv.org/abs/2406.18139 · MEDA — arxiv.org/abs/2502.17599
