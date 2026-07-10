# Cache-then-search for multimodal long context — M8 "ICEBERG": recallable KV-cache retrieval for audio-visual LMs (2026-07-10)

*Research direction report requested 2026-07-09: "can the KV-cache + query-time-search approach of arXiv
2604.10539 be applied to audio and visual LMs, is it feasible, and is it different from our current research?"
Sources: a full deep-read of the inspiration paper (IceCache), a 9-lane 2025–2026 literature sweep with live
web/HF/GitHub verification (all load-bearing claims tagged [WEB-VERIFIED] = checked against the live page on
2026-07-09, or [PAPER] = read from abstract/paper, engineer re-verifies before freezing anything), an
adversarial novelty red-team, a feasibility red-team against the fenhabbanis rig, and a coverage scan of both
wikis (`based-wiki`, `haste-wiki`). Complements the two existing BASED-MM research docs (D1–D6 ranked
directions, 2026-07-08; M1–M7 novel proposals, 2026-07-09). Nothing here is committed to run; §8 gives the
recommendation and next actions.*

---

## §0 Executive summary (the bottom line first)

**Short answers to the three questions asked:**

1. **Can cache-then-search be applied to audio and visual LMs?** Yes — and for *video alone* it already has
   been, thoroughly. ReKV (ICLR 2025) is exactly "encode the stream once, offload the full KV cache, retrieve
   query-relevant KV at question time" for video LLMs, training-free, with live code, and it has at least
   eight published successors through CVPR/AAAI/ACL/HPCA 2026. **A "cache-retrieval for video" paper is no
   longer novel.** But for **audio** and for **joint audio-visual caches** the slot is verified empty as of
   2026-07-09: every audio/AV KV-cache paper found (AudioKV, AccKV, OmniMem) is *eviction/compression* —
   discarded state is gone forever — and every *retrieval* paper is vision-only. "KV-cache retrieval for
   long-audio LALMs" and "cross-modal retrieval over a joint AV cache" are both unclaimed.

2. **Is it different from our current research?** Yes, structurally, on three axes no existing BASED direction
   occupies: **(a) lossless** — nothing is evicted; the full KV survives on CPU, so a second question about a
   region the first question ignored still has its evidence (D2 QUERY-KEEP evicts; the discarded KV is
   unrecoverable); **(b) no re-encoding** — retrieval reloads *already-computed* attention states per query
   (D3/M3/M7 zoom variants re-encode raw media through the model per question); **(c) amortization** — one
   expensive prefill of an hour-long AV stream serves many questions at a few percent of full-attention cost
   each. §6 has the full contrast table; it also composes with M4 (the budget allocator) and D1/M1 (counting).

3. **Is it feasible on our rig?** Yes, with two honest constraints the proposal is built around. First,
   Qwen2.5-Omni's trained context is 32,768 positions and its TMRoPE clock burns 25 temporal ids/second —
   ~2–4 minutes of AV natively, ~8–17 minutes with YaRN — so the MVP claims live at ≤128K tokens and
   hour-scale is a position-remapping *experiment*, not a promise. Second, at ≤128K the 96 GB card doesn't
   actually need CPU offload for memory — so the headline is **not** "we saved memory"; it is the science
   (below) plus multi-query serving economics. The engineering itself is a small build now: HuggingFace
   transformers v5's Cache API gives exactly the per-layer hooks needed, and Qwen2.5-Omni's modeling code has
   a single cache call site [WEB-VERIFIED from source].

**The proposal (M8 — ICEBERG).** A training-free, recallable, query-searchable KV cache for a released ≤9B
omni model (Qwen2.5-Omni-3B/7B): exact chunked prefill of the AV stream → modality-pure 16-token pages with
per-(layer, KV-head) representatives → full cache offloaded to pinned CPU memory → per *question*, score pages
against the question's query vectors under **cross-modally adaptive budgets**, with a **coverage-guaranteed
hybrid of top-k and stratified sampling** for dispersed-evidence (counting/aggregation) queries → gather the
working set to GPU in one bulk transfer → decode at full speed; snapshot/rollback gives encode-once-answer-many.
The name: the GPU sees the tip; the mass of the cache sits below the waterline on CPU; nothing melts.

**Why this can beat baselines — the two scientific headlines (per the adversarial red-team, these carry the
paper; the system alone does not):**

- **Headline 1 — the first attention-concentration census and accuracy-vs-budget curves for audio and
  interleaved AV KV.** The entire text cache-retrieval family rests on one measured fact — decode attention
  concentrates on a tiny query-dependent subset (top-1% of tokens ≈ 89% of attention mass; <5% of heads carry
  retrieval) — and that fact has been re-measured for images (5–10% of heads) and video prefill (5.78% of
  weights for 95% mass, ~3.2× denser than text's 1.79%) but **never for audio tokens, anywhere**
  [WEB-VERIFIED absence]. The nearest audio work (AudioKV) reports no percentages and tests nothing below 40%
  retention, vs the 1–5% budgets that work in text/video. This census is cheap (~1 GPU-day), is the
  load-bearing feasibility gate for the whole method, and is citable even alone.
- **Headline 2 — the first recallable-vs-evicted head-to-head in any multimodal setting, and the
  dispersed-evidence fix.** MagicPIG proved on text that *oracle* top-k selection collapses on aggregation
  tasks (common-words counting ~20% vs ~90% full attention) and sampling fixes it; ReKV's own table shows the
  video analogue nobody diagnosed (MLVU-Count barely moves, 32.0→36.9, while retrieval-friendly tasks jump).
  Counting is BASED's home battleground; a temporal-stratified sampling retriever with an unbiasedness
  argument (§4.2.4) attacks it with a mechanism family entirely distinct from D1/M1's trained
  perception+aggregation — and they compose.

**The one-sentence verdict:** GO as a *measurement-first* method paper — "lossless, recallable KV-cache
retrieval for audio-visual LLMs" on Qwen2.5-Omni, headline = the AV attention census + budget curves + the
recallable-vs-evicted and coverage-vs-top-k results, system = the delivery vehicle; sequence the work so the
measurements ship standalone if the system race is lost (the scoop window is ~6 months: the OmniMem/ByteDance
group and the StreamKV/MuKV/LiveVLM pipeline groups are each one step away).

---

## §1 The inspiration paper, deep-read: IceCache (arXiv 2604.10539)

*All mechanism and numbers below [WEB-VERIFIED] from the arXiv HTML full text, the live GitHub repo, and the
project page on 2026-07-09.*

**What it is.** IceCache (Mao, Wang, Ester, Li — SFU + Harvard; ICLR 2026 per the project page) is a
CPU-offloading KV-cache system for **text-only** LLMs. Setting: the full KV cache is offloaded to CPU RAM;
only *sink pages* (sequence start) and *recent-window pages* stay GPU-resident (repo example: 2 sink + 2
window pages of 16 tokens each). Everything in between is fetched on demand, per decode step, by an
approximate-nearest-neighbor (ANN) search.

**The mechanism, in five pieces:**

1. **Per-head key indexing via a MIPS→NN reduction.** Attention scoring is maximum-inner-product search
   (find keys maximizing q·k). IceCache converts it to Euclidean nearest-neighbor with the classic asymmetric
   transforms: augment each key as `T_K(k) = [k/c ; sqrt(1 − ||k||²/c²)]` and each query as
   `T_Q(q) = [q/||q|| ; 0]`, with `c ≥ max_j ||k_j||`. Then `argmax_j q·k_j = argmin_j ||T_Q(q) − T_K(k_j)||`
   — inner-product ranking becomes distance ranking, which ANN structures handle.
2. **M-DCI: a hierarchical, dynamically updatable index.** Keys live (per attention/KV head) in a
   Multi-level Dynamic Continuous Indexing tree — skip-list-style random promotion (each token draws its
   level geometrically with ratio r < 1), a promoted point's children are its approximate nearest neighbors
   below, so the tree's leaves form semantically coherent clusters. Search uses random-projection indices
   ranked by *distance lower bounds* through a priority queue — i.e., approximation control, not a centroid
   heuristic.
3. **The signature move — semantic clusters ARE the memory pages.** Each leaf node maps 1:1 to a physical
   PagedAttention-style page (s = 16 tokens). Pages therefore contain semantically similar tokens rather than
   token-order neighbors. This is their stated fix for Quest/ArkVale, where "tokens that are semantically
   relevant to a given query may be scattered across multiple pages": one page hit delivers a page *full* of
   relevant tokens, so retrieval precision couples directly to PCIe transfer efficiency.
4. **Decode-time selection + bulk transfer.** Per decode step, each head's query runs a prioritized-DCI
   search returning that head's top-k pages (GQA: query heads sharing a KV head union their selections);
   selected non-contiguous CPU pages are gathered into one contiguous buffer and moved in a **single** PCIe
   transfer; sparse attention runs over sink + window + fetched pages.
5. **Incremental insertion (the long-generation differentiator).** When a window page is evicted GPU→CPU
   during generation, each token is inserted into the tree individually (draw a level, 1-NN to find a parent,
   attach) — no global re-clustering, ever. This is why it holds up on long-*generation* tasks (GSM8K CoT,
   LongGenBench) where prefill-frozen selectors go stale.

**Headline numbers.** LongBench (16 tasks, Llama-3.1-8B-Instruct, 256-token budget): IceCache 49.0 vs full
49.5 (99%) vs oracle top-k 49.8; baselines at the same budget: PQCache 47.3, OmniKV 46.3, MagicPIG 44.6,
ArkVale 42.8, SnapKV 40.8, StreamingLLM 33.5. IceCache at budget **64** (47.8) beats PQCache at budget 256 —
the "25% of the budget" claim. RULER 150–250K on Qwen3-4B at budget 256: needle tasks at parity with full.
Latency at 36K: TPOT 0.11 s, of which the DCI query itself is 0.05 s (the dominant cost); a "reuse" variant
(query the index every 3 layers, reuse selections between — the OmniKV trick) gets 0.06 s at −1.3 LongBench
points.

**What IceCache teaches BASED (transferable lessons):**
- **Index fidelity is where small-budget accuracy comes from.** The IceCache-vs-PQCache comparison isolates
  it: quantized centroid scoring (PQ) loses ~1.7 points *and* is slower than exact-key ANN with lower-bound
  search. The ArkVale comparison isolates the page-construction axis: ArkVale has recallable pages and
  query-aware digests, yet loses 6.2 points at matched budget because its pages are built in **token order**
  — semantic page construction is the load-bearing difference.
- **Insert-on-evict** is what keeps long generation healthy — relevant if AV models must generate long
  transcripts/descriptions rather than short MCQ answers.
- **A caution for us:** per-head ANN queries dominate decode latency, and the repo README requires ≥64 CPU
  threads or TTFT degrades (CPU-side index build is the prefill bottleneck). fenhabbanis has 24 CPU threads
  [WEB-VERIFIED locally] — §5 concludes: **do not build on the IceCache codebase**; build the index on GPU
  and treat IceCache as design reference + text-side citation.

**What IceCache does NOT do** [WEB-VERIFIED via full-text search]: no audio, no video, no image — the word
"multimodal" does not appear in mechanism or experiments; no multi-query/cross-request reuse (the index is
built per sequence and discarded); no streaming ingest (dense full-attention prefill); batch-size 1; and —
notably — it never cites ClusterKV, Squeezed Attention, RetroInfer, ShadowKV, or InfLLM, its five nearest
neighbors. That an ICLR 2026 paper shipped without those comparisons says the subfield is fragmented and
fast-moving — good news for a well-positioned multimodal entry, and a warning to not treat any single paper's
related-work section as the map.

---

## §2 The literature map (what exists, verified 2026-07-09)

Definitions used throughout, so nothing is left implicit:

> **KV cache** — at every layer, attention computes key and value vectors for each token; during
> autoregressive decode these are cached so each new token only computes its own q/k/v and attends over the
> stored keys/values. The cache grows linearly with context (§4.4 does the exact bytes for Qwen2.5-Omni).
> **Prefill** = the one-time pass encoding the input context (quadratic in length); **decode** = the
> per-output-token loop (each step reads the whole cache — this is the memory-bandwidth bottleneck).
> **Eviction** (SnapKV/TOVA/H2O/StreamingLLM) permanently discards cache entries to fit a budget — lossy and
> irreversible. **Cache-then-search / retrieval** keeps *everything* (GPU or offloaded to CPU/disk) and
> selects a query-relevant subset to attend to per step or per question — lossless with respect to stored
> state. **Page/block** = a contiguous group of cached tokens treated as the unit of scoring and transfer.
> **GQA** = grouped-query attention; several query heads share one KV head (Qwen2.5-Omni-7B: 28 query heads,
> 4 KV heads). **(T)M-RoPE** = (time-aligned) multimodal rotary position embeddings — §2.5.

### 2.1 Text: a mature, crowded, three-generation family

**Generation 1 — training-free selection over a retained cache, representative-based:**
- **Quest** (ICML'24): 16-token token-order pages; per page store elementwise min/max key vectors; per decode
  step score pages by the upper bound `Σ_d max(q_d·m_d, q_d·M_d)`; attend to top-K pages. Up to 7.03× lower
  attention latency. Pages keep **original positions**; needs a model already trained for the target length.
- **InfLLM** (NeurIPS'24): CPU-offloaded memory units with representative-token landmarks; assigns **all
  distant tokens the same position** (distance capped at the local window) — that trick buys 1024K
  extrapolation, at the cost of erasing distant temporal ordering.
- **ArkVale** (NeurIPS'24): recallable pages with bounding-sphere digests — the proof that *recallability*
  beats pure eviction; but token-order pages lose 6.2 points to IceCache's semantic pages at budget 256.
- **ShadowKV**: rank-160 SVD of the **pre-RoPE** key cache on GPU (keys are empirically low-rank before
  rotation) + values offloaded; 6× compression, up to 3.04× throughput.
- SparQ, TokenSelect, FIER (1-bit key sketches), LServe, OmniKV (filter layers) fill out the lane.

**Generation 2 — the ANN/clustering "KV cache as a vector database" family (IceCache's home):**
- **RetrievalAttention** (NeurIPS'25, MSR): per-head graph ANN over CPU keys; names the **query–key OOD
  problem** (queries are >10× farther from keys than keys are from each other, so key-to-key KNN graphs fail
  — they bridge prefill queries to their true top-k keys). *The* concentration measurement: dynamic
  top-1000-of-100K selection recovers **89%** of attention mass (static selection: 71%). RULER@128K 84.7 vs
  full 86.5, on a single RTX 4090.
- **PQCache** (SIGMOD'25): product-quantized keys, clustering overlapped with prefill; +3.9% over selective
  baselines at 1/10 budget.
- **ClusterKV** (DAC'25): per-head cosine k-means over keys, cluster-granular recall, re-cluster every 320
  decode steps; LongBench@1024 budget 48.34 vs Quest 43.23 (full 49.01). Also the fragmentation measurement
  that motivates semantic paging: Quest's 16-token positional pages contain only **1–2 truly important tokens
  each**.
- **Squeezed Attention** (ACL'25): the **fixed-context/amortized** variant — offline k-means over a known
  long prefix, hierarchical centroid lookup (logarithmic in context length), reused across requests; 3.1×
  budget reduction at no loss. This is the right template for "an indexed media library queried repeatedly."
- **MagicPIG** (ICLR'25 Spotlight): the anti-top-k paper — top-20% of tokens covers only 70–80% of attention
  mass at 16K, and **oracle top-k collapses on aggregation tasks** (common-word extraction ~20 vs ~90 full);
  fix = self-normalized importance **sampling** with LSH proposals; at ~2% cost, CWE 78 vs top-k's 20.
- **RetroInfer** (VLDB'26, MSR): the systems SOTA — "wave index" (segmented clustering at prefill), tripartite
  attention (exact head/steady zones + retrieved clusters + **centroid-estimated remainder**, so non-fetched
  clusters still contribute), accuracy-*bounded* estimation; up to 4.4×/12.2× throughput at full-attention
  accuracy.
- **Tactic**: replaces fixed budgets with a target **cumulative attention mass** — sparsity varies wildly by
  head/layer/query token, so it scores the top 1–2% exactly, fits the score-vs-rank tail with `y = a/x + b`,
  and cuts where the target mass is reached. Measured: ~1,975 tokens reach 90% cumulative mass on
  Llama-3.1-8B at long context. (No code — reimplementation space.)
- **vAttention** (ICLR'26): first **(ε, δ)-verified** sparse attention, unifying top-k (good when
  concentrated) with sampling (good when flat) under a user-specified guarantee; +4.5 on RULER-HARD, 20×
  sparsity. **EM-LLM** (ICLR'25): surprise-segmented episodic events + contiguity-buffer retrieval, 10M
  tokens. 2026 wave: **CTkvr** (query-centroid inverted files, index build 50–10,000× faster than
  k-means/HNSW), **ParisKV** (ICML'26 — names decode-time **key drift**; 17× vs MagicPIG), **FreeKV**
  (speculative retrieval off the critical path, 13×), **HashAttention** (learned 32-bit Hamming codes),
  **A2ATS** (windowed RoPE + query-aware VQ — the RoPE-entanglement fix for indexing).
- Natively-trained selection (NSA, MoBA, SeerAttention, InfLLM-V2, DeepSeek-V3.2's DSA "lightning indexer")
  now ships in production open models — but requires training; out of scope for a training-free wrapper and
  cited as the trained pole.

**Where the text lane leaves us:** every index type is taken *on text* (graph, PQ, k-means, LSH, hashes,
query-centroid, skip-list-DCI). The open flank is **modality, not mechanism** — none of these representative
structures (min-max bounds, bounding volumes, low-rank pre-RoPE keys, drift-robust centroids) has ever been
evaluated on video or audio KV [WEB-VERIFIED absence, three independent lanes].

### 2.2 Video: cache-retrieval already exists — know it cold before claiming anything

The critical taxonomy (each work classified by what it retrieves from):
**(a) the LLM's KV cache at decode/question time** (true cache-then-search) vs **(b) a pre-LLM visual-feature
memory bank** (MovieChat, MA-LMM, Flash-VStream, VideoStreaming — lossy summaries, usually trained) vs
**(c) raw frames/captions/transcripts** (Video-RAG — retrieval over *generated text*, the cascaded pole).

The (a)-family, in publication order:

| Work | Venue | Mechanism (one line) | Key numbers | Code |
|---|---|---|---|---|
| **ReKV** (2503.00540) | ICLR'25 | THE anchor: sliding-window encode (15K local), offload ALL out-of-window KV to RAM/disk; per question retrieve top-r frames per layer — internal mode: frame rep = mean of its key vectors, question rep = mean query vector, cosine, **per layer independently**; positions of retrieved KV discarded, re-packed contiguously | LLaVA-OV-7B: MLVU 64.7→68.5, QAEgo4D 52.8→56.0 (retrieval recall 70.5 vs 6.1 uniform; **oracle 64.4** — retrieval recall is the binding constraint), RVS-Movie 43.0→54.4; r=64 ≈ **3.6% budget beats full attention**; 18.8 GB/h cache @7B; **MLVU-Count 32.0→36.9 — aggregation barely moves** | LIVE, 121★ [WEB-VERIFIED] |
| **LiveVLM** (2505.15269) | DAC'26 | Vision-sink bucketing (online compression) + **PaR**: 16-token pages, mean-key reps, positions **stripped during scoring**, re-injected after | StreamingBench 63.10 vs ReKV 57.20; 1.73× faster than ReKV | LIVE [WEB-VERIFIED] |
| **StreamKV** (2511.07278) | AAAI'26 | Semantic segments (adjacent-frame-similarity boundaries) + summary vectors; unified layer-adaptive retrieval AND compression | 58.89 vs ReKV 57.32 @60% compression | **placeholder repo** — "code coming soon" [WEB-VERIFIED] |
| **MemStream** (2602.18434) | ICML'26 claim | Training-free MoE retriever: internal (ReKV-style) + external (CLIP) fused by reciprocal-rank fusion, on Qwen2.5-VL-7B | **+8.0 CG-Bench, +8.5 LVBench over ReKV** — the strongest published deltas | unconfirmed |
| **HERMES** (2601.14724) | ACL'26 | KV cache reorganized as hierarchical memory; zero query-time auxiliary compute | 10× TTFT, +11.4% streaming | unverified |
| **MuKV** (2605.22269) | CVPR'26 | Patch/frame/segment multi-granularity + semi-hierarchical retrieval | abstract-level | unverified |
| **CacheFlow** (2511.13644) | preprint | GRU-learned block summaries as the retrieval index | 87% fewer tokens | unverified |
| **StreamingTOM** (2510.18269) | CVPR'26 | 4-bit quantized KV groups, retrieved + dequantized on demand | 15.7× cache compression | unverified |
| **V-Rex** (2512.12284) | HPCA'26 | **Temporal+spatial token CLUSTERING retrieval, per decode step** — but as an ASIC co-design | 1.9–19.7× vs Jetson | no code (hardware) |

Adjacent: **Video-XL-2** (trained bi-level KV decoding — dense vs sparse reload per chunk by task relevance);
**InfiniPot-V / StreamMem** (query-agnostic compression — the "forward-only" pole retrieval argues against);
**StreamingVLM** (MIT-Han: sink+window shaping via SFT — deliberate forgetting); **video-SALMONN S**
(ByteDance: test-time-training *parametric* memory, 3h+ AV — memory in weights, not searchable, trained);
**VLMaxxing** (2605.03351: validation-gated state reuse across follow-up queries on frozen Qwen2.5-VL-7B,
14.9–35.9× follow-up latency — the only work measuring multi-query economics, and it has no retrieval index);
**Kamera** (2606.23581: exact RoPE re-rotation of multimodal KV as SGLang infrastructure — mechanism, not
policy; no audio).

**Every single row above is vision-only.** StreamKV even says it in print: "most existing Video-LLMs cannot
directly process audio; they instead infer visual scenes based on textual descriptions" [WEB-VERIFIED from
its HTML]. That sentence is the door M8 walks through.

### 2.3 Audio and joint AV: the verified-empty slot

**Lane verdict [WEB-VERIFIED across ~10 query phrasings + live repo checks]: KV-cache retrieval
(retain-everything, offload, query-time lookup) has NEVER been applied to an audio LALM or to a joint AV
cache as of 2026-07-09.** What exists instead:

- **AudioKV** (2604.06694, ACM-MM'26 track): the only audio-specific KV paper — pure **eviction**. Finds
  audio-critical heads (WhisperX-aligned hit ratios on ASR) and allocates per-head budgets; adds Spectral
  Score Smoothing (FFT low-pass on importance curves) because text-style per-token top-k "shreds" temporally
  continuous acoustic spans → repetition collapse. 40% retention costs only 0.45% on Qwen3-Omni-30B —
  but reports **no head percentages, no concentration census, nothing below 40% retention**, ASR-regime only.
  Code unreleased. This paper is simultaneously our motivation gift (eviction breaks audio; temporal
  continuity is real) and our baseline family.
- **AccKV** (2511.11106): AV **eviction** — layer-adaptive modality focusing (higher layers attend video),
  cross-modal calibration before eviction. Documents the layer-dependent modality imbalance our scorer must
  handle.
- **OmniMem** (2606.07577, ByteDance SALMONN group): the closest AV work — streaming KV **compression** on
  Qwen2.5-Omni-7B and video-SALMONN 2+ with modality-aware separate budgets (visual tokens outnumber audio
  30–40×) and perturbation-aware retention; +2–4% over training-free baselines at equal budgets on
  VideoMME-Long/LVBench/LVOmniBench. **Forward-only: once evicted, gone; no query-time lookup.** This group
  is one step from our claim and owns the benchmark — the main scoop threat.
- **OmniZip** (2511.14582, CVPR'26): audio-*guided* video token pruning (audio saliency steers which video
  tokens to drop) — pre-LLM, lossy; but its repo is live with Qwen2.5-Omni hooks — useful engineering crib.
- **PlanRAG-Audio** (ACL'26 Findings) / **LA-RAG** (2602.14612): long-audio QA via retrieval of **raw audio
  segments or SQL event records, then re-encoding** — the audio analogues of Video-RAG. LA-RAG answers 24h
  IoT audio at 76.9% with <0.6 s latency — this is the cascaded baseline our method must beat *or scope
  against* (its fixed event vocabulary is lossy exactly where paralinguistics/cross-modal binding live).
- **Qwen2.5-Omni's own streaming stack** [WEB-VERIFIED tech report]: 2-second block attention with a
  2-back/1-ahead lookback — a fixed sliding window. Information outside it is simply unreachable. The
  deployed substrate's native long-audio handling is the weakest possible baseline for distant recall.
- **VoiceGiraffe** (hour-scale audio benchmark, 2605.27976): explicitly names "long-range memory persistence"
  as the field's unsolved bottleneck — the problem statement, from a benchmark we didn't build.

### 2.4 The evidence base: does the core premise hold off-text?

The premise every cache-retrieval method needs: *decode-time attention mass concentrates on a small,
query-dependent subset of context tokens.* Status per modality:

| Modality | Concentration measured? | The numbers | Query-dependence control? |
|---|---|---|---|
| Text | YES (mature) | top-1% dynamic ≈ 89% of mass (RetrievalAttention); ~2K tokens = 90% cumulative (Tactic); <5% of heads are retrieval heads, masking top-20 drops NIAH 94.7→63.6 (Wu 2404.15574); BUT top-20% = only 70–80% of mass at 16K and oracle top-k fails aggregation (MagicPIG) | YES (dynamic ≫ static; sink pathology known) |
| Images/docs | YES (2026) | ρ₀.₅ = 4.4–10.2% of heads carry 50% of calibrated retrieval mass; masking top-5% collapses MMLongBench-Doc 48.2→5.7 (MMRetHead 2605.27243, code live); <5% "visual heads" (SparseMM ICCV'25); ~30 CoRe heads, top-5 masking 45.3→27.0 (2606.05843) | YES — **null-question calibration** (subtract S_h under q="N/A") isolates query-driven mass; image heads are less sparse and less length-stable than text heads |
| Video (prefill) | YES | 5.78% of attention weights recover 95% of mass at 128K — **~3.2× denser than text's 1.79%**; grid patterns from spatiotemporal locality; sparse indices are request-specific (MMInference, ICML'25) | Partially (indices don't transfer across requests) |
| Video (decode) | Indirect only | ReKV at ~3.6% budget *beats* full attention (+3.8 MLVU) — the strongest existence proof; no direct census | No wrong-query control published |
| **Audio** | **NO — nothing** | AudioKV: "a small subset of heads" (a figure, no numbers); nothing below 40% retention; no % -of-mass census anywhere [WEB-VERIFIED absence] | **None** — no null-question or wrong-query control ever run on audio attention |

Two measured caveats that shape the method:
1. **Attention sinks lie.** Visual sink tokens receive persistently high attention yet masking them is
   harmless (massive activations in fixed hidden dims; ICLR'25 2503.03321) — raw attention-mass top-k wastes
   budget on them. Fix: calibrated scoring (null-question subtraction à la MMRetHead) and/or value-norm
   weighting. **No audio-sink analysis exists — part of our census.**
2. **The aggregation failure is structural, visible, and undiagnosed in video.** MagicPIG (text): oracle
   top-k CWE ≈ 20 vs 90. ReKV (video): Count 32.0→36.9 while retrieval tasks jump ~4–11 points. Nobody has
   connected these; no multimodal work proposes a coverage-aware retrieval objective [WEB-VERIFIED absence].

### 2.5 Positions: the M-RoPE/TMRoPE wrinkle nobody has solved

The substrate detail that makes naive porting wrong, spelled out:

- **RoPE** rotates each query/key by an angle proportional to its position; attention then depends only on
  the *relative* offset. **M-RoPE** (Qwen2-VL/2.5-VL) splits the rotary dimensions into (temporal, height,
  width) sections — config `mrope_section: [16, 24, 24]` — text advances all three equally; video frames
  advance the temporal axis; Qwen2.5-VL aligns temporal ids to **absolute time**. **TMRoPE** (Qwen2.5-Omni)
  time-aligns audio and video: **one temporal id per 40 ms (25 ids/s)**; audio and video tokens are
  interleaved in **2-second chunks** (vision first, audio second per chunk); text after media resumes from
  the max id [WEB-VERIFIED config + tech report].
- Consequences: (i) an hour of media consumes ~90,000 temporal ids against `max_position_embeddings = 32768`
  — the trained-context ceiling, independent of token thrift; (ii) any 16-token page of interleaved AV mixes
  modalities *and* rotary phase patterns; (iii) retrieved-subset positioning has three published policies,
  all from text/video-1D: **keep original positions** (Quest — exact but no extrapolation), **cap all distant
  distances** (InfLLM — extrapolates but erases temporal order), **discard and re-pack contiguously**
  (ReKV/StreamingLLM — ReKV showed this *beats* keeping originals in video, but it destroys exactly the
  absolute-time signal Qwen2.5-VL/Omni were trained to exploit for temporal grounding and AV sync).
  LiveVLM's PaR (strip for scoring, re-inject for generation) is a fourth data point, and **Kamera**
  (2606.23581) ships exact re-rotation as infrastructure (no audio, no selection policy).
- **Known-broken detail we inherit and must fix:** ReKV's frame representatives are means of **post-RoPE**
  keys — and 2025–26 work (EliteKV/MemRoPE line) states plainly that averaging RoPE'd keys mixes incompatible
  rotary phases (rotation does not distribute over addition). Phase-corrected or pre-RoPE representatives for
  M-RoPE caches exist nowhere [one unconfirmed "RotaryDelta" search snippet — FLAG: pin down before any
  novelty sentence about re-rotation].
- **What survives as ours:** M-RoPE-aware retrieval *scoring* (how multi-axis phases loosen min-max bounds
  and corrupt mean-key representatives — unmeasured), and TMRoPE handling for time-interleaved audio —
  including the constraint that co-temporal audio+video pages should be retrieved and re-positioned
  **jointly** to preserve 40 ms-granularity AV synchrony inside retrieved windows. Component-sized, not a
  paper (red-team verdict) — but it materially strengthens one.

### 2.6 Multi-query serving (the economics backdrop)

vLLM v1 automatic prefix caching hashes multimodal inputs (`mm_hash` in the block key) and SGLang
RadixAttention keys image hashes into its radix tree [WEB-VERIFIED docs]; Gemini's context caching documents
literally our use case ("ask multiple different questions about the same cached video") [WEB-VERIFIED]. Why
multi-query-over-one-video is *exactly* free for the context part: causal attention means every media token's
K/V depend only on earlier tokens, so a question appended after the media leaves the media KV bit-identical —
per-question cost is prefilling the short question + decode. **But all of these are whole-cache prefix
caches: every question still attends over ALL media KV**, so per-question attention and HBM cost scale with
media length. Beyond-prefix reuse (CacheBlend EuroSys'25 best paper, EPIC ICML'25, MEPIC, LazyAttention
ICML'26 — deferred/kernel-fused RoPE; MPIC for images) is text/image-only. **SCBench** (ICLR'25, text)
defines the shared-context multi-request evaluation protocol and finds sub-O(n)-memory methods collapse in
multi-turn use — the protocol our AV serving argument ports (no AV analogue exists [WEB-VERIFIED absence]).
VLMaxxing measured 14.9–35.9× follow-up-latency savings on video — with no index and no audio. The rigorous
accuracy-vs-cost-vs-#queries protocol for AV media is ours to define — as one strong *figure*, not the
headline (red-team verdict (d)).

---

## §3 Novelty: what survives adversarial review

An adversarial red-team attacked seven candidate deltas against the full sweep (spot-checking the
load-bearing threat papers first-hand). Verdicts:

| # | Candidate delta | Verdict | Nearest prior art & the surviving core |
|---|---|---|---|
| (a) | KV-cache retrieval for long-audio LALMs | **SURVIVES (thinly)** | ReKV is the mechanism blueprint (video-only, verified); AudioKV/AccKV/OmniMem are all eviction. Survives as a "first," but a reviewer will call it a ReKV port unless the audio-specific content is substantive: the missing concentration census, AudioKV's own finding that text heuristics fail on audio, the absent budget-sweep protocol. Two caveats: internal near-collision with **D2 QUERY-KEEP** (same substrate; only earns distinctness if recallable-vs-evicted at matched budget IS the point and D2 leaves headroom), and LA-RAG's cheap event-index pipeline must be beaten or scoped against. |
| (b) | **Joint AV cache with cross-modal retrieval under one budget** | **SURVIVES (strongest external delta)** | OmniMem/AccKV = modality-aware *eviction*, query-agnostic; ReKV = retrieval, zero audio. No system retrieves query-relevant KV from a joint AV cache. OmniMem's own findings (layer-dependent modality imbalance, 30–40× token asymmetry) prove uniform text-style selection is wrong — the cross-modal allocator is a real technical question. Attacks to survive: "why retrieve audio KV at all when audio is ~3% of the joint cache?" (do the arithmetic before the reviewer does — §4.4); highest scoop risk (ByteDance/OmniMem group); TMRoPE interleaving makes naive pages modality-mixed (the fix is the contribution, and unbudgeted engineering). |
| (c) | Semantic/temporal clustering index over multimodal KV vs flat blocks | **WEAKENED → component** | Dead as a video headline: V-Rex (per-step clustering, ASIC), MuKV (semi-hierarchical), HERMES, CacheFlow, StreamKV occupy "better-than-flat index over video KV"; text is saturated. Survives only *inside* (a)/(b), where any index at all is first-of-kind for audio/AV keys, and where a genuine open measurement lives: do audio keys cluster temporally or semantically; does the max-norm MIPS transform survive AV key-norm distributions. Do not make the index the contribution sentence. |
| (d) | Multi-query amortization as the headline | **WEAKENED → one economics figure** | ReKV architecturally implements encode-once-query-many (never measures it); VLMaxxing measured the latency multiple; Squeezed Attention owns amortized-fixed-context in text; and at equal accuracy a caption/event index (LA-RAG) amortizes better than a GB-scale KV archive (ReKV: 18.8 GB/h at 7B) on tasks where captions suffice. Keep as motivating economics + one figure. |
| (e) | **Cache retrieval for the aggregation/counting family + a coverage fix** | **SURVIVES (sharpest science)** | MagicPIG (oracle top-k collapses on aggregation; sampling fixes it) and vAttention ((ε,δ) top-k+sampling) are text-only; ReKV's MLVU-Count stagnation is visible and undiagnosed; no multimodal work analyzes or fixes it. Two hard conditions: pre-screen tasks for **full-cache competence** (BASED's own audit says perception is the ceiling for small AV models on counting — if the model fails at full cache, the retrieval delta is noise), and the fix must have modality-specific content (temporal-stratified coverage over event structure), not "we ported MagicPIG." |
| (f) | Archive-and-retrieve streaming (vs evict) | **DEAD** | This *is* ReKV (verified first-hand: sliding-window encode, ALL out-of-window KV offloaded, nothing discarded, query-time retrieval), plus StreamKV and LiveVLM. Use as uncredited architecture with ReKV cited; differentiate elsewhere. |
| (g) | M-RoPE-aware position handling for retrieved subsets | **WEAKENED → component + one lemma** | Kamera ships exact multimodal RoPE re-rotation as infrastructure; LiveVLM's PaR and ReKV's re-packing are published and empirically adequate in video. Survives narrowly: M-RoPE-aware retrieval *scoring* (Kamera fixes positions after selection, not the selection itself) and TMRoPE handling for time-interleaved audio. Verify Kamera's camera-ready scope before writing the related-work sentence. |

**The red-team's sharpest winnable framing (adopted here as M8):** one training-free method paper on a
released ≤9B omni model — *"lossless, recallable KV-cache retrieval for audio-visual LLMs"* — where deltas
(b)+(e) carry the paper, (a) is subsumed, (c)/(g) are ablation sections, (d) is one figure, (f) is cited
architecture. The headline must be the two scientific results (the AV census + budget curves; the
recallable-vs-evicted and coverage-vs-top-k head-to-heads), not the system.

**Reviewers will attack, and the paper must pre-answer:** (i) "ReKV-for-omni" incrementalism — answer: the
two measurements + per-head page-granular budgeted selection, which no multimodal work does (every video
system retrieves once per question at frame/segment granularity, shared across heads); (ii) the caption/RAG
baseline (LA-RAG, Video-RAG) matching accuracy at far lower storage — include it, and either beat it or scope
explicitly to where caption pipelines fail (paralinguistics, cross-modal binding, precise counting — exactly
BASED's measured caption-bottleneck families); (iii) self-defined budget-sweep protocol — mitigate by
anchoring to existing benchmarks (LVOmniBench, AudioMarathon, Video-MME-long, MLVU-Count, CG-AV-Counting);
(iv) the audio-cache-size arithmetic (pure-audio caches are small; the memory motivation binds only for joint
AV or many-hour audio — state it honestly, §4.4).

---

## §4 The proposal — M8: ICEBERG

**Paradigm:** inference mechanism / efficiency (training-free; base frozen). **Modality:** joint AV (primary),
audio (subsumed first-cell). **Substrate:** Qwen2.5-Omni-3B (iterate) / -7B (headline) — released, Apache-2.0,
in-tree transformers support [WEB-VERIFIED]. Fallback substrate: video-SALMONN 2+ (8B). **Targets:**
LVOmniBench (headline AV), AudioMarathon (audio cell + recallable-vs-evicted), CG-AV-Counting / MLVU-Count
(the (e) leg), Video-MME-long + MMOU-mini (comparability), self-built AV-NIAH budget sweeps (mechanism
evidence).

### 4.1 Mechanism overview

```
                 PREFILL (once per media item)                      QUERY TIME (per question)
  ┌──────────────────────────────────────────────┐    ┌──────────────────────────────────────────────┐
  │ AV stream → 2s chunks → EXACT chunked prefill │    │ question tokens → their query vectors q      │
  │ (full causal attention; bitwise = one-shot)   │    │   │                                          │
  │   │                                           │    │   ▼ per (layer, KV-head):                    │
  │   ▼ per layer: K,V appended to cache          │    │ score all page representatives               │
  │ pages: 16 tokens, MODALITY-PURE               │    │  (mean-key cosine  +  min-max upper bound)   │
  │  (split at audio/video boundaries)            │    │   │                                          │
  │   │                                           │    │   ▼ cross-modal adaptive budget (§4.2.3)     │
  │   ▼ per page metadata:                        │    │ top-k pages per modality to target mass τ_m  │
  │  span, modality, TMRoPE ids,                  │    │   +  temporal-stratified sample (§4.2.4)     │
  │  mean key, elementwise min/max keys           │    │   │                                          │
  │   │                                           │    │   ▼ ONE bulk CPU→GPU gather (~5–15 ms)       │
  │   ▼ offload K,V to pinned CPU RAM             │    │ working set = [sinks | pages | local window] │
  │ (GPU keeps: sinks + local window)             │    │   │                                          │
  │ optional: k-means semantic pages (v2)         │    │   ▼ decode at full speed (sdpa, GQA)         │
  │ persist cache+index to disk for reuse         │    │ answer → truncate cache back to snapshot      │
  └──────────────────────────────────────────────┘    └──────────────────────────────────────────────┘
```

Design decisions, each pinned to evidence:

1. **Exact chunked prefill, not windowed streaming (MVP).** Chunk N attends over the full KV of chunks
   1..N−1; causal attention makes this bitwise-equivalent to one-shot prefill, and the 96 GB card holds the
   full cache to ~1M tokens GPU-resident (§4.4) — so the MVP's cache is *actually* lossless, sidestepping the
   crux nobody has quantified: ReKV/StreamKV encode with sliding windows, so their "archived" KV is drifted
   relative to full-attention KV (K/V at layer ℓ are projections of layer ℓ−1 hidden states, which depend on
   what earlier tokens attended to; the drift compounds over layers and length). **No published work measures
   the retrieval-time answer-quality cost of windowed-prefill KV vs exact KV under matched retrieval** — we
   make that controlled ablation a deliverable (the F28-style supervision-isolation move, applied to caches).
2. **Per-question retrieval, not per-decode-step (MVP).** QA answers are short; scoring once against the
   question's pooled queries and decoding against a fixed GPU-resident working set costs one ~5–15 ms bulk
   transfer, whereas per-step refetch in Python/HF roughly doubles TPOT (IceCache's own breakdown: the index
   query is 0.05 s of its 0.11 s TPOT). Per-step selection with selection-cache reuse (TokenSelect/LServe
   style) is the stretch arm for long-form generation only.
3. **Modality-pure pages.** Qwen2.5-Omni interleaves audio and video in ~2 s chunks, so token-order 16-token
   pages regularly mix modalities; we split pages at modality boundaries (near-zero cost) so every page has
   one modality tag, one rotary-phase family, and one budget lane. 16 tokens = 0.64 s of audio; a video frame
   (~100–200 tokens) spans 6–12 pages. Page-size ablation inherited from Quest/IceCache/LiveVLM (all
   converged on 16).
4. **Per-(layer, KV-head) selection.** GQA leaves only 4 KV heads (7B) / 2 (3B) — per-head scoring is cheap,
   and the text evidence (retrieval heads sparse and specialized; DuoAttention; ShadowKV) says head-shared
   selection wastes budget. Query-head scores aggregate by max over the 7 (or 8) query heads sharing each KV
   head. **No multimodal work selects per head** (all: frame/segment-granular, shared) [WEB-VERIFIED absence]
   — the per-head-vs-shared ablation is itself unmeasured territory.
5. **Positions: store post-RoPE keys; never renumber; three-arm positional policy.** Keys are cached
   post-rotation (that is what Qwen2.5-Omni's single `past_key_values.update()` call site stores), so a
   gathered subset is position-consistent with the true decode position and softmax is order-invariant over
   the gathered set — no re-rotation needed while we stay inside the trained window. Beyond 32K: YaRN-scaled
   and clamped-position (InfLLM-style) arms, pre-registered as an experimental axis, because contiguous
   re-packing (ReKV) demonstrably works in video but destroys the absolute-time signal TMRoPE encodes — and
   nobody has measured which policy wins on temporally-grounded AV QA (§2.5).
6. **AV-sync-paired retrieval (the (b)/(g) mechanism).** When a video page is selected, its co-temporal audio
   page(s) (same 2 s chunk) are eligible for paired fetch at a discount (and vice versa), preserving
   TMRoPE-granularity AV alignment inside retrieved windows — the cache-level analogue of M4's "never pay
   twice for a synchronized event," and a knob (λ_pair) the ablation table sweeps from 0 (independent) to
   forced pairing.
7. **Calibrated scoring.** Raw attention-mass scoring provably wastes budget on sink tokens (visual sinks:
   high attention, zero information). The scorer subtracts a null-question baseline (score pages under
   q∅ = "N/A", MMRetHead-style) computed once per media item — cheap, and it doubles as the census
   instrument.

### 4.2 Mathematics

Setup and notation. At layer ℓ, KV head h, the cache holds keys/values {(k_j, v_j)}_{j=1..n} (n = media
tokens so far; head/layer indices suppressed where clear). A decode-step query q attends:

    Attn(q) = Σ_j softmax_j(q·k_j / √d) · v_j  =  (1/Z) Σ_j exp(q·k_j/√d) · v_j ,   Z = Σ_j exp(q·k_j/√d)

Pages: a partition P = {P_1, …, P_m} of {1..n} into contiguous, modality-pure runs of ≤16 tokens. Per page P:
modality tag mod(P) ∈ {a, v, txt}, span [t_start, t_end], mean key k̄_P, elementwise bounds
m_P = min_{j∈P} k_j, M_P = max_{j∈P} k_j (both coordinate-wise), and TMRoPE ids.

#### 4.2.1 Why a small retrieved set can be enough — the missed-mass bound (walked)

Let S ⊆ {1..n} be the retrieved set (plus sinks and local window) and define the **missed attention mass**

    ε(q, S) = Σ_{j∉S} exp(q·k_j/√d) / Z      ∈ [0, 1].

The subset attention Attn_S(q) renormalizes over S. Writing Attn(q) = (1−ε)·Attn_S(q) + ε·μ_out, where μ_out
is the attention-weighted mean of the *excluded* values, the error is

    ‖Attn(q) − Attn_S(q)‖ = ε · ‖μ_out − Attn_S(q)‖ ≤ 2 ε · max_j ‖v_j‖ .

Read it: **the approximation error is linear in the attention mass you failed to retrieve.** That is why the
census (what fraction of mass sits in the top-x% of pages, for audio/video/text tokens separately) is the
feasibility gate: text sits at ~1% of tokens for ~89% of mass; video prefill needs ~3× more; **audio is
unmeasured**. If audio mass turns out flat (high entropy), top-k budgets must widen or sampling (§4.2.4) must
carry more weight — the bound tells us exactly which regime we are in, per modality, per layer.

Worked micro-example (numbers you can check): suppose after scoring, retrieved pages carry logits whose
exponentials sum to 970 and the excluded remainder sums to 30. Then ε = 30/1000 = 0.03, and the output error
is at most 6% of the largest value norm — and *exactly* zero if the excluded values average out to the
retrieved output. At ReKV's measured operating point (~3.6% of frames retrieved, answer accuracy *above*
full attention), the excluded mass is evidently both small and answer-irrelevant — long-context distraction
removed. That "above full attention" effect is free headroom the census will either confirm or kill for audio.

#### 4.2.2 Page scoring: two representatives, and what M-RoPE does to them

**(i) Mean-key cosine (ReKV's internal mode, our floor):** s_mean(P; q) = cos(q, k̄_P). Cheap, but
phase-corrupted under RoPE: k̄_P averages keys rotated by different angles, and rotation does not distribute
over addition — for a page spanning Δ positions the mean key's effective magnitude along a rotary dimension
of frequency ω shrinks by ~|sinc(ωΔ/2)| (destructive interference), so high-frequency dimensions are silently
erased from the representative. Under M-RoPE the damage is *structured*: the temporal section ([16] of the
[16,24,24] split) rotates fastest across a temporal page — precisely the axis AV retrieval cares about.
Modality-pure, temporally-short pages (0.64 s of audio) bound Δ and keep the sinc factor near 1 for most
dimensions; the week-1 measurement (§4.6, P3) quantifies exactly this on real Omni keys.

**(ii) Quest min-max upper bound (our default):** for page P,

    U(P; q) = Σ_d max( q_d · m_{P,d} ,  q_d · M_{P,d} )  ≥  max_{j∈P} q·k_j .

One-line proof: for each coordinate d, q_d·k_{j,d} ≤ max(q_d·m_{P,d}, q_d·M_{P,d}) because k_{j,d} lies in
[m_{P,d}, M_{P,d}] and a linear function of one variable on an interval is maximized at an endpoint; sum over
d. So U never under-ranks a page containing a high-scoring key — **no false dismissals at the page level**,
which is the property recall-critical retrieval wants (contrast mean-key, which can bury one hot token in 15
cold ones — ClusterKV measured exactly 1–2 truly important tokens per 16-token Quest page in text).
Walked toy example (d = 2): page keys k₁ = (1.0, −0.5), k₂ = (0.2, 0.8) ⇒ m = (0.2, −0.5), M = (1.0, 0.8);
query q = (0.9, −1.0). U = max(0.9·0.2, 0.9·1.0) + max(−1.0·(−0.5), −1.0·0.8) = 0.9 + 0.5 = 1.4; true max is
q·k₁ = 0.9 + 0.5 = 1.4 — tight here because q's signs "select" the right corners; the bound loosens as pages
mix key directions — which is *the* argument for modality-pure (and later, k-means) pages, and the quantity
P3 measures per modality under M-RoPE.

**Calibration:** final score s(P; q) = U(P; q) − U(P; q∅) with q∅ the null-question queries (page-level
sink/positional bias removed, MMRetHead-style). The wrong-query control (§4.5) is the same computation with a
shuffled real question — retrieval that doesn't collapse under it is content-salience, not query-conditioning
(the F36/O13 lesson, made a first-class control).

#### 4.2.3 Cross-modal adaptive budgets (the (b) allocator)

Fixed budget ratios are wrong twice: token counts are imbalanced 30–40× (video:audio), and measured sparsity
differs per modality and layer (video ~3× denser than text; audio unknown; layer-wise modality drift per
AccKV). We port Tactic's target-cumulative-mass idea, per modality:

For modality m ∈ {a, v} at (ℓ, h), sort that modality's pages by score and let Ŵ_m(x) = estimated cumulative
softmax mass of the top-x pages (estimate: exact logits for the top ~1–2% of pages via their fetched-free
representatives, power-law tail fit y = a/x + b for the rest — Tactic's recipe, whose fit quality on AV keys
is itself a reported measurement). Choose the smallest budgets (x_a, x_v) such that

    Ŵ_a(x_a) ≥ τ_a   and   Ŵ_v(x_v) ≥ τ_v ,   subject to   κ_a x_a + κ_v x_v ≤ B

where κ_m are per-page token costs and B the working-set budget. τ_a, τ_v are the per-modality mass targets
(default 0.90, the Tactic operating point); when the constraint binds, spend remaining budget by marginal
estimated mass per token — greedy on Ŵ′_m/κ_m, the same cost-scaled-greedy shape as M4's allocator, here over
*pages of computed KV* rather than raw input tokens. Result: budgets emerge per query, per layer, per
modality, instead of a hand-set audio:video ratio — and the emergent ratios are themselves a headline figure
(does the allocator starve audio except when the question is audio-shaped? that is the desired behavior and
directly measurable with wrong-modality controls).

#### 4.2.4 The coverage fix for dispersed-evidence queries (the (e) science)

The failure, stated precisely: for aggregation queries (count/enumerate/summarize), relevant evidence is
*many small spikes spread across time*, so for any fixed k, top-k pages capture a biased subset — and the
bias is invisible to the model (missing instances simply don't exist in its context). MagicPIG's oracle
numbers (CWE ~20 vs ~90) prove even *perfect* top-k selection fails; ReKV's Count stagnation is the video
shadow of the same structure.

The fix is a **deterministic-plus-sampled hybrid with a self-normalized importance-sampling (SNIS) estimator**
over the excluded region, stratified by time:

1. Retrieve the top-k pages T as usual (they carry the concentrated mass).
2. Partition the remaining pages into time strata (e.g., equal-duration bins B_1..B_S covering the stream).
3. From each stratum, sample pages with inclusion probability proportional to a floor-mixed proposal
   π_P ∝ (1−λ)·softmax(s(P;q)/T₀) + λ·(1/|B_s|) — score-tilted but never zero (λ > 0 guarantees every
   stratum, hence every time region, has coverage in expectation).
4. Attend over T ∪ sample, with SNIS weights on sampled pages: each sampled page's attention contribution is
   reweighted by 1/π_P before the softmax normalization, i.e. the subset estimator

       Âttn(q) = [ Σ_{j∈T} w_j v_j + Σ_{j∈samp} (w_j/π_j) v_j ] / [ Σ_{j∈T} w_j + Σ_{j∈samp} (w_j/π_j) ],
       w_j = exp(q·k_j/√d),

   which is MagicPIG's estimator with a temporal-stratification proposal replacing LSH: self-normalized,
   consistent, and — because every stratum has non-zero inclusion probability — the *expected* contribution
   of every time region is preserved rather than truncated. That is the mathematical difference between
   "top-k missed the barks in minutes 31–44, so they don't exist" and "minutes 31–44 are represented with
   correctly-calibrated weight."

Walked micro-example: 12 bark events dispersed over 60 minutes; budget = 24 pages. Pure top-k grabs the 24
highest-scoring pages, which (score noise + one loud cluster) cover 5 barks in minutes 0–20 → the model
counts 5. Hybrid with k = 12 + 12 sampled across 12 five-minute strata (λ = 0.3): every stratum contributes
≥1 page in expectation; strata containing barks have score-tilted π so bark pages dominate their stratum's
draw; the SNIS weights make the two barks sampled at π = 0.5 count with weight 2 each. The count readout sees
evidence from the whole timeline with calibrated magnitudes. (For MCQ-style counting the mechanism shows up
as accuracy on CG-AV-Counting/MLVU-Count cells; the estimator math is what makes it defensible rather than a
heuristic "also sample randomly.")

Honesty clauses, pre-registered: (i) run the **full-cache competence screen** first — on any counting cell
where the frozen model fails *with the whole cache*, the retrieval delta is unmeasurable and that cell is
reported as perception-bound, not method-bound (BASED's own probe-week lesson); (ii) report the pure-top-k,
pure-sampling, and hybrid arms so the coverage claim is a measured diff-in-diff, not an assertion; (iii) if
the census shows audio/AV attention on aggregation queries is *not* dispersed (concentration holds), this leg
degrades gracefully into a negative-result section — which, per the red-team, is still the first
budget-vs-aggregation analysis in any multimodal setting.

#### 4.2.5 What the working set looks like at decode

Final per-(ℓ,h) attention set: [sinks (first ~128 tokens + modality-boundary tokens — LiveVLM's vision-sink
finding says text-style sink counts are wrong for AV, so the count is a knob)] ∪ [retrieved pages, original
positions] ∪ [local window (1–2K recent tokens)] ∪ [the question's own tokens]. With per-question retrieval
the set is fixed during the answer; softmax over a gathered subset with original positions is exactly
standard causal attention restricted to S — no kernel changes, `F.scaled_dot_product_attention` on the
gathered tensors (GQA via `enable_gqa`/`repeat_kv`), and **no `output_attentions` anywhere** (the tf sdpa
returns-None trap from O13; all scoring is our own matmul against stored representatives).

### 4.3 Practical implementation (code)

The integration surface is unusually clean now [WEB-VERIFIED from transformers `main` source, docs v5.13.0]:
a `Cache` is a list of per-layer `CacheLayerMixin` objects exposing `update() / get_mask_sizes() / offload()
/ prefetch()` with a dedicated prefetch CUDA stream, and the Qwen2.5-Omni Thinker has exactly **one** cache
call site — `key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)`,
keys stored post-RoPE — so a custom layer drops in with **no monkeypatching**. What must be written from
scratch (verified absent from kvpress — eviction-only, pinned to transformers <5.3 — and from ReKV — vendored
LLaVA-OV wrappers, not the Cache API): the paged pinned-CPU block store, page metadata + scoring, and the
gather-into-working-set logic. Sketch (research-grade, not final):

```python
# iceberg_cache.py — custom HF cache layer: offloaded, page-indexed, query-searchable.
# transformers >= 4.52 (v5 Cache API); model: Qwen2_5OmniThinkerForConditionalGeneration (Talker never loaded)
import torch
from dataclasses import dataclass, field
from transformers.cache_utils import Cache, CacheLayerMixin

PAGE = 16  # tokens per page (Quest/IceCache/LiveVLM convergent choice; audio page = 0.64 s)

@dataclass
class PageMeta:                      # one per (page); tensors stacked per layer for vectorized scoring
    span: tuple                      # (start_tok, end_tok) in cache coordinates
    modality: int                    # 0=text 1=audio 2=video  (pages are modality-pure by construction)
    t_range: tuple                   # TMRoPE temporal-id range (for stratification + AV pairing)
    chunk_id: int                    # 2-second TMRoPE chunk index (for AV-sync-paired retrieval)

class IcebergLayer(CacheLayerMixin):
    """Prefill: append K/V to pinned-CPU paged store, build per-page reps.
       Decode: return [sinks | retrieved pages | local window] gathered on GPU."""
    def __init__(self, n_sink=128, n_local=1536, dtype=torch.bfloat16):
        self.k_cpu = self.v_cpu = None        # pinned CPU: [n_kv_heads, n_tok_padded, head_dim]
        self.mean_k = self.min_k = self.max_k = None   # GPU: [n_kv_heads, n_pages, head_dim]
        self.meta: list[PageMeta] = []
        self.n_sink, self.n_local, self.dtype = n_sink, n_local, dtype
        self.working = None                    # (idx, k_gpu, v_gpu) — set once per question
        self.n_tok = 0

    # ---- prefill path: called once per chunk by the model's single update() site ----
    def update(self, key_states, value_states, cache_kwargs=None):
        if self.working is not None:                      # decode path (per-question working set fixed)
            k = torch.cat([self.working.k, key_states], dim=-2)
            v = torch.cat([self.working.v, value_states], dim=-2)
            self.working = self.working._replace(k=k, v=v)  # question/answer tokens append on GPU
            return k, v
        self._append_cpu(key_states, value_states)         # paged pinned buffers, preallocated (no torch.cat)
        self._extend_page_reps(key_states)                 # running mean / elementwise min-max per page
        # exact chunked prefill: attention over ALL accumulated KV → gather back to GPU for this forward
        return self._full_gpu_view()                       # GPU-resident up to ~1M tok on 96 GB; else stream

    # ---- per-question retrieval: called by the harness before decoding a question ----
    @torch.no_grad()
    def retrieve(self, q_question, q_null, budget_tokens, tau=(0.90, 0.90), lam_strat=0.3, lam_pair=0.5):
        # q_question: [n_kv_heads, n_qtok, head_dim] — the question's query states, max-pooled per KV head
        q = q_question.amax(dim=1)                                        # [H, d]  (max over question tokens)
        ub  = self._minmax_bound(q)  - self._minmax_bound(q_null)         # [H, n_pages] calibrated Quest bound
        sc  = self._cosine(q, self.mean_k) - self._cosine(q_null, self.mean_k)  # mean-key arm (ablation)
        score = ub                                                        # default representative
        picked = self._crossmodal_budget(score, budget_tokens, tau)       # §4.2.3: per-modality mass targets
        picked |= self._stratified_sample(score, picked, lam_strat)       # §4.2.4: coverage over time strata
        picked |= self._av_pair(picked, lam_pair)                         # §4.1(6): co-temporal AV pages
        idx = self._pages_to_token_idx(picked, add_sink=True, add_local=True)
        k = self.k_cpu[:, idx].to("cuda", non_blocking=True)              # ONE bulk H2D per layer (~2–4 ms)
        v = self.v_cpu[:, idx].to("cuda", non_blocking=True)
        self.working = WorkingSet(idx=idx, k=k, v=v, snapshot_len=k.shape[-2])
        return idx                                                        # logged: retrieval-recall analysis

    def rollback(self):                                                   # multi-query: exact under causality
        self.working = None                                               # drop question+answer KV; media
                                                                          # cache on CPU is untouched

def build_cache(n_layers):  # passed as past_key_values to generate()
    return Cache(layers=[IcebergLayer() for _ in range(n_layers)])
```

```python
# harness.py — encode once, answer many (the serving loop; positions continue via rope_deltas per question)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(  # 3B first; bf16; flash-attn2 prefill
    MODEL, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda()
cache = build_cache(model.config.num_hidden_layers)

for chunk in av_chunks(media, seconds=2):          # TMRoPE-native 2 s chunks, interleaved audio+video
    model(**processor(chunk), past_key_values=cache, use_cache=True)     # exact chunked prefill
persist(cache, f"{video_id}.kv")                    # ~7 GB @128K (7B) → ~60 videos on free disk

for question in questions_for(media):               # the amortization loop
    q_states = question_query_states(model, question, cache)             # cheap: question-only forward
    for layer in cache.layers:
        layer.retrieve(q_states[layer.idx], null_states[layer.idx], budget_tokens=BUDGET)
    answer = model.generate(**processor.text(question), past_key_values=cache, max_new_tokens=64)
    log(answer, retrieval_recall(cache, gold_clue_spans.get(question)))  # CG-Bench clue-span white-box
    for layer in cache.layers: layer.rollback()
```

Notes that keep this honest and buildable: the acceptance test is **retrieval at 100% budget reproduces
full-cache logits exactly** (bitwise, minus kernel nondeterminism) — if it doesn't, the cache class is wrong;
index build (optional v2 k-means pages, `faiss-gpu` or pure-torch batched k-means over each layer's
0.28–0.56 GB of keys) runs on GPU immediately post-prefill in seconds-to-a-minute — never CPU (fenhabbanis
has 24 threads; IceCache's CPU indexer needs ≥64); baselines (StreamingLLM sink+window, SnapKV/TOVA/KNorm
eviction, random pages, ReKV-style layer-wise frame-mean retrieval, oracle top-k pages from an offline eager
two-pass on a subset) all implement as trivial variants of the same layer class, so every arm shares
plumbing; IPv4 forced for HF downloads per the standing fenhabbanis note.

### 4.4 Memory and latency arithmetic (walked, from verified configs)

Substrate facts [WEB-VERIFIED config.json + tech report]: Omni-7B Thinker: 28 layers, 28 Q / 4 KV heads,
head_dim 128, `max_position_embeddings` 32768, TMRoPE 25 temporal ids/s. Omni-3B: 36 layers, 16 Q / 2 KV
heads, head_dim 128.

- **KV bytes per token (bf16, K+V):** 7B: 2 (K,V) × 4 heads × 128 dims × 2 bytes = 2,048 B/layer × 28 layers
  = **57,344 B ≈ 56 KiB/token**. 3B: 2 × 2 × 128 × 2 = 1,024 × 36 = **36,864 B ≈ 36 KiB/token**.
- **Token rates:** audio ≈ 25 tok/s; video at 2 fps ≈ 100–200 tok/frame post-merge → AV combined ≈ **153
  tok/s (min resolution) to 793 tok/s (default 768-tok/frame cap)**. So: native 32K context ≈ **2–4 minutes
  of AV**; 128K ≈ 8–17 min (YaRN, with the documented M-RoPE temporal-precision caveat); 1 hour ≈ 0.55M–2.85M
  tokens.
- **Cache sizes:** 1 h of AV KV: 7B **32–164 GB**, 3B 20–105 GB. At 128K: 7B **7.0 GB** (disk-persistable;
  ~60 videos fit in the 507 GB free). The honesty point the paper must state before a reviewer does: **at
  ≤128K on a 96 GB card, offload is not memory-motivated** (7B weights ~18 GB Thinker-only + 7 GB cache
  leaves ~70 GB free). Offload becomes *necessary* above ~500K tokens (7B), i.e. ~1–2 h of AV — exactly the
  regime the 32K position ceiling forbids without the positional arms. Hence the headline is science +
  serving, memory is the stretch regime. Pure-audio arithmetic is even more modest: 25 tok/s → 90K tokens/h →
  **~5 GB/h at 7B** — the memory motivation for *audio-only* caches binds only at many hours or in batch;
  the joint-AV framing (b) is what makes the systems story real.
- **Prefill (the amortized cost):** naive HF pipeline OOMs a 96 GB card at ~92 s of video (7B; model-card
  extrapolation, 0.61 GB per video-second of activations) — chunked prefill is mandatory regardless of the
  cache, and `qwen-omni-utils` hard-caps at 768 frames (384 s @ 2 fps): the streaming-chunk harness must be
  built (it is architecturally supported — 2 s audio blocks, windowed ViT). Exact chunked prefill of 1 h at
  min-res ≈ 30–60 min once (attention FLOPs + ViT + ffmpeg decode on 24 threads), then every question costs
  seconds — the amortization figure.
- **Per-question retrieval transfer:** a 2,048-token working set × 56 KiB = **~115 MB → 2.3–4 ms** on PCIe
  gen4 (~25 GB/s practical; the RTX PRO 6000 is Gen5, halve it); even 8K tokens ≈ 450 MB ≈ 9–18 ms — one
  bulk transfer per question, negligible against decode. Per-*step* retrieval would add ~10–15 ms/step ≈ 2×
  TPOT in Python/HF (consistent with IceCache's published breakdown) — which is why the MVP retrieves per
  question.
- **Index build:** per (layer, KV-head), 1 h @153 tok/s = 0.55M keys × 128 dims — 0.28 GB (3B) / 0.56 GB
  (7B) per layer in bf16; GPU k-means (1–4K centroids, 10–20 iters) ≈ 0.1–0.5 s/index → **<1 GPU-minute at
  128K, ~2–5 min at 1M**, hidden behind prefill. Page min-max/mean reps: a running reduction during prefill,
  effectively free.
- **CPU ceiling on fenhabbanis:** 125 GB RAM → offloaded-KV ceiling ~100 GB ≈ **1.8M tokens (7B) ≈ 1.5–2 h
  of AV** — the stretch-regime bound to state in the limitations.

### 4.5 Evaluation design

**Benchmarks (hosting verified live 2026-07-09; the released-substrates rule binds):**

| Benchmark | Hosted? | Amortization (Q/item) | Role |
|---|---|---|---|
| **LVOmniBench** (2603.19217) | ✅ 275 raw mp4s on HF, ungated | 3.7 (1,014 Q / 275 videos, avg 34.5 min) | **Headline AV cell** — hour-scale audio+video; open models < 35% (Qwen3-Omni-30B 35.8, Gemini 3.0 Pro 65.8) = visible headroom; OmniMem evaluates here → direct comparison |
| **AudioMarathon** | ✅ fully hosted, ungated | 1.10 overall; RACE subset 3.46 | Audio cell + **recallable-vs-evicted head-to-head** (its published SnapKV/TOVA/KNorm/Frame sweeps are the baseline table; kvpress-style harness in-repo) |
| **CG-Bench** | ✅ hosted, gated-auto (~350 GB) | **9.95** (12,129 Q / 1,219 videos) | The serving/amortization cell + **clue-span white-box**: gold evidence intervals → retrieval precision/recall scored directly (nobody has used clue spans to score KV retrieval) |
| **CG-AV-Counting** | ✅ hosted (155 GB) | 2.07 | The (e) counting stress cell (per-instance clue spans localize which misses cause undercounts); full-cache competence screen applies |
| **MLVU** (needle + Count subtasks) | ✅ hosted, gated-auto | ~2 | ReKV comparability (their 32.0→36.9 Count number is the published failure we diagnose) |
| **Video-MME long** | ✅ hosted, ungated (~101 GB) | exactly 3 | Community calibration; with/without-subtitle toggle isolates what the audio cache carries |
| **MMOU-mini** (NVIDIA, 2026-03) | ✅ annotations + community-hosted mp4s | 1.76 | Fresh AV coupling cell (needle/temporal/referential skills) |
| AV-NIAH (self-built) | — | — | Mechanism evidence: needle audio clips + needle frames spliced into long media; budget sweeps {0.5, 1.5, 5, 15, 100}%; gold position known by construction (TimeScope pattern, extended to audio) |
| LVBench via VideoEval-Pro re-host | ✅ 93/103 videos on HF | 15.0 | Supplementary serving cell (open-ended scoring, harder readout) |

Skipped, with reasons: HourVideo (26 Q/video but Ego4D license — weeks of process, egocentric-only);
EC-Bench/LVBench-direct (YouTube-only media); TraceAV-Bench (not hosted). No AV benchmark measures
repeated-query serving efficiency [WEB-VERIFIED absence] — we port SCBench's shared-context multi-request
protocol to AV (group each benchmark's per-video questions; report accuracy + amortized wall-clock + GB/h vs
N questions). The protocol is itself citable.

**Baseline panel (all under the same cache class, matched trials):** full cache (skyline — the method's
ceiling by construction); StreamingLLM sink+window; eviction family at matched budgets (SnapKV, TOVA, KNorm
— the recallable-vs-evicted headline, decided on multi-turn/second-query recall where eviction's discard is
irreversible); random pages (the null selector); ReKV-style reimplementation (per-layer frame-mean cosine,
head-shared — the published video mechanism, ported honestly); oracle top-k pages (offline eager two-pass on
a subset — upper-bounds any selector and, on counting cells, replicates-or-refutes MagicPIG's oracle-failure
in AV); cascaded caption/event-RAG arm (LA-RAG-style event index + LLM — the economics rival; scoped
per §3(ii)). Report the full accuracy–budget–latency Pareto; never average across task families
(house rule).

**Controls (non-negotiable, trained by our own history):** wrong-query retrieval (shuffled question — the
selected pages must change and accuracy must collapse toward random-pages; a query-invariant selector is a
content-salience artifact, the exact trap F36/O13 caught); null-question calibration on by default;
per-modality budget attribution (which modality's pages answered audio-shaped vs vision-shaped questions);
retrieval-recall vs answer-accuracy scatter on CG-Bench clue spans (is retrieval or reading the binding
constraint — ReKV's oracle ablation says retrieval recall is, at 70.5% vs oracle 100%).

### 4.6 Oracle gate + cheapest decisive probes (all before any build commitment)

The house discipline: every claim gets a cheap kill-test first. In order:

- **P1 — the AV attention census (~1 GPU-day; carries Headline 1 by itself).** Port the MMRetHead recipe
  (attention-mass scoring + null-question calibration + causal masking; their code is live) to Qwen2.5-Omni
  on AudioMarathon spans + AV-NIAH needles: (i) % of attention mass in top-x% of audio/video/text tokens at
  decode, per layer; (ii) % of heads carrying retrieval mass for audio needles; (iii) the wrong-query
  control; (iv) audio-sink check (do massive-activation sink tokens exist in audio?). **Kill condition: if
  audio mass is near-uniform (top-5% of tokens < 50% of mass) and stays so under query conditioning, top-k
  retrieval cannot hold accuracy at small budgets on audio — the method rescopes to video+AV-joint or dies.**
  Everything in this probe is reportable regardless of outcome.
- **P2 — oracle budget curves incl. counting (~1 GPU-day).** Offline exact-attention top-k at budgets
  {0.5, 1.5, 5, 15}% on (i) needle cells and (ii) MLVU-Count/CG-AV-Counting cells (after the full-cache
  competence screen). This measures the method's ceiling before any selector exists, and decides the (e) leg:
  if oracle top-k already matches full cache on counting, the dispersion story is dead in AV (report and drop
  the SNIS arm); if it collapses MagicPIG-style, the coverage fix has measured headroom.
- **P3 — representative fidelity under M-RoPE (half-day).** On real Omni keys: Quest min-max bound tightness
  per modality (bound minus true page max, distributional); mean-key sinc-loss vs page temporal span;
  modality-mixed vs modality-pure pages. Decides the default representative and is a reportable finding
  (the (g) component).
- **P4 — recallable-vs-evicted quick check (~0.5 GPU-day).** AudioMarathon RACE (3.46 Q/audio): SnapKV at
  budget B answering Q1 then Q2 vs ICEBERG-floor (mean-key pages) at matched B. **Kill condition for the
  (a)-vs-D2 collision: if eviction already matches full cache on second questions, recallability has no
  headroom on this substrate** — check D2's own results for the same signal before committing (§4.8, risk 1).
- **P5 — exact-vs-windowed prefill (only if the streaming arm is kept; ~1 GPU-day).** Same media, same
  retrieval, cache built by full-attention chunked prefill vs sliding-window encode: the unpublished
  KV-drift-cost measurement (crux for every streaming claim in the ReKV lineage).

**Oracle gate (inherited house rule):** P2 *is* the oracle gate — the method's ceiling = oracle-top-k
accuracy at the target budget; the selector's job is closing selector-vs-oracle, and both gaps
(selector→oracle, oracle→full) are reported separately so reviewers see where the loss lives.

### 4.7 Pre-registered bar (sketch — freeze per protocol before any run: git + chmod 444 + sha256, cross-family review per the panel-model note)

1. **Budget-accuracy (the method works):** at ≤5% token budget, ICEBERG ≥ 95% of full-cache accuracy on
   LVOmniBench and Video-MME-long, AND ≥ max(StreamingLLM, SnapKV, TOVA, random) at matched budget with
   paired-bootstrap 95% CI > 0.
2. **Recallable-vs-evicted (Headline 2a):** on the multi-query protocol (CG-Bench groups; AudioMarathon
   RACE), second-and-later questions: ICEBERG − best-eviction ≥ +5 points at matched GPU-memory budget,
   CI > 0.
3. **Coverage-vs-top-k (Headline 2b; only on cells passing the full-cache competence screen):** hybrid −
   pure-top-k ≥ +5 on CG-AV-Counting/MLVU-Count at matched budget, CI > 0; oracle-top-k collapse documented
   on the same trials.
4. **Query-conditioning (validity):** wrong-query arm drops retrieval-recall and accuracy by ≥ 50% of the
   method's gain over random-pages; null-calibrated scoring reported natively.
5. **Serving (the figure):** amortized wall-clock per question at N ≥ 3 questions/video ≤ 1/5 of
   re-prefill-per-question, at the bar-1 accuracy.

### 4.8 Honest failure modes and risks (from the adversarial red-team, verbatim where it stung)

1. **D2 cannibalization.** Same substrate (AudioMarathon), same retrieval-head machinery, eviction swapped
   for retrieval — *if D2's own numbers show eviction near full-cache parity, the recallability headline has
   no headroom and publishing both reads as salami-slicing.* Action: check D2's accuracy-vs-budget gap for
   actual recall failures BEFORE committing; P4 is the cheap tiebreak; the paper needs multi-turn or
   dispersed-evidence cells where eviction demonstrably loses.
2. **Perception ceiling on counting.** If the ≤9B omni model is near-floor on aggregation *with full cache*,
   the (e) leg silently degenerates into another "panel is the ceiling" negative. Action: pre-registered
   competence screen; keep only cells with a measurable full-vs-budget gap.
3. **"Lossless" is only as good as the encode.** Under windowed streaming prefill the archived KV is drifted;
   a reviewer who prefills densely will find the gap. Action: MVP = exact chunked prefill (actually
   lossless); the windowed arm ships only alongside P5's measurement.
4. **The position ceiling caps the story.** 32K native ≈ 2–4 min of AV; hour-scale claims require positional
   surgery whose accuracy cost is unmeasured on TMRoPE. Action: scope the MVP at ≤128K; hour-scale = the
   pre-registered stretch experiment with three positional arms; never promise 1M-token results.
5. **TMRoPE/Thinker plumbing is weeks, not days.** Interleaved AV tokens, rope_deltas bookkeeping per
   question, Talker exclusion, chunked-prefill harness that no released code provides. Action: budget week 1
   entirely to infra + the P-probes; video-SALMONN 2+ as fallback substrate.
6. **Six-month scoop window, asymmetric competitors.** OmniMem's group has the models, the benchmark, and a
   code branch; StreamKV/MuKV/LiveVLM groups need one increment; V-Rex already claims per-step clustered
   video retrieval (ASIC). Action: sequence so P1–P3 (the measurements) ship as a standalone finding if the
   system race is lost — the measurements are the scoop-resistant part.
7. **The caption rival wins on cheap tasks.** LA-RAG-class event indexes amortize better than GB-scale KV
   archives wherever captions suffice. Action: include the arm; claim only the families where the caption
   bottleneck is measured (paralinguistics, AV binding, instance-level counting — BASED's own probe-week
   evidence).

---

## §5 Feasibility on the rig (fenhabbanis: RTX PRO 6000 Blackwell 96 GB, 24 CPU threads, 125 GB RAM, 507 GB free disk — all verified)

| Severity | Issue | Mitigation (adopted into §4) |
|---|---|---|
| CRITICAL | 32K trained-position ceiling (TMRoPE burns 25 ids/s → 1 h ≈ 90K ids) | MVP at ≤128K; positional arms (native / YaRN / clamped) pre-registered; hour-scale = stretch experiment |
| CRITICAL | Memory motivation hollow at ≤128K on 96 GB | Re-anchor: science headlines + multi-query serving; offload framed as the >500K-token stretch regime, with the arithmetic printed (§4.4) |
| MAJOR | Windowed-prefill KV drift (unquantified in the literature) | Exact chunked prefill for MVP (bitwise-lossless); P5 turns the gap into a contribution |
| MAJOR | Per-decode-step retrieval ≈ 2× TPOT in HF/Python | Per-question retrieval default; per-step + selection-cache = stretch |
| MAJOR | No AV budget-sweep benchmark exists; some suites gated/YouTube/disk-heavy | Build AV-NIAH; anchor on hosted suites (§4.5); cache per-video KV to disk (7 GB @128K → ~60 videos); skip Ego4D/YouTube-only |
| MAJOR | Host limits: 24 CPU threads (IceCache needs ≥64), 125 GB RAM | GPU-side index build; bf16 pinned CPU store; do NOT extend the IceCache codebase — design reference + citation only |
| MINOR | HF traps: sdpa returns no attentions (O13), Talker autoloads, no native multi-query cache reuse, IPv6 hang | Own-matmul scoring only; Thinker-only load; snapshot/rollback loop; force IPv4 |
| MINOR | Token-order pages straddle modality/event boundaries; min-max bounds loosen under M-RoPE | Modality-pure pages from day 1; P3 measures bound tightness before trusting representatives |

**Recommended 2–4 week MVP** (CPU-first with mocked model calls, STOP at the GPU gate for human sign-off, per
house protocol): **Week 1** — Thinker-only harness (3B), exact chunked prefill to 128K, `IcebergLayer` +
disk persistence + snapshot/rollback; acceptance test (100% budget ≡ full cache); P1 + P3 measurement runs.
**Week 2** — scoring + cross-modal budgets + per-question retrieval; AV-NIAH construction; P2 + P4.
**Week 3** — budget-sweep curves, method vs panel, on AV-NIAH + LVOmniBench + one hosted video suite;
per-head-vs-shared ablation; 3B→7B confirmation; positional arms. **Week 4** — ONE stretch: P5
(exact-vs-windowed), OR k-means semantic pages vs token-order, OR position-remapped hour-scale vs
ReKV-style re-packing; then writeup. **Descoped explicitly:** custom CUDA kernels; any training/learned
gates; batched serving throughput; Talker/audio output; 1M-token headlines; Ego4D-licensed or
YouTube-scraped suites.

---

## §6 How M8 relates to the existing BASED portfolio (distinctness + composition)

| Existing direction | Mechanism | ICEBERG's structural difference | Composition opportunity |
|---|---|---|---|
| **D2 QUERY-KEEP** (retrieval-head-guided audio KV *retention*) | Eviction under a budget — discarded KV unrecoverable; single-query | Lossless: full KV survives on CPU; decisions reversible per query; multi-query native. **The head-to-head IS bar 2** — but check D2's headroom first (risk 1) | D2's retrieval-head scoring can replace/augment the page scorer (head-filtered scoring is the obvious unexploited upgrade over ReKV's all-heads mean) |
| **D3 QRHEAD-A / M3 SCOUT** (localize → zoom = re-encode raw audio; M3: linear-time scanner, no full prefill) | Pays re-encoding per question; M3 avoids prefill entirely | ICEBERG pays prefill *once*, then reloads computed KV — no re-encoding, amortized across questions. Different cost regime: M3 wins when the archive is never revisited; ICEBERG wins at N ≥ 2 questions | M3's scanner could serve as a cheap *external* page scorer for streams too long to prefill |
| **M4 AV-ARBITER** (submodular cross-modal budget over raw input tokens, pre-LLM) | Allocates what the model *sees* | ICEBERG allocates what the model *re-reads* from already-computed state, per query | §4.2.3's greedy-by-marginal-mass is the same cost-scaled-greedy shape; M4's facility-location coverage objective is a drop-in upgrade for the page allocator |
| **M7 EARSHOT** (VOI critic, coarse→zoom re-listening) | Two-pass, re-encodes chosen segments at full fidelity | Reload beats re-encode on cost; but EARSHOT can *recover encoder-level fidelity* ICEBERG cannot (the cache is fixed at prefill fidelity) | VOI ranking as a learned upgrade to page scoring; ICEBERG's cache makes EARSHOT's second pass nearly free |
| **D1/M1/M2/M6** (trained perception + exact/additive aggregation for counting) | Training-regime attack on the perception wall | ICEBERG is training-free inference-time selection *inside* the E2E model; attacks the same counting family from the opposite side (context delivery, not perception) | Fully composable: M1's memory consumes windows; ICEBERG delivers the right windows to an E2E arm; the (e) results calibrate how much of the counting wall is context-delivery vs perception |
| **D6 Partial-YaRN stack** | Length extension component | — | Is literally one of ICEBERG's three positional arms |

Wiki cross-check [scanned 2026-07-09]: neither wiki has any cache-as-searchable-index content on the
multimodal side — `based-wiki` covers only the eviction family (H2O/SnapKV/TOVA/KNorm as A3 baselines) and
explicitly argues audio's temporal continuity breaks vision-derived eviction policies, while the
retain-and-retrieve family (Quest/InfLLM/EM-LLM, well covered in `haste-wiki` for text) is absent for
audio/video — "the cleanest novelty opening" per the scan. RetrievalAttention, PQCache, MagicPIG,
SqueezedAttention, RetroInfer, ClusterKV, ShadowKV, ArkVale, and every §2.2 video system are absent from both
wikis (net-new citations; wiki ingestion is a side deliverable).

---

## §7 Novelty risk register (nearest prior art, the delta, what collapses it)

| Claim | Nearest prior art (verified) | The delta | What would collapse it |
|---|---|---|---|
| AV attention census + budget curves (Headline 1) | Wu 2404.15574 (text), MMRetHead 2605.27243 (images, code live), MMInference (video prefill), AudioKV (qualitative only) | First decode-time concentration measurement for audio + interleaved AV tokens, with null-question and wrong-query controls; first sub-40% audio budget curves | An audio/AV census appearing before ours (watch AudioKV's ICML camera-ready and the OmniMem group); re-verify at freeze time |
| Recallable-vs-evicted in multimodal (Headline 2a) | ClusterKV proved it on text; StreamMem-vs-retrieval implicit in video; AudioMarathon's eviction sweeps | First controlled head-to-head at matched budget in any multimodal setting, decided on multi-turn/second-query recall | D2's own results showing eviction ≈ full cache (kills headroom internally); or a 2026 paper doing the comparison |
| Coverage/SNIS fix for AV aggregation (Headline 2b) | MagicPIG, vAttention (both text); ReKV's undiagnosed Count stagnation | First diagnosis + modality-specific fix (temporal stratification over event structure) of top-k's dispersed-evidence failure off-text | P2 oracle showing no collapse in AV (then it's a negative-result section); or full-cache incompetence on all counting cells |
| Joint AV cache, cross-modal budgeted retrieval (delta b) | OmniMem/AccKV (eviction), ReKV lineage (vision-only) | First query-time retrieval over a joint AV cache; emergent per-modality budgets; AV-sync-paired fetch | OmniMem group shipping a retrieval variant (highest-probability scoop; ~6-month window) |
| M-RoPE-aware scoring + TMRoPE audio positioning (component) | Kamera (re-rotation infra, post-selection, no audio); LiveVLM PaR; ReKV re-packing; A2ATS (text VQ) | Selection-side phase analysis (bound tightness, mean-key sinc loss) + co-temporal AV re-positioning | Kamera's camera-ready adding audio/selection; the unresolved "RotaryDelta" snippet [FLAG — pin down first] |
| Per-head, page-granular selection in multimodal (component) | Quest/ShadowKV/NSA (text, per-head); all multimodal work head-shared frame/segment-granular | First per-KV-head page selection + the per-head-vs-shared ablation on AV | A video paper shipping per-head selection first (V-Rex successors are closest) |
| AV multi-query serving protocol (figure) | SCBench (text), VLMaxxing (93-query video slice), MT-Video-Bench (accuracy only) | First accuracy-vs-cost-vs-N protocol on AV media with hosted substrates | Someone porting SCBench to video first — low harm; it's a figure, not the headline |

*Every release/hosting claim inherits from the 2026-07-09 verification pass (LVOmniBench, AudioMarathon,
CG-Bench, CG-AV-Counting, Video-MME, MLVU, MMOU, VideoEval-Pro, TimeScope = verified hosted; EC-Bench,
LVBench-direct, TraceAV-Bench, HourVideo media = friction-flagged; StreamKV code = placeholder; AudioKV,
CoRe code = unreleased/404). The engineer re-verifies every load-bearing claim before any bar freezes, per
protocol.*

---

## §8 Verdict and immediate next actions

**Verdict: GO — as the measurement-first framing, not as "IceCache for video."** The video-only version of
this idea is a crowded 2025–26 subfield we would enter two years late; the audio and joint-AV version is
verified empty, sits on our exact substrate class (Qwen2.5-Omni, ≤9B, released, one 96 GB GPU), inherits our
existing harness assets (AudioMarathon/kvpress-style baselines, paired-bootstrap stats, frozen-bar protocol,
wrong-query discipline), attacks our home battleground (counting) with a genuinely different mechanism family
from D1/M1, and — critically — is structured so that its two cheapest probes (P1 census, P2 oracle curves,
~2 GPU-days total) produce citable findings even if they kill the method. That kill-safety is the reason to
run the probes regardless of whether M8 is ultimately picked over the M1/M2/M6 flagship: P1/P2 de-risk D2 and
M3 at the same time (shared head/attention machinery), and the census is the single most reusable number the
multimodal program doesn't have.

**Immediate next actions (engineer, in order):**
1. **Decision hygiene first:** pull D2 QUERY-KEEP's accuracy-vs-budget results (if run) and check for
   second-query/recall headroom (risk 1). If D2 hasn't run, P4 doubles as its probe.
2. Run **P1 (AV census)** and **P3 (representative fidelity)** — ~1.5 GPU-days, CPU-built + GPU-gated per
   house protocol. These are the go/no-go for everything else.
3. Run **P2 (oracle budget curves incl. counting cells** after the full-cache competence screen) — decides
   whether the (e) leg is science or a negative-result section.
4. In parallel (CPU/network only): download-smoke LVOmniBench (275 mp4s) + AudioMarathon; pin the
   `transformers` version and confirm the v5 Cache API surface against the installed tree; draft AV-NIAH
   splicing on the existing composition loaders.
5. Pin down the **"RotaryDelta" FLAG** (§2.5) and re-check Kamera's camera-ready scope before writing any
   positioning-novelty sentence.
6. If P1+P2 green: freeze the §4.7 bars (git + chmod 444 + sha256), request cross-family review of the bars
   (gpt-5.3-codex-high per the panel-model note), then the §5 week-1 build. STOP at the GPU gate for
   sign-off, as always.

