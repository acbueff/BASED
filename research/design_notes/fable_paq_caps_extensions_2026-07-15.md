# PAQ beyond CAPS — novelty-scouting on CAPS's own limitations (Fable, 2026-07-15)

*Deep-research agent (web + cached-artifact reasoning only, no GPU). Task: find DEFENSIBLE novelty by
extending past CAPS (ACL 2026, "Attention as Selector"), anchored on CAPS's two stated limitations:
(L1) backbone-resolution contingency, (L2) page-level granularity ("region-level retrieval ... remains an
open problem"). Companion to `fable_paq_vs_colqwen_2026-07-15.md` (the PAQ-T analysis); this note is about
what CAPS does NOT own.*

---

## 0. Bottom line up front

1. **Region-level document retrieval is NOT virgin territory** — RegionRAG, MARA, HKRAG, MG-RAG, VRAG-RL,
   Snappy, AGREE, BBox-DocVQA all landed 2025–2026. **But the specific cell we can occupy is still open,
   triple-confirmed:** *(a)* the reader VLM's **own attention** as the region selector at inference (every
   published region method uses a separate trained retriever or a trained RL agent), *(b)* **end-to-end QA
   at a matched token budget** vs page-level retrieval (nobody reports this comparison — the Oct-2025 survey
   of multimodal doc-RAG explicitly contains neither), *(c)* on **long documents** (RegionRAG's long-doc
   gains collapse to ~+3 R@10 with **no QA numbers reported**; every strong region result is single-page).
2. **The high-res angle (L1) is DEAD as a standalone contribution** — CAPS itself frames recent VLMs as
   mitigating it; "we swapped in a native-res backbone" is engineering. Its only legitimate role is as the
   *enabler* inside a foveation method: spend the high-res budget only where the attention points.
3. **Two extensions survive hard scrutiny**, both of which are "the confirmed reversibility mechanism pushed
   below page granularity," and both of which have a defined-baseline beat that neither CAPS nor ColQwen2
   owns:
   - **E1 "PAQ-Fovea"** (CAPS's L2 open problem, done our way): reader-attention region selection + native
     high-res foveated re-read at matched token budget, multi-query amortized. Highest novelty; needs a
     ~+0.14 accuracy swing → honest odds of the outright ColQwen2 beat **15–25%** (30–35% as a
     shortlist-cascade variant).
   - **E2 "PAQ-KV"** (token-granularity prefill-once-ask-many): full-res prefill ONCE per doc (affordable
     *only* in the multi-query regime — that's the point), per-query Quest-style query-aware KV selection at
     a 5% budget, no re-read, no fragmentation. **Its accuracy target (full-context) already beats
     ColQwen2-fresh in our own confirmatory data (+0.033/+0.069).** Best-priced win probability **~25–35%**;
     weaker novelty margin (SparseVILA/Quest adjacency) but a real, defined beat nobody has published on
     long-doc VQA.
4. **Blunt verdict: yes, a genuine "method beats a defined baseline" contribution that CAPS/ColQwen2 don't
   already own exists — but only in the sub-page-granularity × multi-query cell, and no route is >40%.**
   E2 is the highest-EV path to the mandate's beat; E1 is the highest-novelty headline if its cheap screen
   passes. They share one umbrella narrative ("reversible reader-internal selection at finer granularity
   than retrieval can operate") and one cheap first gate (the already-planned score-only feature dump,
   extended to keep patch-level maps).

---

## 1. What CAPS concedes, verbatim, and what each concession is worth

- **L1 (resolution):** "effectiveness ... inherently contingent upon the visual understanding capabilities
  of the VLM backbone. Earlier VLM architectures with fixed-resolution encoders may struggle to resolve
  fine-grained text or dense charts ... recent VLMs are increasingly equipped with mechanisms to handle
  high-resolution inputs, which significantly mitigates this issue."
  → **CAPS pre-claims the mitigation.** A paper whose contribution is "attention selection + a native-res
  backbone (Qwen3-VL)" gets desk-rejected as a backbone swap. L1 is only usable *instrumentally*: (i) the
  scoring-resolution ablation (our 3b — PAQ scores at ~70 tok/page, a >10× starvation vs ColQwen2's ~1,024
  patches; nobody has published the recall-vs-scoring-resolution curve for attention selectors, but that is
  an ablation table, not a paper), and (ii) **foveation**: native-res re-encoding *of selected regions only*,
  which converts L1 from a backbone property into a budget-allocation mechanism (see E1).
- **L2 (granularity):** "our current approach primarily operates at the page level ... future applications
  might benefit from finer-grained retrieval, such as selecting specific document regions or patches ...
  region-level retrieval offers higher precision but introduces significant challenges regarding context
  fragmentation and methodological complexity ... remains an open problem."
  → This is the real estate. But "open problem" in CAPS's limitations ≠ open in the literature — §2 maps who
  moved in during 2025–2026.
- **Multi-query (already ours):** CAPS §4.3 concedes multi-query latency to embedding methods (they
  re-forward every page per query, 11.25 s/query). PAQ's one-coarse-prefill-many-queries is the only
  published(-in-progress) attention-selection architecture native to that regime. Every extension below is
  scored partly on whether it *composes* with this.

---

## 2. Novelty landscape — who already occupies what (Task 4, done first because it gates everything)

### 2.1 Region-level retrieval for documents (the L2 neighborhood)

| Work | Mechanism | Trained? | Selector | End-to-end QA? | Long docs? | Matched budget? |
|---|---|---|---|---|---|---|
| **RegionRAG** ([arXiv:2510.27261](https://arxiv.org/html/2510.27261), Oct 2025, preprint) | Qwen2.5-VL-3B LoRA retriever; query↔patch cosine saliency → threshold → connected-component merge (Chebyshev-BFS) → min bounding rects → crop → generator | **Yes** (global+local contrastive, bbox/pseudo labels) | separate trained retriever | Yes (single-page benchmarks): +3.56 avg acc; InfoVQA crop 63.8 vs full-image 47.9 @512² | **Weak**: LongDocURL R@10 23.2 vs ColQwen2.5 20.1 (+3.2); **no QA reported on long docs** | Partial (crops use 71% of full-image tokens) |
| **Snappy / patch-to-region propagation** ([arXiv:2512.02660](https://arxiv.org/abs/2512.02660)) | ColPali/ColQwen patch MaxSim scores → IoU-weighted propagation onto OCR boxes | No (training-free) | retriever patches + OCR | **No** — localization only (BBox-DocVQA hit-rate; 59.7% IoU@0.5); paper itself flags "no end-to-end QA at matched token budget" as its gap | Within-page only (gold page given) | No |
| **AGREE** ([arXiv:2511.13415](https://arxiv.org/html/2511.13415v2)) | Reader-VLM patch **attention as training supervision** for a ColPali-style retriever (dual loss) | Yes | trained retriever (attention distilled OUT) | No (retrieval only; ViDoRe-V2 +7.0 nDCG@1 over ColQwen2.5) | Page-level only | No |
| **VRAG-RL** ([arXiv:2505.22019](https://arxiv.org/html/2505.22019v1)) / **Doc-V\*** ([arXiv:2604.13731](https://arxiv.org/html/2604.13731v1)) | RL/agentic loop: crop/zoom actions (VRAG-RL) or thumbnail-overview → fetch-page (Doc-V*, **page-level only**, ColQwen retrieval action, T≤8 turns) | **Yes** (RL / two-stage) | reader-as-agent (policy, not attention) | Yes — Doc-V* MMLongBench 42.1 / LongDocURL 56.3 (vs 28.0/32.9 baselines) | Yes | No (5.6–9.2 pages/query, iterative) |
| **MG-RAG / MMRAG-DocQA / MARA / HKRAG** (2025, per survey [arXiv:2510.15253](https://arxiv.org/html/2510.15253v3)) | Hierarchical multi-granularity indexes (page+layout), query-aligned patch aggregation, hybrid masking | Yes | separate retrievers | Mixed | Some | No |
| **MMDocIR** ([arXiv:2501.08828](https://arxiv.org/abs/2501.08828), EMNLP 2025) | **Benchmark**: page-level AND layout-level retrieval labels, 313 long docs | — | — | — | Yes | — |
| **BBox-DocVQA** (Yu et al. 2025, via [survey](https://arxiv.org/html/2510.15253v3)) | **Benchmark**: QA + gold evidence bounding boxes | — | — | — | — | — |
| Single-image training-free cropping: **ViCrop** ([arXiv:2502.17422](https://arxiv.org/pdf/2502.17422), ICLR 2025), **FOCUS** ([arXiv:2506.21710](https://arxiv.org/html/2506.21710v2), NeurIPS 2025), **Zoom-Refine** (2025), **HAVC** | reader-internal attention/gradient/KV relevance maps → crop → re-ask | No | **reader attention** ✓ | Yes (single image: TextVQA/V*-Bench etc.) | **No — one image, no retrieval, no budget** | No |

**The open cell** (checked from three directions — the survey's own text: "no mention of methods using the
reader model's own attention for region selection"; "no matched comparisons between region-level versus
page-level retrieval token costs"; and per-paper reads above):

> **Reader-internal (training-free or lightly calibrated) attention → region selection → end-to-end QA on
> LONG multi-page documents, evaluated at a MATCHED TOKEN BUDGET against page-level SOTA retrieval
> (ColQwen2), in the multi-query amortized regime.**

Every neighbor misses ≥2 coordinates of that cell. RegionRAG is the closest and it is: trained,
retriever-side, single-query, near-flat on long docs, and silent on long-doc QA. The single-image croppers
(ViCrop/FOCUS) prove the *signal* exists in reader attention; AGREE proves it at patch level strongly enough
to train a retriever from it; nobody has *deployed* it as the runtime selector over a long document.

### 2.2 Token-level / KV-side neighborhood (for E2)

- **Quest** ([arXiv:2406.10774](https://arxiv.org/html/2406.10774v1)): query-aware KV **page/block**
  selection at decode, text LLMs, efficiency framing (accuracy-preserving at ~1/16 budget). **ArkVale,
  ShadowKV**: same family + offloading. All text-only.
- **SparseVILA** ([arXiv:2510.17777](https://arxiv.org/pdf/2510.17777)): **the nearest VLM neighbor** —
  "pruning redundant visual tokens during prefill and retrieving only query-relevant tokens during
  decoding"; claims speedups on long-video "while improving accuracy on document-understanding tasks."
  Threats/differences: (i) it **prunes at prefill = commit-once/irreversible** for the pruned mass — our
  confirmatory result (fresh ≫ stale, LB95 +0.126–0.184) is precisely the argument against that; (ii)
  efficiency-vs-own-baseline framing, no comparison against retrieval pipelines (ColPali/ColQwen) on
  long-doc VQA benchmarks; (iii) single-query serving, no prefill-once-ask-many amortization story.
- **VL-Cache, LOOK-M, MEDA** (2024–25): multimodal KV eviction = commit-once; same reversibility contrast.
- **Kamera** ([arXiv:2606.23581](https://arxiv.org/pdf/2606.23581)): position-invariant multimodal KV reuse
  (training-free) — *infrastructure* for multi-query/multi-doc KV reuse, not a selection-accuracy method;
  citable support that the multi-query KV-reuse regime is becoming real.
- **S³-Attention** ([arXiv:2601.17702](https://arxiv.org/pdf/2601.17702v1)): text-side "attention-aligned
  endogenous retrieval" under memory bounds, training-free — the text-world cousin of "the model's own
  attention is the retriever"; no VLM, no doc-VQA.
- **CacheBlend / SIFT / LMCache multimodal**: prefill-reuse systems work — cite as regime evidence.

**Open cell for E2:** *query-aware, reversible, token-level KV selection over a full-res multimodal document
prefill, evaluated for ACCURACY against deployable page-level retrieval (not against its own full-context
twin) on MMLongBench/LongDocURL, amortized over many queries.* SparseVILA is close enough that novelty must
be argued on (reversibility + multi-query amortization + vs-retrieval accuracy evaluation), not on "query-
aware token selection" per se.

### 2.3 Adaptive budget / other CAPS gaps (Task 3)

- **Sufficiency-gated adaptive budget:** CAPS already ships per-query *relative-threshold* filtering
  (θ=0.3 inside top-K; their Table 4). Text-RAG owns adaptive retrieval depth (Adaptive-RAG, Self-RAG,
  CRAG). The un-owned sliver: *stream-level* budget allocation — spend a fixed AVERAGE budget across a
  multi-query stream on one document, allocating per-query by attention-concentration on the shared cached
  prefill. Multi-query-native (CAPS structurally can't express it). **Verdict: real but small — a §-level
  knob, not a paper.** CPU-priceable today (oracle budget policy from cached 2.5/5/10% curves; ColQwen2 at
  2.5/10% is a cheap score-only run).
- **Cross-page-reasoning selection:** killed by our own stratification (PAQ loses BOTH single-gold −0.110
  and multi-gold −0.086 strata). Doc-V*/VRAG-RL own the agentic version. Dead.
- **Calibration-free via better head selection:** QRHead/CAPS Table 5 territory — an ablation (our 3a),
  not novelty.
- **Multi-query amortization strengthening:** the strongest available strengthening is *not* another
  latency table — it is making the amortized artifact do something retrieval cannot: E1 (the cached coarse
  prefill's attention is spatial, ColQwen2's index is per-page) and E2 (the cached KV **is** the document;
  selection becomes free and reversible per decode step). I.e., E1/E2 *are* the strengthening.

---

## 3. E1 — "PAQ-Fovea": reader-attention region selection + foveated native-res re-read (CAPS L2 × L1)

### Mechanism
1. **Per doc, once (amortized):** coarse prefill as today (~70 tok/page thumbnails), KV cached.
2. **Per query (cheap readout):** expert-head question→visual-token attention (3a's head, ICR null-query
   calibrated, 3c) gives simultaneously (i) the page ranking and (ii) a **within-page spatial heatmap** —
   Qwen3-VL visual tokens sit on an addressable H×W grid (Interleaved-MRoPE), so the same readout that ranks
   pages localizes within them at ~8×9-cell granularity per page.
3. **Region formation (anti-fragmentation, all published recipes):** threshold → connected components →
   Chebyshev-radius merge → minimum bounding rectangles with generous padding (RegionRAG's Algorithm-1
   recipe, reused training-free); optional snap-to-layout boxes (Snappy — but note 85% of Snappy's failures
   were OCR segmentation, so prefer pure-visual rects + padding); **always keep the source page's thumbnail
   alongside each crop** (global+local, the Zoom-Refine/DocOwl2 pattern) so headers/captions/axes survive.
4. **Foveated re-read at a MATCHED TOKEN BUDGET:** total re-read budget = exactly the tokens ColQwen2@b=5%
   spends on whole pages. Spend it on top regions across MANY pages, re-encoded at Qwen3-VL native high res.
   At quarter-page regions this triples-to-quadruples page *coverage* at ~2–4× effective resolution on the
   evidence — the budget stops paying for blank page area.

### Why it can beat page-level ColQwen2 (and why it might not)
- **For:** (i) our own oracle says distractor harm is real (oracle-pages > full-context +0.064/+0.035) and
  page-selection is not a ceiling (n_paq_beats_oracle = 28); (ii) RegionRAG: crops beat full-image by up to
  +15.9 acc at matched res caps — precision→accuracy conversion is real; (iii) **the recall attack**: PAQ's
  binding deficit vs ColQwen2 is page recall at b=5% (~0.69 vs 0.754). Region granularity converts the same
  budget from ~2–3 whole pages into evidence-regions from ~8–10 pages — it hedges across the ranking's
  uncertainty exactly where PAQ currently dies. ColQwen2 cannot answer back: its index is page-level, and a
  page-level method at 5% simply cannot cover 8 pages.
- **Against:** (i) coarse-prefill heatmaps at ~70 tok/page may be too blurry or sink-dominated to localize
  (ViCrop/FOCUS operate at far higher per-image token counts); (ii) fragmentation on cross-page/multi-hop
  (33% of MMLongBench) and on CHA/figure questions (a crop that cuts a legend is worse than the whole page);
  (iii) the ask is ~+0.14 total swing vs current PAQ (close −0.10, then +0.04 for LB95) — the largest ask on
  the table, though it stacks with 3a/3b/3c (+0.03–0.06 expected).

### Novelty vs CAPS and vs the field
Attacks CAPS's L2 by *their own* framing, using the mechanism class they introduced but in the regime they
concede (multi-query, amortized) and at the granularity they name as open — while every 2025–26 region
method is trained + retriever-side + long-doc-weak (§2.1). The claim sentence that nobody owns:
*"at a matched token budget on long documents, the reader's own amortized attention selects sub-page regions
that beat a SOTA page-level retriever's whole pages."*

### Cheapest kill-gate chain (our stack: Qwen3-VL-8B, one 96GB GPU, MMLongBench/LongDocURL)
1. **Free rider on the already-planned feature dump:** the 3a/3b score-only GPU pass must simply NOT
   aggregate over patches — dump per-head question→patch maps. Zero extra GPU.
2. **CPU localization sanity (half day):** do coarse-heatmap maxima fall in gold layout regions? Score on
   MMDocIR's layout-level labels / BBox-DocVQA pages (off our eval docs — no adaptation leak). Gate: hit-rate
   at IoU@0.25 meaningfully above area-proportional chance. If the heatmap can't localize at 70 tok/page,
   test at 2×/4× res from the same dump before declaring death.
3. **Screen (ONE GPU pass, ~150–200 q):** PAQ-Fovea @5%-token-budget vs ColQwen2-fresh pages @5% (cached
   scores — no retriever run needed). Include the two ablation arms that reviewers will demand and that
   protect us: **ColQwen2-patch-region arm** (Snappy-style crops from ColQwen2's own patch scores — if THIS
   wins, the reader-attention story dies and the result decays to "region budgeting helps," which RegionRAG
   half-owns → stop) and **crop-without-thumbnail arm** (fragmentation cost, measured).
4. Only on a passing screen: confirmatory + the calibrated (PAQ-T) scorer underneath.

### Honest odds
P(localization sane at coarse res) ≈ 0.5–0.6 · P(region-budget > page-budget | localization) ≈ 0.6 ·
P(closes the full −0.10 AND clears LB95 vs ColQwen2) ≈ 0.5 → **outright beat ~15–25%**. Cascade variant
(regions selected within ColQwen2's top-15% shortlist — recall 0.84/0.76 at 3b — then foveated re-read at
5% budget) trades some novelty for **~30–35%**, and still beats a defined baseline (ColQwen2 pages, matched
budget) with the reader-attention region step as the identifiable novel component.

### Over-optimism flags
- ViCrop/FOCUS gains concentrate on *small-detail* questions; MMLongBench is heavy on charts/layout where
  crops can amputate context — the thumbnail-alongside mitigation is load-bearing, and it spends budget.
- Extractive-scoring artifacts: answers needing units/captions from outside the crop will read as method
  failures.
- The heatmap may be right for the wrong reason (position bias, sinks) — the ICR null-query subtraction and
  the wrong-query control (our F41 discipline) are mandatory before believing any localization number.
- RegionRAG's long-doc collapse (+3 R@10) is a warning that region signals get *harder* as the candidate
  pool grows, not easier — our coarse-prefill ranking has to carry cross-page discrimination first.

---

## 4. E2 — "PAQ-KV": token-granularity prefill-once-ask-many (reversibility all the way down)

### Mechanism
Invert the budget allocation: pay a **full/high-res prefill ONCE per document** (rational *only* under
multi-query amortization — this is where our regime stops being a framing and becomes load-bearing), cache
the KV (offload CPU-side if needed, ShadowKV-style; a ~50-page doc at high res ≈ 50–100K tokens of KV —
several GB, feasible on the 96GB box). Per query: **Quest-style query-aware block selection** — each decode
step attends to the top ~5% of KV blocks by query-conditioned criticality — plus our per-query re-selection
across queries. No re-read, no re-encoding, and **zero fragmentation by construction**: the whole document's
KV exists; unselected tokens are simply not attended this step, and the selection is reversible per token,
per head, per step — the logical endpoint of the reversibility mechanism the confirmatory just isolated
(fresh ≫ stale at page level; E2 makes "fresh" free at token level).

### Why this is the best-priced beat on the table
**Its accuracy target already beats the baseline in our own confirmatory:** full-context 0.546/0.397 vs
ColQwen2-fresh 0.512/0.328 (+0.033/+0.069). Quest's text-world claim is accuracy-preserving selection at
~1/16 budget; if that transfers even approximately, PAQ-KV ≈ full-context accuracy at a 5% per-step
attention budget → beats the SOTA retrieval pipeline at matched nominal budget without needing ANY new
selection intelligence beyond block-level attention estimation. Upside above full-context exists (oracle >
full by +0.064/+0.035 — selection can denoise); downside is the thin longdocurl margin (+0.033 evaporates
if block selection costs 2–3 pts, which Quest-family methods do lose on multi-hop/aggregation — and
MMLongBench is 33% cross-page).

### Novelty vs CAPS / SparseVILA / Quest — where it's genuinely thin and how to argue it
- vs CAPS: different regime entirely (no per-query re-forwarding, no page granularity, native multi-query).
- vs Quest/ArkVale: text→VLM transfer is not novel *per se*; M-RoPE + DeepStack make the port non-trivial
  engineering but engineering isn't novelty.
- vs **SparseVILA** (the real neighbor): they prune at prefill (irreversible) + retrieve at decode, frame as
  efficiency-vs-own-full-context, never compare against deployable retrieval pipelines on long-doc VQA. Our
  claims they don't own: (i) **reversible beats commit-once** at token level (extends our page-level
  confirmatory — a *mechanism* claim with our own published-quality evidence behind it), (ii) **accuracy vs
  ColQwen2-RAG at matched per-query budget on MMLongBench/LongDocURL** (a comparison no KV paper makes),
  (iii) prefill-once-ask-many amortized accounting (Kamera/LMCache show the serving world is moving here).
- Honest framing: *"in the multi-query regime, token-level reversible KV selection dominates page-level
  retrieval at matched per-query token budget — retrieval's page quantization, not selection quality, is
  the binding constraint."* If true, that is a method beat with a mechanism story. If a reviewer says "your
  accuracy is the base model's, your contribution is serving" — the answer is the matched-budget comparison:
  at 5% per-query budget, ColQwen2-RAG scores 0.512/0.328 and PAQ-KV scores ~full-context; the *method* is
  what turns 5% into full-context quality.

### Cheapest kill-gate chain
1. **Zero-compute pricing (done — this note):** margin = full − ColQwen2 = +0.033/+0.069; needs selection
   loss < ~1 pt on longdocurl to keep per-cell LB95 plausible. Thin. Accept before building.
2. **Engineering spike (2–4 days, the real risk):** minimal block-top-k attention for Qwen3-VL-8B (eager
   path; DeepStack's injected layers need a decision — select on LLM-side KV only; M-RoPE block metadata =
   min/max key trick from Quest). No training.
3. **Screen (1 GPU-day, 150–200 q):** PAQ-KV@5% vs cached full-context and cached ColQwen2-fresh arms.
   Gates: (a) within ~1 pt of full-context per cell — else dead on longdocurl; (b) beats ColQwen2 pointwise
   both cells. Include budget curve (2.5/5/10%) — monotone approach to full is the signature.
4. Confirmatory + honest efficiency/memory table (prefill FLOPs, KV bytes/doc, break-even queries-per-doc
   vs ColQwen2's index+query-encode — Sol's cold/warm accounting requirements apply verbatim).

### Honest odds
P(engineering lands cleanly) ≈ 0.7 · P(≤1 pt selection loss on longdocurl) ≈ 0.5 · P(both-cell LB95>0 vs
ColQwen2 at confirmatory n) ≈ 0.7–0.8 → **~25–35%**. Pooled-only win (mmlongdoc carries it): ~40–45%.
Failure modes are all informative: a 2–3 pt selection loss reproduces the Quest-multi-hop weakness on
visual docs (publishable as analysis but forbidden as a headline under the mandate).

### Over-optimism flags
- The +0.033 longdocurl margin is INSIDE our CI half-width (~0.03) — a per-cell LB95>0 there requires
  landing essentially AT full-context. Say this out loud in any go/no-go.
- Full-res prefill cost demolishes PAQ's "cheap coarse prefill" story — the paper must own the trade
  (amortization break-even honestly computed; at 11.3 q/doc on MMLongBench-style loads it likely clears).
- "Improving accuracy on document-understanding" in SparseVILA's abstract — if their doc numbers turn out
  to include a long-doc benchmark, novelty claim (ii) shrinks; verify their eval tables before writing.
- DeepStack: multi-level ViT injection means visual information enters at several LLM layers; block
  criticality estimated at one layer may miss it — the spike must validate on a 5-doc smoke before the
  screen.

---

## 5. E3 (distant third) — stream-level adaptive budget on the shared prefill

Fixed AVERAGE budget across a document's query stream; per-query allocation by attention concentration
(entropy) on the cached coarse prefill; matched-average-budget comparison vs fixed-b ColQwen2. CAPS's
per-query threshold filtering can't do stream-level allocation (single-query architecture); text-RAG's
adaptive-depth work is single-query too. **CPU-priceable today** (oracle budget policy from cached PAQ
2.5/5/10 curves + a cheap ColQwen2 score-only run at 2.5/10). Odds the oracle ceiling is fat: ~45%; realized
deployable trigger: ~25–30%. **Not a paper — a section.** Fold into whichever of E1/E2 ships; it is also the
natural home of the "amortization strengthening" ask.

---

## 6. Ranked shortlist

| # | Extension | Novelty vs CAPS | Defined-baseline beat | Cheapest kill-gate | Honest odds (outright beat) |
|---|---|---|---|---|---|
| **1 (EV)** | **E2 PAQ-KV** — token-level reversible KV selection over an amortized full-res prefill | regime + granularity CAPS can't express; SparseVILA adjacency is the risk, answered by reversibility + vs-retrieval accuracy eval | PAQ-KV@5% > ColQwen2-fresh@5%, both cells, LB95>0 — target accuracy (full-context) ALREADY above baseline in our confirmatory | engineering spike → 150-q screen vs two CACHED arms (≈1 GPU-day after spike) | **25–35%** (40–45% pooled-only) |
| **2 (novelty)** | **E1 PAQ-Fovea** — reader-attention region selection + foveated native-res re-read at matched token budget | CAPS's own named open problem (L2), solved with their mechanism class in the regime they concede; open cell triple-confirmed (§2.1) | PAQ-Fovea@5%-tokens > ColQwen2 pages@5%-tokens | free-rider patch dump → CPU localization sanity (MMDocIR/BBox-DocVQA) → one-pass 150-q screen incl. ColQwen2-patch-region control | **15–25%** (30–35% as shortlist-cascade) |
| 3 | E3 stream-budget adaptivity | small, multi-query-native sliver | matched-AVERAGE-budget beat | pure CPU today | 25–30%, section-sized |

**Composition:** E1 and E2 are the same thesis at two operating points — *reversible reader-internal
selection below page granularity* — and share the umbrella with the confirmed page-level reversibility
result (page → region → token). If both screens pass, the paper is the granularity spectrum with the
mandate's beat carried by whichever arm clears LB95; if only one passes, it headlines alone with the other
as an ablation/negative. Both consume the SAME first GPU artifact (the 3a/3b feature dump with patch maps
kept), so the marginal scouting cost of keeping both alive to their screens is one engineering spike (E2)
plus zero extra dump compute (E1).

## 7. Single highest-EV move

**Extend the already-planned score-only feature dump to keep per-head question→patch maps (zero extra GPU),
and in parallel run the E2 engineering spike.** Then the two screens (each ~1 GPU-day, both against cached
baseline arms) price everything: E1's localization sanity falls out of the dump on CPU; E2's screen is the
single most probable path to the mandate's "beats a defined baseline." Decision tree: E2 screen ≥
full−1pt & > ColQwen2 both cells → fund E2 confirmatory as the headline, E1 becomes the novelty
differentiator if its screen also passes; E2 screen fails on longdocurl margin → E1-cascade (30–35%) is the
surviving beat; both fail → the honest position is PAQ-T (prior note, 20–25%) or return to the human on
scope.

## 8. Blunt verdict

- **Is there a genuine beats-a-defined-baseline contribution CAPS/ColQwen2 don't own? Yes — but only below
  page granularity, and nothing is better than ~1-in-3.** The page-level game is over (CAPS owns the method,
  ColQwen3/ColModernVBERT keep raising the retriever bar). The sub-page × multi-query cell is real, open
  (triple-confirmed against an Oct-2025 survey and per-paper reads), and matches our confirmed mechanism
  (reversibility) — but E1 needs the largest accuracy swing of any route we've priced, and E2's margin on
  longdocurl is inside the CI. Anyone selling either at >40% is over-fitting to hope.
- **L1 (high-res) is not a contribution — it is E1's fuel.** Never let it headline.
- **The single sentence to build toward:** "Page-level retrieval quantizes evidence to whole pages;
  a reader that has already prefilled the document once can re-select — reversibly, per query — at region
  or token granularity, and at a matched budget that is worth more than a better page ranking." E2 tests
  the token clause, E1 the region clause, and the existing confirmatory already proved the re-selection
  clause. If neither clause survives its screen, the mandate cannot be met on this benchmark pair and that
  should be said to the human plainly.

## Sources
- CAPS: https://aclanthology.org/2026.acl-long.1117.pdf (limitations verbatim per task brief)
- RegionRAG: https://arxiv.org/html/2510.27261 · Snappy/patch-to-region: https://arxiv.org/abs/2512.02660
- AGREE: https://arxiv.org/html/2511.13415v2 · MMDocIR: https://arxiv.org/abs/2501.08828
- Doc-V*: https://arxiv.org/html/2604.13731v1 · VRAG-RL: https://arxiv.org/html/2505.22019v1
- Survey (MM doc-RAG): https://arxiv.org/html/2510.15253v3 · Multi-granularity evidence: https://arxiv.org/html/2605.15019
- ViCrop (ICLR 2025): https://arxiv.org/pdf/2502.17422 · FOCUS (NeurIPS 2025): https://arxiv.org/html/2506.21710v2 · Zoom-Refine: https://www.researchgate.net/publication/392372010
- Quest: https://arxiv.org/html/2406.10774v1 · SparseVILA: https://arxiv.org/pdf/2510.17777 · Kamera: https://arxiv.org/pdf/2606.23581 · S³-Attention: https://arxiv.org/pdf/2601.17702v1
- VLCache: https://arxiv.org/pdf/2512.12977 · Qwen3-VL TR: https://arxiv.org/abs/2511.21631
- (Fetched-summary-only, verify exact numbers before citing in a paper: RegionRAG LongDocURL table, SparseVILA doc-benchmark list, Zoom-Refine details, S³-Attention benchmarks.)
