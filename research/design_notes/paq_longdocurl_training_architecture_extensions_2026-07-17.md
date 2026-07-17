# PAQ beyond selection: a credible standalone route past ColQwen2 on LongDocURL

**Date:** 2026-07-17  
**Scope:** ideation, literature, and implementable design only. No GPU runs were performed. The sealed held-out pin was not read or used.

## Executive recommendation

Build **PAQ-ALR**, a mask-matched reader adapter for Qwen3-VL-8B:

1. prefill the document once with the frozen base model;
2. activate a small **suffix-only LoRA** only for question and answer tokens;
3. train that adapter under PAQ's real restricted-attention mask to produce a structured
   **Analysis–Localization–Reasoning (ALR)** trace and final answer;
4. supervise page/block grounding, table/header/caption structure, and agreement between different sparse masks
   that contain the same evidence;
5. retain reversible per-query block selection and unchanged M-RoPE positions.

The suffix-only condition is important. It leaves the full-document KV cache independent of the adapter, so one
prefill remains reusable across questions and even across adapter optimizer steps during training. The adapter
learns to *read the fragmented interface* rather than changing the cached document representation.

This is the only candidate with a literature-supported effect comfortably larger than the approximately
**+2.1 accuracy points PAQ still needs** to reach a planning target of total delta about +0.04 versus ColQwen2.
DocSeeker's closest controlled comparison reports **49.1 vs 42.7 on LongDocURL** for structured ALR SFT versus
ordinary short-answer SFT (+6.4 points), with another +2.6 from evidence-aware GRPO. Its training documents came
from MP-DocVQA and DUDE, making LongDocURL out of domain. The transfer to Qwen3-VL, LoRA, and PAQ masks is not
guaranteed, but even a heavily discounted fraction of that gain would be sufficient.

**Projected PAQ-ALR gain over current PAQ:** +0.025 to +0.050 accuracy.  
**Projected total delta versus current ColQwen2:** +0.044 to +0.069.  
**Subjective p(doc-cluster LB95 > 0 on the 80-doc DEV set):** 0.35–0.50.  
**Subjective p(clears after one pre-registered auxiliary, if PAQ-ALR is close):** 0.45–0.60.

The honest first action remains the already-built **P0 miss-anatomy probe**, because it costs only about 2–3
GPU-hours and simultaneously kills or graduates structure completion and iterative reading. The first decisive
probe of the headline method is then a 2–3K-example PAQ-ALR QLoRA screen.

---

## 1. Reframing the wall correctly

### 1.1 What must improve

On 80 LongDocURL documents / 463 questions:

| method | accuracy |
|---|---:|
| ColQwen2 retrieval + reader | 0.5124 |
| full-context reader | 0.5141 |
| PAQ-KV @ 5% | 0.5315 |
| gold-page oracle | 0.6092 |

Current PAQ−ColQwen2 is **+0.0191**, with doc-cluster bootstrap **LB95 −0.0192**.

The often-used +0.04 number is a **planning approximation for total method−ColQwen2 delta**, not +0.04
additional gain over PAQ. Holding variance roughly fixed, a candidate needs about

`0.5124 + 0.040 − 0.5315 = +0.0209`

incremental accuracy over PAQ. It should target at least +0.025 to leave margin. The actual gate is always the
frozen percentile bootstrap `cluster_lb95`; method-specific per-document variance can move the required point
delta, so no normal-SE calculation is itself a pass criterion.

The earlier CPU note also over-killed several selection ideas. A perfect V0∨V1 answer chooser has total delta
+0.0403 and LB95 +0.0034 versus ColQwen2, so it technically clears. It is nevertheless undeployable and
knife-edge. Budget and geometry unions on only 30 documents are inconclusive rather than mathematically
impossible. None changes the practical conclusion: no known **deployable** pure selector has comfortable
headroom.

### 1.2 Why this is a conversion problem

The joint error census is decisive:

- 39.1% of questions fail under both PAQ and native-resolution gold pages;
- only 10.4% are PAQ-wrong / gold-page-correct;
- 2.2% are PAQ-correct / gold-page-wrong, so the gold-page arm is not a strict ceiling;
- large documents are a flat low-leverage regime: increasing the selected budget does not help;
- PAQ degrades especially on two- and three-gold-page questions;
- LongDocURL is dominated by reports, tables, charts, captions, units, and row/column relations.

The reader often has either the correct evidence or a close fragment but cannot convert it into the normalized
answer. A table value without its year/header, or a figure patch without its caption, is retrieved yet
semantically incomplete.

Recent literature says this is trainable:

- **DocSeeker** turns final-answer supervision into Analysis–Localization–Reasoning traces and improves
  LongDocURL from 42.7 (short-answer SFT) to 49.1 (ALR SFT), then 51.7 with evidence-aware GRPO.
- **How to Train Your Long-Context Visual Document Model** finds that explicit page indices used during both
  training and evaluation add +2.8 on MMLongBench-Doc-C and +2.8 on its visual long-context average. Adding
  indices only at evaluation is not reliably helpful.
- **DocR1** reports a +6.93 average multi-page gain from evidence-page-guided GRPO with only 4.8K training
  examples.
- **Doc-V\*** and **MM-Doc-R1** find that trained sequential evidence aggregation, not simply exposing more
  pages, is the effective long-document behavior.

The important distinction is therefore:

> PAQ should not merely select better evidence. It should train the reader to localize, structurally complete,
> and convert evidence under the exact sparse interface used at inference.

### 1.3 Fairness hazard

A generic reader improvement can also improve ColQwen2-selected pages. That would produce a stronger system,
but weak evidence that PAQ itself caused the win.

Every trained-reader candidate must report two controls:

1. **mandate comparison:** PAQ variant versus the frozen current ColQwen2 pipeline;
2. **parity comparison:** PAQ variant versus ColQwen2 pages decoded with the **same reader adapter and answer
   format**.

If the adapter's gain transfers almost completely to ColQwen2 pages, the result is a reader-tuning win rather
than a PAQ-interface win. PAQ-ALR is designed to create a differential by training on fragmented below-page
masks, but this must be measured, not assumed.

---

## 2. Ranked shortlist

| rank | extension | incremental gain over PAQ | decisive cost | p(clears alone) |
|---:|---|---:|---:|---:|
| 1 | **PAQ-ALR suffix-only mask-matched adapter** | +0.025 to +0.050 | 6–12 GPU-h screen | 0.35–0.50 |
| 2 | **PAQ-STRUCT-3: learned three-tier structural mask** | +0.010 to +0.030 | inside P0, then 4–6 GPU-h | 0.10–0.20 |
| 3 | **PAQ-VERA: entropy-triggered evidence ledger** | +0.010 to +0.030 | 2–4 GPU-h screen | 0.10–0.25 |
| 4 | **PAQ-R2: structured iterative re-selection** | +0.005 to +0.020 overall | inside P0, then 5–8 GPU-h | 0.05–0.15 |
| 5 | **PAQ-EASE: cache-preserving query-only TTT** | +0.010 to +0.030 | 3–5 GPU-h screen | 0.10–0.25 |
| 6 | **Evidence-aware GRPO after successful SFT** | +0.005 to +0.020 | 20+ GPU-h, uncertain | not first-line |
| 7 | subspace/layout scorer + norm-derived budget | +0.000 to +0.015 | 2–4 GPU-h | <0.10 |

These effects are not additive. PAQ-STRUCT-3 is partly included in PAQ-ALR training; PAQ-VERA and PAQ-R2 can
rescue overlapping multi-hop failures. A final configuration must be frozen before the full 80-document run.

---

## 3. Candidate 1 — PAQ-ALR

### 3.1 Mechanism

Add low-rank adapters that are active only when processing positions `>= ctx_end`:

```text
document prefill: frozen Qwen3-VL-8B -> reusable base KV
question preview: base weights + suffix adapter
restricted answer decode: base weights + suffix adapter
after query: crop suffix KV back to ctx_end
```

For a suffix hidden state `h`, query projection becomes

`q = (W_Q + B_Q A_Q) h`,

while document keys and values remain those produced by the frozen prefill. Start with rank-16 adapters on
`q_proj` and `o_proj`; add rank-16 MLP adapters only if the conversion screen underfits. Do not initially adapt
document-side K/V or the vision encoder.

This architecture has four advantages:

1. preserves prefill-once / ask-many;
2. permits one frozen document cache to be reused after adapter optimizer updates;
3. directly trains question-to-evidence access and evidence-to-answer conversion;
4. avoids gathering or M-RoPE re-indexing.

Add explicit textual page anchors before each page image during both training and inference:

```text
<page_id>17</page_id> <image>
```

The anchor tokens stay in PAQ's always-visible scaffold. This gives the reader a stable language handle for
cross-page ALR traces and follows the +2.8-point page-index result in the visual long-context training study.

### 3.2 Training examples and masks

Use only provenance-clean, off-benchmark data:

- MP-DocVQA and DUDE as the core, matching DocSeeker;
- EviBench / DocR1 data where licenses permit;
- MMDocIR or region-grounded document QA for page/layout labels;
- table-heavy ChartQA, FinQA/TAT-QA-derived rendered pages, and InfographicVQA;
- synthetic multi-page tables made by splitting headers, row labels, values, units, and footnotes across
  separate blocks/pages.

For each document, prefill once and train several questions against the same detached cache. Use a curriculum:

1. **gold-complete mask:** gold evidence plus structural companions;
2. **gold-fragmented mask:** answer-bearing block with some headers/captions omitted;
3. **PAQ-noisy mask:** current V0 selection, with controlled insertion of gold evidence during early training;
4. **hard negative mask:** visually or lexically similar wrong rows/years/pages;
5. **multi-hop mask:** one evidence hop present, second hop initially absent.

Suggested mix after warm-up: 25% gold-complete, 35% gold-fragmented, 30% PAQ-noisy, 10% hard-negative or
multi-hop. Sample realized visibility from 3%–8% so the adapter does not overfit exactly 5%.

Teacher traces should be generated from gold evidence plus a few same-document distractors, never from evaluation
documents. Require the following compact format:

```text
analysis: answer type and required fields
evidence: page ids, region ids, quoted labels/values
structure: row header, column header/year, unit/caption
reasoning: short derivation
answer: benchmark-normalized answer only
```

At evaluation, the visible trace can be suppressed if latency matters; train an answer-only control to determine
whether internalized ALR or extra tokens cause the gain.

### 3.3 Objective

Use

`L = L_gen + 0.4 L_loc + 0.2 L_struct + 0.1 L_cons`.

- `L_gen`: autoregressive loss on ALR trace and final answer, upweighting final-answer tokens.
- `L_loc`: KL or cross-entropy that moves designated evidence-query attention toward gold page/block positions.
- `L_struct`: prediction of page, row/column label, year, unit, caption, and answer type when annotated.
- `L_cons`: symmetric KL between final-answer logits for two sparse masks that contain equivalent evidence.

An optional full-context self-distillation term is

`KL(p_base(answer | gold/full evidence) || p_adapter(answer | PAQ mask))`.

This is preferable to generic next-token training because it directly asks the sparse reader to preserve the
teacher's answer distribution. Do not trust attention alignment alone: the failed L21.H18 experiment already
shows that retrieval-looking attention is not sufficient for answer accuracy.

### 3.4 Implementation

Additive hooks:

- `scripts/paqc_spike.py::prefill_context` — produce the detached frozen document cache;
- `preview_tok_scores` — run preview with suffix adapter active;
- `restricted_decode` — enable suffix adapter and compute ALR/final-answer loss under the 4D mask;
- `allowed_from_blocks` — generate training masks and structural companions;
- `grid_dims_from_inputs` — map page-local visual tokens to rows/columns;
- new adapter context manager keyed on `ctx_end`, so document prefill cannot accidentally activate LoRA.

Before any training:

- prove adapter-off decoding is token-identical to current PAQ;
- prove adapter-on at zero initialization is token-identical;
- rerun 100%-keep identity;
- test that cropping restores the reusable document cache;
- test that optimizer updates do not alter cached document K/V.

Suggested screen:

- QLoRA 4-bit base, bf16 compute;
- rank 16, alpha 32, dropout 0.05;
- `q_proj,o_proj` first;
- 2–3K examples, two epochs;
- AdamW, learning-rate sweep fixed in advance to at most two values;
- one off-benchmark validation split grouped by document;
- one seed for kill-screen, three seeds only after graduation.

The full candidate can use 10–20K examples. DocSeeker found a monotonic data-size trend through 13K ALR examples,
while DocR1 demonstrates that 4.8K grounded examples can already move multi-page performance.

### 3.5 Cheap go/no-go gate

**Stage A — off-benchmark conversion gate (training + validation, 6–12 GPU-h):**

Go only if all hold:

- restricted-mask document-grouped accuracy improves by at least +0.03;
- full/gold-evidence accuracy does not fall by more than 0.01;
- table/layout and multi-page strata both improve;
- at least half the gain survives when masks come from frozen PAQ V0 rather than gold.

**Stage B — frozen LongDocURL screen:**

- freeze checkpoint, prompt, mask recipe, and answer normalizer before scoring;
- require at least **12 net rescues per 463-query equivalent** (about +0.026);
- require gains across at least 15 documents and no new large-doc negative tail;
- run the same adapter on ColQwen2-selected pages; kill the PAQ-specific claim if it captures almost all of the
  gain and PAQ-ALR does not retain a positive differential.

Only then run all 80 DEV documents with the frozen `cluster_lb95`.

### 3.6 Why it may fail

- DocSeeker is Qwen2.5-VL-7B full tuning at much larger compute; LoRA on Qwen3-VL may capture less.
- MP-DocVQA/DUDE are shorter than LongDocURL and may not teach 25–100-page interference.
- teacher traces can teach verbose format rather than conversion;
- suffix-only adapters cannot repair information already lost in frozen document K/V;
- the same adapter may improve ColQwen2 pages equally;
- answer normalization gains can masquerade as reasoning gains.

These are why the projected gain is +2.5–5.0 rather than simply copying DocSeeker's +6.4.

### 3.7 Novelty

ALR and evidence-grounded SFT are known. The new combination is:

- **below-page, reversible KV selection**;
- **training under the actual 4D restricted-attention mask**;
- a **suffix-only cache-independent adapter** preserving prefill-once/ask-many;
- block- and structure-level conversion supervision rather than page retrieval;
- consistency across alternative sparse views of the same evidence.

That is a PAQ method, not a ColQwen2 wrapper.

---

## 4. Candidate 2 — PAQ-STRUCT-3: a learned three-tier mask

### Mechanism

Replace binary selected/unselected visibility with three evidence classes:

1. **core blocks** selected by PAQ: attention bias 0;
2. **structural companions**: bias `−β`, with `β > 0`;
3. **all other content**: `−∞`.

Companions are deterministic and charged to the budget:

- same-page ±1 block halo;
- page anchor;
- top row-band and left label-band for a selected table tile;
- caption/legend neighborhood for figure-like regions;
- at least one block per selected page for multi-page questions.

Use `image_grid_thw` and tile positions first. A runtime layout detector is not required for the initial method and
would create an unnecessary wrapper concern. Train PAQ-ALR with the same three-tier mask so `β` has a learned
meaning rather than being an inference-only trick.

### Why LongDocURL

It targets semantic incompleteness: value without header, number without units, figure without caption. It differs
from the dead tile∨stripe union because it can produce a new answer from a structurally complete context; it is
not choosing between two existing decodes.

### Gate and effect

The current P0 harness already implements promotion, halo, and header completion under a 7.5% realized cap.

Go if, on the pre-registered P0 screen:

- high-recall conversion misses are rescued at least 25% of the time;
- losses among previously correct controls are ≤5%;
- realized visibility remains ≤7.5%;
- rescue is concentrated in Table/Layout/Figure answer-source strata.

Projected standalone gain: +0.010 to +0.030.  
Cost: included in P0, then 4–6 GPU-hours for a full confirmation.  
Novelty: moderate; sparse masks are known, but layout-complete reversible KV visibility is not established.

---

## 5. Candidate 3 — PAQ-VERA: entropy-triggered evidence ledger

### Mechanism

The initial question preview is not necessarily the moment when the model knows what it needs. VERA reports that
sparse Visual Evidence Retrieval heads become informative near high-entropy generation tokens and obtains about
20% relative average improvement across five long-context VLM evaluations by explicitly verbalizing attended
visual evidence.

Adapt that mechanism without an external retriever:

1. decode a short analysis until the first entropy spike or a fixed 16-token cap;
2. at the spike, capture generated-token attention from a small pre-registered set of VER heads;
3. re-rank only the existing PAQ cache, then add structural companions;
4. decode a compact evidence ledger: page, label, value, unit, unresolved field;
5. answer from the ledger plus the newly restricted cache.

This is reversibility *inside* a query and uses the reader's later information need, not a fixed sharp head as the
original scorer. It therefore does not re-propose L21.H18 as a replacement scorer.

### Gate and effect

On 30 representative documents, require:

- +0.015 net accuracy over PAQ;
- entropy gating to trigger on fewer than 60% of queries;
- no more than 2× median per-query decode latency;
- rescue on high-recall/failed-decode cases, not merely selection misses.

Projected gain: +0.010 to +0.030.  
Cost: 2–4 GPU-hours after instrumentation.  
Risk: VERA's evidence verbalization may depend on OCR-like extraction unavailable from fragmented visual K/V;
entropy can reflect answer uncertainty rather than a retrieval event.

---

## 6. Candidate 4 — PAQ-R2: structured iterative re-selection

### Mechanism

The existing C-ITER draft concatenation is a useful baseline but invites query drift. Replace free-form draft text
with a constrained state:

```text
known entities/years/units:
evidence pages:
missing field:
verification query:
```

Run:

1. initial PAQ selection and short ALR draft;
2. preview only `original question + missing field + verification query`;
3. select a second block set;
4. union with first-hop evidence under a fixed total budget or evict redundant blocks;
5. add structural companions and decode the final answer.

Trigger only for predicted multi-page evidence, unresolved table dimensions, low confidence, or disagreement
between extracted value and draft answer.

### Why LongDocURL

PAQ's 2-page accuracy is 0.462 versus 0.535 for the gold-page oracle. Doc-V\*, Doc-React, IRCoT, and MM-Doc-R1
all support interleaving evidence acquisition with reasoning for multi-hop questions. The novelty is performing
that loop over one retained full-context cache.

### Gate and effect

P0 graduates it only if:

- at least one-third of targeted misses are rescued;
- damage on current-correct controls is ≤5%;
- second-pass gold-page/block movement is positive;
- a confidence-gated version beats always-two-pass.

Projected overall gain: +0.005 to +0.020, larger on ≥2-page questions.  
Cost: included in P0; 5–8 GPU-hours for full-set confirmation.  
Main risk: query drift and overlapping rescues with PAQ-VERA.

---

## 7. Candidate 5 — PAQ-EASE: query-only test-time adaptation

### Mechanism

EASE-TTT and qTTT expose an unusually compatible property: adapting only query projections leaves cached K/V
valid. EASE-TTT uses rank-8 query LoRA, 15 AdamW steps at 1e-4, and KL alignment to a soft evidence-position
distribution; it beats chunk next-token adaptation on all three reported ablations.

For each PAQ query:

1. initialize a temporary rank-8 Q-only adapter from the PAQ-ALR checkpoint or zero;
2. turn PAQ block scores plus structural companions into a normalized soft target `π`;
3. take 5 adaptation steps minimizing `KL(π || attention)` at one pre-registered layer;
4. decode under the restricted mask;
5. discard the temporary update before the next query.

The document cache remains reusable. Use score-weighted targets, not a uniform target over every selected block.

### Why it is not ranked higher

EASE-TTT is text-only, uses models no larger than 1.7B and contexts ≤32K, and finally generates from full context.
PAQ has visual K/V, an 8B reader, 30K–200K tokens, and a hard mask. Generic next-token TTT is especially
unpromising because visual cache positions do not provide language-model targets. Attention-KL is the only
plausible first objective.

### Gate and effect

Run five steps on 30 documents. Go only if:

- net gain ≥0.015;
- gains survive resetting the adapter each query;
- median query latency is acceptable and peak memory stays below the fresh-process limit;
- a random-block target does not reproduce the gain.

Projected gain: +0.010 to +0.030, high uncertainty.  
Cost: 3–5 GPU-hours.  
Novelty: high for a VLM and PAQ cache, but evidence is least mature.

---

## 8. Candidate 6 — evidence-aware GRPO

If PAQ-ALR SFT succeeds but lands near the boundary, optimize:

`R = 0.1 R_format + 0.3 R_evidence + 0.6 R_answer`.

`R_evidence` should be page/block F2-like recall with a penalty for ungrounded cited blocks. Use a strict
grounding gate before answer reward, following the verifier-alignment lesson that noisy outcome rewards are easy
to exploit. Groups of 4–8 and LoRA-only policy updates are the practical minimum.

DocSeeker gains +2.6 LongDocURL after ALR SFT, and DocR1 supports evidence-page-guided GRPO, but both used much
more compute than available here. On one 96-GB GPU this is a follow-up, not the cheapest probe.

Projected incremental gain after SFT: +0.005 to +0.020.  
Kill if evidence reward and answer reward decorrelate on held-out documents or if rollout variance prevents a
stable gain within a fixed compute budget.

---

## 9. Candidate 7 — scorer math and adaptive budget

Two mechanisms are scientifically interesting:

- **STaR-KV:** per-subspace attention↔2-D-coordinate mutual information and entropy-derived score temperature;
- **ReFreeKV:** stop pruning when retained attention-matrix Frobenius norm would fall below 99%.

A PAQ port would score GQA subspaces separately, compute MI with page-local `(row,column)` token coordinates,
then allocate a per-query budget by norm retention. It avoids a tuned fixed-5% criticism.

Do not make this the headline lane:

- STaR-KV's exceed-full-cache result is only 49.94 vs 49.75 on short GUI sequences;
- ReFreeKV's +2.63 uses about 76% of the text cache, not PAQ's 5%;
- the longdocurl selector unions already show limited differential headroom;
- its text positional prior does not transfer to M-RoPE.

Use it only if P0 shows that many misses have low evidence recall despite a conversion-capable reader.

Projected gain: 0 to +0.015.  
Cheap gate: compute MI/norm curves from existing preview attentions; reject if gold-block recall at matched
realized budget does not improve materially before decoding.

---

## 10. Position and scale ideas: useful ablations, not primary methods

### Compact position layouts

Compact visible-position re-indexing (EPL/CPL-style) may reduce long-context positional dead zones, but changing
visual positions is exactly where M-RoPE can break. PAQ's current no-gather/full-position design is an asset.
Treat compact positions as a cheap identity/ablation arm only, never as the first build. It must pass image-grid
M-RoPE consistency and 100%-keep identity before accuracy testing.

### Larger or thinking reader

A larger reader may convert evidence better, but "use a larger model" is not a method and changes the compute
comparison. A thinking checkpoint can be used as a teacher for PAQ-ALR traces. The deployable claim should remain
the 8B suffix-adapter recipe.

### Soft memory or gist tokens

Do not add an untrained gist lane. HASTE's internal evidence and the broader compression literature show that
soft lanes become inert without a strong reconstruction/distillation objective and per-layer read channel. Such
an architecture is more invasive than PAQ-ALR and has no cheap path to the required effect.

---

## 11. Cheapest-decisive-first experimental program

### Step 0 — run the frozen P0 protocol

Cost: about 2–3 GPU-hours.

Use the existing miss-anatomy harness and its revised stratified controls:

- log gold-block/page recall;
- run matched-budget STRUCT and structured R2 arms;
- include representative no-miss control documents;
- report rescue and collateral damage with a stratified population estimator;
- do not estimate the full-set effect from selected misses alone.

Decision:

- high recall + STRUCT rescue → keep PAQ-STRUCT-3 in the training masks;
- multi-hop movement + R2 rescue → keep PAQ-R2 as a post-SFT auxiliary;
- low recall with no conversion rescue → reconsider scorer work;
- no broad signal → do not spend on standalone selection variants.

### Step 1 — PAQ-ALR mini

Cost: 6–12 GPU-hours training/validation.

- 2–3K off-benchmark examples;
- suffix-only rank-16 Q/O LoRA;
- page anchors;
- gold-complete, gold-fragmented, and PAQ-noisy masks;
- ALR generation + localization + consistency losses.

Kill unless off-benchmark restricted-mask accuracy gains ≥+0.03.

### Step 2 — frozen development screen

Freeze one checkpoint and recipe. Run representative documents spanning size and answer source. Require a
projected net gain ≥+0.025, broad across documents, and run the same adapter on ColQwen2 pages.

### Step 3 — full off-benchmark training

Train 10–20K examples only after the mini clears. Add MLP adapters or structure loss only through
pre-registered ablations. Keep one final model.

### Step 4 — one frozen 80-doc bar

Report:

- accuracy and `cluster_lb95` versus ColQwen2;
- per-document delta variance;
- small/large-document split;
- answer-source and number-of-gold-pages strata;
- realized visibility;
- adapter parity on ColQwen2 pages;
- latency and peak memory.

If point delta is +0.03–0.04 but LB95 still crosses zero, add **one** pre-selected auxiliary based on P0:
STRUCT-3, R2, VERA, or EASE. Do not shop all four on the same endpoint.

Only a configuration frozen before this bar should be considered for the untouched held-out run.

---

## 12. Explicit dead-end and wrapper audit

| idea | status | reason |
|---|---|---|
| ColQwen2 router/union | forbidden headline | wrapper; runs the baseline inside the method |
| fixed L21.H18 scorer | no-go | hurts LongDocURL differential and mmlongdoc |
| learned mixture over fixed attention heads | stop | overfit off benchmark; no transfer |
| budget chooser / tile∨stripe chooser | not primary | weak or uncertain deployable headroom |
| higher DPI | dead | source JPGs already at native resolution |
| generic prompting/CoT only | inadequate | likely transfers equally to retrieval baseline |
| untrained soft/gist lane | reject | conversion channel is not learned; likely inert |
| larger reader only | reject as method | capacity swap, not a PAQ algorithm |
| external runtime layout/retrieval ensemble | avoid | risks becoming another wrapper |

PAQ-ALR avoids the wrapper failure because it uses no ColQwen2 model, index, scores, or pages at runtime. Its
only runtime evidence source is the already-prefilled PAQ cache. ColQwen2 appears solely as a baseline and a
fairness control.

---

## 13. Bottom line

The target is difficult but not implausible. Current PAQ needs roughly +2.1 points, not +4 additional points.
The public evidence for structured reader training is substantially larger than that requirement, whereas
selection-only interventions are already close to their practical ceiling.

The highest-EV method is:

> **PAQ-ALR: a suffix-only, cache-independent LoRA trained with structured evidence grounding, page anchors,
> structural completion, and consistency under PAQ's exact restricted-attention masks.**

An honest estimate is **35–50%** that PAQ-ALR alone produces LB95 > 0 on the current 80-document LongDocURL
cell. That is not a promise. It is, however, a materially better bet than another selector sweep, and it has a
clean standalone-method claim if it survives the adapted-ColQwen2 parity control.

---

## References

1. Yan et al. **DocSeeker: Structured Visual Reasoning with Evidence Grounding for Long Document
   Understanding.** CVPR 2026. https://arxiv.org/abs/2604.12812
2. Veselka. **How to Train Your Long-Context Visual Document Model.** 2026.
   https://arxiv.org/abs/2602.15257
3. Xiong et al. **DocR1: Evidence Page-Guided GRPO for Multi-Page Document Understanding.** AAAI 2026.
   https://doi.org/10.1609/aaai.v40i13.38097
4. Zheng et al. **Doc-V\*: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA.** ACL
   2026. https://arxiv.org/abs/2604.13731
5. **MM-Doc-R1: Training Agents for Long Document Visual Question Answering through Multi-turn Reinforcement
   Learning.** Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.1488/
6. Yuan et al. **EASE-TTT: Evidence-Aligned Selective Test-Time Training for Long-Context Question
   Answering.** 2026. https://arxiv.org/abs/2606.06906
7. **Let's (not) just put things in Context: Test-Time Training for Long-Context LLMs.** 2025.
   https://arxiv.org/abs/2512.13898
8. **Self-Guided Test-Time Training for Long-Context LLMs.** 2026.
   https://arxiv.org/abs/2607.09415
9. **VERA: Identifying and Leveraging Visual Evidence Retrieval Heads in Long-Context Understanding.** 2026.
   https://arxiv.org/abs/2602.10146
10. Wu et al. **Doc-React: Multi-page Heterogeneous Document Question-answering.** ACL 2025.
    https://doi.org/10.18653/v1/2025.acl-short.6
11. Trivedi et al. **Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step
    Questions.** ACL 2023. https://doi.org/10.18653/v1/2023.acl-long.557
12. Faysse et al. **ColPali: Efficient Document Retrieval with Vision Language Models.** ICLR 2025.
    https://arxiv.org/abs/2407.01449
13. Cho et al. **M3DocRAG: Multi-modal Retrieval Is What You Need for Multi-page Multi-document
    Understanding.** https://arxiv.org/abs/2411.04952
14. Dong et al. **MMDocIR: Benchmarking Multimodal Retrieval for Long Documents.** EMNLP 2025.
    https://doi.org/10.18653/v1/2025.emnlp-main.1576
15. Wang et al. **MMLongBench: Benchmarking Long-Context Vision-Language Models Effectively and
    Thoroughly.** NeurIPS 2025. https://arxiv.org/abs/2505.10610
16. Deng et al. **LongDocURL: A Comprehensive Multimodal Long Document Benchmark Integrating Understanding,
    Reasoning, and Locating.** ACL 2025. https://arxiv.org/abs/2412.18424
17. Han et al. **STaR-KV: Spatio-Temporal Adaptive Re-weighting for KV Cache Compression in GUI
    Vision-Language Models.** 2026. https://arxiv.org/abs/2606.01790
18. Ni et al. **ReFreeKV: Towards Threshold-Free KV Cache Compression.** Findings of ACL 2026.
    https://arxiv.org/abs/2502.16886
19. Ge et al. **A Little Goes a Long Way: Efficient Long Context Training and Inference with Partial
    Contexts.** ICLR 2025. https://openreview.net/forum?id=TrKRpaOk8y
20. Lee et al. **DocLLM: A Layout-Aware Generative Language Model for Multimodal Document Understanding.**
    ACL 2024. https://aclanthology.org/2024.acl-long.463/
