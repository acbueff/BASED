# BASED-MM Wiki — Operations Log

## [2026-07-08] scaffold | BASED-MM wiki created
Scaffolded `based-wiki/` as a sibling of `HASTE/haste-wiki`, retargeted from text long-context to **multimodal
(audio + visual) long context** under BASED's hard rule. Created `CLAUDE.md` (schema), `wiki/overview.md`
(A1–A6 frontier + baseline catalog + WALL/OPENINGS), `wiki/based-integration.md` (source→aim map), directory
layout (papers/{audio-lm,vision-lm,benchmarks-eval,efficiency-compression,surveys}, concepts, entities/
{models,benchmarks,datasets,tools}, comparisons, math, synthesis, viz).

## [2026-07-08] ingest | 12 of 13 requested sources
Ingested and wrote paper pages for the requested URLs:
- **AudioMarathon** (arXiv 2510.07293) → `papers/benchmarks-eval/he2025-audiomarathon.md` [high] — full text
  fetched (arXiv HTML); tasks/tables/pruning+eviction study captured; 3 figures extracted.
- **VoiceGiraffe** (arXiv 2605.27976) → `papers/benchmarks-eval/ye2026-voicegiraffe.md` [high] — full text;
  3-paradigm results + Event-Tracking memory finding captured; 3 figures extracted.
- **CALM** (arXiv 2509.06926) → `papers/audio-lm/rouard2025-calm.md` [high] — full text + all equations +
  hyperparameters; overview figure extracted; math in `math/consistency-model-loss.md`.
- **Partial YaRN + VLAT** (EACL 2026, aclanthology 2026.eacl-long.286) → `papers/audio-lm/chaichana2026-partial-yarn.md`
  [high] — abstract-level (numbers deferred); method + math in `math/yarn-derivation.md`.
- **VLM survey of 26K** (arXiv 2510.09586) → `papers/surveys/lin2025-vlm-survey-26k.md` [medium].
- **LALM survey** (arXiv 2605.20266) → `papers/surveys/luo2026-lalm-survey.md` [medium].
- **ALM survey** (arXiv 2501.15177) → `papers/surveys/su2025-alm-survey.md` [medium].
- **LCLM survey** (github LCLM-Horizon) → `papers/surveys/liu2025-lclm-survey.md` [medium].
- **Potatochka VLM collection** (HF) → `papers/surveys/potatochka-vlm-collection.md` [peripheral, mined list].
- **junha.page VLM list** → `papers/surveys/junha2024-vlm-list.md` [peripheral, mined list].
- **audiomlpapers.com** → `papers/surveys/audiomlpapers-feed.md` [peripheral resource] (ORCA connector collapse noted).
- **audiomlpapers.com/best** → `papers/surveys/audiomlpapers-best.md` [peripheral, audio canon].

## [2026-07-08] ingest | concepts, entities, math, comparisons, synthesis
- 12 concept pages (cascaded-vs-e2e, audio-token-pruning, kv-eviction, discrete-vs-continuous-audio-tokens,
  positional-extension, video-rope, long-range-memory-persistence, multi-hop-audio-reasoning,
  consistency-models-audio, q-former-connector, visual-token-reduction, retrieval-augmentation).
- Entities: 7 models, 7 benchmarks, 5 dataset pages, 7 tools.
- 2 math explainers (consistency-model-loss, yarn-derivation), 2 comparisons, 2 synthesis articles.

## [2026-07-08] visualize | two data figures
Generated `viz/images/audiomarathon_tasks.png` (per-task human–model gap) and `viz/images/voicegiraffe_memory.png`
(Causal vs Event Tracking asymmetry) from `viz/scripts/*.py` using the `ml` conda env (matplotlib 3.10.9);
numbers traced to the source tables.

## [2026-07-08] triage | DEFERRED: OpenReview bA0khxrbTj
`https://openreview.net/forum?id=bA0khxrbTj` is behind a browser-verification wall; not ingestible via fetch and
DNS to `api.openreview.net` failed from the sandbox. A WebSearch synthesis *suggested* it is AudioMarathon
(already ingested), but AudioMarathon's own OpenReview id is `i55jA7FSvZ`, so the mapping is **unverified**.
Left as an open item; re-attempt with an authenticated OpenReview session or the API from an unrestricted host.

## [2026-07-08] note | scope
The requested 13 URLs were the mandate. AdmTree (arXiv 2512.04550, present as a local upload) was **not** in the
list and is already covered in `HASTE/haste-wiki`; it was not given a page here to avoid scope creep. Pure-text
baselines (BM25/dense/RAG) are deferred to `HASTE/haste-wiki`; this wiki holds the MM-specific deltas.

## [2026-07-13] ingest | the 3 human-flagged papers for the breadth-search (method-hunt reframe)
- **STaR-KV** (arXiv 2606.01790) → `papers/efficiency-compression/han2026-star-kv.md` [high]. Query/subspace-
  conditioned KV re-weighting for GUI VLMs; the load-bearing extract = it EXCEEDS full-cache accuracy at the
  40% budget (49.94 vs 49.75, UI-TARS-1.5-7B) — an accuracy-over-full-context existence proof, efficiency-framed.
- **ReFreeKV** (arXiv 2502.16886, ACL 2026 Findings) → `papers/efficiency-compression/ni2026-refreekv.md` [high].
  Threshold-free adaptive KV budgets (Frobenius-norm stop, universal T=1%); EXCEEDS full cache by +2.63% on
  Qwen2.5-7B (76% avg budget), +0.12% Llama3-8B. Text-only; the strongest exceed-full-context datapoint in class.
- **MMLongBench** (arXiv 2505.10610, NeurIPS'25 spotlight) → `papers/benchmarks-eval/wang2025-mmlongbench.md`
  [high] + entity stub `entities/benchmarks/mmlongbench.md` REWRITTEN with verified specifics (5 categories/5
  lengths 8K–128K, VRAG = gold-at-known-positions among Wikipedia distractors, EdinburghNLP/MMLongBench release).
- index.md: added Efficiency & Compression section + the 3 rows. Purpose: the A2 accuracy reframe — "beat
  full-context + Visual-RAG in the 64K–128K position-dilution regime via query-conditioned selection" (see
  `research/design_notes/mm_method_candidates_2026-07-13.md`).

## [2026-07-13] query | breadth-search synthesis (method-class survey for the reframe)
5 parallel web-survey lanes (~150 sources, numbers fetched from live arXiv pages) fed
`research/design_notes/mm_method_candidates_2026-07-13.md`. Wiki-relevant verdicts: (1) NO selection/
compression/recalibration/TTT method has been evaluated on [[mmlongbench]] at all — the A2 accuracy slot is
open; (2) exceed-full-context datapoints now catalogued in [[ni2026-refreekv]] + [[han2026-star-kv]]; nearest
occupant = "Make Each Token Count" (2605.09649, trained query-AGNOSTIC gates, ≤16K); (3) audio A1: HeadRouter
(2604.23717) claims 101.8–103.0% of vanilla on AudioMarathon at ≤9B — the first-mover selection-beats-
full-context slot there is TAKEN (candidate killed by cross-family review); (4) STRING (2410.18745) improves
a frozen 8B WITHIN its 128K window (+3.0 RULER) — position-remapping ported to M-RoPE survives only as an
ablation arm; (5) per-instance TTT beats full-context+RAG in text (2512.13898 at 4B; EASE-TTT 2606.06906 at
≤1.7B) — multimodal port unclaimed. Deferred (no pages yet, cite-level only): GUI-KV 2510.00536, 2605.09649,
STRING 2410.18745, DySCO 2602.22175, EASE-TTT 2606.06906, HeadRouter 2604.23717, MMProLong 2605.13831 —
ingest whichever the human's chosen candidate needs at build time.
