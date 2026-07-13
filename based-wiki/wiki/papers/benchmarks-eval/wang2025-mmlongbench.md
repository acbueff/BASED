---
type: paper
title: "MMLongBench: Benchmarking Long-Context Vision-Language Models Effectively and Thoroughly"
authors: [Wang, Yu, Ren, Zhang, Zhao, Saxena, Cheng, Wong, See, Minervini, Song, Steedman]
year: 2025
arxiv: "2505.10610"
source_url: https://arxiv.org/abs/2505.10610
tags: [benchmark, long-context, vision-language, visual-rag, many-shot-icl, niah]
modality: multimodal
based_relevance: high
based_connection: "THE standardized-length (8K–128K) visual long-context benchmark — the A2 headline eval and the natural home for a 'beat full-context + Visual-RAG in the position-dilution regime' accuracy claim; Visual-RAG is literally one of its task categories."
---

# MMLongBench: Benchmarking Long-Context VLMs Effectively and Thoroughly

## TL;DR

NeurIPS 2025 spotlight. 13,331 examples across **5 task categories** at **5 standardized input lengths (8K,
16K, 32K, 64K, 128K)**, evaluated over 46 closed+open LCVLMs. Lengths are standardized by a cross-modal
tokenization scheme: image tokens counted as 14×14 vision patches after a 2×2 pixel-unshuffle, text via the
Llama2 tokenizer. Headline findings: (1) single-task performance (especially NIAH) is a **weak proxy** for
overall long-context ability — DocVQA is the most correlated single proxy; (2) all models, closed and open,
struggle as length grows; (3) stronger-reasoning models degrade less. Code + data:
`github.com/EdinburghNLP/MMLongBench`.

## Task categories (constituent sets)

| Category | Datasets (examples) |
|---|---|
| **Visual RAG** | InfoSeek (1,128), ViQuAE (1,144) |
| **NIAH** | VH-Single (1,000), VH-Multi (1,000), MM-NIAH-Ret (1,200), MM-NIAH-Count (1,178), MM-NIAH-Reason (1,158) |
| **Many-Shot ICL** | Stanford Cars (458), Food101 (500), SUN397 (500), iNat2021 (500) |
| **Summarization** | GovReport (241), Multi-LexSum (146) |
| **Long-Doc VQA** | MMLongBench-Doc (961), LongDocURL (1,153), SlideVQA (1,064) |

**Visual RAG construction (the detail that matters for BASED):** gold passage(s) inserted among distractor
passages retrieved from Wikipedia (100-word chunks, filtered to exclude the answer/entity); InfoSeek gold =
lead section of the entity's Wikipedia page, inserted at **six evenly-distributed positions**; ViQuAE gold from
KILT, three random shuffles. I.e., VRAG is a *controlled position-dilution instrument*: same gold evidence,
scalable distractor mass, known gold positions — retrieval-recall and position effects are directly scorable.

## Key findings

- **NIAH is a weak proxy**; VH-Multi is near chance (~50%) for most models; MM-NIAH-Count and -Reason score
  below 30 and 40 respectively. DocVQA correlates best with overall ability.
- **OCR and cross-modality retrieval are bottlenecks** for current LCVLMs at long lengths.
- Some models generalize past their trained window (Qwen2-VL-72B trained at 32K works at 128K input).
- Per-model per-length curves live in the paper's Fig. 21 / appendix; open 7–9B models degrade substantially
  by 64K–128K (exact per-bucket numbers to be pulled from the released result files during any build).

## Ideas for BASED

- **The A2 accuracy claim has a ready-made arena**: "beat full-context AND Visual-RAG at 64K–128K with a
  query-conditioned selection/compression mechanism on a frozen 7–9B VLM." VRAG's known-gold-position design
  gives white-box retrieval-recall scoring (the CG-Bench lesson: clue-grounded benchmarks are rare
  instruments); the standardized buckets give clean length-scaling curves; and the benchmark's own task
  suite supplies the reviewer-accepted panel (full-context, and the VRAG retrieve-then-read analogue).
  → candidates C1/C2 in `research/design_notes/mm_method_candidates_2026-07-13.md`.
- **Many-Shot ICL buckets are a second, structurally different dilution regime** (A5-adjacent): if more shots
  hurt a 7–9B model past some length, query-conditioned *shot selection* is a selection-beats-full-context
  claim with trivial production (classification labels). Check the per-length ICL curves before staking it.
- **MM-NIAH-Count is a dispersed-evidence cell** — the aggregation family BASED knows well (D1/M1); its <30
  scores plus known needle positions make it a candidate for the coverage/stratified-sampling story (M8 §4.2.4),
  though counting stayed a bad panel-beat cell in O13 — treat as secondary.
- **Instrument caveats to respect**: images are patch-tokenized (2×2 unshuffle) — token counts differ per
  model family; pin the benchmark's own counting. Do NOT conflate with [[mmlongbench-doc|MMLongBench-Doc]]
  (arXiv 2407.01523, document-only) — different benchmark, one constituent of the Long-Doc VQA category here.

## Limitations

- Category scores are means over heterogeneous constituent sets; per-dataset variance is large — pre-register
  which cells carry any claim.
- VRAG distractors are text passages (the visual part is the query image/entity) — a "Visual RAG" win is
  substantially a text-retrieval-under-dilution win with a visual anchor; frame claims accordingly.
- 46-model sweep is inference-only: no method (selection/compression/memory) baselines are in the paper itself
  — the method panel must be assembled by us (full-context, VRAG retrieve-then-read, plus SnapKV/FastV-class
  arms).

## See Also

- [[mmlongbench]] — entity stub (updated with these specifics)
- [[han2026-star-kv]] · [[ni2026-refreekv]] — the selection mechanisms aimed at this arena
- [[visual-token-reduction]] · [[video-rope]] · [[retrieval-augmentation]]
