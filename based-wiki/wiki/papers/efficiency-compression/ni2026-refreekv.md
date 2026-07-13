---
type: paper
title: "ReFreeKV: Towards Threshold-Free KV Cache Compression"
authors: [Ni, Xu, Lyu, Wang, Yu, Liu, Meng, Zhou, Li]
year: 2026
arxiv: "2502.16886"
source_url: https://arxiv.org/abs/2502.16886
tags: [kv-eviction, adaptive-budget, threshold-free, long-context]
modality: text
based_relevance: high
based_connection: "Threshold-free per-input adaptive KV-budget allocation that on Qwen2.5-7B EXCEEDS full-cache accuracy by +2.63% — the strongest exceed-full-context datapoint in the class; the mechanism a BASED MM accuracy method needs so the budget knob isn't a hand-tuned confound (A3 → A2 accuracy thesis)."
---

# ReFreeKV: Towards Threshold-Free KV Cache Compression

## TL;DR

ACL 2026 Findings (first posted Feb 2025). Every KV-pruning method (SnapKV, H2O, PyramidKV…) needs a
pre-set budget/threshold, and the right budget is input- and domain-dependent — mis-set it and accuracy craters
(H2O and SnapKV at a fixed 20% budget lose −23.33% / −22.89% on Llama3-8B across a 13-dataset suite). ReFreeKV
removes the knob: rank positions by a StreamingLLM-style positional prior (first m + reversed tail), then evict
until a **Frobenius-norm stopping criterion** on the attention matrix fires — keep evicting while the masked
attention matrix retains ≥ 99% of the full matrix's Frobenius norm (`i_prune = argmin_j (1 − ‖Ã_j‖_F/‖A‖_F < T)`,
universal T = 1%, computed from the last attention row only, O(n)). The budget becomes an *output* of the input,
not an input to the method. Result: matches — and on some models **exceeds** — full-cache accuracy (Qwen2.5-7B
**+2.63%** at an average 76.02% budget; Llama3-8B +0.12% at 63.68%).

## Key Contributions

- The first "threshold-free" formulation: a universal stopping criterion (norm-retention 99%) replaces
  per-domain budget tuning; the adaptive budget varies 15%–93% by task difficulty (math/science 78–93%;
  QA/summarization 15–49%; QMSum reaches 15% on Llama3-8B).
- Evidence that fixed budgets are the failure mode, not compression per se: at 20% fixed budget, H2O −23.33%,
  SnapKV −22.89% vs full cache (Llama3-8B, 13 datasets: GSM8K, GPQA, TheoQA, TruthfulQA, CoQA, NarrativeQA,
  Qasper, 2WikiMQA, Musique, QMSum, Multi-News, TriviaQA, LCC).
- **Exceeds full-cache accuracy** on Qwen2.5-7B (+2.63%, avg 76.02% budget) and Llama3-8B (+0.12%, 63.68%).
  Models tested: Llama3 8B/70B, Mistral-7B, Qwen2.5 7B/32B/72B. Text-only. Built on the SnapKV codebase.

## Method (mechanics)

Stage 1 ranks KV positions by positional prior (StreamingLLM sink + recency shape). Stage 2 evicts in rank
order, monitoring the Frobenius norm of the (last-row-approximated) attention matrix; stops when masked/full
norm ratio would drop below 1 − T with T = 1% universal. No per-task calibration anywhere.

## Ideas for BASED

- **The accuracy-win angle (the load-bearing one):** +2.63% OVER full cache on Qwen2.5-7B is the strongest
  published "selection beats full-context" datapoint in the KV class — direct evidence that at realistic
  lengths part of the cache is *noise* whose removal helps a 7B reader. The BASED move: port adaptive
  threshold-free budgeting to a frozen ≤9B **VLM** in the [[mmlongbench]] 64K–128K position-dilution regime,
  where the dilution is much heavier than in LongBench-class text and the exceed-margin should grow. This is a
  core ingredient of candidate C1 in `research/design_notes/mm_method_candidates_2026-07-13.md`.
- **Threshold-freeness kills a reviewer confound**: any BASED selection method that hand-picks a budget will be
  accused of tuning the knob on dev; a norm-retention stopping rule makes the kept-fraction an input-derived
  quantity, pre-registrable as "T = 1% universal, never touched." Adopt it as discipline (A3), whatever the
  mechanism.
- **The adaptive-budget-by-difficulty table is a diagnostic**: budget demanded per input is a free measure of
  how dispersed the task's evidence is — usable as a stratification variable in any MM eval (A5 multi-hop vs
  single-hop cells should demand different budgets; if they don't, the scorer isn't seeing the evidence).

## Limitations

- Text-only; positional prior (sink+recency) is a text heuristic — vision/audio token streams have different
  positional structure (TMRoPE / M-RoPE), so the Stage-1 prior needs redesign for MM, not just re-use.
- The exceed-full-cache result is model-dependent (Qwen2.5-7B +2.63% but Llama3-8B only +0.12%) and the paper
  doesn't isolate WHERE the gain comes from (which tasks/lengths) — the position-dilution attribution is our
  hypothesis, not theirs.
- Budgets stay high on hard tasks (78–93%) — the efficiency story is modest; the interesting story is accuracy.

## See Also

- [[han2026-star-kv]] — the visual/subspace-conditioned complement (GUI VLMs)
- [[snapkv]] · [[h2o]] · [[streamingllm]] · [[kv-eviction]]
- [[mmlongbench]] — the length-bucketed MM target for the accuracy port
