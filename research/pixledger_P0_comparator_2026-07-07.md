# PIXLEDGER P0 published comparator — wired for P-P01 (2026-07-07)

**This is a run-time input, NOT a frozen-meta edit.** `pixledger_frozen_meta.json` is chmod 444 + sha256-pinned;
the comparator is supplied to the harness via the CLI flag `--published-comparator <float>` (see
`scripts/eval_pixledger_kills.py` and the P0 bar in `scripts/pixledger_min_verdict.py`). Recording it here keeps
the pin intact (editing the meta is what broke P-P01's pin last session — do not repeat it).

## Value to wire

`--published-comparator 0.402`

## Provenance (VoiceGiraffe discipline — verified from source)

- Benchmark: **LongDocURL** (arXiv:2412.18424, ACL 2025), the FROZEN PRIMARY oracle benchmark.
- Source: the paper's main results table (Table 3), open-source models, fetched 2026-07-07 from
  `https://arxiv.org/html/2412.18424v1`.
- The frozen rule (`P0_published_comparator_FROZEN`): "the MAX published working-scale (≤8–9B) end-task accuracy
  on the closest available split (cross-page or numeric) of the chosen benchmark."
- PIXLEDGER's in-scope subset = **cross-page numeric aggregation over text-rendered tables** → the closest
  LongDocURL split by task-family is **Numerical Reasoning**.
- Max ≤9B open model on Numerical Reasoning = **Qwen2-VL-7B = 40.2 → 0.402**. (Runners-up: LLaVA-OneVision-Chat-7B
  36.0, LLaVA-OneVision-7B 33.7.)

### Other splits (for the N≥120-or-pool branch, if taken)

| LongDocURL split (top ≤9B open model = Qwen2-VL-7B) | score |
|---|---|
| Numerical Reasoning (**closest, used**) | 0.402 |
| Cross-element Locating | 0.226 |
| Overall / total | 0.306 |

**Conservatism note:** 0.402 is the highest of the relevant splits, so the P0 headroom bar (oracle ≥
comparator + 0.15 = **≥ 0.552**) is the *hardest* / most anti-false-survival choice. Under the pool branch, the
pooled comparator would be dominated by (i.e. ≤) 0.402, so 0.402 remains conservative. The P0 oracle is
gold-region→Python (upper bound); the decisive comparison is P3 (+0.10 vs the actually-run panel), per the meta.
