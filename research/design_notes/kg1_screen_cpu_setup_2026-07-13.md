# KG1 screen — CPU setup + freeze rationale (2026-07-13)

*Executes the KG1_SCREEN handoff §2 CPU steps (human GO = "Full GO through the KG1 run", with a committed
checkpoint before any GPU spend). Authoritative plan: `research/design_notes/mm_method_candidates_2026-07-13.md`
(§7/§8 govern). This note records what the CPU phase established + the freeze rationale. The machine-frozen bar
is `research/kg1_frozen_meta.json`; the pinned subset is `research/kg1_pinned_subset.json`.*

## What the CPU phase settled

1. **Dataset located + downloaded.** The HF data repo is **`ZhaoweiWang/MMLongBench`** (2505.10610, NeurIPS-25
   spotlight); "EdinburghNLP" in the handoff = the GitHub *code* repo. Full repo = 154 GB; pulled only the KG1
   slice (~27.5 GB): `0_mmlb_data.tar.gz` (all length buckets K4–K128) + `1_vrag`/`3_icl`/`5_docqa` image tars.
   Skipped 42 GB NIAH/summ + 95 GB vlmevalkit alt-packaging. Length buckets are **pre-built files** (`_K64`,
   `_K128`, …), not load-time truncation — the loader just picks the right file.

2. **KG2 M-RoPE census → `C2_PREMISE_UNDERMINED` (C2 dies for free on CPU).** Qwen3-VL-8B is native-256K
   (`max_position_embeddings=262144`, `rope_theta=5e6`, `rope_type=default`). 64K/128K sit at ≤50 % of the
   native window with **no extrapolation**; longest RoPE wavelength ≈ 24.7 M tokens ≫ 128 K (representable, no
   aliasing). STRING's "under-trained large-relative-distance tail" mechanism is not motivated here. The base
   swap (§7) already killed C2's premise. → C2 stays a ride-along C1 **ablation only**, no standalone GPU.
   (`scripts/kg2_mrope_census.py`, result `research/kg2_mrope_census_result.json`.)

3. **Oracle constructibility verified (the screen premise).** docQA gold pages resolve to image indices:
   longdocurl 300/300, slidevqa 293/300 (7 carry a spurious gold page `0` → excluded from the pin). ICL gold =
   demos of the answer class (always present). VRAG gold = `positive_ctxs`. So the oracle-evidence arm — the
   whole screen's instrument — is constructible offline for every task.

4. **Subset pinned + image-verified.** 150 items, seed 0, stratified: longdocurl/slidevqa 20/length,
   cars196/inat2021 15/length, infoseek (control) 5/length. docQA + VRAG pin the SAME ids at 64K & 128K (clean
   within-item length contrast); ICL pins each length's own test pool (pools differ by length) with a seed-0
   pinned demo flattening. 34 sampled images across all tasks: **0 missing**. Context sizes scale correctly
   (e.g. cars196 637 demos @128K vs 328 @64K; slidevqa 136 vs 68 pages).

5. **Model load path verified (CPU).** tf-5.5.4; `Qwen3VLForConditionalGeneration` importable;
   `Qwen3VLProcessor` loads (tokenizer + image_processor). Full forward deferred to the GPU-smoke (M5 lesson).

## §ICL-ORACLE — the one genuine methodological fork

For docQA/VRAG the oracle is unambiguous (keep gold pages / gold passages). ICL (many-shot image
classification) is subtler, and the choice is load-bearing for the reader-gate (a):

- **(A) same-class-only** — keep only demos whose class == answer. REJECTED: the in-context label space
  collapses to one class, so the reader is trivially correct without discriminating. It measures nothing.
- **(B) class-balanced minimal support** — keep ≥1 demo per distinct class present in the full context, with
  the true class guaranteed. **ADOPTED.** Preserves the full decision space, removes only dilution volume; the
  reader must still discriminate among all ~40 present classes. This is the honest "clean minimal evidence"
  upper bound. (Verified non-trivial on the pin: cars196 answer-class 38 sits among 40 present classes.)
- **(C) kNN / class-prototype top-b** — the RETRIEVAL arm, not the oracle (image-embed rank of demos vs the
  test image). Used for the retrieve-then-read panel + the gate-(b) gold-recall measure.

## Freeze plan (before any GPU)

`kg1_frozen_meta.json` + `kg1_pinned_subset.json` get git-committed, then chmod-444 + sha256-pinned at the
freeze (right before the GPU-smoke). NO bar-tuning after the freeze. The frozen bar fully specifies: base
model, subset, per-task scoring (reuse upstream `utils.py` @ pinned commit), arms, the three per-cell
eligibility gates, the truncation-defense primary endpoint, the controls, and the 4-way verdict tree.

## Open instantiation choices flagged for the checkpoint
The §ICL-ORACLE choice (B); screen-grade per-cell n (15–20/cell, vs the 84/cell the recall-CI gate wants — that
is the confirmatory run's job); and the specific retriever ids (ColPali-class page embedder; CLIP for ICL kNN).
None re-open a §7 bar; all are instantiations of §7-ratified bars.
