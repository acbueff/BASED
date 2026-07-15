# HANDOFF — BASED-MM / PAQ (2026-07-15) — for the next claude-code session

> Paste as the opening message of the next session. Orchestrator = Opus 4.8. Read this, then
> `research/MM_LANES/CROSS_LANE_LOG.md` (newest-at-bottom = the full chronology) + `retro/RETRO_2026-07-15.md` +
> memory `project_based_state.md` NEWEST-24. Repo `/home/andbu/Documents/autoresearch/BASED` (master, unpushed,
> spine NOT ingested). Living paper repo `/home/andbu/Documents/autoresearch/BASED-PAQ-paper` (pushed to
> github acbueff/based-paq). GPU idle, `.haste_gpu.lock` clear at handoff.

## 0. MANDATE + DOCTRINE (human, NON-NEGOTIABLE)
Ship a METHOD that BEATS a DEFINED baseline at ~7-9B, genuine accuracy — NO boundary/regime paper. `PUSH: NEVER`
for the BASED spine; `SPINE-INGEST: WITHHELD`. Freeze bars (git+chmod444+sha256) before GPU; GPU-smoke the full
path; paired doc-cluster bootstrap; **cross-family review (Sol gpt-5.6-sol-xhigh + codex gpt-5.3-codex-high via
`/home/andbu/.local/bin/cursor-agent -p -f --output-format text --model ...`) ANY positive before believing it**;
Fable = `Agent(model:"fable")`; economize subagents (org Claude spend was hit). `ml` env
(`/home/andbu/miniconda3/envs/ml/bin/python`), force IPv4, offline flags for cached models,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 1. WHERE WE ARE (the honest state)
- **PAQ** (training-free per-query PAGE selection via the frozen Qwen3-VL-8B reader's own question→page attention,
  multi-query docQA on MMLongBench-Doc + LongDocURL) — the CONFIRMED, believed result is the **multi-query
  REVERSIBILITY** finding: per-query re-selection beats commit-once selection (paq vs its own scorer committed once
  AND vs a gold-oracle static), BOTH cells, 907-query confirmatory, doc-clustered (`research/paq_verdict.json`).
- **BUT PAQ LOSES to a SOTA retriever.** Decisive: **PAQ − ColQwen2-fresh = −0.099 (LB95 −0.129) @b=5%**, every
  stratum. And **CAPS (ACL 2026, Zhu et al.) already published** attention page-selection beating ColPali on these
  benchmarks → the page-level METHOD is scooped. Fusion is dead (oracle-of-2 ceiling +0.035, 6% rescue). Efficiency-
  only = weak-reject (Sol). So page-level is NOT a "beats-baseline" win.
- **PAQ-T gate = VIABLE (positive, NEW):** expert-head + higher-res scoring brings PAQ's page-selection RECALL to
  parity with ColQwen2 ZERO-SHOT (0.674/0.628 vs 0.664/0.536, worst −0.96pt; `research/paq_t_gate_verdict.json`).
  The −10pt accuracy gap was largely a MEAN-AGGREGATION artifact (expert-head is the lever, +0.15-0.17 recall).
  **CAVEAT: this is RECALL parity; ACCURACY read-eval is PENDING (the immediate next experiment).** Expert-head
  selection is CAPS's method → our novelty stays the multi-query amortization, not the selector.
- **Un-scooped contribution exists only BELOW page granularity** (Fable, `fable_paq_caps_extensions_2026-07-15.md`):
  **E2/PAQ-KV** (token-level reversible KV selection; accuracy ceiling = full-context, already > ColQwen2 in our
  data; ~25-35%; needs a 2-4 day Qwen3-VL block-top-k spike) and **E1/PAQ-Fovea** (region-level = CAPS's own stated
  open problem; ~15-25%). Unifying thesis: **"page → region → token reversibility; page-quantization is the wall."**
- **Living paper** written + compiling: `BASED-PAQ-paper/paq_living.tex` → `paq_living.pdf`, 7 figures, honest
  framing, Sol-clarity-reviewed. Pushed to github acbueff/based-paq. This is the colleague-facing communication doc;
  keep it CURRENT as results land (re-run `scripts/paq_figs.py`; recompile).

## 2. IMMEDIATE NEXT STEP (recommended, human hasn't yet said go)
**PAQ-T accuracy read-eval** (~1 GPU-hr): read the expert-head-selected top-b pages (from `paq_t_gate.py`'s
per-head scores / the picked heads in `paq_t_gate_verdict.json`: longdocurl 21_10/18_15, mmlongdoc 20_15/21_10) and
score answer accuracy vs ColQwen2-fresh, doc-clustered. This tests whether RECALL parity → ACCURACY parity/beat.
- If PAQ-T reaches accuracy NON-INFERIORITY (within 2-3pt, LB95>−0.03; Sol's bar) → a defensible contribution =
  multi-query amortized attention-selection matching a SOTA retriever with no separate model + the reversibility
  result. (Then CAPS-style LoRA calibration may push to a beat, ~+8 per CAPS.)
- If it does NOT → the below-page extensions (E2/PAQ-KV first — only route whose ceiling already beats ColQwen2) or
  an honest scope conversation with the human.
Build the read-eval as a mode on `paq_t_gate.py` (reuse picked heads + `K.render_context` + `mmlb_scoring`), freeze
+ smoke + run + cross-family-review the result.

## 3. FROZEN ARTIFACTS + HARNESSES (reuse; do NOT rebuild)
- `scripts/paq.py` (FROZEN v3, sha a32291ff, chmod 444) — the multi-query contest + isolation gate + doc-cluster
  bootstrap. Pins: `research/paq_pinned_subset.json` (screen 30 docs/cell, frozen sha b194ed84, chmod 444) ⊂
  `research/paq_confirm_pin.json` (confirmatory 80 docs/cell, 907 q, sha 01f4e203, chmod 444). Meta `paq_frozen_meta.json`.
- `scripts/paq_retrieval_arms.py` (ColQwen2/CLIP retrieval arms; scores cached `research/paq_retrieval_scores.json`).
  `scripts/paq_fusion_arms.py` + `scripts/paq_efficiency.py` (fusion ceiling + efficiency harness; GPU deferred).
  `scripts/paq_t_gate.py` (PAQ-T recall gate). `scripts/paq_aaai_analyses.py` (independent-extension/mechanism/
  missingness). `scripts/paq_figs.py` (figures → paper/figs, reads verdict JSONs).
- Design notes in `research/design_notes/`: paq_build_spec, paq_gate_result, paq_result_review, paq_aaai_review,
  fable_paq_vs_colqwen, fable_paq_caps_extensions, lane_c_fable (all 2026-07-14/15). Draft prose `paper/main.md`.
- **ColQwen2 loading gotcha:** it needs an IPv4-forced ONLINE fetch for a processor component NOT in cache — run with
  `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0` + the script's `_ipv4()` (offline=1 fails; the fetch is one-time).
- **OOM gotcha:** higher-res scoring OOMs the vision encoder on big docs (~62+ pages) at ≥12K total tokens; use
  `--target-total 6000` (adaptive per-page cap) — fits all docs. `output_attentions=True` on full context OOMs
  (77GB) → per-layer hooks. GPU-smoke every path; per-row flush makes long runs timeout-recoverable.

## 4. LANE STATUS (the 4-lane program collapsed onto PAQ)
Lane A → PAQ (active). Lane B (audio) KILLED (HeadRouter scooped). Lane C (Fable) delivered PAQ + extensions +
red-teams. Lane D → PAQ-v2 (= E2/PAQ-KV token-level, now a named extension). Bus = `research/MM_LANES/CROSS_LANE_LOG.md`.

## 5. AAAI paper (separate from the living paper) is ON HOLD pending the win-path (PAQ-T accuracy / E2). If PAQ-T
non-inferiority lands, the AAAI framing = "multi-query amortized attention page-selection: non-inferior to SOTA
retrieval with no separate retriever, + the reversibility result" (honest, CAPS-credited). Do NOT write a
"beats-retrieval" headline unless a below-page route actually delivers it.

**One-line:** PAQ page-level is scooped (CAPS) + loses to ColQwen2; the confirmed win is multi-query reversibility;
PAQ-T just closed the RECALL gap zero-shot (accuracy read-eval PENDING = do this first); the only "beats-baseline"
hope is below-page (E2/PAQ-KV). Living paper is pushed. Keep the discipline: review any positive before believing it.
