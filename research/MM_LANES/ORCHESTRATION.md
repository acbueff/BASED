# BASED-MM — 4-LANE PARALLEL PROGRAM: ORCHESTRATION (2026-07-14)

*The human directed: pursue all four surviving directions in parallel as separate agents, and document the
orchestration so the lanes CONTRIBUTE TO EACH OTHER. This is the shared spine every lane reads first. Each
lane has its own handoff: `HANDOFF_A_compression.md`, `HANDOFF_B_audio.md`, `HANDOFF_C_fable_newclass.md`,
`HANDOFF_D_training.md`. Shared append-only findings feed: `CROSS_LANE_LOG.md`.*

---
## 0. MANDATE + DOCTRINE (human, NON-NEGOTIABLE — binds ALL lanes)
Ship a **METHODS paper** — a method that **BEATS a DEFINED baseline family/set** on a real public benchmark at
~7-9B, genuine accuracy. **NO boundary paper, ever.** On any panel-fail/baseline-loss: DO NOT settle — either
(1) rescope the claim to a defined family you DO beat, or (2) Fable-research a new idea. `PUSH: NEVER`.
`SPINE-INGEST: WITHHELD`. Commit at each milestone. Freeze bars (git+chmod444+sha256) before GPU runs.
GPU-smoke the full path first (the M5 lesson — env/OOM bugs live here). Paired-bootstrap/McNemar, not point
deltas. Cross-family review (Sol+codex) ANY positive BEFORE believing it. Economize subagents (org spend hit).

---
## 1. SHARED PRIORS — 6 killed variants + 2 robust findings (DO NOT RE-RUN these)
Killed this session (rigorous negatives, all committed): **C1-selection** (loses to full-context; docQA not
lossy), **coverage-selection/counting** (needles lexical → BM25 saturates at fair budget), **qTTT-LM**
(per-instance TTT degrades counting), **QSELECT-isolated-scoring** (0 needle recall; our real scorer ≈ SnapKV),
**C6-distill** + **C6-supervised** (reader-cal LoRA HURTS held-out).
- **FINDING 1:** query-conditioned INPUT-SELECTION cannot beat full-context AND strong retrieval at ≤9B — the
  "lossy ∧ non-lexical ∧ reader-competent" intersection is a near-closed set (Fable#2 theorem). EXCEPTION the
  lanes may exploit: **reasoning-text** clears all three at fair budget (full 0.20@128K / oracle 0.60 / BM25
  0.33) — the one text cell where selection *might* have room; but our qattn≈SnapKV there.
- **FINDING 2:** cheap narrow LoRA adaptation (qTTT, C6 both variants) DEGRADES the competent base's held-out
  generalization at ≤9B. Adaptation gains (MMProLong +11.7) need a LARGE, DIVERSE, carefully-scheduled recipe,
  not a narrow cheap adapter. (Lane D must heed this.)
- **Cell profiles (measured, Qwen3-VL-8B):** docQA (longdocurl/mmlongdoc) NOT lossy (oracle≈full≈0.5-0.68);
  counting LOSSY but lexical (BM25 saturates); reasoning-text LOSSY + non-lexical + reader-competent; ICL
  retrieval-saturates; VRAG reader-wall. Dead cells (never revisit): SCC/D1/LVOmniBench/O13/CG-Bench-join.

---
## 2. SHARED ASSETS (every lane reuses — do NOT rebuild)
- **Env:** rig fenhabbanis, `ml` env (`/home/andbu/miniconda3/envs/ml/bin/python`), force IPv4 (AF_INET
  monkeypatch), `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` for cached models, `PYTORCH_CUDA_ALLOC_CONF=
  expandable_segments:True`. Repo `/home/andbu/Documents/autoresearch/BASED` (master, unpushed).
- **Models cached:** Qwen3-VL-8B-Instruct (text/vision base), Qwen2.5-Omni-7B (audio, Lane B), sentence-
  transformers/clip-ViT-B-32, BGE + bge-reranker, CLAP. PEFT 0.19.1. tf-5.5.4 (sdpa returns None attentions →
  use EAGER + two-pass for attention capture; use `logits_to_keep` to avoid 38GB full-vocab-logits OOM).
- **Data:** `data/mmlongbench/` (MMLongBench: docQA/ICL/VRAG/NIAH counting+reasoning images all extracted).
  AudioMarathon = Lane B downloads.
- **Harnesses (reuse the pure parts + the reader/render):**
  - `scripts/mmlb_scoring.py` — vendored MMLongBench scorers (docqa/cls_acc/sub_em/count). ALL lanes score here.
  - `scripts/kg1_screen.py` — `load_reader()` (Qwen3-VL sdpa reader, per-image pixel budgeting, chat template),
    `render_context()`, `load_retrievers()` (CLIP), `paired_bootstrap_lb95()`, `select_topb`/`select_random`.
  - `scripts/niah_screen.py` — NIAH render (`<image>`-interleaved), `bm25_scores`, `fill_to_budget`, `_load_raw`.
  - `scripts/c1_selector.py` / `scripts/niah_coverage.py` — the qattn query-conditioned scorer (eager two-pass,
    chunked prefill, per-chunk max-agg) = the query-aware selection primitive.
  - `scripts/c6_readercal.py` — the LoRA train/eval loop (logits_to_keep, adapter on/off eval) = the adaptation
    primitive. `scripts/niah_qttt.py` — per-instance TTT loop.
  - Pinned subsets (seed 0, frozen): `kg1_pinned_subset.json`, `niah_pinned_subset.json` (counting),
    `niah_reason_pin.json` (reasoning). Reuse for comparability.
- **The SHARED BASELINE PANEL (compute once per cell, share via CROSS_LANE_LOG):** full-context, oracle-evidence,
  BM25/dense retrieval, random+trunc @matched budget. Lane A additionally builds the COMPRESSION family
  (SnapKV/H2O/FastV/LOOK-M) — **these become shared baselines for D (and B's analogue) — post them to the log.**

---
## 3. GPU COORDINATION (ONE 96GB GPU — MANDATORY)
There is ONE GPU and the machine-global `.haste_gpu.lock`. **Lanes MUST serialize GPU jobs.** Protocol:
- Before any GPU run: check `.haste_gpu.lock`; if held, do CPU/design/paper work and queue. Acquire → run →
  release. Never force-remove another lane's lock.
- **Parallelizable NOW without GPU contention:** Lane A paper writing/visuals (CPU), Lane C Fable research
  (web only), Lane B AudioMarathon download + setup (CPU/net), Lane D data-recipe design + corpus assembly
  (CPU). GPU-heavy runs (screens, training) serialize.
- Suggested GPU order (cheapest-decisive first): A's compression gate (~1-1.5 GPU-day, reuses pinned data) →
  B's audio viability screen → D's training (longest) ; C is web-only until it proposes a build.

---
## 4. CROSS-CONTRIBUTION PROTOCOL (the point of running 4 lanes together)
**`CROSS_LANE_LOG.md` is the shared, append-only bus.** Every lane POSTS (timestamped, lane-tagged) any result
another lane can use, and CONSUMES before duplicating work. Concretely wired dependencies:
- **A → all:** the faithful COMPRESSION FAMILY implementations (SnapKV/H2O/FastV ports to Qwen3-VL) + the
  shared panel numbers per cell. D uses them as baselines; B ports the query-aware scorer to audio spans.
- **A → D:** if A's query-aware compression wins on some stratum, D can train a small scorer-head to AMORTIZE
  it (learned query-conditioned compression) — a stronger combined claim.
- **D → A:** if D's training recipe lifts the base, A re-runs the compression contest on the improved base
  (compression-of-a-better-reader).
- **C (Fable) → all:** any new method class Fable surfaces gets routed to the lane best positioned to build it;
  Fable also red-teams the OTHER lanes' theses (it holds the whole failure history).
- **B ↔ A:** the query-conditioned SELECTION primitive (qattn) is modality-general — A (vision KV) and B
  (audio spans) share the scorer + the "lossy ∧ non-lexical ∧ reader-competent" cell-finder methodology
  (reuse the reasoning-text profile pattern: full@short vs full@long vs oracle vs retrieval@fair-budget).
- **Shared negative results:** any lane that re-derives a kill posts it so others don't repeat it.
- **Shared reviewer defense:** the executed panel + the 6-kill boundary map is a shared appendix — every lane's
  paper cites it to show the win is not a strawman (the field-wide "no serious retrieval panel" gap = our edge).

**Convergence check (weekly / at each lane milestone):** the orchestrator (or whichever agent is active)
reads CROSS_LANE_LOG, updates this file's status table, and re-routes: promote the winning lane to the paper,
fold others in as ablations/appendices, kill lanes that hit their own boundary (→ rescope, never boundary-paper).

---
## 5. LANE STATUS TABLE (update as lanes report)
**CONVERGENCE (2026-07-14):** the 4 lanes collapse onto ONE program = **PAQ (Prefill-once, Ask-many)**, a
multi-query KV-reuse compression class that beats the *reversibility-lacking* eviction family. Lane A builds v1
(its family ports = PAQ's baselines); Lane C brokered it + red-teamed; Lane B is dead (HeadRouter already
query-conditioned); Lane D = PAQ-v2 (amortized head) conditional on a measured ranking gap. Build spec:
`research/design_notes/paq_build_spec_2026-07-14.md`.

| Lane | Goal | Defined family to beat | Status |
|---|---|---|---|
| A → PAQ v1 | multi-query query-conditioned PAGE selection (page-routing; token-KV decode=v2); methods paper + visuals | reversibility-lacking one-prefill family {SnapKV-stale(M-agg),H2O,FastV,LOOK-M,KVzip,random,trunc}; SnapKV-fresh + full + oracle = reference rows | **PAQ_V1_GO** (frozen ca66292): paq 0.302 vs snapkv_stale 0.060, min_lb95 +0.207 doc-clustered; reversibility isolated (SnapKV fresh 0.244→stale 0.086 gold-recall). NOT-yet-believed → result cross-family review [running] → full contest → ≥500 confirmatory → paper. |
| B audio | query-conditioned audio span selection | AudioMarathon pruning family + HeadRouter + cascade | **KILLED as scoped** (2026-07-14, 2 independent reads): HeadRouter 2604.23717 already query-conditioned on identical bench+model; AudioMarathon has no long-context wall + thin/broken spans. Stood down; GPU released. Rescopes parked (human-gated). |
| C fable | a structurally new method class | (defined by Fable) | **DELIVERED** (2026-07-14, Fable a15cf49): PAQ + cheapest kill-gate + red-team of A/B/D. Note `lane_c_fable_2026-07-14.md`. Standing by to red-team the PAQ kill-gate result. |
| D → PAQ v2 | amortized query-conditioned scorer head (frozen reader = Finding-2-immune) | exact-top-b envelope − practical qattn scorer (the measured ranking gap) | **GATED** behind PAQ's exact-top-b result; corpus assembly DEFERRED. Distillation-at-scale ruled compute-dead; anti-forgetting has no measured headroom. |

**One-line:** four lanes, one GPU (serialize), one shared baseline/scorer library, one findings bus
(`CROSS_LANE_LOG.md`); every lane ships a defined-family methods win or rescopes — none may produce a boundary
paper. Read your lane's handoff + this file + `CROSS_LANE_LOG.md`, post what others can use, consume before you build.
