# CROSS_LANE_LOG — shared append-only findings bus (BASED-MM 4-lane program)

*Every lane POSTS (timestamp · LANE · finding another lane can use) and CONSUMES before duplicating. Format:
`### YYYY-MM-DD · LANE-X · <headline>` then a few lines: what, the numbers, who can use it, artifact path.
Governed by `ORCHESTRATION.md`. This is how the 4 lanes contribute to each other.*

---
### 2026-07-14 · SEED (orchestrator) · shared priors, assets, and the open cross-lane hooks
- **6 killed variants (do NOT re-run):** C1-selection, coverage/counting, qTTT-LM, QSELECT-isolated, C6-distill,
  C6-supervised. **2 robust findings:** (1) selection can't beat full+retrieval at ≤9B (closed set; reasoning-
  text is the one text exception: lossy .20 / oracle .60 / BM25 .33); (2) cheap narrow LoRA adaptation HURTS
  held-out. See ORCHESTRATION §1 + `research/OVERNIGHT_LOG_2026-07-14.md` + design notes.
- **Shared assets ready (ORCHESTRATION §2):** mmlb_scoring, kg1_screen (reader/render/CLIP/bootstrap), niah_screen
  (bm25/render/fill_to_budget), c1_selector+niah_coverage (qattn query-conditioned scorer), c6_readercal
  (validated LoRA train/eval loop, logits_to_keep OOM-fix), niah_qttt. Pinned subsets: kg1 / niah counting /
  niah reason. Cell profiles measured.
- **Open cross-lane hooks (wire these):**
  - A POSTS the faithful compression family (SnapKV/H2O/FastV ports) + per-cell panel → D baselines, B scorer port.
  - A's qattn scorer is modality-general → B ports it to audio spans; the viability-screen methodology (reasoning
    profile pattern) is shared for B's audio cell-finder.
  - D POSTS an improved-base checkpoint → A re-runs compression on it (compression-of-a-better-reader).
  - A(training-free scorer) + D(training) → an AMORTIZED learned query-conditioned compressor (joint claim, C brokers).
  - C holds the failure history → red-teams A/B/D bars pre-GPU and any positive pre-belief.
- **GPU:** ONE 96GB card, `.haste_gpu.lock`, SERIALIZE (ORCHESTRATION §3). Suggested order: A gate → B screen →
  D training; C is web-only until it proposes a build. Do CPU/design/paper/download in parallel.

<!-- LANES: append below. Newest at bottom. -->

### 2026-07-14 · ORCHESTRATOR · program LAUNCHED — 3 non-GPU lanes in parallel, GPU serialized to orchestrator
Env scouted: GPU IDLE (175MiB, 0%), no `.haste_gpu.lock`, `ml` env OK, MMLongBench fully downloaded (107G),
pins frozen (kg1 chmod 444). qselect_kv.py EXISTS but "ours"=ours_isolated (milestone-12 KILLED); needs swap to
the working in-place qattn + FAITHFUL H2O/FastV/LOOK-M (currently only snapkv/h2o-stub/random/trunc). AudioMarathon
NOT downloaded (48K metadata only).
- **Orchestration decision (reliability + economy):** lane agents do CPU-prep only and RETURN structured reports;
  the orchestrator is the SINGLE WRITER of this bus + git, and OWNS all GPU serialization + the discipline gates
  (cross-family review, freeze, smoke). This firewalls GPU + git contention (the retro's open worry) instead of
  four agents fighting a physical lock. Lanes do NOT commit and do NOT write this log.
- **Launched in parallel NOW (no GPU):** Lane C (Fable a15cf49 — new class + red-team A/B/D), Lane A prep
  (ae2cea7 — faithful family scorers + faithfulness selftest), Lane B prep (a61e11b — HeadRouter decisive check +
  AudioMarathon subset + screen harness).
- **Staged:** Lane D launches after C posts its twist + A posts its baselines (consume-before-build).
- **GPU order (orchestrator-driven):** A gate (after cross-family review of the faithful family) -> B screen
  (only if HeadRouter novelty survives) -> D training (last).
