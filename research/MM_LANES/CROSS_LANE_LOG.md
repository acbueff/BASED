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

### 2026-07-14 · LANE-C (Fable) · PAQ new method class + red-team of A/B/D → PROGRAM CONVERGES ON PAQ
Full note: `research/design_notes/lane_c_fable_2026-07-14.md` (arXiv-cited). Orchestrator-consolidated build spec:
`research/design_notes/paq_build_spec_2026-07-14.md`.
- **NEW METHOD CLASS = PAQ ("Prefill-once, Ask-many"):** our benchmarks are MULTI-QUERY (MMLongBench-Doc 8.1
  q/doc, LongDocURL 5.9 q/doc). Prefill the doc ONCE, retain full KV (~19GB@128K, fits 96GB), answer each query
  via query-conditioned decode-time top-k KV selection at budget b. **Defined family (one-prefill + budget-b):**
  {SnapKV-stale, H2O, FastV, LOOK-M, KVzip-port, random, trunc}; full-context + SnapKV-fresh = reference rows.
  Structural property the family LACKS = **reversibility** (every evictor commits to ONE subset before seeing
  all k queries; ours re-selects per query). Text lit already proves the family loses cross-query (KVzip
  2505.23416; Quest 2406.10774: 99% vs H2O 0-10% @tight budget). **NEUTRALIZES milestone-12** (the SnapKV
  single-query tie becomes a DIFFERENT class re-applied per-query over a retained cache); Finding-1 safe (never
  beats full); Finding-2 safe (zero training for v1). Slot re-verified open (nothing on MMLongBench 64-128K).
  Cheapest kill-gate (~0.5-1 GPU-day): EXACT per-step top-k (one matmul, no kernels) = the class's upper
  envelope, vs SnapKV-stale/H2O/random/trunc at 2.5/5/10% on mmlongdoc+longdocurl multi-query 64K; gate =
  exact-ours > SnapKV-stale LB95>0 pooled@5%. If the envelope can't win, the class is DEAD (cleanest kill).
  Over-optimism flags: F1 tie recurs if within-doc queries similar / answers short → PRE-REGISTER query-diversity
  strata; F2 KVzip is the real opponent → port faithfully; F3 we save bandwidth/compute NOT resident memory →
  state axes; F4 slot decays monthly. **Target lane: A builds v1 (merges its family ports); D = v2 amortized head
  ONLY if exact-top-k shows a measured ranking gap (Finding-2-immune, frozen reader).**
- **RED-TEAM verdicts:**
  - **A = REVISE → adopt PAQ.** "query-aware>query-agnostic" is a KNOWN text result (Quest/SnapKV) — one review
    cycle from "SnapKV ported to VLMs." CRITICAL landmine: FastV & LOOK-M both attend to the QUESTION text →
    reviewer reclassifies them query-aware → "query-agnostic family" collapses to {H2O,random,trunc}=strawman.
    FIX: define family by REVERSIBILITY/REUSABILITY, not query-awareness (= the PAQ framing). Endpoint
    under-powered (LB95>0 @n≈40 needs ~+10pp; +4pp≈2 items) → n≥100/cell or pooled-with-strata. reasoning-text
    needs a dense-RAG fair-budget reference row before headlining.
  - **B = KILL as scoped.** HeadRouter (2604.23717) is ALREADY query-conditioned (text→audio QK probe),
    training-free, on AudioMarathon, on Qwen2.5-Omni-3B/7B, beats FastV/DART/Frame/random, >vanilla @70% retain;
    AudioMarathon audio only 2,250-7,500 tokens (no long-context wall). Lane B STOOD DOWN (msg sent). Rescope
    candidates parked: beat-HeadRouter-head-to-head@10% (holds only ~80.7% vanilla) / port PAQ to audio / >30min audio.
  - **D = REVISE → becomes PAQ-v2.** Distillation-at-scale compute-DEAD (MMProLong=5B tokens; 128K-seq won't fit
    one 96GB card). Anti-forgetting has no measured headroom on native-long Qwen3-VL-8B. D's ONLY Finding-2-immune
    twist = the amortized scorer head (frozen reader) = PAQ v2, gated on a measured ranking gap. D GATED behind
    PAQ's exact-top-k result; corpus-assembly DEFERRED.
- **ORCHESTRATOR ROUTING (convergence check):** promote PAQ to the headline; Lane A builds v1 (its single-query
  family ports become PAQ's baselines + the paper's reference rows — no work wasted); Lane B dead; Lane D = PAQ-v2
  conditional on a ranking gap. Next GPU spend = the PAQ exact-top-k kill-gate (after faithful-family cross-review
  + freeze). Surface to human at the kill-gate result (win-to-confirm / rescope fork).

### 2026-07-14 · LANE-B (audio) · KILL confirmed from the PRIMARY PDF + broken screen premise → STOOD DOWN
Independent 2nd confirmation of Lane C's HeadRouter finding, read from the source PDF (not abstract):
- **HeadRouter (2604.23717) IS query-conditioned.** §3.3.5 / Eq 15-17 / Alg 1: a text→audio QK probe averaged
  over ALL text (question) tokens = *exactly* Lane B's proposed primitive. Table 1 on **Qwen2.5-Omni-7B**
  (the intended reader), AudioMarathon: retain 70% → 103.0% of vanilla; 40% → 97.6%; 10% → 83.1% (best of
  {Random,FastV,DART,Frame,HeadRouter} at every ratio). BUT the "beats vanilla" avg is task-heterogeneous —
  SED (the one nominal span task) is FLAT (78.0 vs 78.4 @70%); the gain is driven by SAR (global attribute).
- **The "span-annotated" premise is mostly NOT REAL** (metadata-only pull, no audio): SLUE/SER = entity-count
  MCQ, zero location metadata; SED (254) = 232 single-file (crop offset not exposed, arithmetic fails on 2
  checked examples) + only ~22 genuine multi-segment haystacks with NO per-segment gold label in the JSON.
  Screen pin on n=150 real metadata: 124 single-segment (oracle==full by construction), only 13/150 true
  haystacks with gold UNRESOLVED. So gates (b) lossy + (c) non-saturating already look doomed pre-run.
- **Actions:** STOPPED before the 63.6GB audio download (766KB JSON metadata only, in data/audiomarathon/DESED/).
  Built `scripts/audio_screen.py` (CPU-selftest OK; GPU `execute()` deliberately left NotImplementedError —
  don't build untested audio/ffmpeg code for a killed method). Verdict = **KILL as scoped.**
- **Rescope options parked (human-gated, low priority):** (a) resolve the 22-item haystack gold via raw DESED
  weak-label TSV → underpowered n≈22 screen; (b) reproduce HeadRouter (non-novel); (c) Whisper-cascade
  (VoiceGiraffe) as a separate empirical finding; (d) free the GPU for A/D (CHOSEN). GPU slot released to Lane A.

### 2026-07-14 · ORCHESTRATOR · GPU probe-smoke of Lane A family scorers → 2 must-fix bugs (fixed before gate)
Smoked a snapshot of the pre-PAQ family scorers (M5 lesson: GPU-smoke the full path). Caught BEFORE the GPU-day gate:
- **BUG 1 (text/counting):** H2O/FastV via `output_attentions=True` materializes ALL layers' full LxL attention
  at once (~77GB bf16 even at 8K) → every item errored. **BUG 2 (vision/longdocurl):** `VisionBackend.family_scores`
  full forward with `output_attentions=True` → cuDNN CUDNN_STATUS_INTERNAL_ERROR on the conv3d patch_embed
  (workspace exhaustion). Log: `research/paq_smoke.log`.
- **Root cause / contrast:** the PROVEN scorers (c1_selector.load_scorer, niah_coverage.load_text_qattn) use the
  EAGER TWO-PASS (Pass-1 prefill output_attentions=False → KV; Pass-2 short question-preview output_attentions=True
  → tiny [n_q × L] matrix). Only the new query-agnostic self-attention family path used the naive full-forward.
- **FIX routed to Lane A (OOM-safe + MORE faithful):** compute H2O/FastV via PER-LAYER forward HOOKS during the
  chunked prefill (accumulate attention-received column-sum for H2O = canonical during-prefill accumulation,
  resolves flag #4; grab layer-2 row for FastV), discard each layer's matrix immediately; reuse the c1_selector
  two-pass for the vision path. Never call output_attentions=True on the full context. Re-smoke the ACTUAL PAQ
  harness (both cells, all buckets incl 128K) before freeze+gate.
- **Lesson (shared):** the family-scorer path is the one place the program's OOM/env bugs live; smoke it every time.

### 2026-07-14 · ORCHESTRATOR · PAQ smoke GREEN + cross-family review = REVISE-before-freeze (fixes routed to A)
- **Smoke (paq.py --smoke 1 --cell all):** FULLY GREEN — capture-guard cleared (Qwen3-VL returns 4D attn to the
  hooks), vision cuDNN fixed, counting 128K clean. n=17 hint: attn(exact/paq) ~0.29-0.44 vs snapkv_stale/h2o 0.0,
  full ~0.58, oracle ~0.7 — directionally pro-PAQ, NOT believed (n=17; snapkv_stale=0.0 everywhere flagged).
- **Cross-family review (codex code + Sol methodology; note `paq_xfam_review_2026-07-14.md`) → REVISE.** Both:
  the gate can BOTH false-kill AND false-pass. MUST-fixes routed to Lane A: (1) primary gate = min over the WHOLE
  faithful stale family incl kvzip, not snapkv_stale alone (Sol counterexample 60/48/64; the smoke's kvzip>exact
  hint is the warning); (2) rename exact→attn_max, failure=NO-GO not class-death, add oracle futility test;
  (3) ESTIMAND — v1 is PAGE-ROUTING (coarse-score→pick pages→full-res reread), frame it as such; token-matched
  masked-KV-decode = v2 [orchestrator scope call; page-routing-first is also correct sequencing]; (4) bootstrap by
  DOCUMENT not query + expand pin to ≥30 docs/cell (from 21/22); (5) strongest stale-SnapKV = aggregate first M
  queries; (6) hygiene (complete-cases by row, freeze q-order, one-sided LB95, SnapKV-fresh safeguard, strata
  doc-level+exploratory). Faithful KVzip-reconstruction deferred (kept in the gate family as recv_max proxy).
- **This is the anti-strawman gate WORKING** — the "cheap 0.5-1 GPU-day kill-gate" becomes a properly-powered
  faithful-family doc-clustered page-routing contest before it means anything. Lane A revising (CPU) → re-smoke →
  freeze → real gate. Next fork for human = the REAL gate result (or a scope override on page-routing-vs-KV-decode).

### 2026-07-14 · LANE-A/ORCHESTRATOR · PAQ v1 REVISED (all 7 review fixes) → re-smoking → freeze → gate
Lane A landed all 7 fixes; orchestrator spot-checked the load-bearing logic (correct). Revised harness (`paq.py`):
- **Best-of-family gate:** `beat_ALL_family_lb95 = all_f LB95(attn_best − f) > 0` over EVERY stale arm INCL kvzip
  (GATE_ARMS=ALL_ARMS). Selftest encodes Sol's kvzip counterexample → gate correctly FAILS.
- **attn_best = per-query max(attn_max, paq)** is the gate method (paq beat attn_max on mmlongdoc → neither
  dominates). `exact`→`attn_max` (not a ceiling). Verdict tree: PAQ_V1_GO / NO_GO_INCONCLUSIVE / CLASS_DEAD_NO_HEADROOM
  (only if futility UB95(oracle−best_stale) ≤ +2pp) / INSUFFICIENT_POWER. All 4 branches synthetic-validated.
- **Doc-CLUSTER paired bootstrap** (resample docs, equal cell weighting, one-sided 2.5th pct) — fixes
  pseudoreplication. **Complete-cases by row** (OOM can't misalign). **Fresh safeguard** LB95(attn_best−fresh)>−2pp.
- **Estimand = PAGE-ROUTING** (v1); token-matched masked-KV decode = v2. **Strongest stale-SnapKV** = mean over
  first M=min(3,k) queries (frozen arrival order). **Pin expanded: longdocurl 30 docs/164 q, mmlongdoc 30 docs/157 q**
  (floors ≥30 docs & ≥100 q/cell met). commitment_pressure strata metric added (EXPLORATORY, doc-level).
- Disclosed proxies (in-code): FastV context-only, LOOK-M→H2O on image pages, KVzip=recv_max (IN the gate family).
- **Status:** re-smoking the revised path (--smoke 2 --cell all). Clean → FREEZE (chmod444+sha256 paq.py+pin+meta)
  → run the decisive gate (--run --cell vision --gate-only). pin_sha256 6232012e4a2c05a8… (pre-freeze).

### 2026-07-14 · LANE-A/ORCHESTRATOR · PAQ v1 GATE = **PAQ_V1_GO** (first non-receding positive of the program)
Frozen run (paq.py 735eecaa…, pin b194ed84…, commit ca66292). Result note `paq_gate_result_2026-07-14.md`.
- **GO, decisively:** pooled doc-cluster best-of-family, both cells (30 docs/164+157 q). paq(OURS) acc **0.302**
  vs strongest stale arm snapkv_stale **0.060** (+0.24); `min_lb95_over_family = +0.207`; also beats snapkv_fresh
  +0.11 (LB95 +0.084). oracle ceiling 0.488.
- **Reversibility isolated (NOT a strawman):** SAME SnapKV scorer drops fresh 0.244 → stale 0.086 gold-recall
  (2.8×) from committing once — the win is the commit-once constraint, not a crippled baseline. Robust claim
  rests on this contrast, not the weak query-agnostic arms (h2o/fastv ≤ random — expected query-blindness; disclose).
- **Caveats (honest):** cheap gate (b=5% only, no full-context row, attn_best gate-stat 0.321 mildly optimistic →
  report paq 0.302); 37% queries oracle-unanswerable (base-model ceiling); estimand = PAGE-ROUTING v1.
- **Next (surfaced to human as the win-to-confirm fork):** (a) result cross-family review (Sol+codex) of THIS
  positive [LAUNCHED]; (b) full contest `--run --cell all` (all budgets + full + counting); (c) ≥500 confirmatory;
  (d) Lane A writes the paper + dataviz. **Lane D UNLOCKED:** oracle 0.488 − paq 0.302 = +0.19 headroom for a
  learned per-query head (PAQ-v2).

### 2026-07-14 · ORCHESTRATOR · RESULT cross-family review = **GO NOT BELIEVED — reversibility NOT isolated**
Both reviewers (codex NEEDS-Y, Sol NEEDS-ISOLATION) + my own offline reproduction converge: the PAQ_V1_GO is a
**weak-baseline artifact**, NOT proof of reversibility.
- **Countercheck (reproduced offline from the frozen results+pin):** PAQ gold-recall 0.438 vs BEST-STATIC single
  commitment (top-k pages by gold-frequency) 0.392 → doc-cluster **LB95(paq − best_static) = −0.037 (includes 0)**.
  A GOOD single fixed commitment nearly matches per-query re-selection → snapkv_stale's 0.086 is a poor-static-
  selector artifact, NOT the structural cost of committing once. Reversibility (the novelty) is unproven.
- **Other review findings folded:** `attn_best` is UNDEPLOYABLE (peeks at gold task score; Sol) → report PAQ only
  (LB95 vs stale +0.186, vs fresh +0.065). DROP the "beats the eviction family" claim (h2o/fastv/lookm/kvzip
  ≤ random = strawman-attackable) → honest comparators = paq_stale, best_static, snapkv_stale/fresh. Beating fresh
  not required (weak port). 37% oracle-unanswerable; oracle NOT a ceiling (PAQ>oracle on 13 q). Framing = page-routing.
- **DECISIVE next test (both reviewers; Sol: "if isolation weak, do NOT fund the confirmatory"):** ACCURACY
  isolation — add `paq_stale` (PAQ's OWN scorer committed once, predeclared normalized first-M aggregate) +
  `best_static` (oracle-fixed subset). Reversibility ISOLATED iff BOTH LB95(paq − paq_stale) > 0 AND
  LB95(paq − best_static) > 0 in accuracy, doc-clustered. Routed to Lane A (paq.py un-frozen for v2; v1 frozen in git).
  gold-recall countercheck PREDICTS weak isolation → likely NO_GO-as-reversibility. Confirmatory HELD (not funded).

### 2026-07-14 · LANE-A/ORCHESTRATOR · v2 ISOLATION gate = **REVERSIBILITY_ISOLATED (pooled) — but nuanced/heterogeneous**
Frozen v2 (paq.py e9e06aad, commit f7e7a53). Verdict `paq_verdict.json`. The gold-recall countercheck was
MISLEADING — in ACCURACY paq DOES beat the static commitments (the benefit is READING QUALITY: per-query targeting
cuts distractor pages, so paq answers better even when gold-coverage is similar; paq>oracle on 13 q confirms
oracle isn't a strict ceiling). Honest per-cell:
- **paq vs paq_stale (SAME scorer, commit-once) — ROBUST, BOTH cells:** longdocurl +0.247 (LB95 **+0.154**),
  mmlongdoc +0.153 (LB95 **+0.093**). The clean, DEPLOYABLE reversibility claim.
- **paq vs best_static (gold-oracle static CEILING) — longdocurl ONLY:** longdocurl +0.141 (LB95 **+0.037**),
  mmlongdoc +0.063 (LB95 **−0.017**, NOT isolated). Pooled +0.102 (LB95 +0.037) carried by longdocurl.
- **Mechanism CONFIRMED (longdocurl, pre-registered):** edge is in HIGH-commitment-pressure docs (paq−best_static
  LB95 +0.045, ISOLATED) and REVERSES in low-pressure (−0.292 — static wins when one subset serves all queries).
  Exactly the reversibility prediction. (mmlongdoc strata murkier — both fail best_static.)
- **Answerable subset (oracle==1, n=135):** effect LARGER — paq 0.570 vs paq_stale 0.189 (LB95 +0.269) /
  best_static 0.370 (LB95 +0.051). Both isolated.
- Secondary: paq beats the whole eviction family (min_lb95 +0.21) + snapkv_fresh (+0.069) — but family DEMOTED
  (≤random, strawman-attackable); the honest headline rests on paq-vs-paq_stale (+both cells) + paq-vs-best_static
  (longdocurl) + the pressure-gradient mechanism.
- **VERDICT: the program's FIRST scrutiny-surviving positive — real but MODEST + HETEROGENEOUS.** Not a slam-dunk
  (beats the oracle-static ceiling on 1/2 cells; margin marginal). SURFACED to human as the win-to-confirm +
  resource fork (fund the ≥500 confirmatory + full-context reference + honest per-cell reporting, OR more scrutiny).

### 2026-07-14 · HUMAN DECISION + ORCHESTRATOR · FULL PUSH — build ≥500 confirmatory → paper
Human chose "Commit to the full push" (straight to the ≥500-query confirmatory + Lane A paper, accepting the spend).
Executing with discipline preserved: (1) Lane A builds a SEPARATE larger pin `research/paq_confirm_pin.json`
(≥80 docs/cell target, ≥250 q/cell; Sol: more independent DOCS) + a `--pin` arg — the frozen v2 screen pin + its
isolation result stay untouched/reproducible (committed 845195e). (2) Pre-registered = SAME frozen belief gate +
arms, just more data. (3) Re-freeze v3 (paq.py + confirm pin) → GPU-smoke → run `--run --cell all` (all budgets
2.5/5/10% + full-context reference + counting). (4) Paper (Lane A, honest scope: reversibility deployable both
cells; oracle-static ceiling longdocurl-only; page-routing; mechanism = commitment-pressure gradient; per-cell,
no over-claim) drafts in PARALLEL during the GPU run. Lane D (PAQ-v2 learned head) stays unlocked/human-gated.

### 2026-07-14 · LANE-A/ORCHESTRATOR · PAQ paper DRAFT + figure infra done (provisional) — honest-claims check PASSED
`paper/main.md` (full draft) + `scripts/paq_figs.py` (reads verdict JSON, light+dark, dataviz-validated,
self-stamped provisional/final) + `paper/figs/` (8 PNGs, currently from partial n=17 → provisional). Ran NO GPU
(confirmatory holds the lock; only read its partial output — no interference).
- **Orchestrator honest-claims check = PASS:** genuine methods paper, not a boundary paper. §1 "What we do not
  claim" (no full-context win, no universal oracle-ceiling win, no token-KV savings, doesn't headline beats-family);
  per-cell everywhere; family demoted to controls + proxies disclosed; reading-quality mechanism sound; cross-family
  review cited as anti-strawman appendix. Framing defensible.
- **FINALIZATION CHECKLIST (post-confirmatory, one coherent pass):** (1) re-run `paq_figs.py` on the FINAL 907-q
  verdict (figures currently provisional n=17); (2) [SCREEN]→confirmatory numbers throughout; (3) **soften
  best_static "best possible single commitment" → "a strong GOLD-INFORMED static ceiling (top pages by gold
  frequency); not provably accuracy-optimal"** (over-claim, orchestrator + Lane A flagged); (4) confirm the
  pressure-gradient mechanism (Fig C) REPLICATES at 80 docs/cell before headlining §5 Mechanism — else soften to
  "consistent with, pending"; (5) refresh 37%-oracle-unanswerable + n_paq_beats_oracle from the confirmatory;
  (6) verify citation keys vs based-wiki bib; (7) version paper/ via nested-repo / git add -f (gitignored);
  (8) cross-family review the FINAL paper's claims before any submission. Then Artifact visual-story (optional).

### 2026-07-15 · ORCHESTRATOR · CONFIRMATORY RESULT (903/907 vision q, 80 docs/cell) = **REVERSIBILITY_ISOLATED, STRENGTHENED**
Run hit the 10h timeout mid-final-scoring (EXIT 124) at 903/907 vision q; re-scored the flushed rows (CPU, lock
clear) → the real verdict (commit b653e85). Counting cell truncated (rescope-only, not the primary claim).
- **BOTH cells now beat BOTH baselines** (screen heterogeneity RESOLVED at 80 docs): paq−paq_stale LB95
  **+0.184** longdocurl / **+0.126** mmlongdoc; paq−best_static LB95 **+0.045** / **+0.063** (screen mmlongdoc was
  −0.017). Pooled +0.168 / +0.067. Answerable subset (n=407) stronger: +0.324 / +0.135. floors_ok, 80 docs/cell.
- **Budget curves monotone all 3 budgets (2.5/5/10%), both cells:** paq > paq_stale + best_static throughout;
  longdocurl paq@10% 0.518 ≈ full 0.546 (10% of pages ≈ full-context accuracy = the efficiency story).
- **Mechanism (nuanced, honest):** longdocurl pressure gradient CLEAN (paq−best_static high +0.138 / low +0.036,
  low not isolated); mmlongdoc benefit BROAD across pressure (low +0.103 / high +0.084, no clean gradient) → frame
  as "reversibility signature clear on longdocurl; broad benefit on mmlongdoc," NOT a universal gradient.
- **n_paq_beats_oracle 28** (oracle not a strict ceiling). Figures re-rendered on the final verdict.
- **STATUS: the first genuine, scrutiny-surviving, confirmatory-STRENGTHENED positive of the program.** Next:
  finalize paper prose ([SCREEN]→confirmatory numbers + soften best_static "best possible"→"strong gold-informed"
  + mechanism-nuance + note counting truncated) → cross-family review FINAL claims → human call on submission +
  Lane D (PAQ-v2). Counting NOT re-run (single-query, not the multi-query headline).

### 2026-07-15 · ORCHESTRATOR · FINAL AAAI review (codex+Sol) = NEEDS-CHANGES; decisive experiment = RETRIEVAL BASELINE
Note `research/design_notes/paq_aaai_review_2026-07-15.md`. Both reviewers converge: believable Qwen3-VL page-routing
result, but weak-reject/reject as-written. **#1 threat (both): no deployable query-conditioned RETRIEVAL baseline
→ "PAQ may just be ordinary query-conditioned retrieval."** Decisive + cheapest de-risk. Pages image-only → use
ColPali/ColQwen2 (SOTA, downloaded) + CLIP, fresh + stale.
- **Sequencing:** retrieval baseline FIRST (the gate — if PAQ doesn't beat it, REFRAME as a multi-query regime
  study, not a superior router). Then the rest.
- **Cheap CPU analyses (Lane A running now, no GPU):** independent-extension (50 NEW docs/cell — the 80-doc pin ⊇
  the 30 screen docs, so it's NOT an independent confirmatory); FORMAL mechanism interaction test (mechanism claim
  likely FAILS — no sig interaction; longdocurl low-pressure +0.036 not a reversal, mmlongdoc broad); missingness
  (4 timeout-missing q + worst-case); estimand alignment.
- **Claim fixes (fold before Fable composes):** best_static→gold_frequency_static (NOT a ceiling); LB95 relabel
  (two-sided-95% lower bound); DEMOTE mechanism; drop "retrieval subsumed"; family stays demoted; scope = Qwen3-VL-8B
  CASE STUDY (2nd VLM → nice-to-have, avoids 3-7 GPU-days).
- **Deferred/nice:** static-control robustness (M/perms/agg) + efficiency table (run after retrieval gate passes);
  aggregation/layer/head ablations; token-KV bridge; faithful KVzip/SnapKV. DROP counting (single-query).
- Lane A building retrieval arms + relabels + paq_aaai_analyses.py (v4, un-frozen). Orchestrator runs the retrieval GPU pass, then re-freezes.

### 2026-07-15 · ORCHESTRATOR · DECISIVE RETRIEVAL GATE = REVERSAL — PAQ LOSES to ColQwen2-fresh
The reviewers' #1 threat REALIZED. PAQ vs deployable retrievers @ b=5%, 903 q, doc-cluster LB95:
- **PAQ − ColQwen2-FRESH (SOTA doc retriever, re-rank/query): delta −0.099, LB95 −0.129 → PAQ LOSES.**
  (ColQwen2-fresh 0.512 vs paq 0.385 longdocurl; 0.328 vs 0.258 mmlongdoc.)
- PAQ − ColQwen2-STALE (commit once): +0.145 (LB95 +0.101) ✅ ; PAQ − CLIP-fresh: +0.162 (+0.128) ✅.
- **Interpretation:** REVERSIBILITY (re-select > commit-once) is REAL + GENERAL — holds for PAQ's attention scorer
  AND for ColQwen2 (fresh 0.512 >> stale 0.216). But PAQ's attention selector is NOT the best selector — a SOTA
  dense retriever re-ranked per query BEATS it. So PAQ is NOT a superior routing METHOD; the honest finding is the
  multi-query REVERSIBILITY REGIME (exactly Sol's predicted reframe). The frozen gate (paq vs paq_stale/gold_static)
  still passes — but that gate never included a strong deployable retriever; the secondary retrieval comparison is decisive.
- **MANDATE TENSION:** human forbids a boundary/regime paper + expects a METHOD that beats baselines. PAQ loses to
  the strongest deployable baseline (ColQwen2-fresh). LaTeX/Fable build HALTED. SURFACED to human as a hard fork:
  reframe-to-regime (forbidden?) / pivot to a method that beats ColQwen2 (Lane D learned head or hybrid; speculative,
  GPU-days) / efficiency-angle (PAQ training-free+reader-reused but LESS accurate → weak) / human reconsiders scope.

### 2026-07-15 · ORCHESTRATOR · PIVOT (human: beat ColQwen2) — fusion cheap-kill DEAD; learned-head is the last shot
Human chose "pivot to beat ColQwen2." Cheap-kill (CPU, cached scores, 903 q):
- oracle-best-of-{ColQwen2,PAQ} − ColQwen2-fresh = **+0.035 (LB95 +0.024)** → even a PERFECT fuser gains ~3.5pt.
- Complementarity WEAK: ColQwen2 wrong on 419 q, PAQ rescues only 6%; reverse 19%. PAQ's attention ≈ redundant with + weaker than ColQwen2.
- → **fusion/rerank sub-path DEAD.** Remaining shot = a LEARNED HEAD on RICHER reader features (per-layer/head
  attention, not PAQ's mean-agg), Finding-2-immune (frozen reader). Honest odds LOW.
- **Disciplined plan:** learned-head CHEAP FEASIBILITY GATE first — dump per-page reader attention features
  (all layers/heads) via a GPU feature-only pass; train a PROBE (logistic reg) on gold with HELD-OUT-DOC CV;
  gate = probe top-b beats ColQwen2-fresh in gold-recall (LB95>0) on held-out docs. If probe can't beat ColQwen2
  → learned head DEAD → report (pivot exhausted). If it rescues → build the full head + read-eval. Routed to Lane A.

### 2026-07-15 · SOL (efficiency red-team) · efficiency-ONLY = WEAK-REJECT; concrete bars for a defensible win
PAQ = "lower-dependency operating point," NOT "better than retrieval" (gives up 7-12.7 acc pts). "Training-free/
no-retriever" is a real DEPENDENCY property but NOT auto an efficiency result (ColQwen2 off-the-shelf, amortizes
doc-encoding, cheap MaxSim; PAQ adds reader-scale coarse prefill PER QUERY — may cost MORE). Efficiency-only AAAI
= weak-reject; rebuttal "−7 to −12.7 pts for an unmeasured efficiency claim" is currently correct. 6%-rescue +
+3.5 oracle-fusion ceiling = weak complementarity.
**Concrete WIN bars (predeclare):** (a) PAQ within 2-3 pts of ColQwen2, LB95 > −0.03, BOTH cells [non-inferiority
+ dependency story]; OR (b) within 5 pts + a MEASURED ≥2× latency/storage saving or cheaper GPU tier; OR (c)
realized fusion beats ColQwen2 by ≥~2 pts (narrow). Efficiency measurement must report cold/warm start, retriever
co-resident vs sequential, index bytes/page, over several queries-per-doc. → real prize = close the accuracy gap
(Fable tweaks); efficiency table (Lane A) must SHOW savings for framing (b).

### 2026-07-15 · LANE-A/ORCHESTRATOR · fusion ceiling CONFIRMED dead; pivot rides on closing the ~10pt gap
`scripts/paq_fusion_arms.py` (fusion_fresh held-out-weight + rerank_fresh) + `scripts/paq_efficiency.py` built,
CPU-selftest green. CPU ceiling (--analyze, n=903, doc-cluster): oracle-best-of-{PAQ,ColQwen2} − ColQwen2 =
+0.035 pooled (long +0.041 / mmlo +0.030); PAQ rescues ColQwen2 2.9%, loses 11.3%; ColQwen2 gold-recall 0.754.
→ realized fusion << Sol's +2pt bar. **DECISIVE: paq−ColQwen2 ≈ −0.099 (~10pt) meets NEITHER win bar → fusion +
efficiency are SUPPORTING, not the win. The win REQUIRES closing the ~10pt accuracy gap (Fable scorer tweak) —
a hard bet vs a purpose-trained SOTA retriever.** GPU DEFERRED (fusion reads + efficiency table only matter IF the
gap closes; CPU ceiling already conclusive) — economize; everything rides on Fable's accuracy path.

### 2026-07-15 · FABLE + ORCHESTRATOR · CAPS scooped the method; only PAQ-T has headroom; regime escape DEAD
Fable note `research/design_notes/fable_paq_vs_colqwen_2026-07-15.md`.
- **CAPS (ACL 2026, Zhu et al.) already publishes reader-attention page selection beating ColPali on OUR benchmarks**
  (MMLongBench R@5 78.9 vs 72.0); its TRAINING-FREE variant lands just below ColPali (70.9) — matching our result —
  and light LoRA calibration (scoring adapter, reader frozen, 6.4k off-benchmark triplets, expert-head not mean,
  full page res) flips the sign. → the "attention selects pages" METHOD is NOT novel; training-free PAQ can't beat
  a trained retriever (us + 2 papers).
- **Priced on cached data (zero GPU):** REGIME escape DEAD — PAQ loses BOTH strata (single-gold −0.110, multi-gold
  −0.086); no question-type where attention>retrieval. Cascade headroom exists (ColQwen2 recall@3b 0.84/0.76 vs @b
  0.69/0.56) but realizing it needs a reranker better-than-ColQwen2-within-its-shortlist → a CALIBRATED head, not raw PAQ.
- **Only viable win-path = PAQ-T** (expert-head + higher scoring-res + CAPS-style LoRA calibration; ~20-40% for
  parity/win, requires a scoring-adapter LoRA build). Oracle headroom +0.10 real (not saturation); coarse ~70 tok/page
  vs ColQwen2 ~1024 patches = resolution starvation likely a big chunk of the −0.10. Cheap PAQ-T gate FIRST (Fable):
  4×-res + expert-head ZERO-SHOT recall vs ColQwen2 — stop if >10pt below (LoRA won't close it).
- **Surviving narrative (even if PAQ-T wins) = "one coarse prefill, MANY queries" (multi-query amortization +
  reversibility)** — CAPS is single-query + concedes this regime; NOT "attention beats retrievers." Best realistic
  outcome = non-inferiority + multi-query-amortization/efficiency, not a clean beat. → SURFACED to human as strategic fork.

### 2026-07-15 · FABLE (extensions) · un-scooped contribution EXISTS but only BELOW page granularity
Note `research/design_notes/fable_paq_caps_extensions_2026-07-15.md`. **Reframe: page QUANTIZATION (not selection
quality) is the binding constraint** — ColQwen2 wins page-level, but whole-page budget is wasteful; go below page.
Open cell (triple-confirmed vs RegionRAG/Snappy/AGREE/VRAG-RL/ViCrop): reader's-own-attention REGION selection @
inference + E2E QA @ matched-TOKEN budget vs page-retrieval + long docs + multi-query amortized. Nobody has ≥3/4.
- **E2 "PAQ-KV" (highest EV, 25-35%):** per-query Quest-style REVERSIBLE KV-block selection from the retained
  full-ctx cache (= the deferred token-level "v2"); no re-read, zero fragmentation. **Accuracy TARGET = full-context,
  which ALREADY beats ColQwen2-fresh in our confirmatory (+0.033/+0.069)** — only route with target above baseline.
  Cost = 2-4 day engineering spike (Qwen3-VL block-top-k; M-RoPE/DeepStack caveats) → 150-q screen vs cached arms.
  Weak point: longdocurl +0.033 inside CI (40-45% pooled-only).
- **E1 "PAQ-Fovea" (highest novelty = CAPS's own L2 open problem, 15-25%):** expert-head page-rank + within-page
  heatmap → merged regions → foveated native-res re-read @ token budget matched to ColQwen2@5%-pages; budget from
  ~2-3 whole pages → evidence regions from ~8-10 pages (attacks the recall deficit). Patch-map = ~free rider on the
  feature dump; screen MUST include a ColQwen2-patch-region control. Needs a ~+0.14 swing (biggest ask).
- L1 high-res-alone DEAD (CAPS pre-claims); cross-page-reasoning DEAD (our strata).
- **Unifying thesis: "page → region → token reversibility" — page-quantization is the binding constraint.** Verdict:
  a genuine beats-baseline contribution CAPS/ColQwen2 don't own EXISTS below page level; nothing >~1-in-3. E2 = the
  only accuracy-target-above-baseline route. → consolidate with the PAQ-T page-gate result, surface to human.

### 2026-07-15 · ORCHESTRATOR · PAQ-T zero-shot gate = PAQ_T_VIABLE (recall gap to ColQwen2 CLOSED via expert-head)
`scripts/paq_t_gate.py --run` (target-total 6000, all 903 q, held-out-doc expert-head CV). VERDICT PAQ_T_VIABLE,
worst per-cell recall gap = **−0.96pt** (parity). Held-out expert-head recall@b: longdocurl **0.674** vs ColQwen2
0.664 (in-harness); mmlongdoc **0.628** vs 0.536 → PAQ-T matches/beats ColQwen2 on page-selection recall, ZERO-SHOT.
Attribution: coarse-mean 0.494/0.443 → hires-mean 0.523/0.460 (res +0.02-0.03) → expert-heldout 0.674/0.628
(**expert-head gain +0.15-0.17** = the big lever; CAPS's insight — mean-agg dilutes). Picked heads layers 18-21
(21_10 in both cells; CAPS ~layer27). CAVEATS: (1) RECALL parity ≠ ACCURACY parity → PAQ-T read-eval REQUIRED next;
(2) expert-head selection IS CAPS's method → novelty stays multi-query amortization; (3) res capped (OOM) not full.
→ the −10pt accuracy gap was largely a MEAN-AGG artifact. Non-inferiority (Sol bar b) now plausibly reachable
zero-shot. NEXT: PAQ-T accuracy read-eval (read expert-head top-b pages, score vs ColQwen2). Verdict paq_t_gate_verdict.json.

### 2026-07-16 · ORCHESTRATOR · PAQ-T ACCURACY READ-EVAL = NON-INFERIOR (parity, NOT a beat) + a KV-cache bug found & fixed
Session (opus-4.8[1m]) built + ran the PAQ-T accuracy read-eval `scripts/paq_t_readeval.py` (frozen meta
`research/paq_t_readeval_frozen_meta.json`). The disciplined pipeline caught a real bug and resolved a real BLOCK.
- **BUILD cross-family review (codex gpt-5.3-codex-high + Sol gpt-5.6-sol-xhigh, NON-MAX per human directive):**
  mechanism sound, but Sol BLOCK = **KV-CACHE POLLUTION** — transformers 5.x mutates the retained DynamicCache in
  place; the per-query scoring loop reused the doc prefill WITHOUT `past.crop(n_ctx)`, so query qi saw q0..q_{i-1}
  (documented precedent `eval_o13_arms.py`). Present in the recall gate AND the confirmatory `paq.py`
  `HookedBackend.query_scores` (the REVERSIBILITY crown jewel). Also folded: gate-pinned auditable fold map +
  drift assert, both-cells + power floors, smoke-isolated fingerprinted resume, per-cell missingness sensitivity,
  all-layer hires-mean, claim reframed "cross-validated BENCHMARK-SUPERVISED (NOT zero-shot)".
- **Blast-radius diagnostic** (`paq_kvcrop_diag.py`, 6 docs/cell): bug is NOT inert — for a FIXED head it inflates
  recall ~+0.05 and shifts selections (top-b Jaccard 0.82), growing with query index (jacc 1.00→0.61 q0→q6).
- **Recall gate REGENERATED CLEAN** (crop fix): STILL `PAQ_T_VIABLE`, recall ~unchanged (long 0.683 / mmlo 0.626 vs
  polluted 0.674/0.628) — CLEAN CV picks a more-robust head (21_11 both cells); PAQ-T recall ≥ ColQwen2 both cells
  (gaps −1.9/−9.0pt). The diagnostic's −0.05 was a small-sample fixed-head artifact; full CV compensates.
- **Crown-jewel REVERSIBILITY verified ROBUST** (`paq_reversibility_crop_check.py`, 24 docs, clean vs polluted paq
  vs paq_stale, confirmatory coarse 128/3500): CLEAN delta **+0.264 (LB95 +0.187)** vs POLLUTED +0.284 — bug
  inflated it only ~0.02 (7%); paq−gold_static also survives (+0.187). The shared-scorer isolation design largely
  cancels the pollution in the contrast. **The confirmatory reversibility claim STANDS.**
- **READ-EVAL primary (frozen, smoked, clean crop-fix), paq_t vs cached ColQwen2-fresh @ b=5%, paired doc-cluster:**
  complete-case = `PAQ_T_ACC_NONINFERIOR` (long +0.006 LB95 −0.018; mmlo +0.039 LB95 +0.014; pooled +0.023 LB95
  +0.005). Secondary: **paq_t − paq (original) = +0.119**, **paq_t − hires-mean = +0.101** (expert-head IS the
  accuracy lever; resolution ≈ 0), ColQwen2>paq reversal reconfirmed (+0.097), paq_t only −0.035 below FULL context.
- **RESULT cross-family review:** codex = provisional NI pass, 0 BLOCKER (bars match frozen meta, hashes/mode/
  timestamps verified, apples-to-apples). **Sol = BLOCK: INFORMATIVE MISSINGNESS** — the ~4% OOM'd queries (6 big
  docs) have cached ColQwen2 acc 0.62 ≫ complete-case 0.51/0.32, so complete-case is optimistically biased toward
  paq_t; adversarial-LB95 imputation fails NI (both reviewers reproduce). Valid + serious.
- **RESOLUTION — recovered 31/35 missing** (`paq_t_readeval_recover.py`, 6 docs at adaptive tt=4000 = CONSERVATIVE
  for paq_t; head 21_11 = leak-free, docs were outside the CV folds). **COMBINED near-full-coverage verdict
  (463/463, 440/444; 4 mi_phone unpairable) = `PAQ_T_ACC_NONINFERIOR` and Sol was right:** recovery ERASED the
  pooled edge → long +0.006 (LB95 −0.018, parity), mmlo +0.028 (LB95 +0.001, razor beat), **POOLED +0.017 LB95
  −0.000**. Honest headline: **PAQ-T = accuracy PARITY / non-inferiority with ColQwen2-fresh, NOT a beat.**
- **VERDICT vs the MANDATE ("ship a method that BEATS a baseline"):** PAQ-T reaches PARITY, training-free, no
  separate retriever (reader-native attention), multi-query amortized — a real property but NOT a beat. Selector =
  CAPS's expert-head; head selection is benchmark-supervised (Sol scope caveat: bootstrap omits CV-selection
  uncertainty). → **FORK surfaced to human:** (B) CAPS-style LoRA scoring-adapter calibration on OFF-benchmark dev
  (CAPS ~+8 → a real beat AND fixes the benchmark-supervised caveat; ~1-2 GPU-days) vs (C) below-page E2/PAQ-KV
  (un-scooped, ceiling = full-context > ColQwen2, ~25-35%, 2-4 day spike). (A) ship-parity is out (human forbids a
  boundary/parity paper). Nothing pushed; spine NOT ingested. Artifacts: paq_t_readeval*.{py,json}, paq_kvcrop_diag*,
  paq_reversibility_crop_check.py, paq_t_gate.py(crop fix)+*.polluted backups.

### 2026-07-16 · ORCHESTRATOR · PATH B (LoRA calibration) chosen by human; DESIGN reviewed = REVISE/HOLD
Human picked B (LoRA calibration → convert PAQ-T parity to a beat) at the read-eval fork. Design note
`research/design_notes/paqt_lora_calibration_design_2026-07-16.md`. CPU de-risk (from caches) MOTIVATES B:
paq_t has higher recall+precision than ColQwen2 yet parity accuracy — because it's a CANCELLATION of complementary
selection wins/losses (stratified: paq_t wins selection 141q → +0.206 acc, loses 61q → −0.249, equal 670 → +0.008);
selection CONVERTS at ~±0.2/q, so calibration is well-motivated. Method = toggleable LoRA selection-adapter on the
frozen reader (on for scoring, off for reading = single model), off-benchmark triplets, packed-doc prefill-once
(amortized) = the wedge vs CAPS.
**Cross-family DESIGN review (codex + Sol, non-MAX) = REVISE/HOLD — do NOT build as specified** (archived
`research/reviews/paqt_2026-07-16/pathB_DESIGN_*`). Blockers: (1) MoLoRAG is NOT off-benchmark (sampled from our
benchmarks; CAPS imports it → CAPS's +10 not clean OOD) → use MP-DocVQA+DUDE, hash vs FULL benchmarks; (2) selector
still benchmark-supervised (layer/heads chosen on our gold) → select EVERYTHING externally + reserve a FRESH ~73long
+45mmlo held-out doc set; (3) razor headroom (all-61-losses→tie = +1.8pp; longdoc needs +1.8pp to reach LB95=0) →
must GROW wins not just fix losses; (4) 100% coverage + ONE deterministic res policy + adversarial imputation;
(5) packed-context training must match inference; (6) LoRA-off read = fresh forward + invariance test; (7) gates
G1 external-recall/G2 diagnostic/G3 fresh-set accuracy + causal-falsification regression; (8) NOVELTY is thin →
rests ONLY on packed-prefill-once + single-backbone + MEASURED multi-query deployment advantage vs a fair CAPS
baseline; (9) anti-gaming: one adapter on external dev, eval once, all seeds reported. Odds revised to ~15–25%,
multi-day build (NOT ~1 GPU-day). Design addendum §8 folds all fixes + a cheapest-first staged sequence
(frozen per-head mixture transfer test BEFORE Q/K LoRA). **→ HUMAN re-confirm scope: the reviews materially raised
B's cost + lowered odds + thinned novelty since the fork choice.** Nothing built; no GPU spent on B; unpushed.

### 2026-07-16 · ORCHESTRATOR · TWO-LANE B+C launched (human: run both, orchestrated) — designs + CPU pricing in
Human chose to pursue BOTH paths concurrently. Two design/scoping lanes ran in parallel (no GPU); combined
cross-family review (codex+Sol non-MAX) in flight.
- **C-lane (Fable) — `research/design_notes/paqc_e2_paqkv_design_2026-07-16.md`: BUILD-WORTHY, CPU gate PASSED.**
  E2/PAQ-KV = per-query REVERSIBLE token/KV-block selection over the retained full-context cache (V0 needs NO
  Quest approximation — uses the exact question-preview attention). NEW CPU pricing (paq_results.jsonl, 903q):
  **LB95(full−ColQwen2) = −0.001 longdocurl / +0.032 mmlongdoc → the CEILING STRADDLES the bar on longdocurl**
  (matching full ≠ enough there; must denoise above full — room oracle−full +0.032 LB95 in that cell). Pooled
  LB95(full−rf)+0.026. Cheapest-first GPU = an ≤3-doc IDENTITY test (gathered-cache decode ≡ vanilla full;
  M-RoPE/DeepStack go/no-go), then a 30-doc/cell screen (~1 GPU-day), ~4 GPU-days to confirmatory w/ STOP gates.
  Odds ~15-25% clean both-cell beat; ~35-40% pooled/mmlo-led. Risks: longdocurl straddle; raster-stripe render
  under-resolving CHA/TAB; M-RoPE positions (countered by the identity oracle). SparseVILA table-verify before submit.
- **B-lane (scout) — `research/design_notes/paqb_data_harness_spec_2026-07-16.md`: no hard blocker.** Fresh
  held-out set CONFIRMED **73 longdocurl + 45 mmlongdoc** docs outside the pin (clean eligible\pinned, images
  present) → thin `build_fresh_pin(exclude=)`. Off-benchmark dev = **MP-DocVQA val** (~5GB image-native, gold
  pages, disjoint, IPv4-fetchable); DUDE deferred (needs poppler); MoLoRAG EXCLUDED (benchmark-contaminated).
  Provenance = 64-bit pHash over all 40,442 benchmark pages (Hamming ≤6), no OCR. KEY: per-head MIXTURE needs a
  NEW raw per-(layer,head,page) attention dump (cached scores are recall-only) — reuse frozen gate hook + crop.
  Buildable-now CPU: fresh-pin builder, pHash index, provenance filter, mixture+gate + selftests. Flags:
  benchmark-picked heads DIAGNOSTIC-only (external selection or it leaks); mixture must GROW wins; ColQwen2
  fresh-set recall NOT cached (needs a pass on the 73/45).
- **Sequencing (cheapest-kill-first, GPU serialized to orchestrator):** C's ≤3-doc identity spike (hours) is the
  cheapest decisive GPU step → before B's feature dump. Both ~15-25% for the mandate beat. Shared failure mode to
  watch: the reader's recall→accuracy CONVERSION may be the real wall (page-selection already converts ±0.2/q yet
  nets to parity) → neither below-page nor calibration may beat rf. Human gates the multi-GPU-day builds. Nothing
  built/no GPU spent on B/C yet.

### 2026-07-16 · ORCHESTRATOR · B+C combined design review (codex+Sol non-MAX) = HOLD BOTH (no kill); fixes folded
Archived `research/reviews/paqt_2026-07-16/BC_DESIGN_{codex,sol}.txt`. Both lanes fixable, ~15-25% each for the
mandate beat. Convergent:
- **[PROGRAM-LEVEL, dominant] The 80-doc pin has been tuned on across the program → make it DEVELOPMENT-ONLY for
  BOTH lanes; SEAL the fresh 73/45 doc set for ONE joint one-touch final eval** (ColQwen2 run there once; both-cell
  adversarially-imputed doc-cluster LB95>0 = the ONLY mandate claim). B must NOT consume it as its transfer gate.
- **Better DECISION bet = C** (cheap falsification); **better MANDATE bet = B** (starts at parity, native-res read).
- **Shared wall (real):** paq_t already has higher recall+precision than ColQwen2 yet parity → both lanes may be
  polishing selection while the reader's recall→ACCURACY CONVERSION is the true wall; C adds a coarse-stripe loss.
- **C fixes:** S1 must use ORIGINAL M-RoPE positions incl. rope_delta (NOT scalar n_ctx; the page-scoring crop
  doesn't transfer to gathered-cache decode) + a sparse-gather≡full-mask stepwise-logit test = HARD go/no-go (kill C
  if it fails); relabel "matched-token"→nominal-5% OR impose a common absolute budget; 903/907 coverage → impute
  in-cluster; raster-stripe → grid-aware 2-D tiles on dev, freeze one shape; longdoc mandate-guard on the screen.
- **B fixes:** external doc-disjoint train/dev + sealed test (no transfer-gate-on-test); specify the FINAL
  mandate-harness (bootstrap-internal missingness + adversarial imputation + one res policy); pHash alone
  insufficient → add OCR/text-MinHash provenance; fresh mmlo = 244 q/45 docs (BELOW the 250-q floor → needs a
  >3-4pt effect or more docs); specify packed Q/K-LoRA + LoRA-off invariance test; freeze ONE seed (no CV-select).
- **GPU order (cheapest-first, human-gated):** C's corrected ≤3-doc IDENTITY spike first (hours; the go/no-go);
  B's CPU data/provenance/fresh-pin/mixture build CONCURRENT (no GPU); no B feature dump until its fixes frozen.
Commits →8aeca23 (+ this). Nothing built/no GPU on B/C. **→ human: authorize the cheapest-first plan (C identity
spike + B CPU prep) under the sealed-test discipline, or adjust.**

### 2026-07-16 · AUTONOMOUS (human asleep; decisions routed to Fable/Sol) · C spike PASS; B prep done; Sol: ADJUST C-screen
- **B CPU prep DONE** (`8a1c8fc`, `scripts/paqb_prep.py`): SEALED fresh pin 73long(433q)/45mmlo(244q, <250 floor) 0-overlap;
  provenance pHash+source-id (MP-DocVQA empirically disjoint); per-head-mixture harness+selftest; MP-DocVQA val fetched
  (5187q). GPU-gated remainder = raw-feature dump→mixture→transfer gate.
- **C identity spike DONE** (`a54d7ea`, `scripts/paqc_spike.py`, Fable/GPU): TEST A = MECHANISM PASS (restricted-attn
  MASK decode, NO gather → M-RoPE blocker sidestepped; keep=100% ≡ full-ctx 6/6 argmax, full_spike==cached_full; the 1
  token diff = generate greedy kernel near-tie). TEST B (n=16): paqkv@5%≈full both cells, never <full, beats rf mmlo
  +0.25, straddles rf longdoc −0.012 (as priced). SURPRISE: reader renders ~1976 tok/pg (not ~845) → KV 16.8 GiB@122k,
  screen max ~25.5 GiB (design's 9.2 was ~2× low) → relabel "nominal-5%".
- **DECISION (Sol, independent, cursor gpt-5.6-sol-xhigh non-MAX) = ADJUST** (`research/reviews/paqt_2026-07-16/
  C_screen_decision_sol.txt`): authorize the ~1-GPU-day 30-doc DEV screen ONLY after 5 fixes — (1) CLOSE the identity
  audit gap (all-true mask vs unmasked cached decode step-by-step + divergent-token top-2 margin; any MASK-specific
  argmax change → KILL C); (2) repair paqkv_stale (commit q0, eval LATER q, exclude q0) + wrongq (deterministic diff
  same-doc q, disjoint gold, decode TRUE q w/ wrong-q blocks, gate on cached-full-answerable not saturated); (3) add
  ONE 2-D 8×8 grid-aware tile vs the 64-tok stripe @5%; (4) "nominal-5%" label + corrected memory table + smoke
  largest DEV docs + report realized tokens/peak mem; (5) DON'T weaken gates or touch SEALED data (cached screen
  full−rf LB95≈−0.011 → matching full won't clear pooled G-B; G-B-long needs slight longdoc denoising; any
  G-A/G-B/G-B-long or mechanism-control fail → STOP C, no sealed eval). NOT KILL: longdoc denoise weak-but-signed;
  PAQ-T strata (±0.206/−0.249) show parity=cancellation not a universal conversion wall → worth the gated 1-day run.
- **EXEC:** resuming the C engineer (Fable) to fold the 5 fixes — fix#1 FIRST as a KILL-gate — freeze gates, smoke
  largest docs, run the 30-doc DEV screen; orchestrator decides on the RESULT + routes the sealed-final fork. B GPU
  (feature dump) serializes AFTER the C screen. GPU idle at handoff of this note.

### 2026-07-16 · ORCHESTRATOR · C DEV screen crashed PARTIAL; longdocurl PASSES the mandate gate; completing mmlongdoc
- **Screen launched** (`d30f877`) with ALL 5 Sol fixes folded; fix#1 identity-audit = PASS (KILL-gate cleared, 0
  mask-specific argmax changes). It then **crashed overnight at 01:42** partway through the mmlongdoc cell.
- **Coverage:** longdocurl **30/30 docs (164 q) COMPLETE**; mmlongdoc **3/30 docs (23 q)** then died entering
  `PI_2017.10.04_Automation_FINAL`. No kernel OOM trace visible (dmesg unreadable). NOTE longdocurl handled a
  134,900-vis-token doc fine, so it is NOT a simple size ceiling → needs diagnosis (frag over long run / an
  eager-preview spike / a bad doc). GPU idle+free at 10:04.
- **Partial verdict (`--score-screen`, CPU, cached) = STOP — but the STOP is an ARTIFACT of the crash:**
  - COMPLETE longdocurl cell PASSES every gate incl. the HARD **G_B_long_mandate_guard**: paqkv@5% denoises
    ABOVE full (+0.0031) AND beats rf by **+0.0215** (clears the +0.02 bar). G_A PASS, G_D-long monotone PASS.
  - **G_C mechanism PASS (strong):** paqkv−random +0.396 (LB95 +0.22); paqkv−wrongq +0.678 (LB95 +0.616 →
    wrongq collapses = genuinely query-dependent); paqkv (0.465) ≥ page_attend (0.424) = below-page > page.
  - STOP is driven ONLY by G_B_pooled (LB95 −0.014) + G_D-mmlongdoc monotonicity — BOTH computed on just 3
    mmlongdoc docs → NOT decision-grade. Pooled verdict is INVALID until mmlongdoc is complete.
- **EXEC:** Fable (C builder, GPU) to diagnose the crash, apply a targeted memory/robustness fix, and RESUME only
  the 27 missing mmlongdoc docs (append; do NOT redo longdocurl/the 3 done; no silent truncation), then re-score
  for a VALID pooled verdict. Sealed fresh 73/45 set UNTOUCHED. B GPU (feature dump) still serializes AFTER C.
  On a valid pooled PASS → route the sealed-final fork to Sol; on a valid pooled FAIL → STOP C, free GPU for B.

### 2026-07-16 · ORCHESTRATOR · POWER-OUTAGE RECOVERY (fenhabbanis rebooted 15:18) — C screen COMPLETE + PASSES mandate gates
- **Outage:** fenhabbanis lost power mid-orchestration; rebooted 15:18, GPU healthy (96GB free). All detached procs dead;
  GPU lock (409936) STALE -> cleared. No corruption: paqc_screen_results.jsonl = 321 rows, 0 corrupt, both cells 30/30.
- **RECOVERED STATE:** the C 30-doc DEV screen RAN TO COMPLETION before the outage, and Fable had already RE-SCORED the
  complete data (verdict n_q=321) — but had NOT committed or reported (power died first). No re-run needed.
- **Fable's crash fix (uncommitted, now recovered):** root cause = an UNCAUGHT OOM in the Phase-1 eager preview pass on a
  large mmlongdoc doc (prefill OOM was guarded; preview was not). Fix in scripts/paqc_spike.py: empty_cache() defrag
  between docs + guard the preview pass like prefill + `_write_skip_rows()` (OOM-skip = RECORDED + adversarially imputed
  paqkv=0, no silent loss). Result: 0 skip rows — all 60 docs fully scored.
- **COMPLETE VERDICT = G_A_B_BLONG_PASS_but_G_D_fail (NOT a STOP):**
  - G_A PASS; **G_B_pooled PASS (paqkv@5%-rf delta +0.0647, LB95 +0.0194 > 0, n=60 docs/321 q)**; G_B_long PASS
    (+0.0031 vs full, +0.0215 vs rf); **G_C mechanism PASS** (paqkv-random +0.376 LB95+0.312; paqkv-wrongq +0.652
    LB95+0.582 = query-dependent; paqkv 0.460 > page_attend 0.414 = below-page beats page).
  - Per-cell: longdocurl paqkv@5%=0.5172 (full 0.5141, rf 0.4957); mmlongdoc paqkv@5%=0.4023 (full 0.3442, rf 0.2944,
    ORACLE 0.388 — paqkv EDGES oracle). BOTH cells beat rf (+0.0215 / +0.108) AND denoise above full (+0.0031 / +0.058).
  - **G_D FAIL** (mmlongdoc non-monotone: @2.5=0.3974, @5=0.4023, @10=0.3984 — more budget adds noise). CAVEAT, not a
    STOP gate. longdocurl monotone PASS.
- **READ:** C (PAQ-KV below-page reversible KV selection, restricted-attention MASK, no gather, sidesteps M-RoPE;
  distinct from CAPS/page-level) BEATS ColQwen2(rf) on the complete DEV screen, both cells, pooled LB95>0 → has EARNED
  the one-touch sealed-final. G_D caveat to investigate/report.
- **NEXT (fork, core decision → consult Fable per human directive):** spend the one-touch sealed-final (fresh 73/45) on C?
  + how to handle G_D. Sealed protocol MUST get Sol sign-off before touching the sealed pin. B stays the parallel bet.
- Committed the recovered fix + complete results + verdict this entry.

### 2026-07-16 · ORCHESTRATOR · B=DEAD (transfer-gate FAIL); C per-cell VERIFIED — longdocurl DEV top-up REQ before one-touch
- **B (PAQ-T-LoRA) = STOP** (Fable, committed b0b6529): frozen §8(b) futility gate FAILS — off-benchmark 1152-head linear
  MIXTURE is significantly WORSE than the off-benchmark-selected SINGLE head on our DEV, both cells (long LB95 −0.0411;
  mmlo −0.0445; pooled −0.0371). In-dev +0.006 INVERTS to −0.023 on transfer = overfit. Per the frozen gate, the Q/K
  LoRA is NOT justified → do NOT build B. BYPRODUCT (paper asset): the doc-CV single-head independently rediscovered
  L21.H18 (a benchmark-picked expert head) from purely OFF-benchmark data → the expert head TRANSFERS; recombining is
  futile. (Infra note: dump_raw_features naive eager single-pass OOMs on ~30k-tok prefills; Fable used a validated
  sdpa-prefill/eager-query TWO-PASS, 0 OOM — the stub needs that fix before any future B.)
- **C per-cell DEV LB95(paqkv@5%−rf) — VERIFIED by orchestrator from cached screen data (the screen reported POOLED only):**
  longdocurl delta +0.0215 **LB95 −0.0466** (straddles 0, UB +0.097) = NOT significant; mmlongdoc delta +0.1079 **LB95
  +0.0455** = clears; pooled +0.0647 LB95 +0.0194. → **C's pooled beat is carried ENTIRELY by mmlongdoc; longdocurl is a
  coin-flip at 30-doc DEV power.** The mandate needs BOTH cells >0.
- **DECISION (orchestrator, on Fable's independent rec + verified numbers): do NOT spend the ONE-TOUCH sealed-final yet.**
  Fable's projection: 30→73 docs shrinks CI only ~0.64× → projected longdocurl sealed LB95 ≈ −0.02 → burning risk.
  FIRST run a longdocurl DEV TOP-UP (C paqkv@5%, frozen config, on ALL 80 confirm-pin longdocurl docs = the 30 screened +
  ~50 more already available; reuse CACHED ColQwen2/full; sealed fresh pin UNTOUCHED; budget frozen@5% so NO leak).
- **PRE-FROZEN GO/NO-GO BAR (set before the GPU run):** longdocurl 80-doc DEV per-cell doc-cluster LB95(paqkv@5%−rf) > 0
  → GO to the one-touch sealed-final (Sol sign-off first). ≤ 0 → HOLD; C is mmlongdoc-only → reconsider longdocurl (NOT a
  mandate pass on its own; human refuses a boundary paper). G_D handling: FREEZE budget@5% (pre-reg primary), report as
  caveat, do NOT re-tune (would leak).
- **EXEC:** re-engage Fable to run the top-up + freeze the C config-hash + draft the sealed protocol for Sol. GPU free,
  lock released, sealed pin chmod-guarded. Then: GO→Sol→one-touch; NO_GO→reconsider longdocurl.

### 2026-07-16 · ORCHESTRATOR · longdocurl DEV top-up = HOLD (GO=false) — mandate NOT met by either lane as-is; fork to human
- **Top-up RESULT (Fable, committed aac8c37, no push; sealed pin + frozen screen UNTOUCHED):** longdocurl FULL 80 confirm-pin
  docs / 463 q, 0 skip / 0 OOM (two-pass, ctx≤132k, 70GiB peak). **paqkv@5% 0.5315 vs rf 0.5124; delta +0.0191; per-cell
  doc-cluster LB95 = −0.0192** (UB +0.0592). Against the pre-frozen bar (LB95>0 → GO) → **CALL = HOLD**.
- **Interpretation:** the longdocurl effect is a STABLE small positive (+0.0191 @80 docs ≈ +0.0215 @30 docs) — real-ish but
  too small to clear LB95>0; CI narrowed −0.047→−0.019 but still spans 0. The sealed 73-doc set has LESS power → sealed
  longdocurl would very likely HOLD/fail. Verified by orchestrator earlier: no budget/geometry variant clears longdocurl
  (@2.5/@5/@10 stripe + 8×8 tile all LB95<0); even pooling all available longdocurl (~150 docs) a +0.02 effect projects
  LB95≈−0.01 → NOT a power problem, the EFFECT is too small. Tuning/more-data cannot rescue it.
- **PROGRAM STATE:** BOTH method lanes walled on the BINDING cell (longdocurl). B (LoRA/mixture)=STOP. C (PAQ-KV)=HOLD,
  mmlongdoc-only (mmlongdoc DEV LB95 +0.0455 = a REAL beat there; +0.108 pt). **The both-cell mandate is NOT met as-is.**
  One-touch NOT spent (correct). Sealed-final config FROZEN-PENDING-GO: `research/paqc_sealed_final_frozen_meta.json`
  (config_hash 2fae5507…), protocol note `research/design_notes/paqc_sealed_final_protocol_2026-07-16.md` ready for Sol.
- **FORK (human-level; Fable + orchestrator converge, Fable: "your/the human's call"):**
  (1) NOVEL EXTENSION — strengthen C's longdocurl SELECTION specifically (L21.H18 transferable expert-head scorer and/or
      coarse→fine below-page geometry) to capture more of the +0.086 oracle−rf headroom; re-run the 80-doc DEV bar before
      any sealed-final. The ONLY clean path to a both-cell beat. [orchestrator RECOMMENDS]
  (2) REFRAME to a method paper PRIMARY on mmlongdoc (below-page reversible selection beats ColQwen2 +0.108 on dispersed
      multi-fact QA; longdocurl an honest limitation) — a REAL method beat on one cell; human must judge vs the
      "must-beat-both / no boundary paper" mandate.
  (3) More fresh longdocurl docs for power — orchestrator+Fable ADVISE AGAINST (marginal, reviewer-discounted; power isn't
      the binding constraint, effect size is).
- **NEXT:** surface the fork to the human (they are engaged/checking in); do NOT spend the one-touch or launch a big
  extension build without their steer. GPU idle, lock free, all committed (aac8c37), restart clean.

### 2026-07-16 · ORCHESTRATOR · Sol design review of the longdocurl scorer extension = ADJUST → GO(V1) after 4 fixes
- Sol (cursor gpt-5.6-sol-xhigh, non-MAX, off Claude-meter) reviewed the frozen bar + build (38efd49). Verdict ADJUST,
  explicitly "do NOT kill; GO for V1 after narrow fixes". Archived scratchpad sol_scorer_verdict.txt.
- **Must-fixes folded BEFORE GPU:** (1) CLI BUG — `--scorer` is dead-wired (run_screen/run_topup ignore it → planned run
  would silently use V0); thread scorer through, record it in every row+meta, variant-specific out-paths, assert complete
  query keys. (2) IMPUTATION BIAS — never impute a missing cached rf(ColQwen2) baseline to 0 (flatters the method);
  require complete rf or ABORT; only the METHOD (paqkv) may impute to 0. (3) SHARPER BAR — V1 sole GO-eligible primary, V2
  diagnostic-only; GO requires BOTH-cell LB95(V1−rf)>0 AND longdocurl paired LB95(V1−V0)>0 (the extension itself helps)
  AND non-razor: longdocurl LB95(V1−rf) must survive a 73-doc power-matched bootstrap subsample (>0 at n=73, since the
  sealed set is smaller). (4) HONESTY — "off-benchmark selected" NOT "CV-consensus/anti-leak clean" (H690 = full
  external-dev optimum; fold winners were [746,708,690,655]).
- **Post-GO note (not now):** a V1 GO requires a ColQwen2 fresh-vs-cached parity audit + REFREEZE of the sealed protocol/
  hash (currently pinned to the V0 harness 2fae…/534ab…) before touching fresh data.
- **EXEC:** Fable folds fixes (1)-(4) + re-freezes the bar meta (new config_hash) → runs the DEV bar V0/V1/V2 both cells
  (longdocurl 80 confirm docs, mmlongdoc 30 frozen-screen docs; pair V1 vs existing V0 rows) → reports ALL variants +
  per-cell LB95(V−rf) + longdocurl LB95(V1−V0) + GO/NO-GO against the sharpened bar. Sealed pin UNTOUCHED. ~2 GPU-hr.

### 2026-07-16 · ORCHESTRATOR · OVERNIGHT AUTOMATION PLAN (human asleep; research decisions → Fable; Sol=off-meter review)
Trigger loop: the tracked monitor bpuspjxsl (+ agent-completion notifications) re-invokes the orchestrator on the
DEV-bar verdict or a crash. Orchestrator owns GPU-lock serialization + git + bus + monitors. Route research decisions
to Fable (Claude, model=fable); route reviews to Sol (cursor gpt-5.6-sol-xhigh, NON-MAX, off Claude-meter). Economize
Claude subagents. Sealed pin paqb_fresh_pin.json touched ONLY under the double-gate in A1. Paper FRAMING/scope decisions
stay for the HUMAN — not Fable, not autonomous.

BRANCH A — DEV-bar wrote research/paqc_scorer_verdict.json:
  Read it; evaluate V1 vs the sharpened bar = [both-cell LB95(V1−rf)>0] AND [longdocurl LB95(V1−V0)>0] AND [73-doc
  power-matched longdocurl LB95(V1−rf)>0, non-razor]. First ensure results+verdict are COMMITTED (preserve).
  A1 — V1 GO (all three clear, NOT razor): pose to FABLE "authorize spending the ONE-TOUCH sealed-final on V1?" AND
       require, before any sealed touch, ALL of: (i) Fable authorization, (ii) Sol sign-off on the V1-refrozen sealed
       protocol, (iii) ColQwen2 fresh-vs-cached PARITY-AUDIT passes (run fresh ColQwen2 on a few confirm docs w/ cached
       rf; if fresh≠cached → ABORT+HOLD), (iv) refreeze sealed config/hash for V1. If all pass → run one-touch sealed-
       final (fresh ColQwen2 + V1 on 73/45) → Sol result review → report. If ANY gate is marginal/hesitant → HOLD for
       human with a ready-state brief. (This is the mandate-deciding step; double-gated autonomy is authorized by the
       human's delegation, but a razor/hesitant GO HOLDS.)
  A2 — V1 partial (beats rf but not V0, or razor / fails 73-doc, or clears longdocurl but breaks mmlongdoc): do NOT
       spend the one-touch. Pose to Fable: one more cheap DEV probe (coarse→fine) worth it, or HOLD? Scope stays human.
  A3 — V1 NO_GO (longdocurl still straddles): the expert-head lever is exhausted. Per the retro blind-spot, recommend
       Fable authorize ONE cheap decision-relevant probe — the READER-BOUND diagnostic: does the reader clear ~0.58 on
       longdocurl GIVEN gold pages? (if not, longdocurl is reader-conversion-bound → no selector wins it). Then HOLD the
       scope/framing decision for the human. Do NOT reframe the paper autonomously.
BRANCH B — DEV-bar process died without a verdict (crash/OOM): diagnose (likely a large-longdocurl OOM; two-pass held
  for the top-up so less likely); re-engage Fable to fix + RESUME under the frozen bar; re-arm a tracked monitor.
GLOBAL: freeze bars before GPU; cross-family-review any positive before belief; commit+bus+memory continuously; keep
the sealed set chmod-guarded; give Fable the retro blind-spot (reader-bound longdocurl) when it decides A3.
Retro: retro/RETRO_2026-07-16.md. Fork tree: scratchpad/fork_decision_tree.md.

### 2026-07-16 · ORCHESTRATOR · DEV-bar CRASH #2 (mmlongdoc) — V1 longdocurl 80/80 DONE; segmented-resume fix → Fable
- Monitor bpuspjxsl fired: PID 8623 EXITED WITHOUT VERDICT. V1 progress at death: **longdocurl 80/80 COMPLETE + clean
  (0 corrupt)**, mmlongdoc 4 complete + 1 partial (died mid q1-2023-bilibili, right after PI_2017 = the SAME large-
  mmlongdoc region as the original screen crash). No V2, no verdict. GPU freed (165MiB), lock released cleanly (finally
  ran → Python-level exit, not a bare SIGKILL).
- DIAGNOSIS: the prefill+preview OOM guard + recorded-skip does NOT prevent this — likely GPU-memory FRAGMENTATION
  accumulated over the long single-process run (80 longdocurl THEN mmlongdoc); the earlier screen fix only worked
  because the RESUMED screen ran mmlongdoc in a FRESH short process. dmesg unreadable (can't confirm kernel OOM).
- FIX (engineering → Fable): run remaining DEV-bar work in SEPARATE FRESH PROCESSES per (variant,cell) segment,
  resume-skipping only COMPLETE docs and RE-DOING partial docs (drop incomplete q1-2023-bilibili rows, redo fully);
  add gc/empty_cache between docs + guard the DECODE phase like prefill/preview. PRIORITY: (1) complete V1-mmlongdoc
  (25 remaining) fresh process → V1 both cells; (2) score_scorer_bar → write paqc_scorer_verdict.json (the decisive V1
  GO/NO-GO vs the sharpened bar); (3) V2 diagnostic-only, lower priority. Commit per segment. Scoring UNCHANGED
  (config_hash 8900dffe); sealed pin UNTOUCHED. Orchestrator re-arms a verdict-file/crash monitor.

### 2026-07-17 00:20 · ORCHESTRATOR · V1 expert-head scorer = NO-GO (extension FAILED; Branch A3)
- Resumed via segmented fresh-process fix → V1 both cells COMPLETE (longdocurl 80/463q, mmlongdoc 30/157q; aligned to V0).
- VERDICT (research/paqc_scorer_verdict.json): **GO=false, CALL=NO-GO**, all 3 conditions fail:
  * longdocurl LB95(V1−rf) = −0.0122 (delta +0.024; V0 was −0.019) — marginally higher point, still straddles 0.
  * longdocurl LB95(V1−V0) = **−0.0112** (delta +0.0050) — the sharp expert head does NOT beat the diffuse V0 scorer.
  * 73-doc power-matched longdocurl LB95(V1−rf) = −0.0138.
  * mmlongdoc: V1 0.3811 vs V0 0.4023 — **V1 HURT the cell we win** (LB95 +0.0455→+0.0259).
- READ: the expert-head-scorer lever is EXHAUSTED. Both principled cheap scorers (V0 diffuse, V1 sharp L21.H18) fail to
  clear longdocurl, and V1 regresses mmlongdoc → V0 remains the best config (mmlongdoc-only). Confirms the retro blind-
  spot: longdocurl is a low-selection-leverage / high-variance regime — but NB oracle−rf=+0.071 there, so PERFECT
  selection WOULD beat rf; our selectors just don't reach it (0.53 vs oracle 0.583) and per-doc variance is high.
- BRANCH A3 (per overnight plan): pose to FABLE — one more cheap probe (coarse→fine two-stage selection, aimed at the
  real oracle−selection gap) OR stop overnight work and HOLD the framing/scope decision for the HUMAN. Framing (mmlongdoc-
  primary method vs new benchmark vs attack reader ceiling) stays the human's call. Do NOT touch sealed pin.

### 2026-07-17 · ORCHESTRATOR · OVERNIGHT STAND-DOWN — extension NO-GO; all method lanes fail both-cell; HELD for human
- V1 expert-head scorer = clean NEGATIVE (verdict b7df7f0/839bc85). Fresh-process-per-segment fix WORKED (paqc_seg.py;
  V1-mmlongdoc 30/30, 0 OOM incl. the crash doc; config_hash 8900dffe intact, paqc_spike.py byte-identical).
- PROGRAM STATE: all three BUILT method-variants fail the both-cell mandate on the SAME wall (longdocurl):
  B (LoRA/mixture)=STOP; C-V0 (diffuse scorer)=HOLD (long LB95 −0.019); C-V1 (sharp L21.H18)=NO-GO (long LB95 −0.012,
  LB95(V1−V0) −0.011 n.s., and HURTS mmlongdoc 0.402→0.381). The longdocurl beat is a real-but-sub-significant ~+0.02
  that NO selection variant converts; high per-doc variance. (NB oracle−rf=+0.071 on longdocurl → perfect selection
  WOULD win, but our selectors reach only 0.53 vs oracle 0.583.)
- DECISION (orchestrator): STAND DOWN overnight experimentation. The authorized extension (novel scorer) is exhausted
  with a clean negative. Remaining options are the HUMAN's framing/scope call (reserved) or a NEW unauthorized axis —
  not launched autonomously (org spend constrained; avoid the defer-the-decision trap). V2 diagnostic + read-resolution
  probe DEFERRED as human-steer items. No runaway; GPU idle; lock free; all committed (unpushed); sealed pin UNTOUCHED.
- MORNING FORK for the human: (1) ACCEPT the honest scoped result (training-free below-page reversible selector BEATS
  ColQwen2 on mmlongdoc +0.108/LB95 clears, MATCHES on longdocurl) — human judges vs the must-beat-both mandate; (2) a
  NON-selection longdocurl lever (read-RESOLUTION on selected content) — de-risk FIRST with a cheap diagnostic (does
  higher-res reading of GOLD longdocurl pages exceed the 0.583 oracle?) before any build; (3) revisit the target
  benchmark/cell, or attack the reader-conversion ceiling (larger project). Orchestrator rec: (1) is the in-hand result
  (framing = human's call); if pushing for both-cell, run (2)'s cheap diagnostic before a bigger spend; avoid (3)'s
  power-chasing. Retro: retro/RETRO_2026-07-16.md. Overnight loop stood down cleanly.

### 2026-07-17 · ORCHESTRATOR · HANDOFF to a NEW orchestration agent (session change)
- Handoff prompt written: `research/HANDOFF_PROMPT_2026-07-17_PAQ.md` (self-contained; operating model, mandate,
  current state, the mmlongdoc-audit CAVEAT, 4 work streams, context map, infra cheat-sheet).
- 4 streams for the new orch to dispatch: (A) formal AAAI scoped paper @ BASED-PAQ-paper [gate on the mmlongdoc
  audit]; (B) update paq_living.tex — deeper methods + visuals + visual reversibility/isolation-protocol section;
  (C) read-resolution longdocurl lever — cheap gold-page hi-res-vs-0.583-oracle diagnostic FIRST; (D) Fable
  ideation — architecture/algorithmic extensions to beat ColQwen2 on longdocurl. Fable=heavy; Sol/codex=review.
- Sealed pin UNTOUCHED. This session ending; new Opus-4.8 orchestrator takes over from the handoff file.

### 2026-07-17 · ORCHESTRATOR (new session) · mmlongdoc BEAT adversarial audit = SURVIVES (existing data, free, no GPU)
- New orchestrator onboarded from HANDOFF_PROMPT_2026-07-17_PAQ.md. Ran the §2/retro-§4 priority FIRST: adversarially
  audit the mmlongdoc beat (the entire scoped-paper basis) that had NONE of the scrutiny longdocurl got.
- METHOD: re-analysis of the EXISTING 30-doc DEV screen (paqc_screen_results.jsonl) with the FROZEN cluster_lb95
  (paq.py a32291ff), applied PER CELL. Script scripts/paqc_mmlongdoc_audit.py; verdict paqc_mmlongdoc_audit_verdict.json.
- RESULT — mmlongdoc (30 docs/157q) PASSES every mechanistic check:
  * BEAT paqkv−rf(ColQwen2): +0.108, LB95 **+0.0455** (CLEARS, conservative doc-cluster instrument).
  * query-DEPENDENT: paqkv−random +0.329, LB95 +0.238 (CLEARS).
  * query-SPECIFIC: paqkv−wrongq(disjoint-gold) +0.698, LB95 +0.603 (CLEARS, n=66) — rules out leakage/query-invariance.
  * reversibility paqkv−stale +0.379, LB95 +0.273 (CLEARS); below-page−page +0.054, LB95 +0.011 (CLEARS).
- CORRECTION (kills the "anomaly" worry): paqkv does NOT beat the gold-page oracle — +0.014, LB95 straddles 0 (14 win/
  126 tie/17 lose). It MATCHES the oracle at 5% budget. Oracle is defined IDENTICALLY to longdocurl (paq.py:754,
  read gold pages) and was pre-registered as not-a-strict-ceiling (paq.py:36). Paper must say "matches at 5% budget".
- SOLE unresolved risk = SAMPLE SIZE (30 docs/157q; re-analysis not replication). NB: paq_confirm_pin.json has 80
  mmlongdoc DEV docs/444q — **50 docs/287q are UNSCORED** and available for a cheap DEV top-up (fresh-process segments)
  to settle power WITHOUT touching the sealed 73/45 set.
- NEXT (held for human — present/engaged; framing + Claude-budget are the human's call): (i) authorize the cheap
  mmlongdoc DEV top-up 30→80 docs [orchestrator owns GPU; low-regret]; (ii) dispatch Streams A/B/D (Fable = org spend)
  under the corrected framing (beats ColQwen2 on mmlongdoc, MATCHES gold-page oracle at 5% budget, MATCHES ColQwen2 on
  longdocurl). Sealed pin UNTOUCHED. GPU idle, lock free.

### 2026-07-17 · ORCHESTRATOR · Stream D (Fable) ideation = longdocurl wall CHARACTERIZED; only ColQwen2-hybrid clears
- Design note research/design_notes/paqc_longdocurl_extensions_2026-07-17.md; analysis scripts/paqc_longdocurl_extensions_analysis.py.
- NEW CPU evidence (orchestrator INDEPENDENTLY VERIFIED the two crux numbers on the 80-doc topup rows):
  * **Real significance bar = +0.039**, not +0.02: bootstrap SE at 80 docs ≈ 0.0200 → need delta ≥ +0.0392 (≥+0.040 at sealed 73). Clearing by docs alone needs ~320 docs (4×) for a discounted +0.02.
  * **Failure taxonomy (463 q):** only **10.4%** selection-capturable (oracle=1,paqkv=0); **39.1% dead to any selector** (fail at native-res gold pages = reader-conversion wall); large-doc half is a low-leverage dead zone.
  * **Every PURE-selection ceiling is BELOW the bar:** V0∨V1 ensemble +0.021, budget-gate +0.023, tile∨stripe geometry +0.024 → 3 seed ideas KILLED with zero GPU.
  * **ONLY ceiling that clears: paqkv∪ColQwen2 router — VERIFIED LB95(union−rf) +0.0610** (≈ the oracle ceiling +0.0605; they err on different q: paqkv-only-right 13.6%, rf-only-right 11.4%). A router needs ~2/3 capture to hit +0.04.
  * **Resolution lever (handoff Stream C) predicted DEAD** (CPU image audit: 79/80 DEV docs native-res already ≥ prefill cap; JPG corpus, no higher-DPI source) → recommend DOWNGRADE Stream C to a 3-doc sanity check, do NOT spend the full GPU diagnostic.
- IMPLICATION: no pure-selection method beats ColQwen2 on longdocurl. The only selection-side clearing lever = a ColQwen2-hybrid ROUTER (C-ROUTE) — the "method vs WRAPPER" mandate risk the handoff flagged = a HUMAN framing call. Reinforces the mmlongdoc-scoped-result fork as the solid path.
- Recommended first probe (if pursuing longdocurl): P0 miss-anatomy (~2-3 GPU-hr, 27 docs) adjudicates recall-vs-conversion + gates C-ROUTE/STRUCT/ITER. Honest p(clears bar): best single lane borderline; only router+STRUCT/ITER stack reaches ~40-50%.
- NEXT: off-meter Sol review of D (pressure-test the bar, the union-router claim, the Stream-C kill, and the C-ROUTE mandate framing); await mmlongdoc top-up verdict; bring the sharpened forks to the human. GPU busy (top-up); sealed pin UNTOUCHED.

### 2026-07-17 · ORCHESTRATOR · Sol (off-meter) review of Stream D = REVISE/BLOCK; caught a real stat error (orch VERIFIED)
- Sol (gpt-5.6-sol-xhigh, non-MAX, off Claude-meter). Archived research/reviews/paqc_streamD_2026-07-17/.
- **Sol CAUGHT a genuine error in Fable's note; orchestrator INDEPENDENTLY VERIFIED on the 80-doc rows:** Fable ranked the
  pure-selection CEILINGS as gain-over-paqkv (+0.021/+0.023/+0.024) and called them "below the +0.04 bar → dead". But the
  bar is total delta-vs-RF. Running the frozen cluster_lb95 directly: **V0∨V1 scorer-union delta vs rf +0.0403, LB95
  +0.0034 → it CLEARS** (knife-edge). So "all pure-selection dead" is FALSE as stated. Also Fable mixed samples (oracle
  mean is 0.6092 at 80 docs, not the 30-doc 0.583).
- **Corrected framing (substantive conclusion SURVIVES, sharpened):** the ONLY *comfortably*-clearing ceiling is the
  paqkv∪ColQwen2 wrapper (+0.061). The only PAQ-NATIVE ceiling that clears is V0∨V1 at a knife-edge +0.040 (LB95 +0.003)
  that needs an UNDEPLOYABLE per-query oracle chooser + 2× decode compute → no *deployable* pure-selection rule expected to
  clear. V0 mean 0.5315, V1 0.5364, union 0.5527, rf 0.5124 (n=463/80 docs).
- **Sol point 3 (the crux) — CONFIRMS the wrapper risk:** an agreement-gated paqkv∥ColQwen2 router is an ENSEMBLE result
  ("PAQ+ColQwen2 beats ColQwen2" ≠ "PAQ beats ColQwen2"); Sol as a reviewer would REJECT it as the headline mandate win
  absent explicit human acceptance of a wrapper, and it needs cost-matched ColQwen2 self-consistency controls + logprob
  calibration. → the ColQwen2-router is NOT a clean mandate win. HUMAN framing call.
- **Sol point 4:** KILL Stream C (read-resolution); retain at most a pre-frozen 3-doc/30-min falsification sanity check (no
  higher-DPI source → no new visual info). Agrees with Fable + the orch's earlier read.
- **Sol point 5:** scientifically ACCEPT the scoped mmlongdoc result. P0 miss-anatomy worth ONE bounded run IF pursuing
  longdocurl, but MUST add representative no-miss CONTROL docs (miss-only can kill ideas, can't estimate population gain),
  freeze arms, require projected gain ≥+0.02; if no large broad signal → STOP, do not launder through C-ROUTE.
- NET: reinforces the mmlongdoc-scoped paper as the solid path; a legitimate mandate-satisfying longdocurl beat looks
  unlikely (comfortable clear = wrapper; PAQ-native clear = knife-edge/undeployable). Decision = HUMAN's (scope/mandate).

### 2026-07-17 · ORCHESTRATOR · mmlongdoc BEAT CONFIRMED AT POWER (80 docs/444q) — beat HOLDS, oracle-correction vindicated
- mmlongdoc DEV top-up 30→80 docs COMPLETE (research/paqc_mmlo_topup_verdict.json; runner scripts/paqc_mmlo_topup.py).
  Single clean fresh process, 0 crashes, 0 skip-rows, incl. 199K-token docs (peak 77.3 GiB / 96). Lock released.
- **paqkv@5% 0.4042 vs ColQwen2(rf) 0.3254 → delta +0.0788, doc-cluster LB95 +0.0413 (CLEARS), n=444 q / 80 docs**
  (above the 250-q power floor). 30-doc audit was +0.108/LB95+0.0455 → regressed to a still-comfortably-significant
  +0.079 at power. **BEAT HOLDS.**
- vs gold-page oracle (0.6092 @80): paqkv −0.026, LB95 (−0.059,+0.008) STRADDLES → paqkv is marginally BELOW oracle at
  power → the "MATCHES (does NOT beat) the gold-page oracle at 5% budget" correction is VINDICATED. vs full: +0.009 n.s.
- Together with the 30-doc mechanistic audit (query-specific, reversible, below-page>page — all cleared) the mmlongdoc
  win is now powered + audited + mechanistically clean. This is the paper's central claim. Sealed pin UNTOUCHED.
- NEXT: launch Stream B (living doc, final numbers, rework-free); bring the human the CONFIRMED result + the sharpened
  longdocurl forks (accept-scoped / bounded controlled P0 / ColQwen2-wrapper) = the human's scope/mandate call.

### 2026-07-17 · ORCHESTRATOR · HUMAN DECISION + dispatch (scoped paper + bounded P0 + external research handoff)
- HUMAN (present) chose: (1) ACCEPT the confirmed mmlongdoc-scoped one-cell beat and FINALIZE the paper; (2) ALSO run
  ONE bounded controlled P0 probe; (3) compose a research-prompt HANDOFF for an external agent to explore PAQ variants
  that beat ColQwen2 on longdocurl via TRAINING/ARCHITECTURE/MATHS/PARAMS/ALGORITHMS (wikis+internet); (4) KEEP
  ECONOMIZING Claude/Fable spend (ultracode flag notwithstanding) — off-meter Sol/codex for review.
- Stream C (read-resolution) KILLED on the D+Sol evidence (structurally dead). ColQwen2-wrapper (C-ROUTE) NOT pursued as
  the headline (mandate-fail).
- DISPATCHED: (a) research handoff `research/PROMPT_PAQ_longdocurl_extensions_2026-07-17.md` (committed) — encodes the
  dead-ends + the conversion-wall framing + the +0.04 bar so the external agent explores training/architecture, not
  selection tweaks. (b) Stream B (Fable) RUNNING = update paq_living.tex + figs to the confirmed state. (c) P0 probe:
  FROZEN protocol `research/design_notes/paqc_P0_miss_anatomy_protocol_2026-07-17.md` (27 miss-docs [48 misses] + 15
  random no-miss control docs; arms RECALL/C-STRUCT/C-ITER/budget-25; graduate iff projected net Δ≥+0.02 AND recall/
  conversion-consistent, else STOP; sealed pin untouched) → Fable implements harness + CPU selftest (orch runs GPU) +
  Sol off-meter protocol sign-off, both dispatched.
- NEXT: fold Sol's protocol fixes → GPU-smoke + run P0 (orch owns lock/monitor); launch Stream A after B; cross-family
  review the paper; push to acbueff/based-paq on human OK. GPU idle, lock free, sealed pin UNTOUCHED.

### 2026-07-17 · ORCHESTRATOR · Sol (off-meter) review of P0 protocol = BLOCK AS-IS → protocol REVISED to v2
- Sol caught real design errors BEFORE any GPU spend (archived research/reviews/paqc_streamD_2026-07-17/sol_p0_verdict.txt):
  (1) the binary net-Δ formula is wrong for the FRACTIONAL metric + mis-weights damage (sampled 75/25 vs population
  45/55) → need a STRATIFIED fractional doc-bootstrap Δ̂=[Σ_miss S_d + (53/n)·Σ_ctrl S_d]/463; (2) 15 control docs
  (~35 correct q) too imprecise for graduation → 15 = KILL-screen only, graduation re-run expands CTRL to all 53;
  (3) "gold-page-block recall" is within-page COVERAGE not evidence recall → richer taxonomy (frac gold pages hit,
  min per-page coverage, token-weighted, on-gold precision, pre/post-ITER newly-hit) + do NOT infer conversion-bound
  from coverage alone, require CAUSAL rescue evidence; (4) +0.02 too soft → +0.02 triggers the re-run, graduation
  needs full-set fractional Δ̂ ≥+0.03 with stratified CI LB>0; add a byte-identical V0-REPLAY control (rescue must beat
  rerun-flip noise); (5) C-STRUCT's ≤7.5% cap is IMPOSSIBLE (V0 already 7.83% on 34 rows) → drop cap, freeze
  τ/overflow, add MATCHED-BUDGET V0 control; C-ITER re-decode must use the ORIGINAL question (only mask changes).
- Protocol REVISED to v2 (research/design_notes/paqc_P0_miss_anatomy_protocol_2026-07-17.md); frozen control IDs baked in.
- P0-harness Fable (building v1's reusable core) will get the v2 deltas via SendMessage on completion (economical — reuse
  its context). Orchestrator prices the GPU run from Fable's decode-count estimate before launching. Sealed pin UNTOUCHED.

### 2026-07-17 · ORCHESTRATOR · Stream B DONE (living doc) + Stream A launched + P0 harness built→v2 revision sent
- Stream B (Fable) DONE: paq_living.tex rewritten to the 2026-07-17 confirmed state (mmlongdoc BEAT +0.079/LB95+0.041 +
  reversibility core; longdocurl HOLD characterized; B-STOP/C-V1 negatives; matches-not-beats-oracle + Sol knife-edge
  corrections folded) + 4 new JSON-derived figures (fig_h/i/j/k). Compiles clean (0 unresolved refs, 34pp). Committed
  LOCAL: paper repo 7bceb95, BASED paq_figs.py fff5fa5. NOT pushed (human OK pending).
- Stream A (Fable) LAUNCHED: distill the living doc → formal AAAI submission paq_aaai.tex (aaai2027 template, reuse
  figures). Central claim = mmlongdoc beat + reversibility; longdocurl honest limitation; negatives as ablations.
- P0 harness (Fable) built to v1 + CPU selftest PASS (scripts/paqc_p0_miss.py; 40 prefills/624 decodes/384 previews).
  Sent v2 revision via SendMessage: stratified fractional estimator; matched-budget-V0 control; drop 7.5% cap; rich
  recall taxonomy + causal classification; +0.02 kill-trigger / +0.03 graduation staging. Control-15 pinned to the
  harness's deterministic sorted() list (protocol v2.1). Orch runs GPU after the revision lands + selftest passes.
- Two metered Fable tasks in flight (A + P0-revise); all 5 reviews so far off-meter Sol. Sealed pin UNTOUCHED; GPU idle.

### 2026-07-17 · ORCHESTRATOR · Credits restored → resumed A+P0; TWO independent frontier docs CONVERGE on PAQ-ALR
- Org spend limit cleared; the two Fable agents that died mid-task RESUMED via SendMessage: Stream A (finish paq_aaai.tex,
  fix 2 overfull tables, clean compile) + P0 harness (finish the v2 fold: stratified estimator/matched-budget arm/drop
  cap/recall taxonomy/staging; CPU only — orch runs GPU).
- VERIFIED the frontier reframe (orch, on 80-doc topup rows): longdocurl full-context **0.5456 > paqkv 0.5315 > rf 0.5124**;
  paqkv−full −0.014 (n.s., paqkv BELOW full at power); **oracle−full +0.0637, LB95 +0.0316** (proven SUPER-FULL headroom).
  So selection is NOT the lever on longdocurl — the wall is READ-MODE (masked sparse read at original positions vs the
  oracle's fresh contiguous gold-page read) + CONVERSION.
- TWO independent frontier research docs (human commissioned): Fable `research/design_notes/paqc_longdocurl_frontier_
  extensions_2026-07-17.md` (923 lines; F0-F8 ladder; net p≈20-28% for the selection-side ladder, F0 mask-tax probe first)
  + Sol `research/design_notes/paq_longdocurl_training_architecture_extensions_2026-07-17.md` (headline PAQ-ALR). **They
  CONVERGE:** the wall is CONVERSION; the credible STANDALONE lever is a **suffix-only cache-preserving LoRA trained UNDER
  PAQ's exact restricted-attention mask** (Sol PAQ-ALR ≡ Fable F2; ≡ aLoRA suffix-only so the shared cache stays
  byte-identical). Lit support: DocSeeker +6.4 LongDocURL (ALR-SFT) / +2.6 (evidence-GRPO); DocR1 +6.9 from 4.8K grounded;
  page-index training +2.8. PAQ needs only ~+0.021 more. **p(LB95>0 on 80-doc DEV) ≈ 0.35-0.50** (vs ~20% selection-side).
  FAIRNESS GATE (both): the adapter must help the MASKED regime AND NOT transfer fully to ColQwen2 pages (else it's a
  reader-tuning win, not a PAQ win) — measured via a parity control.
- CONVERGED PROGRAM (cheapest-first): Step-0 = run P0 (~2-3 GPU-hr, built) to gate STRUCT/R2 + inform ALR masks + (add)
  measure the mask/read-mode tax; Step-1 = PAQ-ALR mini QLoRA screen (~6-12 GPU-hr, off-benchmark MP-DocVQA/DUDE, suffix-only
  rank-16 q/o LoRA); staged full train only if the mini clears +0.03 restricted-mask. **PAQ-ALR = a NEW multi-day TRAINING
  lane = a human scope/spend authorization (beyond the authorized bounded P0).**
- NEXT: finish paper + run P0; bring the human the converged PAQ-ALR recommendation + spend authorization + the P0-ordering/
  F0-mask-tax call. Sealed pin UNTOUCHED.

### 2026-07-17 · ORCHESTRATOR · Stream A paper DONE + Sol review = REJECT-as-is (20-25%); cheap fixes folding, big asks → human
- Stream A DONE: formal AAAI paq_aaai.tex (7pp body + refs + appendix, compiles clean, honest scoping) committed LOCAL
  paper repo 4903321 (NOT pushed).
- Sol off-meter meta-review (archived research/reviews/paqc_streamD_2026-07-17/sol_paper_aaai_verdict.txt): REJECT-as-is,
  ~20-25% accept. It IS a genuine method paper + one-cell scope not intrinsically fatal, BUT:
  * FACTUAL BUG (must-fix): main table uses longdocurl full=0.514 (30-doc screen) vs the verified 80-doc 0.5456 →
    falsely implies paqkv>full; at power paqkv (0.5315) is BELOW full (0.5456). + number consistency (0.5315/0.5124,
    440-vs-444, 0.325-vs-0.328), 122K-vs-≤64K, relabel B as the head-mixture GATE (not an executed LoRA).
  * HONESTY softenings: "matches oracle"→"not statistically distinguishable"; longdocurl "no selection can rescue /
    10% capturable / two-regime law" → HYPOTHESES; "rules out leakage"→"supports query-specificity"; "provably"→"in N
    audited cases". FRAMING: lean on the ARCHITECTURE enabling cheap re-selection, not the (unsurprising) fresh>stale
    delta; conversion taxonomy = limitation not 2nd headline.
  * BIG experimental asks (HUMAN call — overlap with the PAQ-ALR needs): run the SEALED test; add CAPS/BM25/OCR + a
    2nd-reader baseline; latency/VRAM/systems eval + ablations (block-size/aggregation/always-keep/budget).
  * Stat threats named: adaptive reuse of the DEV pin; non-significance≠equivalence.
- ACTION: cheap correctness/honesty fixes folded via Stream A (context reuse, one Fable turn); big asks + sealed-test +
  PAQ-ALR authorization batched to the human with the P0 verdict. P0 kill-screen RUNNING (bg). Sealed pin UNTOUCHED.

### 2026-07-17 · ORCHESTRATOR · P0 kill-screen VERDICT = STOP longdocurl selection-side (wall is CONVERSION, empirically)
- P0 miss-anatomy ran clean (256/256 decoded, 0 skips, fresh-process loop, lock released). Verdict research/paqc_p0_verdict.json;
  harness scripts/paqc_p0_miss.py; run log research/paqc_p0_run.log.
- **DECISION: STOP_LONGDOCURL_EXTENSION** — neither selection-side arm proceeds (bar: rescue-above-replay AND mechanism-
  consistent AND rough Δ̂≥+0.02):
  * C-STRUCT: Δ̂ +0.0109 [CI −0.004,+0.026], 8/48 rescued, but **structure_specific = Δ(STRUCT)−Δ(matched-budget-V0) =
    −0.0044** → the gain is BUDGET not structure → STOP.
  * C-ITER: Δ̂ +0.0023 [CI −0.005,+0.010], 3/48 rescued → STOP.
  * MATCHED-BUDGET-V0: Δ̂ +0.0153 [CI +0.003,+0.028] (highest, CI clears 0) but "just read more top-score blocks", below
    the +0.02 bar and not a method (moves toward full-context, known 0.5456>paqkv). BUDGET-25: 8/48. V0-REPLAY: 0 flips
    (deterministic decode → rescues are real, not noise).
- **RECALL TAXONOMY (the adjudication):** page-recall mean **0.906** (39/48 misses hit ALL gold pages; only 1 hits none) —
  so misses are NOT page-recall-bound — BUT within-gold-page block coverage median **0.20** and on-gold precision mean
  **0.20**. → gold PAGE found, block coverage partial, reader cannot CONVERT → **CONVERSION wall, empirically confirmed**
  (matches both frontier docs).
- IMPLICATION: the cheap selection-side longdocurl levers are DEAD. The ONLY credible path to a longdocurl beat is
  **PAQ-ALR** (train the reader UNDER the mask to convert partial/fragmented evidence) — p≈0.35-0.50 per both frontier
  docs. ALR design signal from P0: train on partial-coverage masks (page hit, ~20-30% block cov); a mild budget bump
  helps (~+0.015).
- NEXT: consolidated HUMAN decision — authorize the PAQ-ALR training lane (the both-cell push) + investment allocation
  (shared baselines/systems prereqs; spend the one-shot SEALED test LAST on the strongest config). Paper (one-cell) is
  honest+committed but ~20-25% (Sol) → needs the sealed test + baselines + systems to be competitive. GPU idle, lock free,
  sealed pin UNTOUCHED. Economizing per human directive (ultracode flag notwithstanding).

### 2026-07-17 · ORCHESTRATOR · HUMAN authorized PAQ-ALR (mini screen) + hold sealed for strongest config
- HUMAN: (1) AUTHORIZE PAQ-ALR now — mini QLoRA screen, gated +0.03 restricted-mask + fairness differential BEFORE any
  full training; (2) HOLD the one-shot sealed test for the strongest config (not the current one-cell paper).
- FROZEN Stage-A protocol: research/design_notes/paqc_ALR_stageA_protocol_2026-07-17.md. Suffix-only rank-16 q/o LoRA
  active only for positions ≥ ctx_end (doc K/V + vision FROZEN → one-prefill cache byte-identical & reusable); 5
  IDENTITY/INVARIANCE checks MUST pass before training (cheapest falsification); off-benchmark MP-DocVQA/DUDE (MoLoRAG
  BANNED), provenance-hashed (doc-id + OCR-MinHash) vs LongDocURL+MMLongBench; curriculum masks (gold-complete/fragmented/
  PAQ-noisy/hard-neg/multi-hop, 3-8% realized); ALR trace + L_gen/L_loc/L_struct/L_cons; page anchors. **Stage-A GATE:**
  +0.03 restricted-mask AND full/gold drop ≤0.01 AND table+multihop both improve AND ≥50% gain survives V0 masks AND
  FAIRNESS DIFFERENTIAL (helps masked-PAQ MORE than ColQwen2 pages — anti-wrapper) AND mmlongdoc NO-REGRESSION.
- STAGED: Phase-1 (architecture + identity checks + data/provenance — cheap, no training) then Phase-2 (mini train +
  Stage-A eval) gated on Phase-1 pass + codex protocol review. DISPATCHED: codex off-meter protocol review + Fable
  Phase-1 build (CPU selftest; orch runs the GPU identity checks). Sealed pin UNTOUCHED; GPU idle.

### 2026-07-17 · ORCHESTRATOR · codex (off-meter) review of PAQ-ALR Stage-A = BLOCK → protocol v2 (fixes folded pre-training)
- codex (gpt-5.3-codex-high, off-meter, independent of Sol who authored the source design). Archived
  research/reviews/paqc_alr_2026-07-17/codex_stageA_verdict.txt. Verdict BLOCK-as-is; all fixes folded into the protocol v2:
  * IDENTITY checks 5→10: added cross-query ORDER invariance, per-query RESET bit-identity, NO-prefix-write byte-hash
    (< ctx_end unchanged), position/M-RoPE consistency, adapter-state isolation (the DynamicCache in-place-mutation
    failure mode — the same class as the earlier past.crop pollution bug).
  * FAIRNESS gate → QUANTITATIVE (codex's #1 fix): Δ_paq − Δ_col ≥ 0.01 AND doc-clustered one-sided LB95(Δ_paq−Δ_col)>0;
    Stage-A GO needs BOTH conversion-lift(+0.03) AND this differential ("+0.03 alone is not transfer-safe").
  * mmlongdoc NO-REGRESSION → HARD bound: acc(adapter)−acc(frozen) ≥ −0.005 AND LB95 > −0.01, else fail.
  * PROVENANCE → multi-channel: doc-id + OCR-MinHash + OCR-shingle + a NON-OCR channel (image pHash / vision-embedding
    NN) + source metadata/URL/title (near-dup templates evade doc-id+MinHash).
  * OBJECTIVE: ANNEAL L_loc (0.1→≤0.4; 0.4 over-regularizes attention cosmetics), ANSWER-ONLY head = PRIMARY pass signal,
    L_cons only on exactly-equivalent masks.
- Fable Phase-1 (architecture + identity checks + data/provenance) still building against v1 → will get the Phase-1
  deltas (5 extra identity checks + multi-channel provenance) via SendMessage on completion. Gate/objective/mmlongdoc
  fixes apply to Phase-2. Sealed pin UNTOUCHED; GPU idle; economizing (off-meter review).

### 2026-07-17 · ORCHESTRATOR · PAQ-ALR Phase-1 delivered (architecture + 10 identity checks + provenance); identity checks RUNNING
- Fable Phase-1 done (scripts/paqc_alr.py, additive; paqc_spike.py md5 unchanged; CPU selftest PASS). MANUAL position-gated
  rank-16 suffix-only LoRA (72 q/o targets, 9.44M params, vision+K/V frozen; forward pre-hook gates the delta to index≥
  ctx_end so the doc prefill CANNOT activate it; B zero-init → adapter-on=identity; post-hook fails-closed). 10 OOM-safe
  identity checks (CPU byte-hash fingerprints replaced the 2×-GPU-clone that OOM'd; per-check OOM guard; --target-tokens
  valve). OOM fix + checks 6-10 (cross-query order/reset/no-prefix-write/M-RoPE/state-isolation) folded per codex v2.
- PROVENANCE (CPU job DONE): 5-channel manifest research/paq_alr/provenance_manifest.json — 826/927 MP-DocVQA-val docs
  KEPT, 101 dropped (pHash 98, MinHash 8 [3 NEW beyond pHash], shingle 0, source/title 0). Multi-channel earns its keep.
- **DATA BLOCKERS (Phase-2):** MP-DocVQA only VAL local (5187 QA/927 docs); MP-DocVQA train + **DUDE ABSENT** (needs IPv4
  fetch). **CONTAMINATION FLAG:** 276/826 kept docs overlap the PAQ-B ext-dev pin (a DEV pin, NOT our eval sets).
- ORCH PLAN (if identity checks pass): run the MINI screen on ~550 FULLY-CLEAN MP-DocVQA-val docs (drop 101 provenance +
  276 PAQ-B-overlap → ~3K QA, enough for 2-3K-ex mini) WITHOUT DUDE; defer DUDE + MP-DocVQA-train fetch to the FULL
  training, gated on the mini passing +0.03. Mini cost ~2-6 GPU-hr, ~15-30 GiB peak.
- Identity checks RUNNING (bg, all 10, 52K context; --target-tokens valve if OOM). GATE: all 10 PASS before any training.
  Sealed pin UNTOUCHED; GPU lock held by the identity run. Economizing (off-meter reviews).

### 2026-07-17 · ORCHESTRATOR · PAQ-ALR IDENTITY CHECKS = ALL 10 PASS (architecture premise PROVEN) → build Phase-2 mini
- research/paq_alr/paqc_alr_identity.json: **PASS on all 10** checks × 2 docs (mmlongdoc 17K ctx + longdocurl 48K ctx),
  token-identical (logit maxabsdiff 0.0), cache byte-identical incl. AFTER an optimizer step (B_update_norm 1.8,
  base_grads_clean, fail_closed 0), no prefix write, cross-query order/reset invariant, M-RoPE consistent, state-isolated.
- **The suffix-only position-gated LoRA leaves the document cache BYTE-IDENTICAL and can't contaminate across queries** →
  PAQ-ALR stays prefill-once/ask-many + an optimizer step never touches cached doc K/V. The v2 training precondition is met.
- PROCEED to Phase-2 (authorized: the mini QLoRA screen). Data plan: ~550 FULLY-CLEAN MP-DocVQA-val docs (drop 101
  provenance + 276 PAQ-B-ext-dev-overlap), NO DUDE (deferred to full training). Fable builds the mini-training + Stage-A
  eval harness (CPU selftest); orch runs the GPU training + eval. GATE (frozen v2): conversion +0.03 AND fairness
  differential (Δ_paq−Δ_col≥0.01 & LB95>0) AND mmlongdoc no-regression (≥−0.005 & LB95>−0.01) AND breadth AND V0-mask
  transfer. Sealed pin UNTOUCHED; GPU idle, lock free.

### 2026-07-17 · ORCHESTRATOR · build-data infinite-loop FIXED (4.6h→15s); corpus quality flag for human
- Root cause (orch-diagnosed, Fable-confirmed): the regular-example sampler `while len(examples)<n_reg_target and tr_units`
  was reject-sampling WITH replacement under a per-(unit,query) 3-variant cap + no termination guarantee → once high-page
  units capped, ~every weighted draw hit `continue` → 100% CPU spin, 0 output (staging is after the loop). Killed after
  4h37m. FIX: deterministic terminating construction (Efraimidis-Spirakis weighted sampling W/O replacement over the
  (unit,query)×3 candidate pool; warn+proceed if capacity<target), progress logging, incremental/resumable staging, no
  `while` loops remain. Verified: --build-data = ~15s (1.9s data-only), 2600 examples (2470 reg + 130 multi-hop), 2430
  JPEGs/338 units, CPU selftest passes. alr_train_data.json written.
- **CORPUS FLAG (human decision):** clean MP-DocVQA-val pool is small + BIMODAL in n_pages (132 train units @2pp, 63 @20pp
  cap, sparse middle) — because DUDE is ABSENT (was meant to supply the bulk). MIN_PAGES_TRAIN=4 → only 1139 ex (below
  2-3K target); Fable defaulted MIN_PAGES_TRAIN=2 → 2600 ex but ~46% are 2-page docs (LEAST longdocurl-like; gold_complete
  masks on them ≈50% visibility, violating the 3-8% sparse-mask premise). CLI knob --min-pages-train N (4→1139, 3→~1400,
  2→2600). Stage-A gates enforce longdocurl-relevance regardless (breadth/multipage, conversion-on-val, mmlongdoc-noreg).
  → surfacing to human: fast clean screen (longer docs, DUDE deferred) vs fetch-DUDE-first vs full-2600-as-is.
- Sealed pin UNTOUCHED; GPU idle, lock free. Trace=template (no teacher); ColQwen2-pages fairness arm needs offline
  --colqwen-scores re-run (cached scores cover only the 160 benchmark docs).

### 2026-07-18 · ORCHESTRATOR · RETRO + OVERNIGHT AUTONOMY CONTRACT (human away, "carry on through the night, automated")
- Retro: retro/RETRO_2026-07-18.md (accomplishments + RETRO_FRAME answers + the overnight autonomy contract).
- AUTONOMY CONTRACT (§5 of the retro): each pipeline step = a tracked bg job → completion re-invokes me → I advance +
  document. GPU work is LOCAL python (NOT Claude-metered) in relaunch-loops w/ timeouts + terminal markers + milestone
  commits → survives Claude spend/session limits. AUTONOMOUS: download/decontaminate/rebuild/smoke/train/eval/verdict,
  freeze bars, off-meter reviews, bug fixes, route research forks to Fable. HOLD for human: sealed one-touch, commit to
  full training after a GO, paper framing/scope/mandate, remote push, the deadline/runway call.
- CHAIN: (1) DUDE source [Fable running] → no-auth: bulk download (monitored); auth-gated: run INTERIM fast-clean
  screen (MIN_PAGES_TRAIN=4, ~1139 ex, no DUDE) + FLAG the blocker (proper DUDE screen supersedes on unblock). (2)
  re-decontaminate + rebuild @MIN_PAGES_TRAIN=4. (3) GPU smoke. (4) full mini (colqwen-scores→train{1e-4,3e-4}→ansonly→
  stage-a-eval→verdict), conversion gate FIRST (cheapest NO-GO). (5) verdict: GO→off-meter review→HOLD full-train for
  human; NO-GO-thin→recommend DUDE re-screen; NO-GO-proper→HOLD framing; PARTIAL→Fable.
- **BIGGEST FLAG TO HUMAN (retro §4): the deadline/runway is unknown and should govern risk allocation — the safe
  one-cell paper's REQUIRED work (sealed test + CAPS/BM25/2nd-reader baselines + systems eval) is unstarted and could
  run IN PARALLEL with the ALR gamble overnight. Asked the human to state the deadline + whether to parallelize.**
- HEAD 46f329e; GPU idle; lock free; sealed pin UNTOUCHED.

### 2026-07-18 · ORCHESTRATOR · DUDE/MP-DocVQA-train sources located (NO AUTH) → corpus-prep chain LAUNCHED (autonomous)
- Fable: public revision-pinned mirrors, NO auth blocker (RRC registration NOT needed). AHS-uni/{dude-qa,dude-corpus,
  mpdocvqa-qa,mpdocvqa-corpus} + jordyvl/DUDE_loader metadata. Fidelity verified: AHS-uni mpdocvqa-val == local lmms val
  179/179 exact (doc+q+evidence+answers). Fetch script scripts/paqc_alr_fetch.py (IPv4 socket-patch + HF_HUB_DISABLE_XET=1,
  resumable, sha-pinned). Full = 33.3 GB, ~20-35 min; 178 GB free. Provenance + build-data wired multi-source,
  MIN_PAGES_TRAIN=4; DUDE all-pages-evidence caveat handled (OCR-locate or drop); test splits excluded. Capacity ~48K
  official-gold QAs @≥4pp → huge headroom for the 2-3K mini.
- LAUNCHED corpus-prep chain (bg b4744m741, per the overnight contract; CPU/network, no GPU lock): fetch --full →
  provenance --workers 12 (~1-2h OCR, resumable) → build-data (MIN_PAGES_TRAIN=4). Resumable; 4h backstop timeout;
  terminal marker CORPUS_PREP_COMPLETE. On completion → GPU pipeline (smoke → colqwen-scores → train{1e-4,3e-4} →
  ansonly → stage-a-eval → verdict), conversion gate first.
- NOTE (Fable flag): AHS-uni are 3rd-party June-2025 repackagings (fidelity-verified, sha-pinned) not the official RRC
  distribution; DUDE per-doc licenses in the fetched datalineage CSV if a licensing review is wanted (human, non-urgent).
- Sealed pin UNTOUCHED; GPU idle.

### 2026-07-18 00:45Z · ORCHESTRATOR · corpus-prep COMPLETE (verified) → GPU smoke next
- DUDE+MP-train fetched 33G; multi-source provenance 7665/9256 kept (pHash 1587 dominant); build @MIN_PAGES=4 = 2600
  examples (proper strata, ≥4pp docs), eval_plan 740u/2494q. Verified counts in research/paq_alr/{provenance_manifest,
  alr_train_data}.json. **Eval must be CAPPED (--limit-docs, both colqwen-scores + stage-a-eval support it) — 740 units
  is ~20K decodes uncapped.** Launching GPU smoke (train --limit-docs 5 + colqwen --limit-docs 3 + stage-a-eval
  --limit-docs 3) to prove the full path on the new corpus before the long run. GPU idle, lock free.

### 2026-07-18 00:50Z · ORCHESTRATOR · GPU smoke = 3 issues caught (smoke worked); fixes in flight
- TRAIN OOM 94GiB: L_loc eager-attention capture over 32K ctx w/ graph retained (paqc_alr_train.py:933). Fable fixing:
  disable L_loc for the mini (answer-only=primary per codex; L_loc=memory-bomb + risky), lower train render 32K→~12-16K,
  grad-checkpoint + empty_cache. colqwen-scores needs IPv4-ONLINE (orch env fix, not code). stage-a-eval = downstream of
  the OOM (no ckpt). Full mini eval will be CAPPED (--limit-docs ~120-150; eval_plan 740u uncapped = ~20K decodes).
- Overnight contract holding: autonomous chain, milestone commits, off-meter reviews. GPU idle, lock free (smoke released).

### 2026-07-18 01:04Z · ORCHESTRATOR · PAQ-ALR MINI (1e-4 screen) LAUNCHED overnight (autonomous)
- Smoke v2 passed all 3 legs (OOM fixed via L_loc-off + 14K render; train ~45GiB; colqwen online+IPv4; eval runs).
- MINI bg bm1u16p9u (lock PID 143246): train alr 1e-4 (1424 units/2600 ex/2 ep, resumable) → colqwen --limit-docs 120
  (online) → stage-a-eval --limit-docs 120 arms,mmld → verdict; ~8-10h; milestone commit; MINI_DONE marker. GATE
  (v2): conversion +0.03 AND fairness Δ_paq−Δ_col≥0.01 & LB95>0 AND mmlongdoc no-reg ≥−0.005 & LB95>−0.01 AND breadth
  AND V0-transfer. On completion: off-meter review → GO (HOLD full-train for human) / NO-GO-1e-4 (autonomously try 3e-4
  before concluding) / PARTIAL (Fable). Sealed pin UNTOUCHED.

### 2026-07-18 01:09Z · ORCHESTRATOR · mini train = PER-UNIT MEMORY LEAK (3rd OOM-class catch) → Fable fix + segmenting
- Full --train OOM (SDPA): live-allocated grows ~4-5 GiB/UNIT (93 GiB allocated, not fragmentation), OOM ~unit 10-12.
  smoke@5-units missed it; relaunch-loop no-progress (ckpt every 25u, dies @12). Fable: instrument per-unit mem + fix
  leak (suspects per-example inputs/pixel_values, past/out refs) + add --max-units N + ckpt every ≤5u for fresh-process
  segments. Orch will run SEGMENTED (fresh process resets residual leak) + re-smoke @--limit-docs 30 to confirm flat mem.
- GPU idle, lock free (mini released on fail). Sealed pin UNTOUCHED. Overnight autonomy holding; documenting each catch.

### 2026-07-18 01:23Z · ORCHESTRATOR · leak FIXED (unit1 flat 6GiB); NEW OOM = oversize DUDE doc render → gold-window cap
- Mem-smoke: leak fix CONFIRMED (unit 1 mem live=6.06 GiB peak=31.92 GiB, flat). But unit 2+ OOM in
  past_key_values.update/torch.cat — a single doc's PREFILL KV ≈90 GiB → context >>14K target. Cause: DUDE corpus
  (MIN_PAGES_TRAIN=4) has 100+ page docs; render passes ALL pages, no hard TOTAL-token cap. Fable fixing: hard
  ≤~16K total cap via gold-centered ≤15-20 page window (remap gold/mask indices) + per-unit ctx_end log + prefill OOM
  guard→skip. 4th memory issue, all in the ALR-train path w/ the new corpus; each caught by smoking, not the long run.
- Next: re-smoke --max-units 30 → confirm flat + no oversize OOM → full segmented run → colqwen → eval → verdict.
- GPU idle, lock free. Sealed pin UNTOUCHED. Overnight autonomy holding.

### 2026-07-18 01:36Z · ORCHESTRATOR · re-smoke: ctx=36129 for a 9-page doc → per-page resize not hitting token budget
- Leak fixed + page-window applied, but unit 1 = pages=9→win9 ctx=36129 (~4000 tok/PAGE, 2.5× over 14K target) → unit 2
  OOM (~90GiB prefill). Root cause = the known Qwen3-VL quirk: processor IGNORES max_pixels; must PHYSICALLY resize PIL
  pages. build_alr_inputs isn't; paqc_spike.build_full_inputs (used in identity/screen/topup, bounded ctx) IS. Fable
  fixing: reuse build_full_inputs physical-resize so TOTAL ctx ≤ target_tokens (~900 tok/page × ≤16 pages ≈ ≤14K) +
  assert ctx≤1.2×target + keep prefill guard. SUCCESS = every unit ctx≤~15K, flat mem, 30/30. (5th memory issue in the
  ALR-train render path; mechanism proven, data-scale rendering being hardened; each caught by smoking not the long run.)
- GPU idle, lock free. Sealed pin UNTOUCHED.

### 2026-07-18 01:44Z · ORCHESTRATOR · render+mem FIXED (ctx14.5K/peak16.6GiB); now graph-reuse bug (6th issue)
- Re-smoke: unit 1 ctx=14477 (was 36K), mem live=6.06 peak=16.58 GiB — RENDER + MEMORY fully fixed (physical PIL resize
  via c1_selector formula; adaptive net ctx≤1.05×target). But exit 1 on the 2nd example: RuntimeError "backward through
  the graph a second time" — examples reuse the shared frozen prefilled `past`; example-1 backward frees saved tensors
  example-2 backward needs. Fable fixing: detach `past` K/V to constants (+/- per-example fresh cache view) for
  per-example graph independence; no retain_graph. Identity-#5 passed on ONE step; the multi-example loop needs this.
- Trajectory: mem 94→16 GiB, ctx 36K→14.5K, now a training-graph correctness bug (not memory). NOTE for human: the ALR
  Phase-2 harness has needed 6 rounds of scale/correctness hardening vs the real corpus (mechanism/arch proven; the
  train harness was CPU-selftest-only + brittle at GPU scale). Each caught by smoking, none wasted a long run.
- GPU idle, lock free. Sealed pin UNTOUCHED.

### 2026-07-18 01:58Z · ORCHESTRATOR · FULL ALR MINI (1e-4) RUNNING (6 fixes in; re-smoke 30/30 clean)
- Re-smoke4 CLEAN: 30/30 units, ctx 11.5-14.8K, mem live 6.06/peak≤26 GiB, 0 graph-err/OOM/skip, loss 2.97→1.65.
- 6th fix was MY bash bug (--resume unrecognized; CLI uses --no-resume, resume=default). Relaunched (be983wk36):
  resumed unit 30→1424 ×2 ep, colqwen --limit-docs 120, eval --limit-docs 120 arms,mmld, verdict. Segmented (300u/proc,
  ckpt/5u), progress-guard, milestone commit, FULL_DONE marker. Local python (not Claude-metered) → survives limits;
  commits the verdict. ETA ~8-12h. On FULL_DONE: off-meter review → GO(HOLD)/NO-GO-1e-4(try 3e-4)/PARTIAL(Fable).
- Sealed pin UNTOUCHED. GPU busy (lock PID 145614). Verdict gate v2: conversion+0.03 & fairness Δ_paq−Δ_col≥0.01/LB95>0
  & mmlongdoc no-reg & breadth & V0-transfer.

### 2026-07-18 11:46Z · ORCHESTRATOR · PAQ-ALR mini (1e-4) Stage-A = GO (all 6 gates) — heavily caveated; Sol review running
- Verdict fc23dee (research/paq_alr/stage_a_verdict.json): GO. g1 conv +0.363/LB95+0.316; g5 FAIRNESS Δ_paq−Δ_col
  +0.113/LB95+0.065; g6 mmld no-reg +0.081/LB95+0.030 (anchor_only +0.147); g2/g3/g4 pass. Train done 08:30Z, eval done
  11:46Z; the whole overnight pipeline ran clean after the 6 harness fixes.
- CAVEATS (critical, don't over-read): frozen baseline ~0.14 → +0.36 conversion is largely ANSWER-FORMAT learning not
  evidence-conversion; anchor_only(+0.147)>adapter(+0.081) on mmld → page-anchors may drive the mmld gain; this is
  OFF-BENCHMARK val + mmlongdoc, NOT the longdocurl mandate test; answer-only control DEFERRED (needed to attribute
  format-vs-conversion). Trustworthy signal = fairness differential +0.113 (shared format gains cancel).
- Off-meter Sol review of the GO LAUNCHED (scrutinize format-inflation / anchor-vs-adapter / fairness-robustness /
  longdocurl-transfer-credibility / answer-only-blocker). Per overnight contract: on GO → review → HOLD proceed for
  human. Recommended next (for human): longdocurl DEV screen (the actual mandate transfer) + answer-only control
  (disentangle format) + 3e-4 sweep. Sealed pin UNTOUCHED; GPU idle, lock free.

### 2026-07-18 · ORCHESTRATOR · Sol review of the Stage-A GO = BELIEVE-WITH-CAVEATS; mmld-HARM catch; hold for human
- Sol (off-meter; archived research/reviews/paqc_alr_2026-07-17/sol_stageA_verdict_review.txt): the arithmetic GO is real
  but "evidence conversion" is NOT established. Raw outputs weren't retained → format-vs-content unquantified; only the
  +0.113 PAQ/Col interaction is measured (not format-free conversion). full-ctx gain +0.146 = 40% of gold gain; ColQwen2
  gain +0.302 = 73% of PAQ's → most of the +0.36 is shared (format/answer-style), not PAQ-specific.
- **KEY CATCH (mmld HARM):** anchors-alone 0.405 vs cached-frozen 0.258; **adapter+anchors 0.339** → adapter−anchored-off
  = **−0.066, LB95 −0.106 (significantly HARMFUL on mmlongdoc)**. g6 "passed" only because the ANCHORS overcompensate vs
  the bare (unanchored) frozen baseline — the gate baseline was mis-specified. So the trained adapter DAMAGES our one
  confirmed win (mmlongdoc) once anchors are controlled. Correct claim: net (adapter+anchors) no-regression, NOT adapter
  benefit.
- g5 fairness +0.113 = encouraging PAQ-mask SPECIALIZATION, not proven conversion (bounded-F1/unequal-baseline/verbosity
  → format effects need not cancel additively). Off-benchmark GO ⇒ only ELIGIBILITY for the longdocurl screen.
- Sol REC: do NOT authorize full training; authorize ONLY the frozen longdocurl DEV screen (≥15 docs; arms = adapter-on
  PAQ / anchored adapter-off / ColQwen2-pages; RETAIN raw outputs + add FORMAT-INSENSITIVE rescoring); train the
  answer-only control only IF longdocurl transfer is positive.
- ORCH: per the overnight contract (GO → review → HOLD proceed for human), and given the mmld-HARM inflection, STOP
  autonomous escalation here. Present the human the caveated GO + the mmld-harm + Sol's recommended longdocurl-screen
  plan; HOLD the longdocurl-screen/full-train authorization for them. Sealed pin UNTOUCHED; GPU idle, lock free.

### 2026-07-18 14:49Z · ORCHESTRATOR · PAQ-ALR longdocurl screen = NO-BEAT (decisive) → both-cell mandate has no path
- ldu_verdict.json: adapter-on 0.4504 vs ColQwen2 0.5124 = −0.062/LB95 −0.105 (mandate LOSES); vs bare paqkv 0.5315
  = −0.081; vs anchored-off 0.5292 = −0.079. Relaxed adapter 0.507 < bare 0.531. The trained adapter DEGRADES both
  cells vs training-free (longdocurl −0.08, mmlongdoc −0.066). Off-benchmark ALR gains = format-learning, NO transfer.
- **PAQ-ALR FAILS the mandate, decisively.** Did NOT auto-run 3e-4 (LR-independent failure). All four longdocurl attacks
  now exhausted: pure-selection (P0 STOP), ColQwen2-wrapper (mandate-fail), read-resolution (dead), reader-training
  (now dead). The both-cell mandate has NO remaining credible path.
- STANDS = training-free PAQ: mmlongdoc BEAT +0.079/LB95+0.041, longdocurl parity. One-cell scoped paper (paq_aaai.tex,
  Sol-reviewed) is the honest deliverable. → HUMAN framing call (accept scoped / new idea / re-target). Sealed pin
  UNTOUCHED; GPU idle. Overnight autonomy delivered the decisive mandate answer.

### 2026-07-18 · ORCHESTRATOR · SESSION HANDOFF (context near max) → new orchestration agent
- Retro: retro/RETRO_2026-07-18_ALR.md (ALR arc → NO-BEAT → new-idea pivot; frame answers).
- Handoff: research/HANDOFF_PROMPT_2026-07-18_PAQ_extensions.md (self-contained: orchestration rules, mandate, state,
  the FOUR exhausted attacks, all file/doc/script paths, the standing rec = 32B capacity diagnostic FIRST + get the
  deadline, in-flight ideation to check/re-commission).
- STATE: PAQ-ALR longdocurl NO-BEAT (decisive; ldu_verdict.json); both-cell mandate has no remaining credible path via
  the four attacks; one-cell training-free result STANDS (mmlongdoc beat +0.079/LB95+0.041, paper written+Sol-reviewed).
  Human chose "one more genuinely-new idea" → Fable ideation was running (output → design_notes/paqc_longdocurl_newattack_
  2026-07-18.md; new session can't message it → check/re-commission). GPU idle, lock free, sealed pin UNTOUCHED, all
  committed unpushed. New Opus-4.8 orchestrator takes over from the handoff file.

### 2026-07-18 · ORCHESTRATOR · genuinely-new ideation COMPLETE (landed at cutover) → folded into handoff
- Fable ideation done: research/design_notes/paqc_longdocurl_newattack_2026-07-18.md. Ranked N0-N7 (built on the 3 prior
  docs, forbidden dead-four). NEW evidence: oracle−paqkv headroom is a MULTI-GOLD-PAGE phenomenon (46.4% of q, ≈+0.039
  pooled = the bar; ColQwen2 also collapses there); union(paqkv,full)=0.5654 vs rf +0.053/LB95+0.0196 (thin ceiling);
  fresh-contiguous read of self-selected pages is ALREADY ~PAQ-T parity (0.518).
- **Cheapest-decisive first probe: X0 (read-mode + nomination decomposition, extends F0) + CAP-D (32B/8B-Thinking
  capacity diagnostic on the 181 oracle-miss q) in ONE GPU session ~5-7 GPU-hr** — decision-complete for every family.
  Ladder rows 1-4 (~8-11 GPU-hr) decide everything. Live methods: N1 PAQ-GR gather-and-reread (p≈0.12-0.18), N2 F1
  soft-mask (0.12-0.18), N6 F4 dual-channel structured-text prefill (strongest external evidence +14.6@7B; p 0.15-0.25,
  parser-framing needs human ratify). N7 per-instance qTTT p≤0.08 (signal ⊂ N4, tempered). Dead: ALR, STRUCT-3, R2,
  scorer-math, GRPO.
- **HONEST p: genuinely-new method clears 80-doc DEV ≈ 0.25-0.30; full mandate (sealed + mmld no-reg) ≈ 0.15-0.20;
  MODAL outcome = the scoped one-cell paper (~40-50%).** Pre-declared STOP: X0 tax<+0.01 & recall@8<0.80 & CAP-D
  rescue<25% & F4-G1<+0.02 → p≤0.05-0.08, accept scoped paper.
- NEXT AGENT (per handoff): read this note → off-meter red-team → recommend X0+CAP-D first + GET THE DEADLINE. Sealed
  pin UNTOUCHED; GPU idle; all committed.

### 2026-07-18 · ORCHESTRATOR (Opus-4.8 [1M], NEW session) · onboarded → red-teamed newattack note → CORRECTED ladder + two-track hedge AUTHORIZED
- COORDINATION: prior orchestrator finished CLEANLY (committed 64d4a57 + the design note + this bus). New session took over on clean linear history; GPU idle, lock free, sealed pin UNTOUCHED. No double-write (held first repo write until review in hand).
- DEADLINE/RUNWAY (the governing unknown — now ANSWERED by human): **WEEKS+, room to chase** — but honest mandate p is low → cheapest-decisive-first + hedge.
- RED-TEAM of design_notes/paqc_longdocurl_newattack_2026-07-18.md: off-meter Sol(gpt-5.6)=REVISE-BEFORE-SPEND + codex(gpt-5.3)=BLOCKING-DEFECT (archived research/reviews/paqc_newattack_2026-07-18/) + my independent recompute of §1.2 from paqc_topup_results.jsonl via frozen cluster_lb95. Note is HONEST & mostly reproduces (anchors exact; union ceiling 0.5654/+0.053/LB95+0.0196 reproduces & honestly framed — prior rank-over-paqkv error NOT repeated; census 18/6/211 & n_gold strata exact). SIX convergent catches:
  1. [Me+Sol] "headroom almost entirely multi-gold" = FALSE: oracle−paqkv splits 50/50 (single +0.0389 / multi +0.0389); interaction +0.011, CI straddles 0. Concentrated in multi-gold ONLY vs rf (65%). Drop "any winner must win multi-gold" → exploratory.
  2. [Sol+codex] X0 as written CONFOUNDED: mask-gold vs oracle mix visibility×placement×composition; "GR-append≈oracle else plumbing-broken" unsound (positional confound). FIX = 2×2 (in-place vs appended)×(sparse vs full) + tail-position-oracle + matched-backstop + direct soft-λ arms; KILL on CI bound not point est. X0 does NOT kill N2.
  3. [Sol+codex] N1 (top method) rests on a MISUSED number + MISSING plumbing: P0's 0.906 = mean gold-page frac on 48 selected misses, NOT top-8 all-gold recall over 463 (N1 needs r≈0.85 as success prob); restricted_decode has NO pixel_values path → can't append page images → needs new append_prefill.
  4. [Sol+codex] cost-honesty off: N1 real budget ≈9% pages+2.5% backstop = ~2× nominal 5% → matched-budget controls MANDATORY (else "just read more" = P0 trap); N4/N5 "free" hides N forwards/decodes.
  5. [Me+Sol] "181 oracle-miss (paqkv=0∧oracle=0)" MISDEFINED — that set is 91; 181 = joint-<0.5 fractional-failure set. Fixes CAP-D pool + "rescue" gate.
  6. [Sol] p's optimistic: honest FULL-MANDATE ≤0.10-0.15 (not 0.15-0.20); 80-doc DEV now EXPLORATORY (generated the ideas) → ONLY the sealed 73-doc run confirms.
- DECISIONS (human, 2026-07-18):
  (A) NEXT PROBE = **Sol-corrected ladder**: (1) N1-nomination falsifier FIRST (top-K page-recall over all 463 from V0 preview scores; inference-only, no decode → cheap GPU; kill N1 if all-gold recall@8<0.85, downgrade if LB<0.80) → (2) corrected 2×2 X0 (CI-gated) as first real GPU probe → (3) mechanism gates. **CAP-D DEMOTED** (not decision-complete — a 32B+Thinking failure can't kill soft-mask/structured-text/enum/self-verify) → small 40-60 paired-failure probe later. Freeze bar + GPU-smoke before each.
  (B) **TWO-TRACK HEDGE**: start the scoped one-cell mmlongdoc paper's UNSTARTED prereqs (sealed-test harness + CAPS/BM25/2nd-reader baselines + systems eval) IN PARALLEL — needed for the deliverable regardless (modal outcome ~40-50%).
- HELD for human: N6 parser-as-preprocessing ratification (before N6-G1, per Sol); sealed one-touch (untouched, confirmatory-only); full-train; paper push.
- NEXT: build+freeze the nomination-falsifier bar → GPU-smoke → run → off-meter-review; in parallel scope+dispatch the scoped-paper baseline harness. GPU idle, lock free at this entry.

### 2026-07-18 · ORCHESTRATOR · N1 nomination falsifier RAN → KILL_N1 (decisive, ~41 GPU-min)
- `scripts/paqc_nomgate.py` (import-based reuse of frozen preview→page_scores; smoke-validated 3 docs → full). Full run 463/463 q, 80 docs, 0 skip / 0 err, 2489s. Verdict `research/paqc_nomgate_verdict.json`, rows `paqc_nomgate_rows.jsonl`.
- **all-gold page-recall@8 = 0.767 (doc-LB95 0.704) < 0.85 frozen KILL bar → N1 gather-and-reread DEAD.** Sol catch #5 CONFIRMED: P0's 0.906 (mean gold-page frac on 48 selected misses) ≠ top-K all-gold recall over 463. K-curve all-gold 0.49/0.62/0.72/0.77/0.82 @K=2/4/6/8/12 (even K=12 < 0.85). Multi-gold COLLAPSE: all-gold@8 single 0.968 / 2-gold 0.627 / ≥3-gold 0.245 → cannot nominate ALL gold pages for multi-gold q (exactly where the headroom is). Per N1's own arithmetic (r=0.77 → proj ≈0.545 < bar 0.5515), even with the masked-cache backstop N1 won't clear; graceful-degrades to ~paqkv (not harmful, just not a beat). Cheap decisive kill of the #1 candidate BEFORE building `append_prefill` plumbing — the corrected ladder worked as designed. (NB the 3-doc smoke's 0.88 was optimistic small-sample; full=0.767 → 'smoke ≠ result'.)
- **RECALIBRATION:** N1 (the best-supported new idea) dead → honest mandate p now ≤0.10-0.12. Remaining live: N2 soft-mask (0.12-0.18; corrected 2×2 X0 with soft-λ arms would price it — Sol: X0 does NOT kill N2 — but that's a real Fable build, and the multi-gold nomination collapse mildly undercuts N2 too), N6 dual-channel text (parser-ratification-gated), N4/N5 (≤0.12), N7 (≤0.08). CAP-D demoted. Track-B reuse arms already built (CAPS via `paq_t_readeval`, systems via `paq_efficiency`); new builds = BM25-OCR + 2nd-reader.
- **FORK to human (scope/spend allocation under constrained Claude spend):** next Fable build → chase (corrected X0→N2) vs deliverable (Track-B baselines) vs both vs conclude-the-chase (paper-only). GPU idle, lock free, sealed pin UNTOUCHED.

### 2026-07-19 · ORCHESTRATOR · AUTONOMOUS FINALIZE (human asleep, "automate the remaining research")
- Mode: no questions to human; route decision-forks to Sol/codex(off-meter)/Fable; durable state throughout; **HARD GUARDRAIL — do NOT fire the sealed one-touch autonomously** (irreversible one-shot; arm it + leave for human's morning go). Both off-meter reviews = FINALIZE, defer the X0/N2 probe.
- RESOLVED this session: (1) **ColQwen2 loader defect** (custom_text_proj LoRA delta was ZERO) — patched + re-scored: **immaterial** (fixed vs broken gold-recall +0.0051, 94.7% selection overlap, rf_corr 0.3282 vs 0.3284) → **headline SURVIVES: paqkv−ColQwen2(corrected) = +0.0771 [doc-cluster LB95 +0.0396]** (`paq_colqwen_corrected_beat.json`, commit 3c58af9). Paper MUST use `colqwen_loader_fix.load_colqwen_fixed` for all final/sealed numbers. (2) **CAPS** recovered rows → complete 444/444, missingness gone → **paqkv−CAPS +0.0481 [LB95 +0.0091]**, renamed "training-free CAPS-style expert-head control" (commit 4336341).
- BASELINE SCORECARD (mmlongdoc DEV, corrected-loader, doc-cluster LB95): headline vs ColQwen2 **+0.077 [+0.040]** · BM25 **+0.193 [+0.152]** · CAPS **+0.048 [+0.009] thin** · systems=re-measuring.
- IN FLIGHT / QUEUE: [Fable] systems re-measure on the REAL PAQ-KV path (`scripts/paq_systems_paqkv.py`; Sol #1 — old paq_efficiency.py timed the wrong PAQ) → I GPU-run on report. THEN [Fable] sealed-test harness build → DEV-dry-run → ARM (held). Off-meter Sol sign-off on the assembled corrected results. REMAINING robustness (queued, need GPU/OCR, may defer to morning): budget sweep 1/2/10% (needs ColQwen2 re-reads at other budgets) + BM25 OCR-all recall check (Sol #6). Paper: fold corrected numbers + simplicity(not-speed) reframe.
- GPU idle between jobs, lock self-clearing w/ timeouts, sealed pin `paqb_fresh_pin.json` UNTOUCHED/chmod-444. HEAD 4336341.

### 2026-07-18 · ORCHESTRATOR · human = DELIVERABLE-FIRST + keep 1 probe → Track-B core baseline set COMPLETE
- Human decisions: (A) Sol-corrected ladder, deliverable-first + keep the corrected-X0 probe as fast-follow; (B) 2nd-reader = SKIP/DEFER the 32B (66GB/6.5hr/memory-tight) — prefer a non-Qwen reader later.
- Fable built + froze (chmod444) + CPU-selftested `scripts/paq_bm25_baseline.py` + `scripts/paq_reader2_generality.py` (orchestrator ran all GPU/git). BASELINE SCORECARD (mmlongdoc, doc-cluster LB95, PROVISIONAL pending final off-meter review):
  - **BM25** `PAQKV_BEATS_BM25`: paqkv 0.4042 vs 0.2109, +0.193 [LB95 +0.152], 444q. HYBRID text (MMLongBench channel 2098pp + tesseract OCR 788pp; 0 all-zero-q → not a strawman). Commit da89d91.
  - **CAPS** `PAQKV_BEATS_CAPS_THIN`: paqkv 0.4003 vs paq_t 0.3538, +0.047 [LB95 +0.008 THIN], n=425 (CPU from cached rows). Caveats: paq_t is CV-selected (generous CAPS); 19q missing → missingness sensitivity + review needed. Commit 8fa4f4c.
  - **systems** (`paq_efficiency.json`, 16 docs/106q): PAQ 0 params/0 index/single-model, per-q 1.148s / 0.87 q-s / 60GB VRAM; ColQwen2 2.246B params+index, 1.076s / 0.93 q-s / 24GB; full 15.8s / 0.06 q-s. **HONEST: PAQ is NOT faster than ColQwen2 (~7% slower, 2.5× VRAM); both ~14× > full.** → efficiency arg = SIMPLICITY (training-free+index-free+single-model beats a 2.2B trained retriever at comparable latency), NOT speed. Reframe paper to accuracy-beat + simplicity + reversibility. (ColQwen2 load needs OFFLINE=0+XET=0+IPv4 — fixed after an offline-mode crash.)
- reader2 mechanism validated (select reproduces cached 444/444; 8B chunked-prefill identity PASS) but 32B decode SKIPPED per human; selections+identity banked.
- NEXT: dispatch Track-A corrected X0 (kept probe: read-mode tax = oracle−mask-gold + soft-λ N2 screen, CI-gated, Fable build) → then final batched off-meter review of the assembled paper → sealed-harness build (RUN held). GPU idle, lock free, sealed UNTOUCHED.

### 2026-07-19 (morning finalize) · ORCHESTRATOR · DEV dry-run gate REPRODUCED -> harness ARMED; paper corrections committed
- Full `--dev-validate` on the sealed harness (`scripts/paq_sealed_final.py`) REPRODUCED all three frozen windows: paqkv 0.4046 in [.394,.414], rf(CORRECTED ColQwen2) 0.3284 in [.318,.338], beat +0.0762 [doc-cluster LB95 +0.0391] in [.06,.09]; 80 docs / 444 q, 0 skip, adversarial-robust -> DEV VERDICT MANDATE_CONFIRMED (`research/paq_sealed_final_dev_verdict.json`). The SEALED code paths reproduce the known DEV numbers exactly -> harness is ARMED. (limit-8 smoke first ran clean end-to-end; retro's #1 uncertainty retired.)
- NB tiny provenance note: fresh full-run gives paqkv 0.4046 / rf 0.3284 / beat +0.0762 [LB95 +0.0391]; the paper currently cites the corrected-beat.json hybrid (cached-410 + reread-34) numbers 0.4042 / 0.3282 / +0.0771 [+0.0396]. Both in-window, round-identical to reported precision; pick ONE canonical DEV computation at final assembly (recommend the sealed-harness full-fresh run for provenance) -> route to Sol sign-off.
- Paper (BASED-PAQ-paper `f21efe9`): corrected-loader headline (+0.077 [LB95 +0.040]); Methods-Integrity loader-defect paragraph (custom_text_proj LoRA zeroed by peft key-remap; VERIFIED IMMATERIAL: gold-recall +0.005, selection Jaccard 0.947, rf net -0.0002); honest systems section (NO speed win: ~2.25x slower / ~730x heavier than ColQwen2, ~11x faster than full-context; win = 0-trained-params + no-index + one-model + reversibility); BM25 +0.193 / CAPS-style-control +0.048 / budget-robustness folded in. Compiles clean. FLAGS: body ~8pp (> AAAI 7pp technical limit) -> ~1pp trim needed; results figure needs regen from corrected JSON (sub-visual delta) + sealed-result line pending.
- HELD FOR HUMAN: FRAMING decision (submit scoped mmlongdoc paper vs re-scope) -- presenting now; sealed one-touch (ARMED, human-auth-only, `RUN THE SEALED MMLONGDOC FINAL ONCE`). GPU idle, lock free, sealed pin `paqb_fresh_pin.json` UNTOUCHED + chmod-444.

### 2026-07-19 (finalize) · ORCHESTRATOR · Pre-sealed Sol sign-off = ADJUST (NOT GO); real OOM-contamination bug found + power risk quantified -> human decision
- Off-meter Sol (gpt-5.6-sol-xhigh) reviewed the FROZEN CONFIG before the irreversible one-shot. Verdict = ADJUST. Archived research/reviews/paq_sealed_signoff_2026-07-19/.
- CONFIRMED REAL BUG (Sol #5): scripts/paqc_spike.py `restricted_decode` crops the shared cache (`past.crop(ctx_end)`) ONLY on the success path, NOT in a `finally` (unlike `preview_tok_scores` which DOES). A decode-OOM propagates out with partial appended KV; the caller (phase_paqkv) catches it, records a skip, and CONTINUES to the next query with the CONTAMINATED cache -> silent wrong answers downstream. DEV had 0 OOMs so DEV numbers UNAFFECTED, but the sealed set is unprotected. Fix = wrap decode in try/finally.
- Other Sol must-fix: verdict bar should require (n_skip==0 OR adversarial LB95>0) as binding (guards biased-subset false-confirm after differential OOMs); blind non-scoring preflight (counts/schema/image-readability/token-envelope) before any forward; make GPU-lock contention FATAL (currently only warns); run-manifest binding + record actual tokens both arms ("matched 5%" is cross-granularity 5%-blocks vs 5%-pages); corrected ColQwen2 loader loads unpinned online ID + globs first snapshot (pin/record revision). All -> re-freeze meta + re-run full 80-doc DEV reproduction.
- POWER (Sol #3, the key NEW disclosure): resampling 80 DEV clusters -> 45 docs: at true +0.076 ~14-15% fail-to-confirm; at winner's-curse-discounted +0.060 ~31-35%; at +0.050 ~46-50%. The 244<250 shortfall adds only ~1.2% SE; 45 clusters + winner's curse dominate. A budget sweep / 2nd reader does NOT add power for this endpoint; only MORE held-out docs would (benchmark ~exhausted: 80 DEV + 45 sealed of ~135 -> expanding infeasible).
- DECISION surfaced to human (their irreversible one-shot; Sol materially changed the picture): harden+fire the 45-doc sealed (accept ~15-35% type-II) vs submit as dev-pin evidence (sealed reserved, avoid the risk). Hardening NOT started (touches frozen components; partly moot under dev-pin choice). GPU idle, lock free, sealed pin UNTOUCHED + chmod-444.

### 2026-07-19 (finalize) · ORCHESTRATOR · Sealed harness HARDENED (3 rounds); Sol GO on all validity items; human = FIRE NOW (override item-6 maximalism)
- Human decision (2026-07-19): SUBMIT + HARDEN & FIRE the sealed one-shot. Hardened the harness over 3 rounds, off-meter Sol (non-MAX) reviewing each:
  - R1 66ec161: restricted_decode crops shared cache in `finally` (THE OOM-contamination bug); binding verdict bar (complete-case LB95>0 AND (0-skip OR adversarial>0)); blind preflight; FATAL lock contention; provenance manifest. Sol: OOM + lock RESOLVED.
  - R2 787b6f3: bar-string/docstring; preflight completeness (pin-sha bind, full schema, unique ids, ALL images decode); manifest binding + fixed DEV key + ACTUAL model revisions (refs/main) + colpali version. Sol round-3: 5/6 RESOLVED.
  - R3 93a1d9d: preflight ENFORCES exactly-one-cached-snapshot == refs/main for the 3 ColQwen/reader models (glob(snapshots)[0] provably == loaded revision). Sol round-4: STILL-ADJUST only on the hyper-theoretical mid-load `main`-advance race for a year-stable published model.
- MAX MODE: found + fixed the real cause — `~/.cursor/cli-config.json` `maxMode:true` (global toggle, model-name-independent) forced MAX on all cursor-agent calls incl. today's Sol; set false (both places), permanent memory rule. All Sol rounds ≥R3-review ran non-MAX.
- **HUMAN CALL on the residual item 6**: presented (i) cheap detect-and-abort, (ii) fire-now, (iii) hard-pin the frozen loader → **chose (ii) FIRE NOW**: all validity items resolved; the residual is a nil-probability revision race on a >1yr-stable model; the frozen comparator loader (entangled implicit base-model load + shared by other scripts) is NOT edited. Sol reviews archived research/reviews/paq_sealed_signoff_2026-07-19/.
- NEXT: full 80-doc DEV re-reproduction on round-3 code (b174v71zc, running) → on reproduce, hand the human the sealed one-touch command (interactive TTY). HEAD 93a1d9d; GPU busy (re-reproduction); sealed pin UNTOUCHED + chmod-444 (sha 1def7439).

### 2026-07-19 (finalize COMPLETE) · ORCHESTRATOR · Paper SUBMISSION-READY; mandate met + confirmed out-of-sample
- Sealed one-touch (human) -> MANDATE_CONFIRMED (45 mmlongdoc docs/244q: paqkv 0.3957 vs ColQwen2 0.3202 = +0.0755 [doc-cluster LB95 +0.0290], 0 skip, adversarial-robust; commit 5eff2f3, sealed pin 1def7439 UNTOUCHED).
- Paper (BASED-PAQ-paper HEAD fb4c2a8): sealed result folded (out-of-sample confirmation) + all corrections (corrected ColQwen2 loader headline +0.077 [LB95+0.040]; honest systems = NO speed win, ~2.25x slower/~730x state/~11x-vs-full + the 1.99s excluded-reconstruction disclosure; BM25 +0.193 / CAPS-style +0.048-thin / budget baselines) + Sol final sign-off's 8 honesty/scope fixes (DEV-vs-sealed cohort scoping, evidence-status, loader scope, BM25 coverage, CAPS qualify, systems exclusion, method precision, number consistency) + Sol 12-point ~2pp trim (via off-meter codex, verified). Body now <=6pp (References p6, 12->10pp total). Sol trim re-check = TRIM-CLEAN (submission-ready). Compiles clean, 0 undefined refs, all numbers/caveats intact, over-claims gone.
- Off-meter reviews (non-MAX; MAX mode disabled at config: maxMode=false) archived research/reviews/paq_sealed_signoff_2026-07-19/ (sealed-config ADJUST->hardened; round3/round4; paper NEEDS-FIXES->applied; trim CLEAN).
- REMAINING = the human's actions only: remove the local XeTeX build shim for the official pdflatex build (documented in paq_aaai.tex header) + SUBMIT. Everything committed locally, UNPUSHED. GPU idle, lock free, sealed pin UNTOUCHED. Mandate MET.

### 2026-07-22 · ORCHESTRATOR · Finalize retro + NEW-MISSION handoff (second-VLM question) written
- Retro of the finalize session: retro/RETRO_2026-07-22_finalize_complete.md (mandate MET + out-of-sample confirmed; paper submission-ready + pushed; MAX mode fixed permanently).
- New self-contained handoff: research/HANDOFF_PROMPT_2026-07-22_second_vlm.md. MISSION: decide whether the paper needs a SECOND VLM (single-Qwen3-VL-8B-reader is the top reviewer attack), then implement cheaply/honestly if warranted. KEY: paq_reader2_generality.py (--reader-parameterized 2nd-reader harness) + banked selections already exist; OpenGVLab/InternVL3_5-8B-HF is CACHED (non-Qwen, 8B, cross-family = cheaper AND stronger than the deferred Qwen3-VL-32B); Qwen2.5-VL-7B cached (same-family control). Decision-first (framing A transfer-control vs B full-port), off-meter red-team, route go/no-go to human. Guardrails: DO NOT touch the sealed pin / re-open the confirmed result; second-VLM = DEV-pin generality control; NON-MAX; economize.
- State unchanged: mandate MET, paper @ acbueff/based-paq 5f33759, research @ acbueff/BASED 2364337, both pushed; GPU idle, lock free, sealed pin UNTOUCHED.

### 2026-07-23 · ORCHESTRATOR · SECOND-VLM enhancement: InternVL NULL (verified) + Qwen2.5-VL full run in flight; retro+handoff; human disconnecting
- Mandate MET + confirmed; paper submission-ready. This session = the bounded second-VLM question (handoff 2026-07-22). Decision note + Sol red-team → human chose Option C (true cross-family full-method). Framing B = reader does its OWN scoring+selection+masked decode (NOT banked-8B selection-transfer).
- **InternVL3.5-8B (true cross-family) = verified GENUINE NEGATIVE**: paqkv_iv 0.188 vs colqwen_iv 0.254, doc-cluster LB95 −0.067 [−0.106,−0.029], READER2_NO_TRANSFER (444/444, 0 skip). codex GENUINE-NEGATIVE on all 5 + CPU sparse-mask audit exact. Finding: method needs the reader's OWN attention to be a good below-page retriever (8B has it, InternVL lacks) → confirms (doesn't blunt) the single-reader limitation. 8B sealed beat UNTOUCHED.
- **Qwen2.5-VL-7B (same Qwen-VL family) = FULL RUN IN FLIGHT** (nohup ~00:20, resume-safe). Reuses paqc_spike M-RoPE verbatim. Caught+fixed pre-run: (a) 262K contexts over the 128K limit (processor ignores max_pixels) → image PRE-RESIZE to ~52K; (b) single_eq_vanilla fail = benign generate fastpath-kernel artifact → teacher-forced audit MASK_FAITHFUL (max|Δlogit|=0) → identity gate switched to mask_faithful (the 8B criterion). Identity PASS, freeze chmod-444, smoke clean (early hint paqkv≈wins vs colqwen but 2 docs = n.s.).
- **codex leash:** introduced a real comparator tile-match bug (fixed) + edited paq_figs.py out-of-scope TWICE (reverted both). Always git status + revise codex diffs.
- Retro `retro/RETRO_2026-07-23_second_vlm.md`; morning handoff `research/HANDOFF_PROMPT_2026-07-23_second_vlm_morning.md` (poll the run → --verdict → off-meter verify → bring human the paper-strategy fork). Dedicated doc holds everything; NO manuscript edit pending human GO. Sealed pin UNTOUCHED. Pushing both new commits to acbueff/BASED per human request.
