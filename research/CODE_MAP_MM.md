# CODE MAP — BASED-MM experiment modules (built 2026-07-10)

*Where the code for every research direction lives, what each file certifies on CPU, and what
remains gated. Companion to `ACTION_QUEUE_MM.md` (dispatch index) and
`mm_probe_bars_DRAFT.json` (pre-registered DRAFT bars). All modules live in `scripts/`, import
the shared `mm_common.py`, and expose a deterministic `--selftest` CLI.*

**One-command validation (CPU, ~80 s, polite to a live GPU job):**
```
cd BASED/scripts && /home/andbu/miniconda3/envs/ml/bin/python test_mm_cpu.py
```
Green = the CPU contract below holds. It says NOTHING about GPU extractors or real-data
loaders — those are dispatch-time, human-gated (`ORCHESTRATION.md §0`). Status 2026-07-10:
**12/12 modules pass.**

## The modules

| File | Direction (doc §) | AQ | CPU-certified (selftests) | Gated at dispatch |
|---|---|---|---|---|
| `mm_common.py` | shared utils | — | paired bootstrap / exact McNemar / tie-averaged Spearman (see note 3) / Mann-Whitney AUC / event fixtures / selftest harness (thread-capped) | — |
| `tallyflow.py` | **M1 TALLYFLOW** (novel §2.1) | AQ-6 | RFF kernel approx @D=8192; EXACT ungated additivity (the §2.1.2 theorem); the doc's §2.1.3 worked example (ĉ=3); novelty-gate dedup halves double-counts; time-code enumeration channel; all 5 losses + ψ_η training path. `--collision-probe` runs the synthetic AQ-6 end-to-end | `extract_clip_embeddings()` — real CLAP/SigLIP embeddings (~0.5 GPU-day) |
| `exhaust_set.py` | **M2 EXHAUST-SET** (novel §2.2) | AQ-7 | gIoU-1D + exact Poisson-binomial DP; the EXACT augmented-Hungarian asymmetric loss; β-from-precision-budget discipline; optimization-capacity certificate (recall 0.94/prec 0.88 fixed-data); asymmetry dial end-to-end; FiLM wrong-query collapse; count calibration + variance abstention. **Read the header's fixture-limit note** (from-scratch held-out generalization is measured-unreachable at CPU scale; the AQ-7 GPU probe certifies it on frozen-backbone features) | `extract_window_features_qwen_omni()` (frozen Omni-3B window features, ~1 GPU-day) |
| `scout_scanner.py` | **M3 SCOUT** (novel §2.3) | after AQ-3/G1 | O(T) gated-SSM with query-FiLM'd selectivity; the doc's literal student gate PASSES on the smooth attention-mass fixture (held-out Spearman 0.889 ≥ 0.8); per-class conditioning + trained wrong-query margin; length extrapolation ρ 0.905 at 4× training length | `extract_teacher_head_mass()` (real head-mass labels from the G1 teacher) |
| `av_arbiter.py` | **M4 AV-ARBITER** (novel §2.4) | AQ-11a | facility-location submodularity spot-checks; cost-scaled greedy ≥ guarantee vs brute force; emergent cross-modal redundancy (synchronized AV pays once); `oracle_allocation_probe()` harness + kill logic; wrong-query selection shift | `run_cgav_probe_gpu()` (100 CG-AV items, frozen Omni-3B) |
| `prism_probe.py` | **M5 PRISM probe** (novel §2.5.3 + deep §3-D5) | AQ-12 | layerwise ridge/classifier probes recover planted F0/speaker/emotion layers; 1 Hz pooling; D5 caption-augmentation scaffold + gap-closure verdict | `load_encoder_features()` (one frozen-encoder pass over AudioMarathon, then all-CPU) |
| `forge_compose.py` | **M6 FORGE** (novel §2.6) | feeds AQ-2/6/7 | machine-exact gold (counts/timestamps/prefix subtotals/strata); splice-additivity of gold; confusability dial; UCB1 learning-progress bandit + entropy floor + capped adversarial mix; prefix/splice losses; boundary-artifact discriminator | `load_clip_bank()` (UnAV-100/DESED/AudioSet-Strong); `render_plan()` builds ffmpeg commands, execution at dispatch |
| `earshot_voi.py` | **M7 EARSHOT** (novel §2.7) | AQ-11b | exact answer-KL VOI; the relevance≠VOI dissociation case (relevant-but-redundant vs peripheral-but-flipping); budget curve + ceiling gate (top-VOI 20% ≥ 90%); fold-into-D2 check; ridge critic learns oracle VOI | `run_oracle_voi_probe()` real passes (50 items × 20 segments) |
| `iceberg_cache.py` | **M8 ICEBERG core** (cache §4.1–4.3) | M8 MVP | modality-pure paging (bitwise-identical under chunked appends — the losslessness claim); Quest bound property + the doc's d=2 example; **100%-budget ≡ full attention** (the acceptance test); §4.2.1 missed-mass bound; stratified-SNIS hybrid unbiasedness + coverage (the bark example); §4.2.3 adaptive cross-modal budgets (+ tail fit); AV-sync pairing; snapshot/rollback; baseline policies (random/sink+window/ReKV-mean) + `evict_snapkv_lite` | `IcebergHFAdapter` — the transformers-v5 CacheLayerMixin wiring (week-1 build, cache doc §5) |
| `iceberg_probes.py` | **M8 P2/P3/P4** (cache §4.6) | AQ-9/10 | P2 oracle budget curves + competence screen + dispersion signature (needle vs dispersed detected); P3 mean-key sinc attenuation matches the analytic curve (ρ≥0.95) + pure-vs-mixed bound tightness; P4 recallable-beats-evicted on disjoint-evidence Q2 | real cached-prefill attention (from `mm_census` extractor); AudioMarathon RACE wiring for P4 |
| `mm_census.py` | **M8-P1 census + shared G1 gate** (cache §4.6-P1, §2.4; deep §3-D2/D3) | AQ-8 + AQ-3 | top-x% concentration curves + the P1 kill-condition evaluator; null-question calibration removes planted sinks; ρ₀.₅ retrieval-head fraction; wrong-query content-salience verdict (the F36/O13 trap); `g1_head_existence_gate` (AUC ≥ 0.75 / wrong-q ≤ 0.55) | `extract_attn_qwen_omni()` — EAGER two-pass (sdpa returns None attentions — the O13 trap), Thinker-only |
| `query_keep.py` | **D2 QUERY-KEEP** (deep §3-D2) | D2 (after G1) | retention policy = top-head span keeps + Frame floor (per-bin coverage guarantee) + neighbor preservation, exact budget accounting; keeps gold ≫ Frame ≫ random on planted scores; wrong-query retention collapse (validity check); Pareto table with the D2 bar quantity | `run_audiomarathon_kvpress_eval()` (kvpress arms on AudioMarathon) |
| `test_mm_cpu.py` | aggregate runner | — | runs every module's `--selftest`, prints the table, exit 0 iff all pass | — |

## How code, bars, and actions connect

1. **Dispatching a probe** (orchestrator): find the action in `ACTION_QUEUE_MM.md` → its DRAFT
   bar block in `mm_probe_bars_DRAFT.json` (split → freeze per protocol: git + chmod 444 +
   sha256 pin + Fable/cross-family review) → the module's gated function in this map is the
   GPU/data half to build-and-run at dispatch. CPU cores are DONE and tested — do not rebuild
   them; extend the gated stubs only.
2. **Interfaces between modules** (deliberately thin, all via plain arrays):
   `mm_census.retrieval_head_fraction()["sorted_heads"]` → `query_keep.retention_policy(top_head_ids=…)`
   and → `scout_scanner.extract_teacher_head_mass(head_ids=…)`; `forge_compose.compose()` plans
   → training data for `tallyflow`/`exhaust_set` (M1/M2) and needle streams for `mm_census`;
   `exhaust_set.SlotHead` outputs (p, t, e) → `tallyflow` events (M2→M1 composition, novel §3);
   `iceberg_probes` consumes `iceberg_cache.IcebergStore` everywhere.
3. **Metric footgun (measured, fixed 2026-07-10):** `mm_common.spearman_corr` is tie-averaged
   (fractional ranks). Heavy-tie targets (sparse span counts) cap even a perfect ranker at
   ~0.7 — for those use set-recovery metrics (`scout_scanner.eval_hot_metrics`), never raw
   Spearman. The doc's Spearman gates apply to CONTINUOUS teacher masses.
4. **Fixture-limit honesty (measured):** from-scratch DETR-style generalization
   (`exhaust_set` e3 debug) and from-scratch sparse-event detection (`scout_scanner` notes)
   are out of CPU-scale reach; the fixtures certify optimization capacity + mechanism
   properties, and the corresponding GENERALIZATION claims are certified at GPU dispatch on
   frozen-backbone features. Both module headers carry the measured numbers.
5. **Politeness contract:** every selftest caps torch threads (mm_common.POLITE_THREADS=4) —
   safe to run while a GPU job is decoding video on this box.
