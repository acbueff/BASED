# BASED-MM de-risk pair — results + reframed fork (2026-07-12)

*The two ~free, human-approved de-risk probes from the METHOD-WIN mandate handoff (§3.0). Purpose: AIM
the hunt before any GPU spend on a re-scoped method. Orchestrator: Opus 4.8. This note is the durable
record (the prior 8-lens assessment `tasks/whjcgo7s2.output` evaporated — do not let that happen again).*

**Bottom line:** the two de-risks converge on ONE conclusion. (1) The cross-family THESIS red-team
(GPT-5.6-Sol + GPT-5.3-codex, two non-Claude families) broke the all-Claude loop: the D1 "≤9B production
wall" is **confounded / unproven** as stated, **scale-unlock is a dead primary bet** (hard numbers), and
the mandate-compatible shot is a **reframe from GENERATION to DISCRIMINATION / option-scoring** on a
long-video **multiple-choice** benchmark with an **audio-capable** base + **hypothesis-conditioned
audio-visual relational retrieval (temporal joins)** — which is the team's OWN M8/LVOmniBench lane,
independently re-derived by a non-Claude family (strong validation), NOT the "unclaimed AV-cache slot"
(in fact crowded). (2) The M1-alive frozen-feature probe gives a clean SPLIT that CONFIRMS the red-team's
localization: the static per-segment feature M1 reads carries NO linear present/absent signal
(visual_mean AUC **0.525**, chance → M1-as-specified DEAD), but the query-conditioned contextualized
summary DOES (last-token AUC **0.884**, wrong-q gap **0.491** → genuine, not a timestamp artifact). So the
D1 counting wall is **post-representational** (the model knows per-window present/absent at 0.88; it fails
to PRODUCE the count) — and the live mechanism is **query-conditioned discriminative scoring**, not static
aggregation and not counting. Everything points to §4-A.

---
## 1. De-risk #2 — cross-family THESIS red-team (GPU-free). The loop-break.
Commissioned via cursor-agent from an isolated dir; both models self-ID-verified non-Claude (Sol: "GPT-5.6
Sol, OpenAI"). Full outputs: `scratchpad/redteam_sol.out`, `scratchpad/redteam_codex.out`. Brief:
`scratchpad/thesis_redteam_brief.md`.

**Both families independently converged on:**

**(a) The D1 "production wall" is CONFOUNDED — unproven as a general claim.**
- *codex (calibration/operating-point):* the recall↔false-emission coupling across 5 checkpoints is the
  textbook signature of a single scalar **bias/temperature** moving over an otherwise-fixed score
  function — an operating-point effect, NOT proof of inseparability. LoRA at low rank/short tuning
  commonly moves a few dominant directions ≈ global logit shifts. Cites Guo 2017 (calibration), Lin 2017
  (focal), Elkan-Noto 2008 (PU). "You measured the wrong knob."
- *Sol (input-observability + OOD):* **Qwen2.5-VL does not ingest a soundtrack** (audio is the separate
  Qwen2.5-Omni arch). For acoustically-defined events the audio-blind model was asked to discriminate
  labels ABSENT from its input; the same-video hard-negative both show the dog, only the missing audio
  distinguishes bark/no-bark; "oracle passes" ≠ "perceived" (visual correlate co-occurs with the label).
  12-frame budget compounds it for visual events (onset/offset/cycles). Cites UnAV-100 CVPR23 (precise
  boundaries, high agreement → not mainly annotation noise), POPE (binary to dodge extraction confounds),
  Visual Contrastive Decoding (decoding alters emit/abstain w/o scale).
- **The shared cheap fix (no training):** score `s = logP(present) − logP(absent)` under CONSTRAINED
  decoding on every paired pos/same-video-neg window; partial ROC at FPR≤0.15, pairwise AUC, Platt/
  isotonic calibration on DEV, evaluate once on the pinned set; a per-event-bias-only control; then
  **repeat with audio** (Omni / frozen audio encoder) and ablate. If a threshold sweep reaches the
  (recall≥0.58, FPR<0.15) corner → the wall was a mis-set decision rule.

  **Our check (this note, §3): for the SPECIFIC pinned 505 the audio confound is MINOR** (~5–17%, and the
  17% is a generous keyword upper bound inflated by "yellow"→yell etc.; the 505 is free-form sports/
  visual QA, not UnAV "dog barking"). So Sol's audio critique is directionally right about the D1 *task
  design* but overstated for *this eval*. The calibration/"generation≠discrimination" critique (codex)
  applies in full and is the sharper one for the 505.

**(b) Scale-unlock (bet ii) is a DEAD primary bet.** Sol's task-relevant numbers:
- EC-Bench: Qwen3-VL 8B→32B counting 11.41→14.27%, enumeration FALLS 19.49→16.00% (human ~83%).
- SVCBench: Qwen3-VL-8B BEATS 30B overall (31.0 vs 27.0 GPA); periodic-event counting 0.0→2.5 (human 93.2).
- VidNum-1.4K: InternVL3 8B→78B, instance-tracking level STAGNANT; overall CoT 41.91→46.41%.
- Text enumeration: Llama 3B→70B .10→.24, smooth not threshold. ROPE (NeurIPS24): larger LLaVA fixes
  single- but not multi-object hallucination (≈ exhaustive enum). → at most ONE controlled scale pilot
  with a PRE-REGISTERED paired-event-AUC + exact-count bar; never aggregate Video-MME.

**(c) M1 aggregation — directionally sound, but three sharp caveats.**
- NOT novel per se: "local score + additive/temporal-density memory" is RepNet (CVPR20), TransRAC
  (CVPR22), ActionFormer, DETR set-prediction. Defensible novelty must be elsewhere.
- **linear-probe-AUC is NECESSARY-not-SUFFICIENT** (both families). `count=μ([0,T])` is
  correct-by-construction only if the measure puts unit mass per true event & zero else — the whole
  unsolved problem (occupancy integrates DURATION not COUNT; overlapping windows duplicate long events;
  small FPRs accumulate over hundreds of windows). A high AUC licenses only "some local signal exists,"
  NOT exact counting or a panel win. The real gate: leave-video AND leave-event-class AUPRC, partial ROC
  at low FPR, false-events/hour, event-level AP after clustering, then exact-count. PR>ROC under rare-event
  imbalance (Saito-Rehmsmeier 2015). Probes overstate usable info (Alain-Bengio 2016, Hewitt-Liang 2019,
  Elazar TACL21). → an ALIVE probe verdict greenlights the NEXT cheap M1 gate (AQ-6: event-AP@fixed-FPR +
  count-MAE + dedup), NOT a build.
- For AUDIO events M1 must start from an audio-complete encoder (Omni/CLAP), not Qwen2.5-VL.

**(d) The "unclaimed joint-AV KV-cache RETRIEVAL slot" (handoff §2-iii, "verified 2026-07-09") is NOT
unclaimed — and the team's OWN doc already knew this.** Sol names video-SALMONN S (streaming AV memory +
prompt-dependent retrieval), OmniZip (audio-guided AV token retention), StreamKV/ReKV/LiveVLM/MuKV.
CRUCIALLY, the team's own `cache_then_search_multimodal_longcontext_2026-07-10.md` (M8 ICEBERG) ALREADY
lists StreamingVLM / video-SALMONN S / OmniZip as prior art AND already names **LVOmniBench** as its
"Headline AV cell" with the SAME numbers Sol independently cited (Qwen3-Omni-30B 35.8%; +Gemini 3 Pro
65.8%; 1,014 Q / 275 videos / avg 34.5 min, ungated on HF). So: (i) the handoff's "unclaimed (verified
2026-07-09)" line is STALE/over-claimed — the neighborhood is crowded; (ii) but the M8 doc already scoped
the DEFENSIBLE narrow novelty — **query-time RETRIEVAL from an AV KV cache ("recallable-vs-evicted") vs
the forward-only eviction of the crowd** — which is essentially Sol's "hypothesis-conditioned relational
temporal-join" novelty. **The headline is CONVERGENCE, not contradiction:** an independent non-Claude
family, reasoning fresh, re-derived the team's own M8/LVOmniBench cell AND its defensible-novelty framing.
That is exactly the all-Claude-loop-break we wanted — and it lands ON the program's existing kill-safe
measurement-first lane, not away from it.

**(e) The best mandate-compatible shot (both converge): DISCRIMINATION / option-scoring, not generation.**
- *Reframe:* long-video **multiple-choice** benchmarks — production is trivial (one option token, so the
  production wall is deliberately removed) and evidence is dispersed / non-lexical (so retrieval can't
  saturate). Both families proposed this independently.
- *Sol's concrete cell:* **LVOmniBench** (1,014 manual MC Qs over 10–90 min videos, joint-AV required;
  Qwen2.5-Omni-7B 32.0%, Qwen3-Omni-30B 35.8% → huge headroom) + **Qwen2.5-Omni-7B** reader (hears audio)
  + a **hypothesis-conditioned audio-visual temporal-JOIN** retriever (segment on shot+audio boundaries;
  per Q-A hypothesis retrieve audio & visual candidates; a timestamped RELATIONAL join — same-time
  conjunction / before-after / overlap / repeated co-occurrence — before top-k; feed only joined clips +
  timestamps to Omni; score options with constrained logits), trained on **FLARE** (274,933 queries,
  filtered so retrieval fails under either modality alone but succeeds jointly). Beats each panel member:
  BM25/caption omit off-screen non-speech; dense collapses conjunctions to one score; reranker can't
  recover clips absent from candidate-gen; IRCoT binds audio+visual clues from WRONG times (the join
  enforces co-occurrence); 7B full-context can't hold 10–90 min of high-rate AV. Priors that targeted
  retrieval > scale: Video-RAG (+2.1 LongVideoBench, +8 Video-MME on 7B), AV-Reasoner (grounding lifts 7B
  AV counting). **Defensible novelty = hard-bimodal, hypothesis-conditioned RELATIONAL retrieval with
  explicit temporal joins, evaluated vs modality-COMPLETE retrieval baselines.**
- *codex's variant:* Video-MME long/temporal subsets; frozen encoder + AV event memory + option scoring
  by integral evidence accumulation (query/option-conditioned kernels) + deterministic aggregation.

*Provenance caveat:* every benchmark number / arch claim above is the red-team's; some are flagged
"from prior memory — verify exact subset defs" by the models. Verify LVOmniBench/FLARE/SVCBench/VidNum
specifics before any positioning sentence (several are recent-preprint citations).

---
## 2. De-risk #1 — M1-alive frozen-feature separability probe (GPU). SPLIT RESULT.
Frozen bar: `research/m1_alive_frozen_meta.json` (chmod 444, sha-pinned). Code: `scripts/m1_alive_probe.py`
(8/8 CPU self-tests; GPU smoke clean; image_token_id=151655, 0 no-visual). Extraction: 505 rows → 480
triples → 1246 windows, 1230 decoded (16 link-rot), **470 full triples kept across 92 videos**, all
cache-warm. Design: present(1)=(V, Q_r gold span, ask Q_r); absent(0)=(V, same-video partner Q_o span,
ask Q_r)=the CP-A' decoy; wrong-q=(V, Q_r frames, ask Q_o). Probe = StandardScaler→PCA(≤128)→L2-LogReg,
GROUP-K-fold by video, pooled OOF ROC AUC per layer; controls = permutation null + random-feat + wrong-q.

**The result is a SPLIT that is more informative than either verdict alone:**

**PRIMARY (visual_mean pooling — the static per-segment perceiver feature M1 would read) → `M1_DEAD`.**
best-layer AUC **0.525** (L9; 0.524 at PCA128), FLAT 0.50–0.525 across all 29 layers, BELOW the
permutation-null p95 (0.547) and BELOW the random-feature floor (0.552); wrong-q gap 0.001. Robust to the
PCA bottleneck: **raw-dim (no PCA) L2-logistic is also 0.49–0.52 at every layer.** → the mean-pooled
visual representation carries NO linear query-conditioned present/absent signal. This KILLS M1-TALLYFLOW
as specified (its additive readout over static per-segment perceiver features has nothing linearly
separable to aggregate) — exactly the risk the handoff flagged.

**SECONDARY (last-token pooling — the query-CONTEXTUALIZED, decoder-facing summary) → AUC 0.878** (L18
PCA128; raw-dim rises 0.50→0.60→0.70→0.83→0.87→0.86→0.83 across layers L0→L28). So the frozen model's
QUERY-CONDITIONED FORWARD PASS *does* linearly separate present/absent at ~0.88 — the signal is there,
just computed by query×visual attention, NOT resident in the static per-segment feature. This partially
VINDICATES codex-red-team-#1 ("the info is there; the decoder/operating-point is the wall, you measured
the wrong knob") on the representation side.

**DECIDING CONTROL (pre-registered wrong-query gap on the last-token feature) → GENUINE (bt5p3ffyx).**
present_mp **0.764** vs wrongq_mp **0.273** → **gap 0.491** (bar 0.15), wrongq<0.50, best_auc 0.884
(L19) ≥ null_p95 0.559 + 0.10. Wrong-q windows share present's EXACT frames AND timestamps (a,b) but ask
the partner question, and they read ABSENT → the 0.88 is genuine query×content event detection, NOT a
timestamp/span-position artifact. Frozen-tree verdict on the last-token feature = `M1_ALIVE_DECODER_WALL,
query_conditioned=True`. (The frozen PRIMARY remains visual_mean → DEAD; last-token was the pre-registered
SECONDARY, so this is an honest split, not a primary flip.)

**Read (LOCKED): the D1 counting wall is POST-REPRESENTATIONAL.** The model's per-window
QUERY-CONDITIONED present/absent judgment is strong (0.884 AUC, gap 0.491); the failure is turning that
into a produced COUNT (the recall↔fe coupling). This VINDICATES codex-#1 ("the info is there; the
decoder/operating-point/aggregation is the wall, not perception") and simultaneously KILLS M1-as-specified
(static per-segment aggregation, visual_mean 0.525) while pointing at a per-window **query-conditioned
discriminative** mechanism (cf. HASTE F22/qattn; = the §4-A reframe). BINDING caveat (both red-teams):
0.884 AUC per window ≠ exact-count panel-beat — the gap to exact count over hundreds of windows is the
unsolved unit-mass/dedup/duration/FPR-accumulation problem (Sol §1c); ALIVE greenlights the NEXT cheap
gate (event-AP@fixed-FPR + count-MAE after aggregation), NOT a build. And counting stays a BAD cell for a
panel-beat regardless (O13: retrieval saturates entity-anchored counting; production is hardest here) →
the query-conditioned signal's real value is DISCRIMINATION/option-scoring (§4-A), not counting.
The audio confound (§3, ~5–17%) cannot explain the visual_mean flat-chance result (0.52 across 92 videos).

Full pinned B=200 record run: `research/m1_alive_result.json` (confirmatory; visual_mean primary
verdict unchanged). Prelim JSONs: `_result_prelim.json` (visual_mean), `_result_last_prelim.json` (last).

---
## 3. Modality composition of the pinned 505 (our check on Sol's audio confound)
- Strict UnAV-label match (question stems ⊇ an AUDIO_PRIMARY_LABELS entry): **0/505** — the 505 are
  free-form video-QA (sports-heavy), NOT UnAV-label counts.
- Generous audio-cue keyword scan (whistle/blow/call/applause/cheer/sing/sound/bell/bark/chant/…):
  **88/505 = 17.4% UPPER BOUND**, inflated by false positives ("yell"⊂"yellow", visual-correlated
  whistle/applause/bell-then-count-people). Genuine audio-ONLY counts (sung "Havana", censorship beeps,
  "dog's bark heard", "Jerry!" chant, spoken "fault") ≈ 5%.
- **Read:** the audio-blindness confound is REAL for the D1 *task design* (audio-visual benchmark, audio-
  blind base) but MINOR for *this eval* (~5–17%). It cannot explain a full-set chance AUC; it does mean a
  clean re-run of the discrimination question belongs on an audio-capable base (Omni).

---
## 4. The reframed FORK for the human (a base/benchmark/lane commitment = a human DEC)
The mandate is a method that beats the panel. The de-risk pair reorders the H-3 strategic options:

- **(A) ACTIVATE the existing M8 ICEBERG / LVOmniBench lane (= H-3c), reframed per the cross-family
  sharpening — STRONGEST mandate-compatible bet.** This is NOT a new invention: the team's own
  `cache_then_search_..._2026-07-10.md` already stakes LVOmniBench as the headline AV cell and query-time
  recallable-vs-evicted AV retrieval as the novelty. The de-risk pair's value is (i) an INDEPENDENT
  non-Claude re-derivation of exactly this cell (loop-break passed), and (ii) three sharpenings:
    * frame it as **DISCRIMINATION / option-scoring** (LVOmniBench is MC → production wall removed);
    * make the novelty **hypothesis-conditioned RELATIONAL retrieval with explicit TEMPORAL JOINS**,
      benchmarked vs MODALITY-COMPLETE retrieval baselines (this is what separates it from the
      now-acknowledged crowd: video-SALMONN S / OmniZip / StreamKV are forward-only, no query-time join);
    * base = **Qwen2.5-Omni-7B** (hears audio → dodges the observability confound); optional FLARE-style
      cross-modal training data for the joint retriever.
  Escapes all three walls (production→MC option; retrieval-saturation→non-lexical temporal-join evidence;
  observability→Omni). GATE (cheap, already-built): the AQ-8 M8-P1 AV-attention census + AQ-9 M8-P2
  **oracle budget/join ceiling** probe on ~100 LVOmniBench items (`scripts/iceberg_probes.py`,
  `scripts/mm_census.py`) — an oracle temporal-join must beat the modality-complete panel BEFORE any
  training. RISK: crowded neighborhood → the relational-join framing must carry novelty; VERIFY the
  recent-preprint numbers (LVOmniBench/FLARE/SVCBench/VidNum) before any positioning sentence.
- **(B) FUND M1 on visual counting** — only if the M1-alive probe is ALIVE, and even then the next step
  is the AQ-6 event-AP@FPR + count-MAE + dedup gate (NOT a build), and the panel-beat is LEAST clear here
  (O13: retrieval saturates entity-anchored counting; production is hardest for counting; aggregation
  isn't novel per RepNet/TransRAC/ActionFormer). M1 is better as a COMPONENT of (A)'s event memory than
  as a standalone counting paper.
- **(C) One controlled SCALE pilot** — both families call this weak/dead; do only with a pre-registered
  paired-AUC + exact-count bar. NOT the headline.
- **(D) Reopen D1 as a calibration / constrained-decoding truth-check** (codex+Sol shared ~1 GPU-h test:
  `s=logP(present)−logP(absent)`, partial ROC@FPR≤.15, temp+bias calibration, per-event-bias control).
  Cleanly retires the "wall" claim, but is a BOUNDARY/mechanism result the mandate REFUSES as the
  deliverable. Optional honesty pass; NOT the paper. (The M1-alive probe already answers most of this on
  the representation side without any training.)

**Orchestrator lean:** (A). It is the only option both external families independently endorse, it lands
on the program's existing kill-safe lane, and it is the only cell that plausibly beats the *whole* panel
(the temporal join breaks IRCoT's mis-binding + the reranker's candidate-gen ceiling + full-context's
window limit, all at once). Recommend: (1) human DEC to commit the M8/LVOmniBench lane on Omni-7B with
the relational-join framing; (2) run the already-built AQ-8/AQ-9 oracle-join ceiling probe FIRST
(cheap-kill-first); (3) a prior-art verification pass on the flagged preprints. Use the M1-alive result
below only as the tie-breaker for whether visual-counting M1 survives even as a component.

---
## 5. HUMAN DECISION (2026-07-13) → (A) ACTIVATE the M8 / LVOmniBench lane. Ordered cheap-kill-first plan.
The human chose (A): commit the discrimination + AV-temporal-join lane on Qwen2.5-Omni-7B; run the
AQ-8/AQ-9 oracle-join ceiling probe + a prior-art verification pass BEFORE any training; report a
beat/no-beat before big spend. This is a DEC (new base + benchmark + lane) — assign a spine id at ingest.

**The ordered plan (each step is a cheap kill; do NOT skip to training):**
- **A1. Prior-art verification pass (GPU-free, FIRST — it can kill the novelty before any download/build).**
  Verify from source: (i) LVOmniBench specs + the reported open-model scores (Omni-7B ~32%, Qwen3-Omni-30B
  ~35.8%) and that it is MC + joint-AV-required; (ii) exactly what video-SALMONN S / OmniZip / StreamKV /
  ReKV / LiveVLM / MuKV DO (confirm they are forward-only eviction / retention, NO query-time RELATIONAL
  temporal join) — the defensible novelty is "hard-bimodal, hypothesis-conditioned relational retrieval
  with explicit temporal joins, vs modality-complete baselines"; (iii) FLARE (cross-modal training data)
  and the SVCBench/VidNum scale numbers Sol cited. If the temporal-join novelty is already published → the
  lane rescopes or dies HERE, cheaply. (Cross-family + web; the team's own cache doc + based-wiki are the
  starting digests.)
- **A2. AQ-13(b) data/substrate prep (network/CPU, now unblocked by the DEC) — HF IDs VERIFIED (turnkey):**
  dataset `KD-TAO/LVOmniBench` (275 mp4, 5 cats/21 subclasses, avg 34.5 min; note KD-TAO = the OmniZip
  group, so LVOmniBench + OmniZip + OmniMem share authorship → a natural comparison cluster); model
  `Qwen/Qwen2.5-Omni-7B` (in-tree `from transformers import Qwen2_5OmniForConditionalGeneration`; verify
  the `ml` env's transformers exposes it + the v5 Cache API, cache doc §8.4-5); AudioMarathon (confirm the
  exact HF id at fetch). Force IPv4, offline flags after cache-warm.
- **A3. Build + CPU-test the oracle-join ceiling harness (AQ-8/AQ-9; the M8 GPU/data halves are currently
  gated skeletons in `scripts/iceberg_probes.py` + `scripts/mm_census.py` — wire them real, self-test on
  CPU).** The ceiling probe: on ~100 LVOmniBench items, does an ORACLE temporal-join (gold-time AV
  evidence, relationally joined) beat the modality-complete panel (BM25 + dense + reranker + IRCoT +
  full-context)? oracle ≤ panel + margin → the lane dies before training (the cheap kill).
- **A4. Pre-register + freeze the AQ-8/AQ-9 mini-bar** (git + chmod 444 + sha256; MECE verdict tree;
  wrong-query + modality-complete-baseline controls — the F36/O13 discipline).
- **A5. GPU-SMOKE the full path, then run the ceiling probe** (hold `.haste_gpu.lock`, IPv4, offline,
  detached). NOTE: this is a NEW-direction GPU run beyond the D1-ladder autonomy — it rides on THIS DEC's
  approval of the "~1 GPU-day AQ-8/AQ-9" step; surface the beat/no-beat before any training/panel spend.
- **A6. Report → gate:** oracle-join beats the panel → build the trainable join retriever (FLARE) → the
  real eval. Oracle-join does NOT beat the panel → the lane is a boundary result → back to the human.

**Immediate next action = A1 (prior-art verification), then A2 prep. No GPU until A3 is CPU-green + A4
frozen.**

### A2/A3/A4 EXECUTION LOG (2026-07-13, after the human DEC = A)
- **A2 substrate:** Qwen2.5-Omni-7B downloaded + integrity-verified (21 GB, 5 shards, config loads,
  transformers 5.5.4 exposes `Qwen2_5OmniForConditionalGeneration`+Thinker, `qwen_omni_utils` present).
  LVOmniBench was **GATED** (403; human requested+granted access) → annotations pulled (1,014 items).
- **Real schema (differs from the paper guess):** `correct_option`=LETTER (gold), `answer`=option TEXT,
  options letter-prefixed, `duration` "MM:SS", file=`videos/<video_id>.mp4`, mapping={youtube_id:video_id};
  audio 763/137/114 (speech/music/sound), 9 qtypes, B-enriched answers → blind-majority floor 0.308. The
  loader is bound + locked by a real-schema self-test.
- **A3 harness** `scripts/lvomni_ceiling.py` (12/12 CPU self-tests): tolerant loader; MC parse/score;
  window tiling; **subset pin** (120 items, 40/40/40 by audio, seed 0, 86 videos) →
  `data/lvomnibench/_ceiling_subset_pin.json`; blind-reader closed-book control; stratified report.
- **A4 cross-family bar review (codex, `research/reviews/lvomni_ceiling_bar_review_2026-07-13__codex.md`)
  = BLOCK — folded (this is why we review before freezing):**
  1. *best-of-K oracle is multiplicity-inflated* (1−(1−¼)^K: K=10→0.94) → **REPLACED** with a
     confidence-routed SINGLE-window oracle (`oracle_confidence_routed`, no multiplicity) + fixed global K
     (no duration confound) + `best_of_k_null_rate` for a chance-adjusted supplementary figure.
  2. *H/S bars are noise-scale at N=120/40* → verdict now gates on **paired-bootstrap one-sided lower
     bounds** (`paired_bootstrap_lb`, LB95>0), not point deltas; S has a denominator floor (0.12).
  3. *arms unfaithful / no incumbent* → added a **flat non-relational AV control** (`flat_av_arm`);
     GREENLIGHT now REQUIRES the oracle to beat flat-AV (LB95>0) to justify the temporal-JOIN novelty;
     a small video-SALMONN S incumbent check is required before the build.
  4. *confounds* → **documented as required controls** (implemented at A5): option-order randomization
     (the 0.308 floor is the position-bias tell), OCR/subtitle-mask ablation, strong-ASR + sensitivity,
     win/stride robustness sweep, macro AND distribution-weighted reporting (`stratified_report`).
  New verdict tree: DEAD (instrument / prior-answerable-vs-blind / reader-ceiling) → INDETERMINATE
  (denom-floor) → TEXT_SATURATED → INDETERMINATE_NEEDS_FLAT_AV_AND_INCUMBENT → GREENLIGHT.
- **A5 (implement+smoke) DONE:** Omni-Thinker arms (constrained 4-letter scoring → answer+confidence). GPU
  smoke caught 2 env bugs (ffmpeg-PATH; torchvision video-reader broken) → fixed via pyav-frames +
  ffmpeg-audio bypass → 0 errors. Commit `91a6f94`. **A4-freeze DONE:** `research/lvomni_ceiling_frozen_meta.json`
  (sha-pinned, chmod 444).

### A6 RESULT (2026-07-13) — `DEAD_READER_CEILING` (n=120, 0 errors). The M8/LVOmniBench-on-Omni-7B cell is DEAD.
| arm | acc | note |
|---|---|---|
| uniform (whole video, visual) | **0.358** | naive, no localization |
| oracle (confidence-routed single-window, +audio) | **0.317** | the localizer CEILING — LOWER than uniform |
| blind_reader (text-only, no A/V) | **0.300** | closed-book prior |
| best-of-8 (multiplicity-inflated) | 0.625 | BELOW its null 0.900 → per-window worse-than-random-with-8-tries |
| blind-majority floor | 0.308 | the bar to beat |

- **Verdict fires at the closed-book gate:** LB95(oracle − blind) = **−0.067 ≤ 0** → PRIOR-ANSWERABLE (the
  video does not significantly beat text priors). Also LB95(oracle − uniform) = **−0.108** → localization
  doesn't help (oracle < uniform). Everything sits at the blind-majority floor (~0.30–0.36).
- **INSTRUMENT VALIDITY (the key sanity check — passes):** our uniform 0.358 / oracle 0.317 **reproduce the
  published open-model band on LVOmniBench (~32%, ≤35%)** → the harness is faithful and the model is
  genuinely at its ceiling, NOT a broken instrument. best-of-8 (0.625) >> oracle (0.317) shows outputs vary
  by input (not a collapsed-letter artifact); best-of-8 < its 0.900 null shows the windows give CORRELATED
  (prior-driven) answers — coherent with prior-answerable. No stratum shows AV benefit (music/sound oracle
  ≤ blind; sound WORSE with the window).
- **READ:** at 7B, Omni answers LVOmniBench largely from text priors (near floor); localizing AV evidence —
  even the confidence-routed oracle WITH audio — does not beat a naive glance or the blind prior. **The
  READER is the wall, not localization/retrieval → no query-conditioned AV retrieval method can win on this
  cell.** A5b (text_ret / flat_av / incumbent) is MOOT: the DEAD is upstream (oracle beats neither uniform
  nor blind → there is no localization headroom to attribute). The v1-uniform visual-only caveat does NOT
  rescue it — oracle had the audio+localization advantage and still lost.
- **STRATEGIC:** this is the **THIRD cell** to die on the **≤9B reader/PRODUCTION wall** (text: SCC/D1;
  video-counting: D1; now audio-visual: LVOmniBench) — confirming the cross-family red-team's thesis that
  the ≤9B reader is the recurring bottleneck, across modalities. The cheap-kill saved the training spend
  (~1.6 GPU-h to kill vs building+training a retriever). Result: `research/lvomni_ceiling_result.json`.
  **FORK → human** (mandate = pivot, don't accept the negative): (a) amend the charter to a STRONGER reader
  (Qwen3-Omni-30B — but it gets only 35.8% on LVOmniBench, barely above 7B's 32%, so the reader wall likely
  persists — the red-team's "scale is weak" call); (b) find a cell where the ≤9B reader is COMPETENT-given-
  evidence yet retrieval is the bottleneck (but O13 closed entity-QA to retrieval-saturation, and this
  closes AV-MC to the reader wall — the space is narrow); (c) the honest tension: the accumulating evidence
  (SCC, D1, O13, LVOmniBench) keeps pointing at the boundary conclusion the mandate refuses.

### A1 RESULT (2026-07-13, web + arXiv source-verified) — the lane SURVIVES with a SHARPENED novelty and a HIGHER baseline bar.
- **LVOmniBench (arXiv 2603.19217) CONFIRMED:** "Pioneering Long Audio-Video Understanding Evaluation for
  Omnimodal LLMs" — 275 videos, 10–90 min, 1,014 QA, joint audio-visual required; open-source models
  <35%, Gemini 3 Pro ~65%. Real benchmark, large headroom, joint-AV. ✓
- **FLARE (arXiv 2605.10228) CONFIRMED:** "Full-Modality Long-Video Audiovisual Retrieval Benchmark with
  User-Simulated Queries" — 86,350 vision-only + 135,003 audio-only + 53,580 cross-modal queries → both a
  training source and a modality-complete retrieval eval (cross-modal queries fail under one modality). ✓
- **video-SALMONN S (arXiv 2510.11129) = the load-bearing prior-art correction + a MANDATORY BASELINE.**
  Its "Prompt-Dependent Memory Reader" is a **FLAT, single-stage** prompt-conditioned attention selection
  over the LLM KV-cache (avg prompt→position attention); **audio tokens BYPASS the memory entirely** (~1/75
  of visual tokens → fed direct, no query-conditioned audio retrieval); **NO relational/temporal join**
  between modalities; it does **NOT** evaluate on LVOmniBench (uses Video-MME/LVBench/VideoEvalPro/ELViM/
  StreamingBench); SOTA among 7-8B, +3-7% on long-video. → **The broad "query-conditioned AV KV retrieval"
  slot is CLAIMED (handoff §2-iii "unclaimed" DEFINITIVELY REFUTED); video-SALMONN S must be a baseline (a
  stronger, same-scale bar than the BM25/dense/reranker/IRCoT/full panel).**
- **Closest temporal-retrieval competitor (arXiv 2512.06334) = flat cross-modal + segmentation (KDE-GMM
  keyframes + LLM query expansion, a challenge-entry), NO relational join.** Neighborhood otherwise crowded
  by StreamMem (query-AGNOSTIC), AccKV / OmniMem / CodecSight (efficiency/compression), all non-relational.
- **A1 VERDICT — SURVIVES; the DEFENSIBLE NOVELTY is now sharply located:** hard-bimodal,
  hypothesis-conditioned retrieval with (a) a FIRST-CLASS query-conditioned **AUDIO** retrieval path (the
  thing video-SALMONN S bypasses — and where Sol's "off-screen non-speech audio is under-indexed" bites)
  and (b) an EXPLICIT RELATIONAL TEMPORAL JOIN to the visual path (same-time co-occurrence / before-after /
  overlap / repeated co-occurrence), evaluated on LVOmniBench. **Two consequences for A3:** the oracle-join
  ceiling probe MUST include video-SALMONN S (the real 7-8B incumbent) alongside the panel + FLARE
  modality-complete retrieval baselines; and the AUDIO retrieval path must be first-class (the
  differentiator), not bypassed. (SVCBench/VidNum scale numbers left un-reverified — scale is not the
  chosen path.) A1 did its job: no download/build spent on a dead-on-arrival novelty; the bar is now honest.
