# Novel method proposals — BASED-MM: architectures, mathematics, and training regimes NOT in the literature (2026-07-09)

*Ideation document. Complements `deep_research_result_multimodal_longcontext_methods_2026-07-08.md` (which ranked
directions built from EXISTING components, D1–D6). This document proposes NEW mechanisms — novel architectures,
mathematical formulations, and training regimes — that do not appear in `based-wiki/wiki/` (checked against the
full coverage map: all concepts/, math/, papers/, synthesis/, comparisons/ pages) nor in the 2025–2026 literature
sweep recorded in the deep-research doc (AV-Reasoner, AudioKV, FastSLM, SpeechPrune, video-SALMONN S,
StreamingVLM, FluxMem, InfiniPot-V, TimeAudio, LAT-Audio, multimodal retrieval heads 2605.27243, CoRe heads,
Partial-YaRN+VLAT). Every proposal carries an honest nearest-prior-art delta (§5). All proposals respect the
program's hard rules: released substrates only, working ≤9B base on the 96 GB rig (7–8B via HPC), oracle gate +
cheapest-decisive-probe + pre-registered bar per method. Nothing here is committed to run; this is the idea
inventory the human picks from.*

---

## §0 Executive summary

Seven proposals, spanning all three required paradigm families, each explicit enough to build:

| # | Name | One-line mechanism | Paradigm | Modality | Primary target (released) |
|---|---|---|---|---|---|
| **M1** | **TALLYFLOW** — additive kernel-measure event memory | Memory = a fixed-size *random-feature sum* of event embeddings; counting = a **linear functional** of memory, exact-additive **by construction** | architecture (+ objective) | AV video, audio | CG-AV-Counting, EC-Bench |
| **M2** | **EXHAUST-SET** — recall-asymmetric parallel set-prediction perception head | Replace autoregressive enumeration with a DETR-style slot head + **asymmetric Hungarian loss** (miss ≫ false alarm) + Poisson-binomial count calibration | training regime / head | AV video, audio | EC-Bench, CG-AV-Counting, UnAV-100 |
| **M3** | **SCOUT** — retrieval-head-distilled linear-time query-conditioned scanner | Distill the frozen LALM/VLM's own retrieval-head attention (F22) into a query-FiLM'd SSM that localizes evidence in **O(T)** without ever prefetching the full context | architecture / efficiency | audio first, video port | AudioMarathon; BLAB/LAT subsets |
| **M4** | **AV-ARBITER** — cross-modal token-budget arbitration by cost-aware submodular coverage | Jointly allocate the token budget **across** audio and video tracks per time-bin via facility-location greedy with per-modality token costs — never pay twice for information both streams carry | efficiency / inference | AV joint | CG-AV-Counting, EC-Bench (AV arms) |
| **M5** | **PRISM** — dual-rate factorized streams: semantic + paralinguistic residual channel | Connector emits a ~1 tok/s prosody/speaker side-channel **provably disentangled** (MI bounds) from the semantic stream, licensing aggressive semantic pruning without paralinguistic loss | representation / training | audio | AudioMarathon ER/SAR/SER/SD |
| **M6** | **FORGE** — adversarial composition curriculum with bandit hardness control + subtotal supervision | A generator composes long AV contexts from released atomic clips to maximize learning progress (UCB bandit over composition parameters); dense **prefix-subtotal supervision** + splice-additivity teach length-invariant state maintenance | training regime / data-centric | AV, audio | trains for CG-AV/EC-Bench/AudioMarathon |
| **M7** | **EARSHOT** — value-of-information re-listening critic (disagreement-distilled) | A small critic predicts *which coarse segments would change the answer if re-heard at full fidelity*; trained from cheap teacher-disagreement labels; inference = coarse pass → VOI-ranked zoom under a seconds budget | inference mechanism | audio (video port) | AudioMarathon |

**The single deepest idea in this document is M1's mathematical move**: represent long-context event state as an
*additive measure* embedded in a fixed-dimensional random-feature space. Linearity makes cross-segment
aggregation **exact by construction** — the property whose absence killed every baseline on the counting family
(captions never write instances down; E2E state drifts; discrete ledger extraction hits the F1 wall). M1 dodges
the F1 wall (no discrete records), dodges the opaque-state-token risk of streaming-memory prior art (the readout
is a linear functional with an unbiasedness guarantee, not a black box), and its training signal is free (exact
gold from synthetic composition, M6). M2 is the sharpest *training-regime* attack on the measured wall itself
(within-span recall 0.488 at precision 0.984 — a loss-asymmetry problem, which is exactly what set-prediction
losses control explicitly). M1+M2+M6 compose into one system; M3+M4 compose into an efficiency stack; M5 and M7
are self-contained. Recommended de-risk order in §4.

---

## §1 Design principles (derived from what BASED has measured — the constraints that shaped these proposals)

1. **The F1 wall is a *decoding/objective* problem, not only a perception problem.** LEDGER-V's extractor had
   precision 0.984 / within-span recall 0.488: the model *sees* events and reports the ones it reports
   correctly, but autoregressive free-text enumeration terminates early. Cross-entropy on an enumeration
   sequence prices "one more correct item" the same as any token; nothing in the objective prices *omission*.
   → M2 makes omission a first-class, separately-weighted loss term via set prediction.
2. **Aggregation should be exact by construction, not learned.** The probe-week oracle (records → Python) was
   1.000; every learned aggregator (E2E, caption+LRM) collapsed. The lesson generalizes: build methods where the
   cross-segment combination operator is *linear or symbolic*, so its correctness is a theorem, not a hope.
   → M1's additive memory; M6's additivity/subtotal supervision for E2E arms.
3. **The caption bottleneck is an information-rate argument.** A caption is ~10–30 tokens per 30–60 s window;
   paralinguistics, timing, instance identity, and low-salience events fall below its rate floor. Any method
   that carries a *dedicated channel* for what captions discard has a structural win story against
   cascaded+LRM. → M1 (identity), M5 (paralinguistics), M3 (exact timing).
4. **Quadratic prefill is the wrong price for sparse queries.** Retrieval heads localize with the model's own
   attention (F22; now published for VLMs) — but reading heads still requires the full quadratic prefill.
   The information needed to *localize* is much cheaper than the information needed to *answer*.
   → M3 distills localization into a linear-time scanner; M7 spends fidelity only where it changes the answer.
5. **Synthetic composition gives exact gold for free.** Concatenating released, span-labeled atomic clips
   (UnAV-100, DESED, AudioSet-Strong, LibriSpeech) yields long contexts with *machine-exact* counts,
   timestamps, identities, and subtotals — the supervision that real long-video annotation can't afford.
   → M6 turns this from a data trick into a curriculum with a hardness controller.

Notation used throughout: a long input is segmented into windows s = 1..S; H_s denotes the base model's token
representations of window s; q is the query; σ(·) the sigmoid; ⟨·,·⟩ the dot product. "Base" defaults to
Qwen2.5-Omni-3B (audio/AV) or Qwen2.5-VL-3B (vision), 7–8B via HPC, per program constraints.

---

## §2 The proposals

---

### M1 — TALLYFLOW: additive kernel-measure event memory (the flagship architecture)

**Paradigm:** end-to-end architecture + objective. **Modality:** AV long video (primary), long audio (port).
**Target family:** event counting / enumeration / set queries in >10-min media — CG-AV-Counting (HF-hosted,
verified 2026-07-08) + EC-Bench count subset (annotations hosted; media via existing yt-dlp pipeline).

#### 2.1.1 The idea in one paragraph

Maintain long-range event state as a **measure** μ over an event-embedding space, not as text records (F1 wall),
not as opaque recurrent state (drifts, uninspectable), not as captions (rate floor). Concretely: a perception
module emits, per window, a set of *event embeddings with soft multiplicities*; the memory is the running **sum
of random Fourier features** of those embeddings — a fixed-D vector regardless of context length. Any counting
query becomes a **linear functional of the memory**: embed the query into the same feature space and take a dot
product. Because the memory is a sum, aggregation across windows is exact by the associativity of addition —
the property every baseline lacks. The trainable parts are (a) the event perceiver (this is where M2 plugs in),
(b) the query encoder, and (c) a novelty gate for cross-window instance deduplication. The readout has a
provable unbiasedness property (below), which makes the method *analyzable* in a way streaming state-token
memories (video-SALMONN S, StreamingVLM) are not.

#### 2.1.2 Mathematics

**Event emission.** For window s, a perceiver P_θ (M2's slot head, or a light cross-attention pooler over H_s)
emits n_s slots:

    P_θ(H_s) = { (x_i^s, m_i^s) : i = 1..n_s },   x_i^s ∈ R^d (event embedding),  m_i^s ∈ [0,1] (soft multiplicity)

**Random-feature map (Bochner / Rahimi–Recht).** Fix D (e.g., 8192), draw once ω_k ~ N(0, γ^2 I_d),
b_k ~ U[0, 2π], k = 1..D, and define

    φ(x) = sqrt(2/D) · [ cos(ω_k^T x + b_k) ]_{k=1..D} ∈ R^D

with the standard guarantee E_ω[ ⟨φ(x), φ(y)⟩ ] = k_RBF(x, y) = exp(−γ²‖x−y‖²/2), and uniform approximation
error O(sqrt(log(1/δ)/D)) w.p. 1−δ. (γ is a learned or validation-tuned bandwidth.)

**The memory (the whole architecture).**

    M_0 = 0 ∈ R^D
    M_s = M_{s-1} + Σ_{i=1..n_s} w_i^s · φ(x_i^s)          — one vector add per event; O(D) memory, O(1) per event

where w_i^s = m_i^s · g_i^s and g_i^s is the novelty gate (below). No forgetting, no eviction, no window: an
hour of video costs the same D floats as a minute.

**Query readout.** A trained query encoder ψ_η maps the question text (and its target concept) into R^d;
the predicted count is the linear functional

    ĉ(q) = ⟨ M_S, φ(ψ_η(q)) ⟩ · Z(q)
         = Σ_{s,i} w_i^s · k_RBF( x_i^s, ψ_η(q) ) · Z(q)     (in expectation over ω)

i.e., **each stored event votes with weight = its kernel similarity to the query concept**. Z(q) is a scalar
calibration head (predicted from q alone) correcting for kernel bandwidth leakage. Enumeration queries read out
timestamps by storing a paired timestamp memory (same weights, features φ(x) ⊗ enc(t) with a low-dim Fourier
time code enc(t) ∈ R^8 — readout by conditioning on time bins recovers *when* the matching events occurred).

**Why this is exact where baselines fail (the additivity theorem — trivial but load-bearing).** For any
partition of the stream into disjoint chunks A, B:

    M(A ∪ B) = M(A) + M(B)   ⇒   ĉ_{A∪B}(q) = ĉ_A(q) + ĉ_B(q)     (exactly, for any q, ungated)

Cross-segment aggregation is a *theorem*, not a learned behavior — this is precisely what E2E models
(state drift), captions (never recorded), and RAG (top-k truncation) structurally lack, and it holds at ANY
length with zero length-generalization training.

**Instance deduplication (the one place linearity is deliberately broken).** Double-counting across window
boundaries is the counting family's classic failure. Keep a small **anchor reservoir** R (e.g., 256 slots of
recent/representative raw embeddings x with timestamps). The novelty gate:

    g_i^s = 1 − max_{ (x', t') ∈ R, |t_i − t'| < τ } σ( (cos(x_i^s, x') − ρ) / κ )

— an event similar (≥ρ) to a *recently-seen* anchor (within τ seconds) writes with weight → 0 (it is the same
instance continuing), otherwise writes fully. ρ, κ, τ are learned. The gate is the ONLY nonlinearity in the
memory path, so an **additivity regularizer** (below) can penalize exactly the gate's deviations. Report the
ungated variant as an ablation arm (it upper-bounds recall, lower-bounds precision).

**Training objectives (all supervision free, via M6 composition):**

    L_count  = Huber( ĉ(q), c*(q) )                                  — exact gold counts from composition
    L_align  = InfoNCE( φ(ψ_η(q)) ; φ(x⁺) vs φ(x⁻) )                  — query concept ↔ matching event embeddings
    L_null   = | ĉ(q_wrong) |                                        — wrong-query calibration (the mandatory control, trained in)
    L_add    = ( ĉ_{A∪B} − ĉ_A − ĉ_B )²  over random splice points    — regularizes the gate toward consistent dedup
    L_prefix = Σ_boundaries Huber( ĉ_{1:s}(q), c*_{1:s}(q) )          — dense subtotal supervision (M6): every prefix count is known
    L_total  = L_count + λ1 L_align + λ2 L_null + λ3 L_add + λ4 L_prefix

#### 2.1.3 Worked micro-example (numbers you can check by hand)

Three windows; the query is "how many times does the dog bark?". Suppose the perceiver emits (after gating):
window 1: {bark: x_a, w=1.0}, {door-slam: x_b, w=1.0}; window 2: {bark: x_c, w=1.0}, {bark-continuation: x_c',
w=0.07 (gated: cos to anchor x_c = 0.93 ≥ ρ)}; window 3: {bark: x_d, w=1.0}. Let the learned spaces give
k(x_bark-ish, ψ("dog bark")) ≈ 0.96 and k(x_door, ψ) ≈ 0.02. Then

    ĉ = (1.0·0.96) + (1.0·0.02) + (1.0·0.96 + 0.07·0.96) + (1.0·0.96) ≈ 3.02 + 0.02 + 0.07 ≈ 2.95 + 0.16 → round(2.95…) = 3 ✓

Every number is inspectable: which events voted, with what similarity, and what the gate suppressed —
**the memory is auditable per event**, unlike a state-token memory. (An enumeration query additionally reads
the time-code channel to return the three bark timestamps.)

#### 2.1.4 Implementation plan (concrete)

1. **Perceiver:** M2's slot head on frozen Qwen2.5-Omni-3B window representations (≤60 s windows, 48 frames +
   audio track — the sampling the D1 probe tests). LoRA or full head training; the base LLM stays frozen
   (segment-scale only — the memory carries length, so NO long-context training and NO long-context inference
   through the LLM is ever needed for the counting path).
2. **Feature map:** D = 8192 random features, frozen after draw (store the seed); γ initialized from median
   pairwise distance on UnAV-100 event embeddings; optionally learn γ (differentiable through φ).
3. **Query encoder ψ_η:** initialize from the base model's text tower (pool the question's key-phrase span),
   2-layer MLP head; trained by L_align + L_count end-to-end.
4. **Answer path:** count queries → round(ĉ); enumeration → time-bin readout → per-bin argmax spans →
   (optionally) one zoom-and-verify call per returned instance. MCQ wrappers map ĉ to options.
5. **Training data:** M6 composition over UnAV-100 (dense AV spans, HF-hosted) + DESED/AudioSet-Strong (audio
   events) + LibriSpeech (speech distractors); ~50–200k composed windows, exact gold. Fits the 96 GB rig:
   only the perceiver head + ψ_η train (≪1B params); base frozen.
6. **Eval:** CG-AV-Counting (headline, HF-hosted) + EC-Bench count subset, full baseline panel from the
   deep-research doc D1 packet (caption+LRM cascade, E2E-full, RAG, Frame, SnapKV, AV-Reasoner-7B checkpoint),
   wrong-query control natively reported (L_null makes it a trained property — report it anyway).

#### 2.1.5 Win story, oracle gate, cheapest probe, bar

- **Beats cascaded+LRM** because captions never record instance-level identity (rate floor, principle 3);
  **beats E2E-full** because no ≤9B model maintains count state over 10+ min (measured: best 23.7% EC-Bench);
  **beats RAG** because dispersed instances defeat top-k; **beats the LEDGER/discrete path** because there is
  no free-text record to mis-extract — the "record" is an embedding, and under-recall is attacked by M2's loss
  rather than hidden in autoregressive decoding.
- **Oracle gate (inherited, already measured):** gold events → exact aggregation = 1.000 on all 1,699 EC-Bench
  items (LEDGER-V harness). TALLYFLOW's oracle is the same; its own ceiling = perceiver recall × gate
  correctness, both directly measurable per-window on gold spans BEFORE any end-to-end run.
- **Cheapest decisive probe (zero-train, ~0.5 GPU-day):** freeze everything, use CLAP/SigLIP embeddings as
  x_i and the query's CLAP/SigLIP embedding as ψ(q), multiplicities from the frozen base's per-window
  enumeration, NO training: does the random-feature count readout on gold-span windows reproduce gold counts
  within ±10% at D = 8192? This tests the *representation-collision* risk (below) for nothing. Second probe:
  gate-off vs gate-on double-count rate on composed streams with known instance continuations.
- **Pre-registered bar (sketch — freeze per protocol before any run):** EC-Bench count question-level ≥ 0.45
  (the frozen LEDGER-V bar) AND `TALLYFLOW − max(panel)` ≥ +0.10 paired-bootstrap CI > 0; CG-AV-Counting Long
  Acc > AV-Reasoner-7B (re-verify ≈35.8) on identical trials.

#### 2.1.6 Honest failure modes

(a) **Embedding collisions**: two visually/acoustically similar but distinct event *types* (dog bark vs seal
bark) blur under k_RBF — the probe measures exactly this; mitigation = train x on a discriminative objective
(L_align does this) and report per-confusability strata. (b) **The gate is the new wall**: dedup of
long-duration events (one 3-min applause = one instance) may need τ schedules per event class; the ungated arm
brackets the damage. (c) **Query-concept mismatch OOD**: ψ_η trained on composition vocabulary may miss CG's
open vocabulary — held-out-vocab transfer test scheduled before any full build (the AV-Reasoner OOD lesson).
(d) Novelty adjacency: linear attention *is* a sum of outer products (fast weights) — see §5 for the delta
(count-calibrated linear functional readout + unbiasedness + novelty gate + additivity training; no prior work
uses an additive RKHS measure as a *counting* memory in multimodal long context).

**Compute:** perceiver+heads training ≈ 1–2 GPU-days on the rig; eval dominated by video decode. 3B default;
no HPC required.

---

### M2 — EXHAUST-SET: recall-asymmetric set-prediction perception (the training-regime attack on the measured wall)

**Paradigm:** training regime + light head (no base-architecture change). **Modality:** AV video + audio.
**Target:** the exact measured failure — within-span recall 0.488 at precision 0.984 (LEDGER-V, EC-Bench).

#### 2.2.1 The idea

Autoregressive enumeration is the wrong decoder for exhaustive perception: CE gives no explicit price to
omission, and the EOS decision is a single miscalibrated token. Replace it with a **parallel set-prediction
head**: N learned slot queries cross-attend to the window's tokens and emit N candidate events *simultaneously*;
train with bipartite matching where **the cost of an unmatched gold event (a miss) is explicitly ≫ the cost of
an unmatched slot (a false alarm)** — the asymmetry dial the measured failure demands (we have 0.98 precision
to spend). DETR-style set prediction exists in vision detection and temporal action detection (TadTR etc.);
what does NOT exist (§5) is (i) an **open-vocabulary, query-conditioned** set head mounted on a frozen
omni-LLM's fused AV representations, (ii) the **recall-asymmetric matching objective** tuned against a measured
precision surplus, and (iii) a **Poisson-binomial count-calibration head** that makes the slot probabilities
themselves the count estimator.

#### 2.2.2 Mathematics

Slots: learned queries Q ∈ R^{N×d} (N ≈ 64 per 60 s window), FiLM-conditioned on the task query embedding
u = ψ(q): Q̃ = Q ⊙ (1 + W_g u) + W_b u  (open-vocab conditioning). Decode Z = CrossAttn(Q̃, H_s) ∈ R^{N×d};
each slot j yields

    p_j = σ(w_p^T z_j)                    — existence probability
    t_j = (softplus pair) → (start_j, dur_j)  — temporal interval
    e_j = W_e z_j                          — open-vocab type embedding (matched to text-encoder space)

**Matching.** Cost of assigning slot j to gold g:

    C(j,g) = −λ_p log p_j + λ_t ( ‖t_j − t_g‖_1 − gIoU_1D(t_j, t_g) ) + λ_e (1 − cos(e_j, enc(y_g)))

Hungarian assignment σ*. **Asymmetric loss** — the contribution:

    L_set = Σ_{g matched} C(σ*(g), g)  +  β_miss · Σ_{g unmatched} 1        (β_miss large — each missed gold is a fixed, big penalty)
          + β_fa · Σ_{j unmatched} p_j²                                     (β_fa small — false alarms cheap, quadratic keeps them calibrated)

with β_miss/β_fa ≈ 10–30 chosen on the measured precision surplus (start where expected precision under the
loss ≈ 0.85 — we can afford to fall from 0.984). In practice implement β_miss via focal down-weighting of the
"no-object" class exactly as DETR does, but with the class-weight set by the *precision budget*, which is the
novel discipline: **the loss asymmetry is set by a measured quantity, not tuned on dev**.

**Count calibration.** Given slot probabilities p_1..p_N, the count is a Poisson-binomial variable;
E[count] = Σ_j p_j and Var = Σ_j p_j(1−p_j). Train a calibration loss

    L_cal = ( Σ_j p_j − c* )²  +  NLL_PoissonBinomial(c* ; p_1..p_N)

so the head is simultaneously a detector and a **distribution-calibrated counter** — at inference report
round(Σ p_j) with a variance-based abstention option (novel for this family; no counting VLM reports calibrated
uncertainty).

**Recall-first decoding is free:** all N slots emit in parallel; there is no EOS to under-shoot; exhaustiveness
is capped only by N, which we set ≫ max gold count per window (measured from data: max ~15/window → N = 64).

#### 2.2.3 Training regime

Stage 0 (probe, zero-train): the D1 2×2 probe (dense sampling × extractor family) already scheduled — its
result is M2's baseline floor. Stage 1: head-only training (frozen 3B base) on UnAV-100 + DESED/AudioSet-Strong
windows + M6 composition; ~1–2 GPU-days. Stage 2 (only if stage 1 plateaus below bar): unfreeze top-k LLM
blocks with LoRA, GRPO polish with set-recall reward r = recall − 0.2·max(0, 0.85 − precision) (the
AV-Reasoner lesson says related-task RL transfers at 7B; our reward prices exactly the measured deficit).
Diff-in-diff vs frozen extractor on identical trials is the paper's central table (isolates the
supervision delta, per the prompt's §4.5 demand).

#### 2.2.4 Win story, gates, bar, failure modes

Feeds either the executable ledger (D1/COUNTLEDGER — direct upgrade of its SFT) or M1's memory (slots ARE the
(x, m) pairs). Beats the panel for D1's reasons; the *mechanism* claim is sharper: the omission failure is an
objective artifact, and an objective that prices omission removes it. **Cheapest decisive probe** (~1 GPU-day,
after the D1 probe): train the head on UnAV-100 ONLY (no composition), measure within-span recall on EC-Bench
gold spans (held-out, open-vocab) — if recall doesn't move ≥ +0.10 over the frozen 0.488 floor with head-only
training, the wall is not objective-shaped and M2 dies cheaply. **Bar sketch:** within-span recall ≥ 0.70 at
precision ≥ 0.80 on EC-Bench gold spans; downstream = D1's frozen bars. **Failure modes:** (a) open-vocab
transfer (slots overfit UnAV's 100 classes — the e_j text-embedding matching + composition vocabulary is the
mitigation; the probe measures it); (b) N-slot ceiling on dense scenes (report a per-density breakdown);
(c) temporal fragmentation (one event → two slots) — gIoU + M1's gate absorb it. **Compute:** 3B rig-only;
7B via HPC for the headline arm.

---

### M3 — SCOUT: retrieval-head distillation into a linear-time query-conditioned scanner

**Paradigm:** architecture / efficiency (a new *localization pathway*; base frozen). **Modality:** audio first
(unclaimed territory — the VLM analogue of retrieval heads was published, audio was not), video port second.
**Target:** temporal localization / sparse-evidence finding in long audio — AudioMarathon (hosted) for gates,
BLAB/LAT-EN subsets for the long-form headline.

#### 2.3.1 The idea

F22 (and now arXiv 2605.27243 for VLMs) established that a frozen model's retrieval heads localize
query-relevant evidence with high fidelity — but *reading* those heads requires the full O(T²) prefill over the
long input, which defeats the purpose at hour scale. Observation: the retrieval-head signal is a **function we
can distill**. Run the teacher (frozen LALM) ONCE, offline, over training corpora to record per-span
retrieval-head attention mass a(span | q); train a **small selective-state-space scanner** (Mamba-2/GLA-style,
~50–150M params) that reproduces the teacher's span ranking in **O(T)** with query conditioning injected
through the SSM's selectivity — then at inference: scan (linear) → top-k spans under an audio-seconds budget →
re-encode ONLY those spans at full fidelity through the base model → answer. The base model never sees the
full context. No prior work distills retrieval-head attention across architectures into a linear-time scanner,
in any modality (§5).

#### 2.3.2 Mathematics

Scanner state (Mamba-2 SSD form), over cheap acoustic features x_t (e.g., 25 Hz encoder frames or even
log-mel + a tiny conv stem — the scanner must be cheaper than the audio encoder itself):

    h_t = exp(−Δ_t A) h_{t−1} + Δ_t B_t x_t ,      y_t = C_t h_t
    Δ_t = softplus( W_Δ x_t + U_Δ u )               — u = ψ(q): the query FiLMs the *selectivity*  ← the mechanism

The query does not attend over the sequence (that would be quadratic); it modulates **what the scan chooses to
retain** — input-dependent forgetting steered by the question. Span score for candidate span c (e.g., 10 s hops):

    s(c | q) = w^T · meanpool_{t∈c}(y_t)

**Distillation loss** against teacher retrieval-head mass a(c|q) (top-5% heads, per the published recipe):

    L_KL   = KL( softmax_c a(c|q) ∥ softmax_c s(c|q) )
    L_rank = Σ_{c⁺, c⁻} max(0, m − s(c⁺|q) + s(c⁻|q))          — preserve the teacher's top-k ordering
    L_wq   = Σ_c max(0, s(c | q_wrong) − s(c | q) + m′)         — the wrong-query control, trained as a margin
    L      = L_KL + λ L_rank + λ′ L_wq

Teacher labels are **free** (no annotation): any (audio, question) pair from released QA sets (AudioMarathon,
MMAU long items, SLUE) plus M6-composed needles gives a(c|q) by one teacher forward pass at whatever length the
teacher *can* handle (≤5 min windows), while the *student* trains on concatenations far beyond teacher length —
**the student can generalize past the teacher's context limit because span-ranking is local-evidence-shaped**
(this is the hypothesis; probe below).

Inference cost: O(T · d_state) scan + O(k · w²) zoomed reads, vs O(T²) full prefill — at 1 hour of audio
(~90k tokens versus scanner frames), the asymptotic gap is the method.

#### 2.3.3 Implementation, gates, bar, failure modes

**Implementation:** teacher = Qwen2.5-Omni-3B/7B (heads identified by the published NIAH-style probe on
AudioMarathon SED/SLUE spans); student = 6–12 Mamba-2 blocks on 25 Hz features; train on ~100k (audio, q,
teacher-mass) triples (~2 GPU-days, rig-only); the F22 harness and kvpress tooling already in-repo carry the
head-reading half. **Shared gate with the deep-research doc's D2/D3 (run once, serves three directions):** the
G1 audio head-existence probe — do query-conditioned retrieval heads in the teacher rank gold spans AUC ≥ 0.75
with wrong-query AUC ≤ 0.55 on AudioMarathon? If heads don't exist at ≤8B in audio, M3 dies for one GPU-day.
**Second gate (student feasibility, CPU-cheap):** distill on 1k items, check Spearman(student, teacher) ≥ 0.8
on held-out — a tiny run kills the "SSM can't represent the ranking" risk. **Bar sketch:** localization
recall@matched-audio-seconds ≥ +10 pts over max(CLAP retrieval, caption+timestamp retrieval) (the ratified
QRHEAD-A bar), end-task accuracy > caption+LRM on the same trials, at ≤ 1/5 the prefill FLOPs of full-context
E2E — report the accuracy–FLOPs Pareto. **Failure modes:** (a) heads absent in audio at working scale (G1
kills); (b) the student learns "acoustic salience" not query-conditioning (L_wq + the wrong-query eval is
decisive — a query-invariant student is an artifact, report and stop — this is exactly the trap F36 caught in
text, so the control is non-negotiable); (c) substrate friction on hour-scale evals (BLAB/LAT via yt-dlp
subsets; pin an archived subset first); (d) teacher-length ceiling caps student training lengths — the
composition workaround is the untested hypothesis; measure length-extrapolation explicitly (train ≤5 min,
test 30–60 min).

**Why anyone uses it:** localize-then-zoom on *hours* of audio at linear cost on a deployed frozen model —
meetings, compliance, archives — where captions measurably can't give timestamps and full prefill doesn't fit.

---

### M4 — AV-ARBITER: cross-modal token-budget arbitration via cost-aware submodular coverage

**Paradigm:** efficiency / inference (training-free primary; learned utility optional). **Modality:** joint AV.
**Target:** the AV arms of CG-AV-Counting / EC-Bench; AudioMarathon×video composition for controlled studies.

#### 2.4.1 The idea

All pruning/eviction prior art (the entire §2 of the wiki coverage map: FastV, DART, Frame, SnapKV, TOVA, H2O,
AudioKV, visual-token reducers) allocates a budget **within one modality**. But omni models pay wildly different
token prices per second (audio ≈ 12.5–25 tok/s; video ≈ 50–200+ tok/s depending on fps/resolution), and the two
streams are **redundant exactly where they are synchronized** (a slam heard AND seen) and complementary where
not (off-screen speech; silent visual action). Nobody arbitrates the budget across modalities per time-bin.
Formulate it as **knapsack-constrained submodular maximization** and solve greedily with the classic
(1−1/e)/2-style guarantee — a principled, training-free scheduler that decides, per time-bin, whether to spend
tokens on hearing it, seeing it, both, or neither, conditioned on the query.

#### 2.4.2 Mathematics

Atoms: i = (time-bin b, modality m ∈ {a, v}, resolution r), each with token cost κ_i (known from the tokenizer:
e.g., audio bin at 25 tok/s vs video bin at 2 fps × 196 tok/frame) and an embedding ζ_i (cheap CLAP/SigLIP or
scanner features — M3's student doubles as the scorer). Facility-location coverage with query weighting:

    F(S) = Σ_{j ∈ atoms} u_j(q) · max_{i ∈ S} sim(ζ_i, ζ_j)        — every atom j must be "covered by" a kept atom similar to it
    u_j(q) = softmax_j( ⟨ζ_j, ψ(q)⟩ / T )                          — query-relevance weights (retrieval-head scores where available)

maximize F(S) s.t. Σ_{i∈S} κ_i ≤ B. F is monotone submodular (max of similarities), so **cost-scaled greedy**
(pick argmax_i ΔF(i|S)/κ_i, plus the standard best-single-atom comparison) has the constant-factor guarantee.
The cross-modal redundancy handling is automatic and is the elegance of the formulation: a synchronized
audio-visual event covers its counterpart atom in the other modality (high sim(ζ_a, ζ_v) in a shared
CLAP/ImageBind-style space), so greedy **never pays twice for the same event** — while an off-screen sound is
covered by nothing visual and must be kept in audio. No prior pruning method has this property (§5).

Optional learned upgrade: train u_j (a small head over ζ_j, ψ(q)) on downstream answer correctness via REINFORCE
with the training-free version as baseline — only if the training-free version shows a gap to the oracle
allocation (gold-evidence-only budget), which is the measured headroom check.

#### 2.4.3 Gates, bar, failure modes

**Cheapest decisive probe (zero-train, <1 GPU-day):** on 100 CG-AV items, compare {audio-only, video-only,
uniform 50/50, ARBITER} at matched total token budget B on a frozen Qwen2.5-Omni-3B — plus the **oracle
allocation** (give the budget to the modality containing gold evidence, known from clue annotations). If oracle
allocation ≤ uniform +2 pts, modality arbitration has no headroom on this family and M4 dies for nothing.
**Bar sketch:** at 25% and 50% of the full AV token cost, ARBITER − max(Frame_a+uniform_v, SnapKV, single-best
modality) ≥ +2.0 accuracy with CI > 0, AND ≥ 0 on every task family (no family sacrificed), at matched measured
latency. **Failure modes:** (a) shared-embedding sim is too weak to detect AV redundancy (probe it directly on
UnAV-100 synchronized events: AUC of sim for same-event-cross-modality vs different — a CPU-day); (b) the win
exists only in the collapse regime at extreme compression (report full Pareto, per program rule); (c) greedy's
gain concentrated on items where one modality is irrelevant — that's fine, but report the stratification
honestly. **Why anyone uses it:** anyone serving an omni model on AV inputs today hand-picks fps and audio
on/off; this replaces a config guess with a query-aware scheduler with a guarantee, training-free, drop-in.

---

### M5 — PRISM: dual-rate factorized streams (a paralinguistic residual channel)

**Paradigm:** representation + training regime (connector-level; base LLM frozen). **Modality:** audio.
**Target:** the caption-fatal, measured-weak families — AudioMarathon ER 39.6 / SAR 29.1 / SER 25.2 / SD at 3B.

#### 2.5.1 The idea

ORCA (in the wiki) fixes connector *collapse* with orthogonality between query groups, but the output is still
ONE stream at ONE rate, and every downstream compressor (Frame/SnapKV — and our own M4) then prunes
paralinguistic evidence and semantic evidence with the same knife. Proposal: make the connector emit **two
streams at different rates with a provable information split** — Z_sem (semantic content, ~12–25 tok/s,
pruneable) and Z_par (paralinguistics: prosody/pitch/speaker/emotion/authenticity, **~1 tok/s, never pruned** —
it is so cheap there is never a reason to). The split is trained by an **augmentation-defined
invariance/equivariance criterion** that needs no labels: transformations that change paralinguistics but
preserve content (pitch-shift, tempo, voice conversion) must move Z_par and NOT Z_sem; transformations that
change content but preserve delivery (same-speaker TTS paraphrase) must move Z_sem and NOT Z_par. Long-context
consequence: 90% compression of Z_sem now costs ~nothing on ER/SAR/SER because the channel those tasks need
rides the untouched 1 tok/s side-stream — compression and cue-preservation stop being a trade-off **by
factorization**, which no pruning/eviction/connector method in the coverage map offers (§5).

#### 2.5.2 Mathematics

Let T_par = {pitch-shift ±s, tempo ±τ, VC} (content-preserving, delivery-changing) and T_sem = {TTS paraphrase
with matched speaker/prosody transfer} (delivery-preserving, content-changing). For audio a and t ~ T:

    L_equi-par  = − Σ_{t∈T_par}  InfoNCE( Z_par(t(a)) ; target = f(t) applied to Z_par(a) )    — Z_par must MOVE, predictably
    L_inv-par   =   Σ_{t∈T_sem}  ‖ Z_par(t(a)) − Z_par(a) ‖²                                   — Z_par must NOT move
    L_inv-sem   =   Σ_{t∈T_par}  ‖ Z_sem(t(a)) − Z_sem(a) ‖²                                   — Z_sem blind to delivery
    L_MI        =   CLUB-upper-bound( I(Z_sem ; Z_par) )                                        — variational leakage penalty
    L_task      =   LM loss through the frozen LLM on standard SFT mixtures (both streams prepended, tagged)
    L           =   L_task + Σ λ · (above)

The equivariance target f(t) for a pitch-shift of s semitones is a *known* linear action on a designated
coordinate of Z_par (we reserve interpretable coordinates: log-F0 offset, rate, speaker subspace) — so pitch
questions become **readable off a coordinate**, attacking the shared pitch failure (open-source 37.8%) with an
architectural handle rather than more SFT. Rate design: Z_par = 1 slot/s × 32 dims ⇒ a 5-min clip costs 300
paralinguistic slots ≈ 4% of the semantic stream — the "never prune it" claim is an arithmetic fact.

#### 2.5.3 Implementation, gates, bar, failure modes

**Implementation:** dual Q-Former/pooler heads on the frozen audio encoder (WavLM/AF-Whisper features carry
prosody in lower layers — tap layer-wise mixtures per stream, ORCA-style per-group mixing reused as a
*component*); train connector-only (rig-trivial); augmentations via sox/praat + a released VC model; TTS
paraphrases via the local Gemma/or released TTS. **Cheapest decisive probe (zero-train):** linear-probe the
frozen encoder's layers for F0/speaker/emotion at 1 Hz pooling — if the *encoder* doesn't linearly carry the
cues at 1 Hz, a connector can't rescue them (kills for a CPU-day). Second probe: gold-attribute-augmented
captions (the D5 probe) — if captions+attributes close the ER/SAR/SER gap, the family is caption-fixable and
PRISM's opening shrinks (report and de-prioritize). **Bar sketch:** at 90% Z_sem compression,
PRISM − max(Frame, SnapKV, full-context) ≥ +5 F1 on ≥2 of {ER, SAR, SER} with ≤1 F1 loss on ASR/SCR, CI > 0;
plus the pitch-coordinate readout beats the base model's pitch accuracy zero-shot. **Failure modes:**
(a) VC/TTS augmentation artifacts leak (the model learns to detect processing, not prosody) — mitigate with
artifact-matched controls (apply codec round-trip to both branches); (b) reviewers read it as an
audio-understanding paper — the long-context claim IS the compression-license experiment, keep it the headline
table; (c) SD/authenticity may need textures Z_par's 32 dims can't carry — widen and re-run is cheap.
**Why anyone uses it:** one connector change makes any deployed compression stack safe for
speaker/emotion/prosody tasks — the failure mode AudioMarathon measured for every existing pruner.

---

### M6 — FORGE: adversarial composition curriculum with bandit hardness control + subtotal supervision

**Paradigm:** pure training regime / data-centric (no architecture change; trains M1/M2, or any E2E base).
**Modality:** AV + audio. **Target:** the training substrate for the counting/state family + length transfer.

#### 2.6.1 The idea

Synthetic composition (concatenate released, span-labeled atomic clips → exact gold) is used everywhere as a
static trick (AudioMarathon's own construction; VLAT's layouts; the deep-research doc's D1 data plan). Two
upgrades nobody has done in this space (§5): **(i) close the loop** — parameterize the composer, and let a
bandit choose compositions that maximize the *current model's learning progress* (an automatic curriculum over
long-context structure, not over samples); **(ii) supervise the trajectory, not the endpoint** — because
composition knows the gold count *at every prefix*, train with dense prefix-subtotal targets and
splice-additivity constraints, which is what teaches a model to *maintain state*, and which no endpoint-only
objective provides. Length extrapolation then comes from an invariance argument rather than from training at
target length: a model whose predictions are additive under splicing at 4 min is consistent at ANY length
reachable by splicing (train short, deploy long — testable claim).

#### 2.6.2 Mathematics

Composer parameters θ = (n_events, gap-law Δ~logNormal(μ,σ), distractor-confusability percentile ρ_conf
(chosen by embedding similarity to targets), SNR, evidence-modality mix π_av, target-class entropy). Bandit
over a discretized grid {θ_k}: reward = learning progress

    r_k = E[ L(model_before; batch(θ_k)) − L(model_after; batch(θ_k)) ]      (per-arm moving average)

choose arms by UCB1: argmax_k r̄_k + c·sqrt(ln N / N_k). This targets the *frontier of competence* — cells
already mastered (reward→0) and cells too hard (reward→0) both lose pulls; the classic automatic-curriculum
result, instantiated for long-context composition structure. Adversarial arm (optional, reported separately):
replace r_k with current error rate to mine hard negatives — used at 25% mix only (pure adversarial curricula
destabilize).

Subtotal/trajectory supervision, for any trained counter ĉ (M1's readout, M2's Σp_j, or an E2E model prompted
for running counts at checkpoints):

    L_prefix = Σ_{s=1..S} Huber( ĉ_{1:s}(q) − c*_{1:s}(q) )                — dense, free, teaches state maintenance
    L_splice = E_{A,B disjoint} ( ĉ_{A⊕B}(q) − ĉ_A(q) − ĉ_B(q) )²          — additivity across splice points (for E2E arms
                                                                              this is a soft constraint; for M1 it is exact and free)

#### 2.6.3 Implementation, gates, bar, failure modes

**Implementation:** composer over UnAV-100 + DESED + AudioSet-Strong + LibriSpeech (all hosted/verified);
~40 lines of parameterized splicing on top of the existing loaders; bandit is a 100-line controller; runs on
CPU while the GPU trains. **Cheapest decisive probe:** train M2's head twice on equal budgets — static uniform
composition vs FORGE curriculum — and compare within-span recall on held-out EC-Bench gold spans; if the
curriculum delta < +0.03, FORGE is a nice-to-have, not a contribution (fold it into D1's data plan silently and
stop claiming it). The *subtotal-supervision* delta gets its own diff-in-diff (endpoint-only vs +L_prefix at
matched budget) — that ablation is the paper claim most likely to survive review. **Bar sketch:** curriculum
AND subtotal deltas each ≥ +0.05 recall / ≥ +0.05 question-level on held-out real (non-composed) benchmarks,
CI > 0 — the transfer-to-real test is the only one that counts. **Failure modes:** (a) composition artifacts
(splice boundaries detectable → model shortcuts): mitigate with crossfades + boundary-jitter + an
artifact-probe (train a discriminator; if it beats chance, fix the composer first); (b) curriculum gains that
don't transfer off-composition (the bar is defined on real benchmarks precisely for this); (c) bandit collapse
to one cell (entropy-regularize arm selection). **Why anyone uses it:** a data recipe + 2 losses that drop into
ANY perception/counting training run — the cheapest-to-adopt contribution in this document.

---

### M7 — EARSHOT: value-of-information re-listening (disagreement-distilled zoom critic)

**Paradigm:** inference mechanism + small trained critic. **Modality:** audio (video port trivial).
**Target:** AudioMarathon at matched compute; long-audio subsets for headline.

**Mechanism (short — this is the simplest proposal).** Two-pass inference: a coarse pass (heavily Frame-pruned,
e.g., 10% tokens) produces an answer distribution p_coarse and per-segment states; a critic head predicts, per
coarse segment c, the **expected answer change if c were re-heard at full fidelity**:

    VOI(c) = E[ D_KL( p_full-fidelity-on-c ∥ p_coarse ) ]     — estimated by the critic, not computed

Zoom re-encodes the top-VOI segments under a seconds budget; final answer from the merged context.
**Training signal is free and this is the novel bit (§5):** run the teacher pipeline offline — coarse pass vs
coarse-pass-with-one-segment-restored, over many (audio, q, segment) triples; the measured KL *is* the
regression target. No labels, no RL; a pure distillation of "where does fidelity matter" — SpeechPrune/AudioKV
score *relevance*; EARSHOT scores **decision-impact**, which is the quantity a budget should actually buy
(a segment can be query-relevant but redundant, or query-peripheral but answer-flipping). **Probe (zero-train):**
oracle-VOI (actually compute the KL for 50 items × 20 segments, ~1 GPU-day): does restoring the top-oracle-VOI
20% of segments recover ≥ 90% of the full-fidelity accuracy? That number is the method's measured ceiling
BEFORE training the critic. **Bar sketch:** at matched total FLOPs, EARSHOT − max(Frame@budget,
SnapKV@budget) ≥ +2 F1 on the speech-sensitive AudioMarathon groups, no family degraded, CI > 0.
**Failure modes:** critic hardness (VOI may be barely predictable from coarse features — the oracle probe
separates "ceiling exists" from "critic can find it"); two-pass latency (report wall-clock, not just FLOPs).
**Why anyone uses it:** adaptive-fidelity audio QA under a compute budget with the budget spent where it
changes the answer — a drop-in serving policy for any LALM.

---

## §3 Composition — how the proposals stack into systems

- **The counting/state system (the flagship paper candidate):** M2 (perceiver) → M1 (memory + readout), trained
  by M6 (curriculum + subtotals). Each piece carries its own ablation: M2-into-discrete-ledger (D1's design) vs
  M2-into-M1 isolates the memory contribution; gate-on/off isolates dedup; endpoint-vs-subtotal isolates M6.
  One system, three separable claims — resilient to any single piece failing.
- **The efficiency stack:** M3 (linear localization) feeding M4 (budget arbitration) — SCOUT's span scores ARE
  ARBITER's utilities u_j(q); M7 is the sequential-decision variant of the same budget question (report as
  alternatives, pick by the Pareto).
- **The cue-preservation combo:** M5's Z_par channel + any compressor (Frame/SnapKV/M4) — M5 licenses the
  compression the others perform.
- **Cross-cutting:** every proposal reuses the existing harness assets (EC-Bench/DocFinQA loaders,
  paired-bootstrap stats, frozen-bar protocol, the D1 zero-train probe already designed).

## §4 Recommended de-risk sequence (cheapest-first; every step can kill something for ≤1 GPU-day)

1. **Run the already-designed D1 zero-train 2×2 probe** (deep-research doc §6.1) — it is simultaneously M2's
   floor measurement and M1's perceiver feasibility check. (No new work; already specced.)
2. **M1 collision probe** (zero-train, ~0.5 GPU-day): frozen CLAP/SigLIP embeddings + random features — does
   the linear count readout work on gold spans at D=8192? Kills/greenlights the flagship for nothing.
3. **Shared G1 audio head-existence probe** (≤1 GPU-day, AudioMarathon) — gates M3 and the D2/D3 directions at
   once.
4. **M4 oracle-allocation probe** + **M7 oracle-VOI probe** (each ≤1 GPU-day, frozen models) — both measure a
   ceiling before any build.
5. **M5 encoder linear-probe** (CPU-day) — does the frozen encoder carry F0/speaker/emotion at 1 Hz at all?
6. Then pick: if (1)+(2) green → build the **M2→M1 system with M6 training** (the flagship);
   if (1) shows the wall is sampling artifact → the counting family shrinks and the portfolio pivots to the
   efficiency stack (3)/(4) or PRISM (5).
7. Every build follows the house protocol: freeze bars (git + chmod 444 + sha256) BEFORE runs; cross-family
   review (gpt-5.3-codex-high per the panel-model note) on load-bearing bars; CPU-first with mocked model
   calls; STOP at the GPU gate for human sign-off.

## §5 Novelty risk register (nearest prior art, the delta, and what would collapse each claim)

| Method | Nearest prior art (verified in wiki / 2026-07-08 sweep) | The distinguishing delta | What would collapse novelty |
|---|---|---|---|
| M1 TALLYFLOW | Linear attention / fast weights (memory = Σ outer products); kernel mean embeddings (statistics); count sketches (streaming DBs); video-SALMONN S / StreamingVLM (learned opaque memory) | An additive RKHS **measure** used as a *counting* memory with a linear-functional readout, unbiasedness guarantee, novelty-gated dedup, and exact splice-additivity — used for long-AV event aggregation; no prior MM long-context memory is auditable-per-event or additive-by-construction | A 2026 paper using kernel-mean / sketch memories for multimodal counting (none found in the sweep; re-verify at build time) |
| M2 EXHAUST-SET | DETR; temporal-action-detection DETRs (TadTR etc.); open-vocab detection | Set prediction as the **enumeration decoder of a frozen omni-LLM** with loss asymmetry *set by a measured precision surplus* + Poisson-binomial count calibration + open-vocab query FiLM; framed as a training-regime fix to a measured long-context wall | If TAD-DETR + LLM fusion with recall-asymmetric matching already exists (sweep found none in the LALM/VLM long-context space) |
| M3 SCOUT | Retrieval heads (F22; arXiv 2605.27243 VLM); Mamba/GLA; attention-distillation-for-pruning (MInference-style); SpeechPrune | **Cross-architecture distillation of retrieval-head attention into a linear-time query-FiLM'd scanner**, removing the quadratic prefill that all head-reading methods still pay; audio modality unclaimed entirely | A published "distill retrieval heads into an SSM localizer" (none found); or G1 shows no audio heads exist |
| M4 AV-ARBITER | Submodular video summarization (classic); per-modality pruners (all of wiki §2); AudioKV | **Cross-modal, token-cost-aware, query-conditioned budget arbitration** with cross-modal redundancy handled inside a facility-location objective + approximation guarantee; no existing method allocates across A↔V | A 2026 omni-model paper doing joint AV token budgeting (none found in sweep) |
| M5 PRISM | ORCA (orthogonal connector groups); speech disentanglement/VC literature; dual-stream codecs | A **dual-RATE factorized connector** where the paralinguistic channel is priced out of pruning by arithmetic, with augmentation-defined equivariance (label-free) and interpretable coordinates; framed as a compression LICENSE, not an understanding gain | If ORCA-style groups already survive pruning as-is (cheap to test — add as ablation), or a dual-rate LALM connector appears |
| M6 FORGE | VLAT (static layouts); AudioMarathon construction; automatic-curriculum RL (bandit LP); dense-supervision RL | Closed-loop **bandit curriculum over long-context composition structure** + **prefix-subtotal/splice-additivity supervision** with a length-transfer-by-invariance argument; composition prior art is static and endpoint-supervised | If the curriculum and subtotal diff-in-diffs come back < +0.03 (then it's engineering, not a contribution — the probe decides) |
| M7 EARSHOT | SpeechPrune (similarity pruning); AudioKV (head-aware); cascade/abstention literature | Budget spent by **predicted decision-impact (VOI = expected answer KL)**, distilled from free teacher-disagreement labels — relevance≠impact is the claim; no audio method scores impact | If the oracle-VOI probe shows relevance-ranking ≈ VOI-ranking on this substrate (then M7 reduces to D2 — report and fold) |

*All release claims inherit from the 2026-07-08 verification pass (CG-AV-Counting, EC-Bench, UnAV-100,
AudioMarathon, DESED/AudioSet-Strong, AV-Reasoner checkpoint = verified hosted; LAT-Chronicle, VCBench,
VoiceGiraffe = traps, used nowhere above). The engineer re-verifies every load-bearing release + prior-art
claim before any bar is frozen, per protocol.*
