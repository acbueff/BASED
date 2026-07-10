# Research prompt — BASED-MM: find an AUDIO/VISUAL long-context method that BEATS the baselines (a METHODS paper)

*Human-directed research-ideation task (2026-07-08), opening the **multimodal** push of the BASED program. The
first probe-week (text + a video + a document lane) ended with **every lane a negative or a data-block** — a
strong cross-modal audit paper, but NOT the methods win the mission demands. The human is re-asserting the HARD
RULE: **we must produce a methods paper — a novel system that beats the standard long-context baselines in the
domain of audio and/or visual LMs.** The scope MAY be narrowed to one specific problem, but the outcome must be
a WIN, not a boundary. This prompt asks you (the research agent) to review the current literature, then
**generate, red-team, and RANK concrete architectures AND training regimes** that get us there. STAGED
ideation: the engineer validates every load-bearing claim (and every dataset's RELEASE) before any build.*

---

## §0 — The mission, and the HARD RULE (non-negotiable; it governs everything below)

**Goal.** Produce a **strong methods paper**: a NEW long-context method for **audio (LALM)** and/or
**visual/video (VLM)** models that **BEATS the standard multimodal long-context baselines on accuracy — OR
generalizes across long-context MM tasks better than any of them.** The scope may be tightened to a single
problem/task-family, but the honest outcome must be a win.

**THE HARD RULE (repeat it to yourself for every direction you consider):**
> Every direction MUST have a concrete **WIN STORY**: (a) *which* baselines it beats, (b) on *what* task family
> / **released** benchmark, and (c) the **mechanism** by which it beats them — the thing the baseline
> *structurally cannot do* that the method can. A direction whose most honest outcome is "characterize a
> boundary," "match the baseline," "win only where the base model has collapsed," or "you wrote a
> parser/extractor" is **REJECTED — do not propose it.** If you cannot state in one sentence why the method
> beats **cascaded-caption-aggregation + a strong reasoner** (the multimodal "BM25") on a real task family,
> discard it before writing it down.

**The "why would anyone use this?" test (apply to every direction, answer in one sentence).** A passing answer
names a task family where the method is measurably the best option a practitioner would reach for. Failing
answers: "you have a weak base," "a frontier model isn't available," "it ties the baseline but is cleaner."
**This test sank the predecessor program (HASTE) and it is the reason a bare accuracy win is not enough** — see
§1's lesson (d). A win on a contrived task nobody runs is not a win.

**Two hard constraints that are NEW this round and bind every direction:**
1. **RELEASED DATA ONLY.** The last probe-week lost its entire audio lead to *VoiceGiraffe* — a real paper
   whose data is unreleased (repo 404). **Every direction must name a benchmark that is downloadable TODAY and
   you must verify the release from the actual repo/HF, not the paper's promise.** "Real paper ≠ released
   dataset" is the first thing to check, every time. A direction resting on unreleased data is DEAD on arrival.
2. **A WORKING BASE, at working scale.** 3B on the current RTX PRO 6000 (96 GB) as default; 7–8B via HPC where
   a direction needs it. The win must come from doing something the working base + the baseline panel cannot —
   never from propping up a base that has already collapsed.

## §1 — What BASED has already MEASURED (internalize these; do not repeat the dead ends)

These are empirical results from HASTE (text prior-art) and from the BASED probe-week just closed. They sharply
constrain where a multimodal win is even *possible*. Read them as the map of the minefield.

**The central probe-week finding — THE EXTRACTION WALL (F1, the most important constraint):**
On the two lanes that ran on FIT, released substrates, the pattern was identical and decisive:
- **LEDGER-V** (video event-counting/enumeration, EC-Bench): the gold-span → Python **oracle scored 1.000**;
  a plain reader/eater ~0.02–0.05; the method **DIED on the ≤9B VLM's within-span instance recognition**
  (count precision 0.984 but question-level 0.298 < 0.45, driven by within-span **under-recall** 0.488).
- **PIXLEDGER** (long-document cross-fact numeric aggregation, DocFinQA): the gold-program **oracle = 1.000**
  (exec round-trip 0.997); a plain reader = 0.000; the method **DIED on the ≤9B extractor** (operand
  precision 0.162 / gold-fact recall 0.256 / question-level 0.047).
> **The lesson:** the executable/aggregation *crux* is NOT the wall — a coverage-guaranteed **≤9B
> record-EXTRACTOR that cannot produce clean records even when handed the exact gold evidence window** is. This
> is the SCC ~0.78 "unverified-per-record" wall recurring under execution-amplification, now in VIDEO and
> DOCUMENTS. **CONFOUND (be honest): both extractors were the same model family (Qwen2.5, 7B-class)** — so F1
> is a working-scale *hypothesis*, not a proven law. **Implication for your directions:** a "verify-then-extract-
> then-aggregate with a frozen ≤9B extractor" method is a known loser in this family. A winning method must
> EITHER (i) make the extractor/perception itself the trainable contribution and demonstrably lift extraction
> fidelity (a training-regime win at the exact wall), OR (ii) avoid a brittle discrete-extraction bottleneck
> altogether (end-to-end / memory / architecture), OR (iii) win on the accuracy–cost Pareto where accuracy
> holds. **Test the confound too: does a non-Qwen ≤9B extractor break the wall?** — that is itself a cheap,
> high-value probe.

**The other probe-week outcomes (what worked / what didn't):**
- **C1-TTT** (text test-time-training, OOLONG-synth): a **lane-triage negative** — and it carries the
  program's most hopeful datum: **the composed panel is genuinely WEAK on aggregation** (5-arm max 0.269,
  bm25 > full-context: the reader gains nothing from seeing the whole context). **Headroom EXISTS.** The lane
  died only because qTTT was un-adjudicable cheaply (replication on a 75K-token benchmark exceeds a 1–2
  GPU-day budget) and EASE-style evidence-supervision adds ≤1.9pp — NOT because the opening isn't real. The
  aggregation opening is open; the question is a mechanism that actually exploits it.
- **LEDGER + QRHEAD-A** (native hour-scale audio): **data-BLOCKED**, not killed (VoiceGiraffe unreleased; no
  released fallback preserves the hour-scale headline). The *method* is portable; the *substrate* isn't there.
- **HASTE (text prior-art), the closed dead-ends — do NOT re-propose:** query-blind salience selection; a
  pooled-query MLP scorer over residual states (+0.014 only); high-ratio soft compression (parity only <~50×);
  the two-lane "gist" lane; decoder-native bridge-following selection (D1: the decoder's attention does NOT
  follow a bridge to a non-query-matched hop; the READER was the bottleneck, not selection).
- **HASTE, the live positive asset (F22):** a frozen decoder's **own attention heads carry a genuine
  query-DEPENDENT signal** (100% vs ~40% gold recall with wrong query). Untapped in the MM setting — is there
  a multimodal retrieval-head readout that localizes evidence in hour audio / long video without steering?
- **THE WALL (HASTE F41/O13):** on single-hop factoid QA, dense retrieval = the oracle → no selector wins
  there. The MM analogue: **short-clip, single-domain classification is near-saturated** (music-genre ~100 F1).
  Do not build a method whose only win is on the WALL.

## §2 — The multimodal baselines to beat, and exactly where each is weak (the target)

You must beat these honestly, not strawmanned. The wiki catalogs them in full — read
`based-wiki/wiki/overview.md` (baseline catalog) and `based-wiki/wiki/synthesis/where-to-beat-baselines-mmllm.md`.
For each, know its weakness — that is your opening:

- **Cascaded caption aggregation ± a strong reasoner (the multimodal "BM25" — the baseline that matters most).**
  Sliding-window caption → concatenate → (optionally a strong external LRM) answers. STRONG and *brutal*: on
  VoiceGiraffe it lifts open-source LALMs ~37% → ~55%; matching it is NOT a contribution. **WEAK — its
  information bottleneck:** captions lose paralinguistics, exact timing, subtle sound distinctions, and
  cross-segment state. It is fatal on **temporal localization, paralinguistic/pitch, audio-event, and
  sparse-event tracking**. *This bottleneck is your primary opening.*
- **Full-context E2E model (LALM/VLM reads everything).** STRONG when the model natively handles the length
  (e.g. a strong Omni model at minute scale). WEAK: extreme length (token blow-up — audio ~12.5–25 tok/s ⇒ a
  5-min clip ≈ 7,500 tokens; long video is worse), lost-in-the-middle, and genuine long-range synthesis.
- **Token pruning at prefill** (FastV, DART, Frame, Random). Frees compute; **attention/redundancy pruning
  breaks temporal cues** (FastV deleted brief phonetic tokens and collapsed ASR); the audio-safe **Frame**
  (time-aligned) is the Pareto baseline to beat on the efficiency front.
- **KV-cache eviction at decode** (SnapKV, H2O, TOVA, KNorm, StreamingLLM). Cuts memory; aggressive eviction
  disrupts temporal coherence; SnapKV's neighbor-preserving clustering is the strong baseline.
- **RAG over captions / segments.** Cheap; misses cross-segment multi-hop evidence (the A5 opening).
- **Position/context extension** (Partial-YaRN for audio, VideoRoPE/TMRoPE for video). A cheap, training-free
  lever — a *component* you can stack, and a baseline if your contribution IS an extension scheme.

**The BM25-analogue lesson:** just as text BM25 is embarrassingly hard to beat, **cascaded-caption+LRM is the
embarrassingly-strong MM baseline.** A BASED-MM win means beating *that* on a family where its bottleneck
loses — on a working base, for a reason a practitioner cares about.

## §3 — The methodology discipline (the program's crown jewel — carry it into every direction)

Every direction you propose must come with these; they are what turn ideation into a *believed* result. (The
freeze/pin discipline is why a BASED negative is trustworthy — and why a BASED win will stick.)

- **The ceiling / oracle gate (the O13 lesson — mandatory, stated per direction, BEFORE any build).** Establish
  the direction's achievable ceiling on the target family and check it clears the baseline panel:
  - **Selection/extraction-class** (localize evidence → read/aggregate): the oracle = ideal
    localization/extraction (gold spans/regions → the task head). Does the oracle beat the baseline panel on
    the family? **And — the F1 correction — does the method's OWN ≤9B perception/extraction get anywhere near
    that oracle?** The probe-week proved oracle ≫ baseline is necessary but NOT sufficient: LEDGER-V and
    PIXLEDGER both had ~0.75–0.88 of oracle headroom and still died because the ≤9B extractor couldn't fill it.
    If your win depends on a frozen ≤9B extractor producing clean records, you must show why it won't hit F1.
  - **Architecture / training-regime / end-to-end** methods: state the analogous ceiling (the method's own
    upper bound / a skyline oracle) AND a **feasibility check** (does the paradigm run at the target
    length/scale on 3B@96 GB or 7–8B@HPC? what is the token budget?), and argue why it beats full-context AND
    cascaded+LRM on the family. A direction whose best conceivable version still ties the baseline is DEAD.
- **Cheapest decisive experiment first (ideally zero-train).** The cheapest kill-or-greenlight probe that
  measures the *premise* before the method is built. The strongest ones this program has run cost no GPU (an
  ablation read, a panel-ceiling measurement). Design yours to be killable cheaply.
- **Pre-registered success bar, frozen.** A concrete paired-statistics bar decided BEFORE the run — e.g.
  `method − max(cascaded+LRM, E2E-full, pruning, KV-eviction, RAG) ≥ +X`, 95% paired-bootstrap/McNemar CI > 0,
  on a named RELEASED benchmark. Bars get frozen (git commit + `chmod 444` + sha256-pin in a verdict tree) so
  no run can move the goalpost. **Never average across task families** — report per family.
- **Honest, complete baseline panel + wrong-query / ablation controls**, all on the same trials. The
  wrong-query (shuffled-question) control is mandatory: a mechanism that "wins" under a wrong query is an
  artifact.
- **The panel-translation must be defended.** "The composed panel" is crisp for text; for audio/video/docs it
  is a *translation* (cascaded-caption / CLAP-retrieval / transcript-BM25 / frame-sampling / ColQwen / VLM).
  State your panel explicitly per modality and argue a reviewer accepts it as "the baseline."
- **Cross-family sanity, not a self-consistent loop.** Every judgment in the prior probe-week was
  Claude-generated (proposer → Fable review → consolidation). Load-bearing bars/claims should get a
  cross-family review (e.g. gpt-5.3-codex) before they are treated as external-grade. Build that in.

## §4 — Seed directions to develop, red-team, and RANK (generate others; each MUST pass the HARD RULE)

The human explicitly wants **multiple architectures AND training regimes**. For EACH direction give the full §7
packet: mechanism; WIN STORY (§0); the ceiling/oracle gate (§3, incl. the F1 extractor check); whether it beats
cascaded+LRM / E2E-full / pruning / KV-eviction / RAG (not just a raw E2E model); the RELEASED benchmark (verify
it downloads); the cheapest decisive experiment + pre-registered bar; the honest failure mode; the one-sentence
"why use this"; compute + 3B-vs-7B. Ground every one in the wiki (§6) and cite the A#-frontier it targets.

**Architecture-family seeds:**
1. **Persistent episodic memory for long audio/video (A5 — the biggest measured opening).** Give an E2E
   LALM/VLM a streaming write/retrieve memory of sparse events so state persists over hour-scale context.
   WIN STORY: beat cascaded+LRM on event-tracking / sparse-event aggregation *and* preserve Tier-1 perception
   (where the caption bottleneck loses). Oracle = gold-event memory. This is a *native end-to-end* mechanism —
   it does NOT route through a brittle discrete extractor (dodges F1). Released-substrate question: what
   supports it TODAY (see §6 — AudioMarathon minute-scale, EC-Bench video, long-video benchmarks) since
   VoiceGiraffe is unavailable?
2. **Temporally-structured token/KV compression (A3 — a Pareto win).** A pruner+eviction policy that respects
   audio's *temporal continuity* / video's spatio-temporal redundancy (unlike vision-native FastV/DART, which
   destroy audio cues). WIN STORY: dominate Frame/SnapKV on the accuracy–latency/memory Pareto on a released
   benchmark while HOLDING accuracy. Honest note: efficiency alone fails the hard rule unless accuracy is at
   least held — a faster-but-worse method does not count; the win is the Pareto frontier.
3. **Representation + window stack (A6/A4/A3).** Continuous audio latents (fewer tokens/sec) + a
   modality-decoupled position extension (Partial-YaRN / VideoRoPE) + a memory or compression layer — attack
   cost and length at three levels while holding accuracy. WIN STORY: beat E2E-full AND cascaded+LRM at a
   length the base can't natively handle, at a working size.
4. **Multimodal retrieval-head readout (the F22 asset, ported).** Read the model's own attention heads to
   localize sparse evidence in hour-audio / long-video WITHOUT steering vectors, then zoom-and-answer.
   WIN STORY: a localization mechanism that beats CLAP/caption-dense retrieval at fixed audio-seconds. Honest
   risk: this is a *localization* mechanism on an *aggregation* opening — state whether localization is even
   the bottleneck (the probe-week says extraction/recognition, not localization, was the video wall).

**Training-regime seeds (the human specifically wants these — a training change, minimal/no architecture change):**
5. **Evidence-supervised perception/extraction fine-tuning at the exact F1 wall.** The probe-week's kills were
   ≤9B *extraction* failures. A training regime that supervises the ≤9B perception module to produce
   coverage-guaranteed records (recall-optimized, not top-k) is a direct attack on the measured wall. WIN
   STORY: a fine-tuned ≤9B extractor that lifts within-span recall / operand precision enough to clear the
   aggregation task the frozen extractor failed — the mechanism cascaded+LRM lacks (it never sees the raw
   signal). Honest contrast: EASE-style evidence-supervision added only ≤1.9pp in text; you must argue why the
   MM signal (raw audio/pixels vs a caption) gives more headroom, and show the diff-in-diff isolating the
   supervision delta.
6. **Coverage/recall-optimized decoding or objective for aggregation.** Retrieval/top-k systematically
   under-recalls dispersed evidence; the video wall was under-recall. A training or decoding objective that
   optimizes *coverage of the answer set* (submodular / diversity-aware / recall-first). WIN STORY: beat
   RAG/caption-aggregation on "list-all / count / set" queries where recall is the binding constraint.
7. **Connector re-training to preserve paralinguistics/timing (A6).** Q-Former-style connectors collapse and
   lose exactly the cues cascaded+LRM also loses. A training regime (orthogonal connector, contrastive
   cue-preservation) that keeps paralinguistic/temporal cues. WIN STORY: beat cascaded+LRM on
   paralinguistic/pitch/temporal-localization families precisely because it retains what captions discard.
8. **Long-context curriculum / length-extrapolation / context-ordering training (data-centric, no arch change).**
   A synthetic-data or ordering recipe that defeats lost-in-the-middle / extends usable window. WIN STORY: a
   cheap, deployable training change that beats the baseline panel at length — the "why use this" is that it
   drops into an existing model.

## §4b — Required paradigm coverage (do NOT let the portfolio collapse to one family)

The seeds lean toward memory + efficiency + supervised-perception. That is a prior, not a boundary. **You are
REQUIRED to develop at least THREE directions spanning DISTINCT paradigm families**, held to the same §0 hard
rule and §3 ceiling gate — at minimum: (i) an **end-to-end / memory-architecture** direction, (ii) a
**training-regime / data-centric** direction, and (iii) an **efficiency / representation** direction. Mine
beyond this list (recurrent/SSM-hybrid MM readers, learned MM retriever as the contribution, native-sparse or
hierarchical attention for long video, agentic/iterative MM reading done cheaply). If, after honest analysis,
the single best direction is one family, say so and defend it — but show you *tried* the others and why they
rank lower. The mandate is to find the winning method wherever it lives.

## §5 — The adversarial meta-questions you MUST answer (be your own harshest reviewer)

For the TOP-RANKED direction especially:
1. **Oracle gate + the F1 check:** does the oracle beat the baseline panel on the family (quote headroom), AND
   does the method's own working-scale perception/extraction get near it? (If it depends on a frozen ≤9B
   extractor, why won't it hit the F1 wall that killed LEDGER-V and PIXLEDGER?)
2. **The data is RELEASED:** name the exact benchmark and confirm it is downloadable TODAY (repo/HF, not the
   paper). No VoiceGiraffe repeats.
3. **The family is REAL and the win beats the RIGHT baseline:** does it beat **cascaded-caption+LRM** (the MM
   BM25) and E2E-full — not just a raw/weak E2E model? A win only over a weak base invites "just cascade it."
4. **Working base, working scale:** 3B/7B that reads competently; not a collapse-regime artifact.
5. **"Why would anyone use this?"** — the one sentence. If it invokes a weak base, an unavailable frontier
   model, or a contrived task, fail it. (Recall lesson (d): a bare accuracy win on a task nobody runs re-earns
   HASTE's rejection.)
6. **The honest failure mode + the cheapest experiment that targets it:** what single result would show this
   does NOT beat the baseline? The §3 cheapest probe should measure exactly that.

## §6 — Resources + constraints

- **The BASED-MM wiki (`based-wiki/wiki/`) — your primary literature map. Read at minimum:**
  - `overview.md` — the A1–A6 frontier, the baseline catalog, the WALL vs the OPENINGS.
  - `synthesis/where-to-beat-baselines-mmllm.md` — the buildable wins (P1 memory / P2 compression / P3 stack).
  - `synthesis/efficiency-for-long-mm-context.md` — why vision efficiency tricks don't port to audio (A3).
  - `based-integration.md` — every ingested source → a BASED aim (A#).
  - `concepts/` — cascaded-vs-e2e-inference, long-range-memory-persistence, multi-hop-audio-reasoning,
    audio-token-pruning, kv-eviction, discrete-vs-continuous-audio-tokens, positional-extension, video-rope,
    q-former-connector, retrieval-augmentation, visual-token-reduction.
  - `entities/` (models: qwen2.5-omni / qwen3-omni / salmonn / audio-flamingo-3 / phi-4-multimodal / whisper /
    calm; benchmarks: audiomarathon / voicegiraffe / mmlongbench / mmau / air-bench / audiobench / blab;
    tools: fastv / dart / snapkv / streamingllm / h2o / tova / kvpress), and `comparisons/`, `math/`, `index.md`.
  - **Follow the `Ideas for BASED` section on every paper page** — each names a borrowable technique + its A#.
- **Released-benchmark reality (verify each yourself before relying on it):** the probe-week confirmed
  **EC-Bench** (video, released), **DocFinQA / CiteVQA / MMLongBench-Doc** (documents, released),
  **AudioMarathon** (audio, ≤5 min, released), **MMAU / AIR-Bench / AudioBench / BLAB** (audio, released).
  **VoiceGiraffe is UNRELEASED — do not build on it** (release-watch only). Prefer a benchmark whose gold is
  clean and machine-checkable (the LongDocURL "prose-not-records" trap cost a lane — validate the gold shape
  before trusting an oracle).
- **The prior BASED work (read for what worked / didn't):** `research/ORCHESTRATION.md` (the probe-week board +
  verdicts), `research/agent_logs/X-CONS.md` (the consolidation + Fable's final review),
  `research/design_notes/{ledger_v_result,pixledger_docfinqa_result,c1_ttt_result}_2026-07-07.md`,
  `research/retro_session_2026-07-07.md` (the strategic lessons — apparatus-vs-work, correlated risk,
  why-use-this), and `research/HANDOFF_PROMPT_2026-07-07_RESULTS.md`. `MISSION.md` = the charter/hard rule.
- **The web** — recent (2025–2026) audio/video long-context method papers, benchmarks, leaderboards. Cite
  specifics; verify releases.
- **Reusable harnesses** (`BASED/scripts/`, `evaluation/`): matched-budget + oracle machinery, retrieval
  baselines, paired-bootstrap stats, and the probe-week's MM loaders/verdict-trees (EC-Bench, DocFinQA) —
  reuse where possible; a new decisive experiment should lean on them.
- **Scale:** 3B on the current 96 GB GPU (default); 7–8B via HPC if a direction requires it. Working base only.
- **GPU is human-gated:** build + self-test on CPU with mockable model calls; STOP at the GPU gate and print the
  run command. Do not launch a GPU run without explicit sign-off.

## §7 — Deliverable (what you return)

A **ranked list of candidate directions spanning ≥3 distinct paradigm families** (≥1 end-to-end/architecture,
≥1 training-regime/data-centric, ≥1 efficiency/representation), each tagged with its paradigm and each with:
(1) mechanism; (2) the WIN STORY (baseline beaten, family, the mechanism the baseline lacks); (3) the
**ceiling/oracle gate** incl. the **F1 extractor check** (for selection/extraction: does the oracle beat the
panel AND can the working-scale perception reach it; for architecture/training: the achievable-ceiling +
feasibility/token-budget argument); (4) whether it beats **cascaded+LRM / E2E-full / pruning / KV-eviction /
RAG** — not just a raw E2E model; (5) the **RELEASED** benchmark (state that you verified the download) + the
cheapest decisive experiment + a **pre-registered success bar**; (6) the honest failure mode; (7) the
one-sentence "why use this"; (8) compute cost + 3B-vs-7B (+ HPC if needed).

Then: **ONE top recommendation**, its single cheapest decisive de-risking experiment (ideally zero-train, on the
existing harness where applicable), and the pre-registered bar it must clear. Rank by
`P(beats cascaded+LRM on a real released family) × P(beats E2E-full + pruning + KV-eviction + RAG) ×
P(the working-scale method reaches its own oracle — the F1 test) × cheapness-to-de-risk × methods-paper-strength`.

Flag any direction that collides with a §1 closure, depends on unreleased data, or fails the §0 HARD RULE, and
say so rather than smuggling it through. Where useful, propose whether an idea is best framed for **audio**,
**video/visual**, or **cross-modal**, and whether the scope should be narrowed to one problem for a first win.
**The engineer validates every load-bearing empirical claim — and every dataset's RELEASE — against source
before any build.**

---

*Discipline reminders: this is a METHODS paper — a win, not a boundary. Beat cascaded-caption+LRM (and E2E-full,
pruning, KV-eviction, RAG) on a real RELEASED family, on a working base, for a reason a practitioner would care
about — or report honestly that a direction cannot, and move on. Remember F1: the ≤9B extractor, not the
aggregation, was the wall — a winning method must beat it, avoid it, or make it the contribution. No direction
survives that fails the oracle gate or rests on unreleased data.*
