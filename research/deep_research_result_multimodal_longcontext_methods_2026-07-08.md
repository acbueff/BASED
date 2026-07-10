# Deep research result — BASED-MM: ranked directions for a winning multimodal long-context METHOD (2026-07-08)

*Response to `PROMPT_find_a_winning_multimodal_longcontext_method_2026-07-08.md`. Sources: the full
`based-wiki/wiki/` digest, the probe-week record (`ORCHESTRATION.md`, `X-CONS.md`, the three design notes, the
retro), and a fresh 2025–2026 web literature + release-verification pass (every load-bearing dataset checked
against the live HF/GitHub API **today**, not the paper's promise). All external claims below are tagged
[WEB-VERIFIED] (checked against the live repo/API today) or [PAPER] (read from the paper, engineer must
re-verify numbers before freezing bars).*

---

## §0 Executive summary

**Top recommendation: D1 — "COUNTLEDGER": a recall-supervised perception fine-tune at the exact F1 extraction
wall, plugged into the already-built executable ledger, aimed at long-video/audio-visual event counting &
enumeration (CG-AV-Counting + EC-Bench).** It is the only direction where (a) the oracle gate is already
MEASURED at 1.000 with +0.80–0.89 headroom on our own harness, (b) the wall it attacks is quantified (within-span
recall 0.488), (c) the training substrate and both benchmarks are verified-released today, (d) published prior
art (AV-Reasoner, CVPR'26) *proves the wall is trainable at 7B* while leaving ~50 points of headroom below
human, and (e) **the frontier is not a competitor** — Gemini 2.5 Pro scores 40.8 vs human ~85 on
CG-AV-Counting, so "just use a frontier model" fails, which repairs the why-use-this defect the retro flagged
for the LEDGER-V pivot.

Its single cheapest de-risking experiment is **zero-train** and reuses the frozen LEDGER-V harness: re-run the
within-span extraction leg on EC-Bench gold spans with (i) denser within-span sampling (12→48 frames + audio
track) and (ii) a non-Qwen ≤9B extractor (InternVL3.5-8B), measuring how much of the 0.488 recall deficit is
sampling/model-family artifact vs true perception ceiling. Decision rule pre-registered in §D1.

The portfolio below spans the three required paradigm families: **training-regime/data-centric** (D1, D5),
**efficiency/representation** (D2, D6), **end-to-end / architecture / inference-mechanism** (D3, D4). Ranked
list in §2; full packets in §3; the §5 adversarial answers for D1 in §4.

---

## §1 What changed since the probe-week (fresh literature + release facts that bind the ranking)

**1a. The released-substrate map (all verified against live HF/GitHub API today, 2026-07-08):**

| Substrate | Verified state TODAY | Verdict |
|---|---|---|
| **AudioMarathon** `Hezep/AudioMarathon` | public, ungated, **20,390 files incl. all WAV/FLAC audio hosted on HF**; 10 tasks, 90–300 s | ✅ FULLY RELEASED (the only fully-hosted long-audio bench) [WEB-VERIFIED] |
| **CG-AV-Counting** `CG-Bench/CG-AV-Counting` | public, gated=**auto** (click-through), **videos hosted on HF** (`videos.zip.part000–032` + `ref_videos.zip`), `cg-av-counting.json`; 1,027 Qs / 497 videos >10 min, clue + reference-interval annotations | ✅ RELEASED (auto-gate only) [WEB-VERIFIED] |
| **EC-Bench** `vai-org/EC-Bench` | public; **annotations only** (`video_info.json`, 1,699 rows with YouTube URLs); loader + skiplist already exist in `scripts/ecbench_data.py` | ✅ annotations / ⚠️ media via yt-dlp at ~50 KB/s (known, survivable — probe-week did it) [WEB-VERIFIED] |
| **UnAV-100** `ttgeng233/UnAV-100` | public, **raw videos hosted on HF** (`unav_raw_videos.tar.gz.part_00+`) + train/val/test parquet; dense AV event spans, 10k videos | ✅ RELEASED training substrate [WEB-VERIFIED] |
| **AV-Reasoner-7B** `lulidong/AV-Reasoner-7B` | checkpoint public on HF; training recipe + eval code at `github.com/AV-Reasoner/AV-Reasoner` (data = conversion scripts over released sets) | ✅ baseline model reproducible [WEB-VERIFIED] |
| **BLAB** `oreva/blab_long_audio` | public; **QA JSONs only — audio NOT hosted** (YouTube URLs per item; `snv_*.opus` referenced but fetched by loader) | ⚠️ PARTIAL: subset feasible via yt-dlp; whole 833 h infeasible at our bandwidth [WEB-VERIFIED] |
| **LAT-Bench** `mcshao/LAT-Bench` | public; task JSONLs hosted (EN + CN TAG/DAC/TAC); **audio via bilibili URLs** in meta | ⚠️ friction + rot risk; EN subset ~200 h source [WEB-VERIFIED] |
| **LAT-Chronicle** (1.2k h training set) `mcshao/LAT-Chronicle` | HF repo contains **README + figures ONLY — no task files, no audio** | ❌ **NOT actually released — a VoiceGiraffe-style trap. Do not build on it.** [WEB-VERIFIED] |
| **VCBench** (streaming counting, arXiv 2603.12703) | `github.com/buaaplay/VCBench` → **404 via GitHub API**; no matching HF dataset found | ❌ UNVERIFIED/unreleased — watch-list only [WEB-VERIFIED] |
| **VoiceGiraffe** | unchanged: repo 404 | ❌ still dead (release-watch) |
| OVR (DeepMind, 72K repetition annotations) | JSONs on GCS; **videos = Kinetics/Ego4D** (YouTube rot / license gate) | ⚠️ annotations released, media friction [WEB-VERIFIED] |
| AudioTime / TACOS / AudioSet-Strong / DESED | released (AudioTime 5k train via GitHub; DESED copy already inside AudioMarathon HF repo; AudioSet-Strong labels from Google + audio via `agkphysics/AudioSet`) | ✅ usable audio-side training substrates [WEB-VERIFIED at repo level] |
| Partial-YaRN + VLAT code | `github.com/yophis/partial-yarn` (EACL 2026) | ✅ released component [WEB-VERIFIED] |

**1b. New prior art that moves the openings (2025–2026):**

- **AV-Reasoner (CVPR 2026, arXiv 2506.05328)** [PAPER]: GRPO + curriculum (QA → grounding → counting) on
  Ola-Omni-7B lifts CG-AV-Counting **Long Acc 25.33 → ~35.8**; Gemini 2.5 Pro = 40.8, Gemini 2.5 Flash = 36.9,
  GPT-4.1 = 27.2, Qwen2.5-VL-7B = 20.8, human ≈ 85. Two load-bearing lessons: (i) *the F1-type wall responds
  to training at 7B* — +10.5 pts from related-task RL with almost no counting-specific data; (ii) their own
  headline negative: "**reasoning in the language space fails to bring gains OOD**" — which is precisely the
  argument for our *executable* (non-language) aggregation + trained perception split.
- **EC-Bench paper (arXiv 2603.29943)** [PAPER]: best model counting 23.74% / enumeration 29.98% vs human
  82.97/78.57; **enumeration-first prompting and denser frame sampling both give consistent zero-train gains** —
  direct support for the D1 cheap probe's premise that part of the within-span recall gap is sampling, not
  perception.
- **Multimodal retrieval heads exist and work zero-shot** ("Can Retrieval Heads See Images?", arXiv
  2605.27243) [PAPER]: 4.4–10.2% of heads carry 50% of retrieval mass in Qwen3-VL; masking top-5% collapses
  MMLongBench-Doc 48.2→5.7; head-scores do *document page retrieval* +7.7 R@1 over the best baseline,
  training-free. This validates the F22 port mechanism — **and it leaves the audio modality unclaimed** (they
  did text+image documents). Window for QRHEAD-A-style audio work is narrowing but open. Also "CoRe heads"
  (arXiv 2606.05843) — same sparsity story, acceleration angle.
- **Audio-native efficiency is being colonized**: **AudioKV** (arXiv 2604.06694) [PAPER] does audio-critical
  head-aware KV compression on Qwen-Omni (ASR/ST focus; **code "released after acceptance" — not out**);
  **FastSLM** (hierarchical temporal abstraction, 1.67 tok/s); **SpeechPrune** (audio-text similarity pruning).
  The A3 lane is live but a pure "audio-aware eviction" contribution now needs a *query-conditioned* or
  *task-QA* angle to stay novel.
- **Streaming/memory video is crowded at the top**: video-SALMONN S (TTT memory, 8B, >3 h @1 FPS, 74.2
  Video-MME) [PAPER], StreamingVLM (MIT-Han, SFT-aligned sink+window cache), FluxMem (CVPR'26, training-free
  hierarchical memory), InfiniPot-V, ProVideLLM. A generic "episodic memory beats full-context on long-video QA"
  paper is no longer a clean opening at 3–8B. **But every one of these still fails state-maintenance/counting**
  (the EC-Bench/CG-AV numbers above are *with* such models in the field) — the opening that remains is the
  *task family*, not the memory mechanism per se.
- **Temporal-audio training is being colonized**: LAT-Audio (Qwen3-Omni FT + global-to-local tool reasoning;
  its training set is the unreleased LAT-Chronicle), TimeAudio (temporal tokens + AudioSet-Strong/TACOS/
  AudioTime SFT). An audio *temporal-grounding SFT* paper per se is taken; the recall/aggregation-objective
  angle is not.
- **Working-base note**: Qwen3-Omni-30B-A3B (MoE, 3B active, Apache-2.0) runs in BF16 at ~79 GB for short
  inputs — usable on the 96 GB rig only for short-context arms (e.g., as the panel's captioner via
  Qwen3-Omni-30B-A3B-**Captioner**, ≤30 s windows), NOT as a long-context base. Defaults stay Qwen2.5-Omni-3B /
  Qwen2.5-VL-3B (+7–8B via HPC) [WEB-VERIFIED model cards].

**1c. Consequences for the seed list (§4 of the prompt):**
- Seed 1 (hour-scale episodic memory, audio): **still substrate-blocked for the hour-scale headline** — no
  released hour-scale audio benchmark with hosted audio exists (BLAB partial/narrow, VoiceGiraffe dead,
  LAT-Chronicle a trap). Survives only in its video form, folded into D4 (ranked honestly low — crowded).
- Seeds 5+6 (evidence-supervised extraction + recall-optimized objective): merge into **D1** (top pick).
- Seed 2 (temporally-structured compression): survives as **D2** with a query-conditioned twist (AudioKV
  colonized the query-agnostic version).
- Seed 4 (retrieval-head readout): survives as **D3**, audio-first (VLM version now published; audio open).
- Seed 7 (connector/paralinguistics): survives as **D5**, ranked mid — released long-form paralinguistic evals
  are thin (AudioMarathon ER/SAR/SER are the usable released targets).
- Seed 3 / seed 8 (representation+window stack, curriculum/extension): **component-ized** — Partial-YaRN+VLAT
  is now *published with code*, so an extension scheme alone is no longer a contribution; kept as D6 (stack
  component / ablation arm), plus the honest note below.

---

## §2 The ranked portfolio (one line each; full packets in §3)

Ranking key = P(beats cascaded+LRM on a real released family) × P(beats E2E-full + pruning + KV-eviction +
RAG) × P(working-scale method reaches its own oracle — the F1 test) × cheapness-to-de-risk ×
methods-paper-strength.

| # | Direction | Paradigm family | Modality | Verdict-driving facts |
|---|---|---|---|---|
| **D1** | **COUNTLEDGER: recall-supervised segment-perception fine-tune + executable ledger for event counting/enumeration in long video (AV)** | **training-regime / data-centric** (the perception SFT is the contribution; ledger already built) | audio-visual video | Oracle 1.000 measured; wall quantified (0.488); AV-Reasoner proves trainability & is the published bar; both benchmarks + training data verified released; frontier ≈40 ≪ human ≈85 |
| **D2** | QUERY-KEEP: retrieval-head-guided, query-conditioned audio token/KV retention that holds accuracy while dominating the Frame+SnapKV Pareto | **efficiency / representation** | audio | AudioMarathon fully hosted incl. its own pruning/eviction panel; F22 mechanism ported to retention policy; AudioKV (concurrent, unreleased code) must be cited/reimplemented |
| **D3** | QRHEAD-A-LITE: training-free audio retrieval-head readout → localize-zoom-answer on long-audio temporal localization | **architecture / inference mechanism** (end-to-end model unchanged; a new readout path) | audio | Ratified QRHEAD-A bars inherit; VLM analogue now published (validates premise, shrinks novelty); benchmark substrate is the weak link (BLAB/LAT-Bench = URL friction) |
| **D4** | Streaming event-state memory (state tokens / tally registers) for online counting | **end-to-end / memory architecture** | video (AV) | The honest e2e entry; crowded field, expensive training, 3B feasibility unproven — ranked below D1 which attacks the same family cheaper |
| **D5** | Cue-preserving connector re-training (ORCA-style orthogonal / contrastive paralinguistic objective) | training-regime (architecture-light) | audio | Real opening (pitch 37.8% open-source; AudioMarathon ER 39.6 / SAR 29.1 at 3B) but released long-form paralinguistic evals are thin; SFT-trap risk |
| **D6** | Partial-YaRN + VLAT + Frame stack (length extension as a *component*) | efficiency / extension | audio | Published-with-code prior art → not a standalone contribution; mandatory stack arm/ablation inside D1/D2 |

**Required-coverage check (§4b):** D1/D5 = training-regime; D2/D6 = efficiency/representation; D3/D4 =
end-to-end/architecture-mechanism. After honest analysis the best single bet **is** a training-regime direction
(D1); §3 shows the work on the other families and why each ranks lower (D2: accuracy-hold risk + concurrent
colonization; D3: substrate friction + localization-vs-aggregation mismatch; D4: crowded + expensive; D5: eval
thinness; D6: prior art published).

---

## §3 Full direction packets

### D1 — COUNTLEDGER (TOP): recall-supervised perception at the F1 wall + executable aggregation
**Paradigm:** training-regime / data-centric. **Modality:** audio-visual long video (counting/enumeration).
**Scope recommendation:** narrow the first win to ONE task family — *event counting & enumeration in >10-min
video* — exactly as the prompt permits.

1. **Mechanism.** Keep the LEDGER-V architecture (segment-wise extraction → typed records → executable Python
   aggregation, oracle already 1.000) but make the ≤9B **segment perceiver the trained contribution**:
   fine-tune Qwen2.5-Omni-3B (or Qwen2.5-VL-3B vision-only arm; 7B via HPC) on *within-window exhaustive event
   transcription* — "list EVERY instance of X in this ≤60 s window with timestamps" — with a **recall-first,
   coverage-guaranteed objective**: (a) supervised targets from released span-labeled data (UnAV-100 dense AV
   events [hosted]; LLP; DESED/AudioSet-Strong for the audio track; OVR annotations where media survives), (b)
   **synthetic composition** — concatenate short event clips into windows so gold counts/instances are *exact
   and free* (the AudioMarathon/DESED construction trick, ported to video), (c) an asymmetric loss / GRPO
   reward that prices omission ≫ hallucination (set-recall reward with mild precision floor — the measured
   failure is under-recall at precision 0.984, so buy recall with the precision surplus), (d) optional
   recall-first decoding arm (sample k enumerations → union/vote before aggregation) — zero-train, also serves
   as an ablation. Training happens at **segment scale (≤60 s)** — no long-context training needed; the ledger
   carries length. That is what makes the F1 attack tractable on one 96 GB GPU.
2. **WIN STORY.** Beats **cascaded-caption+LRM** on counting/enumeration because sliding-window captions do not
   record instance-level identity/state across segments — the LRM cannot count what the captions never wrote
   down (the measured caption-bottleneck family); beats **E2E full-context** because every E2E model measured
   collapses on this family (best model 23.7% EC-Bench counting; Gemini 2.5 Pro 40.8 CG-AV vs human ~85);
   beats **RAG** because dispersed-instance evidence defeats top-k retrieval (the measured under-recall
   opening); **pruning/KV-eviction** are orthogonal-cost baselines that only lose events. The mechanism the
   baselines structurally lack: *a perception module trained to be exhaustive within a window + an aggregator
   that is exact given records*.
3. **Ceiling/oracle gate + F1 check.** Oracle (gold spans → gold records → executor) = **1.000 measured on all
   1,699 EC-Bench items** (`ledger_v_result_2026-07-07.md`); comparator 0.114–0.195 ⇒ headroom +0.80. The F1
   check is not dodged — it is the thesis: the frozen Qwen2.5-VL-7B extractor scored within-span recall 0.488 /
   question-level 0.298 (< bar 0.45); the direction's claim is that this specific number is trainable.
   Evidence it is: AV-Reasoner +10.5 Long Acc from related-task RL alone [PAPER]; EC-Bench's own zero-train
   sampling/prompting gains [PAPER]. Feasibility: LoRA/SFT on ≤60 s AV windows at 3B fits 96 GB trivially;
   full eval of EC-Bench count subset already ran on this rig.
4. **Beats which panel arms:** cascaded+LRM (implement: Qwen2.5-VL/Omni captioner 30–60 s windows →
   GPT-class/strong open LRM aggregate — the LLoVi pattern, defended as the video "BM25"), E2E-full
   (Qwen2.5-Omni-3B/7B, + Gemini/GPT numbers quoted from the benchmarks' tables as context), RAG-over-captions,
   Frame-pruned E2E, SnapKV E2E, **plus the published method SOTA AV-Reasoner-7B (checkpoint on HF — run it
   on the same trials)**. Wrong-query control mandatory (shuffled question → records must not help).
5. **RELEASED benchmark (verified today) + cheapest decisive experiment + pre-registered bar.**
   - Benchmarks: **CG-AV-Counting** (videos hosted on HF, auto-gate — verified file list today) as the
     headline; **EC-Bench count subset** (annotations on HF; media via the existing yt-dlp pipeline +
     skiplist) as the second family; both gold shapes machine-checkable (numeric answer + clue/interval
     records — no prose-gold trap).
   - **Cheapest decisive experiment (zero-train, ~1 GPU-day, existing harness):** re-run the LEDGER-V
     within-span leg on the EC-Bench count subset gold spans under a 2×2: {12-frame vs 48-frame+audio
     sampling} × {Qwen2.5-VL-7B vs InternVL3.5-8B (non-Qwen)} (+ enumeration-first prompt arm). This
     simultaneously (a) tests the §1 confound, (b) measures the sampling-vs-recognition split of the 0.512
     recall deficit, (c) establishes the frozen-extractor floor the SFT must beat.
     **Decision rule (pre-register before running):** if the best zero-train cell already reaches within-span
     recall ≥0.85, the wall is an artifact → the *paper shrinks* to a system+analysis result (still a win, but
     re-scope); if recall stays ≤0.55 across cells *including dense sampling*, perception headroom is real →
     GREENLIGHT the SFT; if a non-Qwen model jumps ≥0.15 over Qwen at matched sampling, model-family confound
     confirmed → switch extractor family before training.
   - **Pre-registered success bars (freeze per protocol):** (i) trained-vs-frozen extractor diff-in-diff on
     identical trials: within-span recall ≥0.70 AND EC-Bench count question-level ≥0.45 (the original frozen
     LEDGER-V bar); (ii) `COUNTLEDGER − max(cascaded+LRM, E2E-full-7B, RAG, Frame, SnapKV)` ≥ +0.10 on
     EC-Bench count subset, McNemar/paired-bootstrap 95% CI > 0; (iii) CG-AV-Counting Long Acc >
     AV-Reasoner-7B (≈35.8 — engineer must re-verify against the re-evaluated 2025-07-22 leaderboard before
     freezing) AND > the caption+LRM arm on the same trials. Report per family; never average.
6. **Honest failure mode.** The SFT lifts in-domain (UnAV-vocabulary) recall but fails to transfer to
   open-vocabulary EC-Bench/CG queries — the exact OOD negative AV-Reasoner reported for language-space
   reasoning. Mitigations built in: synthetic-composition diversity + open-vocab query paraphrasing at train
   time; the transfer test (held-out EC-Bench gold spans) is scheduled BEFORE any full-pipeline build. Second
   failure mode: CG-AV-Counting object/attribute counting needs spatial (not temporal) exhaustiveness — scope
   the claim to event counting first, report object/attribute as secondary.
7. **Why would anyone use this?** On long-footage event auditing (sports/broadcast analytics, compliance
   review, ops monitoring) the best model on earth today scores ~40% vs human ~85% — a 7B on-prem system that
   verifiably counts by extract-then-execute is *the best available option*, not a substitute for an
   unavailable frontier.
8. **Compute.** Zero-train probe ~1 GPU-day (96 GB rig, already-gated). SFT: LoRA on 3B, 8–20 GPU-h; 7B arm
   via HPC. Full panel eval: dominated by CG-AV video download (~100 GB, HF-hosted so fast) + ~2 GPU-days.

### D2 — QUERY-KEEP: query-conditioned, retrieval-head-guided audio token/KV retention (Pareto win)
**Paradigm:** efficiency/representation. **Modality:** audio (AudioMarathon).

1. **Mechanism.** At prefill, score audio KV spans with the model's own **retrieval heads conditioned on the
   question** (F22, ported: attention mass from query tokens onto audio-token spans, top-p% heads only), keep
   the query-relevant spans at full resolution + a **time-uniform Frame floor** (coverage guarantee for
   transient events); evict the rest (SnapKV-style neighbor preservation within kept spans). One policy
   spanning prefill pruning + decode eviction. Training-free.
2. **WIN STORY.** Dominates **Frame** (time-aligned but query-blind — wastes budget on irrelevant time) and
   **SnapKV/TOVA** (attention-based but query-agnostic-at-prefill / temporally destructive) on the
   accuracy–memory/latency Pareto at 60–90% compression while **holding accuracy** on the weak long-audio tasks
   (SER 25, ER 40, SAR 29 at 3B — room to hold or even improve, since light pruning already *helps* 3B). The
   thing baselines can't do: condition retention on the query with the model's own heads at zero training.
3. **Ceiling/oracle gate.** Skyline = full-context accuracy (the method's ceiling by construction) — so the
   *win is the Pareto frontier, not raw accuracy* (prompt's honest-note accepted); secondary skyline =
   oracle-span-only context (does keeping just gold-relevant audio beat full context? if yes on some tasks,
   an accuracy win on top of the efficiency win is available). F1 check: N/A — no discrete extraction; the
   readout gates KV, never produces records.
4. **Panel:** Frame, FastV, DART, Random, SnapKV, TOVA, KNorm, StreamingLLM (kvpress), full-context; plus
   reimplemented-AudioKV (cite as concurrent; code unreleased). Wrong-query control is *natively decisive*
   here: retention under a shuffled question must collapse the win.
5. **Released benchmark + cheapest experiment + bar.** AudioMarathon (fully hosted — verified today).
   Cheapest decisive (zero-train, <1 GPU-day): head-existence + retention-quality probe on 100 items — do
   query-conditioned heads in Qwen2.5-Omni-3B rank gold-task-relevant audio spans above chance (AUC ≥ 0.75)
   with wrong-query AUC ≤ 0.55? (This doubles as D3's G1 gate — shared cost.) Bar (freeze):
   at 60% and 90% compression, `QUERY-KEEP − max(Frame, SnapKV)` ≥ +2.0 F1 avg on the speech-sensitive task
   group AND ≥ 0 on every task family (no family sacrificed), CI > 0, at matched measured latency/memory.
6. **Honest failure mode.** Retrieval heads may be weak/absent for *audio* tokens at 3B (the G1 probe kills
   this for ~nothing); or the win exists only at 90% compression where all methods are degraded (report the
   full frontier; a win only in the collapse regime fails the hard rule and will be reported as such).
7. **Why use this:** minute-scale audio is 7.5k tokens a clip; anyone serving audio QA at scale needs
   compression, and the current safe default (Frame) is query-blind — this is a drop-in, training-free upgrade.
8. **Compute:** trivial (inference-only); 3B on the rig; 7B optional.

### D3 — QRHEAD-A-LITE: training-free audio retrieval-head localize→zoom→answer
**Paradigm:** architecture / inference mechanism (frozen model, new readout path). **Modality:** audio.

1. **Mechanism.** The parked QRHEAD-A design, de-scoped from the hour-scale headline: identify query-conditioned
   retrieval heads in a working LALM (Audio-Flamingo-3 primary / MiMo-Audio-7B backup / Qwen2.5-Omni reported —
   the frozen non-Qwen rule inherits), read their attention over long audio to rank candidate spans, zoom
   (re-encode the top spans at full fidelity), answer. Beats CLAP/caption-dense retrieval at matched
   audio-seconds because captions/embeddings discard exact timing and paralinguistic cues; the readout sees
   the model's own alignment.
2. **WIN STORY.** Family = **temporal localization / sparse-event finding in long audio** (word/NE/ad
   localization, event grounding) — the family where cascaded captions are structurally fatal (a caption
   cannot give you a timestamp it never encoded) and where even frontier models are near-floor (BLAB word-F1:
   Gemini-2.0-Flash 30.2, open models ≤2.7 [PAPER]).
3. **Ceiling/oracle gate (the win-where-collapsed defense).** Mandatory pre-gate: **zoom-oracle** — hand the
   model the gold span; if it answers correctly (≥0.7) then localization IS the bottleneck and a localization
   mechanism converts directly to task wins; if the model fails even given gold spans, the family is a
   collapse regime for the base and the direction is DEAD at this scale (report, don't build). F1 check: no
   discrete record extraction; zoom→answer end-to-end.
4. **Panel:** cascaded-caption+LRM (with timestamps per window — the strongest fair version), CLAP-retrieval +
   answer, transcript-BM25 + answer (speech tasks), full-context E2E where length permits, random-span zoom.
   Wrong-query control mandatory (≥50% localization drop — the ratified G2 bar inherits).
5. **Released benchmark + cheapest experiment + bar.** Substrate is the weak link: **AudioMarathon SED/SLUE
   spans (hosted)** for the G1/G2 gates; headline on a **BLAB localization subset** (~30–60 files via yt-dlp —
   feasible; whole-bench infeasible at 50 KB/s) and/or **LAT-Bench-EN TAG** (bilibili URL friction — verify
   ~20 files download before committing). Cheapest decisive: the **shared D2/D3 G1 head-existence probe**
   (zero-train, <1 GPU-day). Bar (freeze): localization recall@matched-audio-seconds ≥ +10 pts over
   max(CLAP, caption-retrieval) (the ratified G2 bar), and end-task accuracy > caption+LRM cascade on the same
   trials with CI > 0.
6. **Honest failure mode.** (a) Audio retrieval heads don't exist at ≤8B (G1 kills cheaply); (b) the
   zoom-oracle fails (base collapse — the probe-week's warning that recognition, not localization, is the
   wall may replicate in audio); (c) benchmark substrate rots (URL downloads) — pin an archived subset first.
7. **Why use this:** finding *when* something was said/happened in hours of recorded audio is a real,
   practitioner-daily task (meetings, compliance, media archives) that captions and embeddings measurably fail;
   a training-free readout that localizes with the model's own heads runs on-prem on any deployed LALM.
8. **Compute:** inference-only; AF3/7B fits the rig.

### D4 — Streaming event-state memory (state/tally tokens) for online counting
**Paradigm:** end-to-end / memory architecture. **Modality:** video (AV).

Kept as the honest e2e entry and ranked below D1 **which attacks the same family for ~1/10 the cost**.
Mechanism: augment a 3B VLM with persistent learned state tokens (running event registers) updated across
streamed segments, SFT on the same synthetic-composition counting data as D1 (train the *update rule*, not
just perception). WIN STORY: the only paradigm that maintains cross-segment state natively — what captions,
RAG, and window-limited E2E all structurally lack. Oracle gate: gold-event memory (= D1's oracle). F1 check:
avoids discrete extraction (state is latent). Benchmarks: same as D1 (released, verified). Cheapest probe:
*run D1's zero-train probe first* — if perception-within-window is the binding constraint (recall ≤0.55 even
densely sampled), a memory mechanism cannot fix it and D4 is moot; if perception is fine and only aggregation-
across-segments fails E2E, D4 rises. Failure modes: crowded prior art (video-SALMONN S TTT-memory, 8B;
StreamingVLM; FluxMem — all must join the panel), training instability, 3B feasibility unknown; compute:
the only direction here needing multi-GPU-day training (HPC). Why-use-this: same as D1 plus true streaming
deployment (live feeds). **Recommendation: hold as the follow-up paper if D1 wins (D1's trained perceiver
becomes D4's front end), not as the first bet.**

### D5 — Cue-preserving connector re-training (paralinguistics/timing)
**Paradigm:** training-regime (connector-level). **Modality:** audio.

Mechanism: replace/re-train the connector of a working 3–7B LALM with a group-orthogonal (ORCA-style,
+26.4 pts SAKURA multi-hop per the wiki feed) or contrastive cue-preservation objective so paralinguistic and
timing cues survive compression into the LLM. WIN STORY: beat cascaded-caption+LRM on paralinguistic/temporal
families *because captions discard exactly these cues* (pitch: open-source 37.8%; AudioMarathon ER 39.6 / SAR
29.1 / SER 25.2 at 3B — real released headroom, verified-hosted). Oracle gate: text-upper-bound oracle (gold
paralinguistic descriptors → LLM) vs caption arm — measures how much of the family is *information-bottleneck*
vs *reasoning*. F1 check: no record extraction. Panel: caption+LRM (Qwen3-Omni-Captioner windows), E2E-full,
Frame/SnapKV arms. Cheapest probe (zero-train): measure the caption arm's ceiling on AudioMarathon ER/SAR/SER
with *gold-attribute-augmented* captions — if augmented captions close the gap, the family is caption-fixable
and the connector story dies. Bar: trained-connector model − max(panel) ≥ +5 F1 on ≥2 of {ER, SAR, SER}, CI>0,
with NO degradation >1 F1 on ASR/SCR (cue-preservation must not cost content). Failure modes: (a) it's "SFT on
the eval task family" unless trained only on *disjoint* corpora (IEMOCAP/MELD/VoxCeleb train splits — enforce);
(b) 90–300 s is minute-scale, not long-context — the long-context claim is only via the compression-preservation
angle; flag that a reviewer may read this as an audio-understanding paper, not a long-context methods paper.
Ranked mid for exactly that reason. Compute: connector-only training, fits the rig.

### D6 — Partial-YaRN + VLAT + Frame stack (component, not headline)
Published with code (EACL 2026) [WEB-VERIFIED]. Not a contribution alone (fails the hard rule: it *is* the
baseline now). Mandatory as: (a) a stack arm inside D2 (extension × compression interaction is explicitly
unstudied per the wiki), (b) the length-extension control in any D1/D3 长-audio arm. If the engineer finds the
extension×compression interaction produces a surprising Pareto (e.g., YaRN-extended + QUERY-KEEP beats both
alone at 2× length), THAT combined result can be promoted into D2's paper as a section — not a standalone.

---

## §4 Adversarial meta-questions for the TOP pick (D1), answered

1. **Oracle gate + F1 check.** Oracle = 1.000 on all 1,699 EC-Bench items (own harness, commit 693f36a);
   headroom vs comparator +0.80–0.89. The method's own working-scale perception is the *trained deliverable*;
   the frozen floor is measured (0.488 within-span recall) and the zero-train probe brackets how much is
   sampling artifact before any training is bought. It does NOT depend on a frozen extractor — that known
   loser is the *ablation control* (diff-in-diff).
2. **Data released?** CG-AV-Counting: HF-hosted videos + annotations behind an auto-gate — file list verified
   via API today. EC-Bench: annotations on HF verified today; media via the already-working yt-dlp pipeline.
   Training: UnAV-100 raw videos hosted on HF (verified today); DESED/AudioSet-Strong for audio-track events;
   synthetic composition self-generated. No VoiceGiraffe-class dependency anywhere. (LAT-Chronicle and VCBench
   were checked and FLAGGED unreleased — see §1a — and are used nowhere.)
3. **Real family, right baseline?** Counting/enumeration in >10-min video is a benchmark family three
   independent groups built in 2025–26 (CG-AV-Counting, EC-Bench, VCBench-paper) because practitioners hit it;
   the panel includes an honestly-implemented caption+LRM cascade (LLoVi pattern) AND the published trained
   SOTA (AV-Reasoner-7B, checkpoint verified on HF) — not a strawman E2E.
4. **Working base, working scale?** Qwen2.5-Omni-3B/VL-3B read 60 s segments competently (that's all the
   method asks of them — the ledger carries length); 7B arms via HPC. Precision 0.984 at the segment level
   shows the base is *not* in collapse — it under-recalls, which is the trained quantity.
5. **Why would anyone use this?** "The best frontier model counts events in long footage at ~40% where humans
   get 85%; this 7B on-prem pipeline is measurably the best tool for event auditing in long video." No weak
   base, no unavailable-frontier excuse, no contrived task.
6. **Honest failure mode + the cheapest experiment that targets it.** OOD transfer of the recall SFT is the
   kill risk; the staged plan measures transfer on held-out EC-Bench gold spans (never trained on) immediately
   after the first LoRA, before any pipeline build. And the zero-train 2×2 probe can kill the entire premise
   for one GPU-day before a single training step. Anti-goalpost: all bars frozen per §3 protocol
   (git + chmod 444 + sha256 pin), cross-family review (gpt-5.3-codex) requested on the bars BEFORE the GPU
   gate, per the §3 discipline.

---

## §5 Flags (things checked and rejected, per the prompt's instruction to say so)

- **LAT-Chronicle (training set)**: HF repo is README+figures only — *"real paper ≠ released dataset"*
  recurred exactly as warned. Rejected as substrate. LAT-Bench task files ARE hosted but audio is bilibili
  URLs; usable only after a ~20-file download smoke test.
- **VCBench (streaming counting)**: GitHub repo 404s; no HF dataset. Watch-list.
- **BLAB**: QA hosted, audio NOT — subset-only use (D3 headline), never a primary substrate.
- **Hour-scale audio episodic memory (seed 1 as written)**: still substrate-blocked; no released hour-scale
  audio benchmark with hosted media exists today. Any direction resting on it is DOA — parked on
  release-watch (VoiceGiraffe, ChronosAudio media status unverified).
- **Generic long-video memory paper (seed 1's video form)**: fails the novelty red-team at 3–8B
  (video-SALMONN S / StreamingVLM / FluxMem / InfiniPot-V) unless scoped to the counting/state family — which
  D1 reaches cheaper; kept only as D4 follow-up.
- **A pure extension-scheme or curriculum paper (seed 8)**: Partial-YaRN+VLAT published with code; rejected
  as a headline.
- **Confound reminder carried into D1's probe**: both probe-week extractors were Qwen 7B-class — the
  non-Qwen cell (InternVL3.5-8B) is in the cheapest experiment by design.

## §6 Immediate next actions (engineer)

1. Run the **D1 zero-train 2×2 probe** on the EC-Bench count subset (existing `ledger_v` harness; ~1 GPU-day;
   GPU gate applies — build + self-test on CPU, print the run command, await sign-off).
2. In parallel (CPU/network only): download-smoke CG-AV-Counting (accept auto-gate, pull `videos.zip.part*`,
   validate `cg-av-counting.json` gold shape machine-checkable) and re-verify the AV-Reasoner leaderboard
   numbers from `av-reasoner.github.io` before freezing bar (iii).
3. Freeze D1 bars (this doc §3-D1.5) via the standard git+chmod+sha256 pin; request cross-family review of
   the bars (gpt-5.3-codex) per §3 discipline.
4. If and only if the probe greenlights: assemble the UnAV-100 + synthetic-composition training set (UnAV-100
   is HF-hosted; start the pull early — it is large).
5. The shared **D2/D3 G1 audio head-existence probe** (AudioMarathon, hosted) is the designated *second*
   cheap probe if D1's probe produces a kill — it de-risks two directions for one GPU-day.
