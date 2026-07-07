# QRHEAD-A de-risk & pre-registration (Q0, 2026-07-07)

**Agent:** Q0 (no GPU). **Lane:** QRHEAD-A — training-free query-focused attention-head *retrieval readout*
in a large audio-LM (F22/qattn transplant to audio). **Deliverable status:** meta FROZEN, PAPER-FEASIBLE: YES
(pending Fable + the data-availability contingency below). Companion contract: `research/qrhead_a_frozen_meta.json`.

This note records (1) the novelty firewall with every prior work verified against source, (2) the VoiceGiraffe
data-release audit and its consequence for Gate1/Gate2, (3) the ratified/amended Gate0–4 bars, (4) the
self-red-team, and (5) the S1 handoff.

---

## 1. Novelty firewall — all six prior works verified against source (2026-07-07)

Every arXiv id in the DRAFT resolved to a real paper. What each does, and the exclusive gap QRHEAD-A fills:

| Prior work | What it actually does | Modality | Mechanism | System? | Gap QRHEAD-A fills |
|---|---|---|---|---|---|
| **QRHead** 2506.09944 (Zhang/Yin/Yen/Chen/Ye, EMNLP main) | QRRetriever = attention-mass readout of query-focused heads; >10% over full-ctx; BEIR reranker beats RankGPT | **text** | attention-mass readout | retriever + reranker | the **audio** transfer; cross-window calibration; zoom to native audio |
| **MMRetHeads** 2605.27243 (Li et al.) "Can Retrieval Heads See Images?" | detects heads scoring q→text/visual evidence; masking top-5% collapses long-ctx; text/image head intersection 0.18–0.64 | **vision** (docs/video/agent-traj) | attention-based detection | **analysis only** | **THE CLOSEST.** audio (non-speech, *no copy-paste analog*); a **system** not analysis; the audio transfer they explicitly did not take |
| **Steer-Where-to-Listen** 2606.11400 (Lin & Lee) | steering vectors redirect temporal attention; positional probe Qwen2-Audio 60.87 / AF3 68.72 (vs prompt 31.84/46.75) | audio | **steering vectors** | **positional probe only** | **read heads out** (no steering, zero per-task construction); a retriever + QA system at hour scale |
| **Audio-Specialist Heads** 2603.06854 (Glazer/Aharon/Fetaya) | heads detect *whether audio is used* (audio-vs-silence); audio-silence steering; MMAU **+8.0pp** | audio | heads for **steering** | steering intervention | **query-focused retrieval** heads (q→evidence), not audio-vs-silence; **readout** not steering |
| **LA-RAG** 2602.14612 (Hegde et al.) | external Audio Grounding Model → SQL event DB → intent retrieval → LLM gen | audio | **external grounder** | full RAG system | the LALM's **own internal heads**; perception, not an event DB |
| **Echo** 2602.11909 (audio-interleaved reasoning) | **SFT + RL** trained model that dynamically localizes + re-listens via generated reasoning tokens | audio | **trained reasoning** | trained system | **training-free head readout** as the localizer; zero training |

**The exact "what is new" sentence (FROZEN):**

> A training-free, query-focused attention-head **retrieval** readout inside a large audio-language model —
> scoring each head's attention mass from the query onto candidate audio spans (no steering vectors, no
> per-task vector construction, no fine-tuning) — with **cross-window score calibration**, driving a
> **localize→zoom→answer** system faced against the composed retrieval+reasoning panel **at hour scale**;
> distinct from steering-based audio localization (2606.11400 / 2603.06854), vision-only retrieval-head
> *analysis* (2605.27243), text-only QRHead (2506.09944), external-grounder audio RAG (LA-RAG 2602.14612),
> and *trained* re-listening reasoning (Echo 2602.11909).

**Two updates the sweep forces (beyond path2's framing):**

1. **Echo (2602.11909) partially anticipates the *system*.** Echo already does "localize + re-listen," but
   via SFT+RL and generated reasoning tokens — *not* a head readout. Consequence: the "localize→zoom→answer
   system" per se is no longer the novel core; **the defensible novelty concentrates on the training-free
   head *mechanism*** (and cross-window calibration). This is why **Gate2 (the recall race, mechanism) is now
   the load-bearing gate for the paper**, not Gate4. Echo + LAT-Audio go in the panel/reference as the
   trained/agentic re-listen comparators.
2. **The +8 coincidence.** 2603.06854 reports **+8.0pp on MMAU via steering** — numerically identical to our
   G4 +8 bar. A hostile reviewer will conflate them. Disambiguation to write in-paper: different benchmark
   (hour-scale VoiceGiraffe vs short MMAU), different mechanism (retrieval readout + zoom vs steering
   amplification), and ours is measured against the **composed panel**, not vanilla.

**Exclusive-window estimate: 2–3 months** (tightened from path2's 2–4). 2605.27243 + Echo + 2606.11400 +
2603.06854 all landed within ~120 days; the audio-retrieval-head transfer is the explicit "obvious next move"
for ≥2 active groups (the Hung-Yi Lee audio group; the MMRetHeads group). **Fastest-scoop-risk lane in the
portfolio** — this is why its venue plan is Interspeech/ICASSP first.

**Scoop-tripwire result: NOT TRIPPED.** No paper found (2026-07-07 sweep) that uses an audio LM's own
attention heads as a retrieval-scoring retriever. Adjacent-but-clear: **AVOC 2606.24286** (learnable token
compression as top-K retrieval — *trained*, not head introspection), **CALM 2602.07077** (class-conditional
sparse-attention vectors — classification, not retrieval), **LOCOS 2607.01002** (a *text* non-literal
retrieval-head detector — a candidate *better* detector to cite/compare against the attention-mass method).
Tripwire re-armed for Q-G012 and S1b.

---

## 2. VoiceGiraffe data-release audit — the FROZEN-vs-BLOCKED crux

**VoiceGiraffe is real** (arXiv:2605.27976, Ye et al.): 1500 triplets, single-hop (temporal localization,
semantic content, audio/acoustic event, paralinguistic) + multi-hop; 123 recordings, ~113h, avg 55min, 34%
>1h; bilingual; sports/e-sports/TV-drama/news/podcast. The documented human↔model asymmetry (models better at
salient causal cues, humans better at sustained sparse-event tracking) is confirmed and anchors the LEDGER lane.

**The gold-evidence-timestamp question (Gate1/Gate2 depend on it) is only PARTIALLY answered:**

- **Confirmed:** the curation pipeline segments recordings into **30–40s clips** with "global time anchors for
  consistent annotation"; clip captions carry timestamps; the **Temporal Localization** task's *answers are
  timestamps*. So a **clip-level (30–40s) evidence-localization granularity exists**, and ≥1 tier has per-item
  gold time.
- **Unconfirmed:** whether the *final QA pairs* retain a **per-item evidence-span** field for the
  Acoustic-Event / Paralinguistic / Semantic-Content tiers (paper text is silent); and whether the audio +
  annotations are **publicly downloadable now** — `github.com/LivingFutureLab/VoiceGiraffe` 404'd on
  2026-07-07 and no HuggingFace dataset was located.

**Decision: FREEZE the bars, pre-register a data contingency.** The *bars* are fully specifiable and correct,
so nothing about the *science* is blocked. A **workable gold-localization granularity is confirmed** (the
30–40s clip anchor), and the clip is the natural retrieval/zoom unit anyway — so I define:

> **gold-evidence-unit := the finest released localization per item** (per-item span if released, else the
> annotated 30–40s clip anchor). The 3× (G1) and ≥10pt (G2) bars are granularity-agnostic; clip granularity
> is the conservative floor.

and a **frozen fallback ladder**: (a) per-item spans → use them; (b) clip anchors only → G1/G2 at clip
granularity; (c) VoiceGiraffe not downloadable / no usable localization → switch to **AudioMarathon
(2510.07293) + BLAB** temporal-grounding subsets; if *none* of {VG, AudioMarathon, BLAB} ships usable gold
localization → Q-G012 records **BLOCKED (data-blocker, not a bar-blocker)**.

**This is not a bar I can resolve without the data in hand.** The physical download + annotation schema is a
**Q-G012 DATA-GATE precondition** (its first action, before GPU). I set the meta `status: FROZEN` because no
bar is wrong and a usable granularity is confirmed; I flag the download availability as the **#1 human-checkpoint
item** for the Wave-A ratify.

---

## 3. Ratified / amended Gate0–4 bars (full rationale for the amendments)

Draft bars from path2 §6 + the meta DRAFT were ratified with these **amendments**:

- **G0 redefined as an oracle-minus-cascade *headroom* test, tied arithmetically to G4.** The DRAFT/Fable
  framing ("cascade ≈ full ⇒ premise dead") is *not a clean kill*: cascade≈full with both far below the oracle
  is a *support* case (both paradigms fail, the zoom can still win). The true premise-eater is:
  **KILL iff `oracle_gold_span − cascade_captions < 10 pts`** on single-hop perception. If the whole caption
  stream already lands within 10pts of the gold-span oracle, the recoverable residual is below the +8 G4 bar
  even with *perfect* localization → the lane cannot clear G4 → kill before G1 spends GPU. cascade-vs-full is
  kept as a **recorded diagnostic** (if cascade≈full, the cascade/caption-dense arms are the real Gate2/Gate4
  threats). This makes G0 both decisive and cheap (reuses the G3 oracle + one cascade arm).
- **G1** frozen precisely: top-1% heads (rounded up), gold-unit attention mass ≥ **3× mean-over-all-heads**,
  **≥20** stratified dev items, wrong-query control dropping mass **≥50%** relative, short-context precheck.
  n≥20 is a screen (bootstrap CI reported); G2 is the decisive gate.
- **G2** frozen with an **audio-seconds-matched budget** as the *binding* constraint (least gameable):
  PRIMARY **B = 180 audio-seconds**, sweep {90,180,360,600}s, **≥10pt margin at B=180s AND sign-consistent
  across the sweep** (kills the post-hoc-k free pass). Recall = fraction of items whose gold-unit is covered
  within B seconds.
- **G3** ≥0.65 per in-scope sub-task; **pre-registered exclusions: pitch-perception paralinguistics** (~37.8%
  open-model ceiling); Semantic-Content conceded to the cascade (reported, not claimed).
- **G4** must beat the **best panel member** (not vanilla-full) by **≥8 acc, paired McNemar p<0.05**, in-scope
  sub-tasks; **diff-in-diff mandatory** (localization delta vs zoom delta reported separately).
- **SAME-BACKEND RULE (new, frozen):** Gate2 and Gate4 use the *identical* zoom+answer backend for all
  retrieval fronts, so any Gate4 gap is attributable only to the retrieval front. This is what makes
  caption-dense+re-listen a fair, decisive control.

**Freeze mechanics:** bars written → `git commit` → `chmod 444`. The sha256 of the committed meta is recorded
below and in the Q0 footer for downstream verdict-tree pinning (S1b builds `vg_qrhead_verdict.py`; Q-G012
carries a minimal inline G0/G1/G2 checker per the cheapest-split decision in §5).

---

## 4. Self red-team

**Q1 — Is "caption-dense + re-listen" the real threat to the mechanism claim, and must Gate2 be separate from
Gate4? YES, decisively — and it is now *reinforced* by Echo.** The mechanism's only defensible novelty (given
Echo already publishes trained localize+re-listen) is that the **attention-head localizer beats the cheap
localizers**. If we only ran the end-to-end system (Gate4) and caption-dense+re-listen matched us, we would
*wrongly credit the head mechanism* when the win came from the shared zoom step (which anyone can bolt onto any
retriever). Therefore Gate2 is a **separate, pre-registered recall gate**, scored with the **zoom held
constant** (SAME-BACKEND RULE), and the **mechanism_vs_system_rule** kills the mechanism claim if caption-dense
recall comes within 10pts of QR-head recall *even if the Gate4 system number looks good*. This is the single
most important gate for the paper.

**Q2 — Is 10 pts the right Gate2 margin?** path2 §7's lesson is that QRHead's ~5pt *text* margins evaporated
against a composed panel. Gate2 is *recall*, Gate4 is *accuracy* — not 1:1, so I did not naively inflate. I
kept **10pt** but hardened it two ways: (a) it must hold at the *primary* budget **and** be *sign-consistent*
across the seconds sweep (no budget cherry-picking); (b) the SAME-BACKEND diff-in-diff means the recall margin
must *translate* into the isolated localization-delta at Gate4. Over-tightening (e.g. 15pt) risks a false kill
of a real mechanism whose recall edge is genuine but modest; 10pt + sign-consistency is the calibrated choice.
**Residual risk:** a 10pt recall margin that shrinks to <8pt accuracy at Gate4 — surfaced explicitly by the
mandatory diff-in-diff, so it fails honestly rather than silently.

**Q3 — Is G1 (head existence) really cheaper/earlier than it looks?** Attention scoring over ~90K audio
tokens/hr × all heads is real compute. Mitigations frozen into the S1 handoff: windowed scoring, last-query-
token-only, eager two-pass only if sdpa returns None attentions (HASTE-v2 lesson). G0 (near-free) fires first.

**Q4 — Is the oracle contaminated?** Yes — VoiceGiraffe QA is generated from Qwen-Omni captions, so (i) the
oracle is an optimistic upper bound and (ii) a *Qwen* model's heads could trivially retrieve caption-derived
evidence. Frozen contamination rule: realized G4 engine is **non-Qwen** (Audio-Flamingo-3 primary / MiMo-Audio
backup); G1/G2 prefer non-Qwen, with Qwen2.5-Omni-7B only a reported secondary.

**Q5 — What if G1 finds the signal but not in *identifiable heads* (it lives in activation space)?** This is
the ~0.4 failure mass in P(G1)=0.6. If G1 fails cleanly (3× or wrong-query drop not met), that is a
**publishable interpretability negative**, not a method — recorded as such, not spun as a win.

---

## 5. S1 / Q-G012 handoff (what the next agents need)

- **Cheapest-split decision (per the ORCHESTRATION §2 note):** **Q-G012 carries a minimal windowed head-scorer
  + a minimal inline G0/G1/G2 verdict checker** (transplanted from `identify_retrieval_heads.py`). **S1a does
  NOT stub `vg_headscore`** — it is LEDGER-minimal and the scorer is QRHEAD-specific. The *full* `vg_headscore`
  (windowed scoring + zoom + wrong-query + cross-window calibration) and `vg_qrhead_verdict.py` (MECE+ordered,
  sha256-pinned) are built in **S1b**, only if Q-G012 survives.
- **Target LALM:** **Audio-Flamingo-3** primary (non-Qwen, strongest steering-probe localization, hour-scale);
  **MiMo-Audio-7B** non-Qwen backup; **Qwen2.5-Omni-7B** attention-guaranteed *reported secondary*. S1 MUST
  verify `output_attentions`/eager access **and** the audio-encoder-frame → LLM-token-index mapping that
  defines gold-evidence-unit token spans.
- **Which tiers:** in-scope single-hop = Temporal Localization, Acoustic/Audio Event, Paralinguistic (minus
  pitch); Semantic Content reported-only. Multi-hop is LEDGER's lane (merge path if both survive).
- **What the head-scoring harness must compute:** per-(layer,head) attention mass from the query/probe
  position onto gold-evidence-unit audio-token positions (avg over ≥20 dev items) → top-1% head set → 3×-mean
  check + ≥50% wrong-query drop (G1); aggregate QR-head score per clip → rank → recall@{90,180,360,600}s vs
  CLAP/caption-dense/BM25 with audio-seconds matched (G2); **cross-window calibration** (default frozen:
  per-window z-score of the QR-head aggregate, with the wrong-query mass as the per-window null) since softmax
  attention is only within-window comparable. OOM discipline: windowed, last-token-only, eager two-pass.
- **DATA-GATE (do first, before GPU):** confirm the benchmark is downloadable and record the released
  gold-evidence-unit granularity (span vs 30–40s clip); pick the fallback-ladder rung; if none usable → BLOCKED.

**sha256 of the frozen meta:** recorded in `agent_logs/Q0.md` footer (computed post-`chmod 444`).
