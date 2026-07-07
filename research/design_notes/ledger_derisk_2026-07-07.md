# LEDGER lane — L0 de-risk & pre-registration (2026-07-07)

**Agent:** L0 (no GPU, no training). **Lane:** LEDGER = verified, coverage-guaranteed, executable
event-ledger over hour-scale native audio, meant to beat the composed audio panel on sparse-event
aggregation (counting / "which event never happens"). **Primary benchmark:** VoiceGiraffe (arXiv:2605.27976).

**Bottom line up front:** the lane is **BLOCKED** — not on science, on data. VoiceGiraffe's data (audio +
per-clip captions + human-verified evidence spans) is **not released** as of 2026-07-07, and no fallback
benchmark supplies the hour-scale sparse-event-aggregation substrate the lane's whole argument rests on. The
method itself survives the novelty audit, so **PAPER-FEASIBLE = YES but PARKED**: keep it alive behind a cheap
weekly release-watch and reallocate the audio lead now. Bars are **ratified-conditional** (turnkey the moment
data lands) and the meta is committed but left writable — freezing (chmod 444 + sha256-pin) is reserved for
`status:FROZEN`, which this is not.

---

## 1. Data-release audit (the load-bearing check) — FAILS

The entire probe-week premise is that P0 (released-captions → ledger → Python, a near-free upper-bound
re-analysis) and P1 (thinking-reader eater) resolve ~80% of the uncertainty in one GPU-light week **now**. That
premise requires VoiceGiraffe's data to actually be downloadable now. It is not.

| Artifact P0/P1/P2 need | Released? | Evidence (2026-07-07) |
|---|---|---|
| Declared benchmark repo | **NO — 404** | `github.com/LivingFutureLab/VoiceGiraffe` → HTTP 404, confirmed via GitHub REST API (`api.github.com/repos/...` returns `"Not Found"`), not merely a WebFetch miss. |
| Per-clip captions | **NO** | Paper describes them (Step-2 Hierarchical Captioning: each clip captioned by Qwen3-Omni; holistic caption via Qwen3.5-Omni) but never states they ship in the release. |
| Gold evidence spans/timestamps | **NO** | Paper describes human-expert evidence review during construction; never states the verified spans are in the public release. |
| Raw audio | **NO** | No repo, no HF dataset → the audio needed even to *self-generate* captions is unavailable. |
| HuggingFace dataset | **NO** | `api/datasets?search=VoiceGiraffe` and `?author=LivingFutureLab` both return `[]`; `api/models?author=LivingFutureLab` empty. |
| Release commitment | soft | Conclusion says only "We release the benchmark to support future research" — **no timeline, no scope**. |

**Org context (why this is "not yet" rather than "never"):** `LivingFutureLab` is a real, prolific Alibaba
benchmark lab — its public repos include BSA, ChineseSimpleQA/VQA, DeltaBench, ECKGBench, CombatVLA, CoMeT,
MeSH, FusedKV. They *do* release data+code for most benchmarks. So release is **probable on an unknown
timeline**; the paper is v1, only ~6 weeks old (submitted 2026-05-27). The dominant risk has shifted from
*method* to *timing*.

### Fallbacks are inadequate for THIS lane
| Fallback | Released? | Why it does not substitute |
|---|---|---|
| **AudioMarathon** (2510.07293) | **YES** (Apache-2.0, `github.com/DabDans/AudioMarathon`) | 90–300 s (~1.5–5 min); 10 tasks but **no exhaustive-event-counting / never-happens family**. Wrong scale + wrong task. Fine as a released *generalization* probe, not as the P0/P1 substrate. |
| **ChronosAudio** (2601.04876) | unclear | Long-form maxes at 10–20 min; 6 tasks (Dictation, Localization, Transcription, Multi-Speaker, Comprehension, Summary) — **no counting/aggregation task**. |
| **BLAB** | — | 51-min speech-only; not the sparse-event family. |

The oracle-headroom argument (+36 multi-hop LRM-aggregation delta) is **VoiceGiraffe-specific**. No released
benchmark reproduces the hour-scale exhaustive-event-tracking regime, so the lane is genuinely blocked, not
merely inconvenienced.

### Facts the audit *did* verify from the source (fold into the paper when it unblocks)
- Caption pipeline is **Qwen-family** (per-clip Qwen3-Omni, holistic Qwen3.5-Omni) and the LRM oracle uses
  **Gemini-3.1-Pro** → **confirms the contamination rule**: P3 must use a non-Qwen perception engine.
- **P0 comparator (Event Tracking, cascaded, open-source, Table 2):** Qwen3-Omni **52.40%** (top), MiMo-Audio
  50.00, MiniCPM-o-4.5 42.40, MOSS-Audio 40.40, Audio-Flamingo-3 33.60, Phi-4-Multimodal 22.80. → P0 KILL
  threshold = **67.40%** (comparator + 0.15).
- LRM oracle ceiling (Table 3): MiMo-Audio 38.2 → 74.7 overall (Gemini-3.1-Pro over unchanged captions).
- Open-source cascade overall ceiling **50.60%** (Qwen3-Omni); **pitch perception 37.8%** for open-source
  (lowest paralinguistic attribute) → confirms the pre-registered pitch expected-loss set.
- Multi-hop split is 500 items (Event Tracking + Causal Alignment); the exact ET count is **not stated** in the
  text → confirm from the release.

---

## 2. Last-30-day novelty sweep (WebSearch, ~2026-06-07 → today)

**Primary comparator, upgraded:** **LA-RAG / LongAudio-RAG** (arXiv:2602.14612, "Event-Grounded QA over Long
Audio via Structured Retrieval") is **closer than path1 §6 described**. It is not just an edge-IoT SED system —
it explicitly does audio → **timestamped event records** (open-vocab ~8M-param Audio Grounding Model) → **SQL
event DB** → intent-aware retrieval + LLM generation (76.88% Home-IoT / 71.10% Industrial-IoT). This is the
structural twin of LEDGER's "audio → event ledger → executable query." The differentiators still hold and must
be written into the paper as the primary contrast:
1. full-LALM **open, question-conditioned** schema vs LA-RAG's **fixed-tag 8M SED** vocabulary;
2. a **verified re-listen** loop — LA-RAG has none;
3. **executable Python aggregation with a coverage guarantee** vs intent-retrieval + LLM generation;
4. **hour-scale native speech/paralinguistic** content vs **synthetic Home/Industrial-IoT** sound events;
5. a **composed-panel** comparison — LA-RAG has none.

**Concept cousins (cite-and-differentiate, lower threat):**
- **S3Mem** (2605.28831) — structured scene-event memory *with a raw-record pointer* (the closest conceptual
  echo of re-listen), **but** multimodal text/visual/agent (LoCoMo/EMemBench/AMA-Bench), **not audio**, LLM
  reader over compact packs, **no verification, no executable aggregation**. Differentiable.
- **HippoMM** (2504.10739) — hippocampal audiovisual memory; retrieval, not verified-executable.
- **QO-Bench** (2606.04646) — typed-event-tuple retrieval *diagnosis* (an eval, not a competing method).
- **DCASE-2026 Audio-Dependent-QA** challenge — watch entrants.

**Exclusive-window estimate: ~2–4 months and tightening** (revised down from path1's 3–6 mo). LA-RAG (Feb) +
S3Mem (May) + QO-Bench/DCASE (Jun) show the structured-audio-memory space is being colonized fast. The
*specific* method (verified re-listen + coverage-guaranteed executable aggregation over hour-scale **native**
audio, faced against a composed panel) remains **unclaimed** — but the window is narrowing at the same time the
data blocker holds it shut. That tension is the strategic crux.

---

## 3. Bars: ratified (conditional) + all six MUST-freeze items discharged

All bars are written into `ledger_frozen_meta.json` (`kill_probe_bars_RATIFIED_CONDITIONAL` +
`derisk_L0_discharge_MUST_freeze`). Summary of the six discharges:

1. **LALM-full truncation** → uniform temporal **stride-subsample** to the model's native max audio window
   (document window + stride + %-seconds retained); **no first-N head-truncation** (a strawman for ET, whose
   sparse events live in the tail). Exact stride is model-dependent → fixed at S1b once the target LALM is set.
2. **Eater config** → Qwen3-8B-thinking over **all** captions (no retrieval pre-filter); **temp 0.0**;
   **max** thinking budget (no CoT truncation — under-budgeting rigs P1); fixed decomposition prompt
   (VoiceGiraffe's own if released, else stated verbatim in the S1a log).
3. **P2 question-level threshold** → **≥0.80** all-required-records-correct on ≤10-record items; >10-record
   (long-count) items reported as a **diagnostic stratum, not gated** (question-level compounds
   multiplicatively). Below 0.90 deliberately, for that reason.
4. **P0 published comparator** → **52.40% (Qwen3-Omni)** on Event Tracking (Table 2) → KILL below **67.40%**.
5. **P2 gold-span source** → **human-labeling required** by default (spans not confirmed in release);
   **PARTIAL boundary at P2→P3** for the ~200-record labeling pass. Flips to AUTO iff release ships the spans.
6. **Caption-source symmetry at P3** → the gated comparison feeds the **same non-Qwen engine's captions to both
   the method and every caption-based panel arm**; Qwen-caption panel numbers are **reported-only**. Kills the
   "your method just reads better captions" confound.

Plus: contamination rule ratified (MiMo-Audio-7B primary perception + Audio-Flamingo-3 cross-engine verifier);
pitch items + speech-content questions pre-registered as expected losses; wrong-query/shuffled control required
on any selection/verification signal.

---

## 4. Self red-team (mandatory)

**(a) Is P1 (the thinking-reader eater) really the first decisive kill?** *No — the data blocker is the true
first gate, and it fired.* P1 is the first decisive kill **conditional on data existing**. It remains the right
first *scientific* kill (it killed the MuSiQue selection lane; honest P(fires) ≈ 0.4) and is correctly absolute
(10 abs pts), not fraction-of-gap — Fable BLOCKER-3 caught that the inflated oracle would make a fractional
eater bar *easier* and could wrongly kill a lane with genuine headroom. One residual worry: P1 shares the
biased oracle's ceiling, so a *high* P0 (inflated by Qwen captions) makes the 10-pt residual easier to clear —
but "easier to clear" biases toward SURVIVAL, i.e. toward a false-negative kill being *avoided*, which is the
safe direction for a kill gate. Accepted.

**(b) Is the oracle biased by the caption-generation pipeline?** *Yes, and materially.* The QA was
retrieval-anchored **from** Qwen3-Omni per-clip captions, holistic captions are Qwen3.5-Omni, and the oracle
aggregator is Gemini-3.1-Pro. So P0 is a **caption-conditioned upper bound**, not evidence a buildable ≤8-9B
method beats the panel. **Fable's ruling is folded in: P0 is a KILL-only gate, never a GO gate** — passing P0
proves headroom *exists*; it is necessary, not sufficient. The realized win is re-earned at P3 with a non-Qwen
engine and symmetric captions. Any "beat the panel" number scored on captions *we* generate is a self-graded
benchmark and is explicitly **refused** (violates the "REAL PUBLIC benchmark" clause).

**(c) Is any bar gameable?**
- *Truncation* — a first-N truncation would strawman LALM-full; closed by mandating uniform subsample.
- *Eater* — under-budgeting CoT or retrieval-prefiltering the eater would inflate the method's residual;
  closed by max-budget + full-caption + temp-0.0 + fixed prompt.
- *P2 precision-only* — would let missed events (which shift counts exactly like phantoms) pass; closed by the
  coverage/recall≥0.9 conjunct + the question-level ≥0.80 bar.
- *Caption asymmetry at P3* — the method reading richer non-Qwen captions than the panel would fake a mechanism
  win; closed by the symmetry freeze.
- *P2 question-level for long-count items* — a naive ≥0.80 over ALL items would be unwinnable on high-k counts
  and could kill a genuinely-good method; closed by the ≤10-record restriction + diagnostic stratum.
Residual un-closable-in-L0: the exact ET subset size and the exact ET oracle-ceiling cell need the release to
confirm; both are citations, movable only by DEC, and do not change any KILL threshold.

---

## 5. Fable go/no-go (2026-07-07, model:fable)

Verdict: **BLOCKED (not FROZEN); PAPER-FEASIBLE = YES (parked); pivot the audio lead now — but NOT to
QRHEAD-A.** Key points folded in above and into the meta:
- FROZEN would imply we validated and chose to pause; we validated nothing → **BLOCKED**.
- Lane survives novelty → **park with a cheap weekly release-watch, do not staff.**
- **QRHEAD-A shares the blocker** (it needs the same unreleased VoiceGiraffe single-hop tiers + gold
  timestamps) → pivoting audio→audio is a non-move. Rule QRHEAD-A **BLOCKED-by-extension** pending its own
  10-minute confirmation.
- The single shared VoiceGiraffe dependency blocks **both** audio lanes → shift live program effort to
  **PIXLEDGER** (independent doc data) or the **C1 text fallback** until VoiceGiraffe ships.
- **P0 = KILL-only, never GO** (folded); refuse any self-generated-caption beat-the-panel bar (folded).

---

## 6. Handoff

- **S1a: DO NOT BUILD.** Precondition (data available) is unmet; lane STATUS = BLOCKED. S1a stays blocked.
- **Program-level (for the human / X-CONS):** both audio lanes are data-blocked on one upstream dependency →
  the live probe-week effort should be PIXLEDGER + (optionally) the C1 text fallback; the two audio lanes ride
  a release-watch.
- **Re-open trigger:** weekly poll of `github.com/LivingFutureLab/VoiceGiraffe` (now 404) and
  `huggingface.co/api/datasets?author=LivingFutureLab` (now empty). On release → verify captions **and**
  human-verified spans are in scope → discharge the two release-gated residuals (exact ET count/ceiling cell;
  span-source AUTO-vs-human) → then, and only then, flip to FROZEN (chmod 444 + verdict-tree sha256-pin in
  S1a). If spans ship, the P2 human-labeling PARTIAL boundary collapses.
- **When unblocked, target for S1a:** LALM perception engine = **MiMo-Audio-7B** (primary, non-Qwen),
  Audio-Flamingo-3 as cross-engine verifier; subset = VoiceGiraffe **Event Tracking**; files to load =
  this note + `ledger_frozen_meta.json` (bars) + `agent_logs/L0.md` footer.
