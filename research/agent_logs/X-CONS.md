# X-CONS — probe-week final consolidation (2026-07-07)

**Agent:** X-CONS · **Rig:** fenhabbanis · **GPU:** none (consolidation only). **Mandate:** consolidate a
completed probe-week (every lane resolved to a negative/block), STAGE spine deltas (NOT ingest — human gate),
get a Fable final review, write the human's return handoff. **NEVER ingest the spine; NEVER push.**

Live spine tails read for the authoritative next-free ids: `FINDINGS.md` → **F1**, `OPEN_QUESTIONS.md` → **O2**,
`DECISIONS.md` → **DEC3**. (ORCHESTRATION's advisory counter agreed; DEC3 is consumed here by the program-adopt
record, as Fable MINOR-11 anticipated.)

---

## 1. The probe-week outcome (one paragraph)

Five method lanes were opened under the DEC1 hard rule (beat the composed BM25+dense+reranker+IRCoT+full panel
at ≤8–9B on a real public benchmark). **All five resolved to a negative or a block.** Two audio lanes (LEDGER,
QRHEAD-A) are BLOCKED on one shared upstream dependency — VoiceGiraffe's data is unreleased (repo 404) and DS0
confirmed no released fallback revives the hour-scale native-audio headline. LEDGER-V (video, EC-Bench) was
KILLED at LV_P1b. PIXLEDGER (documents) was SUBSTRATE-BLOCKED on LongDocURL, then KILLED at the SCC-gate on the
human-ratified DocFinQA substrate. C1-TTT (text, OOLONG-synth) resolved to a lane-triage negative. **The
convergent finding:** in the two lanes that ran on FIT substrates (LEDGER-V video, PIXLEDGER DocFinQA), the
gold-record oracle passes at ~1.0 and a plain reader scores ~0.0 — so the Python aggregation is NOT the wall;
the **≤9B RECORD-EXTRACTOR is** (within-span under-recall in video; operand selection/ranking collapse in docs).
This extends the SCC/HASTE lineage across modalities and is the spine of the cross-modal "Panel Is the Ceiling"
audit paper. The three_paths §5 fallback ladder therefore resolves to its terminal rung: **no lane cleared §0 →
the audit paper is the deliverable.**

---

## 2. STAGED SPINE DELTAS (patch blocks — NOT ingested; the human ingests these)

> These are ready-to-paste blocks for `research/{FINDINGS,OPEN_QUESTIONS,DECISIONS,JOURNAL}.md`. X-CONS is the
> sole id-assigner but staging ≠ ingesting. Do NOT ingest without human sign-off. Every P-estimate/bar/verdict
> below is Claude-generated (see the epistemic caveat, §5).

### 2a. FINDINGS.md (append; next-free after this block = F7)

```
## F1 — The cross-modal extraction wall (the probe-week's central finding) [CONFIRMED-INTERNAL]
On the two lanes that ran on FIT substrates, the verified/executable-aggregation *crux* is NOT the wall — the
≤9B record-EXTRACTOR is. Video (LEDGER-V/EC-Bench): gold-span oracle round-trip = 1.000 on all 1699 items, a
plain reader/eater ~0.02–0.05; the method dies on within-span instance recognition. Documents
(PIXLEDGER/DocFinQA): executable gold-program oracle = 1.000 (exec round-trip 0.997), a plain reader = 0.000;
the method dies on operand selection/ranking. In both, the mechanism had ~0.75–0.88 of oracle room and the
Python aggregation is exact GIVEN clean records — but a coverage-guaranteed ≤9B perception/extraction engine
cannot PRODUCE clean records even when handed the exact gold evidence window. This is the SCC ~0.78
unverified-per-record wall recurring under execution-amplification, now demonstrated in VIDEO and DOCUMENTS
(extends SCC/HASTE prior-art). **CONFOUND (Fable MAJOR-1): both FIT-substrate extractors are the same model
family — Qwen2.5-VL-7B (video) and Qwen2.5-7B (docs). F1 is therefore supported as two modalities × ONE
≤9B-extractor family: a well-instrumented, SCC/HASTE-consistent working-scale HYPOTHESIS, not a confirmed
cross-modal law. A non-Qwen ≤9B extractor replication (O2) is required before F1 is treated as external-grade.**
Consequence (working-scale, within the tested extractor class): the composed retrieval panel is the practical
ceiling and no verified-executable-ledger method built on a ≤9B (Qwen-class) extractor clears the §0 hard rule.

## F2 — LEDGER-V KILLED at LV_P1b (within-span recognition), EC-Bench [CONFIRMED-INTERNAL]
Verdict leaf KILL_P1b_WITHIN_SPAN (Fable: clean kill, PARK). Substrate FIT (oracle round-trip 1.000 on all
1699 items — oracle metric only; eater does not fire, ~0.88 headroom). Death on the counting leg (the clean,
apples-to-apples, download-complete metric = EC-Bench's own exact-integer count, **N=47 counting** / **N=39
enum** download-complete items): precision 0.984 (excellent — NOT the pre-registered false-positive
compounding) but question_level **0.298 < 0.45** (DECISIVE; N=47, quote the binomial CI in any external text),
driven by within-span UNDER-RECALL 0.488. **MECHANISM ATTRIBUTION (Fable MAJOR-2, softened): within-span
frames were uniformly sampled at LEDGER_V_SPAN_FRAMES=12 (12 frames per gold span). The under-recall is
"within-span under-recall = VLM recognition AND/OR 12-frame/span temporal-sampling density" — the ≤9B VLM
misses instances (it does not hallucinate them), but whether pure recognition or partly sampling sparsity is
unresolved; the KILL leaf is unaffected either way.** Enumeration fails the same gate (precision 0.443, q-level
0.000) but is metric-strictness-confounded (supporting only). Kill SCOPED to the frozen Qwen2.5-VL-7B extractor
arm; a stronger extractor = a NEW probe with a fresh frozen meta, never an un-kill. Models: Qwen2.5-VL-7B
(extractor) + Qwen3-VL-8B (thinking eater). (LV-P01, commit 693f36a.)

## F3 — PIXLEDGER KILLED at the SCC-gate (KILL_SCC_GATE), DocFinQA [CONFIRMED-INTERNAL]
Verdict leaf KILL_SCC_GATE (Fable: clean kill, PARK, do NOT build CiteVQA). Clean executable oracle (gold
FinQA programs; exec round-trip 0.997 — no VLM needed for gold). Ladder (N=150, Qwen2.5-7B text reader):
P0 oracle 1.000 vs comparator 0.250 = +0.750 PASS ▶ P0b eater 0.000 = +1.000 PASS (M2 eater-within-window
0.000 → not a truncation artifact) ▶ P1 FAIL — precision 0.162 / gold-fact recall 0.256 / yield 0.800 /
question_level 0.047; three legs miss by 0.64–0.79 (an order of magnitude beyond any ±0.03 band). Diagnostic:
gold operands verbatim in-context but the 7B extractor out-ranks them / finds nothing — a real selection/
ranking failure in the shared ≤9B bottleneck, not a harness bug or lost table structure. Every false-SURVIVAL/
false-KILL instrument closes in the kill's favour (bijective 0.040≈0.047; errors uncorrelated; floor 0.037
arithmetically dead). Kill SCOPED to the ≤9B question-conditioned coverage-sweep+span-grounding+program-exec
class; the text descope made the gate strictly EASIER than dual-channel-on-images, so a KILL here is
a-fortiori decisive → PIXLEDGER does NOT escalate to CiteVQA. (P-P01-docfinqa, commit 4a45bd8.)

## F4 — The LongDocURL prose-substrate trap + the assert_gold_clean institutional fix [CONFIRMED-INTERNAL]
PIXLEDGER's first P-P01 attempt was SUBSTRATE-BLOCKED (not killed) on LongDocURL: its `detailed_evidences` are
PROSE reasoning traces, not the region-typed bbox triples the frozen meta assumed (answer stated verbatim
inline in 74.1% of in-scope items; 24.0% of harvested "gold_records" are page-refs; only 401/584 rows carry any
bbox). The P0/P0b/P1 rungs are all uncomputable on prose gold, so reporting the low oracle (0.118) as a KILL
would enter a FALSE "no aggregation headroom" finding — exactly the false-kill the factor-out-extraction design
exists to prevent → verdict = SUBSTRATE-BLOCKED, ladder stays live for the human's substrate pick. This is now
institutionally prevented: an on-load `assert_gold_clean` gate (machine-readable facts+program + exec
round-trip ≥ 0.85) rejects prose gold; DocFinQA passes at 0.997, LongDocURL would fail. The cheap-kill ladder
is now substrate-portable with a gold-fitness gate. (P-P01, commit 403b803; fix in P-P01-docfinqa, 4a45bd8.)

## F5 — C1-TTT lane-triage negative (OOLONG-synth) [CONFIRMED-INTERNAL]
Verdict leaf PRE2_EASE_ABLATION → HUMAN (Fable: NOT SURVIVED, a lane-triage negative — weaker than a clean
method-kill, stronger than a substrate-block; STOP the lane). Two FREE pre-build checks fired before any GPU
spend: PRE1 (panel-ceiling) PASSES — on OOLONG-synth @16K (n=100) the **5-arm** composed panel is genuinely
weak, max(panel)=0.269 (bm25 0.269 > ircot 0.231 > dense 0.180 > reranker 0.179 > full-context 0.161; the 6th
arm, FLOP-matched thinking, TERMINATED-INCOMPLETE — bounded ≤1.0, cannot change the leaf), so real headroom
EXISTS and retrieval does NOT saturate (bm25 > full-context: the reader gains nothing from seeing the whole
context on frequency/aggregation). This is the sharpest datum that headroom exists AND the biggest
reviewer-attack surface — the audit-paper claim must be pinned as "nothing buildable ≤9B beats the panel,"
NEVER "the panel is adequate." But the TTT lane cannot be cheaply adjudicated: PRE2 TRIPS — EASE-TTT
(2606.06906) reports evidence-supervision adds only +1.2/+1.9/+0.5pp over query-only TTT (sub-2B, none >+2.0pp),
pre-denting C1's sole differentiator (the F22 evidence SOURCE); and REP (reproducing qTTT@8B on LongBench-v2,
median ~75K tokens) is INFEASIBLE in a ≤1–2 GPU-day probe, so no EAT kill on an unreplicated baseline. Also
fixed a real OOLONG loader bug (T1a's OOLONG_ANSWER_TYPES named STRING/CATEGORICAL/BOOLEAN, absent from the
released data; live types LABEL/COMPARISON/NUMERIC/USER/MONTH_YEAR/DATE). (T-P01, commit 1b7e0eb.)

## F6 — The native-audio hour-scale sparse-event headline is CERTAIN-blocked on data [CONFIRMED-INTERNAL]
Two independent, source-verified dataset sweeps (L0 + DS0): VoiceGiraffe (arXiv:2605.27976) is the uniquely
required substrate for the hour-scale native-audio composed-panel headline and its data is unreleased (repo 404
API-confirmed, no HF dataset, no timeline). No released fallback preserves the headline (AudioMarathon ≤5min;
BLAB speaker-count/speech-only; LAT contaminated). Consequence: LEDGER and QRHEAD-A are BOTH blocked on this one
shared upstream dependency — a data-release/logistics wall, not a method or novelty defect (Fable: both lanes
PAPER-FEASIBLE, parked on a weekly release-watch). The verified-executable-ledger METHOD is itself
substrate-portable and was revived on released VIDEO (EC-Bench) and DOC (DocFinQA/CiteVQA) substrates — where
it then hit F1's extraction wall. (L0, Q0, DS0.)
```

Next-free after this block: **F7**.

### 2b. OPEN_QUESTIONS.md (append; next-free after this block = O5)

```
## O2 — Is the ≤9B extraction wall (F1/F2/F3) relievable by a categorically stronger/different
record-extractor? — OPEN (human-gated, out of cheap-probe scope)
Video: within-span UNDER-recall — a larger/native-video VLM or ASR-augmentation for audio-event counts might
lift recall (a recall wall, unlike a false-positive wall, is in principle relievable). Docs: an operand
selection/ranking collapse — a materially different extraction mechanism (not prompt/sweep tweaks; the ~0.75
decisive margin forecloses in-class variants). EITHER would be a NEW probe with a fresh cheap-kill sign-off and
a new frozen meta — NEVER an un-kill of F2/F3. **The cheapest disambiguator (Fable MAJOR-1): a non-Qwen
≤9B extractor (e.g. InternVL / Molmo / a non-Qwen text reader) re-run of the SAME frozen bars — if it also
collapses, F1 promotes from a Qwen-class hypothesis toward a cross-family law; if it clears, F1 was an
extractor-family artifact.** Carries the LV-P01 and P-P01-docfinqa open questions.

## O3 — Will a released substrate revive the native-audio (and interpretability) lanes within the tightening
exclusive window? — OPEN (weekly release-watch)
Will VoiceGiraffe (or an equivalent) release audio + per-clip captions + human-verified gold-evidence spans
within the ~2–4 mo (tightening) exclusive window, re-opening LEDGER + QRHEAD-A? Sub-question (VG-independent,
Q0-authorized, interpretability-only): do query-focused RETRIEVAL heads exist in a NON-Qwen LALM over
NON-speech audio, or does the localization signal live only in activation space (steering) — positional vs
semantic heads? Answerable now via the time-boxed G1 existence side-probe (BLAB + AudioMarathon), human call.

## O4 — Does a funded, faithful, efficiently-implemented qTTT enter the aggregation regime? — OPEN
(human-gated, out of cheap-probe scope)
Does a faithful efficient-KV qTTT (frozen full-context K/V + span-only W_Q adaptation) beat a FLOP-matched
thinking arm on 128K-length OOLONG aggregation (the EAT question T-P01 could not reach), AND would an F22
head-attention target beat an EASE within-context-retriever target by more than EASE's own ≤1.9pp? Requires the
efficient-KV build + a full-length LongBench-v2 replication (REP) — a distinct, non-cheap effort. Carries the
T-P01 open question.
```

Next-free after this block: **O5**.

### 2c. DECISIONS.md (append; next-free after this block = DEC6)

```
## DEC3 — Adopt the three-paths program (historical, human-directed). *(2026-07-06/07)*
Run three deep-dive lanes under DEC1 — LEDGER (long-audio aggregation), QRHEAD-A (audio attention-head
retrieval readout), PIXLEDGER (long-document cross-page numeric aggregation) — as pre-registered, frozen,
sha256-pinned cheap-kill probes (three_paths_program_2026-07-07.md). AMENDED by two human reallocations the
same week: (1) VoiceGiraffe data 404 → PARK both audio lanes on a release-watch, UN-PARK C1-TTT (text) as
co-lead; (2) after T0/P1a/DS0 → open LEDGER-V (video/EC-Bench) as the NEW LEAD (the program's identity is the
verified-executable-ledger METHOD, not "native audio"). Active probe-set became LEDGER-V ∥ PIXLEDGER ∥ C1-TTT.

## DEC4 — DocFinQA substrate pick for PIXLEDGER (human, ratified). *(2026-07-07)*
After the LongDocURL prose-trap (F4), re-run PIXLEDGER's P0 oracle on DocFinQA FIRST (native gold facts +
executable arithmetic programs = a clean CPU oracle, cheapest), CiteVQA second (element bboxes, needs a
validated record-builder). A substrate swap is a human decision, no agent self-swap. Ratified in the frozen
meta; bars unchanged and substrate-independent (pin 0b772117… intact).

## DEC5 — Probe-week STOP → the cross-modal audit paper is the deliverable. *(PROPOSED — awaits human sign-off)*
Every lane resolved to a negative/block (F1–F6): LEDGER-V KILLED, PIXLEDGER KILLED, C1-TTT lane-triage
negative, LEDGER + QRHEAD-A BLOCKED on data. The pre-set stop rule ("if LV-P01 and P-P01 both die, the
probe-week ends and the audit ships") is met and exceeded (T-P01 also died). The three_paths §5 fallback ladder
resolves to its terminal rung: no lane cleared §0 → the deliverable is the cross-modal "The Panel Is the
Ceiling" audit paper (draft outline authored, 3 PENDING rows now RESOLVED). The methods hunt under DEC1, as
scoped, is exhausted at working scale. HUMAN ratifies: (a) STOP the probe-week; (b) adopt the audit paper +
pick a venue; (c) whether any lane merits a heavier human-gated build (O2 stronger-extractor variants; O4
efficient-KV qTTT) — all explicitly OUT of cheap-probe scope.
```

Next-free after this block: **DEC6**.

### 2d. JOURNAL.md (append — narrative)

```
### 2026-07-07 — probe-week CLOSED: every lane negative/blocked → audit paper is the deliverable (X-CONS)
The BASED probe-week ran five method lanes under DEC1 and every one resolved to a negative or a block. Audio
(LEDGER, QRHEAD-A): BLOCKED on VoiceGiraffe's unreleased data (F6), parked on a release-watch. Video (LEDGER-V,
EC-Bench): KILLED at LV_P1b — within-span under-recall, oracle 1.000 / q-level 0.298 (F2). Documents
(PIXLEDGER): SUBSTRATE-BLOCKED on LongDocURL's prose gold (F4), then KILLED at the SCC-gate on DocFinQA — clean
executable oracle 1.000, ≤9B extraction precision 0.16 / recall 0.26 / q-level 0.05 (F3). Text (C1-TTT,
OOLONG-synth): lane-triage negative — panel weak (headroom exists) but the TTT lane un-adjudicable cheaply
(EASE ≤1.9pp evidence-source pre-emption; qTTT replication infeasible) (F5). The convergent thesis (F1): the
Python aggregation is NOT the wall (oracle ~1.0, plain reader ~0.0); the ≤9B RECORD-EXTRACTOR is — the SCC/HASTE
wall recurring under execution-amplification, now in video and documents. Fallback ladder resolves to its
terminal rung: audit paper (DEC5, proposed). Staged F1–F6 / O2–O4 / DEC3–DEC5 for human ingest (NOT ingested).
Next-free ids after ingest: F7 / O5 / DEC6.
```

---

## 3. The fallback ladder resolution (three_paths §5)

NO lane cleared §0. All died/blocked → **the cross-modal "The Panel Is the Ceiling" audit paper is the
deliverable** (the terminal ladder rung, upgraded by every negative). The draft outline
(`panel_is_the_ceiling_draft_outline_2026-07-07.md`) was authored this week with rows 3/4/5 marked PENDING;
they can now be filled RESOLVED:

- **Row 3 (LEDGER-V, video):** PENDING → **RESOLVED-NEG.** Wall realized = within-span under-recall (NOT the
  anticipated false-positive compounding); oracle 1.000, count precision 0.984, q-level 0.298 < 0.45. (F2)
- **Row 4 (PIXLEDGER, documents):** PENDING → **RESOLVED-NEG** on DocFinQA (substrate swapped from LongDocURL,
  F4/DEC4). SCC-gate: oracle 1.000, precision 0.162 / recall 0.256 / q-level 0.047. (F3)
- **Row 5 (C1-TTT, text):** PENDING → **RESOLVED-NEG** (lane-triage): PRE1 panel-ceiling passes (max 0.269),
  PRE2 EASE-ablation trips (≤1.9pp), REP infeasible. (F5)

The draft still needs (its own §5 checklist, now partly dischargeable):
1. Fill placeholder rows 7–10 (HASTE selection/compression/reader-training/TTT negatives) with exact
   benchmarks/bars/walls from the HASTE spine — **needs the human's HASTE repo/spine access** (X-CONS has no
   HASTE-v2 spine access from this working dir).
2. Confirm rows 6 (SCC) and 11 (O13 F41/DEC23) exact cells against the spine.
3. Rows 1/2 (audio) stay RESOLVED-BLOCKED (data-release wall) — accurate as written.
4. **Cross-family review of the load-bearing negatives** (gpt-5.3-codex-high / glm per the review-panel-models
   memory) BEFORE the claims are treated as external-grade (the epistemic caveat, §5).
5. Per-modality panel-translation defense; the "why-use-this" for each live modality (esp. EC-Bench video
   counting); venue + positioning vs the saturating literature (windows closing monthly).

**Venue calibration (from the proposal, honest):** a strong ACL/EMNLP **Findings / analysis-track** paper if
written sharply — the cross-modal version (4 modalities, pre-registered + frozen) is a strictly stronger
version of the single-modality DEC3 deliverable, but it is NOT the top-venue methods paper MISSION originally
demanded. This records that MISSION's hard rule (DEC1), as scoped, is unsatisfiable at working scale.

---

## 4. Fable final review

**FINAL CALL: ENDORSE-WITH-CHANGES** — the probe-week's negatives are sound and the ladder resolution is
correct; two framing corrections (F1 model-family confound, F2 mechanism attribution) must land before the
handoff is external-facing. (Model: fable, 2026-07-08. Fable cross-checked every load-bearing number in the
consolidation against the three lane footers and found no transcription drift.)

**Per-negative ruling:**

- **F2 (LEDGER-V, LV_P1b) = clean-kill on the bar; mechanism label defensible-with-caveat** — frozen metric
  bar, download-complete subset, oracle 1.000 on all 1699 items, counting q-level 0.298 vs 0.45 far outside
  the ±0.03 band, kill correctly resting on the clean counting leg (precision 0.984, under-recall 0.488) not
  the strictness-confounded enum leg; the KILL stands regardless of mechanism, but the "VLM misses instances"
  attribution is unconfirmed until the within-span frame-sampling density is disclosed.
- **F3 (PIXLEDGER, KILL_SCC_GATE) = clean-kill, the strongest negative of the week** — oracle 1.000 (exec
  round-trip 0.997, no VLM in gold path), eater 0.000 with M2 within-window control, bijective re-score
  (0.040≈0.047) and independent-error prediction (0.056≈0.047) closing both gaming escapes, pre-run diagnostic
  showing verbatim gold operands out-ranked (a coherent 0.16-precision selector, not a harness-bug zero);
  margins 0.64–0.79 foreclose in-class rescue and the text-descope is a fair a-fortiori kill through the
  shared ≤9B selection bottleneck, not a moved goalpost.
- **F5 (C1-TTT lane-triage) = defensible STOP, correctly NOT a kill** — PRE1 panel-ceiling genuinely passes
  (max 0.269, real headroom), PRE2 is a literature-based pre-emption (EASE ≤1.9pp, sub-2B only — a carried
  caveat, not evidence), and REP at ~75K-token median is genuinely infeasible in a 1–2 GPU-day budget so no
  EAT result would be adjudicable; labeling it a triage negative rather than a method-kill is the honest
  posture, and the off-ladder qTTT veto was right.

**F1 thesis strength (one honest sentence):** Two FIT-substrate data points in two modalities, but both
extractors are the same model family (Qwen2.5, 7B-class) — so F1 is a well-instrumented, SCC/HASTE-consistent
working-scale *hypothesis* about the ≤9B extraction wall, not a confirmed cross-modal law, and the staged
[CONFIRMED] tag plus "demonstrated in VIDEO and DOCUMENTS" reads one notch stronger than n=2-lanes ×
n=1-extractor-family supports.

**Audit-paper recommendation:** Agree — the fallback ladder resolves correctly, "The Panel Is the Ceiling" is
the right deliverable, and the ACL/EMNLP Findings/analysis-track calibration is honest (a boundary-and-discipline
paper, not a methods paper; claiming otherwise re-earns the HASTE rejection). Framing change: PRE1 shows the
ceiling is *low* on text aggregation (max 0.269, bm25 > full-context), so the title claim must be pinned as
"nothing buildable ≤9B beats the panel," never "the panel is adequate," and row 5 should carry that nuance
explicitly — it is both the best evidence that headroom exists and the biggest reviewer-attack surface.

**STOP overturned:** None — the probe-week is honestly exhausted at cheap-probe scope. C1-TTT is the only lane
where the panel measured weak (headroom) with no method measurement ever taken, but GPU spent without REP
produces nothing adjudicable; correct routing is O4 as the top human-gated candidate, which the consolidation
already does.

**Change-requests:**

- **MAJOR-1.** F1 text must state the extractor-family confound inline: both FIT-substrate runs used Qwen2.5
  7B-class extractors. "Cross-modal extraction wall" is currently supported as two modalities × one model
  family; the non-Qwen replication belongs in F1 itself, not only in O2. → **FOLDED into the F1 block + O2.**
- **MAJOR-2.** F2/F1 mechanism attribution: record the within-span frame-sampling rate from `ledger_v_gpu.py`
  in the F2 block before the paper claims "the VLM misses instances." If sampling was sparse relative to the
  mean 5.45 instances/question, soften to "within-span under-recall (VLM recognition and/or temporal sampling
  density)." The KILL leaf is unaffected either way. → **FOLDED: LEDGER_V_SPAN_FRAMES=12 (12 uniform frames
  per gold span); attribution softened in the F2 block.**
- **MINOR-3.** F2: quote the N (47 counting / 39 enum) and the binomial CI alongside 0.298 in any
  external-facing text; the 1699-item figure applies to the oracle only. → **FOLDED into the F2 block.**
- **MINOR-4.** Handoff/paper: note the OOLONG composed panel ran 5/6 arms (thinking arm TERMINATED-INCOMPLETE
  — leaf-robust, but quote the panel as 5-arm). → **FOLDED into the F5 block + handoff.**
- **MINOR-5.** P-P01-docfinqa: record whether the 150-of-681 eval subset was pre-drawn/seeded (the footer
  doesn't say; LV-P01 and T-P01 both do) — a pre-registration completeness gap the paper's methodology section
  will be judged on. → **CHECKED: the 150 was a `--limit 150` head-slice, NOT a seeded random pre-draw;
  recorded as a methodology gap in the handoff (does not change the kill — margins 0.64–0.79).**
- **MINOR-6.** Consider tagging the staged findings [CONFIRMED-INTERNAL] until the cross-family
  gpt-5.3-codex review runs — [CONFIRMED] sitting above the "all-Claude self-consistent loop" caveat (§5) is
  the one place the consolidation mildly oversells. The caveat itself is adequately prominent. → **FOLDED: all
  six staged findings retagged [CONFIRMED-INTERNAL].**

---

## 5. Epistemic caveat (prominent — carried into the handoff)

Every P-estimate, bar, novelty call, and verdict in this program is **Claude-generated** (de-risk agents →
Fable → this consolidation — all Claude). No lane SURVIVED, so there is no positive to cross-family-validate —
but the NEGATIVES are also Claude-adjudicated, a self-consistent loop that could be confidently wrong. Frozen,
sha256-pinned, pre-registered bars make these negatives more trustworthy than free-form judgments (the freeze
protects against goalpost-moving, not against a shared blind spot). BEFORE the audit paper's claims are treated
as external-grade, a **cross-family review** (gpt-5.3-codex-high per the review-panel-models memory — cursor
has no glm; glm-5.2-high silently falls back to Claude) should sanity-check the load-bearing negatives (F1/F2/F3
especially).

---

## 6. Housekeeping
- Removed the redundant `scripts/results_pixledger_pp01_docfinqa_smoke.json` (n_evaluated=2 smoke leftover; the
  real results are `scripts/results_pixledger_pp01_docfinqa.json`).
- Left `BASED_math_intuition.md` and `retro/RETRO_FRAME.md` untouched (pre-existing, not this consolidation's).
- NO spine file edited (staged only). NO frozen meta / bar / pin touched. NO push.

── HANDOFF FOOTER ─────────────────────────────
STEP: X-CONS         STATUS: DONE (consolidation; probe-week CLOSED)
RAN: Read every agent-log footer + the 4 result design-notes + the audit draft outline + three_paths §5 +
     ORCHESTRATION §2/counter + the live spine tails; deduped all SPINE-DELTAS-PROPOSED; assigned final ids;
     staged the spine deltas; Fable final review; wrote the human return handoff.
RESULT: All 5 lanes negative/blocked. Staged F1–F6 / O2–O4 / DEC3–DEC5 (NOT ingested). Fallback ladder →
     the cross-modal audit paper. Draft's 3 PENDING rows now RESOLVED-NEG.
FROZEN-META: none touched (consolidation only).
ARTIFACTS: research/agent_logs/X-CONS.md (this); research/HANDOFF_PROMPT_2026-07-07_RESULTS.md; ORCHESTRATION
     X-CONS row + counter note (staged); removed scripts/results_pixledger_pp01_docfinqa_smoke.json.
CPU-TESTS: N/A     GPU-RUN-CMD: N/A
SPINE-DELTAS-PROPOSED: F1–F6 / O2–O4 / DEC3–DEC5 (full blocks in §2 above; next-free after ingest F7 / O5 / DEC6).
BLOCKERS: none for consolidation. HUMAN decisions pending (DEC5): ingest the staged spine? adopt the audit
     paper + venue? fund any human-gated heavier build (O2 stronger extractor / O4 efficient-KV qTTT)?
HANDOFF → human: read research/HANDOFF_PROMPT_2026-07-07_RESULTS.md.
───────────────────────────────────────────────
