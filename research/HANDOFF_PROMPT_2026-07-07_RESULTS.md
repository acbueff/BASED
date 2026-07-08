# HANDOFF — BASED probe-week RESULTS (2026-07-07 → 08). For the human.

**Written by:** X-CONS consolidation (finalized 2026-07-08 after the prior orchestrator session ran out of
tokens mid-bookkeeping). **No GPU. Nothing pushed. Spine deltas STAGED, NOT ingested — that is your gate.**

**Read order:** this file → `research/agent_logs/X-CONS.md` (full staged spine blocks + Fable's verbatim
final review) → `research/design_notes/panel_is_the_ceiling_draft_outline_2026-07-07.md` (the recommended
deliverable).

---

## 0. Bottom line (30 seconds)

The probe-week is **complete and honestly exhausted at cheap-probe scope.** Five method lanes ran under the
DEC1 hard rule (beat the composed BM25+dense+reranker+IRCoT+full panel at ≤8–9B on a real public benchmark).
**All five resolved to a negative or a data-block.** Fable's final verification call: **ENDORSE-WITH-CHANGES**
(the negatives are sound; two framing corrections were folded, below). No STOP was overturned.

The deliverable is the cross-modal audit paper **"The Panel Is the Ceiling"** (draft outline already written;
its 3 PENDING rows are now RESOLVED). **This is a strong ACL/EMNLP Findings / analysis-track paper — NOT the
top-venue methods paper the MISSION originally demanded.** That gap is the central decision waiting for you.

---

## 1. What ran (all four GPU probes + builds + audit draft)

| Lane | Modality | Substrate | What ran | Outcome |
|---|---|---|---|---|
| LEDGER | audio | VoiceGiraffe | de-risk only (L0) | **BLOCKED** — data unreleased (repo 404) |
| QRHEAD-A | audio | VoiceGiraffe | de-risk only (Q0) | **BLOCKED** — shares the VG data block |
| LEDGER-V | video | EC-Bench | full cheap-kill (LV0→LV1a→LV-P01, GPU) | **KILLED** at LV_P1b |
| PIXLEDGER | docs | LongDocURL→DocFinQA | full cheap-kill ×2 (P0d→P1a→P-P01→DocFinQA re-run, GPU) | **SUBSTRATE-BLOCKED then KILLED** at SCC-gate |
| C1-TTT | text | OOLONG-synth | 2 free pre-build kills (T0→T1a→T-P01, GPU panel) | **NOT SURVIVED** — lane-triage negative |
| DS0 | all | — | dataset-exhaustiveness sweep (no GPU) | native-audio CERTAIN-blocked; video/doc revivals found |
| audit draft | cross-modal | — | "Panel Is the Ceiling" outline authored | base-case deliverable, ready to fill |

---

## 2. Every verdict, with the key numbers

- **LEDGER-V (video, EC-Bench) — KILLED `KILL_P1b_WITHIN_SPAN`** (Fable: clean kill, PARK). Substrate FIT
  (gold-span oracle round-trip = 1.000 on all 1699 items; eater does not fire, ~0.88 headroom). Death on the
  clean download-complete counting leg (**N=47**): precision 0.984 but **question_level 0.298 < 0.45**,
  driven by within-span UNDER-recall 0.488. Enum leg (N=39) supporting only (metric-strictness-confounded).
  Extractor: Qwen2.5-VL-7B; eater: Qwen3-VL-8B. Within-span frames sampled at 12/gold-span
  (`LEDGER_V_SPAN_FRAMES=12`). Commit 693f36a.
- **PIXLEDGER (docs, DocFinQA) — KILLED `KILL_SCC_GATE`** (Fable: clean kill, PARK, do NOT build CiteVQA — the
  strongest negative of the week). Clean executable gold-program oracle 1.000 (exec round-trip 0.997) vs
  comparator 0.250 (+0.750 PASS) ▶ eater 0.000 (+1.000 PASS) ▶ **P1 FAIL** — precision **0.162** / gold-fact
  recall **0.256** / yield 0.800 / question_level **0.047** (three legs miss by 0.64–0.79). N=150 of 681
  in-scope. Extractor: Qwen2.5-7B text reader. Commit 4a45bd8. (First attempt on LongDocURL was
  SUBSTRATE-BLOCKED — its gold is prose, not region records; commit 403b803. The `assert_gold_clean` load-gate
  now prevents that trap institutionally.)
- **C1-TTT (text, OOLONG-synth) — NOT SURVIVED, lane-triage negative, leaf `PRE2_EASE_ABLATION` → HUMAN**
  (Fable: STOP the lane, off-ladder qTTT vetoed). PRE1 panel-ceiling PASSES: **5-arm** panel max = **0.269**
  < 0.50 (bm25 0.269 > ircot 0.231 > dense 0.180 > reranker 0.179 > full 0.161; 6th thinking arm
  terminated-incomplete, leaf-robust) → real headroom exists, retrieval does NOT saturate. PRE2 TRIPS:
  EASE-TTT evidence-supervision only +1.2/+1.9/+0.5pp over query-only (sub-2B). REP (qTTT@8B on LongBench-v2,
  ~75K-token median) infeasible in a ≤1–2 GPU-day budget → no adjudicable EAT result. Commit 1b7e0eb. (Also
  fixed a real OOLONG loader bug — T1a named answer-types absent from the released data.)
- **LEDGER + QRHEAD-A (audio) — BLOCKED (not killed).** VoiceGiraffe (arXiv:2605.27976) is the uniquely
  required substrate for the hour-scale native-audio headline; data unreleased (404, no HF, no timeline). DS0
  confirmed no released fallback preserves the headline. Both PAPER-FEASIBLE, parked on a weekly release-watch.

**The convergent thesis (F1):** on the two FIT-substrate lanes (video + docs), the gold-record oracle passes
at ~1.0 and a plain reader scores ~0.0 — so the Python/executable AGGREGATION is not the wall; the ≤9B
RECORD-EXTRACTOR is (within-span under-recall in video; operand selection/ranking collapse in docs). Extends
the SCC/HASTE ~0.78 unverified-per-record wall. **CONFOUND (folded per Fable MAJOR-1): both extractors are the
same model family (Qwen2.5, 7B-class). F1 is a working-scale hypothesis, not a confirmed cross-modal law,
until a non-Qwen ≤9B extractor replicates it.**

---

## 3. Staged spine deltas (ids assigned; NOT ingested — your gate)

Full patch blocks are in `research/agent_logs/X-CONS.md` §2. One-liners:

- **F1** — the cross-modal ≤9B extraction wall (central finding; Qwen-family-scoped hypothesis). `[CONFIRMED-INTERNAL]`
- **F2** — LEDGER-V KILLED at LV_P1b (within-span under-recall, EC-Bench). `[CONFIRMED-INTERNAL]`
- **F3** — PIXLEDGER KILLED at the SCC-gate (DocFinQA; the strongest negative). `[CONFIRMED-INTERNAL]`
- **F4** — the LongDocURL prose-substrate trap + the `assert_gold_clean` institutional fix. `[CONFIRMED-INTERNAL]`
- **F5** — C1-TTT lane-triage negative (panel weak, headroom exists, but un-adjudicable cheaply). `[CONFIRMED-INTERNAL]`
- **F6** — native-audio hour-scale headline CERTAIN-blocked on data (not a method defect). `[CONFIRMED-INTERNAL]`
- **O2** — is the ≤9B extraction wall relievable by a stronger/different (non-Qwen) extractor? (human-gated)
- **O3** — will a released substrate revive the audio lanes within the tightening exclusive window? (release-watch)
- **O4** — does a faithful efficient-KV qTTT enter the aggregation regime? (human-gated; top heavier-build candidate)
- **DEC3** — adopt the three-paths program (historical; amended twice — park audio, open LEDGER-V lead).
- **DEC4** — DocFinQA substrate pick for PIXLEDGER (your ratified 2026-07-07 call).
- **DEC5** — probe-week STOP → the cross-modal audit paper is the deliverable. **(PROPOSED — awaits your sign-off.)**

**Next-free ids after you ingest: F7 / O5 / DEC6.** All findings are tagged `[CONFIRMED-INTERNAL]` (not
`[CONFIRMED]`) pending the cross-family review — see §6.

---

## 4. Audit-draft status + what it still needs

The draft outline (`panel_is_the_ceiling_draft_outline_2026-07-07.md`) exists with an 11-row evidence table.
Its 3 PENDING rows are now RESOLVED-NEG (LEDGER-V row 3, PIXLEDGER row 4, C1-TTT row 5). Still needs, before
submission:

1. **Fill placeholder rows 7–10** (HASTE selection / compression / reader-training / TTT negatives) with exact
   benchmarks/bars/walls — **needs your HASTE-v2 spine access** (this working dir has none).
2. **Confirm rows 6 (SCC) and 11 (O13)** exact cells against the spine.
3. **Cross-family review of the load-bearing negatives** (F1/F2/F3) — see §6.
4. **Per-modality panel-translation defense** + the "why-use-this" for each live modality (esp. EC-Bench video
   counting, where the privacy story that motivated LEDGER-audio is gone).
5. **Pin the title claim** as "nothing buildable ≤9B beats the panel," NEVER "the panel is adequate" (Fable:
   F5/PRE1 shows the ceiling is *low*, max 0.269 — that is both your best headroom evidence and the biggest
   reviewer-attack surface).
6. Venue + positioning vs the saturating literature (DS0: exclusive windows closing monthly).

---

## 5. Decisions waiting for you

1. **Ingest the staged spine?** (F1–F6 / O2–O4 / DEC3–DEC5 → next-free F7 / O5 / DEC6.) One `git`-free
   copy-paste from X-CONS.md §2 into the four spine files.
2. **Adopt the audit paper + pick a venue?** (DEC5.) Findings/analysis-track is the honest calibration.
3. **Fund any heavier, human-gated build?** All explicitly OUT of cheap-probe scope:
   - **O2 — non-Qwen ≤9B extractor replication** of the SAME frozen bars (video and/or docs). *Cheapest,
     highest-value:* it directly promotes or demotes F1 from "Qwen-class hypothesis" to "cross-family law."
   - **O2 — a categorically stronger extractor** for LEDGER-V / PIXLEDGER (recall walls are in-principle
     relievable; the doc ~0.75 margin forecloses in-class tweaks).
   - **O4 — efficient-KV qTTT** (frozen full-context K/V + span-only W_Q) + a full-length LongBench-v2
     replication — the one experiment that could still adjudicate C1-TTT (the only lane where the panel
     measured weak with no method measurement ever taken). Fable: correct top human-gated candidate.
4. **Keep the audio release-watch running?** (O3 — VoiceGiraffe weekly check; plus the Q0-authorized,
   interpretability-only G1 head-existence side-probe on released BLAB+AudioMarathon.)

---

## 6. Epistemic caveat (prominent — do not skip)

Every P-estimate, bar, novelty call, and verdict in this program is **Claude-generated** (de-risk agents →
Fable → this consolidation — all Claude). No lane SURVIVED, so there is no positive to cross-family-validate;
but the NEGATIVES are also Claude-adjudicated — a self-consistent loop that could be **confidently wrong**.
Frozen, sha256-pinned, pre-registered bars make these negatives more trustworthy than free-form judgments (the
freeze protects against goalpost-moving, not against a shared blind spot). **BEFORE the audit paper's claims
are treated as external-grade, a cross-family review (gpt-5.3-codex per the review-panel-models memory; note
Cursor has no glm — glm-5.2-high silently falls back to Claude) should sanity-check F1/F2/F3.** This is why
the staged findings are tagged `[CONFIRMED-INTERNAL]`.

Minor methodology gaps Fable flagged for the paper's methods section (none change any kill leaf):
- **F2 mechanism:** within-span sampling was 12 frames/gold-span; the under-recall is "VLM recognition
  AND/OR temporal-sampling density" — do not over-claim "the VLM misses instances" without the sensitivity check.
- **F3 pre-registration:** the DocFinQA 150-of-681 eval subset was a `--limit 150` head-slice, NOT a seeded
  random pre-draw (LV-P01 and T-P01 both pre-drew) — disclose it; margins 0.64–0.79 make it immaterial to the kill.
- **F5 panel:** quote the OOLONG panel as **5-arm** (the 6th thinking arm terminated-incomplete; leaf-robust).

---

## 7. State verification (as of this handoff)

- GPU: idle; `.haste_gpu.lock` empty. All lane commits landed (see `git log`).
- Frozen metas untouched: `c1_ttt` / `ledger_v` / `pixledger` still `chmod 444`, sha256-pins intact;
  `ledger` / `qrhead_a` writable-by-design (BLOCKED, never frozen).
- Spine files unedited (staged only). Nothing pushed. Nothing ingested.
- Housekeeping: removed the smoke leftover `scripts/results_pixledger_pp01_docfinqa_smoke.json`; left
  `BASED_math_intuition.md` and `retro/RETRO_FRAME.md` untouched (pre-existing, not this consolidation's).
