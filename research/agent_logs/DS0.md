# DS0 — long-context dataset/benchmark exhaustiveness sweep

**Agent:** DS0 (Opus 4.8). **No GPU. Does NOT edit frozen metas or the spine.** 2026-07-07.

## What I did
Adversarial sweep of the question: *is there a RELEASED long-context dataset that revives a parked audio lane
(LEDGER / QRHEAD-A) or beats/re-anchors an active lane (C1 text; PIXLEDGER docs)?* Two independent sweeps —
mine (Opus, WebSearch + arXiv/HF/GitHub-API source-checks) and a required **Fable investigation** (4-agent
team: audio / video-omni / text / documents, each verifying downloadability from live repos, not paper
promises). They **converged**; Fable's team **refined, contradicted nothing of substance** → no tie-breakers.

Full analysis + the [dataset × downloadable-now × scale × task-family × gold × contamination × lane × VERDICT]
table + reconciled Fable findings: **`research/design_notes/dataset_sweep_2026-07-07.md`**.

## Headline findings (all source-verified today)
- **AUDIO (native, priority): CERTAIN nothing revives it.** VoiceGiraffe repo still 404. BLAB (2505.03054, HF
  `oreva/blab_long_audio`, CC-BY-4.0) is the closest released asset but: counting = speaker-count (single
  aggregate, NOT sparse-event), speech-dominant, and ships **YouTube URLs not audio** (link-rot). LAT-Bench
  (2604.22245) is ≤30min captioning + **contaminated-by-design** (held-out subset of its own training corpus).
  A dedicated Jun–Jul-2026 pass found nothing new. **Corrects the frozen metas:** BLAB IS hour-scale (avg
  51min) with gold localization spans + some non-speech — the metas' "51-min speech, no counting" dismissal was
  imprecise.
- **LEDGER *method*: NOT CERTAIN.** **EC-Bench (2603.29943, github matsuolab/EC-Bench + HF vai-org/EC-Bench)** is
  RELEASED and revives the exact method (enumeration + sparse counting + gold [start,end] spans + ~50-pt oracle
  gap, panel-applies) on **long video** — but video-primary (audio complementary), videos self-download, and
  "never-happens" is annotation-permitted not a named subset. The task-superior **CoMET-Bench (2606.15320)** is
  **UNRELEASED** (watch-list). **LVOmniBench (2603.19217)** is a released omni A+V-joint + counting substrate
  (audio first-class) but MCQ, no span oracle.
- **QRHEAD-A funded headline: CERTAIN blocked.** But **BLAB adds a released hour-scale gold-span localization
  arm** for the Q0/Fable-authorized G1 existence side-probe (Q-G1x) — an *added* arm (audio-via-URLs caveat),
  not a swap for AudioMarathon (which ships its audio + is the short-ctx control).
- **C1-TTT (text): CERTAIN. OOLONG stays.** LongBench-Pro (2601.02872, HF `caskcsg/LongBench-Pro`) ships **no
  gold-span field** (schema-verified) → oracle-incapable, tiny per-cell n; LOFT-SQL (verified-downloadable) is
  the strongest natural group-by/counting complement (overlaps HoloBench regime). No re-anchor warranted.
- **PIXLEDGER (docs): NOT CERTAIN — strongest signal in the sweep.** **CiteVQA (2605.12882, HF
  `opendatalab/CiteVQA`, MIT)** ships element-level **bbox + numeric cross-page aggregation** at 40pp,
  downloadable today — judged **> LongDocURL on oracle granularity at comparable difficulty**. DocScope
  (2605.08888) is the finest oracle (bbox+facts + a verification protocol mirroring the dual-channel; scoop
  LOW-to-MODERATE, NOT scooped); FinMMDocR (2512.24903) has the ideal numeric+executable design but its visual
  page images are blocked until post-acceptance.

── HANDOFF FOOTER ─────────────────────────────
STEP: DS0            STATUS: DONE
RAN: Adversarial released-dataset exhaustiveness sweep across audio(priority)/text/document/omni-video, 2024–2026;
     source-verified every survivor against live GitHub/HF API; required Fable 4-agent independent sweep + red-team;
     reconciled (converged, no substantive disagreement). No GPU, no meta edits, no spine edits.
RESULT: AUDIO-native = CERTAIN nothing revives the hour-scale sparse-event aggregation/localization headline
     (VoiceGiraffe uniquely required; still 404). But TWO not-certain axes the metas under-priced: (1) the LEDGER
     *method* is revivable TODAY on released VIDEO (EC-Bench; CoMET-Bench better but unreleased; LVOmniBench = the
     omni audio-first-class option); (2) PIXLEDGER has a released substrate (CiteVQA) that BEATS LongDocURL on
     oracle granularity + two more strong ones (DocScope finest-oracle, FinMMDocR visual-blocked). C1 = CERTAIN
     (OOLONG stays; LongBench-Pro has no gold-span oracle). QRHEAD-A side-probe = BLAB adds an hour-scale arm.
FROZEN-META: none touched (DS0 does not edit frozen metas). Proposals below are for human ratification only.
ARTIFACTS:
  - research/design_notes/dataset_sweep_2026-07-07.md — the full table + reconciled Fable findings + per-lane
    verdict + §5 proposed meta amendments.
  - research/agent_logs/DS0.md — this log.
CPU-TESTS: N/A (no code)     GPU-RUN-CMD: N/A
SPINE-DELTAS-PROPOSED:
  - F?: "No released dataset revives the native-audio hour-scale sparse-event aggregation/localization headline
        (two independent sweeps, all survivors source-verified; VoiceGiraffe uniquely required, repo still 404)."
  - F?: "The LEDGER verified-executable-ledger METHOD is revivable on RELEASED data in the VIDEO/omni modality:
        EC-Bench (2603.29943) supplies enumeration+counting+gold-spans+~50pt oracle gap with the panel applicable;
        CoMET-Bench (task-superior) is unreleased; LVOmniBench is the omni audio-first-class option."
  - F?: "For long documents, CiteVQA (2605.12882) is a released bbox+numeric-cross-page-aggregation substrate that
        beats LongDocURL on oracle granularity — PIXLEDGER's LongDocURL anchor is not the only/best clean option."
  - O?: "Does the program's identity require NATIVE AUDIO, or is the verified-executable-ledger METHOD the deliverable
        (in which case video/omni substrates un-block a LEDGER-shaped lane TODAY)? — human fork."
  - DEC?: (candidate) "Ratify a video/omni pivot rung on the fallback ladder (EC-Bench) and/or re-anchor
        PIXLEDGER's oracle to CiteVQA; keep BLAB as an added Q-G1x hour-scale existence arm."
META-AMENDMENT-PROPOSALS (human ratifies; DS0 did NOT edit any frozen meta):
  1. LEDGER/three-paths §5 fallback ladder — ADD a video/omni pivot rung citing EC-Bench (released), CoMET-Bench
     (watch-list, unreleased), LVOmniBench (released omni). Method-modality pivot, not an audio unblock.
  2. QRHEAD-A AUTHORIZED_cheap_side_probe_G1_existence + Q-G1x default substrate — ADD BLAB as an hour-scale gold-span
     localization arm alongside AudioMarathon; re-derive the contamination clause against BLAB's QA. Corrects the
     BLAB characterization in ledger/qrhead metas.
  3. PIXLEDGER benchmark + novelty_firewall — CiteVQA as a re-anchor/generalization candidate (bbox+numeric,
     >LongDocURL granularity); DocScope + FinMMDocR as runner-ups; log DocScope in the novelty firewall (scoop
     LOW-MODERATE); flag MMDocRAG/MMDocIR carry TRAINING sets. NOTE: none of this touches the binding P1 SCC-gate
     risk (P≈0.35) — a cleaner oracle does not fix the dual-channel death.
BLOCKERS: none for DS0. The pivot/re-anchor calls are HUMAN decisions (do NOT edit frozen metas).
HANDOFF → X-CONS / human: read dataset_sweep_2026-07-07.md §4 (verdict table) + §5 (amendments). The one-line
  answer: **NOT CERTAIN** — native audio is genuinely blocked, but a released VIDEO substrate (EC-Bench) revives
  the LEDGER method and a released DOC substrate (CiteVQA) beats PIXLEDGER's LongDocURL anchor. → Q-G1x may adopt
  BLAB as an hour-scale arm now (Q0-authorized, no new sign-off needed for the interpretability side-probe).
NOVELTY-WATCH: CoMET-Bench (2606.15320, video multi-event grounding + negative-query counting) is UNRELEASED but
  is the task-superior LEDGER-method substrate — watch for release. DocScope (2605.08888) is a 4th verification-
  gated long-doc entry (crowding, but not a scoop of the composed-panel framing).
───────────────────────────────────────────────

ONE-LINE ANSWER: **NOT CERTAIN.** For *native audio* we are certain (nothing released; VoiceGiraffe uniquely
required) — but two under-priced axes are open: the LEDGER *method* is revivable TODAY on released VIDEO
(EC-Bench), and PIXLEDGER has a released doc substrate (CiteVQA) that beats its LongDocURL anchor on oracle
granularity. Both are human pivot/ratification calls.
