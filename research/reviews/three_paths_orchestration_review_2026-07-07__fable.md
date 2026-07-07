# Fable review — three-paths ORCHESTRATION plan (2026-07-07)

**Verdict: SHIP-WITH-CHANGES.** Lane portfolio, frozen-meta/verdict-tree discipline, and single-writer spine
are sound. Three BLOCKERs must be fixed before dispatching agent one; MAJORs/MINORs folded or logged below.
Fable agent id `a0e03ba5a1d8b834d`. Files checked against source (spine tails, git, script existence).

## BLOCKERs (all folded — see "Resolution")
1. **DAG inverts §5's kill-cheapest-first ladder** — Wave B builds the entire audio stack (incl. the
   LEDGER-only re-listen primitive + coverage guarantee + both verdict trees) before any eater fires. With
   P(P1 fires)≈0.4, ~40% chance the most expensive infra is built for a dead lane. PIXLEDGER worse: eater is
   the LAST probe. → Split Wave B along the KILL ORDER; run P0+eater on minimal infra before the heavy build.
2. **Precision-only gating is the SCC trap re-entering** — LEDGER P2 "precision≥0.9 at *usable* yield"
   (unfrozen) and PIXLEDGER P1 "≥0.9 at ≥70% yield" have NO record-recall bar. For counting, a missed record
   shifts the count exactly as a phantom does; 30% missing → counts systematically low → P3 fails after the
   build. 0.9 precision compounds (~0.66 at 4 records, ~0.35 at 10) = SCC execution-amplification. → Add a
   frozen gold-event coverage/recall bar AND a question-level all-records-correct metric; replace "usable
   yield" with a number.
3. **LEDGER P1 eater bar is gameable toward the known contamination** — "recovers <~50% of the P0 oracle gap":
   "~" unfrozen; gap zero-point undefined; fraction-of-gap form means the Qwen-caption bias that INFLATES the
   oracle inflates the denominator → the acknowledged contamination makes P1 *easier to pass* (the exact
   sneak-a-win scenario), and it can wrongly kill a lane with 14 absolute pts of headroom. → Restate as
   absolute residual: "KILL iff P0_oracle − max(ALL panel arms incl. eater) < 10 pts." Freeze the eater config.

## MAJORs
4. S1 hard-couples both audio lanes' survival ("if either NO/BLOCKED, STOP") → degrade to single-lane build.
5. QRHEAD-A G1/G2 under-frozen: G1 "well above mean" (no number); G2 recall@k with k/window unspecified and
   NOT budget-matched across CLAP/caption-dense/BM25 (post-hoc k = free pass) → freeze numbers + match
   retrieved-audio-seconds.
6. LEDGER panel OMITS the native CLAP windowed-retrieval arm → "wins where retrieval inapplicable" is a §0
   failure mode; RUN the retrieval arm, don't assume it can't count. → add to LEDGER panel_to_beat.
7. P0 bars reference a panel that runs only at P3; panel protocols unfrozen (caption-source symmetry at P3;
   LALM-full hour-scale truncation scheme — an hour ≈90K audio tokens exceeds open windows → undefined
   truncation = strawman full arm) → freeze P0 comparator as published cascade numbers; freeze truncation.
8. L-RUN hides a human-labeling step (P2, ~200 records) + a multi-day P3 in one session → L0 rules whether
   gold spans make P2 automatic; mandate a PARTIAL handoff at P2→P3 (natural 2nd GPU sign-off).
9. Freeze is convention-only → freeze = git commit + `chmod 444` + sha256-pin the bars inside the verdict
   trees (the HASTE `--freeze` pattern); each agent commits at STOP; status also in the footer (board
   reconstructible after clobber).
10. Q0 novelty firewall has no scoop tripwire; increment is thin, window shortest → freeze "SCOOPED iff any
    paper evaluates attention-based retrieval SCORING in an audio LM as a retriever at any scale"; check
    2605.27243 follow-ups + the Qwen-audio group; make Interspeech/ICASSP the PRIMARY venue for this lane.

## MINORs
11. Counter "F1/O2/DEC3" will go stale (DEC3 ≈ consumed by the sign-off adopting this program) → tails are
    authoritative, counter advisory. 12. `mechanism_vs_system_rule` incoherent ("re-listen can't win G2") →
    "caption-dense recall within 10 pts of QR-head recall kills the mechanism claim." 13. Record the 3-lanes-
    over-C1 selection as a DEC at kickoff. 14. HASTE-v3 holds the machine-global GPU lock on the same rig →
    add arbitration rule. 15. Add a near-free QRHEAD-A G0 lane-premise eater (caption-cascade vs end-to-end on
    single-hop; if cascade≈full, "cascades are structurally lossy" is false → lane dies before G1 spends GPU).

## Honest numbers
**P(program clears §0 with ≥1 lane) ≈ 0.35** (union cut by shared VoiceGiraffe data-release risk + shared
caption/perception-quality risk across both audio lanes + a common strong-eater mode). **Run LEDGER first.**

---

## Resolution (folded 2026-07-07)
BLOCKERs 1–3, MAJORs 4/6/10, MINORs 11/12/14 folded directly into ORCHESTRATION.md + the frozen metas (see
diffs). MAJORs 5/7/8/9 + MINOR 15 converted into **binding pre-registration tasks** the Wave-A de-risk agents
(L0/Q0/P0d) must discharge before setting any meta to FROZEN — added to their prompts and to each meta's
`derisk_MUST_freeze` list. MINOR 13 (lane-selection DEC) recorded as a staged DEC candidate for X-CONS.
