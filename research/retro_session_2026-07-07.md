# Session retro — 2026-07-07 (BASED methods-paper push)

Honest retrospective, written at the session's end. Not spine-ingested. The forward-looking sections
(§3–§4) are the ones worth your time; §1–§2 are for the record.

---

## 1. What this session accomplished

- **Ran the deep-research harness** on the "beat-the-composed-panel" brief → 4 source-verified candidates
  (C1 TTT / C2 audio-ledger / C3 SummHay / C4 video-ledger); wrote `deep_research_result_…md`. (The
  workflow hit the org spend limit mid-verify; I did the synthesis in-session.)
- **Built the multi-agent apparatus**: `three_paths_program` design note, `ORCHESTRATION.md` (DAG + per-step
  agent prompts + spine/comms strategy), `agent_logs/` protocol, four `*_frozen_meta.json` contracts, the
  freeze discipline (git commit + chmod 444 + sha256-pin in the verdict tree).
- **Fable-reviewed the plan** → SHIP-WITH-CHANGES; folded 3 BLOCKERs (kill-cheapest-first DAG, coverage/recall
  bars, absolute-residual eater) + MAJORs.
- **Shepherded Wave-A + first probes** across ~9 dispatched agents: L0 (LEDGER-audio → BLOCKED, VoiceGiraffe
  data 404), Q0 (QRHEAD-A → BLOCKED_data), P0d (PIXLEDGER → FROZEN, re-anchored to LongDocURL), T0 (C1 →
  FROZEN, deflated 0.30→0.12), P1a (PIXLEDGER built, 23 CPU tests green), DS0 (dataset sweep + Fable leg),
  LV0 (LEDGER-V → FROZEN, 0.16).
- **Two reallocations**: un-parked C1 when audio blocked; opened **LEDGER-V** (verified-ledger method pivoted
  audio→video on the released EC-Bench) as the new lead after DS0 surfaced it.
- **Verified every load-bearing benchmark from source** (VoiceGiraffe, EC-Bench, CiteVQA, LongSpeech,
  LongAudio-XL, AudioMarathon) — caught VoiceGiraffe (real paper, unreleased data) and LongAudio-XL (a
  training set, not a benchmark) before either drove a decision.
- **Fixed the P-P01 pin mismatch** I caused by amending a pinned frozen meta (verified bars byte-identical,
  repinned, self-test green).

## 2. What I learned this session

- **"Real paper ≠ released data" is the recurring trap.** VoiceGiraffe blocked the entire audio lead on
  logistics, not science. Source-verifying the *release* (not the paper) is now the first move every time.
- **The freeze-guard works — including against me.** The sha256 pin caught my own ratified-amendment edit and
  failed closed. But the corollary: *amending a pinned meta breaks the pin.* Ratified amendments must go in a
  side-file or trigger a same-step repin.
- **The deep-research P-estimates are systematically optimistic.** Every candidate deflated on contact with a
  de-risk agent + source-verification: C1 0.30→0.12, LEDGER-V 0.22→0.16, PIXLEDGER 0.13→0.12. The harness
  numbers are un-de-risked priors, not calibrated probabilities.
- **The orchestration primitives held up**: append-only logs as the async bus, single-writer spine, frozen
  metas as read-only contracts, agents committing at STOP. Parallel agents didn't collide.

## 3. What I am least confident about (ranked)

1. **Whether any live lane actually clears the §0 bar.** All three are ≤0.16 *by their own de-risk agents*.
   Union is ~0.25–0.30 — and lower than that looks, because **LEDGER-V and PIXLEDGER share their binding
   risk** (7–8B extraction fidelity: the SCC wall, now in video and in documents). They are not independent
   bets; the "diversified probe-week" framing oversells it. The modal outcome of everything currently queued
   is a **negative**.
2. **Whether the bars themselves are right.** They were proposed by de-risk agents, reviewed by Fable, and
   consolidated by me — **all Claude**. The paper-verification is externally anchored; the *judgments*
   (P≈0.16, "counting is a cleaner target," "novelty survives") are not. This is a self-consistent loop that
   could be confidently wrong. Your own memory flags that cross-family review (gpt-5.3-codex, glm) exists and
   matters — none was used this session.
3. **LEDGER-V's two-legged extraction.** LV0 found the count ≠ gold-clip-count in ~48% of items, so the
   method needs *both* localization recall *and* within-span instance recognition from a 7–8B VLM. 0.16 may
   still be generous; this is the same class of wall that killed SCC-on-Loong, and it has never been measured
   on video.
4. **The exact §0 panel for the non-text lanes.** "Beat BM25+dense+reranker+IRCoT+full" is crisp for text;
   for video/docs the honest panel is a translation (frame-sampling / caption-RAG / ColQwen / VLM), and
   whether a reviewer accepts that translation as "the composed panel" is unproven.

## 4. The biggest things you may not be seeing

**(a) The apparatus has quietly become the work — and not one GPU experiment has run yet.** After a full,
intense session, the empirical needle has not moved: P-P01 refused, and everything else was de-risk, build,
sweep, and scaffolding. The freeze/pin/log discipline is genuinely good (it's why a win would be *believed*),
but there is a real failure mode where building the machine substitutes for running it. Watch for
"one more de-risk / one more lane" as motion.

**(b) The probe-week is expanding, not converging.** It started as PIXLEDGER ∥ C1 (2 lanes). It's now
LEDGER-V ∥ PIXLEDGER ∥ C1 + DS0 + Q-G1x + side-probes, and each result spawns new steps. Every individual
probe is cheap and defensible, which is *exactly* the condition under which a sequence of them silently
becomes unbounded. At P≈0.12–0.16 per lane with correlated risk, "the next cheap probe" almost always looks
worth it while the cumulative EV erodes.

**(c) The boundary/audit paper — the thing you took *off the table as the goal* — is the modal outcome, and
it is depreciating while you probe.** The base rate is stark: across HASTE + BASED, ~6–7 method families
(selection, compression/gist, reader-training, executable-aggregation/SCC, TTT, attention-head selection)
have each died at a named wall, and two independent deep searches converged on NO_WIN. The most likely end
state of this probe-week is "The Panel Is the Ceiling, now across text + audio + video + documents" — a
*stronger, cross-modal* version of the paper you already had. **And DS0's own finding is that these spaces
are saturating fast** (DocLens/TALENT/DocVAL all landed Oct–Nov 2025; the audio retrieval-head window is
"2–4 months"). So the fallback is not a free option that waits for you — it loses value every month. If the
week is likely to end there anyway, the cross-modal audit is strongest *written now*, in parallel, not after
three more ≤0.16 probes resolve.

**(d) The EC-Bench pivot may have preserved the mechanism at the cost of the "why-use-this."** LEDGER-audio
had a strong practitioner story (hour-scale meetings/clinical audio, privacy-locked, on-prem — a real reason
to want a working-scale method). LEDGER-V is video counting/enumeration, where the privacy argument is gone
and frontier VLMs are the natural tool. A 0.16 *win* on EC-Bench could still fail the "why would anyone use
this?" test that sank HASTE in the first place — you'd have cleared the accuracy bar and re-earned the
original rejection. The pivot optimized P(win) and may have quietly lowered P(anyone-cares | win). That
second probability isn't in any frozen meta.

## 5. What I'd hold in mind going forward (not a recommendation to stop)

The search is defensible: LEDGER-V has a genuinely large released oracle gap and a cleaner target than what
killed SCC, and the discipline means a win would stick. But hold two things at once: **run the cheap kills**
(LV1a → LV-P01, P-P01 once unblocked, T1a's free EASE read) **and, in parallel, start drafting the cross-modal
"Panel Is the Ceiling" audit as the base case**, not the fallback — because the evidence, the base rate, and
the saturating literature all point at it, and it is the one deliverable this session has been making stronger
with every negative. Set an explicit stop rule now (e.g. "if LV-P01 and P-P01 both die, the probe-week ends
and the audit ships") so "one more lane" needs a decision, not a default.
