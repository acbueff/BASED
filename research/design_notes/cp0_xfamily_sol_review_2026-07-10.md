# Cross-family review — CP-0 kill-gate design (GPT-5.6-Sol-xhigh, 2026-07-10)

*The all-Claude-loop guard on the CP-0 pre-registration (`countledger_cp0_gate_meta.json`). Reviewer:
`gpt-5.6-sol-xhigh` via cursor-agent (the newly-adopted concept slot; verified non-Claude route). Verdict:
**BLOCKER** — CP-0 as specified is not a sound perception-ceiling test. This is the SECOND blind-passable D1
instrument found (Fable caught bar (i); Sol caught CP-0), which is itself a strategic signal.*

## The BLOCKER (verified against the metric definition + Fable's measurement)
Count scoring (`ledger_v.event_precision_recall`) is **label-only multiset** — predicted instances are never
matched to gold timestamps. So the timestamp-cluster union is a **timestamp-diversity pump**, not a perception
test: a decoder emitting records at 0, 2.1, 4.2 … s produces ~29 "distinct" clusters in a 60 s window without
seeing any event; under label-only scoring, if predicted P ≤ gold G then precision = 1.0 and recall = P/G. A
model that merely **estimates event frequency and spreads timestamps** hits the greenlight (recall 0.65 /
precision 0.90) with zero visual grounding. The known zero-perception blind policy already scores **0.613 /
0.990** (Fable, measured) — adjacent to the greenlight. My cluster-dedup only caps the high-emission pump; it
does NOT require grounding, so the count-prior pump passes straight through. **Confirmed** from the metric
definition; do not run CP-0 as drafted.

## Required redesign (Sol; all program-standard)
1. **Ground on gold timestamps.** EC-Bench count gold HAS spans `[H:MM:SS,H:MM:SS]` → use one-to-one
   predicted↔gold temporal matching (a detection counts only if it lands in/near a gold span), not label-only.
   This defeats the timestamp-spreading pump and makes CP-0 a real localization-grounded perception read.
2. **Paired wrong-input null (the missing wrong-query control).** Run the identical protocol on **mismatched**
   video/audio inputs, matched for event label, duration, and count prior. **Gate on the correct-input LIFT
   over the null**, not the absolute label-only score. If the null reaches green, or correct-input shows no
   meaningful paired lift, CP-0 is measuring priors/emission, not perception. (This is the program's own F36/O13
   wrong-query discipline — which both Fable's R-7 and my spec omitted.)
3. **Oracle-over-m:** legitimate as a descriptive upper bound for a KILL (oracle failure → kill is robust); NOT
   legitimate as unbiased GREENLIGHT evidence (searching 8 m × 2 arms inflates optimism, and under label-only
   it searches for the best count-match). Select m on a calibration split, evaluate on a locked split, or use
   simultaneous confidence bounds.
4. **Executable kill rule:** "below recall 0.60 AND precision 0.85" is ambiguous → define as "there exists no
   m satisfying both thresholds."
5. **Other:** CIs must resample **source videos** (not windows/decodes); q-level is in bar (i) but missing from
   the CP-0 rule — include it; scope any kill to "these frozen extraction configs," NOT "the whole direction"
   (two frozen arms don't license a direction-level kill); TAU has no universal value — if not using
   gold-timestamp matching, report sensitivity at TAU ∈ {0.5,1,2,4} and send TAU-dependent verdicts to review;
   single-linkage greedy clustering can chain 0/1.9/3.8 s into one 3.8 s cluster.

## Sol's decision-relevance caution (§4)
At a 0.06–0.10 prior, CP-0 needs a demonstrated likelihood ratio to matter; its sensitivity/specificity for
eventual SFT success are unknown and the broad human-review band risks "procedural theater." The paired
wrong-input null is what converts it from theater into a real test. Also flagged: running CP-0 on the locked
505 = adaptive benchmark selection → prefer dev, preserve a locked final test (sharpens Fable's MF-4 peek
budget).

## False-kill / false-greenlight risks Sol named (for Fable's adjudication)
- **False-kill:** SFT is NOT support-preserving (it can teach segmentation/attention/formatting/new I-O
  associations); top-p truncates the tail CP-0 samples from; 8 samples is weak evidence of absence (~31% 1-sided
  upper bound on an unseen event's prob); correct exhaustive transcripts can have tiny sequence probability that
  SFT concentrates. → a frozen-sampler failure does NOT prove untrainable.
- **False-greenlight:** timestamp-spreading + count priors pass without grounding; union of 8 mutually-
  incompatible transcripts ≠ one trained decode producing an exhaustive transcript; vote-support measures model
  reproducibility (systematic hallucinations get 8/8), not correctness.

## Orchestrator adjudication (pending Fable)
Sol's BLOCKER is correct and the fixes are cheap + align with the program's own methodology. A **gold-timestamp-
grounded + wrong-input-controlled** CP-0 IS a sound, near-free, citable perception test (kill or greenlight).
The Sol-vs-Fable-R-7 conflict + the redesign go to Fable to adjudicate and bless. Meta-signal for the human:
D1's label-only count metric makes EVERY instrument emission-gameable — found twice now, at P(win)~0.08.
