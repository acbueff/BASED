# CP-0 redesign v2 — proposed fix for Sol's BLOCKER (for Fable adjudication, 2026-07-11)

*Fable proposed CP-0 (SFT plan-review R-7). Cross-family Sol BLOCKED it (label-only count scoring → the
timestamp-cluster union is a diversity/count-prior PUMP; `cp0_xfamily_sol_review_2026-07-10.md`). Human chose
"fix CP-0 + Fable adjudicates, then run it." This is the orchestrator's proposed v2 for Fable to adjudicate
(concede R-7's flaw?) + bless or revise. Build seams already exist in `cp0_gate.py` (`count_fn` in the pooled
scorer) + `apply_kill_rule` (a null frontier attaches as a second arm).*

## Grounding the two Sol fixes in the ACTUAL gold model (`ledger_v.py`, verified)
- `oracle_records` (L78–95): for count, builds N records (N = gold count) assigned to gold spans **round-robin**;
  **every instance in a span gets `t = span-start`** — there are **NO sub-span instance timestamps**.
- `event_precision_recall` (L183–201): matches on LABEL only (all count instances share `COUNT_INSTANCE_LABEL`)
  → recall = min(#extracted, N)/N. Confirmed label-only. Sol + Fable correct.
- `run_cell` shows the model **each gold span clip** and concatenates records across spans.

**Therefore:**
- **Sol fix #1 (gold-timestamp grounding) is LARGELY INFEASIBLE in the within-span protocol.** The gold has
  only SPAN-level timestamps (all instances in a span share the span start), and the protocol PRE-RESTRICTS the
  model to the shown gold span — so "does a predicted t fall in a gold span" is trivially yes. Grounding could
  only discriminate on multi-instance spans, and even there the gold lacks distinct sub-times to match against.
  Grounding cannot carry the load here. (It WOULD be feasible on CG-AV-Counting full-video Long-Acc, but that is
  bar (iii), not CP-0.)
- **Sol fix #2 (paired wrong-input null) is FEASIBLE and load-bearing.** It defeats the exact pump: a
  content-agnostic emitter (emit-1-per-window / spread-timestamps / count-prior) emits the SAME on a wrong clip,
  so its LIFT (correct − null) ≈ 0; a genuine perceiver emits the queried events only on the correct clip →
  positive lift. This is the program's wrong-query discipline (F36/O13), inverted to catch a content-agnostic
  emission pump.

## CP-0 v2 (proposed)
1. **Same sampling-oracle frontier** (sample-k, k=8, temp 0.8, top_p 0.95, num_return_sequences=k shared prefill;
   distinct-instance TAU-clustering kept only to bound the high-emission pump), BOTH Qwen arms.
2. **Add a paired WRONG-INPUT null arm.** For each (video V, span [a,b], event E): the null shows a
   duration-matched span from a DIFFERENT video (E-absent or density-matched), **same question E**, same
   sampling. Construct from the cached sections — all 505 sit on multi-question videos (93 videos × ~5–6 q), so
   cross-video spans need zero new downloads.
3. **Gate on the LIFT, not the absolute score.** At matched vote-threshold m, LIFT_recall(m) = correct_recall(m)
   − null_recall(m); likewise precision/q-level. 
   - **KILL_D1:** on BOTH arms, no m gives a LIFT reaching the pre-registered corner (proposed: Δrecall ≥ 0.15
     AND correct-input precision ≥ 0.85 at that m), AND the correct-input union recall@8 is plateaued vs @4
     (<0.03). → the base's apparent recall is prior/emission, not perception → KILL (scoped: "these frozen
     extraction configs," not the whole direction).
   - **GREENLIGHT_TRAIN:** some arm shows LIFT Δrecall ≥ 0.20 with correct-input (recall ≥ 0.65 AND precision
     ≥ 0.90) at an m selected on a HELD-OUT half of the 505 and confirmed on the other half (kills oracle-m
     optimism, Sol §3). → base CAN surface the queried events → proceed to the full SFT.
   - else **HUMAN_FABLE_LEAF**.
4. **Executable rule** ("there exists no m s.t. both thresholds"), **video-resampled bootstrap CIs** (resample
   source videos, not windows/decodes — Sol §5), **q-level in the rule**, kill scoped to the frozen configs.
5. **Peek budget:** CP-0 v2 still reads the 505 → counts against MF-4; the held-out-half split for m-selection
   (greenlight) also addresses Sol's "adaptive benchmark selection" concern.

## Open questions for Fable (adjudicate + bless/revise)
1. **Concede R-7's flaw?** Is Sol's BLOCKER correct that the label-only union is a pump, i.e. R-7 as written
   would false-greenlight a count-prior?
2. **Is my "gold-grounding infeasible here" reading right**, or is there a grounding I've missed (e.g. reusing
   the enum-subset spans, or a per-span cardinality check on multi-instance spans)?
3. **Null design:** is "different-video, duration-matched, query-fixed" a fair count-prior-matched null, or must
   it match event-density explicitly? Also run a WRONG-QUERY null (fix clip, shuffle E) as a second control
   (catches a content-describe pump) at 3× GPU — worth it, or is wrong-input alone sufficient for the known pump?
4. **Greenlight without a dev perception set:** is the held-out-half m-selection + video-bootstrap enough to
   avoid optimism, or do you want Bonferroni over the 8×2 (m × arm) grid / simultaneous bounds?
5. **Thresholds:** are Δrecall ≥ 0.15 (kill corner) / ≥ 0.20 (greenlight) defensible, or set them.
6. **Cost:** correct + wrong-input = ~2× (~8–12 GPU-h); +wrong-query = ~3×. Acceptable within the D1 ladder?
7. **Still worth running?** Given the pattern (2 blind-passable instruments, P(DEC1 win) ≈ 0.06–0.10), does the
   LIFT-gated CP-0 have enough decision value, or has your view shifted? (Human has chosen to run a corrected
   CP-0; flag if you judge it infeasible/theater despite the fix.)
