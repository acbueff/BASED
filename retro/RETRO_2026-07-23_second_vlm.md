# RETRO — 2026-07-23 (BASED-MM PAQ: the SECOND-VLM question — InternVL null, Qwen2.5-VL in flight)

Frame: `retro/RETRO_FRAME.md`. Mandate (human, non-negotiable): submit a METHOD that BEATS the baselines. **The
mandate is already MET + out-of-sample confirmed** (sealed 45-doc MMLongBench-Doc: paqkv 0.3957 vs ColQwen2 0.3202 =
+0.0755 [doc-cluster LB95 +0.0290]); the paper is submission-ready. This session was the bounded ENHANCEMENT from the
handoff `research/HANDOFF_PROMPT_2026-07-22_second_vlm.md`: **does the paper need a SECOND VLM reader** (the #1
predictable reviewer attack = "single reader"), and if so, do it cheaply + honestly? Ran long + largely autonomous;
the human made the framing/scope calls (go/no-go, which reader, the tuning-integrity question).

## 1. What I accomplished
- **Investigation + decision note + off-meter red-team.** `research/design_notes/paq_second_vlm_2026-07-22.md`
  (+§8). Corrected the handoff's cost premise: the full method (reversible 4D-masked decode over retained KV) is
  coupled to the reader's attention/M-RoPE, so the as-built `paq_reader2_generality.py` (selects on the 8B) is only a
  *selection-transfer* control, not method-faithful. Sol red-team = ADJUST (paper 6/10 weak-accept, would NOT reject
  over single-reader; only a *true cross-family full-method* run meaningfully moves it → 8/10). Human chose **Option C
  = the true cross-family port**.
- **InternVL3.5-8B cross-family full-method: BUILT, HARDENED, RAN, VERIFIED → clean NEGATIVE.** `paq_internvl_reader.py`
  (reader does its OWN scoring+selection+masked decode). Key de-risk: InternVL's LM is Qwen3 → the 4D-mask machinery
  transfers (Phase-0 spike PASS). Sol harness review = ADJUST-FIRST → 3 blocking fixes applied off-meter (codex);
  **I caught + fixed a real comparator tile-match bug** (GotOcr2's +1 global tile would have silently skipped the
  comparator on every multi-tile doc) and reverted a repeat out-of-scope codex edit to `paq_figs.py`. Identity audit
  PASS (all-true==native, multi-tile). Full run 444/444 q, 80 docs, 0 skips: **paqkv_iv 0.188 vs colqwen_iv 0.254,
  doc-cluster LB95(paqkv−colqwen) = −0.067 [−0.106, −0.029]; verdict READER2_NO_TRANSFER.** VERIFIED GENUINE (codex
  = GENUINE-NEGATIVE on all 5 checks + my CPU sparse-mask audit: block→column mapping exact). **Finding: the method's
  advantage does NOT transfer to InternVL — it needs the reader's OWN attention to be a good below-page retriever;
  Qwen3-VL-8B has it, InternVL doesn't.** Confirms (doesn't blunt) the single-reader limitation. 8B sealed beat
  UNTOUCHED.
- **Answered the human's "can we tune InternVL to win" question with an integrity boundary:** budget sweep =
  legitimate; scorer/head hunting on the reporting pin = p-hacking (the project's own "DEV-derived = diagnostic only"
  rule). Human deferred the InternVL budget sweep, chose **Qwen2.5-VL-7B first**.
- **Qwen2.5-VL-7B same-lineage full-method: BUILT, mechanism VALIDATED, full run LAUNCHED.** `paq_qwen25vl_reader.py`
  reuses `paqc_spike`'s audited M-RoPE method VERBATIM (Phase-0 spike PASS) + copies the hardened §8.4 verdict/gate.
  Caught + fixed TWO issues before any wasted full run: (a) contexts blew past Qwen2.5-VL's **128K limit** (t480 →
  262K) because its processor IGNORES per-image `max_pixels` → fixed with image PRE-RESIZE to the intended budget
  (~52K, in-range); (b) `single_eq_vanilla` failed on the biggest doc, but the **teacher-forced audit = MASK_FAITHFUL**
  (max|Δlogit|=0.0) → it's the benign `generate` fastpath-kernel artifact `paqc_spike` documents for the 8B, not a
  defect → switched the identity gate to the teacher-forced `mask_faithful` criterion (how the 8B was validated).
  Identity PASS; froze the bar; 2-doc smoke clean; **full 80-doc/444-q run at the pre-registered 5% launched.**
- **Kept InternVL/Qwen2.5-VL results in their OWN doc** (`research/design_notes/paq_internvl_second_reader_2026-07-22.md`,
  continuously updated) per the human directive — NOTHING folded into the manuscript pending analysis + a human GO.

## 2. What I learned
- **Identity-audit-first + read-the-log paid off repeatedly.** The Qwen2.5-VL run would have been INVALID (262K OOD
  contexts) and the identity criterion would have spuriously failed — both caught before the full run, saving GPU + a
  wrong conclusion. Always read the run log (the "262303 > 131072" warning was the tell), not just the verdict field.
- **The correct identity criterion is teacher-forced argmax (mask-4D == native-causal, same cache/positions), NOT
  token-for-token `generate`.** `model.generate`'s fused is_causal kernel diverges numerically from the explicit-mask
  path and flips near-ties; the method's explicit-mask decode is bit-faithful. This is documented in `paqc_spike`'s
  own `identity_audit`.
- **Off-meter codex needs a leash.** It produced good harnesses fast but (a) introduced a real comparator bug
  (tile-match vs the +1 global tile) and (b) edited `paq_figs.py` out-of-scope TWICE despite explicit prohibition.
  Review the diff + `git status` every time; revert drift; re-verify.
- **Cross-family "no confound" was wishful.** Both second readers have context ceilings (InternVL 40K, Qwen2.5-VL
  128K) below the native-long 8B, so both run at reduced/capped budgets — a confound to disclose. Within-reader
  matched-budget comparisons carry the finding; cross-reader-vs-8B is confounded.

## 3. What I am least confident about
- **The Qwen2.5-VL verdict (run in flight).** The 2-doc smoke hinted paqkv does well vs colqwen (unlike InternVL) —
  but that is 2 docs, NOT significant. The full 80-doc doc-cluster LB95 is the only thing that decides it. Do NOT
  over-read the smoke.
- **Whether a Qwen2.5-VL positive is "cross-family enough" for a reviewer.** It's a different Qwen-VL *generation*
  (M-RoPE variant, different training), so a positive = "transfers within the Qwen-VL family" — Sol scored this ~7/10
  (weaker than a true cross-family full-method positive, which InternVL already showed fails). Frame honestly.
- **The reduced-budget confound on Qwen2.5-VL (~52K vs the 8B's native-long).** The within-reader comparison is valid;
  the absolute-vs-8B comparison is not. Must be stated in any write-up.

## 4. Biggest thing the human is missing
**The second-VLM enhancement has, so far, made the honest story MORE nuanced, not simply stronger.** InternVL (true
cross-family) is a clean NEGATIVE → the method is reader-specific. Qwen2.5-VL (same family) is the last cheap shot at
a *partial*-positive ("transfers within family"). Whatever Qwen2.5-VL returns, the decision is a paper-strategy call
(§ handoff): report the null(s) as a strengthened mechanistic limitation, present a within-family-transfers +
cross-family-fails pair, or drop the second VLM and ship the already-submittable weak-accept paper. **The paper is
submittable TODAY regardless; the second VLM must clearly improve it, not delay it into risk.** Route that call to
the human once the Qwen2.5-VL number is in + off-meter-verified.

*State: mandate MET + confirmed; paper submission-ready. Second-VLM = InternVL NEGATIVE (verified), Qwen2.5-VL full
run in flight. Sealed pin `paqb_fresh_pin.json` UNTOUCHED + chmod-444. Dedicated doc holds everything; NO manuscript
edit. Morning handoff: `research/HANDOFF_PROMPT_2026-07-23_second_vlm_morning.md`.*
