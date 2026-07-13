## Blockers (highest severity first)

1. **`oracle_win` is currently invalid as a ceiling metric (multiple-tries leakage).**  
   Best-of-\(K\) over 4-way MC massively inflates accuracy even with no evidence:
   \[
   P(\text{any correct}) = 1-(1-s)^K
   \]
   Under null guessing \(s=0.25\):  
   - \(K=5 \rightarrow 0.763\)  
   - \(K=10 \rightarrow 0.944\)  
   - \(K=20 \rightarrow 0.997\)  
   - \(K=90 \rightarrow 1-0.75^{90}\approx 0.999999999994\)

   If your per-window behavior is closer to blind prior \(s=0.308\), inflation is worse (\(K=10 \rightarrow 0.975\)).  
   This means long videos automatically look “solved” by oracle, independent of true localization skill.

   **Required fix:**  
   - Replace best-of-\(K\) correctness with **single-window selection** independent of ground truth (e.g., pick one window by confidence/ranker, then score that one answer).  
   - Add **permutation null correction** (shuffle option labels within item, rerun, estimate inflated oracle baseline).  
   - Report **chance-adjusted oracle gain**: observed minus null (or normalized excess).  
   - Normalize \(K\) across items (fixed window budget), otherwise duration confounds results.

2. **Decision bars `H=0.07` and `S=0.70` are not statistically defensible at N=120 / 40 per stratum.**  
   A 7-point delta at N=120 is ~8 questions; at N=40 it is ~3 questions. That is noise-scale.  
   Approx binomial SE near \(p=0.4\):  
   - N=120: \(\text{SE}\approx 0.045\) (single proportion), diff SE often ~0.06+  
   - N=40: \(\text{SE}\approx 0.077\), diff SE ~0.10+  
   Your tree is fail-closed but uses point estimates, so branch decisions will be unstable.

   **Required fix:**  
   - Gate on **paired uncertainty**, not raw deltas (paired bootstrap CI or McNemar/sign test).  
   - For each gate, require one-sided lower bound (e.g., \(LB_{95}(\Delta)>0\), and maybe \(>0.05\)).  
   - `S` is a ratio with noisy denominator \((oracle-uniform)\); add denominator floor (e.g., if <0.12, classify as inconclusive).

3. **Arms are not a faithful stand-in for your claimed competition panel/incumbent.**  
   `uniform` is a weak baseline, not a strong proxy for flat memory selection or a practical AV retriever.  
   Omitting video-SALMONN S in the kill probe weakens the “can we beat incumbent” decision relevance.

   **Required fix:**  
   - Add a **flat non-relational AV retrieval control** (audio+visual relevance without temporal joins).  
   - Add at least a **small incumbent check** (e.g., SALMONN S on 40–60 stratified items) before GREENLIGHT.

4. **Critical confounds are unblocked by `blind_reader` alone.**  
   - **Option-position bias** already visible (0.308 floor > 0.25 chance).  
   - **OCR/subtitle leakage** can let windowed reader “cheat” via on-screen text.  
   - **ASR quality variance** can artificially depress `text_ret`, faking “non-lexical gap.”  
   - **win/stride sensitivity** can flip conclusions; no robustness check specified.  
   - **40/40/40 oversampling** distorts pooled metrics unless reweighted to natural distribution.

   **Required fix:**  
   - Randomize option order per item (multiple permutations, average).  
   - OCR-masked / subtitle-suppressed ablation.  
   - ASR quality audit + sensitivity (or stronger ASR pass on sample).  
   - Sweep `win_s`/stride and require decision consistency.  
   - Report both macro-stratum and distribution-weighted aggregate.

## A–E direct answers

- **A (oracle validity):** As defined, **invalid/misleading** due multiplicity. Must be chance-adjusted and single-selection constrained.
- **B (H/S bars):** **Arbitrary at this N** unless tied to paired CIs/tests; 7 points is near noise scale here.
- **C (faithful stand-in):** **Partially no**; `uniform` is too weak, and no incumbent arm undercuts kill credibility.
- **D (missing controls):** Several high-risk confounds remain (option bias, OCR leakage, ASR quality, \(K\)-duration confound, oversample weighting).
- **E (GREENLIGHT implication):** Necessary at best, **not sufficient**. You need a flat AV control to justify temporal-join novelty and a minimal incumbent sanity check.

## Open assumptions

- I assumed no hidden per-window calibration/ranking model already exists; if it does, use it to define single-window oracle now.
- I assumed variable \(K\) by video length; if \(K\) is capped globally, inflation is reduced but still present.

## Verdict

**BLOCK**

### Blockers to clear before freezing/running
1. Redefine oracle to remove best-of-\(K\) chance inflation (single-window + permutation-null adjustment).  
2. Replace fixed bars with CI/test-based gates; stabilize ratio gate with denominator floor.  
3. Add flat AV (non-relational) control and a small incumbent check.  
4. Add confound controls: option permutation, OCR-mask ablation, ASR-quality sensitivity, win/stride robustness, weighted reporting.
