# PIXLEDGER de-risk & pre-registration (P0d, 2026-07-07)

**Lane:** PIXLEDGER — the CONTINGENCY lane (lowest P) of the three-paths program. **Verdict: PAPER-FEASIBLE
= YES (GO-WITH-CHANGES), P(clears §0) ≈ 0.10** (range 0.06–0.13; P0d ~0.12, Fable ~0.10 — do not record
above 0.12). Frozen contract: `research/pixledger_frozen_meta.json` (status FROZEN, chmod 444, sha256 pinned
in the P0d log footer). This note = the rationale + the discharge record + the red-team.

**The claim (one line):** *inference-time, verification-**gated** dual-channel extraction (OCR literals × VLM
bindings must **agree** to accept a typed record) + a read-once **coverage guarantee** + deterministic Python
**cross-page aggregation** + machine-verified **pixel-span citations** as a first-class output, on long
(50–120pp) visual documents at 7B.* Spearhead task: cross-page numeric aggregation/comparison over
text-rendered tables. Charts pre-registered **out of scope**.

---

## 1. Data audit (verified against source, 2026-07-07)

| Dataset | Released? | Region/bbox gold? | Cross-/multi-page? | Numeric-table fit | Role after audit |
|---|---|---|---|---|---|
| **MMLongBench-Doc** (arXiv:2407.01523, NeurIPS'24 D&B; HF `yubo2333/MMLongBench-Doc`) | YES | **NO** — evidence = **page-index + source-type** (text/image/chart/table/layout) only | YES — **353 cross-page Qs (33.7%)** | table is a source-type; cross-page×table-numeric subset **unmeasured** | **Headline generalization set**; oracle needs a **manual gold-value labeling step** |
| **LongDocURL** (arXiv:2412.18424, ACL'25; github `dengc2023/LongDocURL`) | YES | **YES** — region-level **"text-type-bbox triples"** (paragraph/table/chart/footnote/title) | YES — split by Single/Multi-Page × Cross-Element | **Numerical-Reasoning = 387 Qs**; Locating = 695 (29.9%) | **Re-anchored PRIMARY oracle benchmark** (ships the region records the oracle needs, free) |
| **UniDoc-Bench** (arXiv:2510.03663; HF `Salesforce/UniDoc-Bench`) | YES | evidence linked across text/tables/figures | multi-page (70k pp, 8 domains) | 1,600 multimodal QA | secondary generalization (multimodal-RAG) |
| **DocFinQA** (arXiv:2401.06915, ACL'24; HF) | YES | no bbox; **gold FinQA facts + arithmetic programs** | multi-page (123k-word docs) | 7,437 numeric+tabular Qs | secondary — **native gold-facts→Python oracle** for the executable-numeric leg |

**Two quantitative claims verified — but the source matters.** ColBERT/ColPali **55.3% Recall@10** and
**Gemini-2.5-Pro 68% evidence-page recall** on MMLongBench-Doc are both **CONFIRMED**, but they trace to
**DocLens (arXiv:2511.11552, Nov 2025)** — a *competitor* framework — not the benchmark authors. The
recall-wall premise (the headroom source for the whole lane) is well-supported; just cite it to DocLens, not
to MMLongBench-Doc.

**The load-bearing audit finding (drives the re-anchor).** The P0 oracle is *gold-region records → Python*.
MMLongBench-Doc's cross-page bucket **exists** but ships evidence at **page + source-type granularity only —
no within-page bbox**, so its oracle would require a manual gold-value labeling step (a real build cost + a
labeler-bias source). **LongDocURL ships exactly the region records the oracle needs** (bbox triples over a
Numerical-Reasoning split). So the frozen meta **re-anchors the PRIMARY oracle benchmark to LongDocURL** and
retains MMLongBench-Doc cross-page as the **headline generalization set**. This is the top item flagged for the
human's Wave-A ratification (§5 checkpoint a); if the human prefers MMLongBench-Doc primary, it is a one-line
DEC + adopt the manual-label oracle — **bars unchanged**.

---

## 2. Novelty firewall (dates verified)

**Exclusive claim:** inference-time, verification-**gated** dual-channel extraction + coverage guarantee +
executable cross-page aggregation + verified-span citations, on **long** documents, faced against a **composed
working-scale panel**.

- **DocLens (2511.11552, Nov 2025) — now the CLOSEST.** Inference-time + long-doc + OCR-augmented page
  retrieval + layout-crop + sampling-**adjudication**. It **shares** inference-time + long-doc with us.
  **Differs:** its adjudication is *answer-level sampling consensus*, **not** a two-**independent**-channel
  *record-level verifier*; no executable aggregation; no coverage guarantee; no verified-span citation output.
  **Consequence: "inference-time + long-doc" is no longer a novelty leg** — the surviving novel core is the
  verification-**gate** + execution + coverage + citations.
- **TALENT (2510.07098, Oct 2025) — 2nd closest (dual-VIEW).** A lightweight VLM emits OCR spans **and** a
  natural-language narration, **both fed jointly to an LLM** for reasoning. It **shares** "two channels from a
  small VLM." **Differs:** TALENT **fuses** the two views as *joint input to a reasoner*; it does **not** use
  them as **independent verifiers that gate record acceptance**; single-table VQA, not long multi-page; no
  execution; no coverage. The firewall sentence: **our dual-channel is a *verifier* (accept/reject a typed
  record), not a *dual-view input to a reasoner*.**
- **DocVAL (2511.22521, Nov 2025) — the dangerous "validation-in-DocVQA exists" citation.** **Clean
  firewall:** DocVAL is **training-time** CoT distillation with a rule-based validator (VAL) enforcing
  answer-correctness + geometric consistency, on **single-page** DocVQA, student Gemma-3-12B. It differs on
  **every** load-bearing axis — training-time (not inference), single-page (not long-doc), validator is a
  *training supervisor* (not an inference-time record gate), no cross-page execution.
- **M3DocRAG (2411.04952):** a **panel member** (ColQwen-page-retrieval + VLM reader), not a mechanism
  competitor. **MDocAgent (2503.13964):** 5-agent RAG, no machine verification, no execution — reported/excluded.

**Honest crowding finding (this lowers P).** The space is re-running text's saturation arc ~18 months behind,
**fast**: DocLens (Nov'25), TALENT (Oct'25), DocVAL (Nov'25) all landed in the **~2 months before this
de-risk**, and the June-2026 sweep surfaced DocScope (2605.08888, "verifiable reasoning for trustworthy
long-document") and MAGE-RAG (2606.15906, agentic multimodal long-doc RAG). "Inference-time verified document
extraction" is now occupied territory. The exclusive window on the *specific* verification-gated-execution +
coverage + citations claim is **narrow (~2–3 months)** and a single "dual-channel verification + execution on
long docs" paper collapses it. This sharpens path3 §7's crowding risk from qualitative to dated-empirical and
is why PAPER-FEASIBLE sits at the bottom of the DRAFT range.

---

## 3. The frozen kill-probe ladder (kill-cheapest-first)

| Probe | Bar (FROZEN) | Kills if | P(clears) |
|---|---|---|---|
| **P0 oracle** | gold-region records → Python ≥ best-published-comparator **+0.15** (upper bound) | no headroom | ~0.7 |
| **P0b eater** (moved early, Fable BLOCKER-1) | thinking-VLM-on-full within **5 pts** of the oracle → KILL | a plain thinking VLM already recovers the gap | ~0.75 |
| **P1 SCC-gate** (the probable death) | per-record **precision ≥0.95** AND gold-region **recall ≥0.90** AND **yield ≥0.70** AND **question-level all-records-correct ≥0.80** | any fails | **~0.5 / net ~0.35** |
| **P2 parser-gate** | parser-only **not significantly below** verified-VLM (Δacc ≤0.03 or McNemar p≥0.05) → concede | "you wrote a parser" | ~0.55 |
| **P3 realized** | ≥ **run-panel +0.10** on in-scope table-numeric, paired McNemar, **abstention = wrong** | loses to the panel | ~0.65 |

**P1 is the binding constraint** (SCC died at 0.78 unverified per-record; execution amplifies every surviving
error). Fable's chain: 0.7 × 0.75 × 0.5 × 0.55 × 0.65 ≈ 0.09, shaved by scoop hazard → **~0.10**.

### Discharge of `derisk_MUST_freeze_in_P0d`
1. **P1 question-level threshold** → **≥0.80 all-records-correct** (the decisive gate).
2. **precision 0.9 vs 0.95** → **0.95** (compounding + execution-amplification; Fable BLOCKER-2). At 0.90, a
   5-record question all-correct ≈ 0.59 even with perfect recall; at 0.95 ≈ 0.77.
3. **P0 published comparator** → max published **working-scale (≤8–9B)** end-task accuracy on the closest
   available split; +0.15 is *provisional-vs-published* (a headroom sanity check), the **decisive** compare is
   P3's +0.10 *vs the actually-run panel*. The 55.3/68% anchors bound the **retrieval ceiling**, not the
   end-task comparator.
4. **charts out of scope** → **CONFIRMED**. Charts + pure figure/image evidence excluded from the headline
   (geometric-not-typographic → the OCR literal channel has nothing to match → the dual-channel collapses to a
   single fallible perception, the audio-pitch trap). Reported separately as a documented loss.

### Three Fable blockers folded before freeze
- **(A) Abstention accounting — a silent-death catch.** P3 McNemar counts **abstention/rejected-record =
  WRONG** (coverage-accuracy curve secondary). **Floor arithmetic:** 0.70 yield × 0.80 question-level = **0.56
  delivered accuracy**, so P3 (+0.10) is reachable **only if the run-panel ≤ 0.46** on this split. If the panel
  clears ~0.5 on cross-page numeric, the realized P1 numbers must clear the floors *by a margin* or the lane is
  **arithmetically dead** — P-P01 records this coupling and does not chase a build the arithmetic precludes.
  (The recall wall makes panel ≤0.46 plausible, so this is a knife-edge, not an automatic kill.)
- **(B) Panel fairness.** The ColPali-class **visual**-retrieval arm is already present (ColQwen + 7B VLM). New
  frozen constraint: **all panel arms and PIXLEDGER share the same OCR engine and the same ≤8–9B reader** —
  "we beat a text-only panel on visual documents" is a desk-reject.
- **(C) Power.** P1a **counts the multi-page table-numeric N on load**. Frozen rule (automatic): N ≥ 120 →
  that subset is primary; N < 120 → primary = the **pool** {LongDocURL Numerical multi-page + Locating
  cross-element multi-page + DocFinQA} with a benchmark fixed-effect. The **rule** is frozen now; the **datum**
  N is measured at P1a.

---

## 4. Self red-team

- **Is P1 really the first decisive kill?** Yes. P0 likely passes (the 55–68% recall wall means real headroom
  exists). P0b is a genuine ~0.25 risk but a full-context VLM is itself recall-walled, so it probably can't sit
  within 5 pts of a gold-region oracle. P1 (verified 7B extraction at 0.95 precision on real report tables) is
  the modal death — correctly ordered.
- **Is the oracle biased?** Yes, doubly. (i) It uses gold regions → annotation-optimistic (pre-registered as
  an **upper bound**; the decisive compare is P3-vs-run-panel). (ii) **New:** LongDocURL's "gold" region
  *content* is itself **pipeline-extracted** (layout+OCR), not human-verified per value, so P0 may be inflated
  by shared extraction error — P1a should spot-check a sample of oracle values against the rendered page.
- **Are the bars gameable?** (a) precision-by-abstaining is caught by the yield **and** recall **and**
  question-level bars jointly; (b) a weak panel is caught by the shared-backbone fairness rule + the composed
  spec + P0b; (c) an artificially-weak parser arm is caught by the *symmetric* "not significantly below" test.
- **The correlated-error tension (pre-registered).** At 0.95-prec × 0.90-rec **independent** per-record errors,
  question-level ≈ 0.73 at k=2 and ≈ 0.63 at k=3 — **below** the 0.80 gate. So P1 passes **only if
  within-question errors are correlated** (a table read wholly-right or wholly-wrong), not scattered. P1a
  instruments per-question k and the error correlation; if errors are independent and k ≥ 3 is typical, the
  0.80 gate is near-unreachable and that is the honest kill.
- **Is the pixel-citation novelty evaluable?** It must be, or a reviewer says "so what." LongDocURL's bbox
  enables a **citation-precision metric** (cited span vs gold bbox) — P1b should report it as a first-class
  number, not a qualitative claim. (Build note, not a bar.)
- **Contamination.** The realized extractor VLM (P3) must be a documented **non-annotator** w.r.t. the chosen
  benchmark's QA generation (mirrors the audio non-Qwen rule; less acute for human-annotated docs but
  LongDocURL's QA was model-assisted, so name the model used and avoid it).

---

## 5. Handoff & recommendation

**PAPER-FEASIBLE: YES (GO-WITH-CHANGES), P ≈ 0.10.** Run the cheap inference-only gates (P0 / P0b / P1a)
**now, in parallel with the audio lanes** — do **not** park (this lane's exclusive window decays fastest of
the three). **Pre-commit:** no-appeal park on any gate fail; **no training/heavy build (P1b) before P1a
clears**, and P1b must not precede the audio lanes' heavy build unless P-P01 has fired. The asymmetry that
justifies the cheap probes despite the low P (Fable): this is the **only** lane whose *verified* premise —
retrieval does **not** saturate (55.3% R@10) — negates the exact mechanism that killed the text lanes, so a
negative here is unusually clean information.

**→ P1a** builds ONLY: (1) the LongDocURL region-bbox loader + MMLongBench-Doc cross-page loader (flag the
manual-label need) + the **N count**; (2) the dual-channel (OCR×VLM) verifier that **gates per-record
acceptance** with precision/recall/yield instrumented; (3) the Python cross-page aggregation; (4) the
thinking-VLM-on-full EATER arm (P0b); (5) the **minimal** verdict tree pinned to P0/P0b/P1. **Not** the 6-arm
panel, **not** the parser arm (those are P1b). P1b (only if P-P01 survives) adds the panel arms + the mandatory
parser-only trap arm + the citation-precision metric, and **sha256-pins this frozen meta** into
`scripts/pixledger_verdict.py`. Frozen-meta sha256 =
`9962656b411b516d56df7e8bdef0814f1cc8de33eaf8a5e0ad31ceab715a2f6d`.

---

## Post-freeze update (2026-07-07, after L0/Q0 returned)

Two things landed after this note was drafted. (1) The **human ratified** both amendments at the Wave-A
checkpoint — the LongDocURL re-anchor and precision 0.90→0.95 — so the meta is FROZEN (chmod 444) with no open
ratification item. (2) **L0 came back BLOCKED-lane** (VoiceGiraffe data unreleased — repo 404, no HF, no
timeline) and **Q0 shares that VG data blocker**. Per the ORCHESTRATION board, PIXLEDGER is now **"the only
fully-clean runnable lane."** Its *intrinsic* P is unchanged (~0.10–0.12, P1 still the binding constraint), but
it is **no longer the contingency** — it is a (co-)lead with the parked C1-TTT text lane. Consequence for
sequencing: run the cheap P0/P0b/P1a gates **first**, not merely in parallel; the frozen `role`/`handoff`
caveat "don't let P1b precede the audio build" is **moot** (no live audio build remains to precede). X-CONS to
record the program re-weighting.

