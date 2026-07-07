# PIXLEDGER P-P01 result — SUBSTRATE-BLOCKED at P0 (2026-07-07)

**Agent:** P-P01 · **Rig:** fenhabbanis · **GPU:** claimed the lock, but **never launched** — the ladder
terminated on the pure-CPU P0 rung. **No model wired, no OCR installed, no GPU compute used.**

## Verdict leaf (Fable-adjudicated, synchronous)

**HUMAN_REVIEW / SUBSTRATE-BLOCKED — NOT KILL, NOT SURVIVED.** The kill ladder stays live for whichever
substrate the human picks. P1b stays blocked (its precondition "P-P01 survived" is unmet) but is **not killed**.

## What happened

1. Pin GREEN (`--check-pin` → pin_ok:true, 0b772117…). GPU lock free (no compute apps, 175 MiB/98 GB); claimed it.
2. Fetched `dengchao/LongDocURL` (`LongDocURL_public.jsonl`, 2325 Qs) over IPv4. Loader ran clean.
3. **In-scope cross-page numeric N = 584** (≥120 → LongDocURL subset is primary, no pooling; power fine).
4. bbox frame is truly **normalized_unit** ([0,1], max coord 1.000). The detector reported "degenerate" only
   because 9/734 boxes are flat lines (y1==y2). **Not a DPI mismatch** — a minor annotation artifact.
5. **P0 oracle computes to 0.118 (auto) / 0.192 (charitable clean), vs the 0.552 bar** — but this number is a
   **harness/substrate artifact, not an aggregation ceiling**, so it does **not** license a KILL.

## The decisive finding: LongDocURL does not ship the annotation type the frozen meta assumed

The frozen meta chose LongDocURL *specifically* because it was believed to "ship region-level gold evidence as
text-type-bbox triples — exactly the gold-region records the P0 oracle needs." **It does not.** Its
`detailed_evidences` are **prose reasoning traces**, e.g. verbatim:

> "Page 48 shows the fair value of options that vested as $126 million in 2016, $91 million in 2015, and $95
> million in 2014. The total is $126 + $91 + $95 = $312 million." (gold answer = **312**)

Consequences, measured on the 584 in-scope items:
- The gold answer is **stated verbatim inline in 74.1%** of items (the evidence already contains the answer).
- The record-builder harvests every number in the prose → operands **plus** page-refs (48), years
  (2016/2015/2014), dates (31.12), list ordinals, and the stated total → SUM here = 7029, not 312.
- **24.0%** of all harvested "gold_records" are page-refs; only **401/584** rows carry any bbox at all.
- Hand-check: **the aggregation crux itself is trivially correct** given clean operands (126+91+95=312). The low
  oracle is 100% an operand-extraction-from-prose artifact.

The P0 oracle's frozen estimand is "given **perfect gold-region typed records**, can Python reproduce the
answer?" — an estimand that was **never instantiated**, because the substrate ships prose, not records. Reporting
0.118 as "the P0 oracle" and killing on it would enter a **false finding** ("no aggregation headroom") into the
spine, precisely the false-kill the factor-out-extraction design exists to prevent.

**Critically, this also disables P0b and P1:** P1 precision/recall would be scored against the *same* polluted
prose-parsed gold_records, so **no rung of the ladder is cleanly computable on LongDocURL.** The human's WaveA
"don't stall, binding risk is P1" directive does not rescue proceeding — it was issued on the now-falsified
premise that LongDocURL ships bbox triples, and its own escape hatch (P1) is uncomputable here.

## Recommended unblock (cheapest first)

1. **DocFinQA first** — ships native gold supporting-facts + executable gold arithmetic programs = the P0 oracle
   nearly for free, still pure CPU, preserves the cheap-kill spirit.
2. **CiteVQA second** (opendatalab/CiteVQA, ratified P3 substrate) — element-level bboxes, but needs a
   record-builder you must validate before trusting.

A substrate swap is a **human decision** — no agent self-swap. This is a decisive, citable cheap-kill outcome:
*the ratified substrate cannot instantiate the frozen probe.* It terminates in BLOCKED, not KILL.

## Artifacts
- `scripts/results_pixledger_pp01.json` — full reproducible numbers + verdict.
- Data at `/home/andbu/Documents/autoresearch/data/longdocurl/LongDocURL_public.jsonl` (page-image tars NOT
  downloaded — not reached).
- No harness/meta/bar edits. `build_real_arms` left unwired (correctly — P0 CPU terminated the ladder).
