# PIXLEDGER — DocFinQA substrate + comparator + instantiation (P-P01 re-run, 2026-07-07)

**This is a run-time SIDE-FILE, NOT a frozen-meta edit.** `research/pixledger_frozen_meta.json` is chmod 444 +
sha256-pinned (`0b772117…`); the kill bars are SUBSTRATE-INDEPENDENT and stay put. DocFinQA is a listed
`secondary` there ("native gold-facts→Python oracle for the executable-numeric leg"). This file records the
human-DEC substrate swap, the validated gold-fitness, the published comparator (VoiceGiraffe discipline), and
the honest instantiation/descope — WITHOUT touching the pinned meta (editing the meta is what broke P-P01's
pin in session 1; not repeated).

## Why DocFinQA (the human DEC)

P-P01's first attempt died on **substrate unfitness, not science**: LongDocURL's `detailed_evidences` are prose
reasoning traces ("$126 + $91 + $95 = $312 million"), not region-typed operand records, so the P0 oracle was
UNMEASURABLE (Fable → HUMAN_REVIEW / SUBSTRATE-BLOCKED, see `pixledger_result_2026-07-07.md`). **The human chose
DocFinQA (2026-07-07)** as the cheapest unblock (Fable's DocFinQA-first / CiteVQA-second ladder): DocFinQA ships
a **native gold FinQA-derived arithmetic PROGRAM per item** = a CLEAN, executable oracle with NO VLM needed to
build gold.

## Dataset (verified from source, 2026-07-07)

- **DocFinQA** — arXiv:2401.06915 (ACL 2024 short), HF `kensho/DocFinQA`. Ships as raw JSON: `dev.json` (496 MB),
  `test.json` (581 MB), `train.json` (3.6 GB). Per-item fields (authoritative, from the raw JSON):
  **`Context`, `Question`, `Program`, `Answer`** (7,437 FinQA questions re-hosted with the FULL SEC-filing
  context; avg 123k words).
- The `Program` is a FinQA-derived **arithmetic program with meaningful variable names**, e.g.
  `net_revenue_2015 = 5829\nnet_revenue_2014 = 5735\nnet_revenue_change = net_revenue_2015 - net_revenue_2014\nanswer = net_revenue_change`.
  It is a small executable Python program (assignments + arithmetic + occasional `sum/max/min` over a list).

### Substrate-fitness AUDIT on the REAL data (the P-P01 / LV-P01 lesson: validate BEFORE trusting the oracle)

Measured on the shipped JSON (not memory):

| check | dev.json | test.json |
|---|---|---|
| rows | 780 | 922 |
| rows with a **non-empty gold Program** | **4 (0.5%)** | **684 (74.2%)** |
| gold program **executes to the gold Answer** | — | **683/684 = 0.9985** (682/684=0.997 under the loader's answer-match) |
| median gold-operand count k | — | **3** (mean 2.93) |
| rows with k≥2 (genuine cross-fact) | — | **646/681 in-scope = 95%** |
| gold operands appearing verbatim in Context | — | **92.4%** |
| Context length (words) | — | **25,830 – 243,919** |

**DECISION: use the TEST split** (dev ships ~no programs; test is where the 74.2% gold programs and the
published comparator both live — no split mismatch). In-scope N (executable program, ≥1 document operand) =
**681 ≥ 120** → the FROZEN power rule (`choose_primary`) selects the DocFinQA subset as primary, no pooling.

**This is the anti-LongDocURL check, made machine-readable** (`pixledger_docfinqa.assert_gold_clean`, wired into
the loader): the gold must (1) carry a program for a usable fraction of rows and (2) EXECUTE to the answer at
≥0.85 — i.e. facts + program, NOT prose. LongDocURL's prose traces would fail (2) outright; DocFinQA passes at
0.997. A pollution trap was caught + fixed during the build: the first operand extractor harvested the YEAR
digits inside variable names (`net_revenue_2015` → 2015) — the exact LongDocURL year-pollution failure mode —
now excluded by an identifier-boundary regex (test `test_docfinqa_gold_operands_no_pollution`).

## Published comparator to wire (P0 headroom)

`--published-comparator 0.250`

### Provenance (verified from source)

- Source: DocFinQA paper Table 3 (arXiv:2401.06915v3, `https://arxiv.org/html/2401.06915v3`, fetched
  2026-07-07). Frozen rule `P0_published_comparator_FROZEN`: "MAX published working-scale (≤8–9B) end-task
  accuracy on the closest available split."
- The closest split = the DocFinQA **test-set end-task accuracy** (this probe's exact split). Best ≤9B open
  model = **Mistral-7B = 25.0 → 0.250** (Finetuned-ColBERT retrieval). Runners-up (all ≤9B, FT ColBERT):
  CodeLlama-7B 16.8, Llama-2-7B 13.5, MPT-7B 4.8, Falcon-7B 1.8. For context: GPT-3.5 42.6, GPT-4 47.5,
  non-expert human on 100k+-token docs 41.0.
- **Conservatism:** 0.250 is the HIGHEST ≤9B open number, so the P0 bar (oracle ≥ 0.250 + 0.15 = **0.400**) is
  the hardest / most anti-false-survival choice. The P0 oracle (execute the gold program) is an UPPER BOUND;
  the decisive comparison is P3 (+0.10 vs the actually-run panel) — deferred to the surviving-lane build.

## Instantiation of the frozen bars on DocFinQA (Fable to review BEFORE any GPU)

DocFinQA is long financial **TEXT** — NO page images, NO bbox. The scope subtlety, handled HONESTLY:

- **DESCOPED (deferred, NOT gamed away):** the dual-channel **OCR × VLM visual** verification and the
  **pixel-span-citation** product require page images to verify against — DocFinQA has none. These are the
  PIXLEDGER visual headline; they are deferred to **CiteVQA** (the ratified P3 headline substrate) IF P1
  survives here. Recorded, not silently dropped.
- **What DocFinQA DOES test (the BINDING P1 risk):** does verified / coverage-guaranteed extraction lift a
  ≤8–9B reader to precision ≥ 0.95 ∧ recall ≥ 0.90 ∧ yield ≥ 0.70 ∧ question-level ≥ 0.80 on long-doc
  cross-fact numeric aggregation — the SCC-gate that killed SCC-on-Loong at 0.78. This is the cheap decisive
  kill.
- **`gold_region_RECALL ≥ 0.90` instantiates as gold-FACT recall:** did extraction capture every gold operand
  (the numeric literals the gold program consumes)? Value-based matching, KEY-agnostic (the gold key is a
  program variable name the extractor cannot be expected to reproduce; the gold fact IS the document number).
- **The verification GATE degrades to single-channel SPAN-GROUNDING on text:** an extracted value is accepted
  only if it appears verbatim in its source chunk (the text-only reduction of the OCR-literal grounding leg;
  the independent second channel is absent without images — recorded as a descope, so the P1 result here is a
  SINGLE-channel-verification result, weaker evidence than the full dual-channel would give).
- **Aggregation = the gold program itself** (deterministic Python), executed over the operand values — the
  direct analogue of the SCC cross-page Python aggregator; question-level requires recall==1 ∧ precision==1
  (all operands present + correct; abstention = WRONG, Fable BLOCKER-A).
- **Full-context EATER is INFEASIBLE at ≤9B** (docs 26k–244k words ≈ 34k–320k tokens ≫ the 128k ceiling). The
  P0b eater runs on a FROZEN front-truncation (`EATER_MAX_CTX=120000` tokens) and the harness REPORTS the
  infeasibility (`eater_feasibility.full_context_fits=False`) — itself informative (a plain reader cannot see
  the whole filing; the method's chunked coverage sweep can).

## Files

- `scripts/pixledger_docfinqa.py` — loader + safe program executor + gold-operand extraction + gold-cleanliness
  assertion + P0 oracle + value-matcher + program-re-execution question check + shared-summarizer wiring.
- `scripts/eval_pixledger_kills.py` — `--docfinqa` mode: `_run_docfinqa` + `run_{oracle,eater,verify}_docfinqa`
  + `build_real_arms_docfinqa` (Qwen2.5-7B-Instruct text reader; chunked coverage-sweep extractor + eater).
- `scripts/pixledger_core.py` — generalized `record_pr/question_correct/summarize_p1` with optional
  `match_fn`/`qcorrect_fn` (defaults preserve the LongDocURL/region behaviour byte-for-byte).
- `scripts/test_pixledger_cpu.py` — +6 DocFinQA CPU tests (29 total pass; SCC regression 14 pass; pin intact).
- Data: `/home/andbu/Documents/autoresearch/data/docfinqa/{dev,test}.json`.
