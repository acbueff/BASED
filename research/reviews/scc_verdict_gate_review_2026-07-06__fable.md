# Fable red-team — SCC PROCEED verdict + gate design (2026-07-06)

*Fable (`claude-fable-5`), reasoning directly (no sub-agents), red-teaming
`scc_verification_verdict_2026-07-06.md`. Validated against source where load-bearing (see the Loong data
audit below, which I ran to confirm Fable's structured-metric premise). STAGED.*

## Fable's verdict (verbatim bottom line)

**PROCEED — but CONDITIONAL.** Honest odds SCC clears the full pre-registered bar zero-train on Qwen 7–8B:
**~20–25%**; with the extraction-LoRA leg licensed: **~35–40%** ("good odds for this program's cost structure,
provided the cheap-kill ladder runs first"). The staged gate has **three fixable flaws** + needs a **3-rung
cheap-kill ladder before the full build**.

## The 7 required gate changes (I am adopting all)

1. **Kill the RAH strawman.** The staged "unverified excerpts + NL aggregation" ablation is NOT RAH-faithful
   (RAH's whole point is *executable* aggregation) → replace with a 2-rung ladder:
   - **R0 = RAH-faithful @ matched base:** excerpt-style division + unverified structured records +
     **code/executable aggregation** (RAH reimplemented at Qwen 7–8B; cite RAH's frontier numbers separately).
   - **A1 = SCC − verification:** read-once coverage + unverified records + Python aggregation.
   - Attribution: **SCC−R0 = the gated novel-vs-prior-art margin**; SCC−A1 = verification delta (reported);
     A1−R0 = coverage delta.
2. **Gate margin:** pre-register **SCC − R0 ≥ +5 points (0–100 scale), paired-bootstrap 95% CI excluding 0,
   n ≥ 300**. Estimate judge test–retest SD by re-judging ~50 items twice at temp 0; require margin > 2× that SD.
   (+2/+3 dies in review; at n≈300 the paired SE on a mean-judge delta ≈1–2 pts so +5 is decisive.)
3. **Fix the scale-buggy bar.** The inherited **≥1.5× leg is a bug on a 0–100 judge scale** (panel-max ~40 →
   demands ≥60, above 2024 frontier). Keep the absolute **+15-point** leg with a paired CI; drop 1.5× (or apply
   only when panel-max < 30). Freeze the scale explicitly.
4. **Decompose the mechanism check** (one 0.85 recall number can mis-license the LoRA): (i) **record recall
   ≥0.85**; (ii) **typing/parsing accuracy ≥0.90** (isolates the unverified-parse hole — the verbatim SPAN is
   machine-checked but the PARSE of it into a typed field is not); (iii) **aggregation correctness on an ORACLE
   table ≥0.95** (build gold tables for ~30–50 items, run only Python+synthesis — *this directly answers the
   crux*); (iv) **multiplicative attribution** end-task ≈ recall×typing×aggregation. Plus a **schema-adequacy
   audit** (SCC induces the record schema per question before streaming; a wrong schema makes recall ill-defined).
5. **Structured string-checkable metric CO-PRIMARY** (and the sole metric for the mechanism leg + verdict tree);
   judge as second co-primary (for comparability with published Loong numbers). **De-fang the judge:** uniform
   per-task JSON answer schema across ALL arms (panel not penalized for chattiness); SCC's judged answer is a
   concise synthesis with citations in a separate field the judge never sees; style-invariance probe (~50 items
   judged with/without citations); pin the judge model (2024 GPT-4 is deprecated).
6. **Add a closed-book (no-context) contamination arm** in the smoke — Loong is June-2024 public docs; Qwen2.5/3
   postdate it. If closed-book ≫ chance, panel/full floors are memory-inflated.
7. **Thinking-full: demote-and-run, don't argue away.** Report it; the pre-registered reason it's not gated =
   contribution is an inference strategy at fixed base, reader strength is orthogonal, and SCC composes with a
   thinking base too (report SCC-on-thinking on a subsample = the checkmate). Feasibility teeth: Set3/4
   (100–250K) exceed/strain the 7–8B window (full-context DNF/truncated, SCC streams unboundedly) — show
   score-vs-length. Cost teeth: measure tokens+wall-clock. External: RAH full 59 vs RAH 81, GPT-5 36.5% on
   OOLONG-real → strong readers don't solve exhaustive aggregation by reasoning harder.

## The 4 under-weighted threats Fable named

- **(a) THE MISSING KILL — 7–8B extraction may just not work.** RAH's 81–90% is all GPT-5/Sonnet-4.5.
  Reject+re-extract fixes precision, NOT recall — a 7–8B that silently skips facts never triggers a rejection.
  If zero-shot record recall ≈0.5, zero-train SCC is dead → LoRA load-bearing → changes the paper. Testable on
  20 items (ladder rung 3c). **The single biggest unknown; nothing in the 10-paper survey bears on it.**
- **(b) THE TYPING HOLE.** "Revenue: 4.2" from "$4,200 million" is unverified LLM judgment between the verified
  span and Python. On **Clustering the type IS the answer** (cluster label is an LLM label; Python group-by over
  LLM labels is near-vacuous) → the composition wall re-appears as typing. "Executable aggregation over
  machine-verified records" is only fully true for Comparison-style count/filter. Scope the claim; find the hole
  first.
- **(c) "Weak panel by construction."** Loong's no-distractor design structurally handicaps retrieval → a
  skeptic calls the win rigged. Legitimate counter ("this is the task family where retrieval fails — the
  thesis") holds ONLY if IRCoT is implemented strongly (generous step budget over ~11 docs) and the claim is
  task-family-scoped.
- **(d) Contamination** (→ the closed-book arm, change 6).

## Cheap-kill ladder — run BEFORE the full 8-arm build (in order)

1. **Loong repo audit** (hours, no GPU): counts, gold format parseable, ZH fraction, doc-reuse structure, judge
   prompts. *(DONE this session — see the data audit below; gold format CONFIRMED enumerable for L2/L3/L4.)*
2. **Oracle-record-table probe** (near-free, the thesis test): gold tables for ~30 items → Python+synthesis
   only. If it doesn't crush full-context → **KILL** before building streaming infra.
3. **GPU smoke, combined (~1–2 GPU-days):** (a) Qwen full-context floor Set1–2 L2/L3 → if >~65–70, stale wall,
   **KILL**; (b) closed-book contamination arm; (c) 20-item extraction smoke (record recall / verification
   pass-rate / typing accuracy vs structured gold) → if recall <~0.5, zero-train SCC dead.
- Park (not now): RAH *fails* OOLONG-real (36.5%) → a small SCC cell there later = a head-to-head against
  published RAH numbers on RAH's own turf; pre-empts "you dodged RAH's benchmark."

## Engineer validation against source — Loong data audit (`data/loong.jsonl`, 1600 rows, IPv4 curl)

Downloaded the actual jsonl + read the repo's `utils/metric.py` + `utils/prompt.py`. Confirms and sharpens the
a89e agent (whose schema-wrap had failed):

- **Scoring is LLM-judge ONLY** — `get_evaluate_prompts()` → "Rating: [[score]]" 1–100 on Accuracy/
  Hallucination/Completeness vs the golden `answer`; Avg Score + Perfect Rate (frac==100); temp 0. **No
  string/exact-match in the official harness** → BASED constructs its own structured metric (below).
- **Schema:** `level, set, length, type, language, question, instruction, prompt_template, doc(list of
  filenames), answer, shuffle_doc, id`.
- **Gold `answer` format per level — VALIDATES Fable's structured-metric premise:**
  - **L1 Spotlight** (250): `str`, one title (`'《判决文书10》'`) → single-doc locating, retrieval can win →
    **EXCLUDE** (not exhaustive).
  - **L2 Comparison** (300): `str`, comma-list of titles (`'《判决文书6》，《判决文书8》'`) → set-of-titles,
    string-checkable. Aggregation = **filter docs by a typed field**.
  - **L3 Clustering** (641): `dict {'Reference':[...],'Citation':[...]}` → set-F1 over elements. Aggregation =
    **group citation edges**. (NB Fable's typing-hole (b) bites hardest here.)
  - **L4 Chain** (409): `list` of titles (longest citation chain) → ordered/graph match. Aggregation =
    **longest-path over extracted edges**.
- **Counts:** exhaustive subtasks L2+L3+L4 = **1350** (ample for n≥300). Lang 905 zh / 695 en; domain financial
  700 / legal 500 / paper 400. Sets 1–4 = 323/564/481/232 (context 10–50K / 50–100K / 100–200K / 200–250K).
- **Implication:** aggregation for all three is a deterministic Python op over an enumerable table → Fable's
  prediction ("aggregation ≈ 1.0; the fight is recall × typing") is structurally supported → the oracle-table
  probe will likely PASS (it confirms the crux resolves in SCC's favour: the wall is extraction, not
  composition). The real kills are the **stale-wall** (Qwen full-context floor) and the **extraction recall
  smoke** — exactly the two GPU-gate rungs.

## Provenance
Fable agent `a521eb625a9141177` (39.6K tokens). Loong: `data/loong.jsonl` (github MozerWang/Loong),
`src/utils/{metric,prompt}.py`, arXiv:2406.17419.
