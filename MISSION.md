# BASED — program charter

*Started 2026-07-05 as a HARD PIVOT from the HASTE program. HASTE produced an honest **characterization /
boundary** paper about a method that loses to full-context and to BM25 outside a narrow collapse regime. A
hostile reviewer's one-line rejection of that work — "why would anyone use this?" — is the reason BASED exists.*

## The one hard rule (binding on all future research)

> **BASED produces a strong METHODS paper: a long-context method that BEATS the standard long-context
> baselines on accuracy — in particular BM25, and also dense retrieval, a cross-encoder reranker,
> iterative/agentic RAG, and full-context — OR generalizes across long-context tasks better than any of them.
> Beating BM25 is a hard requirement. A result whose honest outcome is "characterize a boundary," "match
> retrieval," or "win only where the base model collapsed" does NOT count and is not pursued.**

Every experiment, every direction, every review is measured against this rule. The "why would anyone use this?"
test applies to everything: the answer must name a task family where the method is the best option a
practitioner would actually reach for — never "you have a weak base" or "retrieval isn't available."

## What we carry over from HASTE (assets)

- **The methodology** (the crown jewel): pre-registered success bars, **oracle upper bounds**, paired-bootstrap
  / McNemar statistics, wrong-query controls, and cheap zero-train gates before expensive builds. This is why
  HASTE's negative results were trustworthy; it is why BASED's positive results will be believed.
- **The measured map of where retrieval is beatable** (`HASTE-v2/research/FINDINGS.md`):
  - **THE WALL (F41/O13):** on single-hop factoid QA, dense retrieval = the oracle → *no* selector can win
    there. Do not fight on this ground.
  - **THE OPENINGS (R3):** single-pass retrieval misses the 2nd-hop answer paragraph 47–81% of the time →
    multi-hop, aggregation/coverage, dispersed evidence, and global synthesis are where oracle ≫ retrieval.
  - **A live positive (F41/F22):** the frozen decoder's own attention heads carry a genuine query-dependent
    signal (100% vs ~40% gold recall) — an untapped mechanism.
  - **The closed dead-ends** (F28–F35): query-blind salience, pooled-query MLP scorer, high-ratio soft
    compression, the gist lane — do not re-propose.
- **The reusable harnesses** (copied here): matched-budget + oracle eval (`eval_o13_arms.py`), retrieval
  baselines (BM25/dense/reranker), RULER/HELMET/MuSiQue/HotpotQA loaders, paired stats.

## What is different from HASTE

- **Scale:** 3B on the current system (RTX PRO 6000, 96 GB) as the default; 7B via HPC where a direction needs
  it. Win on a **working base**, never a collapsed one.
- **Framing:** the method must WIN. New ideas are welcome from anywhere (the HASTE wiki, the web, entirely
  non-HASTE architectures) — the only constraint is the hard rule above and not re-treading the closed
  dead-ends or the WALL.
- **No submission-deadline pressure.** Months of research time; get the method right.

## Repo layout
- `research/` — the BASED spine (fresh: `FINDINGS.md` / `OPEN_QUESTIONS.md` / `DECISIONS.md` / `JOURNAL.md`),
  the kickoff research prompt, design notes, reviews, meta-prompts. HASTE's spine is referenced as prior-art,
  not copied.
- `scripts/`, `models/`, `evaluation/`, `constants.py` — reusable code copied from HASTE-v2 (harnesses,
  baselines, loaders, stats). Method-agnostic infra; HASTE-specific model code is prior-art to adapt, not gospel.
- `AGENTS.md` / `HASTE_V2_RESEARCH_METHOD.md` — the review-loop + methodology discipline (inherited).
- NOT copied: HASTE checkpoints, corpora, and result JSONs (HASTE-specific artifacts; regenerate as needed).

## First action
Run the kickoff research prompt: `research/PROMPT_find_a_winning_longcontext_method_2026-07-05.md` — an agent
generates + ranks method directions under the hard rule; the engineer validates before any build.

---

## Scope amendment — 2026-07-10 (human directive)

**BASED is the MULTIMODAL long-context methods program.** The hard rule above is unchanged; the
battleground is multimodal (audio / video / audio-visual / documents-as-images) long context, where
the baseline panel is instantiated per modality (cascaded-caption+LRM, E2E full-context, RAG,
pruning/eviction, published trained SOTA — see the D1 packet).

- **The text lane is CLOSED in BASED** (2026-07-05→07 results: SCC NO-GO, G0/G0.5, D1-text DEAD,
  C1-TTT lane-triage negative). Text long-context boundary work continues **only** in HASTE; the
  BASED text-lane evidence is annexed, provenance-stamped, to the AAAI paper repo at
  `HASTE/paper/aaai_2027/external_evidence/based_text_lane/`. Do not open new text-only lanes here.
- **"The Panel Is the Ceiling"** (cross-modal audit paper) remains a BASED deliverable; its text
  section cites HASTE + the annex rather than restating (anti-double-claiming rule).
- **No separate KV-cache repo ("KASED"):** M8 ICEBERG is a BASED lane (same bar, same substrates,
  shared board — see `research/REORG_2026-07-10.md` D-R3).
- Plan-of-record docs: `research/deep_research_result_multimodal_longcontext_methods_2026-07-08.md`
  (D1–D6), `research/novel_methods_proposals_multimodal_longcontext_2026-07-09.md` (M1–M7),
  `research/cache_then_search_multimodal_longcontext_2026-07-10.md` (M8). Dispatch index:
  `research/ACTION_QUEUE_MM.md`. Live board: `research/ORCHESTRATION_MM.md`.
- Full decision record + atlas: `research/REORG_2026-07-10.md` and
  `/home/andbu/Documents/autoresearch/RESEARCH_MAP.md`.
