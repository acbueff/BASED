# Retro — 2026-07-05: BASED founded, D1 chosen, Stage-A gate passed, Stage-B built + running

*Engineer retro (Opus 4.8). Honest, to the ANDREAS_LEARNING_PROFILE bar. Companion to the HASTE-v2 retro
(`../../HASTE-v2/retro/2026-07-05_session_o13-ship-r3-manuscript-based-pivot.md`) — read §3 there for the
cross-program reflection; this file is BASED-specific.*

---

## 1. What we accomplished (BASED, this session)

- **Founded BASED** as a hard pivot from HASTE: a **methods paper that WINS** (beat BM25 + dense + reranker +
  iterative-RAG + full on a real family, on a working base) — the binding hard rule is `MISSION.md` / `[DEC1]`.
  Fresh repo (git init), reusable HASTE-v2 harnesses copied (no artifacts), fresh spine, HASTE cited as prior-art.
- **Wrote the kickoff research prompt** (`research/PROMPT_find_a_winning_longcontext_method_2026-07-05.md`) that
  weaponizes the O13 wall as a search filter (every direction must pass a ceiling gate + the "why use this"
  test) and — after a revision — *mandates* ≥3 orthogonal-architecture directions (§4b), so the portfolio
  isn't all frozen-decoder selection.
- **Dispatched Fable** → 5 parallel wiki-digest sub-agents + synthesis → a **6-direction ranked portfolio
  across 5 paradigm families** (`research/design_notes/kickoff_directions_2026-07-05__fable.md`). Engineer-
  validated every load-bearing `[OURS]` gate number exactly. **Top pick = D1: decoder-native iterative
  bridge-following selection.**
- **D1 de-risk (human-chosen), staged and gated:**
  - **Stage A (the clause-1 gate) PASSED decisively @3B:** on MuSiQue-2hop @16K, `oracle_answer_only 0.63 vs
    full 0.18 = +0.45` (≫ +0.15), rerank 0.26, noctx 0.06. There is genuine, large selection headroom at a
    working base — 3B reads a single answer passage (0.63) but can't find it in 16K (full 0.18).
  - **Stage B built + smoke-validated:** the two-pass bridge selector (`scripts/d1_bridge_selector.py`) — pass-1
    retrieval-head qattn → hop-1 + bridge span; pass-2 re-query `(question ⊕ bridge)` → hop-2 answer passage.
    CPU test 6/6; base-aware 3B retrieval heads (29 @ p95). **The full n=100 run is executing (background).**

## 2. What I learned (methodological)

- **The HASTE gate/pre-registration discipline transfers cleanly and paid off immediately.** Stage A (a cheap,
  no-retrieval-heads, no-training reuse of `r3_reader_pilot` at 3B) was run *before* building Stage B — if it
  had failed, D1 would have demoted with zero Stage-B effort. It passed at +0.45, so the build was justified.
- **The smoke caught the crux bug — twice.** The GPU smoke exposed (a) a DynamicCache in-place-mutation bug in
  the eager qattn two-pass (fixed with `crop`), and (b) **the attention-extracted bridge is garbage** — the
  top-attended span in the hop-1 passage lands on structural/filler tokens (`"nodded the professor"`,
  `"Learjet (1981),"`), NOT the bridge entity (`"Steve Hillage"`), even after masking the "Passage k:" prefix.
  A CPU test could never have shown this.
- **When the deployable mechanism looks broken, isolate it from the hypothesis.** Rather than let a broken
  extraction produce a confident-wrong "D1 fails," I added an **oracle-bridge arm** (re-query with MuSiQue's
  *gold* intermediate answer, `question_decomposition[0].answer`) so the full run answers the *core* question —
  "does re-querying with the correct bridge surface the hidden answer passage?" — independent of whether we can
  yet *extract* the bridge. The verdict now distinguishes GREEN_LIT / MECHANISM_REAL_EXTRACTION_GAP / D1_DEAD.

## 3. The three reflective questions (BASED research)

### What I'm least confident about
**Whether the decoder's own attention can *extract* the bridge entity at all — and if it can't, whether the
fallback (draft-as-query) preserves D1's novelty.** The smoke says raw top-attended-span extraction fails. The
oracle-bridge arm (running now) will tell us if the *mechanism* is even real. But if the answer is
"mechanism works, extraction doesn't," the natural fix — generate the hop-1 answer and re-query with it — is
**RepoCoder / self-ask by another name**, which thins the "decoder-native, not agentic-RAG" novelty that made
D1 attractive. I am not confident D1 has a defensible novelty story that *also* works end-to-end.

### The biggest thing you're missing right now
**D1's beautiful Stage-A headroom (+0.45) is scale-conditional, and the must-beat bar isn't in the harness.**
Two things: (1) `oracle_answer_only − full = +0.45` is large *because 3B reads MuSiQue@16K at 0.18* — a weak
multi-hop reader. A strong long-context 7B (or a long-context-tuned model) that reads MuSiQue@16K at 0.4–0.5
would shrink that headroom, and the "why use this over just reading the context" question returns. The
pre-registered gate passed at 3B, but the 7B/strong-reader check is deferred ("if borderline"). (2) The
paper-defining comparator is **iterative RAG (IRCoT/self-ask)** — beating single-pass BM25 alone is explicitly
*not* a win — and **IRCoT is not in the harness and not in the wiki**; it needs external sourcing. Neither the
scale check nor the IRCoT bar is de-risked yet.

### What you don't realize
**BASED may be re-running HASTE's collapse-trap one scale up.** HASTE won only where a 1.5B base had collapsed;
D1's headroom exists where a 3B base can't do the multi-hop read. The retrieval-side story (single-pass misses
the bridge hop — R3, measured, real) is sound. The *reader-side* story — is the win a capability or a
"base-can't-read-the-full-context" artifact — is structurally the same open question that bounded every HASTE
win. **Make the 7B/strong-reader check a first-class *early* gate in BASED, and source IRCoT before over-
investing in D1 — otherwise a green-lit D1 at 3B risks the same "loses to a strong reader / just use IRCoT"
rejection HASTE got, discovered late.**

---

## 4. State at retro time
- Stage B full run: **executing (background)**, `paper_results_d1_stageB_musique_3b.json` + `logs/d1_stageB.log`.
  Decisive arm = `MECHANISM_oracle_bridge`. Verdict to be folded into the handoff on completion.
- Commits: `38cf9f7` (repo init) → `688ebf8` (prompt) → `4600897` (ideation) → `d1_frozen_meta` freeze →
  Stage A (`ba6512c`) → Stage B build. Nothing pushed/merged.
- Next: the BASED handoff prompt (`research/HANDOFF_*.md`) for the continuing agent.
