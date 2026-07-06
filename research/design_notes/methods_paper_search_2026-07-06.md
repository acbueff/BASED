# BASED deep methods-paper search — verdict: the panel is (almost certainly) the ceiling; one live shot (SCC)

*Engineer/researcher synthesis, 2026-07-06 (Opus 4.8), autonomy grant. Two independent deep searches: Fable
analytical ideation (8 directions) + a web-grounded workflow `wf_8ec54443` (5 paradigms → 3 rankings →
adversarial red-team, 9/9 agents). All method claims `[EXT — spot-verify]`. STAGED — not ingested.*

---

## Bottom line

**Both deep searches converge: no surveyed paradigm yields a buildable method that beats the FULL panel
(BM25 + dense + cross-encoder reranker + IRCoT + a THINKING reader on full) on a working base — the modal,
best-supported outcome is a BOUNDARY paper. But it is a STRONG, novel boundary paper ("the panel is the
ceiling"), and there is exactly ONE live methods shot left — Streaming Context Compilation (SCC) on
exhaustive-evidence tasks — whose survival hinges on two things verifiable WITHOUT a GPU.**

The recurring structural reason, found independently across every paradigm: **every published "beats-full"
long-context result beats only *vanilla* full-context or *weak/single-pass* RAG-IRCoT — never a thinking
reader on full AND a reranker AND IRCoT simultaneously — and the residual above that panel is
reasoning/COMPOSITION (a reader wall), not retrieval.**

---

## §1 — The workflow verdict: NO_WIN across all 5 paradigms `[EXT]`

| paradigm | strongest published | verdict |
|---|---|---|
| **inference-time adaptation** (TTT-NTP, EASE-TTT, PASTA, CAD, Cartridges) | beats *vanilla* full by +3–6 | FAIL — never vs reranker/IRCoT/thinking; gains = what a thinking reader+IRCoT already give; a 2026 audit calls TTT long-ctx gains proxy-metric artifacts; crowded |
| **targeted-training** (Search-R1/R1-Searcher/s3; QwenLong-L1) | R1-Searcher HotpotQA .75; QwenLong-L1-32B ~Claude-3.7-thinking | FAIL — the two regimes DON'T OVERLAP (agentic-search beats IRCoT but not thinking-full; QwenLong-L1 beats thinking-full but is a 32B RL reproduction); EXTREMELY crowded (20+ papers) |
| **adapter-architecture** (LLoCO, Activation-Beacon, ICAE, H2O/SnapKV) | LLoCO beats truncated Llama-2-7B | FAIL 4/5 — the ceiling IS full attention (a panel member); value prop is EFFICIENCY not accuracy; saturated |
| **cheaper-than-IRCoT** (RL search-agents, self-ask, FLARE) | Search-R1 beats IRCoT robustly | FAIL — beats IRCoT but NOT a thinking reader on full; dedicated survey + 20+ methods = saturated |
| **frontier-2026** (Cartridges context-distillation) | matches ICL at 38.6× less memory | FAIL mainline — MATCHES (not beats) ICL; owned by Stanford Hazy Research; crowded |

**Red-team verdict = `NO_WIN_BOUNDARY_PAPER`.** Best candidate (Cartridges-style distillation) is owned prior
art and only matches ICL; its blocker generalizes: *the residual above the panel is composition/synthesis even
with perfect retrieval* (reasoning-model gain over one-shot gold only ~9.67pp `[EXT WebDetective 2510.05137]`).

## §2 — Fable's one live methods shot: Streaming Context Compilation (SCC)

Fable independently reached the same "boundary is modal" conclusion but identified ONE structural exception:
**exhaustive-evidence tasks** (count / list-all / compare-across-all-docs / latest-state) — the one region
where oracle ≫ panel holds *by construction*: retrieval is recall-walled *by definition* (top-k can't be
exhaustive; IRCoT retrieves only what it thinks to ask), and single-pass/thinking readers are attention-walled
(RULER-CWE-hard <1%). **SCC** = stream the full context in chunks → emit typed records with **verbatim spans
machine-checked against the source** (zero LLM-judging) → execute the aggregation **in Python** over the table
→ answer with citations. The one thing no panel member can do — *guarantee every token was read exactly once*
+ *aggregate in a program, not in attention* — is the method. Fable's odds: **~25–35%**; boundary still modal.

**SCC's survival hinges on TWO things — both verifiable WITHOUT a GPU:**
1. **Crowding (the mortal risk, and the workflow's strongest counter):** the exhaustive-evidence + agentic-
   chunk-reading lane is crowded — Chain-of-Agents, StructRAG, MemWalker, and **RAH won OOLONG at 81–90%**
   `[EXT]`. Does any of them already combine SCC's distinctives (verbatim-offset machine-verified records +
   coverage guarantee + *executable* aggregation + a substitution-audited extraction head)? **Literature check,
   ~1 hr, no GPU.** If yes → SCC dies as prior art → boundary paper.
2. **The composition-wall (the workflow's blocker vs Fable's counter):** the workflow says the residual above
   the panel is *reasoning/composition*, so any method's final composer is still the reader. Fable's SCC counter:
   the aggregation is done in **Python** (a program counts/compares perfectly given the record table), so the
   composition wall is *bypassed* — the residual becomes per-record *extraction* fidelity, which is what the
   zero-train compound-fidelity gate measures. **This is the crux the two searches disagree on**, and it's
   exactly what the SCC gate tests: does executable aggregation over machine-verified records beat the panel,
   or does the residual re-appear as extraction/composition failure?

**SCC's cheap gate (zero-train, ~1–2 GPU-days, only if it survives the §2.1 literature check):** on Loong
(multi-doc all-docs-needed QA) + DocFinQA, run the FULL panel + zero-train SCC on the same items. Bar: SCC ≥
max(panel) + 15 abs AND ≥ 1.5× max(panel), per-record recall ≥ 0.85 as the mechanism check. **Pre-check
`[EXT]`: if frontier full-context already >70% on the comparison subtasks, the wall is stale → SCC dies at
zero cost.**

## §3 — The strong, novel BOUNDARY paper (the modal outcome, and worth having)

If SCC dies (or before/independent of it), BASED has a **genuinely strong, novel demarcation paper** — far
stronger than HASTE's "our method loses":

**Title/claim: "The Panel Is the Ceiling."** *Across every long-context method paradigm (selection,
reader-training, inference-time adaptation, targeted RL, adapter-architecture, agentic scaffolds, context
distillation), every published "beats full-context" result beats only vanilla-full or weak single-pass
RAG/IRCoT — never a thinking reader on full + a reranker + IRCoT simultaneously — because each method's
mechanism (lost-in-the-middle mitigation, staged decomposition, compression) is exactly what a thinking reader
+ decomposition + iteration already deliver; the residual above the panel is reasoning/COMPOSITION, a reader
wall no retrieval-or-selection method touches.** BASED's own measured spine is the backbone: the WALL (F41/O13),
the recall wall + coverage cap, selection-hurts-a-thinking-reader (−0.12), prompting-recovers-half (+0.11),
the generic-reader-training result (FILM diff-in-diff ≈0), the answer-attention mechanistic figure (+0.145),
and the metric-invalidity methodology. Contribution = a field-level demarcation + a mechanistic account +
the rigorous panel (incl. thinking-full) that the literature *systematically omits*.

## §4 — Honest caveats + validation owed
- **The boundary thesis + SCC crowding are `[EXT]` syntheses of ~40 papers — spot-verify the load-bearing few**
  before ingest: (a) does ANY published method run the full panel incl. a thinking reader (the thesis)? (b) do
  CoA/StructRAG/RAH already do verbatim-verified-records + executable aggregation (SCC's crowding)? (c) Loong/
  DocFinQA existence + scoring + current frontier scores (SCC's wall-staleness pre-check).
- **SCC honest odds ~25–35% (Fable); the workflow's crowding + composition findings pull it lower.** The
  boundary paper is the modal outcome of BOTH searches.
- The **Axis-2 kill-test** (Track 1, analysis-grade, ~0.35–0.45) is a separate, cheaper probe that ALSO points
  to the boundary paper (its non-lexical "attention sees what embeddings can't" is one more panel-member-fails
  datum for §3).

## §5 — The decision (human)
(a) **Verify + (if it survives) gate SCC** — the last live methods shot; the verification is ~1 hr no-GPU, the
gate ~1–2 GPU-days. (b) **Commit the strong boundary paper now** ("The Panel Is the Ceiling"). (c) **Both** —
cheap SCC literature-verification in parallel with scoping the boundary paper (recommended: the verification is
nearly free and either kills SCC cleanly or upgrades the boundary paper into a boundary+method paper).

## Provenance
Fable deep ideation (8 directions, SCC top, ~25–35%). Workflow `wf_8ec54443` (5 paradigms/3 rankings/redteam,
NO_WIN_BOUNDARY_PAPER). Key `[EXT]`: Search-R1 2503.09516, R1-Searcher 2503.05592, s3 2505.14146, QwenLong-L1
2505.17667, Cartridges 2506.06266, LLoCO 2404.07979, TTT-NTP 2606.21803, EASE-TTT 2606.06906, RAH-on-OOLONG,
Loong/DocFinQA (verify). `[OURS]`: the full BASED spine (G0/G0.5/FILM, F41/O13, MuSiQue closure). Next-free ids
F1/O2/DEC3.
