# SCC cheap-kill ladder — RESULT: survives all kills, but zero-train extraction is the wall (LoRA likely load-bearing)

*Engineer/researcher, 2026-07-06 (Opus 4.8). GPU ladder run per `scc_gate_frozen_meta.json` (human GPU sign-off
given). Judge-FREE (BASED structured co-primary metric, `scc_core.score_structured`). Qwen2.5-7B-Instruct,
Loong Set1, native 32K window, flock held, IPv4. STAGED — not ingested. Candidate spine id F1/O2/DEC3.*

---

## Bottom line

The cheap-kill ladder **does NOT kill SCC** — every hard-kill rung passes and the core thesis holds: on exhaustive
multi-doc Loong tasks, full-context is walled at ~0.35 (and can't even read 55% of items), while a perfect
(oracle) record table + Python aggregation reaches **1.00** → **the wall is NOT aggregation/composition**. BUT the
extraction smoke lands exactly on Fable's predicted failure mode: **zero-train 7-8B extraction ≈ the full-context
floor (0.38 vs 0.35), with TYPING (0.41) the binding constraint** — so zero-train SCC captures ~0 of the ~0.65
oracle headroom. **SCC is alive but the zero-train recipe is weak; the extraction-LoRA is now the load-bearing
question** (Fable priced this leg at lifting odds from ~20-25% to ~35-40%). This is a clean, honest FORK for the
human — fund the LoRA build, or stop with a strong mechanistic boundary result.

## The numbers (all judge-free structured F1, 0-1)

| rung | metric | result | threshold | verdict |
|---|---|---|---|---|
| **3a stale-wall** | Qwen full-context, Set1 in-window (n=68) | **0.348** (L2 0.219 n30 / L3 0.366 n33 / L4 1.0 n5) | KILL if >0.65 | **PASS** (wall holds) |
| — feasibility | items exceeding the 32K window | **82 / 150** excluded | — | full-context can't read 55% of Set1 |
| **2 oracle-table** | gold records → Python agg → answer | **1.00** (all levels) | ≥0.95 & ≫full | **PASS** (aggregation not the wall) |
| **3b contamination** | closed-book (no docs) | **0.012** | ≪ full | **PASS** (no memorization) |
| **3c extraction smoke** | zero-shot per-doc extract → verify → agg (n=20) | recall **0.516**, typing **0.406**, verify-pass **0.470**, **end-task 0.383** | recall KILL if <0.5 | **MARGINAL** (clears recall barely; no zero-train win) |

**L4=1.0 caveat:** only n=5 short L4-paper chains fit the 32K window (the ≥35K ones were excluded); a 2-3 node
chain in-window is trivially solved by full-context — NOT evidence the wall is stale. The exhaustive-task floor is
the L2/L3 number (0.22 / 0.37).

## The mechanistic story (the real finding, publishable either way)

The decomposed mechanism check separates the three failure modes cleanly:

1. **Aggregation is NOT the wall.** Oracle-table = 1.00 on GPU (CPU round-trip 1059/1063 = 99.6%). Given a
   correct typed record table, Python reproduces the gold answer. Fable's crux (does Python bypass the
   composition wall?) resolves **YES** at the aggregation step.
2. **The wall is EXTRACTION, and specifically TYPING.** For classify/compare tasks (L2/L3) SCC's read-once
   coverage guarantee makes record RECALL near-trivial where docs fit (L3-legal recall = 1.0) — every document
   is visited, so nothing is silently skipped (this actually REFUTES Fable's "silent-skip recall kill" for
   per-doc classify tasks; the coverage guarantee is a genuine accuracy mechanism there). Instead the binding
   constraint is **typing accuracy 0.41** (does the 7-8B assign the right category/attribute to each doc?) and
   **verbatim verification pass-rate 0.47** (can it quote an exact supporting span?). Both are weak zero-shot.
3. **The headroom is huge but uncaptured zero-train.** oracle 1.00 − full 0.35 ≈ **+0.65** available; zero-shot
   extraction converts it to ~0 (end-task 0.38 ≈ full 0.35). The extraction-LoRA's entire job is to lift
   typing+verify enough to convert that headroom into a panel-beating win.

## Where this lands on the frozen verdict tree

- Gates 1 (WALL not stale), 2 (not contaminated), 3 (CRUX/oracle) → **PASS**.
- Gate 4 (PANEL_WIN) — **not yet run** (the retrieval panel BM25/dense/rerank/IRCoT + the RAH-faithful R0 arm
  are the FULL gate, licensed only now). But the zero-train end-task (0.38 ≈ full 0.35) makes a zero-train
  panel win implausible → running the full 8-arm gate zero-train is not worth the GPU without first fixing
  extraction.
- Mechanism legs: record_recall 0.52 and typing 0.41 are BOTH below their bars (0.85 / 0.90) → this is the
  frozen meta's **LoRA-license precondition** (below end-task, extraction is the binding constraint), with the
  nuance that typing (not recall) is the primary target for a classify/compare LoRA.

## Honest caveats on the extraction smoke (it is a SMOKE, n=20, crude)

- Per-doc single 160-token extraction, **no reject+re-extract loop** (the frozen SCC spec has one; it would lift
  verify-pass and, via re-prompting, typing). The 0.47 verify-pass is partly a strict normalized-substring match
  + no-retry artifact, not purely model failure.
- L3-classify used the gold's own category set as a closed set (generous); L2 target-attribute parsed by a
  coarse regex (pessimistic). Paper/financial recall is depressed because "neither" records are dropped.
- So 3c is **INDETERMINATE-leaning-weak**, not a hard negative. The cheapest next step to firm it up is a
  better zero-train extraction harness (re-extract loop + relaxed verify) BEFORE committing to the LoRA — a
  ~0.5 GPU-day iteration, consistent with "cheapest decisive gate first."

## The fork for the human

1. **Fund the extraction-LoRA path** (Fable's ~35-40% odds): first a ~0.5 GPU-day zero-train harness improvement
   (re-extract loop) to firm up 3c; if typing/verify lift materially, run the full 8-arm gate zero-train; else
   train a small extraction-LoRA (few GPU-days, pre-register its own clean diff-in-diff vs generic long-SFT) and
   re-gate. The win, if it comes, is real (oracle shows +0.65 headroom that is NOT retrieval-capturable).
2. **Stop with the boundary result** ("The Panel Is the Ceiling" + this mechanistic decomposition): full-context
   walled at 0.35 and infeasible on 55% of items; aggregation is trivially solvable given records; the residual
   is a 7-8B *extraction/typing* wall — a clean, novel demarcation. Weaker than a methods win (fails DEC1's
   hard rule) but publishable and honest.

Engineer lean: **option 1's cheap first step** (the re-extract harness improvement) is low-cost and decisive
between "extraction is fixable → methods paper" and "extraction is the wall → boundary paper" — run it before
the LoRA commitment.

## Artifacts
- Harness: `scripts/eval_scc_ladder.py` (+ `scc_data.py`, `scc_extract.py`, `scc_core.py`, `scc_verdict.py`).
- Results: `paper_results_scc_ladder_floor.json`, `paper_results_scc_ladder_extract.json` (+ audit jsonls in
  scratchpad). Meta: `scc_gate_frozen_meta.json`. Fable review: `research/reviews/scc_verdict_gate_review_2026-07-06__fable.md`.
- Loong: data/loong.jsonl + doc.zip (MozerWang/Loong), assembled per source (`scc_data.py`).
