# P0d — PIXLEDGER de-risk & pre-registration (log)

**Agent:** P0d · **Date:** 2026-07-07 · **GPU:** none (Wave A, de-risk only)

## What I did
1. **Data audit** (verified against source, not memory):
   - MMLongBench-Doc cross-page bucket **EXISTS** (353 Qs, 33.7%) but ships evidence at **page-index +
     source-type** granularity — **no within-page bbox/region gold**. Its oracle needs a manual labeling step.
   - LongDocURL (ACL'25, released) **DOES** ship region-level "text-type-bbox triples" + a Numerical-Reasoning
     split (387 Qs) → **re-anchored it as the PRIMARY oracle benchmark** (the oracle is free from its gold
     regions). UniDoc-Bench (HF Salesforce) + DocFinQA (FinQA-derived, native gold-facts→Python oracle) confirmed
     released as secondaries.
   - **55.3% ColBERT/ColPali Recall@10** and **68% Gemini-2.5-Pro evidence-page recall** VERIFIED — both trace to
     **DocLens (2511.11552, Nov 2025)**, a competitor, not the benchmark authors. Recall-wall premise is sound.
2. **Novelty firewall written** (dates verified). Closest prior art re-ranked: **DocLens (Nov'25)** scoops
   "inference-time + long-doc"; **TALENT (Oct'25)** is a dual-VIEW joint-reasoner (not a dual-channel verifier);
   **DocVAL (Nov'25)** is training-time + single-page (clean firewall). Surviving novel core = the
   verification-**gate** + execution + coverage + citations. Crowding is real and dated (~2–3 month window).
3. **Bars ratified/amended + frozen** in `pixledger_frozen_meta.json`; all 4 `derisk_MUST_freeze` items
   discharged (P1 question-level ≥0.80; precision → 0.95; P0 comparator rule; charts out-of-scope confirmed).
4. **Fable go/no-go = GO-WITH-CHANGES, P≈0.10.** Folded all 3 blockers: (A) abstention=WRONG in P3 + the
   floor-arithmetic silent-death check; (B) shared-OCR/reader panel-fairness rule; (C) frozen N≥120-or-pool
   power rule. Self red-team added: LongDocURL oracle is doubly biased (pipeline-extracted gold), the
   correlated-error tension on the 0.80 gate, and the citation-precision metric requirement.
5. **Freeze mechanics:** bars → git commit → chmod 444 → sha256 (below) for the P1b verdict-tree pin.

## Key numbers
- P(clears §0) = **0.10** (range 0.06–0.13; P0d ~0.12, Fable ~0.10). Binding constraint = P1 (SCC gate, ~0.35).
- Floor arithmetic (pre-registered): 0.70 yield × 0.80 question-level = 0.56 delivered → P3 passes **only if the
  run-panel ≤ 0.46** on cross-page numeric. Knife-edge, not an automatic kill (recall wall makes ≤0.46 plausible).

── HANDOFF FOOTER ─────────────────────────────
STEP: P0d            STATUS: DONE
RAN: PIXLEDGER de-risk — data audit (4 datasets vs source) + novelty firewall (5 competitors, dates verified)
  + ratify/amend/freeze P0–P3 + discharge the 4 freeze items + Fable go/no-go (3 blockers folded) + self red-team.
RESULT: PAPER-FEASIBLE: YES (GO-WITH-CHANGES). P(clears §0) ≈ 0.10 (0.06–0.13; not above 0.12). Binding kill = P1
  SCC-gate (per-record precision ≥0.95 AND recall ≥0.90 AND yield ≥0.70 AND question-level ≥0.80), P(clears)~0.35.
  Data audit PASSES with the PRIMARY-benchmark re-anchor (MMLongBench-Doc → LongDocURL; the former lacks bbox gold).
FROZEN-META: research/pixledger_frozen_meta.json — status FROZEN (chmod 444). Bars touched: ALL set from DRAFT +
  amended (precision 0.90→0.95; question-level 0.80; abstention=WRONG; shared-backbone; N≥120-or-pool). sha256 below.
ARTIFACTS:
  - research/pixledger_frozen_meta.json — the READ-ONLY bar contract (FROZEN).
  - research/design_notes/pixledger_derisk_2026-07-07.md — audit + novelty firewall + discharge + red-team.
  - research/agent_logs/P0d.md — this log.
CPU-TESTS: N/A (no code built in P0d)     GPU-RUN-CMD: N/A (Wave A; the P-P01 GPU cmd is authored by P1a)
FROZEN-META-SHA256: 9962656b411b516d56df7e8bdef0814f1cc8de33eaf8a5e0ad31ceab715a2f6d
  (sha256 of research/pixledger_frozen_meta.json AFTER chmod 444 + human ratification. P1b MUST pin THIS value into
  scripts/pixledger_verdict.py; if it recomputes and mismatches, a bar was mutated → self-test MUST fail.)
SPINE-DELTAS-PROPOSED:
  - F?: PIXLEDGER data audit — MMLongBench-Doc cross-page ships page+source-type evidence only (no bbox); LongDocURL
        ships region bbox → it is the viable region-oracle benchmark for cross-page numeric aggregation.
  - F?: The "inference-time verified document extraction" niche is crowding fast (DocLens/TALENT/DocVAL all Oct–Nov
        2025) → PIXLEDGER's exclusive claim narrows to verification-GATE + execution + coverage + citations.
  - O?: Does dual-channel (OCR×VLM) verification lift 7B extraction to ≥0.95 precision / ≥0.80 question-level on real
        report tables, or does it recur the SCC 0.78 wall under execution-amplification? (P1, the binding constraint.)
  - DEC?: Re-anchor PIXLEDGER primary oracle benchmark DRAFT(MMLongBench-Doc) → LongDocURL (region bbox); keep
        MMLongBench-Doc cross-page as generalization headline. **HUMAN-RATIFIED at the Wave-A checkpoint
        (WaveA_human_ratification_2026-07-07 in the meta) — also approved precision 0.90→0.95.**
  - DEC?: **PROGRAM re-weighting (arrived post-footer):** L0 came back BLOCKED-lane (VoiceGiraffe data unreleased)
        and Q0 shares that VG blocker → PIXLEDGER is now flagged (ORCHESTRATION board) as "the only fully-clean
        runnable lane." It is no longer the *contingency* — it is a (co-)lead with C1-TTT. X-CONS to record.
BLOCKERS: NONE. The one Wave-A item (LongDocURL re-anchor) is HUMAN-RATIFIED (resolved). Meta chmod 444, sha256 pinned.
STRATEGIC-NOTE: with both audio lanes VG-data-blocked, PIXLEDGER's cheap gates (P0/P0b/P1a) should run FIRST, not
  merely "in parallel"; the frozen-meta `role`/`handoff` caveat "don't let P1b precede the audio build" is now MOOT
  (no live audio build to precede). Intrinsic P unchanged (~0.10–0.12); strategic weight raised by the audio collapse.
HANDOFF → P1a: read this footer + the FROZEN meta's `handoff_to_P1a`. Build ONLY the LongDocURL region-bbox loader +
  MMLongBench-Doc cross-page loader (+ COUNT the multi-page table-numeric N and take the frozen N≥120-or-pool branch),
  the dual-channel record-GATING verifier (precision/recall/yield instrumented), the Python cross-page aggregation,
  the thinking-VLM-on-full EATER arm (P0b), and the MINIMAL verdict tree pinned to P0/P0b/P1. NOT the 6-arm panel,
  NOT the parser arm. Verify bbox coordinate-frame vs render-DPI before scoring. STOP at the GPU gate; author the
  P-P01 GPU-RUN-CMD.
NOVELTY-WATCH: MONITOR (this lane's window decays fastest): DocScope (2605.08888, "verifiable reasoning for
  trustworthy long-document") and MAGE-RAG (2606.15906, agentic multimodal long-doc RAG) surfaced in the June-2026
  sweep — panel-absorbable and adjacent to the verification framing. A single "inference-time dual-channel
  verification + executable aggregation on long docs vs a composed panel" paper collapses the exclusive window.
───────────────────────────────────────────────
