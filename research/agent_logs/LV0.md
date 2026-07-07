# LV0 — LEDGER-V de-risk & pre-registration (2026-07-07)

Agent: LV0. No GPU, no training. Lane: LEDGER-V (verified-executable-ledger METHOD on long video, EC-Bench).

## What I did
1. **Data audit from source** (VoiceGiraffe discipline — pulled the actual data, not the paper's promise):
   - HF `vai-org/EC-Bench` released, non-gated; pulled **all 1699 rows** (IPv4-forced datasets-server).
   - **Link-rot 2.7%** — oEmbed probe of all 150 unique YouTube ids: 146 live, 2×404, 2×401/403.
   - Gold spans on **100%** of items (`clips`, second-level `[H:MM:SS,H:MM:SS]`).
   - Subset = whole benchmark: Enum 858 + Count 841 = **1699** over **150 videos**, 6 balanced cats.
   - **Never-happens = 9/1699 (0.5%)** → no negative-query family (scoped out).
   - **count != #gold-clips in ~48%** → oracle is NOT bracket-counting; extraction wall is two-legged.
   - LVBench-derived videos (raw-video exposure plausible; QA new). License CC-BY-NC-SA-4.0.
2. **Froze the composed video panel A1–A8** (incl. Video-RAG A3, the ASR+caption text-RAG legs A7, and an
   HPP-style programmatic-probe arm A8) + the A5 thinking-VLM eater config + the Qwen3-VL-8B comparator.
3. **Novelty firewall** — source-verified HPP (2606.21734, the closest scoop), Semantic Event Graphs
   (2601.06097), Video-RAG, CoMET-Bench (unreleased). Wrote the what-is-new sentence + parser-trap pre-reg.
4. **Discharged all 8 derisk_MUST_freeze items**; re-estimated P; set status **FROZEN**.
5. **Self red-team + Fable go/no-go** (GO-WITH-CHANGES, P≈0.15) — folded all 3 Fable bar changes before freeze.

## Fable verdict (folded)
GO-WITH-CHANGES, P≈0.15. Changes folded: (1) split LV_P1 → gold-span-restricted **P1b run first** + P1a
coverage; (2) question-level exact **0.60→0.45**; (3) pre-register a **sparse-event stratum (≤2/video)** as the
ledger-vs-HPP(A8) battleground. Likely death = counting-side false-positive compounding (P1b precision).

── HANDOFF FOOTER ─────────────────────────────
STEP: LV0            STATUS: DONE
RAN: no-GPU data audit + panel/bar freeze + novelty firewall + Fable go/no-go for LEDGER-V on EC-Bench.
RESULT: data audit PASSES (released, 2.7% link-rot, 100% gold spans, ~50-65pt source-verified oracle gap).
  Status FROZEN. P(clears §0) = 0.16 (harness 0.18 / Fable 0.15). Key finding: count!=#gold-clips in ~48%
  → oracle = gold-span-restricted VLM (not Python-over-brackets); extraction wall is TWO-legged; never-happens
  family absent (0.5%) → scoped out. PAPER-FEASIBLE: YES (conditional on the P1b gate).
FROZEN-META: research/ledger_v_frozen_meta.json — status FROZEN (git-committed + chmod 444); bars touched:
  ALL discharged; Fable's 3 changes folded PRE-freeze (P1b-first, question-level 0.60→0.45, sparse-event strat).
ARTIFACTS:
  - research/ledger_v_frozen_meta.json — FROZEN bar contract (panel A1-A8, LV_P01/eater/P1b/P1a/RUN, novelty).
  - research/design_notes/ledger_v_derisk_2026-07-07.md — the de-risk writeup (audit table, novelty, red-team, Fable).
  - research/agent_logs/LV0.md — this log.
CPU-TESTS: N/A (no code built in LV0; harness is LV1a).     GPU-RUN-CMD: N/A (LV0 is no-GPU)
SPINE-DELTAS-PROPOSED:
  - F?: EC-Bench data audit — released, self-downloads (2.7% link-rot), 100% gold spans, whole benchmark is
        enum(858)+count(841); count!=#gold-clips in ~48% (a span is a window, not one-per-instance).
  - F?: EC-Bench has NO negative-query family (9/1699 zero-answers) — the "never-happens" LEDGER headline is
        retired on released data; CoMET-Bench (unreleased) is the only substrate with a real negative subset.
  - O?: does a coverage-guaranteed verified ledger (read-once exhaustive) beat programmatic query-driven SEARCH
        (HPP 2606.21734) on SPARSE video events under a composed panel? = LEDGER-V's live open question / battleground.
  - DEC?: LEDGER-V frozen with Fable GO-WITH-CHANGES (P≈0.16); the extraction wall is two-legged; P1b
          (gold-span-restricted within-span recognition) is the ~1-day falsifier run first.
BLOCKERS: none. (Data risk retired; the binding risk is the GPU-gated P1b extraction wall, addressed by LV-P01.)
HANDOFF → LV1a: read this footer + ledger_v_frozen_meta.json (FROZEN) → LV1a_handoff. Build ONLY what LV-P01
  needs: (1) scripts/ecbench_data.py loader (HF vai-org/EC-Bench + YouTube self-download w/ 4-id skiplist
  [Aiem1w_TvaA, CgvJqGxzRfE, NfkaggRL52Y, S8vPx-u9p_A] + span parser + sparse-event≤2 stratum flag);
  (2) scripts/ledger_v.py (open event schema + per-segment extraction [mockable VLM] + read-once coverage +
  Python count/enumerate + scc-style oracle round-trip using GOLD-SPAN-RESTRICTED extraction, NOT bracket-count);
  (3) A5 thinking-VLM eater mock; (4) scripts/ledger_v_verdict.py MECE+ordered tree sha256-pinned to the FROZEN
  meta, ORDER = LV_P01_oracle → LV_P01_eater → LV_P1b(gold-span-restricted, FIRST) → LV_P1a(coverage) → LV_RUN.
  Extraction VLM = Qwen2.5-VL-7B (headline prefers non-LVBench engine); eater = Qwen3-VL-8B thinking. STOP at GPU gate.
NOVELTY-WATCH: HPP (2606.21734, 2026-06-19) is the closest METHOD scoop (programmatic video counting w/
  cluster-merge + VLM-verify; no exhaustive coverage, no EC-Bench, no panel) → included as arm A8, window ≈2-4mo
  and closing. CoMET-Bench (2606.15320) task-superior but UNRELEASED — adopt if it releases.
───────────────────────────────────────────────
