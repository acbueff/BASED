# T1a — MINIMAL C1-TTT probe harness (CPU-first) — log

**Agent:** T1a · **Date:** 2026-07-07 · **GPU:** none (CPU build + self-tests; STOP at the GPU gate)
**Precondition:** T0 PAPER-FEASIBLE: YES (read `agent_logs/T0.md` footer) · frozen-meta sha256 verified
`94d5d236b37d2588b7e65cd47b71a2169936dde3263e96a6c4d2a79270a73a67` (chmod 444, git 15f9bd6).

## What I built (what T-P01 needs; NOT the F22 variant — that is T-RUN)

All under `scripts/`, torch-free where possible so the loaders + verdict tree import on a network-free CPU
box; the one torch piece (the adaptation inner loop) is exercised by a real tiny CPU model in the tests and
flagged for the GPU run.

1. **`c1_ttt_verdict.py`** — the T-P01 cheap-kill LADDER: MECE, ORDERED (first-fail terminal), **sha256-pinned
   to the frozen meta** (fail-closed per ORCHESTRATION §0 rule d). Gates, in order:
   `PRE1 panel-ceiling` (FREE, Fable c1: max(panel) > 0.55 → KILL before GPU; 0.50–0.55 → HUMAN) →
   `PRE2 EASE-ablation` (FREE, Fable c2: evidence-supervision ≤ 2pp over query-only → HUMAN) →
   `REP replication-gate` (Fable e1: |qTTT LBv2 − published| > 2pp → REPLICATION_FAILED, a negative is not a
   boundary) → `EAT eater` (qTTT must beat the FLOP-matched thinking arm, else KILL the whole lane) →
   `WQ wrong-query` (shuffled query must NOT clear +0.05, else not query-driven → KILL) →
   `OOL headroom` (qTTT − max(panel) ≥ +0.05 AND paired McNemar p<0.05, else KILL) →
   `MUS no-harm` (MuSiQue ≥ max(panel) − 0.02, else KILL) →
   `ORC oracle-ceiling` (gold-span TTT ≥ max(panel)+0.05, else KILL the F22 build — Fable e2 diff-in-diff) →
   `SURVIVED` (unblock T-RUN). Self-test enumerates every terminal + band edge + strict ordering.
2. **`c1_oolong_data.py`** — OOLONG-synth loader + **the official synth scorer ported VERBATIM from source**
   (github.com/abertsch72/oolong @ main, `src/eval/{eval_script_batched,eval_helpers}.py`; schema audited
   2026-07-07): HF `oolongbench/oolong-synth[test]`, fields `context_window_text` / `_with_labels` /
   `answer` (stringified list) / `answer_type` / `question`; scorer = str-EM + frequency-phrase + **NUMERIC
   0.75^|d| partial credit** + DATE-equality. On-load schema fail-closed. Plus the **MuSiQue-2hop (O13)**
   loader (`dgslibisey/MuSiQue`, mirrors `r3_recall_prepilot.load_musique_2hop`) + substring-EM. Deterministic
   pre-draw + a `--draw` manifest writer (controls[4]: pre-drawn, logged ids before any run).
3. **`c1_ttt_arm.py`** — the qTTT recipe FROZEN as constants (q_proj-only grads, AdamW wd=0.01, k=128, N=32,
   LR sweep {3e-4..3e-7}); `flop_matched_think_tokens = 2·N·k = 8192`; the query-proj param selector +
   `freeze_all_but_query_proj`; the **wrong/shuffled-query control**; the **held-out dev/test split** (no
   leak) + `pick_best_lr` (dev-argmax, smallest-LR tie-break); the **oracle-span** target contract; and
   `qttt_adapt` — the per-query GPU inner loop (AdamW on q_proj only, N steps, per-query restore). ⚠ the
   default `query_conditioned_nll_loss` is a faithful-but-UNVERIFIED stand-in — T-P01 MUST align it to
   arXiv:2512.13898 §3.3 and PASS the replication gate before a negative counts.
4. **`c1_panel.py`** — the composed PANEL arms (BM25 pure/lexical; dense/reranker/IRCoT via injected model
   callables; full; FLOP-matched thinking eater), the shared score→select→read path, and the PURE readout:
   exact McNemar (binarized) + seeded paired bootstrap (continuous, OOLONG partial-credit) + panel-max +
   `assemble_verdict_input` → the dict the verdict tree eats.
5. **`eval_c1_ttt.py`** — the T-P01 driver. `--smoke` runs the FULL pipeline on CPU with mock models (proves
   loaders→arms→scoring→readout→verdict wiring; walks the SURVIVED path); `--gpu` is the real run, GPU-gated
   (`--i-hold-the-gpu-lock`) and refuses if the frozen-meta pin is broken. `build_real_arms` wires bm25/dense/
   full/thinking + readout and raises a LOUD, precise TODO for the 3 source-dependent pieces the meta defers
   to T-P01 (qTTT §3.3 loss + replication gate; IRCoT loop; oracle gold_span_text from `_with_labels`).
6. **`test_c1_ttt.py`** — 11 CPU test groups.

## No bar moved
The verdict tree MIRRORS the frozen bars as constants and is sha256-pinned; `--check-pin` = MATCH. Any bar
mutation fails the self-test. I did not edit the frozen meta.

## FLOP-matching protocol (FROZEN — pre-committed, no post-hoc tuning)
`T_think = 2·N·k`, with `N=32`, `k=128` ⇒ `T_think = 8192` reasoning tokens for the thinking eater. Report
BOTH equal-N (same #gradient steps) and equal-FLOP (thinking gets T_think tokens). N is NOT tuned to win.
LR swept on the **held-out dev split ONLY**; frozen for the T-P01 test items.

── HANDOFF FOOTER ─────────────────────────────
STEP: T1a            STATUS: DONE
RAN: CPU build + self-tests only (no GPU). Ported the OOLONG-synth scorer from source; built loaders, panel arms, the qTTT arm + oracle-span + controls, the T-P01 driver, and the sha256-pinned verdict tree.
RESULT: 6 scripts, CPU tests GREEN (11 groups in `ml` env incl. a real torch q_proj-only adaptation loop; 10 under bare python3 with a graceful torch skip). `eval_c1_ttt.py --smoke` walks loaders→arms→readout→verdict end-to-end to a SURVIVED leaf. No verdict-tree LEAF reached on real data (that is T-P01). Frozen-meta pin MATCHES.
FROZEN-META: research/c1_ttt_frozen_meta.json — status FROZEN; bars touched: NONE (mirrored + sha256-pinned into c1_ttt_verdict.py).
ARTIFACTS:
  - scripts/c1_ttt_verdict.py — MECE+ordered T-P01 kill ladder; sha256-pinned to the frozen meta; self-tested.
  - scripts/c1_oolong_data.py — OOLONG-synth loader + official scorer (ported from source) + MuSiQue-O13 loader + pre-draw manifest.
  - scripts/c1_ttt_arm.py — qTTT recipe constants + q_proj-only adaptation loop + oracle-span + wrong-query + held-out LR sweep + FLOP-match.
  - scripts/c1_panel.py — composed panel arms (bm25 pure; dense/reranker/ircot/full/thinking injected) + paired McNemar/bootstrap readout + verdict-input assembly.
  - scripts/eval_c1_ttt.py — T-P01 driver: --smoke (CPU wiring proof) + --gpu (real run, GPU-gated).
  - scripts/test_c1_ttt.py — 11 CPU test groups.
  - research/agent_logs/T1a.md — this log.
CPU-TESTS: 11 groups PASS in `ml` env (10 + torch loop); 10 PASS on bare python3 (torch loop skipped). 0 fail.
GPU-RUN-CMD (T-P01; --smoke FIRST; rig = fenhabbanis, `ml` env, IPv4, hold .haste_gpu.lock, detached+poll):
  # 0) pin check + CPU smoke (no GPU, no network needed for smoke):
  python scripts/c1_ttt_verdict.py --check-pin
  python scripts/eval_c1_ttt.py --smoke
  # 1) draw + LOG the pre-registered ids (network, CPU) — do this ONCE, commit the manifest:
  python scripts/c1_oolong_data.py --draw --n-oolong 100 --n-musique 100 --max-ctx 131072 --seed 42 \
      --manifest c1_ttt_drawn_ids.json
  # 2) BEFORE the real run, T-P01 completes build_real_arms (3 flagged pieces) AND passes the replication
  #    gate: reproduce published qTTT LongBench-v2 within 2pp (Fable e1) — else a negative is not a boundary.
  # 3) real T-P01 run (GPU; hold the lock; check HASTE-v3 isn't holding .haste_gpu.lock first):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_c1_ttt.py --gpu --i-hold-the-gpu-lock \
      --manifest c1_ttt_drawn_ids.json --base-model Qwen/Qwen3-8B --out paper_results_c1_ttt_tp01.json
  # 4) emit the verdict from the assembled verdict-input:
  python scripts/c1_ttt_verdict.py --results <verdict_input.json>   # (driver writes it alongside --out)
FLOP-MATCHING (FROZEN): T_think = 2*N*k, N=32, k=128 => 8192 thinking tokens; report equal-N + equal-FLOP; no post-hoc N tuning; LR swept on held-out dev ONLY.
SPINE-DELTAS-PROPOSED:
  - F?: OOLONG-synth official scorer is NUMERIC-partial-credit (0.75^|gold-pred|), NOT pure EM — the +0.05 headroom bar is over a partial-credit metric; the paired test uses exact McNemar on the score==1.0 binarization AND reports a continuous paired bootstrap. (harness fact for T-P01/X-CONS)
  - O?: does the qTTT re-implementation (no public code) reproduce published LongBench-v2 within 2pp? The whole T-P01 kill hinges on this gate (Fable e1) and is the first thing T-P01 must clear.
  - DEC?: C1-TTT T-P01 harness is CPU-first-green + GPU-gated; the F22 evidence-aligned variant is NOT built until T-P01 SURVIVES (oracle-span ceiling must also clear, else the F22 build is dead on arrival).
BLOCKERS: none blocking T-P01 build-completion. GPU is human-gated (STOP at the gate). Three GPU-arm pieces are deferred to T-P01 by the meta (qTTT §3.3 loss + replication gate; IRCoT loop; oracle gold_span_text parser) and fail LOUD in build_real_arms until wired.
HANDOFF → T-P01: read this footer + c1_ttt_frozen_meta.json (FROZEN). Run the pin-check + `--smoke` FIRST. Draw+commit the id manifest. Complete build_real_arms (the 3 flagged pieces) and PASS the LongBench-v2 replication gate BEFORE the real run — a negative without replication reads as failed replication, not a boundary. Then the GPU run + `c1_ttt_verdict.py --results`. First-fail terminal: PRE1 panel-ceiling can still KILL for free at run-start (if max(panel) on OOLONG > 0.55).
NOVELTY-WATCH: no new scoop found in this session (I did not re-run the last-30-day sweep; T0's estimate stands: evidence-aligned-TTT window ~1–3 months, tightening — EASE-TTT/TTT-NTP/RAH all June 2026). T-P01 should re-check at run-start.
───────────────────────────────────────────────
