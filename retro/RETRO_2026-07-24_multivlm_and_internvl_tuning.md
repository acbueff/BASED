# RETRO — 2026-07-24 (BASED: Qwen2.5-VL landing → multi-VLM cross-reader study → InternVL DEV-tuning, launched for the trip)

Frame: `retro/RETRO_FRAME.md`. Mandate (human, non-negotiable): submit a METHOD that beats the baselines — **already
MET + sealed out-of-sample** (Qwen3-VL-8B, MMLongBench-Doc: paqkv 0.3957 vs ColQwen2 0.3202, +0.0755, doc-cluster
LB95 +0.0290). Everything this session is ENHANCEMENT / generality work; the sealed pin `paqb_fresh_pin.json` was
never touched (chmod-444 throughout). The human is now traveling and disconnecting; the InternVL tuning experiment +
its documentation are set to run unattended on fenhabbanis.

## 1. What I accomplished
- **Qwen2.5-VL-7B second reader: landed + verified.** Full run 444/444 q, identity PASS (teacher-forced
  `mask_faithful`). Result = a **near-zero TIE** (Δ +0.0074, doc-cluster LB95 [−0.037,+0.049]) — categorically unlike
  InternVL's clean significant negative. Verified GENUINE (my CPU sparse-mask audit + off-meter codex = GENUINE-NULL,
  both caveats favorable/conservative-for-method). Consolidated into the formal doc + memory.
- **Multi-VLM cross-reader study (human-requested) → standalone LaTeX companion** `../BASED-PAQ-paper/paq_cross_reader_generality.tex`
  (separate from the manuscript, compiles clean, ~4pp; all numbers cross-checked EXACT vs the verdict JSONs).
  - **Qwen3-VL-4B: DONE + VERIFIED near-win.** paqkv 0.3640 vs comparator 0.3336 (Δ +0.030, LB95 −0.004); denoises
    above its own full; recovery@answerable 0.869 (best of any 2nd reader). VERIFIED clean: **all 80 docs'
    contexts byte-identical to the sealed 8B** → pure size ablation. The method HOLDS at 4B.
  - **Molmo-7B-D / MiniCPM-V-4.5 / PaliGemma-2: all honest INCOMPATIBLE**, distinct reasons — Molmo (2024 remote-code
    won't load under transformers 5.5.4: tied-weights API drift; mechanism feasible in principle via its 4-D
    `attention_bias`), MiniCPM-V (remote-code processor won't build inputs: `im_start_id` drift; + ~64 tok/page
    degenerate), PaliGemma-2 (~8K Gemma-2 context × fixed 1024 tok/page → can't hold a multi-page doc).
  - **Result = a 4-reader gradient locating the boundary at ARCHITECTURE, not scale:** 8B WIN → 4B NEAR-WIN →
    Qwen2.5-VL TIE → InternVL NEG; the benefit tracks how good the reader's own attention is as a below-page retriever.
- **InternVL3.5-8B DEV-only tuning experiment (human-requested, for the trip): designed, hardened, launched
  unattended.** Pre-registration `research/design_notes/paq_internvl_tune_prereg_2026-07-24.md` (frozen chmod-444,
  **off-meter Sol red-team = ADJUST-FIRST → v2 with ALL BLOCKING fixes**). Integrity: sealed set NEVER read (positive
  DEV allowlist), frozen TUNE(40)/HELDOUT(40) split, immutable C* hash-lock, all results DEV estimates not sealed
  claims. Pre-GPU power analysis (n=40 half-width ~0.063) reframed the design to a **budget–accuracy frontier**
  (descriptive, all 80) + a **paired C*−default-at-same-budget** powered test + noninferiority margins. Harness
  `scripts/paq_internvl_tune.py` built off-meter (codex); **I reviewed it and caught + fixed TWO BLOCKING bugs**
  (`first_last` was additive on short docs → would corrupt the paired test; `lastq_mean` computed last-query-row not
  last-quarter-layers), strengthened the selftest to lock both. GPU smoke clean (228/228 previews, 4 distinct
  scorers). **Launched `--run-all` nohup (resume-safe) + a detached watcher** (`paq_internvl_tune_watch.sh`, PPID 1,
  own session) that regenerates a human-readable SUMMARY and produces the final documentation autonomously when the
  run finishes — so the experiment AND its write-up complete while I'm disconnected (given fenhabbanis stays powered).
  **Early frontier (427/444 q, near-complete) already answers the core question:** InternVL's 5% underperformance is
  largely a BUDGET effect — the gap to its comparator closes monotonically (Δ −0.066 @5% → −0.006 @30%) and by ~20%
  the method matches its own full context (Δ +0.005), though it never turns significantly positive.

## 2. What I learned
- **Practical portability is a real, separate barrier from mechanistic portability.** 2024/2025 remote-code VLMs
  (Molmo, MiniCPM-V) simply don't run under the pinned transformers 5.5.4 (tied-weights + tokenizer API drift), and a
  prefix-LM/short-context model (PaliGemma-2) can't even represent a multi-page doc. The method's deployment envelope
  needs a version-current native implementation + enough context + a dynamic per-page token budget — only the Qwen-VL
  family + InternVL3.5 met all of these among readers tried.
- **InternVL's below-page underperformance at 5% is mostly a capacity/recall artifact, not a fundamental attention
  failure.** More budget closes the within-reader gap. This nuances (does not overturn) the earlier "reader-specific"
  reading: InternVL's attention is a *weaker* below-page retriever (needs ~4× budget to break even), not a *broken* one.
- **Power discipline matters more than I first budgeted.** With only 80 DEV docs, an n=40 heldout can't detect
  "matching" as a win (half-width ~6pp). Sol's review turned a naive LB95>0 test into a defensible design (descriptive
  frontier on all 80 + low-variance paired contrasts + noninferiority). The pre-GPU power analysis was worth the hour.
- **Off-meter codex needs a correctness leash, every time.** It produced good, on-spec scaffolding fast, but embedded
  two subtle spec deviations (additive boundary budget; wrong scorer definition). Reviewing the correctness-critical
  functions against the FROZEN pre-reg — not just running the selftest it wrote — caught both.
- **Identity-audit-first + read-the-numbers keeps paying off:** the Qwen3-VL-4B "byte-identical ctx to the 8B" check
  turned a possible budget-confound worry into a clean size-ablation proof in one query.

## 3. What I am least confident about
- **Whether the scorer/aggregation/boundary tuning helps BEYOND budget (Q2).** The frontier suggests budget is the
  whole story, so the tuned C* may just be "more budget" with no read-out gain — the paired HELDOUT `C*−default`
  contrast (not yet computed) decides it, and I have not seen it.
- **Whether "matches comparator/full at ~20%" survives as the final all-80 number** (currently 427/444 q; almost
  certainly yes, but not final) and how the tune+heldout stages land.
- **Whether fenhabbanis stays powered on for the trip.** The entire automation (experiment + watcher documentation)
  depends on it — a nohup job cannot run on a machine that is off. If "the comp is off" meant the server, nothing runs.
- **The scientific WEIGHT of a noninferiority-at-4×-budget result.** "InternVL PAQ-KV matches its comparator at ~20%
  selection" is honest but weak — it is not a win, and a skeptic could read it as "the method needs far more budget on
  a weaker reader," which cuts against the efficiency framing.

## 4. Biggest thing the human is missing
**The InternVL tuning does NOT convert the cross-family negative into a positive — and it must not be presented as if
it does.** What the frontier shows is *noninferiority at ~4× the budget*: InternVL reader-own PAQ-KV needs ~20%
selection to break even with its comparator and its own full context, and it never significantly *beats* the comparator
at any budget tested. So the honest headline is a nuance, not a reversal: **"the 5% gap on InternVL is a recall/budget
effect (it closes with budget), because InternVL's own attention is a weaker below-page retriever than Qwen3-VL's" —
which STRENGTHENS the mechanistic story rather than blunting the single-reader limitation.** Three riders the human
should hold: (a) every number from this experiment is a DEV-heldout estimate, NOT a sealed/mandate claim — a sealed
confirmation remains the untouched one-touch and should only be spent if a result clearly warrants it; (b) the whole
unattended run depends on fenhabbanis staying powered on; (c) if the tune stage shows no gain beyond budget (likely),
the honest write-up is "budget, not a smarter scorer, closes the gap" — which is a clean negative on the
scorer-tuning question and should be reported as such, not buried.

*State: sealed pin + all frozen metas chmod-444 UNTOUCHED. InternVL tuning `--run-all` (pid `research/paq_internvl_tune_runall.pid`)
+ detached watcher RUNNING; on completion the watcher writes `research/paq_internvl_tune_SUMMARY.md` (+ `_snippet.tex`)
and `paq_internvl_tune_watch.DONE`. Cross-reader study COMPLETE (`paq_cross_reader_generality.tex`). Memory NEWEST-49/50/51.
Commit + push HELD pending the human. Economy honored (off-meter codex/Sol NON-MAX).*
