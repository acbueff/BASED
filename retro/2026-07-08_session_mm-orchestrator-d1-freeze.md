# Retro — BASED-MM orchestrator session (2026-07-08)

Role this session: **orchestrator** for the BASED-MM methods-paper program (D1 COUNTLEDGER first), per
`research/HANDOFF_PROMPT_2026-07-08_MM_ORCHESTRATOR.md`. Model: Opus 4.8. Frame = `retro/RETRO_FRAME.md`.

## 1. What I accomplished this session

- **Stood up the program scaffolding.** Chose a sibling board `research/ORCHESTRATION_MM.md` (reuses the closed
  probe-week `ORCHESTRATION.md` §0/§3/§5 by reference rather than forking it), with rows MM0→MM-XCONS, a Fable
  review-cadence tally, and a spine-id counter note (MM agents only propose deltas; MM-XCONS assigns from
  F7/O5/DEC6, reserving the X-CONS staged block). Recorded `GPU-AUTONOMY: GRANTED` (scoped to the §0 queue) after
  the human granted it; kept `SPINE-INGEST: WITHHELD` / `PUSH: NEVER`.
- **Verified environment reality:** GPU = RTX PRO 6000 Blackwell, 97 GB, FREE (no `.haste_gpu.lock`, HASTE-v3
  not holding it); `ml` env at `/home/andbu/miniconda3/envs/ml/bin/python`; the `ledger_v` harness all present.
- **Ran Phase A (de-risk + freeze D1) to completion:**
  - **MM0 (RESEARCHER)** re-verified every D1 release LIVE (CG-AV-Counting, EC-Bench, UnAV-100, AV-Reasoner
    checkpoint all release-clean; §5 traps still dead). **Caught a bar-critical error:** the AV-Reasoner
    CG-AV-Counting comparator is **Long-Acc 22.30** (on `interface_long_acc.py`), NOT the 35.83 the deep-research
    doc quoted — 35.83 is the easier Ref-Acc. Bar (iii) was frozen against 22.30.
  - **Fable gate #1 (plan adoption)** → ADOPT-WITH-CHANGES (P≈0.12–0.15): 6 MUST-FIX + 5 SHOULD amendments
    (bar iii GAMEABLE as written; decision rule not-MECE). Persisted verbatim to a design note.
  - **MM-D1-FREEZE** authored `countledger_frozen_meta.json` (chmod 444) + the sha256-pinned MECE verdict tree
    `countledger_verdict.py`, encoding every amendment (win = bars ii ∧ iii, i necessary-not-sufficient;
    AV-Reasoner in bar ii's max; matched-config delta-floored bar i; pinned pre-SFT trial set; MECE decision
    rule with the middle band + family-switch composition).
  - **Fable gate #2 (instantiation)** → APPROVE-WITH-CHANGES (R1 family-switch [0.15,0.18] band bug, R2 probe
    constant location, R3 pin-check hardening). **Cross-family gate #2 (gpt-5.3-codex)** → CLEAR-WITH-CHANGES
    (5 bar-text tightenings: pre-specified bootstrap significance, stronger caption+ASR+OCR+LRM + keyframe-
    retrieval panel arms, trial-integrity hashes, comparator-integrity check, HUMAN-band repeat-and-average).
  - **MM-D1-FREEZE-v2** folded all gate-#2 edits and re-froze (meta pin `8f5b28b3…`, probe_pins pin
    `a182180d…`); I repaired the probe-pins hash + a self-test regression myself and verified both pins green.
- **Built Phase B (the decisive zero-train 2×2 probe) harness:** `countledger_probe.py` +
  `countledger_probe_gpu.py`, N=821 EC-Bench count trials pinned (`trial_id_hash c45e3301…`), CPU self-test
  green. Decoupled from bar text (RAW per-cell numbers only) so a repin never invalidates it.
- **Launched the GPU smoke run** (GPU-AUTONOMY, lock held, detached). It **FAILED** on a data-loader bug (see
  §3) — both models loaded fine; the crash is `rows_for_pins()`: pinned item_ids not present in the loaded
  `--run` row set. Released the stale lock. Board + this handoff record the exact failure.
- **Recovered from a mid-session subagent usage-limit death** (the first probe build died with zero artifacts):
  re-dispatched the probe build AND the gate-#2 repin in parallel on `composer-2.5-fast`, both succeeded.
- Committed at every STOP on `master`; nothing pushed; spine untouched; no frozen bar moved after freeze
  (only legitimate same-purpose repins).

## 2. What I learned this session

- **The orchestrator-as-thin-conductor pattern works and is token-efficient.** Keeping my own context to the
  board + the latest footers, and delegating all reading/building/reviewing to role sub-agents, kept me well
  under budget across ~8 dispatched agents + 3 review gates.
- **Cross-family review earns its keep.** The gpt-5.3-codex reviewer independently caught gameability holes the
  Claude chain had passed (significance-test switching, panel under-instantiation, trial-integrity drift) — a
  concrete instance of the retro's all-Claude-loop warning paying off.
- **Two-reviewer batching avoids double repins.** Running Fable#2 + cross-family in parallel and folding both
  into ONE re-freeze was the right call; doing them serially would have cost two chmod/pin cycles.
- **Frozen-meta mechanics have sharp edges:** the chmod-444 meta ended up `root:root` (from the freeze), so a
  repin needs `rm`+rewrite (the dir is user-owned) rather than in-place edit; and the sha256 pin genuinely fails
  closed — every legitimate content change forces a deliberate repin, which is the point.
- **Subagents can die on usage limits mid-build with zero artifacts.** The message bus (footers + committed
  files) is what makes this recoverable; a fresh agent on a cheaper model picked up cleanly.

## 3. What I'm least confident about right now

- **The smoke bug's root cause.** `rows_for_pins()` requires all 821 pinned ids in the loaded rows and raises on
  the count-subset load. I believe it's an id-key / subset mismatch between the `--pin-trials` load path (which
  pinned 821) and the `--run` load path (which loads fewer / differently-keyed rows), possibly compounded by
  `--smoke` not subsetting the pin list. I did NOT fully trace it (session was wrapping up) — the next agent
  should confirm before assuming.
- **Whether N=821 is even right.** The pinned set is the whole count subset by fetchability metadata, but the
  probe-week only ever got N≈47 download-complete at ~50 KB/s. The gap between "pinned by metadata" and
  "actually downloadable in a GPU-day" is unquantified; the manifest_hash is still null pending a real
  download-verify pass. The full run's effective N (and thus every CI) is uncertain.
- **The AV-Reasoner 22.30 number.** MM0 re-verified it against the project page, but bar (iii) is load-bearing
  and I did not personally re-run AV-Reasoner; if that number is stale the whole external-SOTA bar shifts.
- **P≈0.12–0.15.** Both reviewers land here for the full DEC1 win; the OOD-transfer kill risk (AV-Reasoner's own
  reported negative) is real and unmeasured. The probe can still kill the premise cheaply — which is the point of
  running it first.

## 4. Biggest thing I might be missing

- **The probe may be measuring the wrong thing if the loader bug hides a substrate problem.** The `rows_for_pins`
  crash could be a symptom, not the disease: if the `--run` path can only assemble a small subset of the pinned
  821 (download/id reality), then the "pinned trial set" abstraction is partly fictional and the CI story on the
  full run is weaker than the frozen bars assume. Worth a hard look before spending a GPU-day.
- **I may be over-invested in D1's apparatus.** The retro's #1 scar is the apparatus becoming the work. I froze
  bars, built a verdict tree, ran two review gates, and stood up a probe harness — all *before* a single real
  number exists. That ordering is defensible (the plan demands frozen bars before GPU), but the moment the smoke
  bug is fixed, the priority is NUMBERS from the 2×2, not more scaffolding. If the next agent finds itself
  polishing the harness instead of getting the decision-rule inputs, that is the failure mode recurring.
- **The deep-research doc is a prior, not ground truth.** MM0 already found one bar-critical error in it (the
  35.83 vs 22.30 metric). There may be more [PAPER]-tagged numbers in it (Gemini 40.8, human 85, the EC-Bench
  and AV-Reasoner headline claims) that a skeptical eye should re-verify before they anchor the write-up.
