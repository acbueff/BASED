# Retro — BASED-MM orchestrator session (2026-07-08 → 07-10): the D1 zero-train 2×2 probe

Role: **orchestrator + primary engineer** for the BASED-MM methods-paper program (D1 COUNTLEDGER),
continuing `research/HANDOFF_PROMPT_2026-07-08_MM_ORCHESTRATOR_v2.md`. Model: Opus 4.8. Frame =
`retro/RETRO_FRAME.md`. This is the "fix the probe → run it → Fable gate #3" leg.

## 1. What I accomplished this session

- **Root-caused + fixed the smoke bug — and it was NOT what the last handoff assumed.** The prior session
  hypothesized a loader / id-key mismatch between the `--pin-trials` and `--run` paths. The real cause was a
  **double-filter**: `main()` under `--run --smoke` filtered rows to the pinned 821, sliced `rows[:2]`, then
  passed the FULL pins to `run_probe()`, which called `rows_for_pins()` *again* on the 2 sliced rows → 819
  "missing". The full-set filter succeeds; only the smoke re-filter failed. Reproduced on the CPU fixture
  before touching the fix (`subset_pins()` + `--smoke-k`).
- **Confirmed the environment reality:** `nvidia-smi` "driver failed" was the Cursor sandbox blocking the
  `/dev/nvidia*` nodes, not a dead GPU — the RTX PRO 6000 (97 GB) was healthy/free the whole time. GPU
  commands need to run outside the sandbox.
- **Made the harness produce an interpretable result, not just a number:** single-pass `run_cell` (was a
  redundant 2× GPU inference pass), and additive **effective-N / download-coverage** accounting so the RAW
  metrics could later be read on the download-complete subset. Opus-4.6 review (CLEAR-WITH-CHANGES) folded
  (fixed a stale `subset_pins` `artifact_sha256`).
- **Measured real download throughput before committing** (5/6 sections OK, ~17.6 s/section) — the retro's
  "~50 KB/s / 47-per-week" was a transient bad period; the box is ~200× faster now.
- **First full 821 run STALLED at ~41 h** — dead-video download timeouts (600 s × 3 per unreachable span) +
  a GPU-memory ratchet toward OOM (34→77 GB), with no checkpoint. Killed on a human DEC (the 2107 downloaded
  sections were preserved).
- **Rebuilt the harness resilient** — per-video dead-skip, fail-fast downloads (`LEDGER_V_DL_TIMEOUT/RETRIES`),
  `torch.cuda.empty_cache()` between rows, **per-cell atomic checkpoint + auto-resume**, and a resume-proof
  `cache_coverage()`. GPU smoke k=4 green; relaunched; **finished clean in ~6 h** (no stall, no OOM, GPU
  freed to 175 MiB).
- **Scored the probe.** Effective N = **505 download-complete / 310 undownloadable** (of 821). Canonical
  pooled within-span recall on the 505-subset: best 2×2 = **0.539 (48fa_internvl)**, family-switch Δ =
  **+0.204** → the frozen `decision_rule` lands on **HUMAN band + family-switch fires**.
- **Dispatched Fable gate #3** (the load-bearing decision-rule verdict) with three flagged issues (below).
- Committed at every STOP (`48350fb`, `bc7d133`, `7c055af`, `8149814`, `349091f`); nothing pushed; frozen
  metas verified intact (both pins green throughout); spine untouched.

## 2. What I learned this session

- **Don't inherit a prior session's root-cause hypothesis — reproduce first.** The handoff confidently
  described a loader/subset mismatch; the actual bug was a trivial double-filter. Ten minutes reproducing on
  the CPU fixture saved chasing a phantom in the loader.
- **The retro's #1 scar recurred, in a new costume.** Not "apparatus over work" this time, but a related
  reflex: I launched a naive multi-hour GPU run knowing (and having *written down*) the download + no-
  checkpoint risk, under "the handoff says run the full detached 2×2." It cost ~41 h wall + a full loss. The
  resilient harness and the throughput probe should have come *before* the first full run, not after it
  stalled. I did the empirical throughput check only on the second attempt — after the human's steer.
- **A pooled metric over data-rotting substrate is a trap.** All-821 pooled recall read ~0.05; the same
  metric on the 505 download-complete subset read 0.54. Without the effective-N accounting I built, the
  probe would have looked like a clean KILL when it isn't. That investment paid for itself.
- **Pre-registration can encode an impossible tiebreak.** The frozen HUMAN-band rule says "seed-repeat and
  average," but the probe decodes greedily (`do_sample=False`), so a repeat is bit-identical — the tiebreak
  can't move the value. A frozen rule assumed stochasticity that the method doesn't have.
- **A frozen, dual-reviewed rule can still be gameable.** The family-switch clause fires on recall-only; a
  multiset count-recall rewards an over-generating extractor. Both gate #1 and gate #2 (Fable + cross-family)
  passed it. The hole only showed up against real numbers.

## 3. What I'm least confident about right now

- **Whether the InternVL "win" is a parse bug vs genuine-but-spammy over-generation** (the *direction* is now
  settled — see below — but not the mechanism). A cheap CPU check I ran after drafting this retro CONFIRMS
  over-generation: InternVL emits ~3× the records of Qwen (mean extracted_n 8.5–10.3 vs Qwen 3.4–3.7 against
  mean gold 6.7; ext/gold ratio 1.3–1.5 vs Qwen's 0.5; 28–33% of InternVL questions emit >2× the gold count vs
  ~4% for Qwen). So the +0.204 family-switch is substantially a multiset-count-recall artifact of emitting more
  records, NOT better perception. What I still have NOT done is read the raw InternVL text to tell whether the
  over-count is (a) a shared-`_parse_lines` bug splitting InternVL's format into phantom lines, or (b) genuine
  but wrong records. Both undermine the family-switch; the raw-text audit only refines which. This is the
  cheapest remaining high-leverage check.
- **Whether the 505-subset is an unbiased denominator.** If downloadability correlates with video
  length/difficulty (long or region-locked videos more likely to fail), the surviving 505 skew easy and 0.539
  is optimistic. I have not correlated download-failure against gold_n / duration.
- **The reconstructed pooled recall.** I rebuilt it from per-question `recall × gold_n` (rounded to 4 dp)
  because the raw extracted records aren't persisted. I believe it matches `summarize_extraction`'s pooling,
  but I did not re-score from raw to confirm no rounding drift.
- **The trial-integrity story.** Pins say N=821, manifest null; bars ii/iii require reported hashes to match
  the pins. Repinning to the 505 download-verified set changes `trial_id_hash` — legitimate reconciliation vs
  goalpost-moving is a Fable/human call I have not resolved.

## 4. The biggest thing we might be missing

- **We may have just re-derived F1, not made progress past it.** The probe-week's central finding (F1) was
  "the executable aggregation is not the wall; the ≤9B *record-extractor* is." This probe's honest read is:
  recall headroom is modest (~0.54 best, at the HUMAN boundary), and **precision is the real wall** — no cell
  reaches bar (i)'s 0.90 precision floor, and zero-train exact question-level is 0.04–0.19. That is F1 again,
  on a new substrate, dressed as a GREENLIGHT. The recall-first SFT has to lift *both* recall past ~0.65 *and*
  precision past 0.90 to clear bar (i); the zero-train precision/q-level say that is a large, not incremental,
  lift. If we greenlight the SFT without internalizing that precision — not recall — is the binding
  constraint, we will train the wrong objective and reproduce the wall.
- **The family-switch — the probe's highest-leverage output — is very likely an artifact** (now with
  evidence, not just suspicion). InternVL over-generates ~3× (ratio 1.3–1.5 vs Qwen 0.5), which is exactly how
  a multiset count-recall gets inflated while precision collapses. If Fable's gate #3 or a future agent fires
  the family-switch and re-bases the SFT on InternVL off this +0.204, every downstream GPU-hour is
  misdirected. The clause is gameable by construction (recall-only on a count-multiset) and both review gates
  missed it. The family-switch should almost certainly HOLD on Qwen; the raw-text audit is the last confirm.
- **Data-rot is a paper-level liability no bar captures.** A released-data-only methods paper whose primary
  benchmark is 62% downloadable (310/821 gone) and shrinking — the deep-research doc itself noted exclusive
  windows closing monthly — has a reproducibility/comparability problem that the frozen bars don't measure.
  The honest N is 505 today and could be lower for the next replicator.
- **Zoom out on cost.** Two full GPU runs (~47 h wall) produced one ambiguous, HUMAN-band, gameability-caveated
  number. The methodology (frozen bars, oracle, effective-N) is doing its job — it stopped a false KILL and
  surfaced the gaming risk — but the MISSION's hard rule (beat the composed panel + published SOTA) is still
  distant, and the cheapest thing that could still KILL D1 (the InternVL parse audit + a precision-wall honest
  look) has not been done. That, not more scaffolding, is the next move.
