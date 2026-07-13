# MORNING STATUS — from the SECOND overnight orchestrator (2026-07-14)

## ⚠️ TWO autonomous Claude sessions ran the same handoff concurrently tonight
This session ("second") and another ("primary") both executed
`research/HANDOFF_PROMPT_2026-07-14_C1_READ_EVAL.md` at the same time, on the same repo and the same GPU.
They independently converged on the SAME science (good sign), but concurrency is wasteful/risky — **please
keep ONE session going forward and stop the other.** The primary is further along (it pivoted and is running
the next screen), so the natural choice is to keep the primary and retire this one. This session has already
stood down from GPU work to avoid colliding with the primary's running job.

## What THIS session contributed (committed `caac8be`)
The **authoritative C1 read-eval on longdocurl**: n=40 (all items, no OOM skips), with the donor-question bug
FIXED (the pin is 20 docs × 2 buckets; the old offset mapped each item to its own length-twin → a vacuous
query control). Result note: `research/design_notes/c1_read_eval_fixeddonor_result_2026-07-14.md`.

- **Decisive negative CONFIRMED:** c1_qattn 0.364 vs full 0.657 → LB95 −0.433, WIN=False. longdocurl
  full-context is NOT diluted (oracle 0.684 is only +0.03 over full) → no selection regime for ANY method.
- **NEW, valid positive underneath:** c1_qattn 0.364 ≫ diffq 0.060 (+0.305, LB95 +0.157) → the selector is
  **genuinely query-CONTENT-driven** (O13 shape, NOT the F35 query-invariant shape). The primary's committed
  C1 verdict (`ba13c83`) was only the n=4 SMOKE with the vacuous control, so it read query_driven=False. THIS
  is the clean, correct C1 record — a real query-conditioned selector that loses to full only because
  longdocurl isn't lossy. It is stronger boundary evidence for the pivot.
- ColPali moot for the verdict (c1<full already). ColQwen2-v1.0 downloaded + validated (gold ranked #1 on a
  real page); a benign tf-5.x `custom_text_proj` LoRA key-map warning diagnosed. Not run.

## What the PRIMARY session did (its commits + log)
`ba13c83` C1 negative (n=4 smoke committed) → `c01ecaa` Fable wall deep-research → `4df4467` pivot build to
**MM-NIAH-Count** (the untested lossy + non-saturating regime) → `ac63264` dilution crux (oracle 0.56 ≤ full
0.60 on the largest items, confirming the longdocurl wall) → `0cc2458` NIAH needle-detection fix. It is
**running the 152-item MM-NIAH-Count screen now** (`scripts/niah_screen.py`, GPU proc 17820). Its smoke shows
the target regime is REAL: full=0.0 / oracle=1.0 at 64-128K (lossy) with ret=0.0 (retrieval can't saturate).
See the primary's milestones in `research/OVERNIGHT_LOG_2026-07-14.md` (that log is written by the primary; I
did not edit it after this discovery to avoid a lost-update race).

## Recommendation for the morning
1. **Retire this second session; keep the primary** (it owns the GPU and the NIAH pivot).
2. The C1-longdocurl chapter is CLOSED and clean: query-conditioned selection works mechanistically but cannot
   beat full-context on a non-lossy benchmark. Cite the n=40 fixed-donor result, not the n=4 smoke.
3. The pivot to MM-NIAH-Count is well-motivated. Let its screen finish, then apply the ordered gates
   (G0 reader-competence @8K ≥0.40 / G1 oracle−full lossy / G2 oracle−max(retr,random) non-saturating).
4. Memory (`project_based_state.md`) was NOT updated by this session (state in flux + race risk) — update it
   from whichever session you keep.
