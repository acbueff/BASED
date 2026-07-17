# RETRO — 2026-07-17 (BASED-MM PAQ; overnight autonomous run)

Frame: retro/RETRO_FRAME.md. Continues RETRO_2026-07-16.md (written as the V1 DEV bar started).
Mandate (human, non-negotiable): a NOVEL method that BEATS ColQwen2-fresh on ACCURACY, doc-cluster LB95>0 in
BOTH cells {longdocurl, mmlongdoc}. No boundary/parity paper.

---

## 1. What I accomplished overnight

- **Ran the authorized novel-scorer extension to a decisive verdict.** V1 (the sharp, off-benchmark-selected
  expert head L21.H18 swapped into the block scorer) DEV bar completed both cells against Sol's sharpened bar →
  **NO-GO**: longdocurl LB95(V1−rf) −0.0122, **LB95(V1−V0) −0.0112 (n.s.)**, 73-doc −0.0138, and V1 *hurt*
  mmlongdoc (0.4023→0.3811). A clean, honest negative — the recall→accuracy conversion the hypothesis banked on
  did not materialize.
- **Diagnosed and fixed the recurring large-mmlongdoc crash.** The DEV bar OOM-crashed twice mid-mmlongdoc (same
  region as the original screen crash). Root cause = GPU-memory **fragmentation over the long single-process run**
  (80 longdocurl then mmlongdoc), not a per-doc ceiling. Fix (Fable, `paqc_seg.py`): run each (variant,cell)
  segment in a **fresh process** with resume-skip of complete docs. It worked cleanly — the crash doc
  `q1-2023-bilibili` scored at 33 GiB peak in a fresh process; V1-mmlongdoc 30/30, 0 OOM.
- **No data loss across two crashes** — preserved V1-longdocurl 80/80 with defensive commits; the sealed pin and
  the frozen screen stayed untouched throughout; the irreversible one-touch never triggered (gated behind NO-GO).
- **Made the stand-down call.** Stopped experimentation at the clean negative rather than chasing speculative
  axes overnight; consolidated the state (bus → `43348de`, retro, compacted the bloated memory index) and left a
  sharp 3-way decision brief for the human.
- **Established the program-level result:** all three *built* method variants — B (mixture) STOP, C-V0 (diffuse
  scorer) HOLD, C-V1 (sharp head) NO-GO — fail the both-cell mandate on the **same** wall, longdocurl.

## 2. What I learned

- **Fresh-process isolation beats in-process `empty_cache` for long GPU sweeps.** The fragmentation only bit on the
  *long* single-process run; the earlier "fix" (defrag + guarded OOM) worked before only because the resumed
  screen was already a short fresh process. Segment isolation is now the pattern for multi-hour sweeps here.
- **Recall-optimized selection ≠ accuracy-optimized selection.** A head validated for gold-page *recall*
  off-benchmark changed which blocks were picked (Jaccard 0.44) but didn't lift *accuracy* and even hurt the cell
  we win. The smoke's accuracy-neutrality (which I dismissed as "proves nothing") was in hindsight a weak early
  tell.
- **The sharpened bar paid off exactly at the decision.** Sol's additions — the direct `LB95(V1−V0)>0` test and
  the 73-doc non-razor guard — turned a tempting razor read ("V1's −0.012 beats V0's −0.019, push it") into an
  unambiguous NO-GO. Without them I might have burned the one-touch on a mirage.
- **Knowing when to stop is a skill.** The authorized experiment was complete; more autonomous swaps would have
  been motivated deferral of a decision that is the human's. Standing down cleanly is the right output, not a
  failure to "make progress."
- **Memory-index hygiene:** appending NEWEST-N blobs to the index line bloated it toward the read limit; the
  one-line-per-entry rule exists for that reason. Compacted; detail belongs in the topic file.

## 3. What I'm least confident about

- **Whether the read-resolution lever (option 2) has any headroom.** I don't know if higher-res reading of gold
  longdocurl pages can exceed the current 0.583 oracle. It could be a real lever or a dead end — the cheap
  diagnostic would settle it, and I haven't run it.
- **I slightly overstated "power won't help" on longdocurl.** More precisely: the effect is a *stable* ~+0.02,
  and clearing LB95>0 would need roughly ~320 longdocurl docs (≈4× current) — so power *could* eventually clear it,
  but the result would be a marginal +0.02 beat reviewers discount. "Achievable power won't help *convincingly*"
  is the honest statement; my earlier flat "power won't help" was too strong.
- **Which story explains longdocurl resistance** — a genuinely low-selection-leverage regime, vs. a real small
  effect drowned by high per-doc variance. The data fit both; they imply different next moves.

## 4. Biggest thing I think the human is missing

**We have stress-tested the longdocurl *wall* exhaustively, but we have NOT stress-tested the mmlongdoc *win* —
and the entire program now rests on it.** On mmlongdoc, paqkv@5% (0.4023) *exceeds the gold-page oracle* (0.388).
I have been reporting that as the method's strength ("below-page selection has real leverage there"), but I have
not actually interrogated it, and beating a gold-page oracle by selecting 5% of blocks is an anomaly that cuts two
ways:
- **Benign:** below-page blocks grab the exact evidence tokens more precisely than whole gold pages carry
  (gold pages also contain distractors) — a genuine, publishable mechanism.
- **Concerning:** the mmlongdoc "oracle" is mis-defined, the accuracy metric is lenient/noisy on 30 docs, the
  win is not actually query-dependent there, or there is leakage — in which case our one "beat" is soft and the
  program has *no* solid result.

I do not currently know which. Everything I've done for two days has attacked longdocurl; the cell we're counting
on has had none of that scrutiny (no wrong-question control on mmlongdoc, no query-dependence check, no oracle-
definition audit, and n=30 DEV / 244 q fresh < the 250-q floor). **This inverts the priority:** before spending
anything on longdocurl (options 2/3), or accepting the scoped paper (option 1), the highest-value cheap next step
is to *adversarially verify the mmlongdoc beat* — because the framing decision is only meaningful if that beat is
real. If mmlongdoc survives the same scrutiny longdocurl got, option 1 is a genuinely strong paper; if it doesn't,
the longdocurl chase is moot and we need a different target entirely. The risk I'd name plainly: we may be one
cheap mmlongdoc audit away from either confirming a real result or discovering we don't have one — and we've been
looking at the other cell the whole time.

---
*State: overnight stood down; GPU idle; all committed (→`43348de`, unpushed); sealed pin `paqb_fresh_pin.json`
UNTOUCHED; memory + bus current; 3-way fork held for the human. Recommend the mmlongdoc adversarial audit as the
cheap next step regardless of which fork is chosen.*
