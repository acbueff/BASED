# CP-A result summary (MM-D1-SFT first LoRA, 2026-07-12)

**Adapter:** data/sft_runs/first_lora/adapter_best (step 120, DEV-selected). β=1.5, ~960 training
examples on UnAV-100 (12f, no audio). Config sha256 8ea37d3d (FROZEN). Trial integrity OK (n=505, hash match).

**FORMAL VERDICT: INVALID_INSTRUMENT (reason: controls-not-decoded).** The paired wrong-input null arm
decoded only 0.6084 of its spans (< COVERAGE_MIN 0.80) — ~759/1938 null spans undecoded (~1179 decoded)
across uncached wrong-input videos (a DATA-ROT artifact, ~51 re-downloadable). The gold + decoy arms
decoded fully (gold 505, decoy 480/480). [Fable flag: the earlier "738" was a stale pre-run cache count;
the run's authoritative decode frac is 0.6084.]

**SUBSTANTIVE read (robust to the null coverage — the KILL signal is on the 100%-decoded DECOY arm):**
| leg | value | gate | pass? |
|---|---|---|---|
| within-span recall | 0.582 | >= 0.51 | ✓ |
| decoy-incl precision | 0.849 | >= 0.90 | ✗ |
| gold-only precision | 0.985 | (context) | — |
| count Q (within-span) | 0.444 | >= 0.25 | ✓ |
| null recall (LIFT) | 0.052 | < 0.15 | ✓ (held) |
| decoy false-emission | 0.669 | < 0.10 | ✗ (red-flag) |

**Interpretation:** the first LoRA WORKED — recall 0.42→0.58 (passed CP-A 0.51) and Q 0.18→0.44 (passed CP-A
0.25; note Q 0.4436 is JUST UNDER the bar-i 0.45), gold-only precision 0.73→0.985 — far more movement than
P(DEC1)≈0.02 implied. The BINDING WALL shifted from Q (CP-0) to PRECISION-ON-ABSENT-WINDOWS: the model
over-emits on same-video absent-event decoys (decoy_fe 0.669) even though it correctly abstains on
wrong-VIDEO null (recall 0.052) and UNDER-emits on gold (ext/gold 0.59). So abstention is content-gated at
the VIDEO level but not the EVENT level. Substantively a KILL on decoy-precision/over-emission; formally
INVALID due to null data-rot. NOT a recall/Q ceiling.

**ATTRIBUTION RESOLVED (base-model decoy read, 480 decoys, 100% decoded):** **base decoy false-emission =
0.231 vs trained 0.669.** The SFT **INDUCED** the over-emission (nearly TRIPLED it) — it is NOT a pre-existing
base ceiling. The β=1.5 recall tilt (vs the honest anchor ~0.5) + thin domain-shifted negatives traded
decoy-precision for the +0.16 recall gain. This is well BELOW Fable's 0.6 "deep-wall" downgrade threshold →
the failure is FIXABLE and the hard-negative follow-up (b) is well-supported. **Sharpened citable finding:
recall-tilted SFT on a working-scale VLM buys within-window recall at the cost of over-emission on absent-event
windows; video-level abstention survives (null 0.052) but event-level abstention degrades (base 0.23→0.67).**
Result: research/countledger_base_decoy_read.json.

---

## FABLE GATE-#4 RULING (2026-07-12, claude-fable-5) — verified vs raw JSON
- **FORMAL: ACCEPT INVALID_INSTRUMENT** (do NOT waive the frozen coverage gate). But it is over-conservative
  HERE: undecoded null spans cannot RAISE null recall (LIFT held beyond reasonable doubt — decoded 0.052; the
  missing 39% would need ≥0.30 to breach 0.15, uncorrelated with emission). Completing the null → **KILL,
  never CONTINUE** (both killing legs — decoy red-flag fe 0.669, precision 0.849 — live on the 100%-decoded
  decoy arm). A null re-run is peek-SAFE (selection-free; cannot yield CONTINUE).
- **SUBSTANTIVE: KILL on decoy over-emission.** Citable finding: abstention is content-gated at the VIDEO
  level (null 0.052) but not the EVENT level (decoy fe 0.669). Positive legs clean of ALL pump modes
  (spray ext/gold 0.59; blind floor 0.147/0.087 beaten 4-5×; LIFT held). Instrument NOT blind-passable as run.
- **ATTRIBUTION GAP (§2c, mandatory):** no base decoy read → cannot attribute over-emission to SFT-induced vs
  pre-existing base. Base-decoy read (480 gens) REQUIRED before the fork. [RUNNING.]
- **P re-estimates (UP):** P(bar-i | funded hard-negative follow-up) ≈ 0.10 (from 0.04-0.05); P(DEC1) ≈
  0.03-0.04 (from 0.02); P(MECHANISM_ONLY, modal positive) ≈ 0.15-0.20 (from 0.08-0.10).
- **RECOMMENDATION:** Step-0 close-out packet (~1.5 GPU-h, unconditional): complete the null (→ clean KILL) +
  base-decoy read (→ attribution). Then FORK: (b) **fund a hard-negative follow-up** — same-VIDEO absent-event
  negatives (the decoy builder IS the training spec) + the deferred DEV β sweep (incl. β<1) + 2-4× examples
  (~6-10 GPU-h), pre-register CP-A′; P(clears CP-A′) ≈ 0.35-0.45 — **Fable lean ~0.55**; vs (a) **accept the
  KILL** as a citable trained-negative (~0.40). Downgrade (b)→~0.35 if the base also over-emits ~0.6+ on decoys.
- **CP-B ambiguity to pin before CP-B:** the meta blind floor (0.613/0.503, CP-0 pooling) vs this instrument's
  per-instance blind floor (0.147/0.087). If the 0.503 Q floor binds at bar-(i) certification, the effective
  Q bar becomes 0.503 (> 0.45). Pin which floor binds in the rider re-freeze.
