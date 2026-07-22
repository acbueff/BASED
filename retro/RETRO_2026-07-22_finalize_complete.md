# RETRO — 2026-07-22 (BASED-MM PAQ: scoped-paper FINALIZE → mandate MET, out-of-sample confirmed, paper submission-ready + pushed)

Frame: `retro/RETRO_FRAME.md`. Mandate (human, non-negotiable): submit a **METHOD that BEATS ColQwen2-fresh on
ACCURACY, doc-cluster LB95>0**. This session resumed the "2026-07-19 finalize" handoff and carried it to the end:
the sealed one-touch fired and **CONFIRMED the beat out-of-sample**, the paper was corrected + trimmed to
submission-ready, and both repos were pushed. Ran long + largely autonomous (human present for the 3 gated calls +
a mid-session MAX-mode correction).

## 1. What I accomplished
- **Ran the DEV-dry-run correctness gate → armed the sealed harness.** `scripts/paq_sealed_final.py --dev-validate`
  reproduced the known DEV numbers within all frozen windows (paqkv 0.4046 / rf 0.3284 / beat +0.0762 [LB95 +0.0391],
  80 docs/444q, 0 skip) via the exact sealed code paths — retiring the prior handoff's #1 uncertainty.
- **Brought the human the framing decision → SUBMIT**; then, after the pre-sealed Sol sign-off came back ADJUST,
  brought the harden-vs-fire and the item-6 calls → **HARDEN + FIRE**, **FIRE NOW** (override the residual nit).
- **Caught + fixed a real latent bug** Sol flagged: `paqc_spike.restricted_decode` cropped the shared KV cache only
  on the success path, so a decode-OOM would contaminate later queries (same class as the earlier cache-pollution
  bug, on the OOM path). Fixed with a `finally`-crop (behavior-preserving; DEV re-reproduced identically).
- **Hardened the sealed harness over 3 Sol-reviewed rounds** (66ec161 / 787b6f3 / 93a1d9d): binding verdict bar
  (complete-case LB95>0 AND (0-skip OR adversarial>0)); blind abort-before-consuming preflight (pin-sha bind, full
  schema, all-image decode, single-snapshot==refs/main enforcement); fatal lock contention; a provenance manifest.
  Re-froze the meta each round; CPU selftest + a `--limit 2` GPU smoke green each time.
- **The human fired the sealed one-touch (interactive TTY) → `MANDATE_CONFIRMED`.** Sealed set (45 fresh mmlongdoc
  docs / 244 q, evaluated EXACTLY ONCE): **paqkv 0.3957 vs ColQwen2 0.3202 = +0.0755 [doc-cluster LB95 +0.0290]**,
  0 skip, adversarial-robust. Effect reproduced ≈exactly vs DEV (+0.076 both); LB95 thinner (+0.029 vs +0.039) at
  n=45. Sealed pin remains byte-identical + chmod-444 (read once, never modified). Commit 5eff2f3.
- **Assembled the paper to submission-ready** (`../BASED-PAQ-paper/paq_aaai.tex`): folded the out-of-sample
  confirmation (6 "reserved/not-run" spots flipped + a prominent paragraph); earlier corrections (corrected ColQwen2
  loader headline +0.077 [LB95 +0.040]; honest systems = NO speed win, ~2.25× slower / ~730× state / ~11× vs
  full-context + the ~1.99 s/q excluded-reconstruction disclosure; BM25 +0.193 / CAPS-style +0.048-thin / budget
  baselines); the final Sol sign-off's **8 honesty/scope fixes** (every over-claim removed); and Sol's **12-point
  ~2-page trim** (executed off-meter by codex, independently verified) → body ≤6pp, Sol re-check = TRIM-CLEAN.
- **Pushed both repos** (human asked): paper → `acbueff/based-paq` @ 5f33759; research → `acbueff/BASED` @ 2364337.
- **Fixed MAX mode permanently** (human directive, 3× emphatic): the real cause was `~/.cursor/cli-config.json`
  `maxMode:true` (a global toggle, model-name-independent) forcing MAX on every cursor-agent call incl. a Sol
  review. Set `false` (both places); recorded the mechanism + a "verify before calling" check in memory.

## 2. What I learned
- **The off-meter pre-sealed sign-off earned its keep — twice.** Sol's ADJUST found a genuine correctness bug (the
  OOM cache-crop) that DEV (0 OOMs) never exercised and that would have silently corrupted the one-shot on any
  sealed OOM. Never fire an irreversible one-shot without an adversarial pass on the harness, not just the numbers.
- **A maximalist reviewer will not converge on its own — the human sets the rigor bar.** Sol resolved every
  validity item, then STILL-ADJUST'd twice on a nil-probability ColQwen2-revision race (a year-stable, single-cached-
  snapshot model). Correct escalation: close what's cheap + real, then hand the human the "how airtight is enough"
  call rather than chasing an asymptote into the frozen comparator loader.
- **Cross-family config beats model-name reasoning.** I "used a non-max model" yet still ran MAX mode because a
  config toggle overrode the name. When a behavior contradicts the flags you set, look for the global config, not
  just the invocation.
- **Delegating mechanical-but-delicate editing to off-meter codex, then verifying independently, works** — the
  2-page trim came back faithful (every number/caveat survived; I grep-verified + read the diff + recompiled).

## 3. What I am least confident about
- **Whether the paper is competitive at AAAI as a single-reader case study.** The honest thesis is narrow (a
  training-free/index-free/single-model/reversible selector beats a 2.2B trained retriever on ONE benchmark cell,
  out-of-sample confirmed, at a latency/memory cost). Real and defensible, not a slam-dunk — and the "single reader"
  limitation is the most obvious reviewer attack. **This is exactly what the next agent investigates.**
- **The official pdflatex build.** I built only with the local tectonic/XeTeX shim; the shim must be removed for the
  official pdflatex build (documented in the .tex header). I did not verify a native pdflatex build.

## 4. Biggest thing the human is missing
**The result is done and pushed — the open question is now purely about strengthening, and the cheapest strong move
is closer than the prior session thought.** The paper stands on its own (mandate met, out-of-sample confirmed,
honest). The single-reader limitation is the one thing a reviewer will reliably poke. The prior session deferred a
second reader as expensive (Qwen3-VL-32B, 66 GiB, memory-tight), but **`OpenGVLab/InternVL3_5-8B-HF` is already
cached** — a genuinely non-Qwen, different-family 8B reader that is BOTH cheaper than the 32B AND the stronger
"generalizes across VLM families" claim — and `scripts/paq_reader2_generality.py` (a `--reader`-parameterized
second-reader harness) + banked selections already exist. So "add a second VLM" is now plausibly a modest,
high-leverage add rather than a multi-day slog. The next agent should decide whether it's worth doing at all
(deadline is weeks+; the paper is submittable as-is), and if so, do it cheaply and honestly.

*State: mandate MET + out-of-sample confirmed; paper submission-ready + PUSHED (both repos); GPU idle, lock free,
sealed pin UNTOUCHED + chmod-444; MAX mode off (permanent). Handoff for the second-VLM question:
`research/HANDOFF_PROMPT_2026-07-22_second_vlm.md`.*
