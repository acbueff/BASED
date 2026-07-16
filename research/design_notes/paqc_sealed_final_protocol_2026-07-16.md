# PAQ-KV (C) — one-touch SEALED-FINAL protocol (for Sol sign-off)

*Fable (opus-4.8[1m]), 2026-07-16. This is the pre-registered protocol for the SINGLE one-touch evaluation of
PAQ-KV on the sealed fresh 73/45 set. It is NOT run yet. It executes ONLY after: (1) the longdocurl DEV top-up
GO, (2) Sol sign-off on this protocol, (3) the human's explicit go. Frozen config +
`config_hash` in `research/paqc_sealed_final_frozen_meta.json` (sha256 = `2fae5507…`).*

## 0. Mandate being tested
Ship a method that BEATS ColQwen2-fresh on ACCURACY with doc-cluster paired **LB95 > 0 in BOTH cells**
{longdocurl, mmlongdoc}. C is the sole candidate (B's transfer gate STOPped; B has no trained adapter). This
protocol spends the one-touch on C alone.

## 1. Precondition (GO/NO-GO — must clear BEFORE spending the one-touch)
- **longdocurl 80-doc DEV per-cell LB95(paqkv@5% − rf) > 0** → `research/paqc_topup_verdict.json`.
- Rationale: the 30-doc screen established per-cell LB95>0 only for mmlongdoc (+0.0455); longdocurl was a coin-flip
  (−0.0466, straddles 0). longdocurl is the binding cell. If the 80-doc DEV bar is ≤0 → HOLD; do NOT spend the
  one-touch (C would be mmlongdoc-only, not a mandate pass).

## 2. Frozen config (config_hash pins harness + config; do not move post-hoc)
- **Method:** PAQ-KV = restricted-attention MASK over the retained full-doc KV (no gather; positions unchanged →
  sidesteps M-RoPE/rope_delta). Keep = {selected 64-tok visual STRIPE blocks} ∪ {non-visual scaffold} ∪ {question/
  generated, causal}.
- **Selection:** reader question→context attention via an **eager PREVIEW** over the full-doc cache; score 64-tok
  stripe blocks; keep top blocks until cumulative visual tokens ≥ 5% of the doc's own visual tokens (nominal
  budget). `block=64`, `spatial_merge=2`, `seed=0`.
- **Backends:** sdpa prefill + sdpa restricted decode (custom 4D additive mask); eager toggle for the tiny
  question-forward preview ONLY (the 64K prefill never runs eager). Greedy decode, `max_new=128`.
- **Identity guarantee:** keep=100% reproduces vanilla greedy token-for-token (TEST A PASS,
  `paqc_identity_audit.json`).

## 3. Baseline (fresh — no cache exists for the sealed set)
- Run a **FRESH ColQwen2 retrieval pass** on the 73/45 sealed docs at b=5%, identical render/scoring to the paqkv
  read. (The 30-doc DEV screen reused CACHED ColQwen2 from `paq_results.jsonl`; that cache covers only the confirm
  pin, NOT the fresh set.) ColQwen2 needs IPv4-online (per system profile).

## 4. Metric + pass rule
- Per cell: `paq.cluster_lb95(paqkv@5%_acc − ColQwen2_fresh_acc)` — doc-cluster paired bootstrap, n_boot=10000,
  seed=0, equal-cell weighting; LB95 = 2.5th pct (two-sided 95%).
- **PASS = LB95 > 0 in BOTH cells.** Non-inferiority is NOT enough; the mandate is a beat in both cells.
- Report per-cell delta/LB95/UB95/n_docs/n_q + pooled, and the paqkv−full (denoising) deltas.

## 5. Coverage / missingness (razor-beat rigor)
- Use the sdpa-prefill/eager-preview two-pass → 0 OOM observed at 64–82K ctx → target 100% coverage.
- Any residual missing paqkv row → **adversarial imputation** (paqkv=0 / baseline=1 in-cluster) and STILL require
  both-cell LB95>0. ONE deterministic resolution (target_tokens=65536); no per-doc OOM ladder.

## 6. Power caveat (predeclared)
- mmlongdoc = 45 docs / 244 q — **below the 250-q confirmatory floor**; report the CI width honestly. It is the
  strong cell on DEV (+0.108) so the risk is CI width, not sign.
- longdocurl = 73 docs / 433 q — the **binding cell**; must carry a ~+0.02 effect. This is why §1's DEV top-up
  precondition exists.

## 7. One-touch discipline
- `research/paqb_fresh_pin.json` (sha256 `1def7439…`) stays chmod-444 and UNTOUCHED until the eval moment.
- Evaluated EXACTLY ONCE at the frozen config_hash. No config changes after seeing any fresh-set number. Report all
  (both cells) regardless of outcome.

## 8. Open items for Sol
- Confirm the fresh ColQwen2 pass matches the cached-arm render/scoring exactly (so paqkv−ColQwen2 is apples-to-
  apples with the DEV screen's paqkv−rf).
- Confirm the adversarial-imputation direction (method 0 / baseline 1) vs the frozen-screen imputation (both→0);
  the sealed-final should use the STRICTER method-0/baseline-1 for the beat claim.
- Confirm mmlongdoc's sub-floor n is acceptable as a caveat vs adding fresh mmlongdoc docs.
