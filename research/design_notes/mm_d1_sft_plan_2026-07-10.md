# MM-D1-SFT plan — recall-first, precision-preserving perceiver LoRA (2026-07-10)

*Draft plan of record for the D1 COUNTLEDGER perception SFT, for Fable plan-review (gate: plan/architecture).
Builds on `deep_research §3-D1` (plan of record) + the FROZEN bars (`countledger_frozen_meta.json`, pin
`8f5b28b3…`) + gate #3 (GREENLIGHT_LOW / Qwen / repin-505). Bars are READ-ONLY; this plan does not restate or
move them. Human pre-GPU beat: GRANTED "proceed SFT, cheap-kill-first" (2026-07-10).*

## 0. One-line
LoRA-fine-tune the Qwen2.5-VL-7B **segment perceiver** to be exhaustive-within-a-≤60 s-window under an
**asymmetric set loss with an ENFORCED precision floor** (not a "spend the precision surplus" objective — see
§2, the surplus does not exist on the repinned 505), feeding the already-built executable LEDGER-V aggregator;
prove bar (i) on the pinned 505 with a diff-in-diff vs a matched-config frozen Qwen control, gated cheap-kill-
first by an OOD within-span read BEFORE the ~2 GPU-day panel.

## 1. What is fixed (do not re-litigate)
- **Base = Qwen2.5-VL-7B** (family-switch HELD; the +0.204 InternVL delta was a verified over-emission
  artifact). NOT InternVL, NOT Omni-3B.
- **Trial set = the repinned 505** (`countledger_probe_pins.json`, pin `d05438f8…`, `trial_id_hash c5a4587c…`,
  manifest `e9faac93…`). Bars i/ii/iii all run on EXACTLY this list; trial integrity enforced by the verdict
  tree.
- **Bar (i) re-anchor:** within-span recall ≥ **0.70**, within-span precision ≥ **0.90**, EC-Bench count
  question-level exact ≥ **0.45** — all on the 505, trained arm vs frozen control at IDENTICAL inference config.
- **best_zero_train_cell = 0.539** (family-agnostic); enum-first (0.725) QUARANTINED (MF-E) — not a target,
  not a prompt regime, without a new freeze.

## 2. The honest read the objective MUST be built around (the precision wall)
On the CHOSEN base (Qwen) on the repinned 505, zero-train is: **recall ~0.40, precision ~0.66–0.73, q-level
~0.17–0.19** (12f_qwen 0.396/0.726/0.190; 48fa_qwen 0.335/0.661/0.170). Bar (i) needs 0.70 / 0.90 / 0.45.

**The §3-D1 objective rationale is stale.** It says "the measured failure is under-recall at precision 0.984,
so buy recall with the precision surplus." That 0.984 was the original LEDGER-V leg; **the fresh 505 probe does
NOT reproduce it — Qwen precision is 0.66–0.73.** There is **no precision surplus to spend.** Consequence:
- The SFT must lift **recall (+~0.30), precision (+~0.20), and q-level (+~0.26) simultaneously**, and recall vs
  precision are in tension (recall-pumping raises ext/gold and tanks precision — exactly the InternVL failure).
- Therefore the objective is **asymmetric (omission priced above hallucination) but with a HARD precision
  floor** — β tuned so dev precision holds ≥ 0.90, NOT a recall-only reward. This is MF-C made structural.
- **F1-redux risk is live:** this may re-derive F1 ("the ≤9B record-extractor is the wall") on a new substrate.
  The cheap-kill-first sequencing (§5) exists to detect that for a few GPU-h, not a full panel-day.

## 3. Method
- **Perceiver LoRA** on Qwen2.5-VL-7B (attn + MLP proj; r/α/dropout to be pinned in the config; target the
  language+cross-modal projection, freeze the vision tower first, unfreeze-tower ablation as a follow-up).
  Reuse the loading/decode path already wired in `countledger_probe_gpu.py` (12/48-frame + section audio, IPv4,
  section-only download) and the LoRA scaffolding pattern in `run_lora_adaptation.py`.
- **Task framing:** "list EVERY instance of {query event} in this ≤60 s window with timestamps" → typed records
  → LEDGER-V executor (unchanged; oracle 1.000). Training is at **segment scale (≤60 s)** — no long-context
  training; the ledger carries length.
- **Objective (the crux):** the **asymmetric augmented-Hungarian set loss** already implemented + CPU-certified
  in `exhaust_set.py` (M2: gIoU-1D matching, β-from-precision-budget, count calibration). Reuse its loss, do
  NOT rebuild. Prices omission > hallucination with an explicit precision-budget β; add open-vocab **query
  paraphrasing** at train time (the OOD mitigation from §3-D1.6).
- **Recall-first decoding arm (zero-train ablation):** sample-k enumerations → union/vote before aggregation
  (§3-D1.1d). Cheap; also an honest baseline for "did training beat decode-time tricks?"

## 4. Data + contamination (SHOULD_10, load-bearing)
- **Substrate:** UnAV-100 (hosted, ungated) + **self-generated synthetic composition** via `forge_compose.py`
  (M6: machine-exact gold counts/timestamps/prefix subtotals, confusability dial, boundary-artifact
  discriminator). DESED/AudioSet-Strong for the audio track where hosted.
- **Disjointness check (BEFORE training, report it):** UnAV-100 + synthetic source videos share NO source
  videos with the EC-Bench count 505 or CG-AV-Counting eval set. EC-Bench QA is newly annotated (no answer
  leak) but **video familiarity is the contamination axis**; CG-AV videos are HF-hosted — check ids against
  UnAV-100. A failed check blocks the SFT.

## 5. Sequencing — CHEAP-KILL-FIRST (bounds the downside; each checkpoint is a Fable gate #4 leaf)
- **CP-A (cheapest kill, ~first LoRA + inference on 505 gold spans):** after the first LoRA, compute bar (i)
  **within-span recall + precision + ext/gold** on the pinned 505 (EC-Bench is OOD vs the UnAV/synthetic
  training data — this IS the held-out transfer test, §3c). **KILL signals:** recall not moving toward 0.70,
  OR precision collapsing < ~0.90, OR ext/gold > 1.25 (MF-C anti-pump — recall bought by emission volume is
  moving AWAY from the bar). → Fable gate #4 leaf BEFORE any panel build.
- **CP-B (full bar (i)):** full within-span recall + precision + q-level on the 505, **diff-in-diff vs the
  frozen Qwen control re-run at the trained arm's EXACT inference config** (frames/span, audio, prompt, decode —
  MF-D). → Fable gate #4 leaf. Bar (i) is NECESSARY-not-sufficient; passing it alone is MECHANISM_ONLY.
- **CP-C (panel, bars ii/iii — only if CP-B passes):** the full frozen 8-arm panel on EC-Bench count (bar ii)
  + CG-AV-Counting Long-Acc vs AV-Reasoner-7B rerun (bar iii), **wrong-query control mandatory**, paired
  bootstrap + McNemar. ~2 GPU-days + CG-AV ~100 GB download (run AQ-13a first). Any bar PASS → Fable gate #4
  leaf + **cross-family gate #5** (gpt-5.6-sol-xhigh concept + gpt-5.3-codex-high code) BEFORE banking.

## 6. Guards (verbatim from gate #3 MUST-FIX; non-negotiable)
- **MF-C (anti-pump, load-bearing):** report within-span precision AND ext/gold at EVERY checkpoint from step 0.
  ext/gold > 1.25 on dev = red flag, not progress.
- **MF-D:** frozen Qwen control at the trained arm's exact inference config on the repinned 505.
- **MF-E:** enum-first quarantined; not a target/prompt regime without a new freeze.
- Trial integrity: report `trial_id_hash`/`N`/`manifest_hash` matching the pins on every bar run.

## 7. Compute + risk
- LoRA on 7B ≤ ~20 GPU-h on the 96 GB rig (7B inference already ran here). Detached, checkpointed, memory-guard
  + dead-skip pattern reused from `countledger_probe.py`. One GPU job on `.haste_gpu.lock` (currently FREE;
  don't preempt HASTE-v3).
- **Open risks for Fable:** (a) precision-wall / F1-redux (§2) — is the asymmetric-floor objective the right
  bet, or should CP-A be even cheaper?; (b) whether open-vocab paraphrasing is enough for EC/CG OOD transfer
  (the AV-Reasoner OOD negative); (c) data-rot — 505 is today's N and shrinking (reproducibility liability no
  bar captures); (d) is a subset-of-505 fast read acceptable for CP-A, or must CP-A use the full 505 for
  trial-integrity cleanliness (current plan: full 505, no sub-pinning).

## 8. Deliverables (CPU-first where possible, GPU-gated)
1. `scripts/countledger_sft.py` — LoRA training loop (reuse `countledger_probe_gpu` decode + `exhaust_set` loss
   + `forge_compose` data); CPU `--selftest` on a tiny fixture before any GPU.
2. `scripts/countledger_sft_eval.py` — CP-A/CP-B within-span + ext/gold read on the 505 + MF-D frozen control;
   feeds `dec1_verdict()`.
3. Freeze the SFT mini-config (LoRA r/α, β precision-budget, data mix, paraphrase set) per protocol
   (git + chmod 444 + sha256) BEFORE the GPU run; cross-family review of the config bar.
4. `agent_logs/MM-D1-SFT.md` — the run log + HANDOFF footer.
