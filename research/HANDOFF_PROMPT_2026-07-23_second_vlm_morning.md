# HANDOFF — BASED-MM PAQ second-VLM: Qwen2.5-VL full run in flight; land it + bring the human the call — 2026-07-23 (morning)

You are the **orchestration agent** (Opus, long-context) resuming the BASED-MM PAQ second-VLM enhancement. The core
research is **DONE + submission-ready** (mandate MET, out-of-sample confirmed). This handoff is one bounded thing:
**land the Qwen2.5-VL-7B second-reader run that is executing now, verify it honestly, and bring the human the
paper-strategy decision.** Read this whole file + the retro `retro/RETRO_2026-07-23_second_vlm.md` + the dedicated
doc `research/design_notes/paq_internvl_second_reader_2026-07-22.md` (PART 2 is Qwen2.5-VL). Self-contained; assume no
prior context.

## 0. OPERATING MODEL (obey exactly)
- Host `fenhabbanis`, 1× RTX PRO 6000 96 GB. Python `/home/andbu/miniconda3/envs/ml/bin/python`. **Force IPv4** (the
  scripts do it at import). Cached loads: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1`. All three
  readers (Qwen3-VL-8B, InternVL3.5-8B, Qwen2.5-VL-7B) are cached → offline OK.
- You own git + the GPU lock (`BASED/.haste_gpu.lock` — the harness self-manages it) + the dedicated doc. GPU jobs run
  in the background/`nohup`; poll a marker or the log.
- **Economize on-meter Claude (org spend CONSTRAINED)**: heavy build → off-meter codex via `cursor-agent`; rigor/
  red-team → off-meter Sol (`gpt-5.6-sol-xhigh`) + codex (`gpt-5.3-codex-high`). **HARD RULE: NEVER MAX mode** — verify
  `grep -c '"maxMode": false' ~/.cursor/cli-config.json` == 2 before EVERY cursor-agent call. Run cursor-agent from
  `/home/andbu/Documents/autoresearch`. (codex has drifted out-of-scope + introduced a subtle bug this project —
  ALWAYS `git status` + review the diff + revert drift after any codex build.)
- **Route the paper-strategy go/no-go + any manuscript edit to the HUMAN.** Ultracode session flag conflicts with the
  economy directive — honor economy (off-meter for heavy/rigor; orchestrate + spike yourself). Do NOT spin up a Claude
  Workflow.

## 1. WHERE IT STANDS
- **Mandate MET + confirmed** (sealed MMLongBench-Doc: paqkv 0.3957 vs ColQwen2 0.3202 = +0.0755 [doc-cluster LB95
  +0.0290]). Paper `../BASED-PAQ-paper/paq_aaai.tex` submission-ready. Sealed pin `research/paqb_fresh_pin.json`
  UNTOUCHED + chmod-444 — **DO NOT read/run against it.**
- **Second-VLM enhancement (this thread):** the #1 predictable reviewer attack is "single reader." Decision note +
  Sol red-team → human chose to test cross-family. Framing B = the second reader does its OWN attention scoring +
  block selection + reversible 4D-masked decode (NOT the banked-8B selection-transfer, which Sol flagged as an
  overclaim). Honesty design: DEV-pin generality control (NOT a new sealed claim), doc-cluster `paq.cluster_lb95`,
  binding adversarial-imputation LB95, hard identity gate, honest INCOMPATIBLE/INCOMPLETE/NO_TRANSFER/TRANSFERS labels.
- **InternVL3.5-8B (true cross-family) = DONE, verified GENUINE NEGATIVE.** `paqkv_iv 0.188 vs colqwen_iv 0.254`,
  doc-cluster LB95 = **−0.067 [−0.106, −0.029]**, READER2_NO_TRANSFER (444/444, 0 skip). Verified by codex + a CPU
  sparse-mask audit. Finding: the method needs the reader's OWN attention to be a good below-page retriever;
  Qwen3-VL-8B has it, InternVL doesn't → confirms (doesn't blunt) the single-reader limitation.
- **Qwen2.5-VL-7B (same Qwen-VL family, different generation) = FULL RUN IN FLIGHT** (launched ~00:20, `nohup`, pid
  was 237226). Mechanism validated (teacher-forced `mask_faithful`, max|Δlogit|=0.0); reuses `paqc_spike`'s audited
  M-RoPE method verbatim. 2-doc smoke was clean + hinted paqkv does WELL vs colqwen (unlike InternVL) — but that's 2
  docs, NOT significant. **The full doc-cluster LB95 decides it.**

## 2. YOUR STEPS (morning)
1. **Check the Qwen2.5-VL full run.** `tail research/paq_qwen25vl_decode_full.log`; coverage:
   `python - <<'PY'\nimport json;r=[json.loads(l) for l in open('research/paq_qwen25vl_results.jsonl')];print(len(r),len({x['doc'] for x in r}),sum(1 for x in r if x.get('paqkv_q25') is not None and x.get('colqwen_q25') is not None))\nPY`
   Expect ~444 rows / 80 docs / 444 paired, 0 skips. **If interrupted/incomplete: just re-run**
   `python scripts/paq_qwen25vl_reader.py --decode` — it is **resume-safe** (dedups by (doc,qi) under the frozen
   `run_manifest_sha`; the frozen meta is chmod-444 at `research/paq_qwen25vl_frozen_meta.json`; the identity gate is
   already PASS). Take the GPU lock discipline (the harness self-manages it).
2. **Compute the verdict:** `python scripts/paq_qwen25vl_reader.py --verdict` → `research/paq_qwen25vl_verdict.json`.
   Read PRIMARY doc-cluster LB95(paqkv_q25 − colqwen_q25) + the label. Pull the same diagnostics used for InternVL
   (means; vs full_q25; cross-reader vs paqkv_8b [CONFOUNDED — secondary only]; recovery where full_q25==1).
3. **Off-meter VERIFY the result** (codex, NON-MAX): is it GENUINE or a method-arm handicap? Give it the InternVL
   verification as a template (`research/reviews/paq_second_vlm_2026-07-22/codex_internvl_result_verification.txt`).
   Scrutinize esp.: the **reduced-budget confound** (Qwen2.5-VL capped at ~52K via image PRE-RESIZE because its
   processor ignores `max_pixels` and its ctx limit is 128K — see the doc PART 2 Phase 1b), and that the identity is
   the **teacher-forced `mask_faithful`** criterion (NOT token-for-token `generate`, which flags a benign fastpath-
   kernel artifact — see Phase 1c). Also sanity-run a CPU sparse-mask audit like the InternVL one if useful.
4. **Analyze in the dedicated doc** (`research/design_notes/paq_internvl_second_reader_2026-07-22.md`, PART 2). Keep
   it OUT of the manuscript.
5. **Bring the human the number + the paper-strategy FORK** (their call): given InternVL = cross-family NULL and
   Qwen2.5-VL = {positive → "transfers within Qwen-VL family, not cross-family"; or negative → method is narrowly
   Qwen3-VL-8B-specific}:
   (a) report the within-family-transfers + cross-family-fails **pair** as a nuanced generality result/limitation;
   (b) report the null(s) as a strengthened mechanistic limitation; (c) drop the 2nd VLM, ship the submittable paper
   as-is; (d) (deferred option) the InternVL matched **budget sweep** (2.5/5/10/20%) — legitimate, but scorer/head
   hunting on the reporting pin is p-hacking (the project's "DEV-derived = diagnostic only" rule). Give your ranked
   recommendation; the paper is submittable TODAY, so a 2nd VLM must clearly help, not delay into risk.

## 3. GUARDRAILS
- Sealed pin UNTOUCHED. DEV-pin control, NOT a new sealed claim. **NO manuscript edit without an explicit human GO.**
- A NULL is reported honestly (identity/coverage failure = INCOMPATIBLE/INCOMPLETE, NOT "did not replicate"; a genuine
  LB95≤0 with clean coverage = READER2_NO_TRANSFER). Never let a null vanish.
- Disclose the reduced-budget confound (Qwen2.5-VL ~52K, InternVL ~36K, vs the native-long 8B): within-reader
  matched-budget comparisons carry the finding; cross-reader-vs-8B is confounded.
- Off-meter for heavy/rigor, NON-MAX; economize.

## 4. KEY PATHS / NUMBERS / COMMITS
- Harnesses (`BASED/scripts/`): **`paq_qwen25vl_reader.py`** (reader-own, M-RoPE, reuses `paqc_spike`; `--verdict`/
  `--decode`/`--identity-check`/`--freeze`/`--selftest`), `paq_internvl_reader.py` (the InternVL analog, done),
  `paq_qwen25vl_spike.py` / `paq_internvl_spike.py` (Phase-0), `paq_qwen25vl_tf_audit_driver.py` (teacher-forced
  audit), `paqc_spike.py` (the audited method — DO NOT edit).
- Qwen2.5-VL artifacts (`BASED/research/`): `paq_qwen25vl_results.jsonl`, `paq_qwen25vl_verdict.json` (after step 2),
  `paq_qwen25vl_identity.json` (PASS, mask_faithful), `paq_qwen25vl_frozen_meta.json` (chmod-444), `paq_qwen25vl_tf_audit.json`.
- InternVL artifacts: `paq_internvl_verdict.json` (−0.067), `paq_internvl_diagnostic.json`, reviews in
  `research/reviews/paq_second_vlm_2026-07-22/`.
- Decision note: `research/design_notes/paq_second_vlm_2026-07-22.md`. Dedicated running doc:
  `research/design_notes/paq_internvl_second_reader_2026-07-22.md`. Memory: `project_based_state.md` NEWEST-48.
- HEAD (BASED) after this handoff commit; both repos pushed to `acbueff/BASED` + `acbueff/based-paq`.

**First move:** poll `research/paq_qwen25vl_decode_full.log` + count rows; if complete → `--verdict` → diagnostics →
off-meter verify → dedicated doc → bring the human the fork. If the run died mid-way, re-run `--decode` (resume-safe).
GPU: the full run holds the lock while active; sealed pin UNTOUCHED.
