# HANDOFF — BASED-MM PAQ: does the paper need a SECOND VLM? (investigate → implement) — 2026-07-22

You are the **orchestration agent** (Opus, long-context) taking over the BASED-MM PAQ project. The core research is
**DONE and submission-ready**; your mission is one specific, bounded enhancement question: **do we need to add a
second VLM (reader) to the paper, and if so, do it cheaply and honestly?** Read this whole file, the retro
`retro/RETRO_2026-07-22_finalize_complete.md`, and the last ~15 bus entries (`research/MM_LANES/CROSS_LANE_LOG.md`),
then act. This prompt is self-contained; you have no prior context beyond it.

---

## 0. OPERATING MODEL (how this project runs — obey exactly)
- **Host** `fenhabbanis`, 1× RTX PRO 6000 **96 GB**. Python `/home/andbu/miniconda3/envs/ml/bin/python`. **Force
  IPv4** (broken IPv6 hangs Python — the scripts do this at import). Cached loads use `HF_HUB_OFFLINE=1
  TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1`, **EXCEPT ColQwen2** which needs `HF_HUB_OFFLINE=0
  HF_HUB_DISABLE_XET=1` + IPv4 (`colqwen_loader_fix` handles this at import).
- **You own**: git, the GPU lock (`/home/andbu/Documents/autoresearch/.haste_gpu.lock` — write PID before any GPU
  job, self-clear on exit; the sealed harness also self-manages `BASED/.haste_gpu.lock` and treats live contention
  as FATAL), the bus (`research/MM_LANES/CROSS_LANE_LOG.md`), and monitors. GPU jobs run in the background; poll a
  completion marker or use a read-only file-watcher.
- **Agent roles** (economize on-meter Claude — org spend is CONSTRAINED):
  - **Heavy engineering / building** = **Fable** (an on-meter Claude subagent) OR the **off-meter cross-family code
    lane = codex** via `cursor-agent` (preferred for economy on mechanical/well-specified edits).
  - **Cross-family review / red-team** = **off-meter Sol/codex** via
    `/home/andbu/.local/bin/cursor-agent -p -f --trust --output-format text --model <MODEL> "<prompt>"`.
    Sol = `gpt-5.6-sol-xhigh`; codex = `gpt-5.3-codex-high`. (`cursor-agent` can read/edit files + run commands with
    `-f --trust`; run it from `/home/andbu/Documents/autoresearch` so it sees both `BASED/` and `BASED-PAQ-paper/`.)
  - **⚠️ HARD PERMANENT RULE — NEVER use MAX mode** for ANY cursor-agent call. The real toggle is `maxMode` in
    `~/.cursor/cli-config.json` (TWO places: top-level + inside `model`). It is currently `false`; **verify
    `grep maxMode ~/.cursor/cli-config.json` is `false` in both places before every cursor-agent call.** A non-max
    model name is NOT enough — the config toggle overrides it. (See `[[feedback_cursor_no_max_mode]]`.)
- **Git**: commit durably as you go; trailer `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
  Both repos are now PUSHED to the human's GitHub (`acbueff/BASED` and `acbueff/based-paq`); push new commits only
  when the human asks, but keep committing locally.
- **Autonomy**: you may run the investigation + any authorized implementation autonomously; **route the go/no-go
  decision and any scope expansion to the human**, and route rigor/red-team to off-meter Sol/codex.

## 1. THE PROJECT & WHERE IT STANDS (the mandate is MET — this is an ENHANCEMENT, not a fix)
**Method — PAQ-KV ("prefill once, ask many").** A **training-free, index-free, single-model, reversible** below-page
KV-block selection method for multi-query long-document visual QA, read by a **frozen Qwen3-VL-8B**. One long
document is prefilled ONCE into the reader's KV cache and RETAINED; per query, the reader's OWN question→content
attention scores 64-token page-aligned KV blocks; the top ~5% are kept and the answer is decoded under a **4D
restricted-attention mask over the intact cache — no gather, so every M-RoPE position stays the model's own**. No
re-read, no second model, no index; nothing discarded, so selection is fully **reversible**.

**Mandate (human, NON-NEGOTIABLE):** submit a METHOD that BEATS the baselines on accuracy, doc-cluster LB95>0.
**STATUS = MET and CONFIRMED OUT-OF-SAMPLE:**
- MMLongBench-Doc, matched 5% budget, vs **ColQwen2-fresh** (a 2.246B trained visual retriever, corrected loader):
  **DEV** (80 docs/444q) paqkv **0.4042 vs 0.3282 = +0.077 [doc-cluster LB95 +0.040]**; **SEALED** (fresh, disjoint
  45 docs/244q, evaluated EXACTLY ONCE) **0.3957 vs 0.3202 = +0.0755 [LB95 +0.0290] → MANDATE_CONFIRMED**.
- Also beats BM25 (+0.193 [LB95 +0.152]) and a training-free CAPS-style expert-head control (+0.048 [LB95 +0.009],
  thin). Budget-robust (2.5/5/10%). Mechanism adversarially audited (query-dependent +0.329, query-specific +0.698,
  reversible +0.379, below-page>page +0.054). **No speed win** (systems: ~2.25× slower than ColQwen2, ~730× more
  per-doc state, ~11× faster than full-context) — the win is simplicity + reversibility, not throughput.
- **LongDocURL**: matched HOLD (+0.019, LB95 −0.019), reported as a limitation; scoped paper is MMLongBench-only.

**Paper**: `../BASED-PAQ-paper/paq_aaai.tex` (AAAI-27, HEAD `5f33759`, pushed) — **submission-ready**, body ≤6pp,
Sol-signed-off, all over-claims removed. The only human-side steps before actual submission: remove the local
XeTeX build shim (documented in the .tex header) for the official pdflatex build, then submit.

## 2. YOUR MISSION — the second-VLM question
Every result is a **Qwen3-VL-8B case study**. The paper honestly discloses this as a limitation: *"Single reader.
All results are a Qwen3-VL-8B case study; generalization to other VLMs is untested."* **This is the single most
likely reviewer attack.** Your job:
1. **DECIDE whether a second VLM is worth adding** (given: the paper is submittable as-is; deadline is weeks+; org
   Claude spend is constrained; and the enhancement must not endanger the confirmed result or the honest framing).
2. **If yes, add it — cheaply, honestly, and pre-registered** — and fold a generality result into the paper.
3. **If no, say so with a crisp rationale** (and optionally strengthen the limitation's framing instead).

## 3. WHY THIS IS NON-TRIVIAL (the method is architecturally coupled to the reader)
PAQ-KV is not a standalone selector you can bolt onto any reader. It uses (a) the reader's OWN attention to score
blocks (per-layer forward hooks, eager attention during the preview), and (b) a **4D restricted-attention masked
decode over the reader's retained KV cache with M-RoPE positions preserved** (no gather). All of this is specific to
Qwen3-VL's attention/cache/position machinery. A different VLM family (InternVL, Qwen2.5-VL, Gemma-3-VL, …) has
different attention modules, KV-cache objects, visual-token geometry, and rotary/position schemes. So "add a second
VLM" splits into two very different efforts — see §5.

## 4. WHAT ALREADY EXISTS (reuse first — this de-risks everything)
- **`scripts/paq_reader2_generality.py`** — a BUILT, `--reader`-parameterized **second-reader harness** (read its
  docstring first). Design: **SELECT on the 8B** (byte-identical to the frozen screen/top-up config), **DECODE on a
  DIFFERENT reader** via the same restricted-attention-mask mechanism, and compare against the SAME deployable
  comparator re-run under that reader (ColQwen2 top-pages at matched 5%, cached per-page scores, fresh read). Arms:
  `paqkv_sel_r2` (method), `colqwen_r2` (comparator), `full_r2` (reference), `random_r2` (optional control). It has
  a `--freeze` frozen-meta discipline (`--decode` refuses without it), a `--identity-check` (chunked-vs-single-shot
  prefill, run on the 8B FIRST), and chunked prefill for big readers. Caveat baked in: it maps the 8B-derived
  selection onto reader-2's token stream **exactly if the visual-token geometry matches (same processor family),
  else per-page proportional (recorded)** — so a non-Qwen reader gets a coarser (per-page) selection map.
- **`research/paq_reader2_selections.json`** — the banked per-query 8B selections (216 KB). The 8B identity-gate was
  validated in a prior session; the actual 2nd-reader DECODE was deferred (Qwen3-VL-32B = 66 GiB, 6.5 h, memory-tight).
- **🎯 KEY FINDING (changes the cost calculus): a genuinely non-Qwen 8B reader is ALREADY CACHED.**
  `~/.cache/huggingface/hub` contains **`OpenGVLab/InternVL3_5-8B-HF`** (InternVL3.5-8B — different family, 8B, fits
  96 GB easily, no 32B memory pain) — this is BOTH cheaper than the deferred 32B AND the STRONGER "generalizes
  across VLM families" claim. Also cached: **`Qwen/Qwen2.5-VL-7B-Instruct`** (same-family, different-generation — a
  cheap intermediate control), `google/gemma-3-27b-it`, `Qwen/Qwen2.5-Omni-7B`, `OpenGVLab/InternOmni`. NOT cached:
  Qwen3-VL-32B. **Prefer InternVL3.5-8B as the second reader** unless investigation says otherwise.

## 5. THE TWO FRAMINGS (know the difference before you spend)
- **(A) Selection-transfer control** — CHEAP, harness exists (`paq_reader2_generality.py`). Tests: does PAQ-KV's
  *selection* (the content it picks), read by a DIFFERENT reader, still beat the deployable comparator's selection
  read by that reader? Supports "the beat is a property of the SELECTION, not a Qwen3-VL-8B artifact." Cross-family
  caveat: the selection maps per-page proportionally onto a non-Qwen reader (coarser). Cheapest credible answer to
  the reviewer attack.
- **(B) Full-method port** — HEAVY. Re-implement PAQ-KV's attention-preview + 4D restricted-attention masked decode +
  M-RoPE-no-gather on a SECOND architecture. Tests the FULL method (selection + reversible masked decode) end-to-end
  on a second reader. Strongest claim, but a real engineering port (architecture-specific hooks/cache/positions);
  risk of weeks of work + subtle correctness pitfalls (the Qwen3-VL version took an OOM-safety + identity-audit
  effort to get right — see the retro). Only pursue if (A) is judged insufficient AND the human authorizes the cost.

## 6. THE INVESTIGATION (do this FIRST — decision-first, before any GPU/port)
Produce a short **design/decision note** (`research/design_notes/paq_second_vlm_2026-07-22.md`) answering:
1. **Reviewer-risk assessment.** How much does "single reader" actually threaten an AAAI-27 accept, given the paper
   already discloses it + the result is out-of-sample confirmed? (Use off-meter Sol/codex as reviewer-simulators;
   optionally a quick literature/venue-norms check on whether single-backbone VLM case studies are accepted.)
2. **Which framing suffices** to convert the limitation into a generality claim — (A) transfer-control, (B) full
   port, or "neither; strengthen the limitation prose instead"? What does each BUY vs COST?
3. **Which reader(s).** InternVL3.5-8B (non-Qwen, cross-family, cached) vs Qwen2.5-VL-7B (same-family control, cheap)
   vs both (a two-point generality curve is a strong, cheap story). Rank by claim-strength/cost.
4. **Cost estimate** (GPU-hours, engineering) for the recommended path, and the honesty design (frozen bar,
   doc-cluster LB95, adversarial imputation, DEV-pin generality control — NOT a new sealed claim unless the human
   wants a fresh sealed protocol).
5. **Recommendation + a pre-declared decision gate** (e.g., "run (A) on InternVL3.5-8B; if paqkv_sel_r2 − colqwen_r2
   doc-cluster LB95 > 0 → fold a generality paragraph; if it straddles → report honestly as a partial/− generality
   result or keep the limitation; do NOT let a null result silently disappear").
**Red-team the note off-meter (Sol + codex, NON-MAX)** and **bring the recommendation + go/no-go to the human**
before any multi-day work. A cheap (A)-on-InternVL run (likely ~2–6 GPU-h given the harness + cached weights) may be
low-regret enough to run first and let the RESULT inform the decision — propose that if you judge it so.

## 7. IMPLEMENTATION (only after the go — agentic plan)
When authorized, run it like the finalize ran (it worked):
- **Build/port** (coding): reuse `paq_reader2_generality.py`. For framing (A) + InternVL3.5-8B, the work is: wire the
  `--reader` swap to load InternVL (its own processor/attn), map the banked 8B selection onto InternVL's token
  geometry (per-page proportional; record the mapping), and validate the `--identity-check` on the new reader.
  Dispatch this to **codex (off-meter) or Fable** with a tight spec + HARD CONSTRAINTS (freeze the bar before GPU;
  do not change any existing number; reuse the banked selections; doc-cluster LB95 + adversarial imputation). For
  framing (B), scope a real port with an identity audit (all-true-mask == native decode) BEFORE trusting any number.
- **Run** (engineer/GPU): you own the GPU lock + the runs; identity-check FIRST, then the arms; resume-safe; poll a
  marker/watcher. Watch VRAM (InternVL3.5-8B ≈ 16–20 GiB weights, comfortable on 96 GB).
- **Verify** (review): off-meter Sol/codex (NON-MAX) adversarially review the harness + the result BEFORE folding
  anything into the paper; recompute the LB95 with the frozen `paq.cluster_lb95`.
- **Fold into the paper** (only a CONFIRMED, honestly-scoped result): add a generality paragraph/row; update the
  "Single reader" limitation; keep the body ≤7pp (move detail to the appendix — the trim plan is in the git log). A
  final off-meter Sol sign-off on the assembled paper before any re-submission.

## 8. KEY PATHS / SCRIPTS / NUMBERS
Scripts (`BASED/scripts/`): **`paq_reader2_generality.py`** (2nd-reader harness — START HERE), `paqc_spike.py` (the
PAQ-KV method: `build_full_inputs`/`prefill_context`/`preview_tok_scores`/`block_scores_from_tokens`/`select_blocks`/
`restricted_decode`), `kg1_screen.py` (reader load — `MODEL_ID="Qwen/Qwen3-VL-8B-Instruct"`, `load_reader`,
`render_context`, `IMAGE_ROOT="data/mmlongbench/mmlb_image"`), `colqwen_loader_fix.py` (corrected ColQwen2 — the
comparator), `mmlb_scoring.py` (accuracy scorer), `qselect_kv.py` (budget selection), `paq.py` (`cluster_lb95` — THE
statistic), `paq_sealed_final.py` (the sealed one-touch harness — DO NOT re-run; the sealed claim is DONE).
Artifacts (`BASED/research/`): `paq_reader2_selections.json` (banked 8B selections), `paq_sealed_final_sealed_verdict.json`
(the confirmed sealed result), `paq_colqwen_corrected_beat.json`, `paq_bm25_verdict.json`, `paq_caps_verdict.json`,
`paq_retrieval_scores.json` (cached ColQwen2 per-page scores — reused by the 2nd-reader comparator). Reviews:
`research/reviews/paq_sealed_signoff_2026-07-19/`. Pins: DEV `research/paq_confirm_pin.json` (80 docs/cell); **SEALED
`research/paqb_fresh_pin.json` (chmod-444, sha `1def7439…`, evaluated ONCE, UNTOUCHED — DO NOT read/run against it)**.
Paper: `../BASED-PAQ-paper/paq_aaai.tex` (HEAD `5f33759`). Memory: `project_based_state.md` NEWEST-46.

## 9. HARD GUARDRAILS
- **DO NOT touch the sealed pin** (`paqb_fresh_pin.json`) or re-run `paq_sealed_final.py`. The sealed claim is DONE
  and confirmed; a second-VLM result is a **DEV-pin generality control**, not a new sealed one-shot — unless the
  human explicitly authorizes a fresh sealed protocol for reader-2.
- **DO NOT re-open or weaken the confirmed result.** A second VLM is additive. If it comes back null/negative, report
  it honestly (it does not erase the confirmed Qwen3-VL-8B beat) — never let a null silently vanish.
- **Honesty is non-negotiable**: freeze bars before GPU, doc-cluster `cluster_lb95`, adversarial worst-case
  imputation, exact-artifact provenance. Every claim survives an off-meter adversarial pass before it enters the paper.
- **Economize** (off-meter for review/mechanical code; NON-MAX always) and **route the go/no-go + any scope expansion
  to the human**. The paper is submittable TODAY — a second VLM must clearly improve it, not delay it into risk.

**First moves:** read `paq_reader2_generality.py` + `paq_reader2_selections.json`; confirm InternVL3.5-8B + Qwen2.5-VL-7B
are loadable; draft the §6 decision note; red-team it off-meter (NON-MAX); bring the human the recommendation + go/no-go.
GPU idle, lock free, sealed pin UNTOUCHED, both repos pushed, HEAD (BASED) `2364337`.
