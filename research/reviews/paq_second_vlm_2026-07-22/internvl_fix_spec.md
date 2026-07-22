# FIX SPEC — harden `scripts/paq_internvl_reader.py` per Sol's ADJUST-FIRST review

You are codex (off-meter). Apply the fixes below to `/home/andbu/Documents/autoresearch/BASED/scripts/paq_internvl_reader.py`.
An off-meter reviewer (Sol) verdict = ADJUST-FIRST confirmed the harness is otherwise faithful (reader-own selection
genuine; mask/positions match the GPU-validated spike; identity token-exact). Do NOT change those correct parts.
DO NOT run any GPU job (orchestrator owns GPU + re-runs the identity audit). CPU `--selftest` MUST still pass. DO NOT
touch other scripts / the sealed pin / the paper. DO NOT commit. Keep every existing behavior that is not listed below.

Context files: the review is at `scratchpad/redteam_sol_internvl_harness.txt`; the pre-registration/§8.4 spec is in
`research/design_notes/paq_internvl_second_reader_2026-07-22.md §8`. The identity artifact is
`research/paq_internvl_identity.json`.

## FIX A (BLOCKING, Sol #3) — comparator matched per-page resolution + realized-budget logging
In `decode()`, the ColQwen2 comparator currently calls `build_inputs_with_budget(proc, model, item, keep, ...)`
which recomputes tiles/page from `len(keep)` only → reads selected pages at up to ~12× the method's per-page
resolution. FIX: render the comparator pages at the SAME per-page tiling the method's full-doc prefill used
(`tiles_doc`). Concretely call `build_full_inputs_internvl(proc, model, item, keep, target_ctx=TARGET_CTX,
tiles_override=tiles_doc)` (NOT the budget-recomputing path). Then:
- Compute the comparator's realized per-page tile counts from its image-token runs and ASSERT they equal `tiles_doc`
  for each kept page (record a `skip_colq="colq-tile-mismatch"` row instead of crashing if they differ).
- Record on every result row BOTH arms' realized visual-token budgets: `method_realized_frac` (already `realized_frac`)
  and NEW `colq_realized_vis_tokens` + `colq_realized_frac` (kept-page visual tokens / its own ctx). Also record
  `colq_ctx_end`.
- If the comparator's own context would exceed `MODEL_CTX_LIMIT` at `tiles_doc` (rare, few pages), record
  `skip_colq="ctx-overflow"` (do not downshift — matching resolution is the point).

## FIX B (BLOCKING, Sol #5) — preview fails CLOSED
`preview_tok_scores_internvl` currently returns `[0.0]*ctx_end` if no attention was captured (`cap["n"]==0`). A
degenerate all-zero score silently yields an arbitrary selection. FIX: raise a `RuntimeError("preview-capture-empty")`
(or return a sentinel the caller treats as failure). In `decode()`, wrap the preview+select+method-decode so a
preview failure records `skip_method="preview-empty"` (method arm None) and continues — NEVER a silent zero-score
selection. Keep the eager→sdpa toggle + cache-crop in `finally`.

## FIX C (BLOCKING, Sol #4) — decode hard-gates on a matching identity PASS
`decode()` currently asserts only that the frozen meta exists. ADD: before loading the model, require
`research/paq_internvl_identity.json` to exist, have `verdict=="PASS"`, and be BOUND to this run — i.e.
`identity.reader == reader_id`, `identity.code_hash == _self_code_hash()`, `identity.model_revision ==` the resolved
revision (see FIX D), and the frozen-meta `code_hashes` match the current files. Refuse (assert/exit) otherwise. The
verdict's existing identity gate stays; this just prevents spending a full run on an unvalidated build.

## FIX D (Sol #4) — bind model revision/config; require ≥2 DISTINCT docs; restrictive-mask sensitivity in identity
- Resolve and record the model's actual cached snapshot revision (the resolved commit hash under
  `~/.cache/huggingface/hub/models--OpenGVLab--InternVL3_5-8B-HF/snapshots/<rev>`) into BOTH the identity artifact
  (`model_revision`) and the frozen meta (`model_revision`). A helper `_resolved_revision(reader_id)` that globs the
  snapshots dir (assert exactly one) is fine.
- In `_identity_gate_ok`: require `len({r["doc"] for r in rows if not r.get("skip")}) >= 2` (≥2 DISTINCT non-skipped
  docs) in addition to the existing checks, and require `model_revision` binding to match.
- In `identity_check`: for each identity doc ALSO run a RESTRICTIVE-mask decode (block ALL image-context columns,
  keep non-image ctx — mirror the spike's T2b) and record `restrict_changes_output = (restrict_gen != vanilla)`.
  Add to the gate: every non-skipped identity row must have `restrict_changes_output == True` (so an ignored sparse
  mask cannot pass on all-true identity alone). Record the restrict text for provenance.

## FIX E (Sol #5) — row provenance + on-pin validation + INCOMPATIBLE/INCOMPLETE outcomes
- `freeze_meta`: add a `run_manifest_sha` = sha256 over the canonical config (pin_sha, code_hashes, reader,
  model_revision, R, BLOCK, TARGET_CTX, budget_policy, GEN_MAX_NEW). Stamp this `run_manifest_sha` + `max_new` onto
  EVERY result row written by `decode()`.
- `verdict()`: (a) load the frozen meta's `run_manifest_sha`; DROP any result row whose `run_manifest_sha` != the
  frozen one or whose `max_new` != the frozen `GEN_MAX_NEW`, and COUNT+report dropped rows; (b) validate every kept
  row is on-pin: `(cell,doc,qi,qid)` must match a pin entry — reject/report off-pin rows; (c) keep dedup by (doc,qi).
- Outcome labels: split the single `READER2_NO_TRANSFER` into distinct outcomes in `_verdict_label`/`verdict`:
  `INCOMPATIBLE` (identity gate fail), `INCOMPLETE` (power floor n_paired<300 or n_docs<60, OR coverage: dropped/
  off-pin/skip rate too high — define `INCOMPLETE` if paired < 0.9*pin_nq), `READER2_NO_TRANSFER` (genuine:
  identity+coverage OK but LB95≤0), `READER2_TRANSFERS` (positive). The distinction is a HONESTY requirement: a port/
  coverage failure must NOT be reported as "did not replicate."

## Deliverable
Edit `scripts/paq_internvl_reader.py` in place. Extend `--selftest` to cover: the new `_verdict_label` outcomes
(INCOMPATIBLE/INCOMPLETE/NO_TRANSFER/TRANSFERS), the run-manifest drop + on-pin validation logic (pure, with fake
rows), the ≥2-distinct-doc gate, and the restrict_changes_output gate. `python scripts/paq_internvl_reader.py
--selftest` MUST pass on CPU. Do NOT commit. End with a SELF-REPORT: each fix A–E with the line ranges changed, any
spec ambiguity + your decision, and confirm no GPU was run + no other files touched. Write the SELF-REPORT also to
`scratchpad/internvl_fix_selfreport.txt`.
