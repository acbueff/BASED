#!/usr/bin/env python
"""E0/A8 eval ORCHESTRATOR (DEC20 / O20) — the eval-RUN linchpin.

Ties the per-arm eval battery to the 9-bucket verdict. For EACH training seed {42,137,2024} it runs
eval_ruler_official (--scorer-ckpt <that seed's ckpt> --strategy learned --conditions haste) for the arms:

  a8            HEADLINE_A8 (margin ON)           tasks s_niah,mk_niah,mv_niah,vt   [recovery + vt-WIN]
  control       CAPACITY_MATCHED_CONTROL_RT2      tasks s_niah,mk_niah,mv_niah      [needle-supervised comparator]
  bce_only      BCE_ONLY_ABLATION_RT6a            tasks s_niah,mk_niah,mv_niah      [margin-off, A8 corpus]
  a8_deid       de-id CAPACITY control (RT-8c)    tasks s_niah --deid               [paired vs a8 s_niah]
  needle_blind  vt transfer-WIN FLOOR (A8 ckpt)   tasks vt --vt-needle-blind        [floor vs a8 vt]

then: extract_intermediate -> assemble_e0_results (paired-bootstrap CIs) -> per-seed axes -> a CONSERVATIVE
per-seed combine (RT-5d: per-seed MIN governs parity/transfer; worst de-id) -> e0_a8_verdict.classify.

The T2-8a on-corpus-query probe + the LV-Eval-KPR / NoLiMa within-construction cells are OPTIONAL arms
supplied via --ocq-probe-json / lveval / nolima JSONs (built by their own harnesses). If the verdict reaches
node 3 (parity FAIL) the orchestrator FAILS CLOSED unless a real probe result is supplied (never silently
defaults the probe -> avoids a spurious WALL_DEEPER vs INDETERMINATE_TRANSFER).

Modes:
  --plan          print the exact per-seed/per-arm eval commands (no GPU); for review / manual/detached run.
  --run           run the per-arm evals (subprocess, GPU) then assemble + verdict.
  --assemble      given per-arm JSONs already on disk, assemble + verdict (no GPU).
CPU-testable: plan_commands / build_seed_intermediate / combine_axes (scripts/test_eval_e0_a8.py).
"""
import argparse, json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FROZEN_META = os.path.join(ROOT, "e0_a8_frozen_meta.json")
TRAIN_SEEDS = (42, 137, 2024)

_S_MK_MV = ("s_niah", "mk_niah", "mv_niah")
DEFAULT_CTXS = (16384, 32768)     # the frozen D1 recovery/vt cells (16-32K); a GPU-smoke may pass smaller


def cells_for(ctxs, deid_tasks=("s_niah",)):
    """(recovery_cells, w1_kill_cells, deid_cells) for a list of context lengths. Recovery = s/mk/mv x ctx;
    W1-kill = vt x ctx; de-id = deid_tasks x ctx (r1 default s_niah-only; the Tier-B harness extension
    supports mk/mv too — pass --deid-tasks s_niah,mk_niah,mv_niah for the r2 battery)."""
    rec = [f"{t}@{c}" for c in ctxs for t in _S_MK_MV]
    return rec, [f"vt@{c}" for c in ctxs], [f"{t}@{c}" for c in ctxs for t in deid_tasks]


RECOVERY_CELLS, W1_KILL_CELLS, DEID_CELLS = cells_for(DEFAULT_CTXS)   # the frozen default battery

# GPU-smoke knob: the orchestrator trains real ckpts named a8_hardneg_s{seed}.pt; run_hard_negative --smoke
# writes a8_hardneg_SMOKE_s{seed}.pt. Set CKPT_SUFFIX='_smoke' (via --ckpt-suffix) so the smoke run loads the
# smoke ckpts. Empty (the real run) preserves the frozen names.
CKPT_SUFFIX = ""
# r2 (A4, haste_v2_aaai_strengthening_directions §3): the headline/control ckpt STEMS are configurable so the
# A8-blind arm (a8_blind / a8_blindctrl, trained via --blind-head) slots in without code edits. r1 defaults.
HEADLINE_STEM = "a8_hardneg"
CONTROL_STEM = "a8_needlectrl"
BCE_STEM = "a8_bceonly"
# r2 (A1): the ceiling-relative control bar needs the canonical needle-supervised clean.pt evaluated on the
# SAME paired trials (the per-cell achievable ceiling). Fixed checkpoint — no seed/suffix.
CLEAN_REF_CKPT = "learned_token_scorer_clean.pt"
DEID_TASKS_ORCH = ("s_niah",)
CLEAN_REF = False


def ckpt_names(seed):
    """The three trained ckpts for one training seed (matches train_downstream_selector run_hard_negative)."""
    return {"a8": f"{HEADLINE_STEM}{CKPT_SUFFIX}_s{seed}.pt", "control": f"{CONTROL_STEM}{CKPT_SUFFIX}_s{seed}.pt",
            "bce_only": f"{BCE_STEM}{CKPT_SUFFIX}_s{seed}.pt"}


def arm_specs(seed):
    """{arm: (scorer_ckpt, tasks, extra_flags)} for one training seed. a8_deid + needle_blind reuse the a8
    ckpt (they probe the SAME head under a de-id / query-blind transform).

    PAIRING (critical): generate_all_trials seeds ONE rng per (seed) and consumes it in --tasks ORDER, so a
    task's trials depend on which tasks precede it. The paired-bootstrap CIs (a8 vs control on s/mk/mv; a8 vs
    a8_deid on s_niah; a8 vs needle_blind on vt) are only valid if each cell is generated at the SAME
    task-position across the arms that pair on it. So: the a8 arm is SPLIT into a8_recovery (s/mk/mv, so s@0
    mk@1 mv@2 match control/bce_only, and s@0 matches a8_deid) and a8_vt (vt@0, matches needle_blind's vt@0).
    build_seed_intermediate merges a8_recovery + a8_vt back into arms['a8'].

    r2 additions: the OPTIONAL clean_ref arm (--clean-ref; the fixed clean.pt on s/mk/mv at the SAME task
    positions -> paired vs control for the ceiling-relative bar, A1) and a configurable a8_deid task list
    (--deid-tasks; the Tier-B mk/mv de-id keeps the s@0 mk@1 mv@2 positions, so pairing to a8_recovery holds)."""
    ck = ckpt_names(seed)
    deid_tasks = ",".join(DEID_TASKS_ORCH)
    specs = {
        "a8_recovery":  (ck["a8"],       "s_niah,mk_niah,mv_niah", []),
        "a8_vt":        (ck["a8"],       "vt",                     []),
        "control":      (ck["control"],  "s_niah,mk_niah,mv_niah", []),
        "bce_only":     (ck["bce_only"], "s_niah,mk_niah,mv_niah", []),
        "a8_deid":      (ck["a8"],       deid_tasks,               ["--deid"]),
        "needle_blind": (ck["a8"],       "vt",                     ["--vt-needle-blind"]),
    }
    if CLEAN_REF:
        specs["clean_ref"] = (CLEAN_REF_CKPT, "s_niah,mk_niah,mv_niah", [])
    return specs


def out_json(outdir, seed, arm):
    return os.path.join(outdir, f"e0_eval_s{seed}_{arm}.json")


def plan_commands(outdir, seeds=TRAIN_SEEDS, ctx="16384,32768", trial_seeds="42,137,2024",
                  max_examples=20, num_docs=40, python=sys.executable, force=False, selection_overlap=64):
    """The exact per-seed/per-arm eval_ruler_official commands (a list of (seed, arm, argv)).

    selection_overlap (DEFAULT 64): the M1 boundary-overlap fix (F29). WITHOUT it, s_niah collapses at
    length for the query-aware arms (the diagnostic matrix: control s_niah 0.80/0.75 -> 1.00/0.95 with
    overlap=64). ALL arms use the SAME overlap so the paired bootstrap stays valid. The orchestrator's
    original omission of this flag was the cause of the first run's INDETERMINATE_TRAINING on s_niah."""
    cmds = []
    eval_script = os.path.join(ROOT, "scripts", "eval_ruler_official.py")
    for seed in seeds:
        for arm, (ckpt, tasks, extra) in arm_specs(seed).items():
            argv = [python, eval_script, "--scorer-ckpt", ckpt, "--strategy", "learned",
                    "--tasks", tasks, "--context-lengths", ctx, "--conditions", "haste",
                    "--seeds", trial_seeds, "--max-examples", str(max_examples),
                    "--num-docs", str(num_docs), "--selection-overlap", str(selection_overlap),
                    "--out", out_json(outdir, seed, arm)]
            if force:
                argv.append("--force")
            argv += extra
            cmds.append((seed, arm, argv))
    return cmds


def build_seed_intermediate(paths, on_corpus_query_pass=None,
                            recovery_cells=RECOVERY_CELLS, w1_cells=W1_KILL_CELLS, deid_cells=DEID_CELLS):
    """Build the assemble() intermediate for ONE training seed from its 6 per-arm eval JSONs (+ optional OCQ).
    arms['a8'] = recovery cells from a8_recovery (s/mk/mv) MERGED with vt cells from a8_vt (the SPLIT that
    keeps every cell task-position-aligned so the paired bootstrap is valid, see arm_specs). Computes per-cell
    deid_valid = AND over the a8_deid cell's trials' deid_valid flag (a broken de-id -> the assembler excludes
    that cell, RT-8c/D6-3)."""
    from assemble_e0_results import cells_from_ruler
    def _pt(arm):
        return json.load(open(paths[arm])).get("per_trial", [])
    a8 = {**cells_from_ruler(_pt("a8_recovery")), **cells_from_ruler(_pt("a8_vt"))}
    arms = {"a8": a8}
    for arm in ("control", "bce_only", "a8_deid", "needle_blind"):
        arms[arm] = cells_from_ruler(_pt(arm))
    if "clean_ref" in paths:                      # r2 (A1): the ceiling-relative control bar's reference arm
        arms["clean_ref"] = cells_from_ruler(_pt("clean_ref"))
    inter = {"recovery_cells": list(recovery_cells), "w1_kill_cells": list(w1_cells),
             "deid_cells": list(deid_cells), "arms": arms}
    if on_corpus_query_pass is not None:
        inter["on_corpus_query_probe_pass"] = bool(on_corpus_query_pass)
    # per-cell de-id validity from the a8_deid per_trial (condition 'haste')
    dv = {}
    for c in deid_cells:
        vals = [bool(r.get("deid_valid", True)) for r in _pt("a8_deid")
                if r.get("condition") == "haste" and f"{r['task']}@{r.get('ctx_len')}" == c]
        dv[c] = bool(vals) and all(vals)     # empty -> False (non-diagnostic; assembler drops the cell)
    inter["deid_valid"] = dv
    return inter


# ── the conservative per-training-seed combine (RT-5d: per-seed MIN governs) ───────────────────────
def combine_axes(per_seed_axes):
    """Combine the per-training-seed 6-axis dicts into ONE conservative axis vector:
      control_pass    : ALL seeds reproduce ~0.989 (else INDETERMINATE_TRAINING)
      headline_parity : ALL seeds clear parity  (RT-5d: per-seed MIN = the worst seed governs)
      bce_only_parity : ALL seeds (consulted only on a parity-FAIL; margin-destabilization disambiguator)
      deid_capacity   : WORST across seeds (fail dominates; straddle/nondiagnostic -> straddle; else clear)
      transfer_win    : ALL seeds win (a WIN is claimed only if even the worst seed clears the floor+threshold)
      on_corpus_query : ANY seed passes (lenient toward INDETERMINATE_TRANSFER; never over-claim WALL_DEEPER)
    """
    if not per_seed_axes:
        raise ValueError("combine_axes: no per-seed axes")
    def worst_deid(vals):
        if any(v == "fail" for v in vals):
            return "fail"
        if any(v in ("straddle", "nondiagnostic") for v in vals):
            return "straddle"       # both route to INDETERMINATE_CAPACITY; 'straddle' is the reachable proxy
        return "clear"
    return dict(
        control_pass=all(a["control_pass"] for a in per_seed_axes),
        headline_parity=all(a["headline_parity"] for a in per_seed_axes),
        bce_only_parity=all(a["bce_only_parity"] for a in per_seed_axes),
        deid_capacity=worst_deid([a["deid_capacity"] for a in per_seed_axes]),
        transfer_win=all(a["transfer_win"] for a in per_seed_axes),
        on_corpus_query_probe=any(a["on_corpus_query_probe"] for a in per_seed_axes),
    )


def assemble_and_verdict(outdir, seeds, meta, ctxs=DEFAULT_CTXS, on_corpus_query_pass=None, boot_seed=0):
    """Per-seed assemble -> per-seed axes -> conservative combine -> classify. Returns the verdict dict.
    Fail-closed: if the combined parity FAILS and no real on-corpus-query probe was supplied, refuse to
    emit a node-3 bucket (WALL_DEEPER / TRANSFER_WITHOUT_PARITY / INDETERMINATE_TRANSFER hinge on the probe)."""
    from assemble_e0_results import assemble
    import e0_a8_verdict as V
    rec_cells, w1_cells, deid_cells = cells_for(ctxs, deid_tasks=DEID_TASKS_ORCH)
    per_seed_axes, per_seed_assembled = [], {}
    for seed in seeds:
        paths = {arm: out_json(outdir, seed, arm) for arm in arm_specs(seed)}
        inter = build_seed_intermediate(paths, on_corpus_query_pass=on_corpus_query_pass,
                                        recovery_cells=rec_cells, w1_cells=w1_cells, deid_cells=deid_cells)
        res = assemble(inter, meta, seed=boot_seed)
        per_seed_assembled[seed] = res
        per_seed_axes.append(V.derive_axes(res, meta))
    combined = combine_axes(per_seed_axes)
    if not combined["control_pass"]:
        pass   # node 1 -> INDETERMINATE_TRAINING regardless of the probe
    elif not combined["headline_parity"] and on_corpus_query_pass is None:
        raise SystemExit(
            "assemble_and_verdict FAIL-CLOSED: combined parity FAILED but no on-corpus-query (T2-8a) probe "
            "result was supplied. Nodes 3b/3c/3d (INDETERMINATE_TRANSFER / TRANSFER_WITHOUT_PARITY / "
            "WALL_DEEPER) all hinge on the probe — build + pass it via --ocq-probe-json before scoring a "
            "parity-FAIL run (never silently default the probe).")
    bucket = V.classify(**combined)
    return {"verdict": bucket, "combined_axes": combined,
            "per_seed_axes": {s: ax for s, ax in zip(seeds, per_seed_axes)},
            "per_seed_assembled": per_seed_assembled,
            "seeds": list(seeds), "thresholds": meta["thresholds"],
            # red-team MINOR: the ordered verdict tree scores only its 6 axes; the KPR/NoLiMa WITHIN-construction
            # capacity cells (frozen KPR_point_min_DEC15_H2=0.29, DEC15-H2) are a REPORTED leg, NOT a gating
            # axis, and are NOT scored by this orchestrator run. Stamp that explicitly so F37 is never read as
            # covering the within-construction bar. Run eval_lveval --deid / eval_nolima separately + report.
            "within_construction_evaluated": False,
            "within_construction_note": (
                "KPR/NoLiMa within-construction capacity cells (frozen KPR_point_min_DEC15_H2=0.29) are a "
                "REPORTED leg, not a gating axis of the ordered verdict tree; NOT scored by this run.")}


def main():
    ap = argparse.ArgumentParser(description="E0/A8 eval orchestrator (DEC20/O20)")
    ap.add_argument("--mode", choices=["plan", "run", "assemble"], required=True)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "e0_eval"))
    ap.add_argument("--seeds", default=",".join(map(str, TRAIN_SEEDS)), help="TRAINING seeds (ckpt selection)")
    ap.add_argument("--trial-seeds", default="42,137,2024", help="eval TRIAL-sampling seeds")
    ap.add_argument("--context-lengths", default="16384,32768")
    ap.add_argument("--max-examples", type=int, default=20)
    ap.add_argument("--num-docs", type=int, default=40)
    ap.add_argument("--selection-overlap", type=int, default=64,
                    help="M1 boundary-overlap fix (F29); 64 reproduces s_niah at length. 0 = pre-M1 (the first "
                         "run's omission that crushed s_niah). ALL arms share it -> pairing stays valid.")
    ap.add_argument("--ocq-probe-json", default=None,
                    help="T2-8a on-corpus-query probe result (per_trial EM) — required to score a parity-FAIL run")
    ap.add_argument("--ckpt-suffix", default="",
                    help="GPU-smoke: '_smoke' loads the run_hard_negative --smoke ckpts (a8_hardneg_smoke_s*.pt)")
    ap.add_argument("--headline-stem", default="a8_hardneg",
                    help="r2 (A4): the HEADLINE arm's ckpt stem (a8_hardneg = r1 query-aware; a8_blind = the "
                         "1536-dim query-BLIND recovery arm trained via --blind-head).")
    ap.add_argument("--control-stem", default="a8_needlectrl",
                    help="r2 (A4): the capacity-matched control's ckpt stem (a8_needlectrl = r1 query-aware; "
                         "a8_blindctrl = the A2 blind needle control).")
    ap.add_argument("--bce-stem", default="a8_bceonly",
                    help="the BCE-only ablation's ckpt stem (margin-off, headline corpus).")
    ap.add_argument("--clean-ref", action="store_true",
                    help="r2 (A1): add the clean_ref arm — the canonical needle-supervised clean.pt on the SAME "
                         "paired trials — required by the ceiling-relative control bar "
                         "(meta.control_bar.mode='ceiling_relative').")
    ap.add_argument("--deid-tasks", default="s_niah",
                    help="comma list of de-id tasks for the a8_deid arm (Tier-B harness supports "
                         "s_niah,mk_niah,mv_niah; r1 default s_niah).")
    ap.add_argument("--meta", default=FROZEN_META,
                    help="the FROZEN pre-registration to score against (r1 default e0_a8_frozen_meta.json; "
                         "the r2 re-run passes e0_a8_frozen_meta_r2.json).")
    ap.add_argument("--out", default=None, help="write the verdict JSON here (no-clobber)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    global CKPT_SUFFIX, HEADLINE_STEM, CONTROL_STEM, BCE_STEM, CLEAN_REF, DEID_TASKS_ORCH
    CKPT_SUFFIX = args.ckpt_suffix
    HEADLINE_STEM, CONTROL_STEM, BCE_STEM = args.headline_stem, args.control_stem, args.bce_stem
    CLEAN_REF = bool(args.clean_ref)
    DEID_TASKS_ORCH = tuple(t.strip() for t in args.deid_tasks.split(",") if t.strip())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ctxs = tuple(int(c) for c in args.context_lengths.split(",") if c.strip())
    os.makedirs(args.outdir, exist_ok=True)
    meta = json.load(open(args.meta))
    if (meta.get("control_bar") or {}).get("mode") == "ceiling_relative" and not CLEAN_REF:
        raise SystemExit("--meta declares control_bar.mode='ceiling_relative' (r2/A1) but --clean-ref was not "
                         "passed — the bar needs the clean_ref arm on the same paired trials.")

    if args.mode == "plan":
        cmds = plan_commands(args.outdir, seeds, args.context_lengths, args.trial_seeds,
                             args.max_examples, args.num_docs, force=args.force, selection_overlap=args.selection_overlap)
        for seed, arm, argv in cmds:
            print(f"# seed {seed} / {arm}\n" + " ".join(argv) + "\n")
        print(f"[plan] {len(cmds)} eval commands ({len(seeds)} training seeds x 5 arms). "
              f"Run detached (each loads the model); then --mode assemble.")
        return

    ocq = None
    if args.ocq_probe_json:
        ocq = _mean([int(round(float(r["score"]))) for r in
                     json.load(open(args.ocq_probe_json)).get("per_trial", [])]) > 0.05

    if args.mode == "run":
        cmds = plan_commands(args.outdir, seeds, args.context_lengths, args.trial_seeds,
                             args.max_examples, args.num_docs, force=args.force, selection_overlap=args.selection_overlap)
        for seed, arm, argv in cmds:
            print(f"[run] seed {seed} / {arm}: {out_json(args.outdir, seed, arm)}")
            subprocess.run(argv, check=True)

    verdict = assemble_and_verdict(args.outdir, seeds, meta, ctxs=ctxs, on_corpus_query_pass=ocq)
    print(json.dumps({"verdict": verdict["verdict"], "combined_axes": verdict["combined_axes"]}, indent=2))
    if args.out:
        if os.path.exists(args.out) and not args.force:
            raise SystemExit(f"output exists: {args.out} — no-clobber")
        json.dump(verdict, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


def _mean(a):
    return sum(a) / len(a) if a else 0.0


if __name__ == "__main__":
    main()
