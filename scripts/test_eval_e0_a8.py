#!/usr/bin/env python
"""CPU test for the E0/A8 eval ORCHESTRATOR (scripts/eval_e0_a8.py). NO GPU. Covers plan_commands (arm/flag/
ckpt wiring), build_seed_intermediate (deid_valid AND over trials), combine_axes (conservative per-seed MIN),
and assemble_and_verdict end-to-end on SYNTHETIC per-arm eval JSONs (-> EARNED) + the parity-FAIL fail-closed.
Run: `python scripts/test_eval_e0_a8.py`."""
import json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import eval_e0_a8 as O

META = json.load(open(O.FROZEN_META))
assert META["thresholds"].get("transfer_win_point_min") is not None, "META must be frozen for this test"
n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def raises(fn, exc=Exception):
    try:
        fn(); return False
    except exc:
        return True
    except Exception:
        return False


def arr(ones, n=40):
    return [1] * ones + [0] * (n - ones)


# ── 1) plan_commands: 3 seeds x 6 arms (a8 SPLIT into a8_recovery + a8_vt for valid pairing) ─────────
cmds = O.plan_commands("/tmp/e0out", seeds=(42, 137, 2024))
check("plan: 3 seeds x 6 arms = 18 commands", len(cmds) == 18)
by = {(s, a): argv for s, a, argv in cmds}
def _tasks_of(argv):
    return argv[argv.index("--tasks") + 1]
check("plan: a8_recovery uses a8_hardneg_s42 + s/mk/mv (NOT vt)",
      "a8_hardneg_s42.pt" in by[(42, "a8_recovery")] and _tasks_of(by[(42, "a8_recovery")]) == "s_niah,mk_niah,mv_niah")
check("plan: a8_vt uses a8_hardneg_s42 + vt ONLY (task-position 0, aligns with needle_blind)",
      "a8_hardneg_s42.pt" in by[(42, "a8_vt")] and _tasks_of(by[(42, "a8_vt")]) == "vt")
check("plan: PAIRING — a8_vt and needle_blind BOTH run vt as the sole/first task (same rng state -> paired)",
      _tasks_of(by[(42, "a8_vt")]) == "vt" and _tasks_of(by[(42, "needle_blind")]) == "vt")
check("plan: PAIRING — a8_recovery, control, bce_only, a8_deid all lead with s_niah (position 0)",
      _tasks_of(by[(42, "a8_recovery")]).startswith("s_niah") and _tasks_of(by[(42, "control")]).startswith("s_niah")
      and _tasks_of(by[(42, "bce_only")]).startswith("s_niah") and _tasks_of(by[(42, "a8_deid")]) == "s_niah")
check("plan: control arm uses a8_needlectrl_s137 (recovery tasks only)",
      "a8_needlectrl_s137.pt" in by[(137, "control")] and _tasks_of(by[(137, "control")]) == "s_niah,mk_niah,mv_niah")
check("plan: bce_only arm uses a8_bceonly_s2024", "a8_bceonly_s2024.pt" in by[(2024, "bce_only")])
check("plan: a8_deid arm = s_niah + --deid on the a8 ckpt",
      "--deid" in by[(42, "a8_deid")] and "a8_hardneg_s42.pt" in by[(42, "a8_deid")])
check("plan: needle_blind arm = vt + --vt-needle-blind on the a8 ckpt",
      "--vt-needle-blind" in by[(42, "needle_blind")] and "a8_hardneg_s42.pt" in by[(42, "needle_blind")])
check("plan: every command names --conditions haste --strategy learned",
      all("haste" in argv and "learned" in argv for _, _, argv in cmds))


# ── 2) combine_axes: conservative per-seed MIN ──────────────────────────────────────────────────────
A_pass = dict(control_pass=True, headline_parity=True, bce_only_parity=False, deid_capacity="clear",
              transfer_win=True, on_corpus_query_probe=False)
A_fail_parity = {**A_pass, "headline_parity": False}
check("combine: all-pass -> parity True, transfer True",
      O.combine_axes([A_pass, A_pass, A_pass])["headline_parity"] is True)
check("combine: one seed parity-fail -> combined parity False (MIN governs)",
      O.combine_axes([A_pass, A_pass, A_fail_parity])["headline_parity"] is False)
check("combine: one seed transfer-lose -> combined transfer False",
      O.combine_axes([A_pass, {**A_pass, "transfer_win": False}])["transfer_win"] is False)
check("combine: any seed de-id fail -> worst 'fail'",
      O.combine_axes([A_pass, {**A_pass, "deid_capacity": "fail"}])["deid_capacity"] == "fail")
check("combine: de-id straddle/nondiagnostic -> 'straddle' (routes INDETERMINATE_CAPACITY)",
      O.combine_axes([A_pass, {**A_pass, "deid_capacity": "nondiagnostic"}])["deid_capacity"] == "straddle")
check("combine: OCQ probe passes if ANY seed passes (lenient, avoids over-claiming WALL_DEEPER)",
      O.combine_axes([A_pass, {**A_pass, "on_corpus_query_probe": True}])["on_corpus_query_probe"] is True)


# ── 3/4) build_seed_intermediate + assemble_and_verdict end-to-end on synthetic per-arm JSONs ─────────
def write_eval(path, cells_scores, deid_valid_by_cell=None):
    pt = []
    for cell, scores in cells_scores.items():
        task, ctx = cell.rsplit("@", 1)
        for i, s in enumerate(scores):
            rec = {"task": task, "ctx_len": int(ctx), "condition": "haste", "score": s,
                   "seed": 42, "trial_index": i}
            if deid_valid_by_cell and cell in deid_valid_by_cell:
                rec["deid"], rec["deid_valid"] = True, deid_valid_by_cell[cell]
            pt.append(rec)
    json.dump({"per_trial": pt}, open(path, "w"))


REC, VT, DEID = O.RECOVERY_CELLS, O.W1_KILL_CELLS, O.DEID_CELLS


def lay_down_seed(outdir, seed, a8_rec, ctl, vt_a8, vt_blind, deid, bce=None, deid_valid=True):
    write_eval(O.out_json(outdir, seed, "a8_recovery"), {c: a8_rec for c in REC})   # a8 split: recovery cells
    write_eval(O.out_json(outdir, seed, "a8_vt"), {c: vt_a8 for c in VT})           # a8 split: vt cell
    write_eval(O.out_json(outdir, seed, "control"), {c: ctl for c in REC})
    write_eval(O.out_json(outdir, seed, "bce_only"), {c: (bce or a8_rec) for c in REC})
    write_eval(O.out_json(outdir, seed, "a8_deid"), {c: deid for c in DEID},
               deid_valid_by_cell={c: deid_valid for c in DEID})
    write_eval(O.out_json(outdir, seed, "needle_blind"), {c: vt_blind for c in VT})


tmp = tempfile.mkdtemp(prefix="e0test_")
for s in (42, 137, 2024):
    lay_down_seed(tmp, s, a8_rec=arr(39), ctl=arr(39), vt_a8=arr(12), vt_blind=arr(0), deid=arr(38))
inter = O.build_seed_intermediate({a: O.out_json(tmp, 42, a) for a in O.arm_specs(42)})
check("build_seed_intermediate: deid_valid computed True per de-id cell",
      inter["deid_valid"] == {"s_niah@16384": True, "s_niah@32768": True})
verdict = O.assemble_and_verdict(tmp, (42, 137, 2024), META)
check("end-to-end: 3-seed all-clear -> EARNED", verdict["verdict"] == "EARNED")
check("end-to-end: combined axes are conservative-True",
      verdict["combined_axes"]["control_pass"] and verdict["combined_axes"]["headline_parity"]
      and verdict["combined_axes"]["transfer_win"])

# de-id broken (valid=False) on all seeds -> de-id non-diagnostic -> INDETERMINATE_CAPACITY (not EARNED)
tmp2 = tempfile.mkdtemp(prefix="e0test_")
for s in (42, 137, 2024):
    lay_down_seed(tmp2, s, a8_rec=arr(39), ctl=arr(39), vt_a8=arr(12), vt_blind=arr(0), deid=arr(38),
                  deid_valid=False)
v2 = O.assemble_and_verdict(tmp2, (42, 137, 2024), META)
check("end-to-end: broken de-id (valid=False) -> INDETERMINATE_CAPACITY (never a vacuous EARNED)",
      v2["verdict"] == "INDETERMINATE_CAPACITY")

# parity FAIL with NO probe supplied -> fail-closed (refuses to score node 3)
tmp3 = tempfile.mkdtemp(prefix="e0test_")
for s in (42, 137, 2024):
    lay_down_seed(tmp3, s, a8_rec=arr(0), ctl=arr(39), vt_a8=arr(0), vt_blind=arr(0), deid=arr(0), bce=arr(0))
check("end-to-end: parity FAIL without an OCQ probe -> fail-closed SystemExit",
      raises(lambda: O.assemble_and_verdict(tmp3, (42, 137, 2024), META, on_corpus_query_pass=None), SystemExit))
# with an explicit probe-FAIL result, node 3d -> WALL_DEEPER is scorable
v3 = O.assemble_and_verdict(tmp3, (42, 137, 2024), META, on_corpus_query_pass=False)
check("end-to-end: parity FAIL + probe FAIL supplied -> WALL_DEEPER", v3["verdict"] == "WALL_DEEPER")

print(f"\nPASS {n_pass}/{n_pass} eval_e0_a8 orchestrator CPU tests.")
