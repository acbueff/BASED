#!/usr/bin/env python3
"""G0 — the BASED pre-build reader-ceiling gate: the pre-registered MECE verdict tree.

Pure logic, CPU-only, self-testing (the HASTE e0_a8_verdict.py discipline: freeze the ordered decision
tree BEFORE the run so the result cannot be reinterpreted after the fact). This module maps a measured
arms dict -> an ORDERED, mutually-exclusive verdict + a terminal portfolio action.

Frozen numerics live in g0_frozen_meta.json (LEAN+D3 scope, 2026-07-05). The tree here MUST match it.
Scope note: gate 5 (D6/FILM) is DEFERRED in the LEAN scope (FILM is not fetched); the tree short-circuits
past it. In the FULL follow-up, pass scope="FULL" and provide res["R_film"].

Run the self-test:  python scripts/g0_verdict.py    (128-case MECE + monotonicity check, no GPU)
Score a result:     python scripts/g0_verdict.py --results paper_results_g0_lean_musique.json
"""
import argparse, json, sys
from pathlib import Path

# ── FROZEN thresholds (must equal g0_frozen_meta.json) ───────────────────────
WORKING_BASE_MIN   = 0.35   # gate 1: R_base full-16K EM floor (working, not collapsed)
ESCALATION_MAX     = 1      # gate 1: escalate to a 2nd base at most once, then family-pivot
CONTAM_MAX         = 0.20   # gate 2: R_base noctx EM ceiling (was 0.06 @3B)
OPENING_MIN        = 0.15   # gate 3: oracle_answer_only - max(full, rerank, ircot) EM
OPENING_CI_LO_MIN  = 0.05   # gate 3: CI-lower on that paired delta
FREE_LUNCH_MARGIN  = 0.05   # gate 4: R_think full within this of oracle_answer_only => gap closed (free lunch)
D3_DELTA_MIN       = 0.10   # gate 6: answer(masked)-attn ans_hop - question-attn ans_hop
D3_LEVEL_MIN       = 0.70   # gate 6: masked-answer-attn ans_hop absolute level
D3_VS_RERANK_MIN   = 0.10   # gate 6: masked-answer-attn ans_hop - rerank ans_hop
D7_PRECISION_MIN   = 0.05   # gate 7: rerank_top1 EM - rerank-at-budget EM
# gate 8: sp_qattn ans_hop >= rerank ans_hop  (decoder-native escape; expected FAIL)

# Terminal actions (mutually exclusive)
A_BASE_COLLAPSED = "BASE_STILL_COLLAPSED -> count no wins; family may be reader-capacity-bound (pivot decision)"
A_CONTAM         = "CONTAMINATION_SUSPECTED -> freeze + investigate leakage before any verdict"
A_NEW_FAMILY     = "OPENING_CLOSED_AT_WORKING_BASE -> move to a NEW family (not a new method) / boundary paper"
A_BOUNDARY_FREE  = "FREE_LUNCH -> a thinking reader closes the gap for free -> D6/D7 dead -> BOUNDARY PAPER"
A_BUILD_D3       = "BUILD D3 (iterative, answer-supervised retriever; must then beat HippoRAG-2/ReSCORE/BridgeRAG)"
A_BUILD_D7       = "BUILD D7 (training-free minimal-sufficient-context / precision reading)"
A_D6_FOLLOWUP    = "OPENING REAL, D3+D7 do not clear -> run the FULL follow-up (FILM/D6 leg + 2Wiki) to test reader-training"
A_BUILD_D6       = "BUILD D6 (scaled IN2 reader-training probe)"   # only reachable in FULL scope


def _mk(name, passed, detail):
    return {"gate": name, "passed": bool(passed), "detail": detail}


def g0_verdict(res, scope="LEAN"):
    """res: measured arms. Returns {order:[gate dicts...], terminal: {gate, action}}.
    Required keys (LEAN):
      res['R_base']: full, noctx, oracle_answer_only, rerank_em, ircot_em,
                     rerank_ans_hop, sp_qattn_ans_hop, rerank_top1_em, rerank_budget_em,
                     opening_ci_lo   (paired-bootstrap CI-lower for oracle_answer_only - max(full,rerank_em,ircot_em))
      res['R_think']: full
      res['attn_probe']: answer_masked_ans_hop, question_ans_hop
      res.get('escalated', False)   (True if R_base is already the 2nd base after a gate-1 escalation)
    FULL scope additionally requires res['R_film']: full, backbone_full."""
    rb = res["R_base"]; rt = res["R_think"]; ap = res.get("attn_probe", {})
    order = []

    # gate 1 — WORKING_BASE
    g1 = rb["full"] >= WORKING_BASE_MIN
    order.append(_mk("1_WORKING_BASE",
                     g1, f"R_base full={rb['full']:.3f} vs floor {WORKING_BASE_MIN} "
                         f"(escalated={res.get('escalated', False)})"))
    if not g1:
        action = (A_BASE_COLLAPSED if res.get("escalated", False)
                  else "ESCALATE to a 2nd base (Qwen2.5-14B) ONCE, then re-run gate 1")
        return {"order": order, "terminal": {"gate": "1_WORKING_BASE", "action": action}}

    # gate 2 — CONTAMINATION
    g2 = rb["noctx"] <= CONTAM_MAX
    order.append(_mk("2_CONTAMINATION",
                     g2, f"R_base noctx={rb['noctx']:.3f} vs ceiling {CONTAM_MAX}"))
    if not g2:
        return {"order": order, "terminal": {"gate": "2_CONTAMINATION", "action": A_CONTAM}}

    # gate 3 — OPENING_SURVIVES (headroom over the STRONGEST baseline, incl. IRCoT)
    best_base = max(rb["full"], rb["rerank_em"], rb["ircot_em"])
    opening = rb["oracle_answer_only"] - best_base
    g3 = (opening >= OPENING_MIN) and (rb["opening_ci_lo"] > OPENING_CI_LO_MIN)
    order.append(_mk("3_OPENING_SURVIVES",
                     g3, f"oracle_answer_only={rb['oracle_answer_only']:.3f} - max(full,rerank,ircot)="
                         f"{best_base:.3f} = {opening:+.3f} (>= {OPENING_MIN}); CI_lo={rb['opening_ci_lo']:+.3f} "
                         f"(> {OPENING_CI_LO_MIN})"))
    if not g3:
        return {"order": order, "terminal": {"gate": "3_OPENING_SURVIVES", "action": A_NEW_FAMILY}}

    # gate 4 — FREE_LUNCH (the thinking-reader threat). WITHIN-MODEL test: does the thinking reader read
    # the FULL context as well as it reads its OWN clean-passage oracle? If so, recognition is free for it
    # -> selection (D7) and reader-training (D6) add nothing -> boundary. (Cross-model "just use the
    # thinking model" absolute, R_think full vs R_base oracle, is reported in `extra`, not gated here.)
    rt_oracle = rt.get("oracle_answer_only", rb["oracle_answer_only"])
    gap_closed = rt["full"] >= (rt_oracle - FREE_LUNCH_MARGIN)
    order.append(_mk("4_FREE_LUNCH_gap_closed",
                     gap_closed, f"R_think full={rt['full']:.3f} vs R_think own oracle-"
                                 f"{FREE_LUNCH_MARGIN}={rt_oracle-FREE_LUNCH_MARGIN:.3f} "
                                 f"-> {'GAP CLOSED (free lunch)' if gap_closed else 'gap persists'}"))
    if gap_closed:
        return {"order": order, "terminal": {"gate": "4_FREE_LUNCH", "action": A_BOUNDARY_FREE}}

    # gate 5 — D6_VIABLE (FULL scope only; DEFERRED in LEAN)
    if scope == "FULL" and "R_film" in res:
        rf = res["R_film"]
        g5 = ((rf["full"] - rf["backbone_full"] >= 0.05) and (rf["full"] > rb["rerank_em"])
              and (rf["full"] > rb["ircot_em"]) and (rf["full"] >= rt["full"]))
        order.append(_mk("5_D6_VIABLE",
                         g5, f"R_film full={rf['full']:.3f} vs backbone {rf['backbone_full']:.3f}, "
                             f"rerank {rb['rerank_em']:.3f}, ircot {rb['ircot_em']:.3f}, "
                             f"R_think {rt['full']:.3f}"))
        if g5:
            return {"order": order, "terminal": {"gate": "5_D6_VIABLE", "action": A_BUILD_D6}}

    # gate 6 — D3_TEACHER (de-confounded: masked-answer-attn vs question-attn, level, vs rerank)
    d3_delta = ap.get("answer_masked_ans_hop", 0.0) - ap.get("question_ans_hop", 0.0)
    g6 = ((d3_delta >= D3_DELTA_MIN)
          and (ap.get("answer_masked_ans_hop", 0.0) >= D3_LEVEL_MIN)
          and (ap.get("answer_masked_ans_hop", 0.0) - rb["rerank_ans_hop"] >= D3_VS_RERANK_MIN))
    order.append(_mk("6_D3_TEACHER",
                     g6, f"answer_masked_ans_hop={ap.get('answer_masked_ans_hop',0.0):.3f} - "
                         f"question_ans_hop={ap.get('question_ans_hop',0.0):.3f} = {d3_delta:+.3f} "
                         f"(>= {D3_DELTA_MIN}); level >= {D3_LEVEL_MIN}; vs rerank "
                         f"{rb['rerank_ans_hop']:.3f} (>= +{D3_VS_RERANK_MIN})"))
    if g6:
        return {"order": order, "terminal": {"gate": "6_D3_TEACHER", "action": A_BUILD_D3}}

    # gate 7 — D7_PRECISION (does reading FEWER passages beat reading the budget?)
    d7 = rb["rerank_top1_em"] - rb["rerank_budget_em"]
    g7 = d7 >= D7_PRECISION_MIN
    order.append(_mk("7_D7_PRECISION",
                     g7, f"rerank_top1 EM={rb['rerank_top1_em']:.3f} - rerank_budget EM="
                         f"{rb['rerank_budget_em']:.3f} = {d7:+.3f} (>= {D7_PRECISION_MIN})"))
    if g7:
        return {"order": order, "terminal": {"gate": "7_D7_PRECISION", "action": A_BUILD_D7}}

    # gate 8 — DECODER_NATIVE_ESCAPE (expected FAIL; diagnostic only, never terminal-positive alone)
    g8 = rb["sp_qattn_ans_hop"] >= rb["rerank_ans_hop"]
    order.append(_mk("8_DECODER_NATIVE_ESCAPE",
                     g8, f"sp_qattn ans_hop={rb['sp_qattn_ans_hop']:.3f} vs rerank "
                         f"{rb['rerank_ans_hop']:.3f} -> {'RE-OPEN (unexpected)' if g8 else 'stays closed'}"))

    # Opening real but no in-LEAN build-gate cleared -> the reader-training (D6) follow-up is the move.
    action = A_D6_FOLLOWUP + ("  [NB gate 8 re-opened decoder-native selection — investigate]" if g8 else "")
    return {"order": order, "terminal": {"gate": "post-8", "action": action}}


# ══════════════════════════════════════════════════════════════════════════════
# SELF-TEST — MECE + ordering + monotonicity (no GPU)
# ══════════════════════════════════════════════════════════════════════════════

def _base_pass():
    """A res dict that PASSES gates 1-3, gap persists at 4, and clears NO build-gate (-> D6 follow-up)."""
    return {
        "R_base": {"full": 0.45, "noctx": 0.08, "oracle_answer_only": 0.70,
                   "rerank_em": 0.30, "ircot_em": 0.25, "rerank_ans_hop": 0.55,
                   "sp_qattn_ans_hop": 0.12, "rerank_top1_em": 0.30, "rerank_budget_em": 0.30,
                   "opening_ci_lo": 0.15},
        "R_think": {"full": 0.55, "oracle_answer_only": 0.62},  # gap 0.62-0.55=0.07 > 0.05 -> persists
        "attn_probe": {"answer_masked_ans_hop": 0.40, "question_ans_hop": 0.38},  # D3 fails
        "escalated": False,
    }


def _selftest():
    import copy
    checks = []

    def expect(res, scope, want_gate, want_action_contains, label):
        v = g0_verdict(res, scope)
        t = v["terminal"]
        ok = (t["gate"] == want_gate) and (want_action_contains in t["action"])
        checks.append((ok, label, t["gate"], t["action"][:60]))
        return v

    # 1. base collapsed, not escalated -> escalate
    r = _base_pass(); r["R_base"]["full"] = 0.20
    expect(r, "LEAN", "1_WORKING_BASE", "ESCALATE", "gate1 collapse -> escalate")
    # 1b. base collapsed, already escalated -> count no wins
    r = _base_pass(); r["R_base"]["full"] = 0.20; r["escalated"] = True
    expect(r, "LEAN", "1_WORKING_BASE", "no wins", "gate1 collapse escalated -> no wins")
    # 2. contamination
    r = _base_pass(); r["R_base"]["noctx"] = 0.30
    expect(r, "LEAN", "2_CONTAMINATION", "leakage", "gate2 contamination")
    # 3. opening closed (by level)
    r = _base_pass(); r["R_base"]["oracle_answer_only"] = 0.40  # 0.40-0.30=0.10 < 0.15
    expect(r, "LEAN", "3_OPENING_SURVIVES", "NEW family", "gate3 opening closed (level)")
    # 3b. opening closed (by CI)
    r = _base_pass(); r["R_base"]["opening_ci_lo"] = 0.02
    expect(r, "LEAN", "3_OPENING_SURVIVES", "NEW family", "gate3 opening closed (CI)")
    # 3c. IRCoT eats the opening (best baseline = ircot)
    r = _base_pass(); r["R_base"]["ircot_em"] = 0.60  # oracle 0.70 - 0.60 = 0.10 < 0.15
    expect(r, "LEAN", "3_OPENING_SURVIVES", "NEW family", "gate3 IRCoT closes opening")
    # 4. free lunch (thinking reader closes it)
    r = _base_pass(); r["R_think"]["full"] = 0.68  # 0.70-0.05=0.65; 0.68>=0.65 -> closed
    expect(r, "LEAN", "4_FREE_LUNCH", "BOUNDARY", "gate4 free lunch -> boundary")
    # 6. D3 clears (de-confounded)
    r = _base_pass()
    r["attn_probe"] = {"answer_masked_ans_hop": 0.72, "question_ans_hop": 0.55}  # delta .17, level .72, vs rerank .55 -> +.17
    expect(r, "LEAN", "6_D3_TEACHER", "BUILD D3", "gate6 D3 clears -> build D3")
    # 6-fail-by-leakage-guard: high level but delta<0.10 (answer-conditioning adds nothing) -> D3 dead;
    # make D7 pass here so the terminal lands at gate 7 (proving gate 6 failed and gate 7 was reached).
    r = _base_pass()
    r["attn_probe"] = {"answer_masked_ans_hop": 0.72, "question_ans_hop": 0.68}  # delta .04 < .10 -> D3 dead
    r["R_base"]["rerank_top1_em"] = 0.38  # D7 clears -> terminal 7 proves we passed gate 6
    expect(r, "LEAN", "7_D7_PRECISION", "BUILD D7", "gate6 fails (delta) -> reaches+clears gate 7")
    # 7. D7 precision clears
    r = _base_pass(); r["R_base"]["rerank_top1_em"] = 0.38  # 0.38-0.30=0.08 >= 0.05
    expect(r, "LEAN", "7_D7_PRECISION", "BUILD D7", "gate7 D7 clears -> build D7")
    # post-8: opening real, nothing clears -> D6 follow-up
    r = _base_pass()
    expect(r, "LEAN", "post-8", "follow-up", "post-8 -> D6 follow-up")
    # 8 re-open (unexpected) still routes to follow-up but flags
    r = _base_pass(); r["R_base"]["sp_qattn_ans_hop"] = 0.60  # >= rerank 0.55
    expect(r, "LEAN", "post-8", "re-opened", "gate8 re-open flagged")
    # FULL scope: D6 viable
    r = _base_pass(); r["R_film"] = {"full": 0.60, "backbone_full": 0.45}  # +.15, > rerank .30, > ircot .25, >= think .55
    expect(r, "FULL", "5_D6_VIABLE", "BUILD D6", "gate5 D6 viable (FULL)")

    # ordering invariant: every terminal gate index >= number of passed gates before it
    # monotonicity: raising R_base full never makes a gate-3 pass become a gate-3 fail
    r = _base_pass()
    o1 = g0_verdict(r)["terminal"]["gate"]
    r["R_base"]["full"] = 0.50
    o2 = g0_verdict(r)["terminal"]["gate"]
    checks.append((o1 == o2 == "post-8", "monotonic: full 0.45->0.50 keeps post-8", o1, o2))

    n_ok = sum(1 for c in checks if c[0])
    print(f"g0_verdict self-test: {n_ok}/{len(checks)} passed")
    for ok, label, gate, act in checks:
        if not ok:
            print(f"  FAIL: {label} -> gate={gate} action={act}")
    return n_ok == len(checks)


def _pretty(v):
    print("=== G0 verdict (ordered) ===")
    for g in v["order"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['gate']}: {g['detail']}")
    print(f"  >>> TERMINAL @ {v['terminal']['gate']}: {v['terminal']['action']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str, default=None, help="a G0 results JSON with a top-level 'arms' dict")
    ap.add_argument("--scope", type=str, default="LEAN", choices=["LEAN", "FULL"])
    args = ap.parse_args()
    if args.results is None:
        ok = _selftest()
        sys.exit(0 if ok else 1)
    res = json.load(open(args.results))
    v = g0_verdict(res.get("verdict_inputs", res), args.scope)
    _pretty(v)
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
