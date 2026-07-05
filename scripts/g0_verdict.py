#!/usr/bin/env python3
"""G0 — the BASED pre-build reader-ceiling gate: the pre-registered MECE verdict tree.

Pure logic, CPU-only, self-testing (the HASTE e0_a8_verdict.py discipline: freeze the ordered decision
tree BEFORE the run so the result cannot be reinterpreted after the fact). Maps a measured arms dict ->
an ORDERED, mutually-exclusive verdict + a terminal portfolio action.

Frozen numerics live in g0_frozen_meta.json (LEAN+D3 scope). Thresholds are UNCHANGED from the original
freeze; the 2026-07-06 AMENDMENTS (all on measurement-validity grounds, committed before the clean re-run,
per the Fable review of the metric-invalidity finding) are:
  (A) gate 3 CEILING = oracle_multi, not oracle_answer_only. For a FAITHFUL 2-hop reader, perfect selection
      delivers BOTH hop passages; the answer passage alone lacks the bridge (correct refusal -> EM 0). At 3B
      (a blurt-completing base) answer_only>multi, so answer_only was the right ceiling THEN; at a working
      7B the inversion flips (multi>answer_only), so multi is the true perfect-selection ceiling now.
  (B) gate 1 FAITHFUL-NON-RECOGNIZER branch: full<floor but oracle_multi>=0.50 AND high refusal on full ->
      the reader CAN read given evidence but can't LOCATE it in 16K = the recognition bottleneck = the
      BEST case for a selector. Human-gated, NOT auto-escalate.
  (C) gate 4 ceiling = R_think oracle_multi (same object as gate 3).
  (D) +/-0.05 INDETERMINATE dead-zone on each deciding gate -> HUMAN_REVIEW (decide by paired bootstrap/
      McNemar on the margin, n=200 SE~0.03-0.05). Thresholds themselves unchanged.

Run the self-test:  python scripts/g0_verdict.py
Score a result:     python scripts/g0_verdict.py --results paper_results_g0_lean_musique.json
"""
import argparse, json, sys

# ── FROZEN thresholds (unchanged) ────────────────────────────────────────────
WORKING_BASE_MIN   = 0.35
FNR_ORACLE_MIN     = 0.50   # gate 1 faithful-non-recognizer: reads oracle_multi at least this well
FNR_REFUSAL_MIN    = 0.30   # gate 1 FNR: full-arm refusal rate at least this (deficit is not-finding, not wrong)
CONTAM_MAX         = 0.20
OPENING_MIN        = 0.15
OPENING_CI_LO_MIN  = 0.05
FREE_LUNCH_MARGIN  = 0.05
D3_DELTA_MIN       = 0.10
D3_LEVEL_MIN       = 0.70
D3_VS_RERANK_MIN   = 0.10
D7_PRECISION_MIN   = 0.05
INDET_BAND         = 0.05   # amendment (D): +/- this around a threshold -> INDETERMINATE -> human review

# Terminal actions
A_BASE_COLLAPSED = "BASE_STILL_COLLAPSED -> count no wins; family may be reader-capacity-bound (pivot decision)"
A_FNR            = "FAITHFUL_NON_RECOGNIZER (full<floor but reads oracle_multi + high refusal) -> the selection-FAVORABLE case (recognition bottleneck); HUMAN decision, do NOT auto-escalate"
A_ESCALATE       = "ESCALATE to Qwen2.5-14B ONCE, then re-run gate 1"
A_CONTAM         = "CONTAMINATION_SUSPECTED -> freeze + investigate leakage before any verdict"
A_NEW_FAMILY     = "OPENING_CLOSED_AT_WORKING_BASE -> move to a NEW family (not a new method) / boundary paper"
A_BOUNDARY_FREE  = "FREE_LUNCH -> a thinking reader closes the gap for free -> D6/D7 dead -> BOUNDARY PAPER"
A_BUILD_D3       = "BUILD D3 (iterative, answer-supervised retriever; must then beat HippoRAG-2/ReSCORE/BridgeRAG)"
A_BUILD_D7       = "BUILD D7 (training-free minimal-sufficient-context / precision reading)"
A_D6_FOLLOWUP    = "OPENING REAL, D3+D7 do not clear -> run the FULL follow-up (FILM/D6 leg + 2Wiki)"
A_BUILD_D6       = "BUILD D6 (scaled IN2 reader-training probe)"    # FULL scope only
A_HUMAN          = "INDETERMINATE (margin within +/-0.05 of threshold) -> HUMAN REVIEW via paired bootstrap/McNemar"


def _mk(name, status, margin, detail):
    return {"gate": name, "status": status, "passed": status == "pass",
            "indeterminate": status == "indet", "margin": round(float(margin), 4), "detail": detail}


def _band(value, threshold):
    """('pass'|'fail'|'indet', margin) for a >=threshold gate with a +/-INDET_BAND dead-zone."""
    m = value - threshold
    if abs(m) < INDET_BAND:
        return "indet", m
    return ("pass" if m > 0 else "fail"), m


def g0_verdict(res, scope="LEAN"):
    """res: measured arms (see build_verdict_inputs in eval_g0_gate.py for the exact keys).
    Returns {order:[gate dicts...], terminal:{gate, action}}."""
    rb = res["R_base"]; rt = res["R_think"]; ap = res.get("attn_probe", {})
    order = []

    # ── gate 1 — WORKING_BASE (+ faithful-non-recognizer branch + band) ──
    st1, m1 = _band(rb["full"], WORKING_BASE_MIN)
    fnr = (rb.get("oracle_multi", 0.0) >= FNR_ORACLE_MIN and rb.get("full_refusal_rate", 0.0) >= FNR_REFUSAL_MIN)
    order.append(_mk("1_WORKING_BASE", st1, m1,
                     f"R_base full={rb['full']:.3f} vs floor {WORKING_BASE_MIN} (margin {m1:+.3f}); "
                     f"oracle_multi={rb.get('oracle_multi',0.0):.3f}, full_refusal={rb.get('full_refusal_rate',0.0):.3f}; "
                     f"escalated={res.get('escalated', False)}"))
    if st1 == "indet":
        return {"order": order, "terminal": {"gate": "1_WORKING_BASE", "action": A_HUMAN}}
    if st1 == "fail":
        if fnr:
            return {"order": order, "terminal": {"gate": "1_WORKING_BASE", "action": A_FNR}}
        return {"order": order, "terminal": {"gate": "1_WORKING_BASE",
                "action": A_BASE_COLLAPSED if res.get("escalated", False) else A_ESCALATE}}

    # ── gate 2 — CONTAMINATION ──
    g2_pass = rb["noctx"] <= CONTAM_MAX
    order.append(_mk("2_CONTAMINATION", "pass" if g2_pass else "fail", CONTAM_MAX - rb["noctx"],
                     f"R_base noctx={rb['noctx']:.3f} vs ceiling {CONTAM_MAX}"))
    if not g2_pass:
        return {"order": order, "terminal": {"gate": "2_CONTAMINATION", "action": A_CONTAM}}

    # ── gate 3 — OPENING_SURVIVES (CEILING = oracle_multi; needs point margin AND paired CI) ──
    best_base = max(rb["full"], rb["rerank_em"], rb["ircot_em"])
    opening = rb["oracle_multi"] - best_base
    st3, m3 = _band(opening, OPENING_MIN)
    if st3 == "pass" and rb["opening_ci_lo"] <= OPENING_CI_LO_MIN:
        st3 = "indet"   # point clears but the paired CI is too wide -> human review
    order.append(_mk("3_OPENING_SURVIVES", st3, m3,
                     f"oracle_multi={rb['oracle_multi']:.3f} - max(full,rerank,ircot)={best_base:.3f} = "
                     f"{opening:+.3f} (>= {OPENING_MIN}); CI_lo={rb['opening_ci_lo']:+.3f} (> {OPENING_CI_LO_MIN})"))
    if st3 == "indet":
        return {"order": order, "terminal": {"gate": "3_OPENING_SURVIVES", "action": A_HUMAN}}
    if st3 == "fail":
        return {"order": order, "terminal": {"gate": "3_OPENING_SURVIVES", "action": A_NEW_FAMILY}}

    # ── gate 4 — FREE_LUNCH (WITHIN-model: R_think full vs its own oracle_multi ceiling) ──
    rt_ceiling = rt.get("oracle_multi", rt.get("oracle_answer_only", rb["oracle_multi"]))
    # gap CLOSED (bad) if R_think full >= ceiling - margin. Decision value = full - (ceiling - margin).
    st4, m4 = _band(rt["full"], rt_ceiling - FREE_LUNCH_MARGIN)
    order.append(_mk("4_FREE_LUNCH_gap_closed", st4, m4,
                     f"R_think full={rt['full']:.3f} vs R_think oracle_multi-{FREE_LUNCH_MARGIN}="
                     f"{rt_ceiling-FREE_LUNCH_MARGIN:.3f} -> "
                     f"{'GAP CLOSED (free lunch)' if st4=='pass' else 'gap persists' if st4=='fail' else 'INDET'}"))
    if st4 == "indet":
        return {"order": order, "terminal": {"gate": "4_FREE_LUNCH", "action": A_HUMAN}}
    if st4 == "pass":   # gap closed -> boundary
        return {"order": order, "terminal": {"gate": "4_FREE_LUNCH", "action": A_BOUNDARY_FREE}}

    # ── gate 5 — D6_VIABLE (FULL scope only; DEFERRED in LEAN) ──
    if scope == "FULL" and "R_film" in res:
        rf = res["R_film"]
        g5 = ((rf["full"] - rf["backbone_full"] >= 0.05) and (rf["full"] > rb["rerank_em"])
              and (rf["full"] > rb["ircot_em"]) and (rf["full"] >= rt["full"]))
        order.append(_mk("5_D6_VIABLE", "pass" if g5 else "fail", rf["full"] - rf["backbone_full"],
                         f"R_film full={rf['full']:.3f} vs backbone {rf['backbone_full']:.3f}, "
                         f"rerank {rb['rerank_em']:.3f}, ircot {rb['ircot_em']:.3f}, R_think {rt['full']:.3f}"))
        if g5:
            return {"order": order, "terminal": {"gate": "5_D6_VIABLE", "action": A_BUILD_D6}}

    # ── gate 6 — D3_TEACHER (de-confounded; needs all three sub-margins) ──
    if ap.get("answer_masked_ans_hop") is None:
        order.append(_mk("6_D3_TEACHER", "fail", 0.0, "attention probe not run this pass -> defer to D3-probe step"))
        return {"order": order, "terminal": {"gate": "6_D3_TEACHER", "action": A_D6_FOLLOWUP + " / run the D3 probe"}}
    d_delta = ap["answer_masked_ans_hop"] - ap.get("question_ans_hop", 0.0)
    d_level = ap["answer_masked_ans_hop"] - D3_LEVEL_MIN
    d_vs_rr = ap["answer_masked_ans_hop"] - rb["rerank_ans_hop"] - D3_VS_RERANK_MIN
    bind = min(d_delta - D3_DELTA_MIN, d_level, d_vs_rr)   # binding sub-margin (all must be >=0)
    st6 = "indet" if abs(bind) < INDET_BAND else ("pass" if bind > 0 else "fail")
    order.append(_mk("6_D3_TEACHER", st6, bind,
                     f"answer_masked_ans_hop={ap['answer_masked_ans_hop']:.3f} - question={ap.get('question_ans_hop',0.0):.3f} "
                     f"={d_delta:+.3f}(>= {D3_DELTA_MIN}); level(>= {D3_LEVEL_MIN}); vs rerank {rb['rerank_ans_hop']:.3f}(>= +{D3_VS_RERANK_MIN})"))
    if st6 == "indet":
        return {"order": order, "terminal": {"gate": "6_D3_TEACHER", "action": A_HUMAN}}
    if st6 == "pass":
        return {"order": order, "terminal": {"gate": "6_D3_TEACHER", "action": A_BUILD_D3}}

    # ── gate 7 — D7_PRECISION ──
    st7, m7 = _band(rb["rerank_top1_em"] - rb["rerank_budget_em"], D7_PRECISION_MIN)
    order.append(_mk("7_D7_PRECISION", st7, m7,
                     f"rerank_top1 EM={rb['rerank_top1_em']:.3f} - rerank_budget EM={rb['rerank_budget_em']:.3f} "
                     f"= {rb['rerank_top1_em']-rb['rerank_budget_em']:+.3f} (>= {D7_PRECISION_MIN})"))
    if st7 == "indet":
        return {"order": order, "terminal": {"gate": "7_D7_PRECISION", "action": A_HUMAN}}
    if st7 == "pass":
        return {"order": order, "terminal": {"gate": "7_D7_PRECISION", "action": A_BUILD_D7}}

    # ── gate 8 — DECODER_NATIVE_ESCAPE (diagnostic; expected FAIL) ──
    g8 = rb["sp_qattn_ans_hop"] >= rb["rerank_ans_hop"]
    order.append(_mk("8_DECODER_NATIVE_ESCAPE", "pass" if g8 else "fail",
                     rb["sp_qattn_ans_hop"] - rb["rerank_ans_hop"],
                     f"sp_qattn ans_hop={rb['sp_qattn_ans_hop']:.3f} vs rerank {rb['rerank_ans_hop']:.3f}"))
    action = A_D6_FOLLOWUP + ("  [NB gate 8 re-opened decoder-native selection]" if g8 else "")
    return {"order": order, "terminal": {"gate": "post-8", "action": action}}


# ══════════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════════

def _base_pass():
    """PASSES gates 1-3, gap persists at 4, clears NO build-gate -> post-8 (D6 follow-up)."""
    return {
        "R_base": {"full": 0.45, "noctx": 0.08, "oracle_answer_only": 0.30, "oracle_multi": 0.67,
                   "full_refusal_rate": 0.10, "rerank_em": 0.30, "ircot_em": 0.25, "rerank_ans_hop": 0.55,
                   "sp_qattn_ans_hop": 0.12, "rerank_top1_em": 0.30, "rerank_budget_em": 0.30,
                   "opening_ci_lo": 0.12},                       # opening 0.67-0.45=0.22 (margin +0.07); CI ok
        "R_think": {"full": 0.55, "oracle_multi": 0.70},         # gap 0.70-0.55=0.15 -> persists
        "attn_probe": {"answer_masked_ans_hop": 0.40, "question_ans_hop": 0.38},   # D3 fails
        "escalated": False,
    }


def _selftest():
    checks = []
    def expect(res, scope, want_gate, want_sub, label):
        t = g0_verdict(res, scope)["terminal"]
        ok = (t["gate"] == want_gate) and (want_sub in t["action"])
        checks.append((ok, label, t["gate"], t["action"][:55]))

    # gate1 clear collapse, not escalated -> escalate; FNR not met (oracle_multi low)
    r = _base_pass(); r["R_base"]["full"] = 0.20; r["R_base"]["oracle_multi"] = 0.30
    expect(r, "LEAN", "1_WORKING_BASE", "ESCALATE", "g1 collapse -> escalate")
    # gate1 collapse escalated -> no wins
    r = _base_pass(); r["R_base"]["full"] = 0.20; r["R_base"]["oracle_multi"] = 0.30; r["escalated"] = True
    expect(r, "LEAN", "1_WORKING_BASE", "no wins", "g1 collapse escalated -> no wins")
    # gate1 FAITHFUL-NON-RECOGNIZER: full<floor but oracle_multi>=0.5 + high refusal
    r = _base_pass(); r["R_base"]["full"] = 0.22; r["R_base"]["oracle_multi"] = 0.60; r["R_base"]["full_refusal_rate"] = 0.40
    expect(r, "LEAN", "1_WORKING_BASE", "FAITHFUL_NON_RECOGNIZER", "g1 faithful-non-recognizer")
    # gate1 INDETERMINATE band (full 0.37 within 0.05 of 0.35)
    r = _base_pass(); r["R_base"]["full"] = 0.37
    expect(r, "LEAN", "1_WORKING_BASE", "INDETERMINATE", "g1 band -> human")
    # gate2 contamination
    r = _base_pass(); r["R_base"]["noctx"] = 0.30
    expect(r, "LEAN", "2_CONTAMINATION", "leakage", "g2 contamination")
    # gate3 opening closed (oracle_multi low): 0.50-0.45=0.05, margin -0.10 -> clear fail
    r = _base_pass(); r["R_base"]["oracle_multi"] = 0.50
    expect(r, "LEAN", "3_OPENING_SURVIVES", "NEW family", "g3 opening closed")
    # gate3 near-threshold -> indet: oracle_multi 0.62, full 0.45 -> opening 0.17, margin +0.02 (in band)
    r = _base_pass(); r["R_base"]["oracle_multi"] = 0.62
    expect(r, "LEAN", "3_OPENING_SURVIVES", "INDETERMINATE", "g3 near-threshold -> human")
    # gate3 wide CI -> indet (opening clears by point but paired CI too wide)
    r = _base_pass(); r["R_base"]["opening_ci_lo"] = 0.02
    expect(r, "LEAN", "3_OPENING_SURVIVES", "INDETERMINATE", "g3 wide CI -> human")
    # gate4 free lunch (thinking closes it): full 0.71 vs ceiling-0.05=0.65, margin +0.06 -> clear pass
    r = _base_pass(); r["R_think"]["full"] = 0.71
    expect(r, "LEAN", "4_FREE_LUNCH", "BOUNDARY", "g4 free lunch -> boundary")
    # gate6 D3 clears
    r = _base_pass(); r["attn_probe"] = {"answer_masked_ans_hop": 0.75, "question_ans_hop": 0.55}
    expect(r, "LEAN", "6_D3_TEACHER", "BUILD D3", "g6 D3 clears")   # delta .20, level +.05, vs rerank .75-.55-.10=+.10
    # gate6 probe not run -> defer
    r = _base_pass(); r["attn_probe"] = {"answer_masked_ans_hop": None}
    expect(r, "LEAN", "6_D3_TEACHER", "D3 probe", "g6 probe deferred")
    # gate7 D7 clears: top1 0.42 - budget 0.30 = 0.12, margin +0.07 -> clear pass
    r = _base_pass(); r["attn_probe"] = {"answer_masked_ans_hop": 0.40, "question_ans_hop": 0.38}
    r["R_base"]["rerank_top1_em"] = 0.42
    expect(r, "LEAN", "7_D7_PRECISION", "BUILD D7", "g7 D7 clears")
    # post-8 default
    expect(_base_pass(), "LEAN", "post-8", "follow-up", "post-8 default")
    # FULL D6 viable
    r = _base_pass(); r["R_film"] = {"full": 0.60, "backbone_full": 0.45}
    expect(r, "FULL", "5_D6_VIABLE", "BUILD D6", "g5 D6 viable (FULL)")

    n_ok = sum(1 for c in checks if c[0])
    print(f"g0_verdict self-test: {n_ok}/{len(checks)} passed")
    for ok, label, gate, act in checks:
        if not ok:
            print(f"  FAIL: {label} -> gate={gate} action={act}")
    return n_ok == len(checks)


def _pretty(v):
    print("=== G0 verdict (ordered, amended tree) ===")
    for g in v["order"]:
        tag = {"pass": "PASS", "fail": "FAIL", "indet": "INDET"}[g["status"]]
        print(f"  [{tag}] {g['gate']} (margin {g['margin']:+.3f}): {g['detail']}")
    print(f"  >>> TERMINAL @ {v['terminal']['gate']}: {v['terminal']['action']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str, default=None)
    ap.add_argument("--scope", type=str, default="LEAN", choices=["LEAN", "FULL"])
    args = ap.parse_args()
    if args.results is None:
        sys.exit(0 if _selftest() else 1)
    res = json.load(open(args.results))
    v = g0_verdict(res.get("verdict_inputs", res), args.scope)
    _pretty(v)


if __name__ == "__main__":
    main()
