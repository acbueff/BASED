"""SCC gate — pre-registered MECE ordered verdict tree (scc_gate_frozen_meta.json).

Thresholds are stated on the 0-1 structured-F1 scale (the judge-scale equivalents, x100, are in the
frozen meta). Order is FIXED; the first failing gate is terminal. A +/- band -> HUMAN_REVIEW.

Inputs (all means over the same n>=300 items, structured co-primary metric unless noted):
  full_L2L3        : Qwen full-context mean on L2/L3   (stale-wall check)
  closed_book      : no-context mean                   (contamination check)
  oracle_agg       : oracle-table Python+synth mean    (the crux)
  scc              : SCC mean
  panel_max        : max(bm25,dense,rerank,ircot,full) mean
  scc_panel_ci_lo  : paired-bootstrap CI-lo of (scc - panel_max)
  R0               : RAH-faithful ablation mean
  scc_R0_ci_lo     : paired-bootstrap CI-lo of (scc - R0)
  judge_sd         : judge test-retest SD (0-1 scale)
  record_recall, typing_acc : mechanism legs
"""
from __future__ import annotations

BAND = 0.03
T_STALE = 0.65
T_CRUX_AGG = 0.95
T_CRUX_OVER_FULL = 0.15
T_PANEL = 0.15
T_ACC = 0.05
T_RECALL = 0.85
T_TYPING = 0.90

A_STALE = "KILL_STALE_WALL -> pivot scope to the BACKUP (extreme-length selection); consult Fable."
A_CONTAM = "CONTAMINATED -> floors memory-inflated; investigate/adjust before trusting deltas."
A_CRUX_DEAD = "CRUX_DEAD -> Python does NOT bypass the composition wall even w/ a perfect table -> STOP / boundary."
A_WIN = "SCC_WINS -> methods paper (beats panel AND beats RAH-faithful R0)."
A_TRUST = "TRUST_STORY -> beats panel but NOT R0 -> FAILS the hard rule (DEC1); report verification as free rigor, re-scope or fold into boundary."
A_LORA = "LORA_LICENSED -> no panel win but extraction (recall<0.85) is the binding constraint w/ typing+agg intact -> fund extraction-LoRA (pre-register its own diff-in-diff)."
A_STOP_TYPING = "STOP -> no panel win but record_recall>=0.85 -> the wall is typing/synthesis; a LoRA on extraction won't fix it."
A_HUMAN = "HUMAN_REVIEW (in-band / CI wide)."


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr):
    return abs(v - thr) <= BAND


def scc_verdict(res: dict):
    order = []

    # 1 — wall not stale
    fw = res["full_L2L3"]
    if _band(fw, T_STALE):
        order.append(_mk("1_WALL", "human", f"full_L2L3={fw:.3f} ~ {T_STALE}"))
        return {"order": order, "terminal": {"gate": "1_WALL", "action": A_HUMAN}}
    if fw > T_STALE:
        order.append(_mk("1_WALL", "fail", f"full_L2L3={fw:.3f} > {T_STALE}"))
        return {"order": order, "terminal": {"gate": "1_WALL", "action": A_STALE}}
    order.append(_mk("1_WALL", "pass", f"full_L2L3={fw:.3f} <= {T_STALE}"))

    # 2 — not contaminated  (closed-book must be well below full)
    cb, fu = res["closed_book"], res["full_L2L3"]
    if cb >= fu - 0.10:
        order.append(_mk("2_CONTAM", "fail", f"closed_book={cb:.3f} not << full={fu:.3f}"))
        return {"order": order, "terminal": {"gate": "2_CONTAM", "action": A_CONTAM}}
    order.append(_mk("2_CONTAM", "pass", f"closed_book={cb:.3f} << full={fu:.3f}"))

    # 3 — crux: oracle-table aggregation bypasses the composition wall
    oa = res["oracle_agg"]
    if oa < T_CRUX_AGG or (oa - fu) < T_CRUX_OVER_FULL:
        order.append(_mk("3_CRUX", "fail", f"oracle_agg={oa:.3f} (thr {T_CRUX_AGG}, over-full {oa-fu:+.3f})"))
        return {"order": order, "terminal": {"gate": "3_CRUX", "action": A_CRUX_DEAD}}
    order.append(_mk("3_CRUX", "pass", f"oracle_agg={oa:.3f}, over-full {oa-fu:+.3f}"))

    # 4 — panel win.  Three routes: HUMAN (near the +0.15 bar OR a point-win whose CI touches 0),
    # PASS (clears the bar with CI-lo>0), FAIL (clearly below the bar -> falls through to LoRA/STOP).
    d_panel = res["scc"] - res["panel_max"]
    ci_lo = res["scc_panel_ci_lo"]
    if _band(d_panel, T_PANEL):
        order.append(_mk("4_PANEL", "human", f"scc-panel={d_panel:+.3f} ~ +{T_PANEL} (band)"))
        return {"order": order, "terminal": {"gate": "4_PANEL", "action": A_HUMAN}}
    if d_panel >= T_PANEL:
        if ci_lo > 0:
            panel_pass = True
            order.append(_mk("4_PANEL", "pass", f"scc-panel={d_panel:+.3f}>=+{T_PANEL}, ci_lo={ci_lo:+.3f}"))
        else:
            order.append(_mk("4_PANEL", "human", f"scc-panel={d_panel:+.3f} but ci_lo={ci_lo:+.3f}<=0"))
            return {"order": order, "terminal": {"gate": "4_PANEL", "action": A_HUMAN}}
    else:
        panel_pass = False
        order.append(_mk("4_PANEL", "fail", f"scc-panel={d_panel:+.3f} < +{T_PANEL} (clear loss)"))

    if panel_pass:
        # 5 — accuracy not trust (must also beat R0)
        d_r0 = res["scc"] - res["R0"]
        decisive = res["scc_R0_ci_lo"] > 0 and d_r0 > 2 * res["judge_sd"]
        if _band(d_r0, T_ACC):
            order.append(_mk("5_ACC", "human", f"scc-R0={d_r0:+.3f} ~ {T_ACC}"))
            return {"order": order, "terminal": {"gate": "5_ACC", "action": A_HUMAN}}
        if d_r0 >= T_ACC and decisive:
            order.append(_mk("5_ACC", "pass", f"scc-R0={d_r0:+.3f}, ci_lo={res['scc_R0_ci_lo']:+.3f}, >2sd({res['judge_sd']:.3f})"))
            # 6 — mechanism sanity
            rr, ty = res["record_recall"], res["typing_acc"]
            mech_ok = rr >= T_RECALL and ty >= T_TYPING
            order.append(_mk("6_MECH", "pass" if mech_ok else "fail",
                             f"recall={rr:.3f}(>{T_RECALL}) typing={ty:.3f}(>{T_TYPING})"))
            return {"order": order, "terminal": {"gate": "6_MECH" if not mech_ok else "WIN",
                    "action": A_WIN + ("" if mech_ok else " [but mechanism legs weak -> audit before claiming the mechanism]")}}
        order.append(_mk("5_ACC", "fail", f"scc-R0={d_r0:+.3f} (thr +{T_ACC}), decisive={decisive}"))
        return {"order": order, "terminal": {"gate": "5_ACC", "action": A_TRUST}}

    # panel_pass is False -> no end-task win -> LoRA license vs STOP by the mechanism
    rr, ty, oa = res["record_recall"], res["typing_acc"], res["oracle_agg"]
    if rr < T_RECALL and ty >= T_TYPING and oa >= T_CRUX_AGG:
        order.append(_mk("LoRA", "pass", f"recall={rr:.3f}<{T_RECALL}, typing={ty:.3f}, agg={oa:.3f}"))
        return {"order": order, "terminal": {"gate": "4_PANEL", "action": A_LORA}}
    order.append(_mk("LoRA", "fail", f"recall={rr:.3f}, typing={ty:.3f}"))
    return {"order": order, "terminal": {"gate": "4_PANEL", "action": A_STOP_TYPING}}


# ─────────────────────────── self-test: exercise every terminal branch ───────────────────────────

def _base():
    return {"full_L2L3": 0.45, "closed_book": 0.10, "oracle_agg": 0.98,
            "scc": 0.72, "panel_max": 0.50, "scc_panel_ci_lo": 0.10,
            "R0": 0.60, "scc_R0_ci_lo": 0.05, "judge_sd": 0.02,
            "record_recall": 0.90, "typing_acc": 0.93}


def _selftest():
    def term(over):
        r = _base(); r.update(over); return scc_verdict(r)["terminal"]["action"]

    assert term({"full_L2L3": 0.80}) == A_STALE
    assert term({"closed_book": 0.40}) == A_CONTAM
    assert term({"oracle_agg": 0.50}) == A_CRUX_DEAD          # crux dead
    assert term({}) == A_WIN                                   # base = clean win
    assert term({"R0": 0.71, "scc_R0_ci_lo": -0.01}) == A_TRUST  # beats panel, not R0
    # no panel win, extraction-bound -> LoRA
    assert term({"scc": 0.52, "scc_panel_ci_lo": -0.05, "record_recall": 0.60}) == A_LORA
    # no panel win, recall fine -> STOP (typing/synthesis wall)
    assert term({"scc": 0.52, "scc_panel_ci_lo": -0.05, "record_recall": 0.90}) == A_STOP_TYPING
    # in-band panel (d=+0.15 is exactly the band edge) -> human
    assert term({"scc": 0.50 + 0.15}) == A_HUMAN
    # clear point-win but CI touches 0 -> human
    assert term({"scc_panel_ci_lo": -0.01}) == A_HUMAN
    print("scc_verdict self-test: PASS (all terminal branches reached)")


if __name__ == "__main__":
    import sys, json
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(json.dumps(scc_verdict(_base()), indent=2))
