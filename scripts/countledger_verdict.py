#!/usr/bin/env python
"""COUNTLEDGER (D1) verdict tree — the pre-registered, MECE, code-bound bar contract.

Two code-bound functions, both enforcing the FROZEN bars in research/countledger_frozen_meta.json:

  decision_rule(best_zero_train_cell, family_switch_delta) -> the MM-D1-PROBE zero-train 2x2 pre-registered
      MECE decision (MUST-FIX #6): RESCOPE (>=0.85) | GREENLIGHT (middle 0.55<c<0.85, bar-(i) re-anchored) |
      GREENLIGHT (low <=0.55). The family-switch clause (non-Qwen >= +0.15 at matched sampling) COMPOSES with
      whichever band fires — redirects the extractor, does NOT override the band. Gate#2 R1: family_switch_delta
      within +/-0.03 of 0.15 -> HUMAN_REVIEW; >=0.18 fires; <=0.12 no-fire.

  dec1_verdict(res) -> the DEC1 win_condition (MUST-FIX #1): DEC1_WIN iff
      bar_i (necessary mechanism gate) AND bar_ii AND bar_iii all pass. Ordered MECE, first failing gate is
      terminal. Bar (i) passing with bar (ii) and/or (iii) failing -> MECHANISM_ONLY. Bar (i)
      FAILING forecloses the win (and the mechanism claim).

Probe constants (best_zero_train_cell, trial_id_hash, N, manifest_hash) live in
research/countledger_probe_pins.json (NOT null fields of the frozen meta). Both the frozen meta and the probe
pins artifact are SHA256-pinned. A +/- BAND around any threshold routes to HUMAN_REVIEW. Bars are FROZEN in
countledger_frozen_meta.json (chmod 444); this tree is SHA256-PINNED to the meta (ORCHESTRATION global rule d):
if a RUN agent mutates a bar, the self-test's pin check fails CLOSED. torch-free -> CPU, no model.

Pattern: scripts/ledger_v_verdict.py (MECE+ordered, torch-free, sha256-pinned, self-tested).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FROZEN_META = os.path.join(ROOT, "research", "countledger_frozen_meta.json")
PROBE_PINS = os.path.join(ROOT, "research", "countledger_probe_pins.json")

FROZEN_META_SHA256 = "8f5b28b39023b63ed29d5cd870fe51fcdf4280a3ca84a7f63e986d487436e30a"
PROBE_PINS_SHA256 = "d05438f8d5c7e8b0be5c9d7e68169ec091f6d0d0f04d5913a8466408ab21d31e"  # repin N=821->505 (gate#3, 2026-07-10)

BAND = 0.03
T_BARI_RECALL_ABS_FLOOR = 0.70
T_BARI_RECALL_DELTA = 0.10
T_BARI_PRECISION_FLOOR = 0.90
T_BARI_QUESTION_LEVEL = 0.45
T_BARII_MARGIN = 0.10
T_BARII_CI_LOWER_GT = 0.0
T_BARIII_MARGIN = 0.0
T_BARIII_CI_LOWER_GT = 0.0
AVREASONER_LONG_ACC_REF = 22.30
AVREASONER_REF_ACC_FORBIDDEN = 35.83
AVREASONER_DRIFT_HOLD_PTS = 2.0
T_RESCOPE = 0.85
T_GREENLIGHT_LOW = 0.55
T_FAMILY_SWITCH_DELTA = 0.15

D_RESCOPE = ("RESCOPE -> best zero-train cell >= 0.85: the within-span wall is (largely) a sampling/"
             "model-family artifact; the paper shrinks to a SYSTEM + ANALYSIS result (still a win, re-scope; "
             "do NOT run the perception SFT as the headline).")
D_GREENLIGHT_MID = ("GREENLIGHT SFT (middle band 0.55 < best cell < 0.85) with bar (i) re-anchored per "
                    "MUST-FIX #3: within-span recall >= max(0.70, best_zero_train_cell + 0.10).")
D_GREENLIGHT_LOW = ("GREENLIGHT SFT (best cell <= 0.55 across cells incl. dense) -> perception headroom is "
                    "real; the frozen extractor floor is what the SFT must beat by the bar (i) delta floor.")
D_FAMILY_SWITCH = ("+ FAMILY-SWITCH: a non-Qwen extractor jumped >= +0.15 at matched sampling -> redirect the "
                   "extractor family before SFT. COMPOSES with the band above; does NOT override it.")

A_BARI_FAIL = ("NO_WIN_MECHANISM_GATE_FAILED -> bar (i) is the NECESSARY mechanism gate and it failed "
               "(within-span recall/precision or EC-Bench count question-level below floor). No DEC1 win is "
               "possible; the mechanism claim is unestablished. PARK.")
A_MECHANISM_ONLY = ("MECHANISM_ONLY -> bar (i) passes but bar (ii) and/or bar (iii) do NOT. Per MUST-FIX #1 "
                    "this is a within-span-recall MECHANISM result, NOT a DEC1 win.")
A_BARII_FAIL = ("NO_WIN_BARII -> COUNTLEDGER does not beat the composed panel by +0.10 at primary bootstrap "
                "CI>0 with McNemar agreement on the pinned EC-Bench count trial set, OR the wrong-query "
                "shuffled control did not collapse. No decisive-panel win.")
A_BARIII_FAIL = ("NO_WIN_BARIII -> COUNTLEDGER CG-AV-Counting Long Acc (interface_long_acc.py) is NOT > "
                 "AV-Reasoner-7B (re-run, ref 22.30) AND > caption+LRM on identical trials at 95% CI>0. No "
                 "external-SOTA win.")
A_DEC1_WIN = ("DEC1_WIN -> bar (i) [necessary] AND bar (ii) [decisive panel] AND bar (iii) [external SOTA] all "
              "pass. COUNTLEDGER beats the composed panel AND the published 7B SOTA on long-video event "
              "counting; report the frontier gap (Gemini 2.5 Pro 40.80 << human 85.00) as context.")
A_HUMAN = "HUMAN_REVIEW (a datum sits within the +/-0.03 band of its bar; consult Fable on the leaf)."
A_INVALID_TRIAL = ("INVALID_TRIAL_INTEGRITY -> reported trial_id_hash, N, or manifest_hash does not match "
                   "research/countledger_probe_pins.json. Run is INVALID; do not certify PASS/FAIL.")
A_HOLD_AVR = ("HOLD_AVR_DRIFT -> AV-Reasoner-7B rerun Long Acc drifted >2.0 pts from the 22.30 anchor without "
              "documented cause. Resolve before certifying bar (iii).")


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr):
    return abs(v - thr) <= BAND


def _term(order, gate, action):
    return {"order": order, "terminal": {"gate": gate, "action": action}}


def _mechanism_terminal(order, failing_gate, fail_detail, fail_action):
    order.append(_mk(failing_gate, "fail", fail_detail))
    return _term(order, "MECHANISM_ONLY", A_MECHANISM_ONLY + "  Underlying: " + fail_action)


def _multi_leg(order, gate, legs, kill_action):
    fails = [(n, v, t) for n, v, t in legs if v < t and not _band(v, t)]
    bands = [(n, v, t) for n, v, t in legs if _band(v, t)]
    detail = " ".join(f"{n}={v:.3f}(>={t})" for n, v, t in legs)
    if fails:
        order.append(_mk(gate, "fail", detail + " | FAIL: " + ",".join(f"{n}={v:.3f}<{t}" for n, v, t in fails)))
        return _term(order, gate, kill_action)
    if bands:
        order.append(_mk(gate, "human", detail + " | BAND: " + ",".join(n for n, _, _ in bands)))
        return _term(order, gate, A_HUMAN)
    order.append(_mk(gate, "pass", detail))
    return None


def check_meta_pin(meta_path=FROZEN_META, expected=FROZEN_META_SHA256):
    try:
        with open(meta_path, "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return False, None
    return actual == expected, actual


def check_probe_pins_pin(pins_path=PROBE_PINS, expected=PROBE_PINS_SHA256):
    try:
        with open(pins_path, "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return False, None
    return actual == expected, actual


def load_probe_pins(pins_path=PROBE_PINS):
    with open(pins_path) as f:
        return json.load(f)


def derive_trial_id_hash(item_ids):
    payload = "\n".join(sorted(str(i) for i in item_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _trial_integrity_terminal(order, res, pins):
    pinned = {k: pins.get(k) for k in ("trial_id_hash", "N", "manifest_hash")}
    if all(v is None for v in pinned.values()):
        return None
    for field, expected in pinned.items():
        if expected is None:
            continue
        reported = res.get(field)
        if reported != expected:
            order.append(_mk("trial_integrity", "fail",
                             f"{field}: reported={reported!r} != pinned={expected!r}"))
            return _term(order, "INVALID_TRIAL_INTEGRITY", A_INVALID_TRIAL)
    order.append(_mk("trial_integrity", "pass",
                     f"trial_id_hash={res.get('trial_id_hash')} N={res.get('N')} "
                     f"manifest_hash={res.get('manifest_hash')}"))
    return None


def _require_pins():
    ok_meta, actual_meta = check_meta_pin()
    if actual_meta is None:
        print("FROZEN META MISSING — refusing to certify.", file=sys.stderr)
        sys.exit(1)
    if not ok_meta:
        print(f"FROZEN META MUTATED: sha256={actual_meta} != pinned {FROZEN_META_SHA256}", file=sys.stderr)
        sys.exit(1)
    ok_pins, actual_pins = check_probe_pins_pin()
    if actual_pins is None:
        print("PROBE PINS ARTIFACT MISSING — refusing to certify.", file=sys.stderr)
        sys.exit(1)
    if not ok_pins:
        print(f"PROBE PINS MUTATED: sha256={actual_pins} != pinned {PROBE_PINS_SHA256}", file=sys.stderr)
        sys.exit(1)


def _family_switch_status(delta):
    if delta >= T_FAMILY_SWITCH_DELTA + BAND:
        return "fire"
    if delta <= T_FAMILY_SWITCH_DELTA - BAND:
        return "no_fire"
    if _band(delta, T_FAMILY_SWITCH_DELTA):
        return "human"
    return "human"


def decision_rule(best_zero_train_cell: float, family_switch_delta: float = 0.0):
    c = best_zero_train_cell
    fs = _family_switch_status(family_switch_delta)
    if fs == "human":
        return {"band": "HUMAN",
                "action": A_HUMAN + f" (family_switch_delta {family_switch_delta:+.3f} ~ {T_FAMILY_SWITCH_DELTA})",
                "family_switch": "human"}
    if _band(c, T_RESCOPE):
        return _compose("HUMAN", A_HUMAN + f" (best cell {c:.3f} ~ RESCOPE boundary {T_RESCOPE})",
                        fs == "fire", family_switch_delta)
    if _band(c, T_GREENLIGHT_LOW):
        return _compose("HUMAN", A_HUMAN + f" (best cell {c:.3f} ~ GREENLIGHT-low boundary {T_GREENLIGHT_LOW})",
                        fs == "fire", family_switch_delta)
    if c >= T_RESCOPE:
        band, action = "RESCOPE", D_RESCOPE
    elif c > T_GREENLIGHT_LOW:
        band, action = "GREENLIGHT_MID", D_GREENLIGHT_MID
    else:
        band, action = "GREENLIGHT_LOW", D_GREENLIGHT_LOW
    return _compose(band, action, fs == "fire", family_switch_delta)


def _compose(band, action, family_switch, delta):
    if family_switch:
        action = action + "  " + D_FAMILY_SWITCH + f" (delta={delta:+.3f})"
    return {"band": band, "action": action, "family_switch": family_switch}


def dec1_verdict(res: dict, pins: dict | None = None):
    order = []
    if pins is None:
        try:
            pins = load_probe_pins()
        except FileNotFoundError:
            pins = {}
    v = _trial_integrity_terminal(order, res, pins)
    if v is not None:
        return v

    bztc = res.get("best_zero_train_cell")
    if bztc is None and pins.get("best_zero_train_cell") is not None:
        bztc = pins["best_zero_train_cell"]
    if bztc is None:
        bztc = 0.50
    recall_bar = max(T_BARI_RECALL_ABS_FLOOR, bztc + T_BARI_RECALL_DELTA)
    legs_i = [("within_span_recall", res["within_span_recall"], recall_bar),
              ("within_span_precision", res["within_span_precision"], T_BARI_PRECISION_FLOOR),
              ("ecbench_count_question_level", res["ecbench_count_question_level"], T_BARI_QUESTION_LEVEL)]
    v = _multi_leg(order, "bar_i", legs_i, A_BARI_FAIL)
    if v is not None:
        return v

    margin = res["barii_margin"]
    ci_lo = res["barii_ci_lower"]
    mcnemar_ok = res.get("mcnemar_agrees", True)
    control_collapses = res["wrong_query_shuffled_acc"] <= res["panel_max_acc"]
    if _band(margin, T_BARII_MARGIN):
        order.append(_mk("bar_ii", "human", f"margin={margin:+.3f} ~ +{T_BARII_MARGIN} (CI_lo={ci_lo:+.3f})"))
        return _term(order, "bar_ii", A_HUMAN)
    if margin < T_BARII_MARGIN or ci_lo <= T_BARII_CI_LOWER_GT or not mcnemar_ok or not control_collapses:
        detail = (f"margin={margin:+.3f}(>=+{T_BARII_MARGIN}?) CI_lo={ci_lo:+.3f}(>0?) "
                  f"mcnemar_agrees={mcnemar_ok} wrong_query_collapses={control_collapses}")
        return _mechanism_terminal(order, "bar_ii", detail, A_BARII_FAIL)
    order.append(_mk("bar_ii", "pass",
                     f"margin={margin:+.3f}>=+{T_BARII_MARGIN}, CI_lo={ci_lo:+.3f}>0, mcnemar_agrees=True"))

    avr_rerun = res["avreasoner_long_acc"]
    drift = abs(avr_rerun - AVREASONER_LONG_ACC_REF)
    if drift > AVREASONER_DRIFT_HOLD_PTS:
        order.append(_mk("bar_iii", "hold",
                         f"avreasoner_rerun={avr_rerun:.2f} anchor={AVREASONER_LONG_ACC_REF} "
                         f"drift={drift:.2f}>{AVREASONER_DRIFT_HOLD_PTS}"))
        return _term(order, "HOLD_AVR_DRIFT", A_HOLD_AVR)

    m_avr = res["countledger_long_acc"] - avr_rerun
    m_cap = res["countledger_long_acc"] - res["caption_lrm_long_acc"]
    ci_avr = res["ci_lower_vs_avreasoner"]
    ci_cap = res["ci_lower_vs_caption_lrm"]
    if _band(m_avr, T_BARIII_MARGIN) or _band(m_cap, T_BARIII_MARGIN):
        order.append(_mk("bar_iii", "human",
                         f"margin_vs_AVR={m_avr:+.3f} margin_vs_capLRM={m_cap:+.3f} ~ {T_BARIII_MARGIN}"))
        return _term(order, "bar_iii", A_HUMAN)
    barIII_ok = (m_avr > T_BARIII_MARGIN and m_cap > T_BARIII_MARGIN
                 and ci_avr > T_BARIII_CI_LOWER_GT and ci_cap > T_BARIII_CI_LOWER_GT)
    if not barIII_ok:
        detail = (f"margin_vs_AVR={m_avr:+.3f}(>0?) CI={ci_avr:+.3f} | "
                  f"margin_vs_capLRM={m_cap:+.3f}(>0?) CI={ci_cap:+.3f}")
        return _mechanism_terminal(order, "bar_iii", detail, A_BARIII_FAIL)
    order.append(_mk("bar_iii", "pass",
                     f"margin_vs_AVR={m_avr:+.3f}>0 (CI {ci_avr:+.3f}), "
                     f"margin_vs_capLRM={m_cap:+.3f}>0 (CI {ci_cap:+.3f})"))

    return _term(order, "DEC1_WIN", A_DEC1_WIN)


def _base():
    try:
        pins = load_probe_pins()
    except FileNotFoundError:
        pins = {}
    return {
        "best_zero_train_cell": 0.50, "within_span_recall": 0.80,
        "within_span_precision": 0.95, "ecbench_count_question_level": 0.55,
        "barii_margin": 0.15, "barii_ci_lower": 0.05, "mcnemar_agrees": True,
        "wrong_query_shuffled_acc": 0.20, "panel_max_acc": 0.30,
        "countledger_long_acc": 30.0, "avreasoner_long_acc": 22.30, "caption_lrm_long_acc": 24.0,
        "ci_lower_vs_avreasoner": 3.0, "ci_lower_vs_caption_lrm": 2.0,
        "trial_id_hash": pins.get("trial_id_hash"),
        "N": pins.get("N"),
        "manifest_hash": pins.get("manifest_hash"),
    }


def _selftest(check_pin=True):
    def term(over, pins=None):
        r = _base(); r.update(over); return dec1_verdict(r, pins=pins)["terminal"]

    assert term({})["gate"] == "DEC1_WIN"
    assert term({"within_span_recall": 0.50})["action"] == A_BARI_FAIL
    assert term({"within_span_precision": 0.70})["action"] == A_BARI_FAIL
    assert term({"ecbench_count_question_level": 0.20})["action"] == A_BARI_FAIL
    assert term({"best_zero_train_cell": 0.80, "within_span_recall": 0.80})["action"] == A_BARI_FAIL
    assert term({"within_span_recall": 0.70})["action"] == A_HUMAN
    assert term({"ecbench_count_question_level": 0.45})["action"] == A_HUMAN
    assert term({"barii_margin": 0.03})["gate"] == "MECHANISM_ONLY"
    assert term({"barii_ci_lower": 0.0})["gate"] == "MECHANISM_ONLY"
    assert term({"mcnemar_agrees": False})["gate"] == "MECHANISM_ONLY"
    assert term({"wrong_query_shuffled_acc": 0.40})["gate"] == "MECHANISM_ONLY"
    assert term({"barii_margin": 0.10})["action"] == A_HUMAN
    assert term({"countledger_long_acc": 22.0})["gate"] == "MECHANISM_ONLY"
    assert term({"caption_lrm_long_acc": 31.0})["gate"] == "MECHANISM_ONLY"
    assert term({"ci_lower_vs_avreasoner": 0.0})["gate"] == "MECHANISM_ONLY"
    assert term({"countledger_long_acc": 22.30})["action"] == A_HUMAN
    assert term({"avreasoner_long_acc": 25.0})["gate"] == "HOLD_AVR_DRIFT"

    v_mech = dec1_verdict({**_base(), "barii_margin": 0.0})
    assert v_mech["terminal"]["gate"] == "MECHANISM_ONLY"
    v = dec1_verdict({**_base(), "within_span_recall": 0.10, "barii_margin": -1.0})
    assert [o["gate"] for o in v["order"]] == ["trial_integrity", "bar_i"]

    pins = {"trial_id_hash": "abc", "N": 47, "manifest_hash": "def"}
    assert dec1_verdict({**_base(), "trial_id_hash": "wrong", "N": 47, "manifest_hash": "def"},
                        pins=pins)["terminal"]["gate"] == "INVALID_TRIAL_INTEGRITY"
    assert dec1_verdict({**_base(), "trial_id_hash": "abc", "N": 47, "manifest_hash": "def"},
                        pins=pins)["terminal"]["gate"] == "DEC1_WIN"
    assert len(derive_trial_id_hash(["b", "a", "c"])) == 64

    assert decision_rule(0.90)["band"] == "RESCOPE"
    assert decision_rule(0.70)["band"] == "GREENLIGHT_MID"
    assert decision_rule(0.40)["band"] == "GREENLIGHT_LOW"
    assert decision_rule(0.87)["band"] == "HUMAN"
    assert decision_rule(0.57)["band"] == "HUMAN"
    assert decision_rule(0.70, family_switch_delta=0.20)["family_switch"] is True
    assert decision_rule(0.70, family_switch_delta=0.15)["band"] == "HUMAN"
    assert decision_rule(0.70, family_switch_delta=0.16)["band"] == "HUMAN"
    assert decision_rule(0.70, family_switch_delta=0.18)["family_switch"] is True
    assert decision_rule(0.70, family_switch_delta=0.12)["family_switch"] is False

    print("countledger_verdict self-test: PASS")

    if check_pin:
        ok, actual = check_meta_pin()
        if actual is None:
            raise AssertionError("FROZEN META MISSING — self-test fails closed.")
        if not ok:
            raise AssertionError(f"FROZEN META MUTATED: sha256={actual} != pinned {FROZEN_META_SHA256}")
        print(f"  [pin] frozen-meta sha256 MATCHES {FROZEN_META_SHA256[:12]}...")
        ok_p, actual_p = check_probe_pins_pin()
        if actual_p is None:
            raise AssertionError("PROBE PINS MISSING — self-test fails closed.")
        if not ok_p:
            raise AssertionError(f"PROBE PINS MUTATED: sha256={actual_p} != pinned {PROBE_PINS_SHA256}")
        print(f"  [pin] probe-pins sha256 MATCHES {PROBE_PINS_SHA256[:12]}...")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-pin", action="store_true")
    ap.add_argument("--results")
    ap.add_argument("--decision-rule", type=float, metavar="BEST_CELL")
    ap.add_argument("--family-switch-delta", type=float, default=0.0)
    args = ap.parse_args()
    if args.check_pin:
        ok_m, actual_m = check_meta_pin()
        ok_p, actual_p = check_probe_pins_pin()
        print(json.dumps({"meta_pin_ok": ok_m, "meta_actual": actual_m, "meta_pinned": FROZEN_META_SHA256,
                          "probe_pins_pin_ok": ok_p, "probe_pins_actual": actual_p,
                          "probe_pins_pinned": PROBE_PINS_SHA256}, indent=2))
        sys.exit(0 if (ok_m and ok_p) else 1)
    if args.selftest:
        _selftest()
    elif args.decision_rule is not None:
        _require_pins()
        print(json.dumps(decision_rule(args.decision_rule, args.family_switch_delta), indent=2, ensure_ascii=False))
    elif args.results:
        _require_pins()
        with open(args.results) as f:
            print(json.dumps(dec1_verdict(json.load(f)), indent=2, ensure_ascii=False))
    else:
        _require_pins()
        print(json.dumps(dec1_verdict(_base()), indent=2, ensure_ascii=False))
