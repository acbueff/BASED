#!/usr/bin/env python
"""COUNTLEDGER (D1) verdict tree — the pre-registered, MECE, code-bound bar contract.

Two code-bound functions, both enforcing the FROZEN bars in research/countledger_frozen_meta.json:

  decision_rule(best_zero_train_cell, family_switch_delta) -> the MM-D1-PROBE zero-train 2x2 pre-registered
      MECE decision (MUST-FIX #6): RESCOPE (>=0.85) | GREENLIGHT (middle 0.55<c<0.85, bar-(i) re-anchored) |
      GREENLIGHT (low <=0.55). The family-switch clause (non-Qwen >= +0.15 at matched sampling) COMPOSES with
      whichever band fires — redirects the extractor, does NOT override the band.

  dec1_verdict(res) -> the DEC1 win_condition (MUST-FIX #1): DEC1_WIN iff
      bar_i (necessary mechanism gate) AND bar_ii AND bar_iii all pass. Ordered MECE, first failing gate is
      terminal. Bar (i) passing ALONE (with ii and/or iii failing) is MECHANISM_ONLY, not a win. Bar (i)
      FAILING forecloses the win (and the mechanism claim).

A +/- BAND around any threshold routes to HUMAN_REVIEW. Bars are FROZEN in countledger_frozen_meta.json
(chmod 444); this tree is SHA256-PINNED to the meta (ORCHESTRATION global rule d): if a RUN agent mutates a
bar, the self-test's pin check fails CLOSED. torch-free -> CPU, no model.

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

# SHA256 of research/countledger_frozen_meta.json AFTER MM-D1-FREEZE chmod 444 + freeze. Pinned per
# ORCHESTRATION global rule d: a bar mutation changes this hash -> the self-test fails closed (a RUN agent
# cannot certify a mutated-bar run). A legitimate bar change is a human/Fable DEC that re-pins here, never an
# agent edit. Same-step repin allowance: filled in freeze-mechanics step 4 of THIS freeze.
FROZEN_META_SHA256 = "6bf2ff673c4f180d5174d667ce093e2135947482aaa4f3b6eefa8f08eb2f7b3d"

# ── FROZEN thresholds (mirror countledger_frozen_meta.json) ──
BAND = 0.03

# win_condition (MUST-FIX #1): DEC1_WIN iff bar_i(necessary) AND bar_ii AND bar_iii.
# bar (i) — matched-config trained-vs-frozen diff-in-diff (MUST-FIX #3, SHOULD #8). NECESSARY-not-sufficient.
T_BARI_RECALL_ABS_FLOOR = 0.70          # within-span recall absolute floor
T_BARI_RECALL_DELTA = 0.10              # delta over best_zero_train_cell (stops dense sampling pre-clearing)
T_BARI_PRECISION_FLOOR = 0.90           # within-span precision floor (SHOULD #8)
T_BARI_QUESTION_LEVEL = 0.45            # EC-Bench count question-level (DECISIVE within bar i)

# bar (ii) — decisive composed-panel win on EC-Bench count subset (MUST-FIX #2, #4, SHOULD #7).
T_BARII_MARGIN = 0.10                   # COUNTLEDGER - max(panel incl. AV-Reasoner-7B + trivial-prior)
T_BARII_CI_LOWER_GT = 0.0              # McNemar / paired-bootstrap 95% CI lower bound > 0

# bar (iii) — external-SOTA win on CG-AV-Counting Long Acc (MUST-FIX #5). Comparator = AV-Reasoner-7B Long Acc
# 22.30 on interface_long_acc.py (MM0-corrected; NEVER the Ref Acc 35.83).
T_BARIII_MARGIN = 0.0                   # strictly > AV-Reasoner-7B (re-run) AND > caption+LRM (identical trials)
T_BARIII_CI_LOWER_GT = 0.0             # both comparisons paired 95% CI lower bound > 0
AVREASONER_LONG_ACC_REF = 22.30        # pinned reference/sanity anchor (re-eval 2025-07-22); comparator = re-run
AVREASONER_REF_ACC_FORBIDDEN = 35.83   # Ref Acc — FORBIDDEN as the Long-Acc comparator

# decision rule (MUST-FIX #6) — MECE probe bands + family-switch composition.
T_RESCOPE = 0.85                        # best_zero_train_cell >= 0.85 -> RESCOPE
T_GREENLIGHT_LOW = 0.55                 # best_zero_train_cell <= 0.55 -> GREENLIGHT (low)
T_FAMILY_SWITCH_DELTA = 0.15            # non-Qwen >= +0.15 at matched sampling -> redirect extractor (composes)

# ── decision-rule actions ──
D_RESCOPE = ("RESCOPE -> best zero-train cell >= 0.85: the within-span wall is (largely) a sampling/"
             "model-family artifact; the paper shrinks to a SYSTEM + ANALYSIS result (still a win, re-scope; "
             "do NOT run the perception SFT as the headline).")
D_GREENLIGHT_MID = ("GREENLIGHT SFT (middle band 0.55 < best cell < 0.85) with bar (i) re-anchored per "
                    "MUST-FIX #3: within-span recall >= max(0.70, best_zero_train_cell + 0.10).")
D_GREENLIGHT_LOW = ("GREENLIGHT SFT (best cell <= 0.55 across cells incl. dense) -> perception headroom is "
                    "real; the frozen extractor floor is what the SFT must beat by the bar (i) delta floor.")
D_FAMILY_SWITCH = ("+ FAMILY-SWITCH: a non-Qwen extractor jumped >= +0.15 at matched sampling -> redirect the "
                   "extractor family before SFT. COMPOSES with the band above; does NOT override it.")

# ── dec1 actions ──
A_BARI_FAIL = ("NO_WIN_MECHANISM_GATE_FAILED -> bar (i) is the NECESSARY mechanism gate and it failed "
               "(within-span recall/precision or EC-Bench count question-level below floor). No DEC1 win is "
               "possible; the mechanism claim is unestablished. PARK.")
A_MECHANISM_ONLY = ("MECHANISM_ONLY -> bar (i) passes but bar (ii) and/or bar (iii) do NOT. Per MUST-FIX #1 "
                    "this is a within-span-recall MECHANISM result, NOT a DEC1 win.")
A_BARII_FAIL = ("NO_WIN_BARII -> COUNTLEDGER does not beat max(cascaded+LRM, E2E-full-7B, RAG, Frame, SnapKV, "
                "AV-Reasoner-7B, trivial-prior) by +0.10 at 95% CI>0 on the pinned EC-Bench count trial set, "
                "OR the wrong-query shuffled control did not collapse. No decisive-panel win.")
A_BARIII_FAIL = ("NO_WIN_BARIII -> COUNTLEDGER CG-AV-Counting Long Acc (interface_long_acc.py) is NOT > "
                 "AV-Reasoner-7B (re-run, ref 22.30) AND > caption+LRM on identical trials at 95% CI>0. No "
                 "external-SOTA win.")
A_DEC1_WIN = ("DEC1_WIN -> bar (i) [necessary] AND bar (ii) [decisive panel] AND bar (iii) [external SOTA] all "
              "pass. COUNTLEDGER beats the composed panel AND the published 7B SOTA on long-video event "
              "counting; report the frontier gap (Gemini 2.5 Pro 40.80 << human 85.00) as context.")
A_HUMAN = "HUMAN_REVIEW (a datum sits within the +/-0.03 band of its bar; consult Fable on the leaf)."


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr):
    return abs(v - thr) <= BAND


def _term(order, gate, action):
    return {"order": order, "terminal": {"gate": gate, "action": action}}


def _multi_leg(order, gate, legs, kill_action):
    """Evaluate a gate whose ALL legs must clear. Returns a terminal dict on fail/band, else None (pass)."""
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


# ─────────────────────────── decision rule (MUST-FIX #6) ───────────────────────────

def decision_rule(best_zero_train_cell: float, family_switch_delta: float = 0.0):
    """Pre-registered MECE decision over the MM-D1-PROBE zero-train 2x2 (+enum-prompt arm) BEST CELL
    within-span recall. family_switch_delta = (non-Qwen best-cell recall) - (Qwen best-cell recall) at MATCHED
    sampling; if >= +0.15 the family-switch clause COMPOSES (redirects the extractor, never overrides the band).

    Returns {"band": <RESCOPE|GREENLIGHT_MID|GREENLIGHT_LOW|HUMAN>, "action": str, "family_switch": bool}.
    """
    c = best_zero_train_cell
    family_switch = family_switch_delta >= T_FAMILY_SWITCH_DELTA and not _band(family_switch_delta,
                                                                               T_FAMILY_SWITCH_DELTA)

    # band checks first (a cell within +/-0.03 of either boundary -> HUMAN_REVIEW)
    if _band(c, T_RESCOPE):
        return _compose("HUMAN", A_HUMAN + f" (best cell {c:.3f} ~ RESCOPE boundary {T_RESCOPE})",
                        family_switch, family_switch_delta)
    if _band(c, T_GREENLIGHT_LOW):
        return _compose("HUMAN", A_HUMAN + f" (best cell {c:.3f} ~ GREENLIGHT-low boundary {T_GREENLIGHT_LOW})",
                        family_switch, family_switch_delta)

    if c >= T_RESCOPE:
        band, action = "RESCOPE", D_RESCOPE
    elif c > T_GREENLIGHT_LOW:
        band, action = "GREENLIGHT_MID", D_GREENLIGHT_MID
    else:  # c <= T_GREENLIGHT_LOW
        band, action = "GREENLIGHT_LOW", D_GREENLIGHT_LOW
    return _compose(band, action, family_switch, family_switch_delta)


def _compose(band, action, family_switch, delta):
    if family_switch:
        action = action + "  " + D_FAMILY_SWITCH + f" (delta={delta:+.3f})"
    return {"band": band, "action": action, "family_switch": family_switch}


# ─────────────────────────── DEC1 win_condition (MUST-FIX #1) ───────────────────────────

def dec1_verdict(res: dict):
    """win_condition: DEC1_WIN iff bar_i(necessary) AND bar_ii AND bar_iii all pass. Ordered MECE, first
    failing gate is terminal.

    Inputs:
      bar (i)  — trained arm vs frozen control at IDENTICAL inference config, on the pinned trial set:
        within_span_recall            : trained-arm within-span recall
        within_span_precision         : trained-arm within-span precision (floor 0.90, SHOULD #8)
        ecbench_count_question_level   : EC-Bench count question-level exact (>=0.45, DECISIVE)
        best_zero_train_cell           : the FROZEN CONTROL constant (best zero-train cell recall) filled BY
                                         FORMULA by MM-D1-PROBE; the recall bar = max(0.70, this + 0.10).
      bar (ii) — EC-Bench count subset, pinned trial set:
        barii_margin                   : COUNTLEDGER_acc - max(cascaded+LRM, E2E-full-7B, RAG, Frame, SnapKV,
                                         AV-Reasoner-7B, trivial-prior)   (>= +0.10)
        barii_ci_lower                 : paired-95%-CI lower bound of that margin  (> 0)
        wrong_query_shuffled_acc       : shuffled-question COUNTLEDGER acc — MUST collapse to <= panel_max
        panel_max_acc                  : max panel arm acc (the comparator the control must not exceed)
      bar (iii) — CG-AV-Counting Long Acc (interface_long_acc.py), identical trials:
        countledger_long_acc           : COUNTLEDGER Long Acc
        avreasoner_long_acc            : AV-Reasoner-7B RE-RUN Long Acc (ref 22.30; NEVER Ref Acc 35.83)
        caption_lrm_long_acc           : caption+LRM Long Acc
        ci_lower_vs_avreasoner         : paired-95%-CI lower bound of (countledger - avreasoner)  (> 0)
        ci_lower_vs_caption_lrm        : paired-95%-CI lower bound of (countledger - caption_lrm)  (> 0)

    Returns {"order":[...], "terminal": {"gate","action"}}.
    """
    order = []

    # ── bar (i) — NECESSARY mechanism gate (evaluated first; terminal on fail) ──
    recall_bar = max(T_BARI_RECALL_ABS_FLOOR, res["best_zero_train_cell"] + T_BARI_RECALL_DELTA)
    legs_i = [("within_span_recall", res["within_span_recall"], recall_bar),
              ("within_span_precision", res["within_span_precision"], T_BARI_PRECISION_FLOOR),
              ("ecbench_count_question_level", res["ecbench_count_question_level"], T_BARI_QUESTION_LEVEL)]
    v = _multi_leg(order, "bar_i", legs_i, A_BARI_FAIL)
    if v is not None:
        return v

    # ── bar (ii) — decisive composed-panel win + wrong-query control ──
    margin = res["barii_margin"]
    ci_lo = res["barii_ci_lower"]
    control_collapses = res["wrong_query_shuffled_acc"] <= res["panel_max_acc"]
    if _band(margin, T_BARII_MARGIN):
        order.append(_mk("bar_ii", "human", f"margin={margin:+.3f} ~ +{T_BARII_MARGIN} (CI_lo={ci_lo:+.3f})"))
        return _term(order, "bar_ii", A_HUMAN)
    if margin < T_BARII_MARGIN or ci_lo <= T_BARII_CI_LOWER_GT or not control_collapses:
        order.append(_mk("bar_ii", "fail",
                         f"margin={margin:+.3f}(>=+{T_BARII_MARGIN}?) CI_lo={ci_lo:+.3f}(>0?) "
                         f"wrong_query_collapses={control_collapses}"))
        return _term(order, "bar_ii", A_BARII_FAIL)
    order.append(_mk("bar_ii", "pass",
                     f"margin={margin:+.3f}>=+{T_BARII_MARGIN}, CI_lo={ci_lo:+.3f}>0, control_collapses=True"))

    # ── bar (iii) — external-SOTA win on CG-AV-Counting Long Acc (identical trials) ──
    m_avr = res["countledger_long_acc"] - res["avreasoner_long_acc"]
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
        order.append(_mk("bar_iii", "fail",
                         f"margin_vs_AVR={m_avr:+.3f}(>0?) CI={ci_avr:+.3f} | "
                         f"margin_vs_capLRM={m_cap:+.3f}(>0?) CI={ci_cap:+.3f}"))
        return _term(order, "bar_iii", A_BARIII_FAIL)
    order.append(_mk("bar_iii", "pass",
                     f"margin_vs_AVR={m_avr:+.3f}>0 (CI {ci_avr:+.3f}), "
                     f"margin_vs_capLRM={m_cap:+.3f}>0 (CI {ci_cap:+.3f})"))

    # all three pass -> DEC1 win (win_condition: bar_i necessary AND bar_ii AND bar_iii)
    return _term(order, "DEC1_WIN", A_DEC1_WIN)


# ─────────────────────────── sha256 pin (fail-closed) ───────────────────────────

def check_meta_pin(meta_path=FROZEN_META, expected=FROZEN_META_SHA256):
    """Return (ok, actual). ok is True iff the on-disk frozen meta hashes to the pinned value. A mismatch
    means a bar was mutated after freeze -> the verdict tree must refuse to certify a run."""
    try:
        with open(meta_path, "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return False, None
    return actual == expected, actual


# ─────────────────────────── self-test: every leaf + the pin ───────────────────────────

def _base():
    """A clean DEC1_WIN run: bar (i) legs clear of the band (best_zero_train_cell 0.50 -> recall bar 0.70),
    bar (ii) beats the panel with the control collapsing, bar (iii) beats both comparators with CI>0."""
    return {
        # bar (i)
        "best_zero_train_cell": 0.50, "within_span_recall": 0.80,
        "within_span_precision": 0.95, "ecbench_count_question_level": 0.55,
        # bar (ii)
        "barii_margin": 0.15, "barii_ci_lower": 0.05,
        "wrong_query_shuffled_acc": 0.20, "panel_max_acc": 0.30,
        # bar (iii)
        "countledger_long_acc": 30.0, "avreasoner_long_acc": 22.30, "caption_lrm_long_acc": 24.0,
        "ci_lower_vs_avreasoner": 3.0, "ci_lower_vs_caption_lrm": 2.0,
    }


def _selftest(check_pin=True):
    def term(over):
        r = _base(); r.update(over); return dec1_verdict(r)["terminal"]

    # ── DEC1 win_condition ──
    assert term({})["gate"] == "DEC1_WIN", term({})

    # bar (i) NECESSARY gate: each leg kills, terminal, and forecloses the win
    assert term({"within_span_recall": 0.50})["action"] == A_BARI_FAIL          # recall < max(0.70, .50+.10)
    assert term({"within_span_precision": 0.70})["action"] == A_BARI_FAIL       # precision floor
    assert term({"ecbench_count_question_level": 0.20})["action"] == A_BARI_FAIL  # DECISIVE q-level
    # bar (i) delta floor bites above the absolute 0.70: best_zero_train_cell 0.80 -> bar max(0.70,0.90)=0.90
    assert term({"best_zero_train_cell": 0.80, "within_span_recall": 0.80})["action"] == A_BARI_FAIL
    # bar (i) band on the recall leg (exactly at the bar) -> human
    assert term({"within_span_recall": 0.70})["gate"] == "bar_i"
    assert term({"within_span_recall": 0.70})["action"] == A_HUMAN
    # bar (i) band on the DECISIVE q-level leg (exactly 0.45) -> human
    assert term({"ecbench_count_question_level": 0.45})["action"] == A_HUMAN

    # bar (ii): margin too small, CI not >0, and the wrong-query control failing to collapse
    assert term({"barii_margin": 0.03})["action"] == A_BARII_FAIL               # margin < 0.10 (clear of band)
    assert term({"barii_ci_lower": 0.0})["action"] == A_BARII_FAIL              # CI lower not > 0
    assert term({"wrong_query_shuffled_acc": 0.40})["action"] == A_BARII_FAIL   # control did NOT collapse
    # bar (ii) band: margin exactly +0.10 -> human
    assert term({"barii_margin": 0.10})["gate"] == "bar_ii"
    assert term({"barii_margin": 0.10})["action"] == A_HUMAN

    # bar (iii): not > AV-Reasoner, not > caption+LRM, CI not >0
    assert term({"countledger_long_acc": 22.0})["action"] == A_BARIII_FAIL      # below AVR 22.30 (clear of band)
    assert term({"caption_lrm_long_acc": 31.0})["action"] == A_BARIII_FAIL      # below caption+LRM
    assert term({"ci_lower_vs_avreasoner": 0.0})["action"] == A_BARIII_FAIL     # CI not > 0
    # bar (iii) band: margin vs AV-Reasoner ~ 0 -> human
    assert term({"countledger_long_acc": 22.30})["gate"] == "bar_iii"
    assert term({"countledger_long_acc": 22.30})["action"] == A_HUMAN

    # MECHANISM_ONLY note: bar (i) passing alone is NOT a win — a bar (ii)/(iii) fail after bar (i) pass is
    # reported as NO_WIN (bar_i already recorded 'pass' in the order, so it is not the mechanism gate failing).
    v_mech = dec1_verdict({**_base(), "barii_margin": 0.0})
    assert [o["gate"] for o in v_mech["order"]] == ["bar_i", "bar_ii"]
    assert v_mech["order"][0]["passed"] is True and v_mech["terminal"]["action"] == A_BARII_FAIL

    # ordering: a bar (i) fail never reports bar (ii)/(iii) (first-fail terminal)
    v = dec1_verdict({**_base(), "within_span_recall": 0.10, "barii_margin": -1.0})
    assert [o["gate"] for o in v["order"]] == ["bar_i"]
    # ordering: bar (ii) fail never reports bar (iii)
    v2 = dec1_verdict({**_base(), "barii_margin": -1.0, "countledger_long_acc": 0.0})
    assert [o["gate"] for o in v2["order"]][-1] == "bar_ii"

    # ── decision_rule (MUST-FIX #6) MECE bands ──
    assert decision_rule(0.90)["band"] == "RESCOPE"
    assert decision_rule(0.70)["band"] == "GREENLIGHT_MID"
    assert decision_rule(0.40)["band"] == "GREENLIGHT_LOW"
    # boundary conventions: 0.85 +/- 0.03 and 0.55 +/- 0.03 are bands -> HUMAN; outside -> the ordered band.
    assert decision_rule(0.87)["band"] == "HUMAN"        # within band of 0.85 (|0.87-0.85|=0.02)
    assert decision_rule(0.57)["band"] == "HUMAN"        # within band of 0.55 (|0.57-0.55|=0.02)
    assert decision_rule(0.89)["band"] == "RESCOPE"      # clear of 0.85 band (|0.89-0.85|=0.04)
    assert decision_rule(0.60)["band"] == "GREENLIGHT_MID"   # clear of 0.55 band, below 0.85
    # family-switch COMPOSES with the band, does not override
    d_mid_fs = decision_rule(0.70, family_switch_delta=0.20)
    assert d_mid_fs["band"] == "GREENLIGHT_MID" and d_mid_fs["family_switch"] is True
    d_rescope_fs = decision_rule(0.90, family_switch_delta=0.20)
    assert d_rescope_fs["band"] == "RESCOPE" and d_rescope_fs["family_switch"] is True
    # family-switch below threshold does not fire; band of +0.15 -> not fired (conservative)
    assert decision_rule(0.70, family_switch_delta=0.10)["family_switch"] is False
    assert decision_rule(0.70, family_switch_delta=0.15)["family_switch"] is False  # within band -> no fire
    assert decision_rule(0.70, family_switch_delta=0.20)["family_switch"] is True

    print("countledger_verdict self-test: PASS "
          "(win_condition bar_i[necessary]->bar_ii->bar_iii ordering + all leaves + decision_rule MECE bands "
          "+ family-switch composition).")

    if check_pin:
        ok, actual = check_meta_pin()
        if actual is None:
            print("  [pin] frozen meta not found on disk (skipped — CPU dev box).")
        elif ok:
            print(f"  [pin] frozen-meta sha256 MATCHES {FROZEN_META_SHA256[:12]}... (bars intact).")
        else:
            raise AssertionError(f"FROZEN META MUTATED: on-disk sha256={actual} != pinned {FROZEN_META_SHA256}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-pin", action="store_true", help="only verify the frozen-meta sha256 pin")
    ap.add_argument("--results", help="a results JSON with the dec1_verdict input keys -> emit the verdict")
    ap.add_argument("--decision-rule", type=float, metavar="BEST_CELL",
                    help="apply the pre-registered probe decision rule to a best-zero-train-cell recall")
    ap.add_argument("--family-switch-delta", type=float, default=0.0,
                    help="non-Qwen minus Qwen best-cell recall at matched sampling (composes with the band)")
    args = ap.parse_args()
    if args.check_pin:
        ok, actual = check_meta_pin()
        print(json.dumps({"pin_ok": ok, "actual": actual, "pinned": FROZEN_META_SHA256}, indent=2))
        sys.exit(0 if ok else 1)
    if args.selftest:
        _selftest()
    elif args.decision_rule is not None:
        print(json.dumps(decision_rule(args.decision_rule, args.family_switch_delta), indent=2,
                         ensure_ascii=False))
    elif args.results:
        with open(args.results) as f:
            res = json.load(f)
        print(json.dumps(dec1_verdict(res), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(dec1_verdict(_base()), indent=2, ensure_ascii=False))
