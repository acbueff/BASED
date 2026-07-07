#!/usr/bin/env python
"""LEDGER-V verdict tree — the pre-registered, MECE, ORDERED kill ladder (LV-P01 -> LV-RUN).

ORDER (Fable-frozen, first failing gate is TERMINAL):
  LV_P01_ORACLE : oracle_acc - published_comparator >= +0.15   (UPPER BOUND; no headroom -> KILL)
  LV_P01_EATER  : oracle_acc - eater_acc            >= +0.10   (A5 thinking-VLM within 10pts -> KILL)
  LV_P1b        : p1b_precision >= 0.90 AND question_level >= 0.45   (gold-span-restricted, RUN FIRST;
                  question_level is DECISIVE; the LIKELY death = counting-side false-positive compounding)
  LV_P1a        : p1a_recall   >= 0.90                          (read-once coverage localization)
  LV_RUN        : method_acc - panel_max_acc >= +0.05 AND mcnemar_p < 0.05   (realized; evaluated at LV-RUN
                  only if its inputs are present — else P1a-pass = SURVIVED_TO_LV1b, unblocking the heavy build)

A +/- BAND around a threshold routes to HUMAN_REVIEW. Bars are FROZEN in ledger_v_frozen_meta.json
(chmod 444); this tree is code-bound to them and SHA256-PINNED to the meta (ORCHESTRATION global rule d):
if a RUN agent mutates a bar, the self-test's pin check fails CLOSED. torch-free -> CPU, no model.

Pattern: scripts/pixledger_min_verdict.py / scripts/e0_a8_verdict.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FROZEN_META = os.path.join(ROOT, "research", "ledger_v_frozen_meta.json")

# SHA256 of research/ledger_v_frozen_meta.json AFTER LV0 chmod 444 + freeze. Pinned per ORCHESTRATION global
# rule d: a bar mutation changes this hash -> the self-test fails closed (a RUN agent cannot certify a
# mutated-bar run). A legitimate bar change is a human/Fable DEC that re-pins here, never an agent edit.
FROZEN_META_SHA256 = "267d151224a24f3e7321ea4fef61b2724118fe4de4ea1e1d2707282a3724c464"

# ── FROZEN bars (mirror ledger_v_frozen_meta.json::kill_probe_bars_FROZEN) ──
BAND = 0.03
T_ORACLE_HEADROOM = 0.15    # LV_P01_oracle: oracle - published comparator (Qwen3-VL-8B: count .1141 / enum .1949)
T_EATER = 0.10              # LV_P01_eater_ABSOLUTE: KILL iff oracle - max(panel incl. A5) < 10 pts
T_P1B_PRECISION = 0.90      # LV_P1b within-span per-event precision (no phantom instances)
T_QLEVEL = 0.45             # LV_P1_question_level (Fable-recalibrated 0.60->0.45; DECISIVE)
T_P1A_RECALL = 0.90         # LV_P1a read-once coverage / gold-event localization recall
T_RUN_MARGIN = 0.05         # LV_RUN realized: method - max(panel A1-A8)
T_MCNEMAR_P = 0.05          # LV_RUN paired significance

A_ORACLE_KILL = ("KILL_NO_HEADROOM -> oracle within +0.15 of the published working-scale comparator; no "
                 "ceiling to chase. PARK.")
A_EATER_KILL = ("KILL_EATER -> the A5 thinking-VLM (list-then-count decomposition) is within 10pts of the "
                "oracle; the verified-ledger mechanism buys no residual. PARK.")
A_P1B_KILL = ("KILL_P1b_WITHIN_SPAN -> gold-span-restricted extraction fails within-span recognition "
              "(precision or question-level); the MODAL death (counting-side false-positive compounding). PARK.")
A_P1A_KILL = ("KILL_P1a_COVERAGE -> read-once exhaustive recall < 0.90; localization leg fails. PARK.")
A_RUN_KILL = ("KILL_LV_RUN -> realized method does not beat the composed panel A1-A8 by +0.05 at McNemar "
              "p<0.05; no win under the panel. PARK.")
A_SURVIVED_LV1b = ("SURVIVED_TO_LV1b -> oracle/eater/P1b/P1a all clear -> unblock LV1b (build the composed "
                   "video panel A1-A8 + the sparse-event stratum harness for the realized LV_RUN).")
A_WIN = ("LV_RUN_WIN -> realized verified-ledger beats the composed panel by >=+0.05 at p<0.05. Headline: "
         "coverage-guaranteed verified ledger beats programmatic SEARCH (A8/HPP) on sparse video events.")
A_HUMAN = "HUMAN_REVIEW (a datum sits within the +/-0.03 band of its bar; consult Fable on the leaf)."


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr):
    return abs(v - thr) <= BAND


def ledger_v_verdict(res: dict):
    """Inputs (means over the SAME in-scope enum/count subset unless noted):
        oracle_acc           : LV_P01 gold-span-restricted records -> Python accuracy (UPPER BOUND)
        published_comparator : Qwen3-VL-8B on the matching subset (count 0.1141 / enum 0.1949)
        eater_acc            : LV_P01 A5 thinking-VLM-with-decomposition accuracy (max panel at LV-RUN)
        p1b_precision        : LV_P1b per-event within-span precision
        question_level       : LV_P1b/P1 question-level exact (DECISIVE)
        p1a_recall           : LV_P1a read-once coverage localization recall
      OPTIONAL (LV-RUN only): method_acc, panel_max_acc, mcnemar_p -> the realized gate.
    Returns {"order":[...], "terminal": {"gate","action"}}. LV-P01 supplies only the first six keys and
    terminates at SURVIVED_TO_LV1b."""
    order = []

    # ── LV_P01_ORACLE — headroom over the published comparator ──
    head = res["oracle_acc"] - res["published_comparator"]
    if _band(head, T_ORACLE_HEADROOM):
        order.append(_mk("LV_P01_ORACLE", "human", f"oracle-comparator={head:+.3f} ~ +{T_ORACLE_HEADROOM}"))
        return _term(order, "LV_P01_ORACLE", A_HUMAN)
    if head < T_ORACLE_HEADROOM:
        order.append(_mk("LV_P01_ORACLE", "fail", f"oracle-comparator={head:+.3f} < +{T_ORACLE_HEADROOM}"))
        return _term(order, "LV_P01_ORACLE", A_ORACLE_KILL)
    order.append(_mk("LV_P01_ORACLE", "pass",
                     f"oracle={res['oracle_acc']:.3f}, headroom {head:+.3f} >= +{T_ORACLE_HEADROOM}"))

    # ── LV_P01_EATER — A5 thinking-VLM within 10 pts of the oracle -> KILL ──
    gap = res["oracle_acc"] - res["eater_acc"]
    if _band(gap, T_EATER):
        order.append(_mk("LV_P01_EATER", "human", f"oracle-eater={gap:+.3f} ~ {T_EATER}"))
        return _term(order, "LV_P01_EATER", A_HUMAN)
    if gap < T_EATER:
        order.append(_mk("LV_P01_EATER", "fail", f"oracle-eater={gap:+.3f} < {T_EATER} (eater closes the gap)"))
        return _term(order, "LV_P01_EATER", A_EATER_KILL)
    order.append(_mk("LV_P01_EATER", "pass", f"oracle-eater={gap:+.3f} >= {T_EATER}"))

    # ── LV_P1b — gold-span-restricted within-span recognition (RUN FIRST): precision + question_level ──
    legs_b = [("p1b_precision", res["p1b_precision"], T_P1B_PRECISION),
              ("question_level", res["question_level"], T_QLEVEL)]
    v = _multi_leg(order, "LV_P1b", legs_b, A_P1B_KILL)
    if v is not None:
        return v

    # ── LV_P1a — read-once exhaustive coverage recall ──
    legs_a = [("p1a_recall", res["p1a_recall"], T_P1A_RECALL)]
    v = _multi_leg(order, "LV_P1a", legs_a, A_P1A_KILL)
    if v is not None:
        return v

    # ── LV_RUN — realized vs the composed panel (evaluated ONLY if LV-RUN inputs are present) ──
    if {"method_acc", "panel_max_acc", "mcnemar_p"} <= set(res):
        margin = res["method_acc"] - res["panel_max_acc"]
        p = res["mcnemar_p"]
        sig = p < T_MCNEMAR_P
        if _band(margin, T_RUN_MARGIN):
            order.append(_mk("LV_RUN", "human", f"method-panel={margin:+.3f} ~ +{T_RUN_MARGIN} (p={p:.3g})"))
            return _term(order, "LV_RUN", A_HUMAN)
        if margin < T_RUN_MARGIN or not sig:
            order.append(_mk("LV_RUN", "fail", f"method-panel={margin:+.3f} (>=+{T_RUN_MARGIN}?), p={p:.3g}"))
            return _term(order, "LV_RUN", A_RUN_KILL)
        order.append(_mk("LV_RUN", "pass", f"method-panel={margin:+.3f} >= +{T_RUN_MARGIN}, p={p:.3g}<{T_MCNEMAR_P}"))
        return _term(order, "LV_RUN_WIN", A_WIN)

    # all LV-P01 cheap-kill gates cleared; LV_RUN not yet evaluated -> unblock the heavy LV1b build
    return _term(order, "SURVIVED_TO_LV1b", A_SURVIVED_LV1b)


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


def _term(order, gate, action):
    return {"order": order, "terminal": {"gate": gate, "action": action}}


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


# ─────────────────────────── self-test: every terminal branch + the pin ───────────────────────────

def _base():
    """A clean SURVIVED_TO_LV1b run: real headroom, eater far below oracle, both P1 gates clear of the band."""
    return {"oracle_acc": 0.75, "published_comparator": 0.1141, "eater_acc": 0.30,
            "p1b_precision": 0.95, "question_level": 0.55, "p1a_recall": 0.95}


def _selftest(check_pin=True):
    def term(over):
        r = _base(); r.update(over); return ledger_v_verdict(r)["terminal"]

    # SURVIVED_TO_LV1b (base, no LV_RUN inputs)
    assert term({})["gate"] == "SURVIVED_TO_LV1b", term({})
    # LV_P01_ORACLE kill: no headroom over the comparator
    assert term({"oracle_acc": 0.20})["action"] == A_ORACLE_KILL
    # LV_P01_ORACLE band: headroom exactly +0.15 -> human
    assert term({"oracle_acc": 0.1141 + 0.15})["gate"] == "LV_P01_ORACLE"
    assert term({"oracle_acc": 0.1141 + 0.15})["action"] == A_HUMAN
    # LV_P01_EATER kill: eater within 10pts of oracle (gap 0.02, clear of the band around 0.10)
    assert term({"eater_acc": 0.73})["action"] == A_EATER_KILL
    # LV_P01_EATER band: gap exactly 0.10 -> human
    assert term({"eater_acc": 0.75 - 0.10})["action"] == A_HUMAN
    # LV_P1b kills: precision leg, then the decisive question_level leg
    assert term({"p1b_precision": 0.70})["action"] == A_P1B_KILL
    assert term({"question_level": 0.20})["action"] == A_P1B_KILL   # DECISIVE
    # LV_P1b band on the decisive leg (question_level exactly at 0.45) -> human
    assert term({"question_level": 0.45})["action"] == A_HUMAN
    # LV_P1a kill: coverage recall below 0.90
    assert term({"p1a_recall": 0.70})["action"] == A_P1A_KILL
    # LV_P1a band: recall exactly 0.90 -> human
    assert term({"p1a_recall": 0.90})["action"] == A_HUMAN
    # LV_RUN (inputs present): win vs panel, and a loss
    assert term({"method_acc": 0.42, "panel_max_acc": 0.30, "mcnemar_p": 0.001})["action"] == A_WIN
    assert term({"method_acc": 0.30, "panel_max_acc": 0.30, "mcnemar_p": 0.001})["action"] == A_RUN_KILL  # margin 0<0.05
    assert term({"method_acc": 0.42, "panel_max_acc": 0.30, "mcnemar_p": 0.20})["action"] == A_RUN_KILL   # not sig
    # ordering: a LV_P01_ORACLE kill never reports a P1 leg (first-fail terminal)
    v = ledger_v_verdict({**_base(), "oracle_acc": 0.20, "p1b_precision": 0.10})
    assert [o["gate"] for o in v["order"]] == ["LV_P01_ORACLE"]
    # ordering: P1b precedes P1a — a P1b fail never reports P1a
    v2 = ledger_v_verdict({**_base(), "p1b_precision": 0.10, "p1a_recall": 0.10})
    assert [o["gate"] for o in v2["order"]][-1] == "LV_P1b"
    print("ledger_v_verdict self-test: PASS (all terminal branches + ordering: oracle->eater->P1b->P1a->LV_RUN)")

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
    ap.add_argument("--results", help="a results JSON with the input keys -> emit the verdict")
    args = ap.parse_args()
    if args.check_pin:
        ok, actual = check_meta_pin()
        print(json.dumps({"pin_ok": ok, "actual": actual, "pinned": FROZEN_META_SHA256}, indent=2))
        sys.exit(0 if ok else 1)
    if args.selftest:
        _selftest()
    elif args.results:
        with open(args.results) as f:
            res = json.load(f)
        print(json.dumps(ledger_v_verdict(res), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(ledger_v_verdict(_base()), indent=2, ensure_ascii=False))
