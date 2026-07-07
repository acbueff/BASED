#!/usr/bin/env python
"""PIXLEDGER MINIMAL verdict tree — the P0 / P0b / P1 kill ladder (P-P01).

Pre-registered, MECE, ORDERED (first failing gate is terminal). Encodes ONLY the cheap-kill ladder that
P-P01 runs — P2 (parser-gate) and P3 (realized) live in the FULL scripts/pixledger_verdict.py built by P1b.
Bars are FROZEN in pixledger_frozen_meta.json (chmod 444); this tree is code-bound to them and SHA256-PINNED
to the meta (ORCHESTRATION global rule d): if a RUN agent mutates a bar, the self-test's pin check fails.
torch-free -> runs on CPU with no model.

Ladder (kill-cheapest-first):
  P0  oracle headroom   : oracle_acc - published_comparator >= +0.15  (UPPER BOUND; no headroom -> KILL)
  P0b eater             : oracle_acc - eater_acc >= 0.05              (thinking-VLM-on-full within 5pts -> KILL)
  P1  SCC-gate          : precision>=0.95 AND recall>=0.90 AND yield>=0.70 AND question_level>=0.80
                          (ALL must hold; question_level is DECISIVE; any fail -> KILL)
A +/- BAND around a threshold routes to HUMAN_REVIEW. SURVIVED unblocks P1b (the heavy panel build).

The floor-arithmetic coupling (Fable BLOCKER-A) is REPORTED (not gated here): delivered = yield x
question_level; P3 (+0.10 vs the run-panel, abstention=WRONG) is reachable ONLY IF the run-panel <= delivered
- 0.10 on the in-scope split. P-P01 records this so P-RUN does not chase an arithmetically-dead build.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FROZEN_META = os.path.join(ROOT, "research", "pixledger_frozen_meta.json")

# SHA256 of research/pixledger_frozen_meta.json AFTER chmod 444 + human ratification (P0d footer).
# Pinned per ORCHESTRATION global rule d: a bar mutation changes this hash -> the self-test fails closed.
# REPIN 2026-07-07 (human-authorized): the CiteVQA `WaveA_ratified_substrate_amendment_2026-07-07`
# field + linter reformat changed the file bytes; git-diff verified ALL bar objects
# (kill_probe_bars_FROZEN / P0_published_comparator_FROZEN / panel_fairness_rule / scope) BYTE-IDENTICAL,
# NO bar moved. Old pin 9962656b… → refreshed to the on-disk hash below.
FROZEN_META_SHA256 = "0b772117c2b2c5f2dcdaef266aa5bb8de298af5d6abf062684f153947e7ce726"

# ── FROZEN bars (mirror pixledger_frozen_meta.json::kill_probe_bars_FROZEN) ──
BAND = 0.03
T_P0_HEADROOM = 0.15        # P0_oracle: oracle - published comparator
T_P0B_EATER = 0.05          # P0b: KILL iff oracle - eater < 5 pts
T_PRECISION = 0.95          # P1 per-record precision (AMENDED up from 0.90)
T_RECALL = 0.90             # P1 gold-region recall (Fable BLOCKER-2)
T_YIELD = 0.70              # P1 record yield
T_QLEVEL = 0.80             # P1 question-level all-records-correct (DECISIVE gate)
T_P3_OVER_PANEL = 0.10      # (reported) P3 realized bar vs the run-panel

A_P0_KILL = "KILL_NO_HEADROOM -> oracle within +0.15 of the published comparator; no ceiling to chase. PARK."
A_P0B_KILL = "KILL_EATER -> a plain thinking-VLM-on-full is within 5pts of the oracle; the mechanism buys nothing. PARK."
A_P1_KILL = "KILL_SCC_GATE -> verified 7-8B extraction fails a P1 leg (the modal death; SCC 0.78 wall recurs under execution). PARK."
A_SURVIVED = "SURVIVED -> P0/P0b/P1 all clear -> unblock P1b (build the composed panel + parser-only trap arm)."
A_HUMAN = "HUMAN_REVIEW (a datum sits within the +/-0.03 band of its bar; consult Fable on the leaf)."


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr):
    return abs(v - thr) <= BAND


def pixledger_min_verdict(res: dict):
    """Inputs (means over the SAME in-scope cross-page numeric subset):
        oracle_acc          : P0 gold-region-records -> Python accuracy (UPPER BOUND)
        published_comparator: max published working-scale (<=8-9B) end-task acc on the closest split
        eater_acc           : P0b thinking-VLM-on-full accuracy
        precision, recall, yield, question_level : the four P1 SCC-gate legs
    Returns {"order": [...], "terminal": {"gate","action"}, "floor_arithmetic": {...}}."""
    order = []

    # ── P0 — oracle headroom (band -> human; below bar -> KILL) ──
    oa, comp = res["oracle_acc"], res["published_comparator"]
    head = oa - comp
    if _band(head, T_P0_HEADROOM):
        order.append(_mk("P0_ORACLE", "human", f"oracle-comparator={head:+.3f} ~ +{T_P0_HEADROOM}"))
        return {"order": order, "terminal": {"gate": "P0_ORACLE", "action": A_HUMAN},
                "floor_arithmetic": _floor(res)}
    if head < T_P0_HEADROOM:
        order.append(_mk("P0_ORACLE", "fail", f"oracle-comparator={head:+.3f} < +{T_P0_HEADROOM}"))
        return {"order": order, "terminal": {"gate": "P0_ORACLE", "action": A_P0_KILL},
                "floor_arithmetic": _floor(res)}
    order.append(_mk("P0_ORACLE", "pass", f"oracle={oa:.3f}, headroom {head:+.3f} >= +{T_P0_HEADROOM}"))

    # ── P0b — eater (thinking-VLM-on-full within 5 pts of the oracle -> KILL) ──
    ea = res["eater_acc"]
    gap = oa - ea
    if _band(gap, T_P0B_EATER):
        order.append(_mk("P0B_EATER", "human", f"oracle-eater={gap:+.3f} ~ {T_P0B_EATER}"))
        return {"order": order, "terminal": {"gate": "P0B_EATER", "action": A_HUMAN},
                "floor_arithmetic": _floor(res)}
    if gap < T_P0B_EATER:
        order.append(_mk("P0B_EATER", "fail", f"oracle-eater={gap:+.3f} < {T_P0B_EATER} (eater recovers the gap)"))
        return {"order": order, "terminal": {"gate": "P0B_EATER", "action": A_P0B_KILL},
                "floor_arithmetic": _floor(res)}
    order.append(_mk("P0B_EATER", "pass", f"oracle-eater={gap:+.3f} >= {T_P0B_EATER}"))

    # ── P1 — the SCC-gate (ALL FOUR legs; question_level DECISIVE). Band on the decisive leg -> human. ──
    p, r, y, q = res["precision"], res["recall"], res["yield"], res["question_level"]
    legs = [("precision", p, T_PRECISION), ("recall", r, T_RECALL),
            ("yield", y, T_YIELD), ("question_level", q, T_QLEVEL)]
    fails = [(name, v, thr) for name, v, thr in legs if v < thr and not _band(v, thr)]
    bands = [(name, v, thr) for name, v, thr in legs if _band(v, thr)]
    detail = " ".join(f"{name}={v:.3f}(>={thr})" for name, v, thr in legs)
    if fails:
        order.append(_mk("P1_SCC_GATE", "fail",
                         detail + " | FAIL: " + ",".join(f"{n}={v:.3f}<{t}" for n, v, t in fails)))
        return {"order": order, "terminal": {"gate": "P1_SCC_GATE", "action": A_P1_KILL},
                "floor_arithmetic": _floor(res)}
    if bands:
        order.append(_mk("P1_SCC_GATE", "human", detail + " | BAND: " + ",".join(n for n, _, _ in bands)))
        return {"order": order, "terminal": {"gate": "P1_SCC_GATE", "action": A_HUMAN},
                "floor_arithmetic": _floor(res)}
    order.append(_mk("P1_SCC_GATE", "pass", detail))
    return {"order": order, "terminal": {"gate": "SURVIVED", "action": A_SURVIVED},
            "floor_arithmetic": _floor(res)}


def _floor(res):
    """Report the pre-registered floor-arithmetic coupling (NOT a gate here). delivered = yield x
    question_level; P3 (+0.10) is reachable only if the run-panel <= delivered - 0.10 on this split."""
    y = res.get("yield")
    q = res.get("question_level")
    if y is None or q is None:
        return None
    delivered = y * q
    return {"delivered_accuracy": round(delivered, 4),
            "p3_reachable_only_if_run_panel_below": round(delivered - T_P3_OVER_PANEL, 4),
            "note": "abstention=WRONG (Fable BLOCKER-A). If the run-panel clears this on cross-page "
                    "numeric, the realized P1 numbers must clear the floors by a MARGIN or the lane is "
                    "arithmetically dead -> do not chase P-RUN."}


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


# ─────────────────────────── self-test: exercise every terminal branch + the pin ───────────────────────────

def _base():
    # a clean SURVIVED run: real headroom, eater far below oracle, all four P1 legs clear of the +/-0.03 band.
    return {"oracle_acc": 0.90, "published_comparator": 0.55, "eater_acc": 0.60,
            "precision": 0.99, "recall": 0.95, "yield": 0.80, "question_level": 0.86}


def _selftest(check_pin=True):
    def term(over):
        r = _base(); r.update(over); return pixledger_min_verdict(r)["terminal"]

    # SURVIVED (base)
    assert term({})["gate"] == "SURVIVED", term({})
    # P0 kill: no headroom over the comparator
    assert term({"published_comparator": 0.80})["action"] == A_P0_KILL
    # P0 band: headroom exactly +0.15 -> human
    assert term({"oracle_acc": 0.55 + 0.15, "published_comparator": 0.55,
                 "eater_acc": 0.40})["gate"] == "P0_ORACLE"
    assert term({"oracle_acc": 0.70, "published_comparator": 0.55, "eater_acc": 0.40})["action"] == A_HUMAN
    # P0b kill: eater within 5 pts of oracle (gap 0.01, clear of the band around 0.05)
    assert term({"eater_acc": 0.89})["action"] == A_P0B_KILL
    # P0b band: gap exactly 0.05 -> human
    assert term({"eater_acc": 0.90 - 0.05})["action"] == A_HUMAN
    # P1 kills: each leg in turn (well below its bar, outside the band)
    assert term({"precision": 0.80})["action"] == A_P1_KILL
    assert term({"recall": 0.70})["action"] == A_P1_KILL
    assert term({"yield": 0.50})["action"] == A_P1_KILL
    assert term({"question_level": 0.60})["action"] == A_P1_KILL      # the decisive leg
    # P1 band: question_level exactly at 0.80 -> human (band edge)
    assert term({"question_level": 0.80})["action"] == A_HUMAN
    # floor arithmetic reported on a SURVIVED run
    fa = pixledger_min_verdict(_base())["floor_arithmetic"]
    assert abs(fa["delivered_accuracy"] - 0.80 * 0.86) < 1e-9
    assert abs(fa["p3_reachable_only_if_run_panel_below"] - (0.80 * 0.86 - 0.10)) < 1e-9
    # ordering: P0 precedes P0b precedes P1 (first-fail terminal) — a P0 kill never reports a P1 leg
    v = pixledger_min_verdict({**_base(), "published_comparator": 0.80, "precision": 0.10})
    assert [o["gate"] for o in v["order"]] == ["P0_ORACLE"]
    print("pixledger_min_verdict self-test: PASS (all terminal branches + floor arithmetic + ordering)")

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
    ap.add_argument("--results", help="a results JSON with the 7 input keys -> emit the verdict")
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
        print(json.dumps(pixledger_min_verdict(res), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(pixledger_min_verdict(_base()), indent=2, ensure_ascii=False))
