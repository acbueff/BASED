#!/usr/bin/env python
"""C1-TTT verdict tree — the T-P01 cheap-kill LADDER (c1_ttt_frozen_meta.json).

Pre-registered, MECE, ORDERED (first failing gate is terminal). Encodes the T-P01 decision that
T1a's harness feeds: does the qTTT-at-8B arm (public recipe, NO F22 yet) survive the composed panel on
OOLONG-synth + MuSiQue, so the F22 evidence-aligned variant (T-RUN) gets built? The T-RUN realized bars
(F22 must ADD over qTTT; the EASE-target third arm) live in the meta's T_RUN_realized clause and are
gated by the FULL tree extended in T-RUN — NOT here (this is the CHEAP kill only).

Bars are FROZEN in research/c1_ttt_frozen_meta.json (chmod 444). This tree is code-bound to them and
SHA256-PINNED to the meta (ORCHESTRATION global rule d): if a RUN agent mutates a bar, the self-test's
pin check fails closed. torch-free -> runs on CPU with no model.

Ladder (kill-cheapest-first; the two FREE pre-build checks fire before any GPU spend):
  PRE1 panel_ceiling   : max(panel on OOLONG) > ~0.55 -> KILL before build (low-ceiling premise gone;
                         lane is D1/SCC again).  [0.50, 0.55] band -> HUMAN.       (Fable c1, FREE)
  PRE2 EASE_ablation   : EASE-TTT's evidence-supervision adds <= 2pp over query-only in THEIR tables
                         -> HUMAN (reconsider: F22's only differentiator is pre-dead).  (Fable c2, FREE)
  --- GPU below; each requires the replication gate first ---
  REP  replication     : |qTTT LongBench-v2 - published| <= ~2pp. FAIL -> REPLICATION_FAILED: a negative
                         reads as failed replication, NOT a boundary. HARD GATE (Fable e1).
  EAT  eater           : qTTT_oolong must BEAT the FLOP-matched thinking arm. <= 0 -> KILL the whole lane
                         (do NOT build F22).  (meta T_P01_cheap_kill)
  WQ   wrong-query     : the SHUFFLED-query arm must NOT clear the +0.05 bar. If it does -> the effect is
                         not query-driven -> KILL.  (meta controls[0])
  OOL  oolong headroom : qTTT_oolong - max(panel) >= +0.05 AND paired McNemar p < 0.05. Else KILL (no
                         headroom over the composed panel = the hard rule).
  MUS  musique no-harm : qTTT_musique - max(panel_musique) >= -0.02 (paired). Else KILL (harms the
                         retrieval-saturated regime).  (meta controls[3])
  ORC  oracle ceiling  : oracle-SPAN TTT - max(panel) >= +0.05 on OOLONG. If GOLD-span supervision cannot
                         clear it, NO learned F22 target can -> KILL the F22 build even if qTTT scraped
                         through. The diff-in-diff ceiling (Fable e2).
  SURVIVED -> unblock T-RUN (build the F22 evidence-aligned variant + the EASE-target third arm).

A +/- BAND around a numeric threshold routes to HUMAN_REVIEW (consult Fable on the leaf).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FROZEN_META = os.path.join(ROOT, "research", "c1_ttt_frozen_meta.json")

# SHA256 of research/c1_ttt_frozen_meta.json AFTER T0's freeze (git commit 15f9bd6 + chmod 444).
# Pinned per ORCHESTRATION global rule d: a bar mutation changes this hash -> the self-test fails closed.
FROZEN_META_SHA256 = "94d5d236b37d2588b7e65cd47b71a2169936dde3263e96a6c4d2a79270a73a67"

# ── FROZEN bars (mirror c1_ttt_frozen_meta.json::kill_probe_bars_FROZEN + controls) ──
BAND = 0.01                     # +/- band around a numeric bar -> HUMAN_REVIEW
PANEL_CEILING_LO = 0.50         # PRE1: max(panel) < 0.50 -> premise holds (pass); the "~0.50-0.55" range
PANEL_CEILING_HI = 0.55         #       is itself the HUMAN band; > 0.55 -> KILL before build (Fable c1)
T_EASE_ADDS = 0.02              # PRE2: EASE evidence-supervision over query-only <= 2pp -> reconsider (Fable c2)
T_REPLICATION = 0.02            # REP: |qTTT LBv2 - published| <= ~2pp (HARD GATE, Fable e1)
T_OOLONG_HEADROOM = 0.05        # OOL: qTTT - max(panel) on OOLONG (the +5pp bar)
T_MCNEMAR_P = 0.05              # OOL: paired McNemar significance (all bars paired-significant, controls[5])
T_MUSIQUE_NOHARM = -0.02        # MUS: qTTT - max(panel) on MuSiQue must be >= -0.02 (no-harm, controls[3])
T_ORACLE_HEADROOM = 0.05        # ORC: oracle-span - max(panel) on OOLONG (diff-in-diff ceiling, Fable e2)

A_PRE1_KILL = ("KILL_PANEL_CEILING -> max(panel) on OOLONG > 0.55; the low-ceiling premise is gone and the "
               "lane is D1/SCC on text again. KILL before any GPU spend (Fable c1, FREE).")
A_PRE2_HUMAN = ("HUMAN_REVIEW (EASE-ablation) -> EASE-TTT's evidence-supervision adds <= 2pp over query-only "
                "in THEIR tables; F22's only differentiator (evidence SOURCE) may be pre-dead. Consult Fable "
                "before building the F22 variant (Fable c2, FREE).")
A_REP_FAIL = ("REPLICATION_FAILED -> qTTT re-implementation missed published LongBench-v2 by > 2pp. A T-P01 "
              "negative now reads as FAILED REPLICATION, not a boundary result. Fix the recipe / LR sweep "
              "and re-run; do NOT record a kill (HARD GATE, Fable e1).")
A_EAT_KILL = ("KILL_EATER -> qTTT-at-8B fails to beat the FLOP-matched thinking arm on OOLONG. The TTT "
              "mechanism buys nothing over spending the same compute on thinking tokens. KILL the whole "
              "TTT lane; do NOT build the F22 variant (meta T_P01_cheap_kill).")
A_WQ_KILL = ("KILL_NOT_QUERY_DRIVEN -> the SHUFFLED-query arm clears the +0.05 bar, so the gain is not "
             "query-driven (it is a generic-adaptation / content-reachability effect, the F35/F36 trap). KILL.")
A_OOL_KILL = ("KILL_NO_HEADROOM -> qTTT does NOT clear max(panel)+0.05 on OOLONG (or the paired McNemar is "
              "not significant). No headroom over the composed panel = the hard rule fires. KILL.")
A_MUS_KILL = ("KILL_HARMS_RETRIEVAL -> qTTT loses > 0.02 to the panel on MuSiQue (the O13 regime where "
              "retrieval SATURATES the oracle). The no-harm clause fails. KILL.")
A_ORC_KILL = ("KILL_F22_CEILING -> GOLD-span (oracle) TTT supervision does NOT clear max(panel)+0.05 on "
              "OOLONG. If perfect evidence spans cannot beat the panel, no LEARNED F22 target can. KILL the "
              "F22 build even though qTTT scraped through (the diff-in-diff ceiling, Fable e2).")
A_SURVIVED = ("SURVIVED -> replication held; qTTT beats the thinking eater, clears +0.05 over the composed "
              "panel on OOLONG (paired-significant), is query-driven (wrong-query does not gain), does no harm "
              "on MuSiQue, and the oracle-span ceiling has headroom. Unblock T-RUN: build the F22 "
              "evidence-aligned variant + the required EASE-target third arm (diff-in-diff).")
A_HUMAN = "HUMAN_REVIEW (a datum sits within the +/-{:.2f} band of its bar; consult Fable on the leaf)."


def _mk(gate, status, detail):
    return {"gate": gate, "status": status, "passed": status == "pass", "detail": detail}


def _band(v, thr, band=BAND):
    return abs(v - thr) <= band


def c1_ttt_verdict(res: dict):
    """Inputs (all means over the SAME pre-drawn, logged item sets unless noted):
        # --- FREE pre-build checks (before any GPU) ---
        panel_ceiling_oolong : PRE1  max over ALL panel arms of OOLONG SubEM/acc (incl. FLOP-matched thinking)
        ease_evidence_minus_query : PRE2  (EASE-TTT evidence-supervised - query-only) from EASE's OWN tables
        # --- GPU (T-P01) ---
        replication_gap      : REP  |qTTT LongBench-v2 - published qTTT|  (abs, HARD GATE)
        qttt_oolong          : qTTT-at-8B OOLONG acc
        thinking_oolong      : EAT  the FLOP-matched thinking arm OOLONG acc
        max_panel_oolong     : OOL  max over the composed panel (BM25/dense/reranker/IRCoT/full/thinking) on OOLONG
        mcnemar_p_oolong     : OOL  paired McNemar p for (qttt vs max-panel arm) on OOLONG
        wrongq_oolong        : WQ   the SHUFFLED-query TTT arm OOLONG acc
        qttt_musique         : MuSiQue qTTT acc
        max_panel_musique    : MUS  max over the composed panel on MuSiQue
        oracle_span_oolong   : ORC  the GOLD-evidence-span TTT arm OOLONG acc
    Returns {"order":[...], "terminal": {"gate","action"}}.

    Keys used only by later gates may be omitted while an earlier gate is terminal; a KeyError only
    fires if a REACHED gate lacks its input (fail-loud, not silent)."""
    order = []

    # ── PRE1 — FREE panel-ceiling kill (before any GPU) ──
    pc = res["panel_ceiling_oolong"]
    if pc > PANEL_CEILING_HI:
        order.append(_mk("PRE1_PANEL_CEILING", "fail",
                         f"max(panel) OOLONG={pc:.3f} > {PANEL_CEILING_HI} (premise gone)"))
        return {"order": order, "terminal": {"gate": "PRE1_PANEL_CEILING", "action": A_PRE1_KILL}}
    if pc >= PANEL_CEILING_LO:   # the "~0.50-0.55" range itself is the HUMAN band
        order.append(_mk("PRE1_PANEL_CEILING", "human",
                         f"max(panel) OOLONG={pc:.3f} in [{PANEL_CEILING_LO},{PANEL_CEILING_HI}] band"))
        return {"order": order, "terminal": {"gate": "PRE1_PANEL_CEILING", "action": A_HUMAN.format(BAND)}}
    order.append(_mk("PRE1_PANEL_CEILING", "pass",
                     f"max(panel) OOLONG={pc:.3f} < {PANEL_CEILING_LO} (low-ceiling premise holds)"))

    # ── PRE2 — FREE EASE-ablation read (soft: HUMAN, per meta "reconsider before build") ──
    ea = res["ease_evidence_minus_query"]
    if ea <= T_EASE_ADDS:
        order.append(_mk("PRE2_EASE_ABLATION", "human",
                         f"EASE evidence-over-query={ea:+.3f} <= {T_EASE_ADDS} (F22 differentiator at risk)"))
        return {"order": order, "terminal": {"gate": "PRE2_EASE_ABLATION", "action": A_PRE2_HUMAN}}
    order.append(_mk("PRE2_EASE_ABLATION", "pass",
                     f"EASE evidence-over-query={ea:+.3f} > {T_EASE_ADDS} (source-differentiation plausible)"))

    # ── REP — replication gate (HARD; a fail makes any negative uninterpretable) ──
    rg = res["replication_gap"]
    if _band(rg, T_REPLICATION):
        order.append(_mk("REP_GATE", "human", f"|qTTT LBv2 - published|={rg:.3f} ~ {T_REPLICATION}"))
        return {"order": order, "terminal": {"gate": "REP_GATE", "action": A_HUMAN.format(BAND)}}
    if rg > T_REPLICATION:
        order.append(_mk("REP_GATE", "fail", f"|qTTT LBv2 - published|={rg:.3f} > {T_REPLICATION}"))
        return {"order": order, "terminal": {"gate": "REP_GATE", "action": A_REP_FAIL}}
    order.append(_mk("REP_GATE", "pass", f"|qTTT LBv2 - published|={rg:.3f} <= {T_REPLICATION}"))

    # ── EAT — qTTT must beat the FLOP-matched thinking eater on OOLONG ──
    qo, th = res["qttt_oolong"], res["thinking_oolong"]
    eat = qo - th
    if _band(eat, 0.0):
        order.append(_mk("EAT_EATER", "human", f"qTTT-thinking={eat:+.3f} ~ 0 (tie with the eater)"))
        return {"order": order, "terminal": {"gate": "EAT_EATER", "action": A_HUMAN.format(BAND)}}
    if eat <= 0.0:
        order.append(_mk("EAT_EATER", "fail", f"qTTT-thinking={eat:+.3f} <= 0 (eater matches/beats qTTT)"))
        return {"order": order, "terminal": {"gate": "EAT_EATER", "action": A_EAT_KILL}}
    order.append(_mk("EAT_EATER", "pass", f"qTTT-thinking={eat:+.3f} > 0"))

    # ── WQ — wrong/shuffled-query control MUST NOT clear the +0.05 bar ──
    wq, mp = res["wrongq_oolong"], res["max_panel_oolong"]
    wq_gain = wq - mp
    if _band(wq_gain, T_OOLONG_HEADROOM):
        order.append(_mk("WQ_CONTROL", "human",
                         f"wrongq-max(panel)={wq_gain:+.3f} ~ +{T_OOLONG_HEADROOM} (control near the bar)"))
        return {"order": order, "terminal": {"gate": "WQ_CONTROL", "action": A_HUMAN.format(BAND)}}
    if wq_gain >= T_OOLONG_HEADROOM:
        order.append(_mk("WQ_CONTROL", "fail",
                         f"wrongq-max(panel)={wq_gain:+.3f} >= +{T_OOLONG_HEADROOM} (shuffled query still gains)"))
        return {"order": order, "terminal": {"gate": "WQ_CONTROL", "action": A_WQ_KILL}}
    order.append(_mk("WQ_CONTROL", "pass", f"wrongq-max(panel)={wq_gain:+.3f} < +{T_OOLONG_HEADROOM}"))

    # ── OOL — the main OOLONG headroom bar (+0.05 AND paired McNemar p<0.05) ──
    head = qo - mp
    p = res["mcnemar_p_oolong"]
    if _band(head, T_OOLONG_HEADROOM):
        order.append(_mk("OOL_HEADROOM", "human",
                         f"qTTT-max(panel)={head:+.3f} ~ +{T_OOLONG_HEADROOM} (p={p:.3g})"))
        return {"order": order, "terminal": {"gate": "OOL_HEADROOM", "action": A_HUMAN.format(BAND)}}
    if head < T_OOLONG_HEADROOM or p >= T_MCNEMAR_P:
        why = (f"headroom {head:+.3f} < +{T_OOLONG_HEADROOM}" if head < T_OOLONG_HEADROOM
               else f"McNemar p={p:.3g} >= {T_MCNEMAR_P} (not paired-significant)")
        order.append(_mk("OOL_HEADROOM", "fail", why))
        return {"order": order, "terminal": {"gate": "OOL_HEADROOM", "action": A_OOL_KILL}}
    order.append(_mk("OOL_HEADROOM", "pass",
                     f"qTTT-max(panel)={head:+.3f} >= +{T_OOLONG_HEADROOM}, McNemar p={p:.3g} < {T_MCNEMAR_P}"))

    # ── MUS — MuSiQue no-harm (>= max(panel) - 0.02, paired) ──
    qm, mpm = res["qttt_musique"], res["max_panel_musique"]
    nh = qm - mpm
    if _band(nh, T_MUSIQUE_NOHARM):
        order.append(_mk("MUS_NOHARM", "human", f"qTTT-max(panel) MuSiQue={nh:+.3f} ~ {T_MUSIQUE_NOHARM}"))
        return {"order": order, "terminal": {"gate": "MUS_NOHARM", "action": A_HUMAN.format(BAND)}}
    if nh < T_MUSIQUE_NOHARM:
        order.append(_mk("MUS_NOHARM", "fail",
                         f"qTTT-max(panel) MuSiQue={nh:+.3f} < {T_MUSIQUE_NOHARM} (harms retrieval regime)"))
        return {"order": order, "terminal": {"gate": "MUS_NOHARM", "action": A_MUS_KILL}}
    order.append(_mk("MUS_NOHARM", "pass", f"qTTT-max(panel) MuSiQue={nh:+.3f} >= {T_MUSIQUE_NOHARM}"))

    # ── ORC — the oracle-span diff-in-diff ceiling (+0.05 over the panel) ──
    orc = res["oracle_span_oolong"]
    orc_head = orc - mp
    if _band(orc_head, T_ORACLE_HEADROOM):
        order.append(_mk("ORC_CEILING", "human",
                         f"oracle_span-max(panel)={orc_head:+.3f} ~ +{T_ORACLE_HEADROOM}"))
        return {"order": order, "terminal": {"gate": "ORC_CEILING", "action": A_HUMAN.format(BAND)}}
    if orc_head < T_ORACLE_HEADROOM:
        order.append(_mk("ORC_CEILING", "fail",
                         f"oracle_span-max(panel)={orc_head:+.3f} < +{T_ORACLE_HEADROOM} (no F22 target can win)"))
        return {"order": order, "terminal": {"gate": "ORC_CEILING", "action": A_ORC_KILL}}
    order.append(_mk("ORC_CEILING", "pass", f"oracle_span-max(panel)={orc_head:+.3f} >= +{T_ORACLE_HEADROOM}"))

    return {"order": order, "terminal": {"gate": "SURVIVED", "action": A_SURVIVED}}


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


# ─────────────────────────── self-test: every terminal branch + ordering + the pin ───────────────────────────

def _base():
    """A clean SURVIVED run: no panel ceiling, EASE differentiates, replication holds, qTTT beats the
    eater, wrong-query is dead, +0.05 headroom with a significant McNemar, MuSiQue no-harm, oracle ceiling."""
    return {
        "panel_ceiling_oolong": 0.42, "ease_evidence_minus_query": 0.08,
        "replication_gap": 0.005, "qttt_oolong": 0.60, "thinking_oolong": 0.44,
        "max_panel_oolong": 0.44, "mcnemar_p_oolong": 0.001, "wrongq_oolong": 0.43,
        "qttt_musique": 0.66, "max_panel_musique": 0.66,
        "oracle_span_oolong": 0.64,
    }


def _selftest(check_pin=True):
    def term(over):
        r = _base(); r.update(over); return c1_ttt_verdict(r)["terminal"]

    # SURVIVED (base)
    assert term({})["gate"] == "SURVIVED", c1_ttt_verdict(_base())
    # PRE1 kill: panel ceiling above 0.55
    assert term({"panel_ceiling_oolong": 0.60})["action"] == A_PRE1_KILL
    # PRE1 band: 0.50-0.55 -> human
    assert term({"panel_ceiling_oolong": 0.52})["gate"] == "PRE1_PANEL_CEILING"
    assert "HUMAN_REVIEW" in term({"panel_ceiling_oolong": 0.52})["action"]
    # PRE2 human: EASE adds <= 2pp
    assert term({"ease_evidence_minus_query": 0.01})["action"] == A_PRE2_HUMAN
    assert term({"ease_evidence_minus_query": 0.02})["action"] == A_PRE2_HUMAN   # boundary <=
    # REP fail: replication gap > 2pp (outside band)
    assert term({"replication_gap": 0.10})["action"] == A_REP_FAIL
    # REP band: gap ~ 0.02 -> human
    assert term({"replication_gap": 0.02})["gate"] == "REP_GATE"
    assert "HUMAN_REVIEW" in term({"replication_gap": 0.02})["action"]
    # EAT kill: qTTT does not beat the thinking eater
    assert term({"qttt_oolong": 0.43, "thinking_oolong": 0.50,
                 "max_panel_oolong": 0.50})["action"] == A_EAT_KILL
    # EAT band: tie with the eater -> human
    assert term({"qttt_oolong": 0.445, "thinking_oolong": 0.44})["gate"] == "EAT_EATER"
    # WQ kill: shuffled query still clears the +0.05 bar
    assert term({"wrongq_oolong": 0.52})["action"] == A_WQ_KILL   # 0.52-0.44 = +0.08 >= 0.05
    # OOL kill: no headroom over the panel
    assert term({"qttt_oolong": 0.46})["action"] == A_OOL_KILL    # 0.46-0.44 = +0.02 < 0.05
    # OOL kill: headroom but McNemar not significant
    assert term({"mcnemar_p_oolong": 0.20})["action"] == A_OOL_KILL
    # OOL band: headroom ~ +0.05 -> human
    assert term({"qttt_oolong": 0.49})["gate"] == "OOL_HEADROOM"   # +0.05 exactly
    # MUS kill: harms the MuSiQue retrieval regime
    assert term({"qttt_musique": 0.60, "max_panel_musique": 0.70})["action"] == A_MUS_KILL  # -0.10
    # MUS band: no-harm ~ -0.02 -> human
    assert term({"qttt_musique": 0.64, "max_panel_musique": 0.66})["gate"] == "MUS_NOHARM"  # -0.02
    # ORC kill: oracle-span cannot clear the ceiling even though qTTT scraped through
    assert term({"oracle_span_oolong": 0.46})["action"] == A_ORC_KILL   # 0.46-0.44 = +0.02 < 0.05
    # ORC band: ceiling headroom ~ +0.05 -> human
    assert term({"oracle_span_oolong": 0.49})["gate"] == "ORC_CEILING"

    # ordering: an early terminal never reports a later gate's leg (first-fail is terminal)
    v = c1_ttt_verdict({**_base(), "panel_ceiling_oolong": 0.60, "qttt_oolong": 0.10})
    assert [o["gate"] for o in v["order"]] == ["PRE1_PANEL_CEILING"]
    v = c1_ttt_verdict({**_base(), "replication_gap": 0.10, "qttt_musique": 0.0})
    assert [o["gate"] for o in v["order"]] == ["PRE1_PANEL_CEILING", "PRE2_EASE_ABLATION", "REP_GATE"]
    # a SURVIVED run walks the full ladder in order
    order_full = [o["gate"] for o in c1_ttt_verdict(_base())["order"]]
    assert order_full == ["PRE1_PANEL_CEILING", "PRE2_EASE_ABLATION", "REP_GATE", "EAT_EATER",
                          "WQ_CONTROL", "OOL_HEADROOM", "MUS_NOHARM", "ORC_CEILING"], order_full

    print("c1_ttt_verdict self-test: PASS (all terminal branches + band edges + strict ordering)")

    if check_pin:
        ok, actual = check_meta_pin()
        if actual is None:
            print("  [pin] frozen meta not found on disk (skipped).")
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
        print(json.dumps(c1_ttt_verdict(res), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(c1_ttt_verdict(_base()), indent=2, ensure_ascii=False))
