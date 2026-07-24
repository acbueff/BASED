#!/usr/bin/env python
"""DETERMINISTIC reporter for the InternVL PAQ-KV tuning experiment (paq_internvl_tune.py).

Runs UNATTENDED (no LLM, no GPU) after the experiment's DONE marker appears. Reads ONLY the experiment's OUTPUT
artifacts (frontier rows, tune C* lock, verdict.json) and emits human-readable documentation:
  - research/paq_internvl_tune_SUMMARY.md   (frontier table + C* + paired contrasts + Outcome A/B/C per the FROZEN
                                             pre-reg decision rules + honest framing ceiling)
  - research/paq_internvl_tune_snippet.tex  (ready-to-paste LaTeX subsection for the cross-reader companion; NOT
                                             auto-folded into the manuscript — that stays a human/GO decision)
Reads the frozen metric via paq.cluster_lb95. Never reads the sealed pin. Idempotent; safe to re-run.
"""
from __future__ import annotations
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paq as P

RESEARCH = "research"
FRONTIER = f"{RESEARCH}/paq_internvl_tune_frontier_rows.jsonl"
VERDICT = f"{RESEARCH}/paq_internvl_tune_verdict.json"
CSTAR_LOCK = f"{RESEARCH}/paq_internvl_tune_cstar_lock.json"
PREREG = "research/design_notes/paq_internvl_tune_prereg_2026-07-24.md"
SUMMARY = f"{RESEARCH}/paq_internvl_tune_SUMMARY.md"
SNIPPET = f"{RESEARCH}/paq_internvl_tune_snippet.tex"
CELL = "mmlongdoc"
R_GRID = [0.05, 0.10, 0.20, 0.30]


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def _fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _frontier_table(rows):
    """For each R: doc-cluster mean(method), mean(comparator), full; and doc-cluster LB95(method-comparator),
    (method-full). Joins method/comparator/full at the same (doc,qi)."""
    # index scores by (arm, r, doc, qi)
    def key(x):
        return (str(x.get("arm")), str(x.get("r")), x.get("doc"), int(x.get("qi", -1)))
    by = {}
    for x in rows:
        if x.get("score") is None:
            continue
        by[key(x)] = x
    full_by = {(x.get("doc"), int(x.get("qi", -1))): x["score"]
               for x in rows if str(x.get("arm")) == "full" and x.get("score") is not None}
    table = []
    for R in R_GRID:
        rs = str(R)
        paired = []
        m_scores, c_scores = [], []
        for x in rows:
            if str(x.get("arm")) != "method" or str(x.get("r")) != rs or x.get("score") is None:
                continue
            d, qi = x.get("doc"), int(x.get("qi", -1))
            comp = by.get(("comparator", rs, d, qi))
            full = full_by.get((d, qi))
            if comp is None:
                continue
            row = {"cell": CELL, "doc_name": d, "m": x["score"], "c": comp["score"]}
            if full is not None:
                row["f"] = full
            paired.append(row)
            m_scores.append(x["score"]); c_scores.append(comp["score"])
        if not paired:
            table.append({"R": R, "n": 0})
            continue
        mc = P.cluster_lb95(paired, "m", "c")
        rows_f = [r for r in paired if "f" in r]
        mf = P.cluster_lb95(rows_f, "m", "f") if rows_f else None
        table.append({
            "R": R, "n": len(paired),
            "mean_method": round(sum(m_scores) / len(m_scores), 4),
            "mean_comparator": round(sum(c_scores) / len(c_scores), 4),
            "mean_full": round(sum(r["f"] for r in rows_f) / len(rows_f), 4) if rows_f else None,
            "lb95_m_minus_c": round(mc["lb95"], 4), "delta_m_minus_c": round(mc["delta"], 4),
            "lb95_m_minus_f": round(mf["lb95"], 4) if mf else None,
            "delta_m_minus_f": round(mf["delta"], 4) if mf else None,
        })
    return table


def main():
    front = _load_jsonl(FRONTIER)
    verdict = json.load(open(VERDICT)) if os.path.exists(VERDICT) else None
    lock = json.load(open(CSTAR_LOCK)) if os.path.exists(CSTAR_LOCK) else None
    table = _frontier_table(front) if front else []

    lines = []
    lines.append("# InternVL3.5-8B PAQ-KV tuning — auto-generated SUMMARY")
    lines.append(f"\n_Generated {time.strftime('%Y-%m-%dT%H:%M:%S')} by paq_internvl_tune_report.py (deterministic; "
                 f"no LLM). Pre-registration: `{PREREG}` (frozen). DEV-only; sealed set untouched._\n")
    lines.append("**Integrity:** all numbers are DEV estimates on the pre-registered TUNE/HELDOUT split of the DEV "
                 "pin; NOT a sealed/mandate claim (a sealed confirmation is the human's untouched one-touch). "
                 "C* is the winner of the staged procedure, not the grid's global best; a null does not prove all "
                 "configs fail.\n")

    # Q1 frontier
    lines.append("## Q1 — Budget-accuracy frontier (all 80 DEV docs, default scorer v0/mean/off; descriptive)")
    if table:
        lines.append("\n| R | n(q) | method | comparator | full | Δ(method−comp) / LB95 | Δ(method−full) / LB95 |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in table:
            if t.get("n", 0) == 0:
                lines.append(f"| {t['R']} | 0 | (pending) | | | | |"); continue
            lines.append(f"| {t['R']} | {t['n']} | {_fmt(t['mean_method'])} | {_fmt(t['mean_comparator'])} | "
                         f"{_fmt(t['mean_full'])} | {_fmt(t['delta_m_minus_c'])} / {_fmt(t['lb95_m_minus_c'])} | "
                         f"{_fmt(t['delta_m_minus_f'])} / {_fmt(t['lb95_m_minus_f'])} |")
        lines.append("\n_Reading: as budget R grows, method (reader-own PAQ-KV) accuracy vs its matched ColQwen2-page "
                     "comparator and vs full context. A characterization (whole curve), not a selected point._")
    else:
        lines.append("\n_(frontier rows not yet available)_")

    # Q2/Q3 from verdict
    lines.append("\n## Q2/Q3 — tuned config C* on the HELDOUT split")
    if verdict:
        cstar = verdict.get("cstar"); rstar = verdict.get("r_star")
        pl = verdict.get("paired_lb95", {})
        def stat(k):
            s = pl.get(k) or {}
            return f"Δ {_fmt(s.get('delta'))}, LB95 {_fmt(s.get('lb95'))}, UB95 {_fmt(s.get('ub95'))}"
        lines.append(f"\n- **Selected config C\\*** = `{cstar}` at **R\\* = {rstar}**.")
        lines.append(f"- **Q2 (does the read-out/agg/boundary help BEYOND budget?)** paired `C*−default(same R*)`: "
                     f"{stat('cstar_minus_default')}  → **{'YES, real gain beyond budget' if _pos(pl,'cstar_minus_default') else 'NO gain beyond budget from these knobs'}**.")
        lines.append(f"- **Q3 (gap to comparator, noninferiority δ={verdict.get('q3_noninferiority_margin_delta')})** "
                     f"`C*−comparator`: {stat('cstar_minus_comparator')}  → **{verdict.get('q3_call')}**.")
        lines.append(f"- `C*−full`: {stat('cstar_minus_full')}.")
        rec = verdict.get("recovery_at_full_eq_1", {})
        lines.append(f"- recovery@full==1: {_fmt(rec.get('rate'))} ({rec.get('num')}/{rec.get('den')}).")
        bm = verdict.get("realized_budget_match", {})
        lines.append(f"- realized-budget match (method/comparator attended-vis ratio): "
                     f"{_fmt(bm.get('method_over_comparator_ratio'), 3)} (method {_fmt(bm.get('method_mean_vis_sel'),0)} vs "
                     f"comparator {_fmt(bm.get('comparator_mean_vis_sel'),0)} tokens).")
        cf = verdict.get("conservative_frac", {})
        lines.append(f"- conservative-scored fraction (OOM/failed, scored method=0): {cf}.")
        lines.append(f"\n**Power caveat (pre-registered):** HELDOUT n≈40 docs → doc-cluster CI half-width ~0.06; a "
                     f"config that merely MATCHES the comparator (Δ≈0) will not register as superiority (LB95>0). "
                     f"Interpret Q3 via the noninferiority margin, and weight the powered PAIRED Q2 contrast + the Q1 "
                     f"frontier over the absolute superiority test.")
    else:
        lines.append("\n_(verdict.json not yet available — heldout stage not complete)_")

    lines.append("\n## Honest framing ceiling (from the frozen pre-reg §5)")
    lines.append("Conclusions apply ONLY to this grid, budget range, staged procedure, and DEV holdout. NOT a sealed "
                 "claim; NOT 'intrinsic to InternVL'; NOT 'gap closable in general'; NOT 'best config'. Cross-reader "
                 "comparison to Qwen3-VL stays capacity-confounded and secondary.")
    _write(SUMMARY, "\n".join(lines) + "\n")

    # tex snippet (standalone; for human/GO folding — NOT auto-applied to the manuscript)
    _write(SNIPPET, _tex_snippet(table, verdict))
    print(f"[report] wrote {SUMMARY} and {SNIPPET}")


def _pos(pl, k):
    s = pl.get(k) or {}
    lb = s.get("lb95")
    return lb is not None and lb > 0


def _tex_snippet(table, verdict):
    rows = ""
    for t in (table or []):
        if t.get("n", 0) == 0:
            continue
        rows += (f"{t['R']} & {t['n']} & {_fmt(t['mean_method'])} & {_fmt(t['mean_comparator'])} & "
                 f"{_fmt(t['mean_full'])} & {_fmt(t['lb95_m_minus_c'])} \\\\\n")
    q2 = q3 = cstar = rstar = "pending"
    if verdict:
        cstar = verdict.get("cstar"); rstar = verdict.get("r_star")
        pl = verdict.get("paired_lb95", {})
        q2 = "YES" if _pos(pl, "cstar_minus_default") else "no"
        q3 = verdict.get("q3_call")
    return (
        "% AUTO-GENERATED snippet (paq_internvl_tune_report.py) — DEV-tuning note, NOT for the manuscript without a GO.\n"
        "\\subsection*{DEV-only tuning of InternVL3.5-8B PAQ-KV (held-out estimate)}\n"
        "On a frozen TUNE/HELDOUT split of the DEV pin (sealed set untouched), we swept the selection budget and the\n"
        "attention read-out/aggregation/boundary policy. Table below: the budget--accuracy frontier (all 80 DEV docs).\n"
        "\\begin{center}\\small\\begin{tabular}{@{}lccccc@{}}\\toprule\n"
        "$R$ & $n$ & method & comparator & full & $\\mathrm{LB}_{95}$(m$-$c) \\\\\\midrule\n"
        f"{rows}"
        "\\bottomrule\\end{tabular}\\end{center}\n"
        f"Tuned config $C^*={cstar}$ at $R^*={rstar}$: does read-out/agg/boundary help beyond budget (paired\n"
        f"$C^*-$default)? \\textbf{{{q2}}}. Noninferiority to comparator: \\textbf{{{q3}}}. This is a DEV held-out\n"
        "estimate at $n{\\approx}40$ (CI half-width ${\\sim}0.06$), not a sealed claim.\n"
    )


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
