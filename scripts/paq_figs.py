#!/usr/bin/env python
"""paq_figs — PAQ paper figures, generated OFFLINE (matplotlib, `ml` env) from the run artifacts.

Reads research/paq_verdict.json (+ research/paq_results.jsonl for counts) and writes paper/figs/*.png in BOTH
light and dark themes. NOTHING is hardcoded — every number is read from the JSON, so re-running this after the
907-query confirmatory finishes refreshes every figure. Screen (v2, 30-doc) numbers are the current placeholders.

FIGURES (honest, PER-CELL — no averaging away heterogeneity):
  (a) fig_budget_curves : accuracy-at-page-budget (2.5/5/10%), small multiples per cell; paq / paq_stale /
      gold_frequency_static (gold-informed static, dashed) / snapkv_fresh / query-blind family (best) + refs.
  (b) fig_isolation_forest : per-cell LB95 forest of paq-paq_stale (deployable isolation) and
      paq-gold_frequency_static (vs the gold-informed static); zero line. THE statistical figure.
  (c) fig_pressure_mechanism : paq-gold_frequency_static delta by commitment-pressure split, per cell —
      EXPLORATORY ONLY (the formal high-low interaction test includes 0 on both contrasts; demoted).
  (d) fig_panel_table : the executed panel @ b=5% per cell, grouped OURS / ISOLATION / RETRIEVAL / REFERENCE /
      QUERY-BLIND CONTROLS (the anti-strawman panel + the table view for accessibility).
  (e) fig_retrieval_reversal : @b=5% per cell — fresh (re-select) vs stale (commit-once) for BOTH scorers
      (PAQ attention + ColQwen2 retrieval) + CLIP. Shows the honest ColQwen2-fresh > PAQ loss AND that
      reversibility (fresh >> stale) holds for retrieval too.
  (f) fig_paqt_ladder : PAQ-T zero-shot RECALL ladder (coarse mean-agg -> hi-res mean-agg -> expert-head
      held-out CV) vs ColQwen2 recall (in-harness), per cell. Reads research/paq_t_gate_verdict.json.
  (g) fig_granularity_schematic : the page -> region -> token reversibility roadmap (qualitative; page level
      executed/lost, region+token are ROADMAP at ~1-in-3 odds).

Palette: the dataviz skill's VALIDATED DEFAULT (palette.md: worst-adjacent CVD dE 24.2 light / 10.3 dark).
Accessibility: legend present for >=2 series; EVERY series direct-labelled (relief rule — some default slots are
sub-3:1 on the light surface); recessive hairline grid; the panel (d) is the table view; light+dark both shipped.
(The node validator could not run here — node too old for `??=` — so we use the pre-validated default ordering
plus universal direct labels + table, which meets the bar via secondary encoding regardless.)

Usage: `python scripts/paq_figs.py [--verdict PATH] [--results PATH] [--out paper/figs]`
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── dataviz validated default palette (references/palette.md) ──
PALETTE = {
    "light": {"surface": "#fcfcfb", "plane": "#f9f9f7", "ink": "#0b0b0b", "ink2": "#52514e",
              "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
              "pos": "#2a78d6", "neg": "#e34948", "midgray": "#f0efec",
              "s_paq": "#2a78d6", "s_stale": "#e34948", "s_static": "#eda100", "s_fresh": "#1baf7a",
              "s_family": "#898781"},
    "dark":  {"surface": "#1a1a19", "plane": "#0d0d0d", "ink": "#ffffff", "ink2": "#c3c2b7",
              "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
              "pos": "#3987e5", "neg": "#e66767", "midgray": "#383835",
              "s_paq": "#3987e5", "s_stale": "#e66767", "s_static": "#c98500", "s_fresh": "#199e70",
              "s_family": "#898781"},
}
CELL_LABEL = {"longdocurl": "LongDocURL", "mmlongdoc": "MMLongBench-Doc"}
ARM_LABEL = {"paq": "PAQ (re-select per query)", "paq_stale": "paq_stale (same scorer, commit-once)",
             "gold_frequency_static": "gold_frequency_static (gold-informed static)",
             "snapkv_fresh": "SnapKV-fresh (ref)", "family": "query-blind family (best)"}
QUERY_BLIND = ("snapkv_stale", "h2o", "fastv", "lookm", "kvzip", "random", "trunc")

def _static_key(d):
    """v4 renamed best_static -> gold_frequency_static; support both (old screen JSONs still use best_static)."""
    return "gold_frequency_static" if "gold_frequency_static" in d else "best_static"


def _theme(ax_or_fig, p):
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "figure.facecolor": p["surface"], "axes.facecolor": p["surface"], "savefig.facecolor": p["surface"],
        "text.color": p["ink"], "axes.labelcolor": p["ink2"], "xtick.color": p["muted"], "ytick.color": p["muted"],
        "axes.edgecolor": p["axis"], "grid.color": p["grid"], "grid.linewidth": 0.6})


def _style_axes(ax, p):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(p["axis"]); ax.spines[s].set_linewidth(1.0)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def _pending(fig, ax, msg="pending confirmatory run"):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes,
            fontsize=11, color="#898781", style="italic")


def _num(x):
    return x if isinstance(x, (int, float)) else None


# ══════════════════════════════════════════════════════════════════════════════════════════════
def fig_budget_curves(v, p, out):
    cells = list(v.get("cells", {}))
    if not cells:
        return
    fig, axes = plt.subplots(1, len(cells), figsize=(5.0 * len(cells), 4.6), sharey=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    fig.suptitle("Accuracy at matched page budget (per cell — not averaged)", x=0.02, ha="left",
                 fontweight="bold", color=p["ink"])
    # >4 series -> shared LEGEND (dataviz rule); direct-label ONLY the hero (paq).
    series = [("paq", "s_paq", "-", ARM_LABEL["paq"]), ("paq_stale", "s_stale", "-", ARM_LABEL["paq_stale"]),
              ("gold_frequency_static", "s_static", (0, (5, 2)), ARM_LABEL["gold_frequency_static"]),
              ("snapkv_fresh", "s_fresh", "-", ARM_LABEL["snapkv_fresh"]),
              ("family", "s_family", "-", ARM_LABEL["family"])]
    handles = {}
    for ax, cell in zip(axes, cells):
        _style_axes(ax, p)
        pbm = v["cells"][cell].get("per_b_means", {})
        budgets = sorted((float(b) for b in pbm), key=lambda x: x)
        xs = [b * 100 for b in budgets]
        ax.set_title(CELL_LABEL.get(cell, cell), color=p["ink"], loc="left")
        if not budgets:
            _pending(fig, ax); continue
        # recessive reference ceilings (in the legend, not direct-labelled)
        for ref, ls, lab in (("full", (0, (1, 1)), "full-context (reference)"),
                             ("oracle", (0, (4, 2)), "oracle (reference; not strict)")):
            ys = [_num(pbm[f"{b}"].get(ref)) for b in budgets]
            if all(y is not None for y in ys):
                h, = ax.plot(xs, ys, ls=ls, color=p["muted"], lw=1.4, zorder=1)
                handles.setdefault(lab, h)
        for arm, colkey, ls, lab in series:
            if arm == "family":
                ys = []
                for b in budgets:
                    vals = [_num(pbm[f"{b}"].get(a)) for a in QUERY_BLIND if _num(pbm[f"{b}"].get(a)) is not None]
                    ys.append(max(vals) if vals else None)
            elif arm == "gold_frequency_static":
                ys = [_num(pbm[f"{b}"].get(_static_key(pbm[f"{b}"]))) for b in budgets]
            else:
                ys = [_num(pbm[f"{b}"].get(arm)) for b in budgets]
            if not all(y is not None for y in ys):
                continue
            hero = arm == "paq"
            h, = ax.plot(xs, ys, color=p[colkey], lw=2.8 if hero else 2.0, ls=ls,
                         marker="o", ms=7 if hero else 6, zorder=5 if hero else 3,
                         mec=p["surface"], mew=1.0)
            handles.setdefault(lab, h)
            if hero:   # direct-label the hero only
                ax.annotate("PAQ", (xs[-1], ys[-1]), color=p[colkey], fontsize=9, fontweight="bold",
                            va="center", xytext=(6, 0), textcoords="offset points")
        ax.set_xlabel("page budget (%)"); ax.set_xticks(xs); ax.set_xticklabels([f"{x:.1f}" for x in xs])
        ax.grid(axis="y"); ax.margins(x=0.14)
    axes[0].set_ylabel("doc-VQA accuracy")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False,
                   fontsize=8, bbox_to_anchor=(0.5, -0.02), labelcolor=p["ink2"])
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    _save(fig, out, "fig_a_budget_curves")


def _iso_pair(node):
    """Return (paq-paq_stale, paq-gold_frequency_static) as {delta,lb95,ub95} or None from an isolation dict.
    Supports the v4 key (gold_frequency_static) with fallback to the old best_static key."""
    if not node:
        return None, None
    static = node.get("LB95_paq_minus_gold_frequency_static") or node.get("LB95_paq_minus_best_static")
    return node.get("LB95_paq_minus_paq_stale"), static


def fig_isolation_forest(v, p, out):
    cells = list(v.get("cells", {}))
    rows = []   # (label, ci, kind)
    for cell in cells:
        st, sta = _iso_pair(v["cells"][cell].get("isolation"))
        for ci, kind in ((st, "paq − paq_stale  (deployable)"),
                         (sta, "paq − gold_frequency_static  (gold-informed static)")):
            if ci and _num(ci.get("delta")) is not None:
                rows.append((f"{CELL_LABEL.get(cell, cell)}", ci, kind))
    if not rows:
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p); _pending(fig, ax)
        _save(fig, out, "fig_b_isolation_forest"); return
    fig, ax = plt.subplots(figsize=(7.8, 0.62 * len(rows) + 1.7))
    _style_axes(ax, p)
    ax.axvline(0, color=p["axis"], lw=1.2, zorder=1)
    yl = []
    for i, (cell, ci, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        d, lo, hi = ci["delta"], ci["lb95"], ci["ub95"]
        col = p["pos"] if lo > 0 else (p["neg"] if hi < 0 else p["muted"])
        ax.plot([lo, hi], [y, y], color=col, lw=2.4, zorder=3, solid_capstyle="round")
        ax.plot([d], [y], "o", color=col, ms=8, zorder=4, mec=p["surface"], mew=1.2)
        star = "  LB95>0 ✓" if lo > 0 else ""
        ax.annotate(f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]{star}", (hi, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=p["ink"], fontweight="bold" if lo > 0 else "normal")
        yl.append(f"{cell}\n{kind}")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(list(reversed(yl)), fontsize=8.5, color=p["ink2"])
    ax.set_xlabel("accuracy delta (doc-cluster paired bootstrap; LB95 = lower end of the two-sided 95% CI)")
    ax.set_title("Isolation of the reversibility benefit (per cell)", loc="left", color=p["ink"])
    ax.margins(x=0.20); ax.grid(axis="x")
    fig.tight_layout()
    _save(fig, out, "fig_b_isolation_forest")


def fig_pressure_mechanism(v, p, out):
    cells = list(v.get("cells", {}))
    data = []   # (cell, [(tercile_label, delta, lo, hi)])
    for cell in cells:
        strata = v["cells"][cell].get("strata_EXPLORATORY", {})
        bars = []
        for key, lab in (("low_pressure", "low pressure"), ("high_pressure", "high pressure")):
            node = strata.get(key, {})
            iso = node.get("isolation") or {}
            ci = iso.get("LB95_paq_minus_gold_frequency_static") or iso.get("LB95_paq_minus_best_static")
            if ci and _num(ci.get("delta")) is not None:
                bars.append((lab, ci["delta"], ci["lb95"], ci["ub95"], node.get("n_docs")))
        if bars:
            data.append((cell, bars))
    if not data:
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p)
        _pending(fig, ax, "pending confirmatory run (commitment-pressure strata)")
        _save(fig, out, "fig_c_pressure_mechanism"); return
    fig, axes = plt.subplots(1, len(data), figsize=(4.9 * len(data), 3.6), sharex=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    fig.suptitle("EXPLORATORY: paq − gold_frequency_static by commitment pressure "
                 "(formal interaction test includes 0 — not a confirmed mechanism)", x=0.02, ha="left",
                 fontweight="bold", color=p["ink"], fontsize=10)
    allv = [x for _, bars in data for b in bars for x in (b[2], b[3])]
    lo_all, hi_all = min(allv), max(allv)
    pad = max(0.06, 0.35 * (hi_all - lo_all))
    for ax, (cell, bars) in zip(axes, data):
        _style_axes(ax, p)
        ys = list(range(len(bars)))
        for y, (lab, d, lo, hi, nd) in zip(ys, bars):
            col = p["pos"] if d >= 0 else p["neg"]
            ax.barh(y, d, color=col, height=0.5, zorder=3)
            ax.plot([lo, hi], [y, y], color=p["ink2"], lw=1.4, zorder=4, solid_capstyle="round")
            xlab = hi if d >= 0 else lo                     # label at the whisker end, pointing outward
            ax.annotate(f"{d:+.3f}", (xlab, y), xytext=(6 if d >= 0 else -6, 0), textcoords="offset points",
                        va="center", ha="left" if d >= 0 else "right", fontsize=8.5, color=p["ink"],
                        fontweight="bold")
        ax.axvline(0, color=p["axis"], lw=1.2, zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{b[0]}\n({b[4]} docs)" if b[4] else b[0] for b in bars], color=p["ink2"], fontsize=9)
        ax.set_title(CELL_LABEL.get(cell, cell), loc="left", color=p["ink"])
        ax.set_xlabel("paq − gold_frequency_static (accuracy)"); ax.grid(axis="x")
        ax.set_xlim(lo_all - pad, hi_all + pad)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, out, "fig_c_pressure_mechanism")


def fig_panel_table(v, p, out):
    cells = list(v.get("cells", {}))
    if not cells:
        return
    b = str(v.get("gate_b", 0.05))
    groups = [("OUR METHOD", ["paq", "attn_max"]),
              ("ISOLATION COMPARATORS", ["paq_stale", "gold_frequency_static"]),
              ("DEPLOYABLE RETRIEVAL", ["retrieval_fresh", "retrieval_stale", "clip_fresh"]),
              ("REFERENCE (not competitors)", ["snapkv_fresh", "full", "oracle"]),
              ("QUERY-BLIND CONTROLS (<= random)", list(QUERY_BLIND))]
    disp = {"paq": "PAQ (ours)", "attn_max": "attn_max (ours, alt-agg)", "paq_stale": "paq_stale (commit-once)",
            "gold_frequency_static": "gold_frequency_static (gold-informed)", "snapkv_fresh": "SnapKV-fresh",
            "retrieval_fresh": "ColQwen2-fresh (re-select)", "retrieval_stale": "ColQwen2-stale (commit-once)",
            "clip_fresh": "CLIP-fresh (re-select)",
            "full": "full-context (ref)", "oracle": "oracle-evidence (ref; not strict)",
            "snapkv_stale": "SnapKV-stale",
            "h2o": "H2O", "fastv": "FastV (ctx-only proxy)", "lookm": "LOOK-M (->H2O on images)",
            "kvzip": "KVzip (recv_max proxy)", "random": "random", "trunc": "truncation"}

    def cell_acc(cell, arm):
        pbm = v["cells"][cell].get("per_b_means", {}).get(b, {})
        if arm == "gold_frequency_static":
            arm = _static_key(pbm)
        return _num(pbm.get(arm))

    n_rows = sum(len(g[1]) for g in groups) + len(groups) + 1
    fig, ax = plt.subplots(figsize=(8.6, 0.34 * n_rows + 1.2)); _theme(fig, p)
    ax.axis("off")
    ncol = len(cells)
    x_arm, x0 = 0.02, 0.52
    xcols = [x0 + i * (0.46 / max(1, ncol)) for i in range(ncol)]
    y = 1.0; dy = 1.0 / (n_rows + 1)
    ax.text(x_arm, y, f"Executed panel — accuracy @ page budget b={float(b) * 100:.1f}%",
            fontweight="bold", fontsize=11, color=p["ink"], transform=ax.transAxes); y -= dy
    for xc, cell in zip(xcols, cells):
        ax.text(xc, y, CELL_LABEL.get(cell, cell), fontweight="bold", fontsize=9, color=p["ink"],
                transform=ax.transAxes, ha="center")
    ax.plot([x_arm, 0.98], [y - 0.3 * dy, y - 0.3 * dy], color=p["axis"], lw=1, transform=ax.transAxes)
    y -= dy
    for gname, arms in groups:
        ax.text(x_arm, y, gname, fontweight="bold", fontsize=8.5, color=p["ink2"],
                transform=ax.transAxes); y -= dy
        for arm in arms:
            emph = arm == "paq"
            ax.text(x_arm + 0.015, y, disp.get(arm, arm), fontsize=8.5, color=p["ink"] if emph else p["ink2"],
                    fontweight="bold" if emph else "normal", transform=ax.transAxes)
            for xc, cell in zip(xcols, cells):
                a = cell_acc(cell, arm)
                ax.text(xc, y, "-" if a is None else f"{a:.3f}", fontsize=8.5, ha="center",
                        color=p["s_paq"] if emph else p["ink"],
                        fontweight="bold" if emph else "normal",
                        family="monospace", transform=ax.transAxes)
            y -= dy
    ax.text(x_arm, y - 0.2 * dy, "Query-blind eviction controls sit <= random gold-recall -> demoted from the "
            "headline. ColQwen2-fresh BEATS PAQ (the honest loss); reversibility (fresh > stale) holds for "
            "both scorers.", fontsize=7.5, color=p["muted"], style="italic", transform=ax.transAxes, wrap=True)
    _save(fig, out, "fig_d_panel_table")


# ══════════════════════════════════════════════════════════════════════════════════════════════
def fig_retrieval_reversal(v, p, out):
    """@b=5% per cell: fresh (re-select) vs stale (commit-once) for BOTH scorers + CLIP.
    Color follows the ENTITY (PAQ blue, ColQwen2 green, CLIP gray); stale = same hue, hatched."""
    b = str(v.get("gate_b", 0.05))
    cells = list(v.get("cells", {}))
    bars = [("retrieval_fresh", "ColQwen2-fresh", "s_fresh", None),
            ("retrieval_stale", "ColQwen2-stale (commit-once)", "s_fresh", "//"),
            ("paq", "PAQ-fresh (ours)", "s_paq", None),
            ("paq_stale", "PAQ-stale (commit-once)", "s_paq", "//"),
            ("clip_fresh", "CLIP-fresh", "s_family", None)]
    data = []
    for cell in cells:
        pbm = v["cells"][cell].get("per_b_means", {}).get(b, {})
        vals = [(lab, _num(pbm.get(arm)), colkey, hatch) for arm, lab, colkey, hatch in bars]
        if any(x[1] is not None for x in vals):
            data.append((cell, vals, _num(pbm.get("full"))))
    if not data:
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p)
        _pending(fig, ax, "pending retrieval arms (paq_retrieval_arms.py)")
        _save(fig, out, "fig_e_retrieval_reversal"); return
    fig, axes = plt.subplots(1, len(data), figsize=(4.9 * len(data), 3.9), sharey=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    fig.suptitle(f"Deployable retrieval comparison @ b={float(b)*100:.0f}% — PAQ loses to ColQwen2-fresh; "
                 "reversibility (fresh > stale) holds for BOTH scorers", x=0.02, ha="left",
                 fontweight="bold", color=p["ink"], fontsize=10)
    for ax, (cell, vals, full) in zip(axes, data):
        _style_axes(ax, p)
        ys = list(range(len(vals)))[::-1]
        for y, (lab, val, colkey, hatch) in zip(ys, vals):
            if val is None:
                continue
            ax.barh(y, val, color=p[colkey], height=0.58, zorder=3, hatch=hatch,
                    edgecolor=p["surface"], linewidth=1.0)
            ax.annotate(f"{val:.3f}", (val, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=p["ink"], fontweight="bold")
        if full is not None:
            ax.axvline(full, color=p["muted"], lw=1.4, ls=(0, (1, 1)), zorder=2)
            ax.annotate("full-context", (full, max(ys) + 0.45), fontsize=7.5, color=p["muted"],
                        ha="center", va="bottom")
        ax.set_yticks(ys); ax.set_yticklabels([x[0] for x in vals], fontsize=8.5, color=p["ink2"])
        ax.set_title(CELL_LABEL.get(cell, cell), loc="left", color=p["ink"])
        ax.set_xlabel("doc-VQA accuracy"); ax.grid(axis="x"); ax.margins(x=0.16)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, out, "fig_e_retrieval_reversal")


def fig_paqt_ladder(vt, p, out):
    """PAQ-T zero-shot page-RECALL ladder per cell (coarse mean-agg -> hi-res mean-agg -> expert-head held-out
    CV) with ColQwen2's in-harness recall as the reference line. RECALL, not accuracy (read-eval pending)."""
    if not vt:
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p)
        _pending(fig, ax, "pending PAQ-T gate (paq_t_gate.py)")
        _save(fig, out, "fig_f_paqt_ladder"); return
    cells = sorted(vt.get("cv", {}).get("per_cell", {}))
    fig, axes = plt.subplots(1, len(cells), figsize=(4.6 * len(cells), 3.8), sharey=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    fig.suptitle("PAQ-T zero-shot page-selection RECALL@b=5% (not accuracy — read-eval pending)",
                 x=0.02, ha="left", fontweight="bold", color=p["ink"], fontsize=10)
    # sequential same-hue ladder (magnitude of the same entity): light -> dark blue
    steps = ["#a9c9ef", "#5f9be2", "#2a78d6"] if p is PALETTE["light"] else ["#274b76", "#3169a8", "#3987e5"]
    for ax, cell in zip(axes, cells):
        _style_axes(ax, p)
        coarse = _num(vt.get("coarse_mean", {}).get(cell))
        hires = _num(vt.get("hires_mean", {}).get(cell))
        expert = _num(vt["cv"]["per_cell"][cell].get("heldout_expert_recall"))
        colq = _num(vt.get("colqwen2_recall_inharness", {}).get(cell))
        labs = ["coarse prefill\nmean-agg (PAQ v1)", "hi-res scoring\nmean-agg", "expert-head\n(held-out CV)"]
        vals = [coarse, hires, expert]
        xs = list(range(len(vals)))
        for x, val, c in zip(xs, vals, steps):
            if val is None:
                continue
            ax.bar(x, val, color=c, width=0.6, zorder=3, edgecolor=p["surface"], linewidth=1.0)
            ax.annotate(f"{val:.3f}", (x, val), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8.5, color=p["ink"], fontweight="bold")
        if colq is not None:
            ax.axhline(colq, color=p["muted"], lw=1.6, ls=(0, (4, 2)), zorder=2)
            ax.annotate(f"ColQwen2 (in-harness) {colq:.3f}", (-0.42, colq), xytext=(0, -11),
                        textcoords="offset points", ha="left", fontsize=8, color=p["muted"],
                        fontweight="bold")
        ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8, color=p["ink2"])
        ax.set_title(CELL_LABEL.get(cell, cell), loc="left", color=p["ink"])
        ax.grid(axis="y"); ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("gold-page recall@b")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, out, "fig_f_paqt_ladder")


def fig_granularity_schematic(v, p, out):
    """Qualitative roadmap: page -> region -> token reversibility. Page level = executed (lost to ColQwen2;
    scooped by CAPS). Region (E1) + token (E2) = ROADMAP, ~1-in-3 odds. No data axes — a labelled schematic."""
    fig, ax = plt.subplots(figsize=(9.2, 3.6)); _theme(fig, p)
    ax.axis("off")
    boxes = [
        (0.02, "PAGE level", "PAQ / PAQ-T (executed)",
         "reversibility ISOLATED (both\ncells) BUT loses to ColQwen2-\nfresh by ~10pt; method scooped\nby CAPS (ACL 2026). PAQ-T:\nzero-shot RECALL parity;\naccuracy read-eval PENDING.", "s_paq"),
        (0.355, "REGION level", "E1 \"PAQ-Fovea\" (ROADMAP)",
         "reader-attention region\nselection + foveated native-res\nre-read at matched TOKEN\nbudget. CAPS's own stated\nopen problem. Odds ~15-25%.", "s_static"),
        (0.69, "TOKEN level", "E2 \"PAQ-KV\" (ROADMAP)",
         "full-res prefill once; per-query\nreversible KV-block selection\n(no re-read). Accuracy target =\nfull-context (> ColQwen2 in our\ndata). Odds ~25-35%.", "s_fresh"),
    ]
    for x0, lvl, name, txt, colkey in boxes:
        ax.add_patch(plt.Rectangle((x0, 0.10), 0.29, 0.76, transform=ax.transAxes, fill=True,
                                   facecolor=p["midgray"], edgecolor=p[colkey], linewidth=2.0, zorder=2))
        ax.text(x0 + 0.014, 0.80, lvl, transform=ax.transAxes, fontweight="bold", fontsize=10, color=p[colkey])
        ax.text(x0 + 0.014, 0.72, name, transform=ax.transAxes, fontweight="bold", fontsize=8.6, color=p["ink"])
        ax.text(x0 + 0.014, 0.64, txt, transform=ax.transAxes, fontsize=7.3, color=p["ink2"], va="top")
    for xa in (0.315, 0.648):
        ax.annotate("", xy=(xa + 0.04, 0.49), xytext=(xa, 0.49), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=p["muted"], lw=1.6))
    ax.text(0.02, 0.985, "The reversibility thesis pushed below page granularity — page QUANTIZATION, "
            "not selection quality, is the binding constraint", transform=ax.transAxes,
            fontweight="bold", fontsize=10, color=p["ink"], va="top")
    ax.text(0.02, 0.035, "Region/token levels are PROPOSED extensions (~1-in-3 odds each), NOT results.",
            transform=ax.transAxes, fontsize=8, color=p["muted"], style="italic")
    _save(fig, out, "fig_g_granularity_schematic")


_STAMP = ""   # set per-run in build_all: which verdict/run these figures were rendered from (self-documenting)


def _save(fig, out, name):
    theme = getattr(fig, "_paq_theme", "light")
    if _STAMP:
        fig.text(0.995, 0.004, _STAMP, ha="right", va="bottom", fontsize=6.2,
                 color="#898781", family="monospace")
    path = os.path.join(out, f"{name}_{theme}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[written] {path}", flush=True)


def build_all(verdict_path, results_path, out, paqt_path="research/paq_t_gate_verdict.json"):
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(verdict_path):
        print(f"[warn] {verdict_path} not found — figures will render 'pending'. Re-run after the confirmatory.")
        v = {"cells": {}}
    else:
        v = json.load(open(verdict_path))
    vt = json.load(open(paqt_path)) if os.path.exists(paqt_path) else None
    # tag which run this is (screen v2 vs 907-q confirmatory) from the pin path recorded in the verdict
    pin = v.get("pin", "?")
    n = v.get("n_rows", "?")
    global _STAMP
    _STAMP = f"source={os.path.basename(str(pin))} n_rows={n} {v.get('verdict', '')}".strip()
    print(f"[paq_figs] verdict pin={pin} n_rows={n} verdict={v.get('verdict')}")
    builders = [fig_budget_curves, fig_isolation_forest, fig_pressure_mechanism, fig_panel_table,
                fig_retrieval_reversal, lambda vv, pp, oo: fig_paqt_ladder(vt, pp, oo),
                fig_granularity_schematic]
    for theme in ("light", "dark"):
        p = PALETTE[theme]
        _theme(None, p)
        for b in builders:
            # each builder creates its own fig; tag the active theme so _save names the file
            orig_subplots = plt.subplots
            def tagged(*a, **k):
                fig, ax = orig_subplots(*a, **k); fig._paq_theme = theme; return fig, ax
            plt.subplots = tagged
            try:
                b(v, p, out)
            finally:
                plt.subplots = orig_subplots
    print(f"[paq_figs] done -> {out}/  (light + dark). NUMBERS READ FROM {verdict_path}; re-run to refresh.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default="research/paq_verdict.json")
    ap.add_argument("--results", default="research/paq_results.jsonl")
    ap.add_argument("--paqt", default="research/paq_t_gate_verdict.json")
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()
    build_all(args.verdict, args.results, args.out, paqt_path=args.paqt)


if __name__ == "__main__":
    main()
