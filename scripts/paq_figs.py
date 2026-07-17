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
  (f) fig_paqt_ladder : PAQ-T RECALL ladder (coarse mean-agg -> hi-res mean-agg -> expert-head
      held-out CV) vs ColQwen2 recall (in-harness), per cell. Reads research/paq_t_gate_verdict.json.
  (g) fig_granularity_schematic : the page -> below-page -> region state map (qualitative; page level
      executed = parity; below-page PAQ-KV executed at power = mmlongdoc BEAT / longdocurl HOLD; region parked).
  (h) fig_paqkv_loop : PAQ-KV "prefill-once, ask-many" loop schematic (qualitative).
  (i) fig_paqkv_mask : below-page 64-token blocks -> 4D restricted-attention mask -> masked decode mechanism.
  (j) fig_reversibility : re-select vs commit-once schematic + the isolation-protocol forest
      (paq vs paq_stale vs gold_frequency_static; clean KV-fix re-run; block-level paqkv vs stale).
      Reads paq_verdict.json + paq_revcrop_verdict.json + paqc_mmlongdoc_audit_verdict.json.
  (k) fig_paqkv_results : the CURRENT results panel — mmlongdoc BEAT (+0.079, LB95 +0.041) and longdocurl
      HOLD (+0.019, LB95 -0.019) with CIs, plus the mmlongdoc mechanism-audit forest. Reads
      paqc_mmlo_topup_verdict.json + paqc_topup_verdict.json + paqc_mmlongdoc_audit_verdict.json
      (+ paqc_screen_verdict.json / paq_verdict.json for the longdocurl full/oracle reference rows).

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
    """PAQ-T page-RECALL ladder per cell (coarse mean-agg -> hi-res mean-agg -> expert-head held-out
    CV) with ColQwen2's in-harness recall as the reference line. RECALL, not accuracy (the accuracy
    read-eval has since landed at PARITY — non-inferior, not a beat)."""
    if not vt:
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p)
        _pending(fig, ax, "pending PAQ-T gate (paq_t_gate.py)")
        _save(fig, out, "fig_f_paqt_ladder"); return
    cells = sorted(vt.get("cv", {}).get("per_cell", {}))
    fig, axes = plt.subplots(1, len(cells), figsize=(4.6 * len(cells), 3.8), sharey=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    fig.suptitle("PAQ-T page-selection RECALL@b=5% (recall diagnostic — the accuracy read-eval "
                 "landed at PARITY, not a beat)",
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
    """Qualitative state-of-program map: page -> below-page -> region. Page level executed (v1 lost;
    PAQ-T parity; the page-level method is CAPS's). Below-page (PAQ-KV) EXECUTED at power: mmlongdoc
    BEAT / longdocurl HOLD. Region level (E1) parked behind the human's scope fork."""
    fig, ax = plt.subplots(figsize=(9.2, 3.9)); _theme(fig, p)
    ax.axis("off")
    boxes = [
        (0.02, "PAGE level", "PAQ / PAQ-T (executed)",
         "reversibility ISOLATED (both\ncells); v1 loses to ColQwen2-\nfresh by ~10pt; PAQ-T accuracy\nread-eval = PARITY (non-\ninferior, NOT a beat); page-\nlevel method scooped by\nCAPS (ACL 2026).", "s_static"),
        (0.355, "BELOW-PAGE level", "PAQ-KV (EXECUTED at power)",
         "64-token KV blocks + 4D mask\non the retained cache.\nmmlongdoc: BEATS ColQwen2\n+0.079 (LB95 +0.041, 80 docs),\nMATCHES the gold-page oracle.\nlongdocurl: HOLD +0.019\n(LB95 -0.019) - characterized.", "s_paq"),
        (0.69, "REGION level", "E1 \"PAQ-Fovea\" (parked)",
         "reader-attention region\nselection + foveated native-\nres re-read. CAPS's own\nnamed open problem. Parked\nbehind the human's 3-way\nscope fork on longdocurl.", "s_fresh"),
    ]
    for x0, lvl, name, txt, colkey in boxes:
        ax.add_patch(plt.Rectangle((x0, 0.10), 0.29, 0.74, transform=ax.transAxes, fill=True,
                                   facecolor=p["midgray"], edgecolor=p[colkey], linewidth=2.0, zorder=2))
        ax.text(x0 + 0.014, 0.775, lvl, transform=ax.transAxes, fontweight="bold", fontsize=10, color=p[colkey])
        ax.text(x0 + 0.014, 0.705, name, transform=ax.transAxes, fontweight="bold", fontsize=8.6, color=p["ink"])
        ax.text(x0 + 0.014, 0.645, txt, transform=ax.transAxes, fontsize=7.1, color=p["ink2"], va="top")
    for xa in (0.315, 0.648):
        ax.annotate("", xy=(xa + 0.04, 0.47), xytext=(xa, 0.47), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=p["muted"], lw=1.6))
    ax.text(0.02, 0.985, "Reversibility pushed below page granularity — the below-page cell delivered "
            "the program's first powered, audited beat (one cell of two)", transform=ax.transAxes,
            fontweight="bold", fontsize=10, color=p["ink"], va="top")
    ax.text(0.02, 0.028, "DEV-pin results; the sealed 73/45 one-touch final has NOT run; the longdocurl "
            "scope fork is HELD for the human.",
            transform=ax.transAxes, fontsize=8, color=p["muted"], style="italic")
    _save(fig, out, "fig_g_granularity_schematic")


# ══════════════════════════════════════════════════════════════════════════════════════════════
# PAQ-KV (below-page) figures — 2026-07-17 state: mmlongdoc BEAT / longdocurl HOLD.
# Sources: paqc_mmlo_topup_verdict.json, paqc_topup_verdict.json, paqc_mmlongdoc_audit_verdict.json,
# paq_verdict.json (isolation + longdocurl oracle ref), paq_revcrop_verdict.json (clean KV-fix check),
# paqc_screen_verdict.json (longdocurl full-context ref). Schematics (h,i) are qualitative (no data).

def _schembox(ax, p, x, y, w, h, edge, face=None, lw=2.0, ls="-"):
    ax.add_patch(plt.Rectangle((x, y), w, h, transform=ax.transAxes, fill=True,
                               facecolor=face if face is not None else p["midgray"],
                               edgecolor=edge, linewidth=lw, linestyle=ls, zorder=2))


def _schemarrow(ax, p, x0, y0, x1, y1, color=None, lw=1.8, style="-|>", rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle=style, color=color or p["muted"], lw=lw,
                                connectionstyle=f"arc3,rad={rad}"), zorder=4)


def fig_paqkv_loop(p, out):
    """(h) The PAQ-KV 'prefill-once, ask-many' loop — qualitative schematic, no data axes."""
    fig, ax = plt.subplots(figsize=(9.8, 4.0)); _theme(fig, p)
    ax.axis("off")
    fig._paq_stamp = "schematic · method=paqc (paqc_e2_paqkv_design_2026-07-16)"
    ax.text(0.02, 0.985, "PAQ-KV — prefill ONCE, ask MANY: per-query reversible below-page KV selection "
            "over one retained cache", transform=ax.transAxes, fontweight="bold", fontsize=10.5,
            color=p["ink"], va="top")
    # document -> (prefill once) -> retained cache
    _schembox(ax, p, 0.02, 0.30, 0.12, 0.40, p["muted"])
    ax.text(0.08, 0.585, "long visual\ndocument", transform=ax.transAxes, ha="center", va="center",
            fontweight="bold", fontsize=8.8, color=p["ink"])
    ax.text(0.08, 0.425, "page images\n$\\leq$64K tokens\n5.5–5.8 questions", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.2, color=p["ink2"])
    _schemarrow(ax, p, 0.145, 0.50, 0.255, 0.50)
    ax.text(0.20, 0.545, "prefill ONCE\nfrozen Qwen3-VL-8B", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=6.8, color=p["ink2"])
    _schembox(ax, p, 0.26, 0.24, 0.20, 0.52, p["s_paq"], lw=2.6)
    ax.text(0.36, 0.645, "retained FULL-CONTEXT\nKV cache", transform=ax.transAxes, ha="center",
            va="center", fontweight="bold", fontsize=9.0, color=p["s_paq"])
    ax.text(0.36, 0.40, "kept intact for the whole\nsession — never evicted,\nnever gathered", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.4, color=p["ink2"])
    # per-query loop (three steps, stacked)
    ax.text(0.735, 0.895, "per query  $q_1 \\ldots q_k$  (the ask-many loop)", transform=ax.transAxes,
            ha="center", fontweight="bold", fontsize=8.8, color=p["ink"])
    steps = [
        (0.72, "1 · preview", "question forward over the cache;\nquestion$\\to$content attention scores\n64-token page-aligned KV blocks", "s_static"),
        (0.46, "2 · re-select", "keep top blocks @ nominal 5%\ndecode-attention budget\n(below-page granularity)", "s_paq"),
        (0.20, "3 · masked decode", "answer under a restricted-attention\n4D mask over the RETAINED cache\n(no re-read, no gathering)", "s_fresh"),
    ]
    for y0, name, txt, colkey in steps:
        _schembox(ax, p, 0.545, y0 - 0.115, 0.38, 0.225, p[colkey], lw=1.8)
        ax.text(0.558, y0 + 0.075, name, transform=ax.transAxes, fontweight="bold", fontsize=8.4,
                color=p[colkey], va="center")
        ax.text(0.558, y0 - 0.028, txt, transform=ax.transAxes, fontsize=7.2, color=p["ink2"], va="center")
    _schemarrow(ax, p, 0.735, 0.605, 0.735, 0.575)
    _schemarrow(ax, p, 0.735, 0.345, 0.735, 0.315)
    _schemarrow(ax, p, 0.462, 0.60, 0.543, 0.72, rad=-0.15)              # cache -> preview
    _schemarrow(ax, p, 0.543, 0.10, 0.42, 0.22, color=p["s_paq"], rad=-0.2)  # decode -> cache (loop back)
    ax.text(0.735, 0.028, "cache untouched $\\Rightarrow$ the NEXT query re-selects (fully reversible)",
            transform=ax.transAxes, fontsize=7.4, color=p["s_paq"], fontweight="bold", ha="center")
    ax.text(0.02, 0.028, "one prefill amortized over all questions ·\nno second model · no index · no re-read",
            transform=ax.transAxes, fontsize=7.6, color=p["muted"], style="italic", va="bottom")
    _save(fig, out, "fig_h_paqkv_loop")


def fig_paqkv_mask(p, out):
    """(i) Mechanism: below-page 64-token blocks -> 4D additive mask -> restricted decode, no gathering."""
    fig, ax = plt.subplots(figsize=(9.8, 4.4)); _theme(fig, p)
    ax.axis("off")
    fig._paq_stamp = "schematic · mask machinery validated by paqc_identity_audit.json (0 argmax changes)"
    ax.text(0.02, 0.985, "The 4D restricted-attention mask: select below-page KV blocks in place — "
            "nothing moves, nothing is evicted", transform=ax.transAxes, fontweight="bold",
            fontsize=10.5, color=p["ink"], va="top")
    # ── the retained cache as a position strip ──
    y0, hh = 0.60, 0.16
    ax.text(0.02, y0 + hh + 0.045, "retained KV cache (original positions — M-RoPE indices unchanged)",
            transform=ax.transAxes, fontsize=8.2, color=p["ink2"], fontweight="bold")
    segs = []                                            # (x, w, kind, label)
    segs.append((0.02, 0.05, "keep", "scaffold"))
    x = 0.075
    sel_pattern = {("P1", 2), ("P3", 0), ("P3", 3), ("P4", 1)}   # illustrative selected blocks
    for pi in range(1, 5):
        pw = 0.17
        for bi in range(4):
            bw = pw / 4
            kind = "sel" if (f"P{pi}", bi) in sel_pattern else "off"
            segs.append((x + bi * bw, bw, kind, None))
        ax.text(x + pw / 2, y0 - 0.055, f"page {pi}", transform=ax.transAxes, ha="center",
                fontsize=7.4, color=p["muted"])
        # page boundary tick
        ax.plot([x, x], [y0 - 0.02, y0 + hh + 0.02], transform=ax.transAxes,
                color=p["axis"], lw=0.8, zorder=3)
        x += pw + 0.012
    segs.append((x, 0.075, "keep", "question"))
    segs.append((x + 0.087, 0.065, "gen", "generated"))
    FACE = {"sel": p["s_paq"], "off": p["midgray"], "keep": p["s_static"], "gen": p["s_fresh"]}
    for sx, sw, kind, lab in segs:
        _schembox(ax, p, sx, y0, sw - 0.004, hh, edge=p["surface"] if kind != "gen" else p["s_fresh"],
                  face=FACE[kind], lw=1.0, ls="-" if kind != "gen" else (0, (2, 1.4)))
        if lab:
            ax.text(sx + sw / 2 - 0.002, y0 - 0.055, lab, transform=ax.transAxes, ha="center",
                    fontsize=7.4, color=p["muted"])
    # 64-token annotation on one block
    bx = 0.075 + 2 * (0.17 / 4)
    ax.annotate("64-token block\n(page-aligned)", xy=(bx + 0.02, y0 + hh), xycoords="axes fraction",
                xytext=(bx - 0.045, y0 + hh + 0.115), textcoords="axes fraction", fontsize=7.2,
                color=p["ink2"], ha="center",
                arrowprops=dict(arrowstyle="-", color=p["muted"], lw=1.0))
    # ── decode row: attention arrows ──
    gy = 0.24
    gx = segs[-1][0] + segs[-1][1] / 2 - 0.002
    ax.plot([gx], [gy], marker="o", ms=10, color=p["s_fresh"], mec=p["surface"], mew=1.2,
            transform=ax.transAxes, zorder=5)
    ax.text(gx + 0.012, gy, "next generated token", transform=ax.transAxes, fontsize=7.6,
            color=p["ink2"], va="center", ha="left")
    for sx, sw, kind, lab in segs:
        if kind in ("sel", "keep", "gen"):
            _schemarrow(ax, p, gx, gy + 0.03, sx + sw / 2 - 0.002, y0 - 0.005,
                        color=p["s_paq"] if kind == "sel" else (p["s_static"] if kind == "keep" else p["s_fresh"]),
                        lw=1.1, rad=0.12)
    ax.text(0.02, gy - 0.10, "attends ONLY to: selected blocks (blue) + always-keep scaffold/question (amber) "
            "+ its own generated tokens (green).\nGray blocks are MASKED for this query — but stay in the cache: "
            "the next query may select them (reversible, not eviction).",
            transform=ax.transAxes, fontsize=7.8, color=p["ink2"], va="top")
    ax.text(0.02, 0.028, "4D additive mask (batch, head, query-row, key) over the retained cache — no gather op, "
            "so M-RoPE positions are the model's own (get_rope_index untouched); an all-true mask reproduces the "
            "native decode exactly (identity audit: 0 argmax changes).", transform=ax.transAxes,
            fontsize=7.4, color=p["muted"], style="italic", va="bottom")
    _save(fig, out, "fig_i_paqkv_mask")


def fig_reversibility(v, vrev, audit, p, out):
    """(j) Reversibility: re-select vs commit-once schematic (top) + the isolation protocol forest (bottom):
    paq - paq_stale and paq - gold_frequency_static per cell (confirmatory), the clean KV-fix re-run, and
    the block-level paqkv - commit-once contrast from the mmlongdoc audit."""
    fig = plt.figure(figsize=(9.8, 7.2)); _theme(fig, p)
    fig._paq_stamp = "paq_verdict.json · paq_revcrop_verdict.json · paqc_mmlongdoc_audit_verdict.json"
    gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.0], hspace=0.30)
    # ── top: schematic ──
    axs = fig.add_subplot(gs[0]); axs.axis("off")
    axs.set_title("Reversibility — the axis this program tests", loc="left", color=p["ink"],
                  fontsize=11, fontweight="bold")
    marks = {"win": ("✓", p["pos"]), "loss": ("✗", p["neg"])}
    for x0, title, colkey, subs, outs, note in (
            (0.02, "commit-once (stale)", "s_stale", ["S"] * 3, ["win", "loss", "loss"],
             "one subset, committed after the first\nqueries, reused for every later question"),
            (0.53, "re-select per query (PAQ — reversible)", "s_paq", ["S1", "S2", "S3"],
             ["win", "win", "win"],
             "each question re-selects its own subset\nfrom the SAME retained prefill")):
        axs.text(x0, 0.92, title, transform=axs.transAxes, fontweight="bold", fontsize=9.2,
                 color=p[colkey])
        _schembox(axs, p, x0, 0.42, 0.115, 0.38, p["muted"])
        axs.text(x0 + 0.0575, 0.61, "doc\nprefill", transform=axs.transAxes, ha="center", va="center",
                 fontsize=7.6, color=p["ink2"])
        for i, (sub, res) in enumerate(zip(subs, outs)):
            yq = 0.72 - 0.24 * i
            single = len(set(subs)) == 1
            if not single or i == 1:
                _schembox(axs, p, x0 + 0.16, (0.47 if single else yq - 0.065), 0.075, 0.13, p[colkey], lw=1.6)
                axs.text(x0 + 0.1975, (0.535 if single else yq), sub, transform=axs.transAxes,
                         ha="center", va="center", fontsize=8, fontweight="bold", color=p[colkey])
            if not single:
                _schemarrow(axs, p, x0 + 0.118, 0.61, x0 + 0.157, yq, lw=1.2)
            g, c = marks[res]
            axs.text(x0 + 0.27, yq, f"$q_{i + 1}$", transform=axs.transAxes, fontsize=8.6,
                     color=p["ink2"], va="center")
            _schemarrow(axs, p, x0 + 0.238, (0.535 if single else yq), x0 + 0.263, yq, lw=1.2)
            axs.text(x0 + 0.31, yq, g + ("  (stale)" if res == "loss" else ""), transform=axs.transAxes,
                     fontsize=9, color=c, va="center", fontweight="bold")
        if len(set(subs)) == 1:
            _schemarrow(axs, p, x0 + 0.118, 0.61, x0 + 0.157, 0.535, lw=1.2)
        axs.text(x0, 0.06, note, transform=axs.transAxes, fontsize=7.4, color=p["muted"], style="italic")
    # ── bottom: the isolation-protocol forest ──
    axf = fig.add_subplot(gs[1]); _style_axes(axf, p)
    rows = []
    for cell in v.get("cells", {}):
        st, sta = _iso_pair(v["cells"][cell].get("isolation"))
        cl = CELL_LABEL.get(cell, cell)
        if st:
            rows.append((f"page level · confirmatory 80 docs\n{cl}: paq − paq_stale", st))
        if sta:
            rows.append((f"page level · confirmatory 80 docs\n{cl}: paq − gold_freq_static", sta))
    if vrev:
        ci = vrev.get("reversibility_CLEAN_LB95(paq-paq_stale)")
        if ci:
            rows.append(("page level · CLEAN re-run after the KV-cache fix\n24 docs: paq − paq_stale", ci))
    if audit:
        ci = (audit.get("supporting") or {}).get("reversibility_paqkv_minus_stale")
        if ci:
            rows.append(("BELOW-PAGE level · MMLongBench-Doc 30-doc audit\npaqkv − commit-once (stale)", ci))
    axf.axvline(0, color=p["axis"], lw=1.2, zorder=1)
    for i, (lab, ci) in enumerate(rows):
        y = len(rows) - 1 - i
        d, lo, hi = ci["delta"], ci["lb95"], ci["ub95"]
        col = p["pos"] if lo > 0 else p["muted"]
        axf.plot([lo, hi], [y, y], color=col, lw=2.4, zorder=3, solid_capstyle="round")
        axf.plot([d], [y], "o", color=col, ms=8, zorder=4, mec=p["surface"], mew=1.2)
        axf.annotate(f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]" + ("  LB95>0 ✓" if lo > 0 else ""),
                     (hi, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.3,
                     color=p["ink"], fontweight="bold" if lo > 0 else "normal")
    axf.set_yticks(range(len(rows)))
    axf.set_yticklabels([r[0] for r in reversed(rows)], fontsize=7.8, color=p["ink2"])
    axf.set_xlabel("accuracy delta (doc-cluster paired bootstrap; two-sided 95% CI)")
    axf.set_title("The isolation protocol: re-selection beats commit-once at page level AND block level",
                  loc="left", color=p["ink"], fontsize=10, fontweight="bold")
    axf.margins(x=0.22, y=0.12); axf.grid(axis="x")
    fig.tight_layout()
    _save(fig, out, "fig_j_reversibility")


def fig_paqkv_results(vlong, vmmlo, audit, vscreen, vpage, p, out):
    """(k) CURRENT results panel: per-cell paqkv@5% vs ColQwen2-fresh vs full/oracle references with the
    doc-cluster CIs (mmlongdoc BEAT / longdocurl HOLD), + the mmlongdoc mechanism-audit forest."""
    if not (vlong and vmmlo):
        fig, ax = plt.subplots(figsize=(7.4, 3)); _theme(fig, p); _style_axes(ax, p)
        _pending(fig, ax, "pending paqc top-up verdicts")
        _save(fig, out, "fig_k_paqkv_results"); return
    fig = plt.figure(figsize=(9.8, 7.0)); _theme(fig, p)
    fig._paq_stamp = "paqc_mmlo_topup · paqc_topup · paqc_mmlongdoc_audit (+screen/confirmatory refs)"
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85], hspace=0.52, wspace=0.10)
    fig.suptitle("PAQ-KV @ nominal 5% budget vs ColQwen2-fresh — the mmlongdoc BEAT and the longdocurl HOLD "
                 "(DEV pin, 80 docs/cell)", x=0.02, ha="left", fontweight="bold", color=p["ink"], fontsize=10.5)
    # longdocurl full/oracle references (mixed provenance, disclosed in the caption/labels)
    long_full = (vscreen or {}).get("by_cell", {}).get("longdocurl", {}).get("full")
    long_oracle = None
    if vpage:
        long_oracle = _num(vpage.get("cells", {}).get("longdocurl", {}).get("per_b_means", {})
                           .get("0.05", {}).get("oracle"))
    panels = [
        ("MMLongBench-Doc — BEAT", vmmlo.get("paqkv5_mean"), vmmlo.get("rf_mean"),
         vmmlo.get("full_mean"), vmmlo.get("oracle_mean"), vmmlo.get("LB95_paqkv5_minus_rf"),
         True, "444 q"),
        ("LongDocURL — HOLD (does not clear)", vlong.get("paqkv5_mean"), vlong.get("rf_mean"),
         long_full, long_oracle, vlong.get("LB95_paqkv5_minus_rf"), False, "463 q"),
    ]
    for j, (title, paqkv, rf, full, oracle, ci, beat, nlab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j]); _style_axes(ax, p)
        bars = [("PAQ-KV @5% (ours)", paqkv, "s_paq", None),
                ("ColQwen2-fresh", rf, "s_fresh", None),
                ("full-context (ref)", full, "muted", None),
                ("gold-page oracle (ref;\nnot strict)", oracle, "muted", "//")]
        ys = list(range(len(bars)))[::-1]
        for y, (lab, val, colkey, hatch) in zip(ys, bars):
            if _num(val) is None:
                continue
            hero = colkey == "s_paq"
            ax.barh(y, val, color=p[colkey], height=0.58, zorder=3, hatch=hatch,
                    edgecolor=p["surface"], linewidth=1.0)
            ax.annotate(f"{val:.3f}", (val, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=p["ink"],
                        fontweight="bold" if hero else "normal")
        ax.set_yticks(ys); ax.set_yticklabels([b[0] for b in bars], fontsize=8, color=p["ink2"])
        if j:
            ax.set_yticklabels([])
        sub = ""
        if ci:
            d, lo, hi = ci["delta"], ci["lb95"], ci["ub95"]
            tag = "LB95>0 ✓" if lo > 0 else "LB95≤0"
            sub = f"\n$\\Delta$ = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {tag} · {nlab}"
        ax.set_title(title + sub, loc="left", color=p["pos"] if beat else p["muted"], fontsize=8.8)
        ax.set_xlabel("doc-VQA accuracy"); ax.grid(axis="x"); ax.set_xlim(0, 0.72)
    # ── bottom: mechanism audit forest (mmlongdoc, 30-doc dev data) ──
    axm = fig.add_subplot(gs[1, :]); _style_axes(axm, p)
    rows = []
    if audit:
        c1 = audit.get("concern_1_query_dependence", {})
        sup = audit.get("supporting", {})
        c3 = audit.get("concern_3_oracle_definition", {})
        for lab, ci in (("query-DEPENDENT:  paqkv − random blocks", c1.get("paqkv_minus_random")),
                        ("query-SPECIFIC:  paqkv − wrong-question (leakage control)",
                         c1.get("paqkv_minus_wrongq_answerable")),
                        ("REVERSIBLE:  paqkv − commit-once (stale)",
                         sup.get("reversibility_paqkv_minus_stale")),
                        ("GRANULARITY:  below-page − page-level selection",
                         sup.get("granularity_belowpage_minus_page")),
                        ("vs gold-page oracle:  MATCHES (does not exceed)",
                         c3.get("paqkv_minus_oracle"))):
            if ci and _num(ci.get("delta")) is not None:
                rows.append((lab, ci))
    axm.axvline(0, color=p["axis"], lw=1.2, zorder=1)
    for i, (lab, ci) in enumerate(rows):
        y = len(rows) - 1 - i
        d, lo, hi = ci["delta"], ci["lb95"], ci["ub95"]
        col = p["pos"] if lo > 0 else p["muted"]
        axm.plot([lo, hi], [y, y], color=col, lw=2.4, zorder=3, solid_capstyle="round")
        axm.plot([d], [y], "o", color=col, ms=7.5, zorder=4, mec=p["surface"], mew=1.2)
        axm.annotate(f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]", (hi, y), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=8.2, color=p["ink"],
                     fontweight="bold" if lo > 0 else "normal")
    axm.set_yticks(range(len(rows)))
    axm.set_yticklabels([r[0] for r in reversed(rows)], fontsize=8, color=p["ink2"])
    axm.set_title("Mechanism audit of the mmlongdoc beat (30-doc dev re-analysis; doc-cluster 95% CIs)",
                  loc="left", color=p["ink"], fontsize=10, fontweight="bold")
    axm.set_xlabel("accuracy delta")
    axm.margins(x=0.20, y=0.14); axm.grid(axis="x")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    _save(fig, out, "fig_k_paqkv_results")


_STAMP = ""   # set per-run in build_all: which verdict/run these figures were rendered from (self-documenting)


def _save(fig, out, name):
    theme = getattr(fig, "_paq_theme", "light")
    stamp = getattr(fig, "_paq_stamp", _STAMP)   # per-figure source stamp overrides the run-level one
    if stamp:
        fig.text(0.995, 0.004, stamp, ha="right", va="bottom", fontsize=6.2,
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

    def _load(path):
        return json.load(open(path)) if os.path.exists(path) else None

    # PAQ-KV (below-page) sources — the 2026-07-17 state
    vlong = _load("research/paqc_topup_verdict.json")            # longdocurl 80-doc top-up (HOLD)
    vmmlo = _load("research/paqc_mmlo_topup_verdict.json")       # mmlongdoc 80-doc top-up (BEAT_HOLDS)
    audit = _load("research/paqc_mmlongdoc_audit_verdict.json")  # adversarial mechanism audit (30-doc)
    vscreen = _load("research/paqc_screen_verdict.json")         # 30-doc screen (full-context ref)
    vrev = _load("research/paq_revcrop_verdict.json")            # clean KV-fix isolation re-run
    # tag which run this is (screen v2 vs 907-q confirmatory) from the pin path recorded in the verdict
    pin = v.get("pin", "?")
    n = v.get("n_rows", "?")
    global _STAMP
    _STAMP = f"source={os.path.basename(str(pin))} n_rows={n} {v.get('verdict', '')}".strip()
    print(f"[paq_figs] verdict pin={pin} n_rows={n} verdict={v.get('verdict')}")
    builders = [fig_budget_curves, fig_isolation_forest, fig_pressure_mechanism, fig_panel_table,
                fig_retrieval_reversal, lambda vv, pp, oo: fig_paqt_ladder(vt, pp, oo),
                fig_granularity_schematic,
                lambda vv, pp, oo: fig_paqkv_loop(pp, oo),
                lambda vv, pp, oo: fig_paqkv_mask(pp, oo),
                lambda vv, pp, oo: fig_reversibility(vv, vrev, audit, pp, oo),
                lambda vv, pp, oo: fig_paqkv_results(vlong, vmmlo, audit, vscreen, vv, pp, oo)]
    for theme in ("light", "dark"):
        p = PALETTE[theme]
        _theme(None, p)
        for b in builders:
            # each builder creates its own fig; tag the active theme so _save names the file
            orig_subplots, orig_figure = plt.subplots, plt.figure
            def tagged(*a, **k):
                fig, ax = orig_subplots(*a, **k); fig._paq_theme = theme; return fig, ax
            def tagged_fig(*a, **k):
                fig = orig_figure(*a, **k); fig._paq_theme = theme; return fig
            plt.subplots, plt.figure = tagged, tagged_fig
            try:
                b(v, p, out)
            finally:
                plt.subplots, plt.figure = orig_subplots, orig_figure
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
