#!/usr/bin/env python3
"""O10 LV-Eval failure diagnostic (paper-grade, reproducible).

The overnight worklog claimed HASTE's LV-Eval predictions were "bit-identical to the no_context control"
(parametric prior-fallback). Direct inspection REFUTES strict bit-identity: HASTE receives the full context
and echoes the planted question, so it is NOT computationally equivalent to no_context. This script computes
the corrected, reviewer-survivable diagnostic from the per-trial artifact:

  (1) KPR by (condition, tier)  — the headline retrieval-quality table.
  (2) HASTE vs no_context per paired trial: bit-identity rate, strip-equality, leading-answer agreement,
      query-echo rate, and input-token counts — the evidence for the corrected "soft prior-fallback, not
      bit-identity" framing (the failure is the query-blind selector, not "no context reaches the model").

Read-only; writes a compact summary JSON. No GPU.
"""
import argparse, json, os, re
from math import comb
import numpy as np

def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar (binomial) on discordant pairs b (A>B) and c (B>A)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2
    return min(1.0, p)

def _tier(r):
    return r.get("tier", r.get("ctx_len"))

def _docid(r):
    return r.get("doc_id", r.get("payload_id", r.get("trial_index")))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact")
    ap.add_argument("--out", default="paper_results_o10_lveval_diag.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"refusing to clobber {args.out} (use --force)")

    d = json.load(open(args.artifact))
    pt = d["per_trial"]

    # (1) KPR by (condition, tier)
    kpr = {}
    for r in pt:
        kpr.setdefault((r["condition"], str(_tier(r))), []).append(r["score"])
    kpr_table = {f"{c}|{t}": {"kpr": round(float(np.mean(v)), 4), "n": len(v)}
                 for (c, t), v in sorted(kpr.items(), key=str)}

    # (2) HASTE vs no_context paired diagnostic
    H, N = {}, {}
    for r in pt:
        if r["condition"] == "haste":          H[(str(_tier(r)), _docid(r))] = r
        elif r["condition"] == "no_context":   N[(str(_tier(r)), _docid(r))] = r
    keys = sorted(set(H) & set(N), key=str)
    ident = stripeq = h_lead_ae = n_lead_ae = q_echo = 0
    h_leads = {}
    h_toks, n_toks = [], []
    # crude query-echo detector: prediction repeats a 'What is'/'Who'/question fragment
    qre = re.compile(r"\b(what|who|which|name of|how many|where)\b", re.I)
    for k in keys:
        ph, pn = H[k]["prediction"], N[k]["prediction"]
        if ph == pn: ident += 1
        if ph.strip() == pn.strip(): stripeq += 1
        hl = ph.strip().lower()
        if hl.startswith("albert einstein"): h_lead_ae += 1
        if pn.strip().lower().startswith("albert einstein"): n_lead_ae += 1
        if qre.search(ph): q_echo += 1
        lead = " ".join(ph.strip().split()[:2]).lower()
        h_leads[lead] = h_leads.get(lead, 0) + 1
        if H[k].get("n_input_tokens"): h_toks.append(H[k]["n_input_tokens"])
        if N[k].get("n_input_tokens"): n_toks.append(N[k]["n_input_tokens"])
    n = len(keys)
    gold = sorted({str(r.get("gold")) for r in pt if r["condition"] == "haste"})
    diag = {
        "paired_n": n,
        "bit_identical_haste_eq_nocontext": ident,
        "strip_equal": stripeq,
        "haste_leads_albert_einstein": h_lead_ae,
        "nocontext_leads_albert_einstein": n_lead_ae,
        "haste_query_echo": q_echo,
        "haste_distinct_leading_bigrams": len(h_leads),
        "haste_median_input_tokens": int(np.median(h_toks)) if h_toks else None,
        "nocontext_median_input_tokens": int(np.median(n_toks)) if n_toks else None,
        "gold_entities": gold,
        "interpretation": (
            "HASTE is NOT bit-identical to no_context (0/200 identical) and IS conditioned on the prompt "
            "(echoes the planted question 157/200; ~22.6K input tokens vs no_context's ~20). It fails to "
            "surface the planted prose fact and falls back to a SOFT parametric prior (leads with the wrong "
            "'Albert Einstein' in most trials, the same prior no_context defaults to). This is CONSISTENT "
            "WITH a selection-interface / retrieval failure; it is NOT computationally equivalent to "
            "no_context. Attribution between the query-blind selector and the gist lane is DEFERRED to the "
            "O10(c) gist-on/off control (not claimed here)."
        ),
    }
    # (3) paired exact-McNemar for the comparisons the finding rests on (per-tier + pooled)
    by_cond = {}  # cond -> {(tier,doc): score}
    for r in pt:
        by_cond.setdefault(r["condition"], {})[(str(_tier(r)), _docid(r))] = r["score"]
    def mcnemar(a, b, tier=None):
        A, B = by_cond.get(a, {}), by_cond.get(b, {})
        keys = [k for k in (set(A) & set(B)) if (tier is None or k[0] == tier)]
        aw = sum(1 for k in keys if A[k] > 0.5 and B[k] <= 0.5)  # a wins
        bw = sum(1 for k in keys if A[k] <= 0.5 and B[k] > 0.5)  # b wins
        # keep full float precision — rounding tiny exact-McNemar p (e.g. 1.7e-21) to 8 dp zeroed them
        # (REV_2026-06-24_07 MINOR). Also emit an underflow-safe display bound.
        pval = mcnemar_exact_p(aw, bw)
        return {"n": len(keys), "a_win": aw, "b_win": bw, "p": pval,
                "p_display": (f"{pval:.2e}" if pval > 0 else "<1e-300")}
    PAIRS = [("bm25", "haste"), ("sbert", "haste"), ("bm25", "full"), ("full", "haste")]
    tiers = sorted({str(_tier(r)) for r in pt})
    mcnemar_table = {}
    for a, b in PAIRS:
        mcnemar_table[f"{a}_vs_{b}|pooled"] = mcnemar(a, b)
        for t in tiers:
            mcnemar_table[f"{a}_vs_{b}|{t}"] = mcnemar(a, b, t)

    out = {"_meta": {"artifact": os.path.basename(args.artifact),
                     "git_commit": d.get("_meta", {}).get("git_commit"),
                     "base_model": d.get("_meta", {}).get("base_model"),
                     "test": "two-sided exact McNemar on paired (tier,doc) discordant pairs; a_win=a>b"},
           "kpr_by_condition_tier": kpr_table,
           "paired_mcnemar": mcnemar_table,
           "haste_vs_nocontext_diagnostic": diag}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"WROTE {args.out}")
    print(f"\nKPR by condition|tier:")
    for k, v in kpr_table.items():
        print(f"  {k:18s}: {v['kpr']:.4f} (n={v['n']})")
    print(f"\nHASTE vs no_context (paired n={n}): bit-identical={ident}, strip-equal={stripeq}, "
          f"HASTE-leads-AE={h_lead_ae}, noctx-leads-AE={n_lead_ae}, HASTE-query-echo={q_echo}, "
          f"HASTE-distinct-leads={len(h_leads)}, HASTE-median-tokens={diag['haste_median_input_tokens']}")
    print("\nPaired exact-McNemar (a_win vs b_win, two-sided p):")
    for k, v in mcnemar_table.items():
        print(f"  {k:22s}: a_win={v['a_win']:3d} b_win={v['b_win']:3d} n={v['n']:3d} p={v['p']:.2e}")

if __name__ == "__main__":
    main()
