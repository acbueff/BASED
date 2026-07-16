#!/usr/bin/env python
"""paqb_analyze — the Path-B TRANSFER GATE (cheapest §8(b) futility test).

Selects the mixture (phi/temp/C/penalty) AND the single-head baseline by held-out-DOC CV on the OFF-benchmark
MP-DocVQA dev features (research/paqb_ext_features.json). Applies BOTH frozen selectors to the DEV eval features
(research/paqb_confirm_features.json = the 80-doc confirm pin, NOT the sealed fresh set) and computes the paired
doc-cluster LB95(mixture - single_head) per cell + pooled. GATE_PASS = LB95>0 in every cell.

Everything is SELECTED externally (anti-leak). The confirm-pin benchmark features are touched only to EVALUATE the
gate (this is the DEV pin; the sealed fresh 73/45 set is never loaded here). CPU-only.
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paqb_prep as B
import paq as P

EXT = "research/paqb_ext_features.json"
DEV = "research/paqb_confirm_features.json"
OUT = "research/paqb_transfer_gate.json"


def _load_rows(path):
    o = json.load(open(path))
    rows = o["rows"]
    for r in rows:                       # pre-convert S to ndarray ONCE (else B.select_single_head_cv re-parses the
        r["S"] = np.asarray(r["S"], dtype=float)   # 1152xn list 1152x/rec/fold -> O(1e14). np.asarray(ndarray) is free.
    return rows, {"n_feats": o.get("n_feats"), "n_layers": o.get("n_layers"),
                  "page_tokens": o.get("page_tokens"), "target_total": o.get("target_total"), "pin": o.get("pin")}


def main():
    ext_rows, ext_meta = _load_rows(EXT)
    dev_rows, dev_meta = _load_rows(DEV)
    assert ext_meta["n_feats"] == dev_meta["n_feats"], (ext_meta["n_feats"], dev_meta["n_feats"])
    print(f"[analyze] ext dev: {len(ext_rows)} q / {len({(r['cell'],r['doc_name']) for r in ext_rows})} docs; "
          f"DEV eval (confirm pin): {len(dev_rows)} q / {len({(r['cell'],r['doc_name']) for r in dev_rows})} docs; "
          f"n_feats={ext_meta['n_feats']}", flush=True)

    # ── EXTERNAL selection (anti-leak): mixture + single-head, both by held-out-DOC CV on MP-DocVQA dev ──
    mixture = B.select_mixture_cv(ext_rows, k=4, seed=0)
    single = B.select_single_head_cv(ext_rows, k=4, seed=0)
    print(f"[analyze] mixture CV recall={mixture['cv_recall']:.4f} cfg={mixture['config']}", flush=True)
    print(f"[analyze] single-head CV recall={single['cv_recall']:.4f} head={single['frozen_head']} "
          f"(L{single['frozen_head']//32}.H{single['frozen_head']%32})", flush=True)

    # ── TRANSFER GATE on the DEV eval (confirm pin) features ──
    gate = B.transfer_gate(dev_rows, mixture, single, assert_not_fresh=True)

    # ── diagnostics: per-query no-new-loss + signed shortfall (design §7 MAJOR-7) ──
    w = np.asarray(mixture["w"], float); cfg = mixture["config"]; h = single["frozen_head"]
    diag = {}
    for cell in sorted({r["cell"] for r in dev_rows}):
        rs = [r for r in dev_rows if r["cell"] == cell]
        mix = np.array([B._recall_of_scores(B._mixture_scores(np.asarray(r["S"], float), w, cfg["phi"], cfg["temp"]),
                                             r["gold"], r["n_pages"]) for r in rs])
        sh = np.array([B._recall_of_scores(np.asarray(r["S"], float)[h], r["gold"], r["n_pages"]) for r in rs])
        diag[cell] = {"n_q": len(rs), "mix_mean": float(mix.mean()), "sh_mean": float(sh.mean()),
                      "n_mix_gt_sh": int((mix > sh).sum()), "n_mix_lt_sh": int((mix < sh).sum()),
                      "n_new_loss(mix<sh)": int((mix < sh).sum()), "signed_shortfall_mix_minus_sh": float((mix - sh).sum())}

    result = {"ext_meta": ext_meta, "dev_meta": dev_meta,
              "mixture": {"config": mixture["config"], "cv_recall": mixture["cv_recall"],
                          "all_configs": mixture["all_configs"]},
              "single_head": {"frozen_head": single["frozen_head"], "cv_recall": single["cv_recall"],
                              "picks": single["picks"]},
              "gate": gate, "diagnostics": diag}
    json.dump(result, open(OUT, "w"), indent=1)
    print("\n===== TRANSFER GATE =====")
    print(json.dumps({"GATE_PASS": gate["GATE_PASS"], "per_cell_lb95": {c: gate["per_cell"][c]["lb95"] for c in gate["per_cell"]},
                      "pooled_lb95": (gate["pooled"] or {}).get("lb95"),
                      "mixture_recall": gate["mixture_recall"], "single_head_recall": gate["single_head_recall"],
                      "diagnostics": diag}, indent=1))
    print(f"[analyze] wrote {OUT}")


if __name__ == "__main__":
    main()
