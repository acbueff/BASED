"""mmlongdoc adversarial audit on EXISTING screen data (CPU-only, no GPU, no new runs).
Re-uses the FROZEN cluster_lb95 instrument from paq.py, applied PER CELL.
Concerns from RETRO_2026-07-17 §4 / HANDOFF §2:
  (1) is paqkv query-DEPENDENT on mmlongdoc specifically (not just pooled)?  -> paqkv vs random, vs wrongq
  (2) how robust is the mmlongdoc BEAT of rf?                                -> paqkv vs rf per cell
  (3) oracle-definition: paqkv > oracle -> reported, mechanism already documented in paq.py:36.
"""
import json, sys
sys.path.insert(0, "scripts")
from paq import cluster_lb95

rows = [json.loads(l) for l in open("research/paqc_screen_results.jsonl") if l.strip()]
# cluster_lb95 expects r["doc_name"]; screen rows carry "doc"
for r in rows:
    r["doc_name"] = r["doc"]

def present(r, k):
    return r.get(k) is not None

PAQ = "paqkv_0.05"
CONTRASTS = [
    ("rf",       None,                              "BEAT: paqkv - retrieval_fresh (ColQwen2)"),
    ("random_5", None,                              "query-dep: paqkv - random blocks"),
    ("wrongq_5", "answerable(full>0)",              "query-SPECIFIC: paqkv - wrong-question(disjoint-gold) blocks"),
    ("stale_5",  "qi>=1",                           "reversibility: paqkv - commit-once stale"),
    ("oracle",   None,                              "paqkv - gold-PAGE oracle (NOT a strict ceiling, paq.py:36)"),
    ("full",     None,                              "paqkv - full-context"),
    ("page_5",   None,                              "granularity: paqkv(below-page) - page-level select"),
]

for cell in ["mmlongdoc", "longdocurl"]:
    cr = [r for r in rows if r["cell"] == cell]
    print("=" * 90)
    print(f"CELL {cell}   n_q={len(cr)}   n_docs={len(set(r['doc_name'] for r in cr))}")
    print("-" * 90)
    print(f"{'contrast':<48} {'delta':>8} {'lb95':>8} {'ub95':>8} {'n_q':>5} {'clears?':>7}")
    for keyb, subset, label in CONTRASTS:
        sub = cr
        if subset == "answerable(full>0)":
            sub = [r for r in cr if present(r, "full") and r["full"] > 0]
        elif subset == "qi>=1":
            sub = [r for r in cr if r.get("qi", 0) >= 1]
        sub = [r for r in sub if present(r, PAQ) and present(r, keyb)]
        if not sub:
            print(f"{label:<48} {'--- no rows ---':>40}")
            continue
        res = cluster_lb95(sub, PAQ, keyb)
        clears = "YES" if res["lb95"] > 0 else "no"
        print(f"{label:<48} {res['delta']:>+8.4f} {res['lb95']:>+8.4f} {res['ub95']:>+8.4f} {res['n_q']:>5} {clears:>7}")
    # extra: how often does paqkv beat / equal / lose vs oracle on this cell (the >oracle anomaly)
    beats = sum(1 for r in cr if present(r, "oracle") and r[PAQ] > r["oracle"])
    equal = sum(1 for r in cr if present(r, "oracle") and r[PAQ] == r["oracle"])
    loses = sum(1 for r in cr if present(r, "oracle") and r[PAQ] < r["oracle"])
    print(f"  vs-oracle per-q:  paqkv>oracle {beats}   ==  {equal}   paqkv<oracle {loses}")
