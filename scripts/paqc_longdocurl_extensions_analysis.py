#!/usr/bin/env python
"""CPU re-analysis of EXISTING longdocurl rows to ground the extension-idea ranking.
Reads: paqc_topup_results.jsonl (V0, 80 docs), paqc_scorer_v1_results.jsonl (V1, same keys),
       paqc_screen_results.jsonl (30-doc screen: budgets, tile, page arms).
NO GPU. Sealed pin NOT touched."""
import json, collections, statistics as st

BASE = "/home/andbu/Documents/autoresearch/BASED/research/"

def load(path):
    dd = {}
    for l in open(BASE + path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        dd[(r["cell"], r["doc"], r.get("qid", r.get("qi")))] = r
    return dd

v0 = {k: v for k, v in load("paqc_topup_results.jsonl").items() if k[0] == "longdocurl"}
v1 = {k: v for k, v in load("paqc_scorer_v1_results.jsonl").items() if k[0] == "longdocurl"}
screen = {k: v for k, v in load("paqc_screen_results.jsonl").items() if k[0] == "longdocurl"}

def g(r, k):
    v = r.get(k)
    return 0.0 if v is None else float(v)

print(f"n v0={len(v0)} v1={len(v1)} screen={len(screen)}")

# ── 1. Failure taxonomy on the 80-doc V0 set: joint (paqkv, oracle, full, rf) ──
rows = list(v0.values())
n = len(rows)
def frac(pred):
    return sum(1 for r in rows if pred(r)) / n
# binarize at 0.5 (acc is 0/1 or fractional? check)
vals = collections.Counter(round(g(r, "paqkv_0.05"), 2) for r in rows)
print("paqkv value distribution (top):", vals.most_common(8))
def b(x): return x >= 0.5
tax = collections.Counter()
for r in rows:
    p, o, f, rf = b(g(r,"paqkv_0.05")), b(g(r,"oracle")), b(g(r,"full")), b(g(r,"rf"))
    tax[(p, o)] += 1
print("\n[1] joint (paqkv, oracle) counts over", n, "q:")
for k in sorted(tax): print("   paqkv=%d oracle=%d : %3d (%.3f)" % (k[0], k[1], tax[k], tax[k]/n))
# selection-capturable = oracle=1 & paqkv=0; reader/oracle-bound = oracle=0
sel_cap = frac(lambda r: b(g(r,"oracle")) and not b(g(r,"paqkv_0.05")))
ora0 = frac(lambda r: not b(g(r,"oracle")))
ora0_paq1 = frac(lambda r: not b(g(r,"oracle")) and b(g(r,"paqkv_0.05")))
full1_paq0 = frac(lambda r: b(g(r,"full")) and not b(g(r,"paqkv_0.05")))
full0_ora1 = frac(lambda r: not b(g(r,"full")) and b(g(r,"oracle")))
print(f"   selection-capturable (oracle=1,paqkv=0): {sel_cap:.3f}")
print(f"   oracle=0 share (reader/oracle-bound):    {ora0:.3f}  (of which paqkv=1: {ora0_paq1:.3f})")
print(f"   full=1,paqkv=0 (dropped needed content): {full1_paq0:.3f}")
print(f"   full=0,oracle=1 (less-is-more subset):   {full0_ora1:.3f}")

# rf vs paqkv complementarity
rf1_p0 = frac(lambda r: b(g(r,"rf")) and not b(g(r,"paqkv_0.05")))
rf0_p1 = frac(lambda r: not b(g(r,"rf")) and b(g(r,"paqkv_0.05")))
print(f"   rf=1,paqkv=0: {rf1_p0:.3f} | rf=0,paqkv=1: {rf0_p1:.3f}  (net = {rf0_p1-rf1_p0:+.3f})")

# ── 2. Per-doc delta structure (variance framing) ──
by_doc = collections.defaultdict(list)
for r in rows: by_doc[r["doc"]].append(g(r,"paqkv_0.05") - g(r,"rf"))
dmeans = sorted((st.mean(v) for v in by_doc.values()))
nd = len(dmeans)
print(f"\n[2] per-doc mean(paqkv-rf), {nd} docs: mean={st.mean(dmeans):+.4f} sd={st.pstdev(dmeans):.4f}")
print("   deciles:", [round(dmeans[int(q*(nd-1))], 3) for q in (0,.1,.25,.5,.75,.9,1)])
pos = sum(1 for d in dmeans if d > 0); neg = sum(1 for d in dmeans if d < 0)
print(f"   docs +:{pos} 0:{nd-pos-neg} -:{neg}")

# ── 3. V0 vs V1 complementarity (ensemble headroom, idea #6) ──
common = sorted(set(v0) & set(v1))
p0 = [g(v0[k],"paqkv_0.05") for k in common]; p1 = [g(v1[k],"paqkv_0.05") for k in common]
both = sum(1 for a,c in zip(p0,p1) if b(a) and b(c)); only0 = sum(1 for a,c in zip(p0,p1) if b(a) and not b(c))
only1 = sum(1 for a,c in zip(p0,p1) if not b(a) and b(c)); neither = len(common)-both-only0-only1
union = st.mean([max(a,c) for a,c in zip(p0,p1)])
print(f"\n[3] V0 vs V1 on {len(common)} q: V0={st.mean(p0):.4f} V1={st.mean(p1):.4f}")
print(f"   both={both} onlyV0={only0} onlyV1={only1} neither={neither}")
print(f"   UNION (best-of-two oracle) = {union:.4f}  (headroom over V0: {union-st.mean(p0):+.4f})")

# ── 4. Per-query budget-oracle (idea #4) on the 30-doc screen ──
srows = [r for r in screen.values() if r.get("paqkv_0.025") is not None]
if srows:
    b25 = st.mean(g(r,"paqkv_0.025") for r in srows)
    b5  = st.mean(g(r,"paqkv_0.05") for r in srows)
    b10 = st.mean(g(r,"paqkv_0.1") for r in srows)
    best = st.mean(max(g(r,"paqkv_0.025"), g(r,"paqkv_0.05"), g(r,"paqkv_0.1")) for r in srows)
    print(f"\n[4] budget curve on {len(srows)} screen q: @2.5={b25:.4f} @5={b5:.4f} @10={b10:.4f}")
    print(f"   per-query BEST-of-budgets (gate oracle) = {best:.4f} (headroom over @5: {best-b5:+.4f})")
    # tile vs stripe union (idea #5)
    t5 = st.mean(g(r,"tile_5") for r in srows); s5 = st.mean(g(r,"paqkv_0.05") for r in srows)
    uni_ts = st.mean(max(g(r,"tile_5"), g(r,"paqkv_0.05")) for r in srows)
    print(f"   tile={t5:.4f} stripe={s5:.4f} best-of-geometry = {uni_ts:.4f} (headroom {uni_ts-max(t5,s5):+.4f})")
    # page vs block
    pg = st.mean(g(r,"page_5") for r in srows)
    uni_pb = st.mean(max(g(r,"page_5"), g(r,"paqkv_0.05")) for r in srows)
    print(f"   page={pg:.4f} best-of-granularity = {uni_pb:.4f} (headroom {uni_pb-s5:+.4f})")

# ── 5. Does the deficit correlate with doc size / gold dispersion? ──
sizes = []
for dn, deltas in by_doc.items():
    r0 = next(r for r in rows if r["doc"] == dn)
    sizes.append((r0.get("n_pages", 0), st.mean(deltas)))
sizes.sort()
half = len(sizes)//2
small = st.mean(d for _, d in sizes[:half]); large = st.mean(d for _, d in sizes[half:])
print(f"\n[5] per-doc delta by size: small-half {small:+.4f} vs large-half {large:+.4f}")
med = sizes[half][0]
print(f"   (median n_pages = {med}; sizes {sizes[0][0]}-{sizes[-1][0]})")

# oracle-gap by doc size: where does oracle-paqkv live?
gap_by = []
for dn in by_doc:
    rs = [r for r in rows if r["doc"] == dn]
    gap = st.mean(g(r,"oracle") - g(r,"paqkv_0.05") for r in rs)
    np_ = rs[0].get("n_pages", 0)
    gap_by.append((np_, gap))
gap_by.sort()
sg = st.mean(d for _, d in gap_by[:half]); lg = st.mean(d for _, d in gap_by[half:])
print(f"   oracle-paqkv gap: small-half {sg:+.4f} vs large-half {lg:+.4f}")

# ── 6. gold-page count per query vs paqkv success ──
gold_n = collections.defaultdict(lambda: [0,0])
for r in rows:
    k = min(len(r.get("gold") or []), 3)
    gold_n[k][0] += g(r,"paqkv_0.05"); gold_n[k][1] += 1
print("\n[6] paqkv acc by n gold pages:", {k: (round(v[0]/v[1],3), v[1]) for k,v in sorted(gold_n.items())})
gold_o = collections.defaultdict(lambda: [0,0])
for r in rows:
    k = min(len(r.get("gold") or []), 3)
    gold_o[k][0] += g(r,"oracle"); gold_o[k][1] += 1
print("    oracle acc by n gold pages:", {k: (round(v[0]/v[1],3), v[1]) for k,v in sorted(gold_o.items())})
