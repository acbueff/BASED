#!/usr/bin/env python
"""Independent verification of the design note's §1.2 CPU claims, recomputed from raw data
with the FROZEN cluster_lb95 (copied verbatim from scripts/paq.py, seed=0, n_boot=10000)."""
import json, collections, random as _r

P = "/home/andbu/Documents/autoresearch/BASED/research/paqc_topup_results.jsonl"
rows = [json.loads(l) for l in open(P)]
ld = [r for r in rows if r["cell"] == "longdocurl"]
for r in ld:
    r["doc_name"] = str(r["doc"]); r["pk"] = r.get("paqkv_0.05")

# report missingness on the score keys
print("=== missingness (None or absent) per key ===")
for k in ["rf","pk","full","oracle","page_5","tile_5","random_5","stale_5","gold"]:
    nmiss = sum(1 for r in ld if r.get(k) is None)
    print(f"  {k:10s} missing={nmiss}")

def cluster_lb95(rowsub, key_a, key_b, n_boot=10000, seed=0):
    rowsub = [r for r in rowsub if r.get(key_a) is not None and r.get(key_b) is not None]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rowsub:
        by[r["cell"]][r["doc_name"]].append(r[key_a] - r[key_b])
    cells = sorted(by)
    def cell_mean(cd, docs):
        vals = [d for doc in docs for d in cd[doc]]
        return (sum(vals)/len(vals)) if vals else 0.0
    point = sum(cell_mean(by[c], list(by[c])) for c in cells)/len(cells) if cells else 0.0
    rng = _r.Random(seed); dist = []
    for _ in range(n_boot):
        cm = []
        for c in cells:
            docs = list(by[c]); samp = [docs[rng.randrange(len(docs))] for _ in docs]
            cm.append(cell_mean(by[c], samp))
        dist.append(sum(cm)/len(cm))
    dist.sort()
    return {"delta": point, "lb95": dist[int(0.025*n_boot)], "ub95": dist[int(0.975*n_boot)], "n_q": len(rowsub)}

# derived union keys (only where both operands present)
def setmax(r,a,b):
    x,y=r.get(a),r.get(b)
    return max(x,y) if (x is not None and y is not None) else None
for r in ld:
    r["u_pk_full"]=setmax(r,"pk","full"); r["u_pk_oracle"]=setmax(r,"pk","oracle"); r["u_pk_page"]=setmax(r,"pk","page_5")

n_docs = len(set(r["doc"] for r in ld)); n_q=len(ld)
def m(k):
    v=[r[k] for r in ld if r.get(k) is not None]; return sum(v)/len(v), len(v)

print(f"\n=== BASE: n_docs={n_docs}  n_q={n_q}  (note claims 80 docs / 463 q) ===")
print("--- ANCHORS (note: rf .5124 | paqkv .5315 | full .5456 | oracle .6092) ---")
for k,lbl in [("rf","rf"),("pk","paqkv@5"),("full","full"),("oracle","oracle")]:
    mv,nn=m(k); print(f"  {lbl:10s} {mv:.4f}  (n={nn})")

print("\n--- §1.2 union ceilings ---")
mv,_=m("u_pk_full"); uf=cluster_lb95(ld,"u_pk_full","rf"); ufp=cluster_lb95(ld,"u_pk_full","pk")
print(f"union(paqkv,full)   mean={mv:.4f}  vs rf: d={uf['delta']:+.4f} LB95={uf['lb95']:+.4f}  vs paqkv: LB95={ufp['lb95']:+.4f}   (note 0.5654 / +0.0530 / +0.0196 ; vs pk +0.0213)")
mv,_=m("u_pk_oracle"); uo=cluster_lb95(ld,"u_pk_oracle","rf")
print(f"union(paqkv,oracle) mean={mv:.4f}  vs rf: d={uo['delta']:+.4f} LB95={uo['lb95']:+.4f}   (note 0.6365 / +0.0892)")
mv,nn=m("u_pk_page"); up=cluster_lb95(ld,"u_pk_page","rf")
print(f"union(paqkv,page_5) mean={mv:.4f} (n={nn}) vs rf: LB95={up['lb95']:+.4f}   (note 'page-complete' 0.5375 / -0.0142)")

print("\n--- §1.2 joint-error census (note: full-only 18/3.9% | paqkv-only 6/1.3% | both-wrong 45.6%) ---")
for lbl, right in [("score==1.0", lambda r,k: r[k]>=0.999), ("score>=0.5", lambda r,k: r[k]>=0.5)]:
    fo=sum(1 for r in ld if right(r,"full") and not right(r,"pk"))
    po=sum(1 for r in ld if right(r,"pk") and not right(r,"full"))
    bw=sum(1 for r in ld if not right(r,"full") and not right(r,"pk"))
    print(f"  [{lbl}] full-only {fo} ({100*fo/n_q:.1f}%) | paqkv-only {po} ({100*po/n_q:.1f}%) | both-wrong {bw} ({100*bw/n_q:.1f}%)")
fo=sum(1 for r in ld if r["full"]>r["pk"]); po=sum(1 for r in ld if r["pk"]>r["full"])
print(f"  [strict] full>paqkv {fo} ({100*fo/n_q:.1f}%) | paqkv>full {po} ({100*po/n_q:.1f}%)")

def ng(r):
    g=r.get("gold"); return len(g) if isinstance(g,list) else 0
strata={"1":[r for r in ld if ng(r)==1],"2":[r for r in ld if ng(r)==2],">=3":[r for r in ld if ng(r)>=3]}
print("\n--- §1.2 n_gold strata (note counts 248/162/53; oracle .658/.535/.608; rf .595/.417/.415; paqkv .586/.462/.491; full .609/.459/.514) ---")
print(f"  counts: 1={len(strata['1'])} 2={len(strata['2'])} >=3={len(strata['>=3'])}  0/unknown-gold={sum(1 for r in ld if ng(r)==0)}")
def sm(sub,k):
    v=[r[k] for r in sub if r.get(k) is not None]; return sum(v)/len(v) if v else float('nan')
print(f"  {'strat':6s}{'n':>4s}{'paqkv':>8s}{'full':>8s}{'oracle':>8s}{'rf':>8s}{'orc-pk':>8s}{'orc-rf':>8s}")
for s,sub in strata.items():
    print(f"  {s:6s}{len(sub):4d}{sm(sub,'pk'):8.3f}{sm(sub,'full'):8.3f}{sm(sub,'oracle'):8.3f}{sm(sub,'rf'):8.3f}{sm(sub,'oracle')-sm(sub,'pk'):+8.3f}{sm(sub,'oracle')-sm(sub,'rf'):+8.3f}")

print("\n--- headroom decomposition (TESTS the 'headroom almost entirely multi-gold' claim) ---")
mg=[r for r in ld if ng(r)>=2]; sg=[r for r in ld if ng(r)==1]
contrib=lambda sub,a,b: sum(r[a]-r[b] for r in sub)/n_q
tot_opk,_=m("oracle"); pkm,_=m("pk"); tot_opk-=pkm
print(f"  multi-gold frac={len(mg)/n_q:.3f} (note 0.464)")
print(f"  oracle-paqkv total={(sm(ld,'oracle')-sm(ld,'pk')):+.4f} | single-gold contrib={contrib(sg,'oracle','pk'):+.4f} | multi-gold contrib={contrib(mg,'oracle','pk'):+.4f}")
print(f"  oracle-rf     total={(sm(ld,'oracle')-sm(ld,'rf')):+.4f} | single-gold contrib={contrib(sg,'oracle','rf'):+.4f} | multi-gold contrib={contrib(mg,'oracle','rf'):+.4f}")
