#!/usr/bin/env python
"""Cheap profile: is MM-NIAH reasoning-text lossy AND retrieval-resistant at FAIR budget? (Fable#3 Q-d)
Reader-only. full@8K / full@128K / oracle@128K / bm25@fair-budget@128K. metric sub_em."""
import json,os,sys,statistics as st
sys.path.insert(0,"scripts"); import kg1_screen as K, niah_screen as N, mmlb_scoring
DATA="data/mmlongbench/mmlb_data/NIAH"
def load(f): return {json.loads(l)["id"]:json.loads(l) for l in open(os.path.join(DATA,f))}
# reasoning-text buckets (dep varies; find files)
import glob
files={L:os.path.basename(g) for L in ("K8","K64","K128") for g in glob.glob(os.path.join(DATA,f"reasoning-text_test_{L}_dep*.jsonl"))}
r8,r128=load(files["K8"]),load(files["K128"])
common=sorted(set(r8)&set(r128)); import random; random.Random(0).shuffle(common)
reader,_=K.load_reader()
def _attach(rec):
    imgs=rec.get("image_list",[]); ii=0
    for c in rec["ctxs"]:
        if c.get("type")=="image":
            c["image"]=imgs[ii] if ii<len(imgs) else None; ii+=1
    return rec
def score(rec,keep,tt):
    ctxs=rec["ctxs"]
    txt,imgs,q,sysp=N.render(ctxs,keep,rec["question"])
    o=reader(txt,imgs,q,sysp,tt)
    ans=rec["answer"] if isinstance(rec["answer"],list) else [rec["answer"]]
    return mmlb_scoring.score_vrag(o["output"],[str(a) for a in ans])
rows=[]
for _id in common[:15]:
    r=_attach(r128[_id]); ctxs=r["ctxs"]; n=len(ctxs)
    needle=[i for i,c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]
    if not needle: continue
    bm=N.bm25_scores(ctxs,r["question"]); order=sorted(range(n),key=lambda i:-bm[i])
    btok=max(1,N.token_len(ctxs,needle)); ret=N.fill_to_budget(order,ctxs,btok)
    r8r=_attach(r8[_id]); n8=len(r8r["ctxs"])
    f8=score(r8r,list(range(n8)),8192); f128=score(r,list(range(n)),131072)
    o128=score(r,needle,131072); bm128=score(r,ret,131072)
    rows.append((f8,f128,o128,bm128)); print(f"  {_id[:16]:16s} full8={f8:.0f} full128={f128:.0f} oracle128={o128:.0f} bm25@budget128={bm128:.0f}",flush=True)
import statistics as st
f8m,f128m,o128m,bm=[st.mean(x[i] for x in rows) for i in range(4)]
print(f"\nREASONING-TEXT (n={len(rows)}): full8={f8m:.2f} full128={f128m:.2f} oracle128={o128m:.2f} bm25@budget={bm:.2f}")
print(f"  LOSSY(f8-f128)={f8m-f128m:+.2f} ORACLE-HEADROOM(o-f128)={o128m-f128m:+.2f} RETRIEVAL-GAP(o-bm25)={o128m-bm:+.2f}")
