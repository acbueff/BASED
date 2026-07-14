#!/usr/bin/env python
"""Cheap qTTT precondition check: is MMLongBench-Doc (mmlongdoc) LOSSY at ≤9B?
Reader-only (no LoRA): full@8K, full@128K, oracle@128K on ~N common ids. If oracle@128K >> full@128K AND
full@8K decent -> lossy + reader-competent -> qTTT has room. If oracle≈full (like longdocurl) -> low room."""
import json,os,sys,random,statistics as st
sys.path.insert(0,"scripts"); import kg1_screen as K, kg1_pin_subset as P, mmlb_scoring
DATA="data/mmlongbench/mmlb_data/documentQA"
def load(f): return {json.loads(l)["id"]:json.loads(l) for l in open(os.path.join(DATA,f))}
r8,r128=load("mmlongdoc_K8.jsonl"),load("mmlongdoc_K128.jsonl")
common=sorted(set(r8)&set(r128)); random.Random(0).shuffle(common)
reader,_=K.load_reader()
def score_item(rec,keep,tt):
    it={"task":"docqa","orig_id":rec["id"],"doc_name":rec.get("doc_name",rec["id"]),"question":rec["question"],
        "answer":rec["answer"],"answer_format":rec.get("answer_format"),
        "gold":{"gold_page_indices":keep},"context_spec":{"page_images":rec["page_list"],"n_pages":len(rec["page_list"])}}
    txt,imgs,q,sysp=K.render_context(it,keep); o=reader(txt,imgs,q,sysp,tt)
    return mmlb_scoring.score_item("docqa",o["output"],it)
rows=[]
for _id in common[:20]:
    r=r128[_id]; n=len(r["page_list"])
    gold=P.resolve_docqa_gold(r["page_list"],r["ans_page_list"],r.get("doc_name"))
    if gold is None: continue
    r8r=r8[_id]; n8=len(r8r["page_list"])
    f8=score_item(r8r,list(range(n8)),8192)
    f128=score_item(r,list(range(n)),131072)
    o128=score_item(r,gold,131072)
    rows.append((f8,f128,o128,n)); print(f"  {_id[:20]:20s} pages={n:3d} full8={f8:.2f} full128={f128:.2f} oracle128={o128:.2f}",flush=True)
f8m=st.mean(x[0] for x in rows); f128m=st.mean(x[1] for x in rows); o128m=st.mean(x[2] for x in rows)
print(f"\nMMLONGDOC (n={len(rows)}): full@8K={f8m:.2f} full@128K={f128m:.2f} oracle@128K={o128m:.2f}")
print(f"  LOSSY(full8-full128)={f8m-f128m:+.2f}  ORACLE-HEADROOM(oracle128-full128)={o128m-f128m:+.2f}")
json.dump([list(x) for x in rows],open("research/mmlongdoc_profile.json","w"))
