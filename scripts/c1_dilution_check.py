#!/usr/bin/env python
"""Cheap crux: on the LARGEST longdocurl items (most pages/dilution), does full-context DEGRADE vs oracle?
If full stays high -> the 'full competent' wall holds (C1 dead). If full drops while oracle high -> a real
dilution regime exists (where selection could win). Reader-only (no scorer OOM)."""
import json, os, sys, collections, statistics as st
sys.path.insert(0,"scripts"); import kg1_screen as K, mmlb_scoring
done=set(json.loads(l)["uid"] for l in open("research/c1_read_eval_results.jsonl"))
pin=json.load(open("research/kg1_pinned_subset.json"))
items=[it for it in pin["items"] if it["dataset"]=="longdocurl"]
skipped=[it for it in items if it["uid"] not in done]
# also take the biggest DONE items for contrast
items_sorted=sorted(items, key=lambda it: -it["context_spec"]["n_pages"])
reader,_=K.load_reader()
rows=[]
for it in skipped + items_sorted[:6]:
    n=it["context_spec"]["n_pages"]; gold=it["gold"]["gold_page_indices"]; tt=it["target_tokens"]
    r={}
    for arm,keep in [("full",list(range(n))),("oracle",gold)]:
        txt,imgs,q,sysp=K.render_context(it,keep)
        o=reader(txt,imgs,q,sysp,tt); r[arm]=mmlb_scoring.score_item("docqa",o["output"],it)
    rows.append(dict(uid=it["uid"],n=n,full=r["full"],oracle=r["oracle"],skipped=it["uid"] in [s["uid"] for s in skipped]))
    print(f"  {it['uid'][:30]:30s} pages={n:3d} full={r['full']:.2f} oracle={r['oracle']:.2f}",flush=True)
sk=[x for x in rows if x["skipped"]]
if sk:
    print(f"\nSKIPPED-LARGEST (n={len(sk)}, mean pages={st.mean(x['n'] for x in sk):.0f}): full={st.mean(x['full'] for x in sk):.2f} oracle={st.mean(x['oracle'] for x in sk):.2f} gap={st.mean(x['oracle']-x['full'] for x in sk):+.2f}")
json.dump(rows,open("research/c1_dilution_check.json","w"),indent=1)
