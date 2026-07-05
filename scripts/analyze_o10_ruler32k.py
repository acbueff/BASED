#!/usr/bin/env python3
"""
O10 RULER-32K — paired statistics from the per-trial arrays.

Per the ratified design (REV_2026-06-23_10_o10-ruler32k-run__methods__r2): any 32K task-family win/loss is
gated on paired McNemar (binary tasks) + paired bootstrap 95% CI, since power is thin (~60 paired trials/cell
per artifact after pooling 3 seeds). Pairs conditions by (task, ctx_len, seed, trial_index).

Reads paper_results_ruler32k_o10_{lower,32k}.json; writes paper_results_ruler32k_o10_stats.json.
"""
import json, os, sys
_HERE=os.path.dirname(os.path.abspath(__file__)); _ROOT=os.path.dirname(_HERE)
sys.path.insert(0,_HERE); sys.path.insert(0,_ROOT)
from eval_o3_query_aware_snapkv import mcnemar_exact_p, paired_diff_ci  # reuse ratified stats
import numpy as np

TASKS=["s_niah","mk_niah","mv_niah","vt"]
BINARY={"s_niah","mk_niah","vt"}  # exact_match; mv_niah is fractional recall

def load_pairs(path):
    d=json.load(open(path))
    by={}  # (task,cond) -> {(ctx,seed,idx): score}
    for r in d["per_trial"]:
        by.setdefault((r["task"],r["condition"]),{})[(r["ctx_len"],r["seed"],r["trial_index"])]=r["score"]
    return d,by

def paired(by,task,a,b):
    ka,kb=by.get((task,a),{}),by.get((task,b),{})
    keys=sorted(set(ka)&set(kb))
    return [ka[k] for k in keys],[kb[k] for k in keys]

def compare(by,task,a,b):
    A,B=paired(by,task,a,b)
    if not A: return None
    mean_a,mean_b=float(np.mean(A)),float(np.mean(B))
    dmean,lo,hi=paired_diff_ci(A,B)
    out={"n":len(A),f"mean_{a}":round(mean_a,4),f"mean_{b}":round(mean_b,4),
         "delta_mean":round(dmean,4),"delta_ci95":[round(lo,4),round(hi,4)]}
    if task in BINARY:  # McNemar on 0/1
        aw=sum(1 for x,y in zip(A,B) if x>0.5 and y<=0.5)
        bw=sum(1 for x,y in zip(A,B) if x<=0.5 and y>0.5)
        out["mcnemar"]={f"{a}_win":aw,f"{b}_win":bw,"p_raw":round(mcnemar_exact_p(aw,bw),6)}
    return out

def main():
    out={"_meta":{"note":"paired stats from per-trial arrays; pairs by (task,ctx_len,seed,trial_index)",
                  "rule":"32K claims gated on paired McNemar (binary) + bootstrap CI; thin power ~60/cell",
                  "source_artifacts":["paper_results_ruler32k_o10_lower.json","paper_results_ruler32k_o10_32k.json"]},
         "by_artifact":{}}
    for tag,path in [("lower",os.path.join(_ROOT,"paper_results_ruler32k_o10_lower.json")),
                     ("32k",  os.path.join(_ROOT,"paper_results_ruler32k_o10_32k.json"))]:
        d,by=load_pairs(path)
        seg={"context_lengths":d["_meta"]["context_lengths"],"tasks":{}}
        for t in TASKS:
            seg["tasks"][t]={
                "metric":"exact_match" if t in BINARY else "recall",
                "haste_vs_full": compare(by,t,"haste","full"),
                "haste_vs_bm25": compare(by,t,"haste","bm25"),
                "haste_vs_snapkv_qblind": compare(by,t,"haste","snapkv"),
            }
        out["by_artifact"][tag]=seg
    op=os.path.join(_ROOT,"paper_results_ruler32k_o10_stats.json")
    json.dump(out,open(op,"w"),indent=2)
    # console summary
    for tag in ("lower","32k"):
        print(f"\n=== {tag} ({out['by_artifact'][tag]['context_lengths']}) ===")
        for t in TASKS:
            hf=out["by_artifact"][tag]["tasks"][t]["haste_vs_full"]
            mc=hf.get("mcnemar",{})
            print(f"{t:<9} haste {hf['mean_haste']:.3f} vs full {hf['mean_full']:.3f} | "
                  f"Δ {hf['delta_mean']:+.3f} CI{hf['delta_ci95']}"
                  +(f" | McNemar {mc.get('haste_win')}-{mc.get('full_win')} p={mc.get('p_raw')}" if mc else ""))
    print(f"\nSaved {op}")

if __name__=="__main__":
    main()
