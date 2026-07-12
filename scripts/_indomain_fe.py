import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import countledger_sft as CS, countledger_sft_eval as EV
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "data/sft_runs/v2_lora/adapter_best"
TAG = sys.argv[2] if len(sys.argv) > 2 else "best"
VDIR = "/home/andbu/Documents/autoresearch/BASED/data/unav100/ssd3/gengtiantian/audio_visual_data/unav100/raw_videos"
vids = CS.load_unav_videos("data/unav100/data/train.parquet")
tr, dev = CS.unav_video_split(vids, 0.15, 0)
neg = [e for e in CS.build_unav_examples_v2(dev, seed=1, neg_rate=1.0, temporal_neg_frac=1.0)
       if e.kind == "neg_temporal"][:250]                          # DEV in-domain hard negatives
pos = [e for e in CS.build_unav_examples_v2(dev, seed=2, neg_rate=0.0) if e.is_positive][:250]
model, proc = EV._load_model(ADAPTER)
def recs(e):
    fr = CS.realize_frames(e, VDIR, 12)
    return None if not fr else CS.PG._records_from_text(
        CS.PG_run_qwen_greedy(model, proc, fr, e.prompt), {"gold": {"kind": "count", "n": 0}}, (0, 60), 0.0)
neg_c = [len(r) for e in neg if (r := recs(e)) is not None]
in_fe = float(np.mean([c > 0 for c in neg_c])) if neg_c else None
pp, pg = [], []
for e in pos:
    r = recs(e)
    if r is not None:
        pp.append(r); pg.append(e.n_gold)
m = CS.within_span_pooled(pp, pg) if pg else {"recall": None}
out = {"adapter": ADAPTER, "tag": TAG, "in_domain_fe": in_fe, "in_domain_recall": m["recall"],
       "n_neg": len(neg_c), "n_pos": len(pg), "cp_a_prime_505_decoy_fe": 0.256, "base_505_decoy_fe": 0.231}
json.dump(out, open(f"research/countledger_indomain_sweep_{TAG}.json", "w"), indent=2)
print(f"[sweep:{TAG}] in-domain fe={in_fe} recall={m['recall']} (neg {len(neg_c)}, pos {len(pg)})", flush=True)
