import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import countledger_sft as CS, countledger_sft_eval as EV
VDIR = "/home/andbu/Documents/autoresearch/BASED/data/unav100/ssd3/gengtiantian/audio_visual_data/unav100/raw_videos"
vids = CS.load_unav_videos("data/unav100/data/train.parquet")
tr, dev = CS.unav_video_split(vids, 0.15, 0)
dev_ex = CS.build_unav_examples_v2(dev, seed=1, neg_rate=1.0, temporal_neg_frac=1.0)   # DEV hard negatives
neg = [e for e in dev_ex if e.kind == "neg_temporal"][:250]
pos = [e for e in dev_ex if e.is_positive][:150]   # a few positives for an in-domain recall sanity
model, proc = EV._load_model("data/sft_runs/v2_lora/adapter_best")
def emit_count(e):
    fr = CS.realize_frames(e, VDIR, 12)
    if not fr: return None
    txt = CS.PG_run_qwen_greedy(model, proc, fr, e.prompt)
    return len(CS.PG._records_from_text(txt, {"gold": {"kind": "count", "n": 0}}, (0, 60), 0.0))
neg_emit = [c for e in neg if (c := emit_count(e)) is not None]
in_fe = float(np.mean([c > 0 for c in neg_emit])) if neg_emit else None
out = {"in_domain_decoy_fe": in_fe, "n_dev_temporal_neg": len(neg_emit),
       "cp_a_prime_505_decoy_fe": 0.256, "base_505_decoy_fe": 0.231}
json.dump(out, open("research/countledger_indomain_fe.json", "w"), indent=2)
print(f"[in-domain-fe] v2 in-domain (DEV) temporal-neg fe = {in_fe} over {len(neg_emit)} negs "
      f"(vs 505 0.256, base-505 0.231)", flush=True)
