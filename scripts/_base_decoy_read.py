import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import countledger_sft_eval as EV
rows, rows_by_qid, assignment, cfg = EV._load_505_rows_and_null()
decoys = EV.build_decoy_windows(rows)
model, proc = EV._load_model(None)          # FROZEN base Qwen, no adapters (MF-D control config)
log = {}
ext = EV._mk_ext(model, proc, 12, log)
decoy_preds = EV._extract_decoys(ext, decoys)
fe = float(np.mean([len(p) > 0 for p in decoy_preds])) if decoy_preds else 0.0
dec = len(log.get("download_ok", [])) / max(len(decoys), 1)
out = {"base_decoy_false_emission": fe, "trained_decoy_false_emission": 0.66875,
       "n_decoys": len(decoys), "base_decoy_decode_frac": round(dec, 4)}
json.dump(out, open("research/countledger_base_decoy_read.json", "w"), indent=2)
print(f"[base-decoy] BASE fe={fe:.4f} vs TRAINED 0.669 on {len(decoys)} decoys (decode {dec:.2f})", flush=True)
