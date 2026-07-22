#!/usr/bin/env python
"""Targeted identity check on a MULTI-TILE-per-page, MULTI-CHUNK doc (validates the tile-offset
chunked-prefill path the default identity audit missed). Reuses paq_internvl_reader functions verbatim
(no harness edit -> the frozen identity code_hash stays valid). Writes to a scratch file, NOT the gate."""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, "scripts")
import paqc_spike as C
import paq_internvl_reader as R
import torch

DOC = sys.argv[1] if len(sys.argv) > 1 else "2303.05039v2"
LOCK = ".haste_gpu.lock"
MAXNEW = 32

made = not os.path.exists(LOCK)
if made:
    open(LOCK, "w").write(f"identity_multitile {os.getpid()} {time.time()}\n")
try:
    doc = next(d for d in R._pin_docs() if d["doc_name"] == DOC)
    model, proc = R._load_reader_model()
    img_tok = int(model.config.image_token_id)
    eos = C.eos_ids(model)
    q = doc["queries"][0]
    item = C._item_for_query(doc, q)
    all_pages = list(range(doc["n_pages"]))
    inputs, meta = R.build_inputs_with_budget(proc, model, item, all_pages, target_ctx=R.TARGET_CTX)
    ids = inputs["input_ids"][0].tolist()
    runs = R.image_token_runs(ids, img_tok)
    ctx_end = meta["ctx_end"]; T = meta["T"]
    tcounts = R._tile_counts_from_runs(runs)
    print(f"doc={DOC} pages={doc['n_pages']} tiles/pp={meta['tiles_per_page']} "
          f"ctx_end={ctx_end} T={T} n_runs={len(runs)} tile_counts[:5]={tcounts[:5]} "
          f"pv_rows={inputs['pixel_values'].shape[0] if 'pixel_values' in inputs else None} "
          f"sum_tiles={sum(tcounts)}", flush=True)
    n_chunks = len(R.chunk_bounds(runs, ctx_end, R.CHUNK_TARGET))
    print(f"n_prefill_chunks={n_chunks} (multi-chunk={n_chunks>1}), multi-tile={meta['tiles_per_page']>1}", flush=True)

    with torch.no_grad():
        gv = model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False,
                            pad_token_id=proc.tokenizer.pad_token_id)
    van = gv[0, T:].tolist()

    past_s = R.prefill_context_internvl(model, inputs, ctx_end)
    out_s = R.restricted_decode_internvl(model, proc, inputs, past_s, ctx_end, [True]*ctx_end, eos, max_new=MAXNEW)
    del past_s; torch.cuda.empty_cache()

    past_c = R.prefill_context_chunked_internvl(model, inputs, runs, ctx_end, R.CHUNK_TARGET)
    out_c = R.restricted_decode_internvl(model, proc, inputs, past_c, ctx_end, [True]*ctx_end, eos, max_new=MAXNEW)
    del past_c; torch.cuda.empty_cache()

    res = {
        "doc": DOC, "n_pages": doc["n_pages"], "tiles_per_page": meta["tiles_per_page"],
        "ctx_end": ctx_end, "T": T, "n_chunks": n_chunks, "sum_tiles": sum(tcounts),
        "chunked_eq_single": out_c["gen_ids"] == out_s["gen_ids"],
        "single_eq_vanilla": out_s["gen_ids"] == van[:len(out_s["gen_ids"])],
        "vanilla_text": proc.decode(van, skip_special_tokens=True)[:120],
        "single_text": out_s["text"][:120], "chunk_text": out_c["text"][:120],
    }
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open("research/paq_internvl_identity_multitile.json", "w"), indent=2)
    print("MULTITILE-IDENTITY", "PASS" if (res["chunked_eq_single"] and res["single_eq_vanilla"]) else "FAIL")
finally:
    if made and os.path.exists(LOCK):
        os.remove(LOCK)
