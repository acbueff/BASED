#!/usr/bin/env python
"""Driver: dump raw per-(layer,head,page) question->page attention features for BOTH the confirm-pin DEV-eval set
and the external MP-DocVQA dev set.

TWO-PASS (the frozen-gate approach, replacing paqb_prep.dump_raw_features's naive single-pass eager stub):
  - PREFILL under SDPA (O(T) memory, no T*T attention matrix) -> builds the doc KV cache. No capture here.
  - QUERY forward under EAGER + output_attentions=True -> the tiny (q_len x T) attention is captured per layer by
    a forward hook; reduced to per-(layer,head,page) via image_token_runs; KV cropped back (transformers-5.x
    DynamicCache in-place append fix).
The naive eager single-pass OOMs: it materializes the prefill's (T,T) fp32 self-attention (T up to ~30k), needing
>96GB and fragmenting the allocator across docs. The two-pass keeps the LARGEST confirm doc (102pp, T=30087) at
~32GB peak at pt=128 -> zero OOM, full coverage, good resolution. IDENTICAL config for both dumps so the mixture
transfers. Lock held externally by the orchestrator.
"""
import os, sys, time, json, collections
sys.path.insert(0, "scripts")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
import paq as P
import c1_selector as C1
import paqb_prep as B

PT, TT = 128, 999999   # pt=128 (~T<=30k on the biggest confirm doc) with no target cap; two-pass -> ~32GB peak


def set_impl(model, impl):
    model.config._attn_implementation = impl
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        tc._attn_implementation = impl
    for m in model.modules():
        c = getattr(m, "config", None)
        if c is not None and hasattr(c, "_attn_implementation"):
            c._attn_implementation = impl
        if hasattr(m, "_attn_implementation"):
            m._attn_implementation = impl


def dump(pin_path, out_path, page_tokens=PT, target_total=TT):
    model, proc = P._load_model_eager()
    img_tok = model.config.image_token_id
    mods = P._find_decoder_attn(model); nL = len(mods)
    cap = {"mode": "off", "runs": None, "scores": {}}

    def mk(li):
        def hook(module, inp, out):
            if cap["mode"] != "qt":
                return
            a = None
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(o) and o.dim() == 4:
                    a = o; break
            if a is None:
                return
            qm = a[0].float().mean(dim=1)                       # (H, k) mean over question rows
            cap["scores"][li] = torch.stack([qm[:, s:e].mean(dim=1) for (s, e) in cap["runs"]], dim=1).cpu()
        return hook
    handles = [m.register_forward_hook(mk(i)) for i, (_, m) in enumerate(mods)]

    pin = json.load(open(pin_path)); docs = pin["docs"]
    rows, Hn = [], None
    t0 = time.time(); nok = noom = 0
    for d in docs:
        pages = d["page_images"]; n = len(pages)
        try:
            set_impl(model, "sdpa")                            # PASS 1: cheap prefill, no T*T attention
            enc = P._coarse_content(proc, model, pages, page_tokens=page_tokens, target_total=target_total)
            ids = enc["input_ids"][0].tolist(); runs = C1.image_token_runs(ids, img_tok); n_ctx = len(ids)
            assert len(runs) == n, f"runs {len(runs)} != pages {n}"
            with torch.no_grad():
                o = model(**enc, use_cache=True, output_attentions=False); past = o.past_key_values; del o, enc
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); noom += 1; print(f"  {d['doc_name'][:24]} prefill-OOM skip", flush=True); continue
        set_impl(model, "eager")                               # PASS 2: eager query forward -> attention weights
        cap["runs"] = runs
        for qi, qq in enumerate(d["queries"]):
            q_ids = proc.tokenizer.encode("\n\nQuestion: " + qq["question"], add_special_tokens=False)
            cap["scores"] = {}; cap["mode"] = "qt"
            try:
                with torch.no_grad():
                    oq = model(input_ids=torch.tensor([q_ids], device=model.device),
                               past_key_values=past, use_cache=True, output_attentions=True)
                del oq
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); cap["mode"] = "off"; past.crop(n_ctx); continue
            cap["mode"] = "off"; past.crop(n_ctx)              # undo in-place question append
            if not cap["scores"]:
                continue
            S = torch.cat([cap["scores"][li] for li in sorted(cap["scores"])], dim=0)   # (nL*nH, n_pages)
            Hn = S.shape[0]
            rows.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "n_pages": n,
                         "gold": qq["gold_page_indices"], "S": S.half().tolist()})
        del past; cap["scores"] = {}; torch.cuda.empty_cache()
        nok += 1
        print(f"  {d['cell']}/{d['doc_name'][:20]:20s} n={n} q={len(d['queries'])} dumped", flush=True)
    for h in handles:
        h.remove()
    del model; torch.cuda.empty_cache()
    out = {"page_tokens": page_tokens, "target_total": target_total, "r": B.B_R, "n_feats": Hn, "n_layers": nL,
           "pin": pin_path, "two_pass": "sdpa-prefill+eager-query", "n_docs_ok": nok, "n_docs_oom": noom, "rows": rows}
    json.dump(out, open(out_path, "w"))
    print(f"[dump] wrote {out_path}: {len(rows)} q, {nok} docs ok, {noom} OOM, feats={Hn} ({time.time()-t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    print("=== DUMP 1/2: confirm-pin DEV-eval ===", flush=True)
    dump("research/paq_confirm_pin.json", "research/paqb_confirm_features.json")
    print(f"[driver] confirm done ({time.time()-t0:.0f}s)", flush=True)
    print("=== DUMP 2/2: external MP-DocVQA dev ===", flush=True)
    dump("research/paqb_ext_dev_pin.json", "research/paqb_ext_features.json")
    print(f"[driver] BOTH done ({time.time()-t0:.0f}s)", flush=True)
