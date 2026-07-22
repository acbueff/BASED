#!/usr/bin/env python
"""Teacher-forced identity audit on Qwen2.5-VL (paqc_spike.identity_audit criterion): is the all-true 4D-mask
path's argmax == native-causal argmax at every generated position (EAGER, same cache/positions)? If YES, the 4D
mask machinery is FAITHFUL and the token-for-token generate divergence (single_eq_vanilla=False on t480) is the
KNOWN benign generate is_causal-fastpath kernel artifact (documented in paqc_spike OUT_AUDIT criterion). If NO
(mask-specific argmax changes > 0), there is a real 4D-mask bug on Qwen2.5-VL -> STOP.
Uses the IN-RANGE build (build_full_inputs_q25, pre-resize) so ctx <= ~55K (not the 262K uncapped)."""
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1"); os.environ.setdefault("HF_HUB_DISABLE_XET","1")
sys.path.insert(0,"scripts")
import c1_selector as C1, paqc_spike as C, paq_internvl_reader as _  # noqa
import paq_qwen25vl_reader as R
import torch

LOCK=".haste_gpu.lock"
DOCS=["t480_ug_en","52b3137455e7ca4df65021a200aef724","measuringsuccessonfacebooktwitterlinkedin-160317142140_95"]
made=not os.path.exists(LOCK)
if made: open(LOCK,"w").write(f"tf_audit_q25 {os.getpid()} {time.time()}\n")
try:
    model,proc=R._load_reader_model()
    img_tok=model.config.image_token_id
    docs={d["doc_name"]:d for d in R._pin_docs()}
    total_mask_specific=0; rows=[]
    for nm in DOCS:
        d=docs[nm]; q=d["queries"][0]; item=C._item_for_query(d,q)
        inputs,_s=R.build_full_inputs_q25(proc,model,item,list(range(d["n_pages"])),d["target_tokens"])
        ids=inputs["input_ids"][0].tolist(); runs=C1.image_token_runs(ids,img_tok); ctx_end=runs[-1][1]
        T=inputs["input_ids"].shape[1]
        full_pos=C.full_positions(model,inputs,img_tok)
        with torch.no_grad():
            gv=model.generate(**inputs,max_new_tokens=32,do_sample=False,pad_token_id=proc.tokenizer.pad_token_id)
        van=gv[0,T:].tolist(); G=len(van)
        past=C.prefill_context(model,inputs,full_pos,ctx_end)
        model.set_attn_implementation("eager")
        try:
            lm,S,_=C._teacher_forced_logits(model,inputs,past,full_pos,ctx_end,van,use_4d_mask=True)
            lu,_,_=C._teacher_forced_logits(model,inputs,past,full_pos,ctx_end,van,use_4d_mask=False)
        finally:
            model.set_attn_implementation("sdpa"); del past; torch.cuda.empty_cache()
        n_ms=0; maxdiff=0.0
        for i in range(G):
            ml=lm[S-1+i]; ul=lu[S-1+i]
            if int(ml.argmax())!=int(ul.argmax()): n_ms+=1
            maxdiff=max(maxdiff,float((ml-ul).abs().max()))
        total_mask_specific+=n_ms
        rows.append({"doc":nm,"n_pages":d["n_pages"],"ctx_end":ctx_end,"G":G,"mask_specific_argmax_changes":n_ms,
                     "max_masked_vs_unmasked_logit_absdiff":round(maxdiff,4)})
        print(f"  [tf] {nm[:22]:22s} pages={d['n_pages']:3d} ctx={ctx_end:5d} G={G} mask_specific={n_ms} max|Δlogit|={maxdiff:.4f}",flush=True)
    del model; torch.cuda.empty_cache()
    verdict="MASK_FAITHFUL" if total_mask_specific==0 else "MASK_BUG"
    out={"verdict":verdict,"total_mask_specific_argmax_changes":total_mask_specific,"rows":rows,
         "criterion":"all-true 4D-mask argmax == native-causal argmax at every gen position (EAGER). 0 changes => "
                     "mask machinery faithful; single_eq_vanilla=False is the benign generate fastpath-kernel artifact."}
    json.dump(out,open("research/paq_qwen25vl_tf_audit.json","w"),indent=2)
    print("="*90); print(f"TEACHER-FORCED AUDIT: {verdict} (mask-specific argmax changes = {total_mask_specific})")
finally:
    if made and os.path.exists(LOCK): os.remove(LOCK)
