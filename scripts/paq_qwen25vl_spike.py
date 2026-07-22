#!/usr/bin/env python
"""paq_qwen25vl_spike — Phase-0 feasibility for the Qwen2.5-VL-7B same-lineage second reader.

Qwen2.5-VL-7B is M-RoPE Qwen-VL family (get_rope_index, image_token 151655, 14x2=28px/token, ctx 128K) — the
SAME machinery paqc_spike was built for. This spike REUSES paqc_spike's M-RoPE primitives DIRECTLY with a
Qwen2.5-VL model to confirm they work as-is (so the full-loop harness = just a loader swap + the hardened
verdict/gate copied from paq_internvl_reader). Runs at the 8B's native budget (no reduced-context confound).

Tests on a real pin doc:
  T1 positions  paqc_spike.full_positions (get_rope_index) returns (3,1,T) and a forward with it == default forward.
  T2a all-true  paqc_spike.restricted_decode with [True]*ctx_end == native generate (token-for-token) -> mask honored.
  T2b restrict  blocking all image cols changes output -> mask gates.
  T3 preview    paqc_spike.preview_tok_scores(v0) hooks fire + non-degenerate.
GATE: all pass -> paqc_spike M-RoPE works on Qwen2.5-VL; build the full-loop harness. Any fail -> STOP + escalate.
"""
from __future__ import annotations
import json, os, socket, sys, time

_orig = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import paqc_spike as C
import paq as P

MID = "Qwen/Qwen2.5-VL-7B-Instruct"
LOCK = ".haste_gpu.lock"
OUT = "research/paq_qwen25vl_spike.json"
MAX_NEW = 20


def load_qwen25(mid=MID):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(mid, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    assert hasattr(model.model, "get_rope_index"), "no get_rope_index"
    return model, proc


def main():
    import torch
    docs = [d for d in json.load(open(P.CONFIRM_PIN))["docs"] if d["cell"] == "mmlongdoc"]
    # a small-ish doc for a cheap probe
    doc = sorted(docs, key=lambda d: d["n_pages"])[0]
    made = not os.path.exists(LOCK)
    if made:
        open(LOCK, "w").write(f"paq_qwen25vl_spike {os.getpid()} {time.time()}\n")
    res = {"reader": MID, "doc": doc["doc_name"], "n_pages": doc["n_pages"]}
    try:
        t0 = time.time()
        model, proc = load_qwen25()
        img_tok = model.config.image_token_id
        eset = C.eos_ids(model)
        res["load_s"] = round(time.time() - t0, 1)
        res["image_token_id"] = img_tok
        print(f"[load] {MID} in {res['load_s']}s img_tok={img_tok} weights={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)

        q = doc["queries"][0]
        item = C._item_for_query(doc, q)
        inputs, _ = C.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
        ids = inputs["input_ids"][0].tolist()
        runs = C1.image_token_runs(ids, img_tok)
        ctx_end = runs[-1][1]; T = len(ids)
        res.update({"T": T, "ctx_end": ctx_end, "n_runs": len(runs),
                    "n_image_tokens": sum(e - s for s, e in runs)})
        print(f"[input] T={T} ctx_end={ctx_end} runs={len(runs)} img_tok={res['n_image_tokens']}", flush=True)

        # T1: full_positions (get_rope_index) shape + a forward matches default
        fp = C.full_positions(model, inputs, img_tok)
        res["full_pos_shape"] = list(fp.shape)
        with torch.no_grad():
            o_def = model(**inputs, use_cache=False).logits[0, -1].float()
            o_fp = model(input_ids=inputs["input_ids"], pixel_values=inputs.get("pixel_values"),
                         image_grid_thw=inputs.get("image_grid_thw"), attention_mask=inputs.get("attention_mask"),
                         position_ids=fp, use_cache=False).logits[0, -1].float()
        t1 = (fp.shape[0] == 3) and (int(o_def.argmax()) == int(o_fp.argmax()))
        res["T1_positions_ok"] = bool(t1)
        print(f"[T1] full_pos shape={list(fp.shape)} argmax def={int(o_def.argmax())} fp={int(o_fp.argmax())} ok={t1}", flush=True)

        # native reference
        with torch.no_grad():
            gv = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                                pad_token_id=proc.tokenizer.pad_token_id)
        native = gv[0, T:].tolist()
        res["native_text"] = proc.decode(native, skip_special_tokens=True)[:150]

        # T2a: all-true restricted decode == native (paqc_spike M-RoPE path, unchanged)
        past = C.prefill_context(model, inputs, fp, ctx_end)
        out_all = C.restricted_decode(model, proc, inputs, past, fp, ctx_end, [True] * ctx_end, eset, MAX_NEW)
        del past; torch.cuda.empty_cache()
        t2a = out_all["gen_ids"] == native[:len(out_all["gen_ids"])]
        res["T2a_alltrue_eq_native"] = bool(t2a); res["alltrue_text"] = out_all["text"][:150]
        print(f"[T2a] all-true==native: {t2a}\n   native ={res['native_text']!r}\n   alltrue={res['alltrue_text']!r}", flush=True)

        # T2b: restrictive mask (block all image cols) changes output
        img_pos = set()
        for s, e in runs:
            img_pos.update(range(s, e))
        allowed_restrict = [i not in img_pos for i in range(ctx_end)]
        past = C.prefill_context(model, inputs, fp, ctx_end)
        out_r = C.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed_restrict, eset, MAX_NEW)
        del past; torch.cuda.empty_cache()
        t2b = out_r["gen_ids"] != native[:len(out_r["gen_ids"])]
        res["T2b_restrict_changes"] = bool(t2b); res["restrict_text"] = out_r["text"][:150]
        print(f"[T2b] restrict changes output: {t2b}  restrict={res['restrict_text']!r}", flush=True)

        # T3: preview hooks fire + non-degenerate (paqc_spike.preview_tok_scores, v0)
        past = C.prefill_context(model, inputs, fp, ctx_end)
        scores = C.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
        del past; torch.cuda.empty_cache()
        import statistics as st
        nondeg = bool(scores) and (max(scores) - min(scores) > 1e-6) and st.pstdev(scores) > 0
        t3 = len(scores) == ctx_end and nondeg
        res["T3_score_len"] = len(scores)
        res["T3_stats"] = {"min": round(min(scores), 6), "max": round(max(scores), 6), "stdev": round(st.pstdev(scores), 6)} if scores else None
        res["T3_preview_ok"] = bool(t3)
        print(f"[T3] preview score_len={len(scores)}/{ctx_end} stats={res['T3_stats']} ok={t3}", flush=True)

        gate = bool(t1 and t2a and t2b and t3)
        res["GATE_paqc_spike_works_on_qwen25vl"] = gate
        res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        json.dump(res, open(OUT, "w"), indent=2)
        print("=" * 90)
        print(f"GATE (paqc_spike M-RoPE works on Qwen2.5-VL): {gate} (T1={t1} T2a={t2a} T2b={t2b} T3={t3}) peak={res['peak_gib']}GiB")
        print(f"[written] {OUT}")
        del model; torch.cuda.empty_cache()
        return 0 if gate else 2
    finally:
        if made and os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == "__main__":
    sys.exit(main())
