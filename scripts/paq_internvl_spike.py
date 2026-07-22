#!/usr/bin/env python
"""paq_internvl_spike — Phase-0 feasibility spike for the InternVL3.5-8B cross-family full-method port.

Cheapest-decisive go/no-go on framing B (reader-own selection + reversible 4D restricted-attention masked decode)
BEFORE committing to the full port. Identity-audit-first discipline (mirrors paqc_spike TEST A). Runs on ONE minimal
real input (1 page image + a short question); no MMLongBench pin needed.

Answers, on InternVL3.5-8B (text backbone = Qwen3ForCausalLM, standard 1-D RoPE, image_token_id 151671):
  T1 POSITIONS   explicit position_ids = arange(T) reproduces the model's default forward (argmax-identical last row).
  T2a MASK-ALLTRUE  prefill ctx [0,ctx_end) -> retained cache; an ALL-TRUE 4D additive mask over [context | causal
                    suffix] reproduces native generate(do_sample=False) token-for-token  => the 4D mask is HONORED
                    and positions are correct (the whole restricted-decode mechanism is viable).
  T2b MASK-GATES    a RESTRICTIVE 4D mask (block ALL image-context columns) CHANGES the decoded tokens => the mask is
                    actually applied, not silently ignored.
  T3 PREVIEW     eager hooks on the language-model self-attn fire (n_layers>0) and expose a non-degenerate
                    question->context per-token attention score over [0,ctx_end)  => reader-own selection is feasible.

GATE: T1 & T2a & T2b & T3 all PASS -> framing B is FEASIBLE; proceed to the full port. Any FAIL -> STOP + escalate.

No GPU lock is taken by paqc's machinery here; this script self-manages BASED/.haste_gpu.lock. Read-only wrt the
paper + sealed pin. Cached weights -> offline.
"""
from __future__ import annotations
import json, os, socket, sys, time

# ── force IPv4 (broken IPv6 hangs Python on this host) + offline (cached weights) ──
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, *a, **k):
    return [r for r in _orig_getaddrinfo(host, *a, **k) if r[0] == socket.AF_INET] or _orig_getaddrinfo(host, *a, **k)
socket.getaddrinfo = _ipv4_getaddrinfo
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paq as P  # for _find_decoder_attn

MID = "OpenGVLab/InternVL3_5-8B-HF"
IMG = "data/mmlongbench/mmlb_image/infoseek/oven_04953565.jpg"
LOCK = ".haste_gpu.lock"
OUT = "research/paq_internvl_spike.json"
MAX_NEW = 20


def _add_mask(allowed_bool, dtype, device):
    import torch
    neg = torch.finfo(dtype).min
    return torch.where(allowed_bool, torch.zeros((), dtype=dtype, device=device),
                       torch.full((), neg, dtype=dtype, device=device))


def image_token_runs(ids, img_tok):
    runs, s = [], None
    for i, t in enumerate(ids):
        if t == img_tok and s is None:
            s = i
        elif t != img_tok and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(ids)))
    return runs


def main():
    import torch
    from transformers import InternVLForConditionalGeneration, AutoProcessor

    made = not os.path.exists(LOCK)
    if made:
        open(LOCK, "w").write(f"paq_internvl_spike {os.getpid()} {time.time()}\n")
    res = {"reader": MID, "image": IMG, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        assert os.path.exists(IMG), f"probe image missing: {IMG}"
        proc = AutoProcessor.from_pretrained(MID, use_fast=True)
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        t0 = time.time()
        model = InternVLForConditionalGeneration.from_pretrained(
            MID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        img_tok = model.config.image_token_id
        res["load_s"] = round(time.time() - t0, 1)
        res["image_token_id"] = img_tok
        res["n_layers_attn"] = len(P._find_decoder_attn(model))
        print(f"[load] {MID} in {res['load_s']}s | img_tok={img_tok} | attn layers={res['n_layers_attn']} | "
              f"weights peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)

        messages = [{"role": "user", "content": [
            {"type": "image", "url": IMG},
            {"type": "text", "text": "Describe what is shown in this image in one sentence."}]}]
        inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        ids = inputs["input_ids"][0].tolist()
        Tlen = len(ids)
        runs = image_token_runs(ids, img_tok)
        assert runs, "no image-token run found — chat-template/image wiring wrong"
        ctx_end = runs[-1][1]
        S = Tlen - ctx_end
        res["T"] = Tlen; res["ctx_end"] = ctx_end; res["suffix_len"] = S
        res["n_image_runs"] = len(runs); res["n_image_tokens"] = sum(e - s for s, e in runs)
        res["pixel_values_shape"] = list(inputs["pixel_values"].shape) if "pixel_values" in inputs else None
        print(f"[input] T={Tlen} ctx_end={ctx_end} suffix={S} img_runs={len(runs)} "
              f"img_tokens={res['n_image_tokens']} pv={res['pixel_values_shape']}", flush=True)
        assert S > 0, "no suffix after last image run — pick an input with trailing question text"

        pos_full = torch.arange(Tlen, device=model.device).view(1, Tlen)

        # ── T1: explicit arange positions == model default ──
        with torch.no_grad():
            o_def = model(**inputs, use_cache=False).logits[0, -1].float()
            o_ar = model(input_ids=inputs["input_ids"], pixel_values=inputs.get("pixel_values"),
                         attention_mask=inputs.get("attention_mask"), position_ids=pos_full,
                         image_sizes=inputs.get("image_sizes"), use_cache=False).logits[0, -1].float()
        t1 = int(o_def.argmax()) == int(o_ar.argmax())
        res["T1_positions_arange_eq_default"] = bool(t1)
        print(f"[T1] positions arange==default: {t1} (argmax def={int(o_def.argmax())} ar={int(o_ar.argmax())})", flush=True)

        # ── native greedy reference ──
        with torch.no_grad():
            gv = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                                pad_token_id=proc.tokenizer.pad_token_id)
        native = gv[0, Tlen:].tolist()
        res["native_text"] = proc.decode(native, skip_special_tokens=True)[:160]

        # ── prefill context [0,ctx_end) with the images -> retained cache ──
        def prefill():
            with torch.no_grad():
                out = model(input_ids=inputs["input_ids"][:, :ctx_end],
                            pixel_values=inputs.get("pixel_values"),
                            image_sizes=inputs.get("image_sizes"),
                            position_ids=pos_full[:, :ctx_end], attention_mask=None,
                            use_cache=True, logits_to_keep=1)
            return out.past_key_values

        eos = set()
        gc = model.generation_config.eos_token_id
        if gc is not None:
            eos = set(gc) if isinstance(gc, (list, tuple)) else {int(gc)}

        def masked_decode(allowed_ctx, max_new=MAX_NEW):
            """restricted greedy decode over the retained cache with a custom 4D additive mask; 1-D positions."""
            past = prefill()
            try:
                allowed_t = torch.tensor(allowed_ctx, dtype=torch.bool, device=model.device)  # (ctx_end,)
                suffix_ids = inputs["input_ids"][:, ctx_end:]
                suffix_pos = pos_full[:, ctx_end:]
                ctx_block = allowed_t.view(1, 1, 1, ctx_end).expand(1, 1, S, ctx_end)
                causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=model.device)).view(1, 1, S, S)
                allow4d = torch.cat([ctx_block, causal], dim=-1)
                mask = _add_mask(allow4d, model.dtype, model.device)
                with torch.no_grad():
                    out = model(input_ids=suffix_ids, position_ids=suffix_pos, attention_mask=mask,
                                past_key_values=past, use_cache=True)
                tok = int(out.logits[0, -1].float().argmax())
                gen = [tok]
                cur = ctx_end + S
                npos = int(pos_full[0, ctx_end + S - 1]) + 1
                while len(gen) < max_new and tok not in eos:
                    kv = cur + 1
                    tail = torch.ones(kv - ctx_end, dtype=torch.bool, device=model.device)
                    row = torch.cat([allowed_t, tail]).view(1, 1, 1, kv)
                    m1 = _add_mask(row, model.dtype, model.device)
                    with torch.no_grad():
                        out = model(input_ids=torch.tensor([[tok]], device=model.device),
                                    position_ids=torch.tensor([[npos]], device=model.device),
                                    attention_mask=m1, past_key_values=past, use_cache=True)
                    tok = int(out.logits[0, -1].float().argmax()); gen.append(tok); cur += 1; npos += 1
                return gen
            finally:
                past.crop(ctx_end)

        # ── T2a: all-true mask == native ──
        gen_all = masked_decode([True] * ctx_end)
        t2a = gen_all == native[:len(gen_all)]
        res["T2a_alltrue_eq_native"] = bool(t2a)
        res["alltrue_text"] = proc.decode(gen_all, skip_special_tokens=True)[:160]
        print(f"[T2a] all-true 4D mask == native: {t2a}\n      native={res['native_text']!r}\n"
              f"      alltrue={res['alltrue_text']!r}", flush=True)

        # ── T2b: restrictive mask (block ALL image-context columns) CHANGES output ──
        img_pos = set()
        for s, e in runs:
            img_pos.update(range(s, e))
        allowed_restrict = [i not in img_pos for i in range(ctx_end)]  # allow non-image ctx only
        gen_restrict = masked_decode(allowed_restrict)
        t2b = gen_restrict != native[:len(gen_restrict)]
        res["T2b_restrict_changes_output"] = bool(t2b)
        res["restrict_text"] = proc.decode(gen_restrict, skip_special_tokens=True)[:160]
        res["n_allowed_restrict"] = int(sum(allowed_restrict))
        print(f"[T2b] restrictive mask (blocked {len(img_pos)} img cols, kept {res['n_allowed_restrict']}) "
              f"changes output: {t2b}\n      restrict={res['restrict_text']!r}", flush=True)

        # ── T3: attention preview hooks fire + non-degenerate scores ──
        mods = P._find_decoder_attn(model)
        cap = {"acc": None, "n": 0}

        def mk():
            def hook(module, inp, out):
                a = None
                for o in (out if isinstance(out, (tuple, list)) else (out,)):
                    if torch.is_tensor(o) and o.dim() == 4:
                        a = o; break
                if a is None:
                    return
                s = a[0].float().mean(dim=0).mean(dim=0)[:ctx_end].cpu()  # v0 reduction
                cap["acc"] = s if cap["acc"] is None else cap["acc"] + s
                cap["n"] += 1
            return hook

        past = prefill()
        model.set_attn_implementation("eager")
        handles = [m.register_forward_hook(mk()) for _, m in mods]
        try:
            q_ids = proc.tokenizer.encode("\n\nQuestion: Describe the image.", add_special_tokens=False)
            qpos = torch.arange(ctx_end, ctx_end + len(q_ids), device=model.device).view(1, len(q_ids))
            with torch.no_grad():
                model(input_ids=torch.tensor([q_ids], device=model.device), position_ids=qpos,
                      attention_mask=None, past_key_values=past, use_cache=True)
        finally:
            for h in handles:
                h.remove()
            past.crop(ctx_end)
            model.set_attn_implementation("sdpa")
        scores = (cap["acc"] / cap["n"]).tolist() if (cap["acc"] is not None and cap["n"]) else []
        import statistics as st
        nondeg = bool(scores) and (max(scores) - min(scores) > 1e-6) and (st.pstdev(scores) > 0)
        t3 = cap["n"] == len(mods) and len(mods) > 0 and len(scores) == ctx_end and nondeg
        res["T3_preview_hooks_fired"] = cap["n"]
        res["T3_n_attn_layers"] = len(mods)
        res["T3_score_len"] = len(scores)
        res["T3_score_stats"] = ({"min": round(min(scores), 6), "max": round(max(scores), 6),
                                  "stdev": round(st.pstdev(scores), 6)} if scores else None)
        res["T3_preview_ok"] = bool(t3)
        print(f"[T3] preview hooks fired {cap['n']}/{len(mods)} layers | score_len={len(scores)}/{ctx_end} | "
              f"stats={res['T3_score_stats']} | ok={t3}", flush=True)

        gate = bool(t1 and t2a and t2b and t3)
        res["GATE_framing_B_feasible"] = gate
        res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        json.dump(res, open(OUT, "w"), indent=2)
        print("=" * 90)
        print(f"GATE framing-B feasible on InternVL3.5-8B: {gate}  "
              f"(T1={t1} T2a={t2a} T2b={t2b} T3={t3}) peak={res['peak_gib']}GiB")
        print(f"[written] {OUT}")
        del model; torch.cuda.empty_cache()
        return 0 if gate else 2
    finally:
        if made and os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == "__main__":
    sys.exit(main())
