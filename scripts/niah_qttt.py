#!/usr/bin/env python
"""niah_qttt — C3 qTTT (per-instance LoRA test-time training) cheap-kill on the LOSSY MM-NIAH counting cell.

DOCTRINE: methods paper, NO boundary. If qTTT loses the panel -> rescope to a defined baseline family OR next
idea (C6 reader-cal / C4 audio / C1-rescope). This is the funded last-shortlist-method cheap-kill.

WHY counting (not mmlongdoc): counting is the LOSSY cell (full 0.11 @128K vs oracle 0.87) — real reader
headroom for adaptation. mmlongdoc is NOT lossy (+0.06). qTTT reads from FULL context (no coverage loss), so
it can beat retrieval on the dispersed count>=3 items where fixed-budget retrieval undercounts.

MECHANISM (text-only cheap-kill first; multimodal if it clears): per instance, attach a FRESH LoRA (r=16, LLM
q/k/v/o+mlp, base frozen), train next-token LM loss on the TEXT haystack in W-token windows for N epochs, then
answer the count from the FULL text haystack with the adapted weights. Reset LoRA each instance.

ARMS: qttt / full(text) / bm25-retrieval@budget / oracle(needles). GATE (methods win): LB95(qttt - max(full,
bm25)) > 0, paired bootstrap. Report per-length. If win -> scale to multimodal + cross-family review + n>=500.

Usage: `--selftest` | `--smoke K` | `--run [--epochs N --window W --lora-r R]` | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import mmlb_scoring

OUT = "research/niah_qttt_results.jsonl"


# ── PURE (CPU-selftestable) ──
def windows(ids: List[int], w: int) -> List[List[int]]:
    return [ids[i:i + w] for i in range(0, len(ids), w)] or [[]]


def endpoint(per_arm: Dict[str, List[float]], method="qttt", panel=("full", "bm25")) -> Dict:
    m = per_arm[method]
    present = [p for p in panel if p in per_arm and per_arm[p]]
    lbs = {p: K.paired_bootstrap_lb95(m, per_arm[p]) for p in present}
    best = max(present, key=lambda p: sum(per_arm[p]) / len(per_arm[p]))
    return {"qttt_acc": sum(m) / len(m),
            "panel_accs": {p: sum(per_arm[p]) / len(per_arm[p]) for p in present},
            "best_panel": best, "vs_best": lbs[best],
            "min_lb95": min(lbs[p]["lb95"] for p in present),
            "WIN": min(lbs[p]["lb95"] for p in present) > 0}


def selftest():
    assert windows([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert windows([], 4) == [[]]
    pa = {"qttt": [1, 1, 1, 1], "full": [0, 0, 0, 0], "bm25": [0, 0, 0, 0]}
    assert endpoint(pa)["WIN"]
    pa2 = dict(pa); pa2["bm25"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["WIN"], "must not win when bm25 ties"
    print("niah_qttt selftest: OK (windows, endpoint WIN/lose)")


# ── GPU ──
def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def text_haystack(r) -> str:
    """The haystack as TEXT only (drop <image> markers; needles are text)."""
    return "\n\n".join(c["text"].replace("<image>", " ") for c in r["ctxs"])


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"niah_qttt {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        from peft import LoraConfig, get_peft_model
        proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
        tok = proc.tokenizer
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"],
                              task_type="CAUSAL_LM")
        model = get_peft_model(base, lora_cfg)
        lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
        init_state = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}

        def reset_lora():
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if "lora_" in n:
                        if n.endswith("lora_B.default.weight") or ".lora_B." in n:
                            p.zero_()
                        else:
                            p.copy_(init_state[n])

        def read(text_ctx, question):
            """Answer the count from a text context with current weights (no cache during train mode toggled)."""
            model.eval()
            msg = [{"role": "user", "content": [{"type": "text", "text": N.USER_TPL.format(context=text_ctx, question=question)}]},
                   {"role": "assistant", "content": [{"type": "text", "text": N.SYS}]}]
            enc = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=False,
                                           continue_final_message=True, return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model.config.use_cache = True
                out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
                model.config.use_cache = False
            return tok.decode(out[0, enc["input_ids"].size(1):], skip_special_tokens=True)

        def ttt(text_ctx):
            """Per-instance LoRA-TTT: next-token LM loss on text windows, N epochs."""
            reset_lora()
            model.train()
            opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
            ids = tok.encode(text_ctx, add_special_tokens=False)
            wins = [w for w in windows(ids, args.window) if len(w) >= 8]
            traj = []
            for ep in range(args.epochs):
                random.Random(ep).shuffle(wins)
                ep_losses = []
                for w in wins:
                    x = torch.tensor([w], device=model.device)
                    loss = model(input_ids=x, labels=x).loss
                    loss.backward(); opt.step(); opt.zero_grad()
                    ep_losses.append(float(loss.detach()))
                traj.append(round(sum(ep_losses) / len(ep_losses), 3))
            return traj[-1], traj

        pin = json.load(open(N.PIN)); items = pin["items"]
        if args.smoke:
            by = {}
            for it in items:
                by.setdefault(it["length_bucket"], []).append(it)
            items = sum(([by[L][i] for i in range(min(args.smoke, len(by[L])))] for L in N.FILES), [])
        out_f = open(OUT, "w")
        for it in items:
            r = N._load_raw(it["length_bucket"], it["orig_id"])
            ctxs = r["ctxs"]
            full_text = text_haystack(r)
            needle = [i for i, c in enumerate(ctxs) if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]
            oracle_text = "\n\n".join(ctxs[i]["text"].replace("<image>", " ") for i in needle) or ctxs[0]["text"]
            bm = N.bm25_scores(ctxs, it["question"]); order = sorted(range(len(ctxs)), key=lambda i: -bm[i])
            b_tok = max(1, N.token_len(ctxs, needle))
            ret_keep = N.fill_to_budget(order, ctxs, b_tok)
            ret_text = "\n\n".join(ctxs[i]["text"].replace("<image>", " ") for i in sorted(ret_keep))
            rec = {"uid": it["uid"], "length_bucket": it["length_bucket"], "answer": it["answer"],
                   "n_needles": len(needle), "arms": {}}
            try:
                # baselines (no TTT): reset LoRA to identity so base behavior
                reset_lora()
                rec["arms"]["full"] = mmlb_scoring.score_count(read(full_text, it["question"]), it["answer"])
                rec["arms"]["bm25"] = mmlb_scoring.score_count(read(ret_text, it["question"]), it["answer"])
                rec["arms"]["oracle"] = mmlb_scoring.score_count(read(oracle_text, it["question"]), it["answer"])
                # qTTT: train on full text, answer from full text
                tr_loss, traj = ttt(full_text)
                rec["arms"]["qttt"] = mmlb_scoring.score_count(read(full_text, it["question"]), it["answer"])
                rec["train_loss"] = round(tr_loss, 3); rec["loss_traj"] = traj
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  {it['uid'][:24]} OOM-skip", flush=True); continue
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            a = rec["arms"]
            print(f"  {it['uid'][:24]:24s} qttt={a['qttt']} full={a['full']} bm25={a['bm25']} ora={a['oracle']} "
                  f"loss={rec.get('train_loss')} traj={rec.get('loss_traj')}", flush=True)
        out_f.close()
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def score_and_route(path=OUT):
    import collections, statistics as st
    rows = [json.loads(l) for l in open(path)]
    pa = collections.defaultdict(list)
    for r in rows:
        for arm, s in r["arms"].items():
            pa[arm].append(s)
    ep = endpoint(dict(pa))
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, s in r["arms"].items():
            by[r["length_bucket"]][arm].append(s)
    per_cell = {f"{L}/{arm}": round(st.mean(v), 3) for L in by for arm, v in by[L].items() if v}
    verdict = "QTTT_WINS" if ep["WIN"] else "NO_WIN_RESCOPE_OR_NEXT"
    summary = {"n": len(rows), "verdict": verdict, "endpoint": ep, "per_cell": per_cell,
               "note": "text-only cheap-kill; if WINS -> multimodal + cross-family + n>=500; if NO_WIN -> "
                       "rescope to a defined baseline family OR next idea (C6/C4/C1-rescope), NO boundary"}
    json.dump(summary, open("research/niah_qttt_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--window", type=int, default=3072)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        execute(args); return
    ap.error("pass --selftest | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
