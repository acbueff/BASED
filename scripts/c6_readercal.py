#!/usr/bin/env python
"""c6_readercal — C6 READER-CALIBRATION adapter (the chosen method): transfer SHORT-context competence to the
LONG-context+distractor setting, on the lossy MM-NIAH reasoning-text cell.

DOCTRINE: methods paper, NO boundary. Defined baseline family C6 must beat = {vanilla frozen reader @full-ctx,
naive supervised LoRA-FT @long-ctx}. Full = the 0.20 wall; oracle (0.60) = ceiling; retrieval OUTSIDE (C6 keeps
ALL tokens — no selection, no coverage/retrieval dependency, so kills #1/#2/#3 don't apply).

CELL: reasoning-text (LOSSY full 0.73@8K->0.20@128K; reader-competent oracle 0.60; non-lexical). TRAIN/TEST
split by instance id (seed 0) -> HELD-OUT generalization (not benchmark-memorization: eval questions/needles
unseen in train).

METHOD (C6-distill): LoRA adapter trained on TRAIN long-context instances with
    loss = CE(gold | long-ctx, adapter)  +  lambda * KL( student_long || teacher_short )  on answer tokens,
where teacher_short = FROZEN base on the SHORT (needle-only) context (competent), student_long = adapter on
the FULL context. The KL "calibrates" the diluted long-context answer distribution toward the clean short one.
ABLATION / baseline-to-beat: C6-supervised (lambda=0, CE only = naive long-ctx FT). Win = C6-distill beats
BOTH vanilla-full AND C6-supervised on held-out, LB95>0.

Text-only cheap-kill first (bounds memory; needles are text); multimodal if it clears.

Usage: `--selftest` | `--smoke` (few train steps + few eval) | `--run [--lambda 1.0 --steps N]` | `--score F`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import socket
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import mmlb_scoring

DATA = "data/mmlongbench/mmlb_data/NIAH"
OUT = "research/c6_readercal_results.jsonl"
CKPT = "data/sft_runs/c6_readercal"
TRAIN_LEN = "32K"      # train context length (memory-feasible w/ logits_to_keep); eval at 64K+128K (generalize)
EVAL_LENS = ("64K", "128K")


def files():
    out = {}
    for L in ("K8", "K32", "K64", "K128"):
        g = glob.glob(os.path.join(DATA, f"reasoning-text_test_{L}_dep*.jsonl"))
        if g:
            out[{"K8": "8K", "K32": "32K", "K64": "64K", "K128": "128K"}[L]] = os.path.basename(g[0])
    return out


# ── PURE (CPU-selftestable) ──
def split_ids(all_ids: List[str], n_test: int, seed=0) -> Tuple[List[str], List[str]]:
    ids = sorted(all_ids); random.Random(seed).shuffle(ids)
    return ids[n_test:], ids[:n_test]     # (train, test)


def text_of(r, keep=None) -> str:
    ctxs = r["ctxs"] if keep is None else [r["ctxs"][i] for i in keep]
    return "\n\n".join(c["text"].replace("<image>", " ") for c in ctxs)


def needle_idx(r) -> List[int]:
    return [i for i, c in enumerate(r["ctxs"]) if any(p["text"].strip() in c["text"] for p in r["positive_ctxs"])]


def endpoint(per_arm: Dict[str, List[float]], method="c6_distill", family=("vanilla_full", "c6_supervised")):
    m = per_arm[method]
    fam = [f for f in family if f in per_arm and per_arm[f]]
    lbs = {f: K.paired_bootstrap_lb95(m, per_arm[f]) for f in fam}
    best = max(fam, key=lambda f: sum(per_arm[f]) / len(per_arm[f]))
    return {"method_acc": sum(m) / len(m),
            "family_accs": {f: sum(per_arm[f]) / len(per_arm[f]) for f in fam},
            "best_family": best, "vs_best": lbs[best],
            "min_lb95": min(lbs[f]["lb95"] for f in fam),
            "beat_family": min(lbs[f]["lb95"] for f in fam) > 0}


def selftest():
    tr, te = split_ids([f"id{i}" for i in range(10)], n_test=3, seed=0)
    assert len(tr) == 7 and len(te) == 3 and not set(tr) & set(te)
    assert split_ids([f"id{i}" for i in range(10)], 3, 0) == split_ids([f"id{i}" for i in range(10)], 3, 0)
    pa = {"c6_distill": [1, 1, 1, 1], "vanilla_full": [0, 0, 0, 0], "c6_supervised": [0, 0, 0, 0]}
    assert endpoint(pa)["beat_family"]
    pa2 = dict(pa); pa2["c6_supervised"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["beat_family"], "must not win when supervised-FT ties"
    print("c6_readercal selftest: OK (split disjoint+seeded, endpoint vs family)")


# ── GPU ──
def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def run(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"c6 {os.getpid()}\n"); made = True
    else:
        made = False
    try:
        _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        import torch.nn.functional as Fn
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        from peft import LoraConfig, get_peft_model
        proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True); tok = proc.tokenizer
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
        base.config.use_cache = False; base.gradient_checkpointing_enable()
        model = get_peft_model(base, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        lora_params = [p for n, p in model.named_parameters() if "lora_" in n]

        F = files()
        recs = {L: {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, f))} for L, f in F.items()}
        common = sorted(set.intersection(*[set(recs[L]) for L in F]))
        n_test = 3 if args.smoke else 40
        train_ids, test_ids = split_ids(common, n_test)
        if args.smoke:
            train_ids = train_ids[:4]

        SYS_PREFIX = N.SYS

        def build_ids(ctx_text, question, answer=None):
            user = N.USER_TPL.format(context=ctx_text, question=question)
            msg = [{"role": "user", "content": [{"type": "text", "text": user}]},
                   {"role": "assistant", "content": [{"type": "text", "text": SYS_PREFIX + (" " + str(answer) if answer is not None else "")}]}]
            enc = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=False,
                                           continue_final_message=(answer is None), return_dict=True, return_tensors="pt")
            return enc["input_ids"].to(model.device)

        def answer_span_len(answer):
            return len(tok.encode(" " + str(answer), add_special_tokens=False))

        def train():
            opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
            model.train()
            steps = args.steps
            order = train_ids * (steps // max(1, len(train_ids)) + 1)
            for step in range(steps):
                _id = order[step]
                r = recs[TRAIN_LEN][_id]
                ans = r["answer"][0] if isinstance(r["answer"], list) else r["answer"]
                long_ids = build_ids(text_of(r), r["question"], ans)
                alen = max(1, answer_span_len(ans))
                tgt = long_ids[:, -alen:]                                    # the answer tokens
                # logits_to_keep=alen+1 -> only the answer-span logits (avoid 38GB full-vocab logits @32K)
                s_logits = model(input_ids=long_ids, logits_to_keep=alen + 1).logits[:, :-1].float()  # (1, alen, V)
                loss = Fn.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), tgt.reshape(-1))
                if args.lam > 0:
                    short_ids = build_ids(text_of(r, needle_idx(r)) or r["ctxs"][0]["text"], r["question"], ans)
                    with torch.no_grad():
                        model.disable_adapter_layers()
                        t_logits = model(input_ids=short_ids, logits_to_keep=alen + 1).logits[:, :-1].float()
                        model.enable_adapter_layers()
                    if s_logits.shape[1] == t_logits.shape[1]:
                        kl = Fn.kl_div(Fn.log_softmax(s_logits, -1), Fn.softmax(t_logits, -1), reduction="batchmean")
                        loss = loss + args.lam * kl
                loss.backward(); opt.step(); opt.zero_grad()
                if step % max(1, steps // 6) == 0:
                    print(f"  [train] step {step}/{steps} loss={float(loss.detach()):.3f}", flush=True)

        @torch.no_grad()
        def answer(ctx_text, question, adapter):
            model.eval()
            (model.enable_adapter_layers if adapter else model.disable_adapter_layers)()
            ids = build_ids(ctx_text, question)
            model.config.use_cache = True
            out = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
            model.config.use_cache = False
            if adapter:
                model.enable_adapter_layers()
            return tok.decode(out[0, ids.size(1):], skip_special_tokens=True)

        def score_reason(raw, ans):
            a = ans if isinstance(ans, list) else [ans]
            return mmlb_scoring.score_vrag(raw, [str(x) for x in a])

        # ---- eval vanilla_full (adapter off) BEFORE training on the held-out test ----
        out_f = open(OUT, "w")
        rows = []
        # train the adapter (c6). For the smoke we still train a few steps.
        print(f"[c6] training on {len(set(train_ids))} train ids x {args.steps} steps (lambda={args.lam}) ...", flush=True)
        train()
        # ---- held-out eval: vanilla_full (adapter off) vs c6 (adapter on) vs oracle ----
        for _id in test_ids:
            for L in (EVAL_LENS if not args.smoke else ("128K",)):
                r = recs[L][_id]; ans = r["answer"]
                rec = {"uid": f"c6_{L}_{_id}", "length_bucket": L, "answer": ans, "arms": {}}
                try:
                    rec["arms"]["vanilla_full"] = score_reason(answer(text_of(r), r["question"], adapter=False), ans)
                    tag = "c6_distill" if args.lam > 0 else "c6_supervised"
                    rec["arms"][tag] = score_reason(answer(text_of(r), r["question"], adapter=True), ans)
                    rec["arms"]["oracle"] = score_reason(answer(text_of(r, needle_idx(r)) or r["ctxs"][0]["text"], r["question"], adapter=False), ans)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
                out_f.write(json.dumps(rec) + "\n"); out_f.flush(); rows.append(rec)
                a = rec["arms"]
                print(f"  [eval] {rec['uid'][:22]:22s} {a}", flush=True)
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
            if s is not None:
                pa[arm].append(s)
    method = "c6_distill" if "c6_distill" in pa else "c6_supervised"
    fam = ("vanilla_full",) if method == "c6_supervised" else ("vanilla_full", "c6_supervised")
    ep = endpoint(dict(pa), method=method, family=fam) if pa.get(method) else {}
    per_cell = {}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for arm, s in r["arms"].items():
            if s is not None:
                by[r["length_bucket"]][arm].append(s)
    for L in by:
        for arm, v in by[L].items():
            per_cell[f"{L}/{arm}"] = round(st.mean(v), 3)
    verdict = "C6_BEATS_FAMILY" if ep.get("beat_family") else "NO_WIN"
    summary = {"n": len(rows), "method": method, "verdict": verdict, "endpoint": ep, "per_cell": per_cell,
               "note": "text-only reasoning-text cheap-kill; WIN -> add c6_supervised ablation + multimodal + "
                       "cross-family + n>=500; else rescope/next per doctrine (NO boundary)"}
    json.dump(summary, open("research/c6_readercal_verdict.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="KL-distillation weight (0 = supervised ablation)")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        run(args); return
    ap.error("pass --selftest | --smoke | --run | --score FILE")


if __name__ == "__main__":
    main()
