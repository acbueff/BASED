#!/usr/bin/env python
"""C1-TTT T-P01 — the REAL GPU runner (fenhabbanis, ml env, IPv4, hold .haste_gpu.lock).

Completes what T1a's `eval_c1_ttt.build_real_arms` deferred, using the CPU-tested modules verbatim
(c1_oolong_data loaders + official scorer, c1_panel select/read/readout, c1_ttt_arm recipe/controls,
c1_ttt_verdict ladder). Real models: Qwen3-8B reader (non-thinking panel readers + FLOP-matched thinking
eater), BAAI/bge-base-en-v1.5 dense, BAAI/bge-reranker-base cross-encoder. qTTT is the faithful §3.3
span-NTP / W_Q-only adaptation (see c1_ttt_arm + the qttt_arm() here).

STAGES (each independently runnable so the cheap ladder gates fire first, per ORCHESTRATION kill-cheapest):
  --stage panel    : run the 6 composed-panel arms on OOLONG -> PRE1 panel-ceiling number (forward-only).
  --stage qttt     : run qTTT-at-8B + oracle-span + wrong-query on OOLONG + qTTT on MuSiQue (needs REP first).
  --stage rep      : the LongBench-v2 replication gate (qTTT vs published 48.8@8B).

Frozen-meta pin is re-checked before any stage certifies output. GPU-gated by --i-hold-the-gpu-lock.
"""
from __future__ import annotations
import argparse, json, os, sys, time, socket

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, ".."))

# ── force IPv4 (fenhabbanis broken IPv6) ──
_orig_gai = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, *a, **k: (
    [x for x in _orig_gai(h, p, *a, **k) if x[0] == socket.AF_INET] or _orig_gai(h, p, *a, **k))

import c1_oolong_data as D
import c1_panel as P
import c1_ttt_arm as A
import c1_ttt_verdict as V

BASE_MODEL_ID = "Qwen/Qwen3-8B"
DENSE_ID = "BAAI/bge-base-en-v1.5"
RERANKER_ID = "BAAI/bge-reranker-base"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Models
# ══════════════════════════════════════════════════════════════════════════════

def load_reader(device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    return model, tok


def make_readers(model, tok, device="cuda"):
    """Return (read_fn, think_read_fn). read_fn: greedy non-thinking short answer. think_read_fn: Qwen3
    thinking mode with a FLOP-matched reasoning budget (T_think tokens), answer parsed after </think>."""
    import torch

    @torch.no_grad()
    def _gen(context, question, enable_thinking, max_new):
        user = f"{context}\n\n{question}"
        msgs = [{"role": "user", "content": user}]
        enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True,
                                      enable_thinking=enable_thinking)
        ids = enc["input_ids"].to(device); mask = enc["attention_mask"].to(device)
        out = model.generate(ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def read_fn(context, question):
        return _gen(context, question, enable_thinking=False, max_new=48)

    def think_read_fn(context, question, think_tokens):
        # FLOP-matched: allow up to T_think reasoning tokens + a short answer tail.
        txt = _gen(context, question, enable_thinking=True, max_new=int(think_tokens) + 48)
        # strip the reasoning trace if present; the scorer parses text after the last ':'
        if "</think>" in txt:
            txt = txt.split("</think>")[-1].strip()
        return txt

    return read_fn, think_read_fn


def make_scorers(model, tok, device="cuda"):
    """Return score_fn(query, passages, arm) for the SELECT arms: bm25 (pure), dense (bge), reranker
    (bge cross-encoder), ircot (bm25 proxy + reasoning handled in the read step)."""
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sbert = SentenceTransformer(DENSE_ID, device=device)
    rr_tok = AutoTokenizer.from_pretrained(RERANKER_ID)
    rr = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_ID, dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def dense_scores(query, passages):
        qe = sbert.encode([BGE_QUERY_INSTRUCTION + query], convert_to_tensor=True, normalize_embeddings=True)
        ce = sbert.encode(list(passages), convert_to_tensor=True, normalize_embeddings=True, batch_size=32)
        return torch.nn.functional.cosine_similarity(qe, ce).cpu().tolist()

    @torch.no_grad()
    def rerank_scores(query, passages):
        scores = []
        for i in range(0, len(passages), 16):
            batch = passages[i:i + 16]
            enc = rr_tok([query] * len(batch), batch, padding=True, truncation=True,
                         max_length=512, return_tensors="pt").to(device)
            logits = rr(**enc).logits.view(-1).float().cpu().tolist()
            scores.extend(logits)
        return scores

    def score_fn(query, passages, arm):
        if arm == "bm25" or arm == "ircot":
            return P.bm25_scores(query, passages)
        if arm == "dense":
            return dense_scores(query, passages)
        if arm == "reranker":
            return rerank_scores(query, passages)
        raise ValueError(arm)

    return score_fn


# ══════════════════════════════════════════════════════════════════════════════
# IRCoT — lightweight iterative retrieve-and-reason (generous budget)
# ══════════════════════════════════════════════════════════════════════════════

def run_ircot_arm(trials, score_fn, read_fn, gen_reason_fn, n_iter=3,
                  budget_chunks=P.DEFAULT_BUDGET_CHUNKS, chunk_chars=P.DEFAULT_CHUNK_CHARS):
    """IRCoT: alternate retrieve (bm25) and a one-sentence reasoning step that extends the query, for
    n_iter rounds, accumulating selected chunks, then answer from the union. gen_reason_fn(ctx_sel, q)->str."""
    recs = []
    for t in trials:
        passages = P.chunk_context(t["context"], chunk_chars)
        acc_q = t["question"]
        chosen = set()
        for _ in range(n_iter):
            scores = score_fn(acc_q, passages, "ircot")
            top = P.select_by_score(scores, budget_chunks)
            chosen.update(top)
            sel_text = "\n".join(passages[i] for i in sorted(chosen))
            thought = gen_reason_fn(sel_text, t["question"])
            acc_q = t["question"] + " " + thought
        sel_text = "\n".join(passages[i] for i in sorted(chosen))
        pred = read_fn(sel_text, t["question"])
        recs.append({"id": t.get("id"), "pred": pred, "selected": sorted(chosen), "arm": "ircot"})
    return recs


# ══════════════════════════════════════════════════════════════════════════════
# PANEL stage -> PRE1 panel-ceiling
# ══════════════════════════════════════════════════════════════════════════════

def run_panel_oolong(trials, model, tok, device):
    read_fn, think_read_fn = make_readers(model, tok, device)
    score_fn = make_scorers(model, tok, device)

    def gen_reason_fn(ctx_sel, q):
        import torch
        with torch.no_grad():
            msgs = [{"role": "user", "content": f"{ctx_sel}\n\nQuestion: {q}\nWrite ONE short sentence of "
                                                 f"reasoning about what else to look for (do not answer yet)."}]
            enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True, enable_thinking=False)
            ids = enc["input_ids"].to(device); mask = enc["attention_mask"].to(device)
            out = model.generate(ids, attention_mask=mask, max_new_tokens=48, do_sample=False,
                                 pad_token_id=(tok.pad_token_id or tok.eos_token_id))
            return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    means, per = {}, {}
    order = ["bm25", "dense", "reranker", "ircot", "full", "thinking"]
    for arm in order:
        t0 = time.time()
        if arm in ("bm25", "dense", "reranker"):
            recs = P.run_select_arm(trials, score_fn, read_fn, arm)
        elif arm == "ircot":
            recs = run_ircot_arm(trials, score_fn, read_fn, gen_reason_fn)
        elif arm == "full":
            recs = P.run_full_arm(trials, read_fn)
        elif arm == "thinking":
            recs = P.run_thinking_arm(trials, think_read_fn)   # T_think = 2*N*k = 8192
        m, pl = P.score_run(recs, trials, D.score_oolong)
        means[arm] = m
        per[arm] = pl
        log(f"  arm={arm:9s} mean={m:.4f}  ({time.time()-t0:.0f}s)  n={len(recs)}")
    return means, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["panel", "qttt", "rep"], required=True)
    ap.add_argument("--manifest", default="c1_ttt_drawn_ids.json")
    ap.add_argument("--n", type=int, default=None, help="cap items (smoke)")
    ap.add_argument("--i-hold-the-gpu-lock", action="store_true", required=False)
    ap.add_argument("--out", default="paper_results_c1_ttt_tp01_panel.json")
    args = ap.parse_args()

    ok, actual = V.check_meta_pin()
    if not ok:
        raise SystemExit(f"FROZEN META pin broken (sha256={actual}) — refusing to run.")
    if not args.i_hold_the_gpu_lock:
        raise SystemExit("--i-hold-the-gpu-lock required (hold .haste_gpu.lock; GPU is human-gated).")

    man = json.load(open(args.manifest))
    o_ids = man["oolong_synth_ids"]
    if args.n:
        o_ids = o_ids[:args.n]
    log(f"manifest: {len(o_ids)} OOLONG ids (min_ctx={man.get('min_ctx')}, max_ctx={man.get('max_ctx')})")

    o_trials, got_ids, stats = D.load_oolong_synth(
        pre_drawn_ids=[str(i) for i in o_ids], min_ctx=man.get("min_ctx", 1), max_ctx=man.get("max_ctx", 131072))
    log(f"loaded OOLONG n={len(o_trials)} (requested {len(o_ids)}) by_type={stats['by_answer_type']}")
    assert len(o_trials) == len(o_ids), "manifest/loader mismatch — item set not reproduced"

    import torch
    log(f"loading reader {BASE_MODEL_ID} ...")
    model, tok = load_reader("cuda")
    log(f"reader loaded; cuda mem {torch.cuda.memory_allocated()/1e9:.1f}GB")

    if args.stage == "panel":
        means, per = run_panel_oolong(o_trials, model, tok, "cuda")
        pmax, parm, present = P.panel_max(means)
        out = {"stage": "panel", "n": len(o_trials), "base_model": BASE_MODEL_ID,
               "manifest": args.manifest, "panel_means": means, "panel_max": pmax,
               "panel_max_arm": parm, "flop": A.flop_report(),
               "PRE1_note": f"max(panel) OOLONG = {pmax:.4f} via {parm}; bar: >0.55 KILL, [0.50,0.55] HUMAN, <0.50 pass",
               "by_answer_type": stats["by_answer_type"], "by_src": stats["by_src"]}
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, default=str)
        log(f"PANEL DONE. max(panel)={pmax:.4f} ({parm}). wrote {args.out}")
        log(f"per-arm means: {json.dumps({k: round(v,4) for k,v in means.items()})}")
    else:
        raise SystemExit(f"stage {args.stage} not wired in this runner yet")


if __name__ == "__main__":
    main()
