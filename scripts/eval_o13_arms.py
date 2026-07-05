#!/usr/bin/env python3
"""O13 query-aware GO/NO-GO arms — extends the O12 matched-budget harness (does NOT rewrite it).

The O12 harness (`eval_o12_matched_budget.py`) answers "which SELECTION wins a matched 256-token
budget on real-doc QA at a working base" and found query-BLIND HASTE loses to query-aware BM25 (F40).
O13 asks the next question: can ANY query-aware selector, using only the frozen decoder's own signals
(no retrieval labels), beat retrieval (BM25 + dense) into the same budget? It is a zero-train GO/NO-GO.

Design ratified by REV_2026-07-05_o13-build-design__fable.md (3 BLOCKERs + 5 MAJORs folded; every load-
bearing claim engineer-validated on-host). New arms, all through the SAME structured trials + ONE shared
scored hard-fill + the SAME plain read path as O12 (selection is the ONLY thing that differs):

  Block A (matched 256-context-token, identical plain read):
    oracle_256          upper bound: gold passage + doc-adjacent neighbors, hard-filled to 256
    oracle_gold_only_256 gold passage ONLY (<=256, no padding) — the un-diluted ceiling variant
    dense_256           bge-base-en-v1.5 passage retrieval (the REAL dense bar)
    qattn_256           question->context attention at retrieval heads (EAGER two-pass; F22 mechanics)
    qlik_256            per-passage query-likelihood  s_p = -mean NLL(question | raw passage)  (UPR-style)
    pmi_256             LongLLMLingua contrastive PMI (token-level; REPORTED DIAGNOSTIC, not in the GO max)
    qattn_256_wrongq / qlik_256_wrongq / pmi_256_wrongq   the MANDATORY F36 wrong-query controls

The crux (§0): oracle - max(bm25, dense) >= +0.15 on >=1 cell, else NO selector can win. Cells: A = the
O12 corpus (leaky, tie-by-construction); B = a Gemma-rewritten-gold corpus (single-variable: only the gold
passage's surface form changes; question + reader identical) — the informative cell.

CPU-testable: the pure selection/aggregation logic runs with a fake tokenizer/model; GPU scorers are
device-parameterized. See scripts/test_o13_harness.py.

Usage (GPU, ml env, under the machine-global flock):
    python scripts/eval_o13_arms.py --cell A --context-lengths 16384 --max-examples 200 \
        --conditions oracle_256,oracle_gold_only_256,bm25_256,dense_256,full,noctx_0,qattn_256,qlik_256,pmi_256,qattn_256_wrongq,qlik_256_wrongq,pmi_256_wrongq \
        --out paper_results_o13_cellA_16k.json
    python scripts/eval_o13_arms.py --cell B --cellB-corpus o13_cellB_goldrewrite_corpus.json ...
    # crux/R1 readout across both cells:
    python scripts/eval_o13_arms.py --crux-from paper_results_o13_cellA_16k.json,paper_results_o13_cellB_16k.json
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HASTE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HASTE_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import eval_o12_matched_budget as H   # shared infra (assemble, select_bm25, runners, readout, trials)

BASE_MODEL_ID = H.BASE_MODEL_ID
DEVICE = H.DEVICE
DTYPE = H.DTYPE
BUDGET = H.BUDGET
CHUNK_SIZE = H.CHUNK_SIZE
MAX_GEN = H.MAX_GEN
INSTRUCTION = H.INSTRUCTION

# ── O13 config (stamped in the frozen meta) ──
_HEADS_TAG = "3b" if "3B" in BASE_MODEL_ID else ("7b" if "7B" in BASE_MODEL_ID else "1.5b")
RETRIEVAL_HEADS_PATH = HASTE_ROOT / f"retrieval_heads_qwen25_{_HEADS_TAG}.json"   # base-aware p95 heads
BGE_MODEL_ID = "BAAI/bge-base-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "   # bge query-side only
TOPK_AGG = 8                 # mean of top-8 token scores per passage (matches select_haste_passage)

# Arm taxonomy. R1-GO max candidates = {qattn_256, qlik_256} (count=2); pmi_256 = reported diagnostic.
NEW_BLOCK_A = ["oracle_256", "oracle_gold_only_256", "dense_256",
               "qattn_256", "qlik_256", "pmi_256",
               "qattn_256_wrongq", "qlik_256_wrongq", "pmi_256_wrongq"]
REUSE_BLOCK_A = ["noctx_0", "truncation_256", "bm25_256"]   # rerun fresh under the O13 meta (Fable MINOR)
REUSE_BLOCK_B = ["full"]
R1_GO_CANDIDATES = ["qattn_256", "qlik_256"]
WRONGQ_OF = {"qattn_256": "qattn_256_wrongq", "qlik_256": "qlik_256_wrongq", "pmi_256": "pmi_256_wrongq"}
ALL_O13 = REUSE_BLOCK_A + REUSE_BLOCK_B + NEW_BLOCK_A


# ══════════════════════════════════════════════════════════════════════════════
# PURE LOGIC  (CPU-testable — no model / no CUDA)
# ══════════════════════════════════════════════════════════════════════════════

def select_passages_by_score(passages, score_vec, tokenizer, budget=BUDGET):
    """THE shared scored hard-fill (MAJOR-3) — the ONE code path bm25/dense/oracle/qattn/qlik/pmi all use.

    Ports select_bm25's hard-fill LOGIC (eval_o12_matched_budget.select_bm25) but takes a precomputed
    per-passage score vector instead of computing BM25 internally:
      1. rank passages DESCENDING by score_vec[i]; tie-break ASCENDING passage index.
      2. accumulate NUMBERED passages `f"Passage {i+1}: {p}"` (i = original index) until exactly `budget`
         tokens (truncate the tail of the final partial passage).
      3. present the SELECTED passages in ASCENDING DOCUMENT ORDER.
    Returns (sel_ids: list[int], chosen_indices: sorted list[int])."""
    order = sorted(range(len(passages)), key=lambda i: (-float(score_vec[i]), i))
    chosen, total = {}, 0
    for i in order:
        if total >= budget:
            break
        p_ids = tokenizer.encode(f"Passage {i + 1}: {passages[i]}", add_special_tokens=False)
        rem = budget - total
        if len(p_ids) <= rem:
            chosen[i] = list(p_ids); total += len(p_ids)
        else:
            chosen[i] = list(p_ids[:rem]); total += rem; break
    sel = []
    for i in sorted(chosen.keys()):
        sel.extend(chosen[i])
    assert len(sel) == budget or len(chosen) == len(passages), (
        f"hard-fill produced {len(sel)} tokens ({len(chosen)}/{len(passages)} passages)")
    return sel, sorted(chosen.keys())


def oracle_score_vec(n_passages, gold_idx):
    """oracle_256 score vector: gold=+inf, others=-|i-gold_idx| so hard-fill picks the whole gold passage
    then document-ADJACENT neighbors (ties -> lower index first). Upper bound on any selector."""
    v = np.array([-abs(i - gold_idx) for i in range(n_passages)], dtype=float)
    v[gold_idx] = np.inf
    return v


def gold_only_ids(passages, gold_idx, tokenizer, budget=BUDGET):
    """oracle_gold_only_256: the gold passage WITH its 'Passage k:' prefix, no padding (<=budget by
    construction — the templated/rewritten gold is ~40-60 tokens). The un-diluted ceiling variant."""
    p_ids = tokenizer.encode(f"Passage {gold_idx + 1}: {passages[gold_idx]}", add_special_tokens=False)
    return list(p_ids[:budget]), [gold_idx]


def passage_scores_from_token_scores(token_scores, spans, topk_agg=TOPK_AGG):
    """Aggregate per-token scores to per-passage scores: MEAN of the TOP-k token scores in the passage
    (matches select_haste_passage's pre-registered aggregator). Empty span -> -1e9."""
    out = []
    for span in spans:
        if not span:
            out.append(-1e9); continue
        s = token_scores[torch.tensor(span, dtype=torch.long)]
        top = torch.sort(s, descending=True).values[:topk_agg]
        out.append(float(top.mean()))
    return out


def answer_in_ids(sel_ids, answers, tokenizer):
    """Gold-recall at the string level (MAJOR-4): does the DECODED selection contain any gold answer?
    SubEM-consistent (substring, lowercased) — the direct 'did selection retain the answer' signal."""
    txt = tokenizer.decode(sel_ids, skip_special_tokens=True).lower()
    return any(a.strip().lower() in txt for a in answers)


# ══════════════════════════════════════════════════════════════════════════════
# GPU scorers  (device-parameterized so the pure logic above stays CPU-testable)
# ══════════════════════════════════════════════════════════════════════════════

def load_retrieval_heads(path=RETRIEVAL_HEADS_PATH):
    """The frozen top-17 p95 retrieval heads -> {layer: [head, ...]}. Q-head indexing (28x12 score_matrix)."""
    d = json.load(open(path))
    heads_by_layer = {}
    for h in d["retrieval_heads"]:
        heads_by_layer.setdefault(int(h["layer"]), []).append(int(h["head"]))
    return heads_by_layer, d.get("threshold_score"), len(d["retrieval_heads"])


def _nll_per_token(model, input_ids_1d, device):
    """Teacher-forcing per-token NLL over a 1-D id list. nll[j] = -logsoftmax(logits[j-1])[id[j]] (fp32);
    nll[0] = 0 (no prefix). Returns a 1-D fp32 tensor len == len(input_ids_1d)."""
    ids = torch.tensor([input_ids_1d], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()        # (L, V) fp32
    logp = torch.log_softmax(logits[:-1], dim=-1)               # predicts tokens 1..L-1
    tgt = ids[0, 1:]
    nll = torch.zeros(len(input_ids_1d), dtype=torch.float32, device=device)
    nll[1:] = -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
    return nll.cpu()


@torch.no_grad()
def score_context_qattn(base_model, ctx_ids, q_render_ids, heads_by_layer, device=DEVICE,
                        chunk_size=CHUNK_SIZE):
    """qattn per-context-token score = mean over retrieval heads of (mean over question rows of the
    question->context attention). EAGER two-pass (BLOCKER-1: sdpa returns None attentions in tf 5.5.4):
    caller MUST have set base_model to eager. Chunked GROWING-cache prefill of the CONTEXT ONLY
    (output_attentions=False, OOM-safe), then a question preview with output_attentions=True.

    Fail-closed asserts: attentions present, shape (1, n_heads, n_q, n_ctx+n_q), finite, var>0."""
    n_ctx = len(ctx_ids)
    # chunked growing-cache prefill (mathematically == one forward; memory-staged)
    past = None
    for c in range(0, n_ctx, chunk_size):
        chunk = torch.tensor([ctx_ids[c:c + chunk_size]], dtype=torch.long, device=device)
        out = base_model(input_ids=chunk, past_key_values=past, use_cache=True,
                         output_attentions=False)
        past = out.past_key_values
    # question preview
    q = torch.tensor([q_render_ids], dtype=torch.long, device=device)
    n_q = q.shape[1]
    out = base_model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=True)
    attn = out.attentions
    acc = torch.zeros(n_ctx, dtype=torch.float32, device=device)
    n_heads_used = 0
    for layer, heads in heads_by_layer.items():
        a = attn[layer]
        assert a is not None, (f"qattn: attentions[{layer}] is None — sdpa returned no weights "
                               f"(BLOCKER-1). base must be EAGER for scoring.")
        assert a.shape[0] == 1 and a.shape[2] == n_q and a.shape[3] == n_ctx + n_q, (
            f"qattn: attn[{layer}] shape {tuple(a.shape)} != (1, H, {n_q}, {n_ctx + n_q})")
        for head in heads:
            col = a[0, head, :, :n_ctx].float()      # (n_q, n_ctx) question rows x context columns
            acc += col.mean(dim=0)
            n_heads_used += 1
    score = acc / max(n_heads_used, 1)
    assert torch.isfinite(score).all(), "qattn: non-finite scores"
    assert float(score.var()) > 0, "qattn: zero-variance scores (all-None handled silently?)"
    return score.cpu()


@torch.no_grad()
def score_passages_qlik(base_model, passages, question, tokenizer, device=DEVICE):
    """Per-passage query-likelihood (UPR-style): s_p = -mean NLL(question | raw passage). Higher = the
    passage makes the question more predictable = more relevant. One short forward per passage.
    Conditioning render: raw passage + '\\nQuestion:' ; scored target = ' {question}'."""
    cond_suffix = "\nQuestion:"
    q_tgt_ids = tokenizer.encode(" " + question, add_special_tokens=False)
    n_tgt = len(q_tgt_ids)
    scores = []
    for p in passages:
        cond_ids = tokenizer.encode(p + cond_suffix, add_special_tokens=False)
        seq = cond_ids + q_tgt_ids
        nll = _nll_per_token(base_model, seq, device)          # len(seq)
        # NLL of the target (question) tokens = positions [len(cond_ids) .. end)
        tgt_nll = nll[len(cond_ids):len(cond_ids) + n_tgt]
        scores.append(-float(tgt_nll.mean()) if n_tgt > 0 else -1e9)
    return scores


@torch.no_grad()
def score_context_pmi(base_model, ctx_ids, question, tokenizer, device=DEVICE, chunk_size=CHUNK_SIZE):
    """LongLLMLingua contrastive PMI per context token: s_i = nll(x_i|x_<i) - nll(x_i|q, x_<i)  (positive
    => q makes the token more predictable => relevant). Two chunked forwards; q prepended PER CHUNK for the
    conditioned pass (documented approximation — both passes equally chunk-local; the subtraction cancels
    the chunk base-rate). fp32."""
    q_ids = tokenizer.encode(question + "\n", add_special_tokens=False)
    n_q = len(q_ids)
    n_ctx = len(ctx_ids)
    score = torch.zeros(n_ctx, dtype=torch.float32)
    for c in range(0, n_ctx, chunk_size):
        chunk = ctx_ids[c:c + chunk_size]
        m = len(chunk)
        nll_plain = _nll_per_token(base_model, chunk, device)              # (m,)
        withq = _nll_per_token(base_model, q_ids + chunk, device)          # (n_q+m,)
        nll_withq = withq[n_q:n_q + m]
        score[c:c + m] = nll_plain - nll_withq                             # plain - withq
    return score


def load_dense_model(device=DEVICE):
    """bge-base-en-v1.5 via SentenceTransformer (force IPv4 for any download). Returns (model, model_id)."""
    import socket
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)
    from sentence_transformers import SentenceTransformer
    try:
        m = SentenceTransformer(BGE_MODEL_ID, device=device)
        return m, BGE_MODEL_ID
    except Exception as e:
        print(f"  [dense] bge-base load failed ({str(e)[:80]}); falling back to all-MiniLM-L6-v2")
        return SentenceTransformer("all-MiniLM-L6-v2", device=device), "all-MiniLM-L6-v2"


@torch.no_grad()
def dense_passage_scores(sbert, passages, query):
    """Cosine similarity of the bge-instructed QUERY to each RAW passage (normalized embeddings)."""
    import torch as T
    q_emb = sbert.encode([BGE_QUERY_INSTRUCTION + query], convert_to_tensor=True,
                         normalize_embeddings=True)
    c_emb = sbert.encode(list(passages), convert_to_tensor=True, normalize_embeddings=True,
                         batch_size=64)
    sims = T.nn.functional.cosine_similarity(q_emb, c_emb).cpu().numpy()
    return sims


# ══════════════════════════════════════════════════════════════════════════════
# ARM RUNNERS  (GPU; each rec: score + selected_passage_indices + answer_in_selection + gold_idx)
# ══════════════════════════════════════════════════════════════════════════════

def _read_and_score(base_model, tokenizer, trial, sel_ids, max_gen, extra):
    """Shared plain-read path: assemble(instr + sel + question) -> greedy -> SubEM. `extra` merged in."""
    from eval_helmet_pilot import generate_greedy, substring_em
    input_ids = H.assemble(trial["instruction"], sel_ids, trial["question"], tokenizer)
    gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen, tokenizer.eos_token_id)
    pred = tokenizer.decode(gen, skip_special_tokens=True)
    rec = {"score": substring_em(pred, trial["answers"]),
           "n_selected_tokens": len(sel_ids),
           "answer_in_selection": bool(answer_in_ids(sel_ids, trial["answers"], tokenizer)),
           "gold_idx": int(trial["gold_idx"])}
    rec.update(extra)
    return rec


@torch.no_grad()
def run_oracle(base_model, tokenizer, trials, gold_only=False, max_gen=MAX_GEN):
    recs = []
    for t in trials:
        if gold_only:
            sel, chosen = gold_only_ids(t["passages"], t["gold_idx"], tokenizer)
        else:
            sv = oracle_score_vec(len(t["passages"]), t["gold_idx"])
            sel, chosen = select_passages_by_score(t["passages"], sv, tokenizer)
        recs.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                    {"selected_passage_indices": chosen}))
    return recs


@torch.no_grad()
def run_dense(base_model, sbert, tokenizer, trials, max_gen=MAX_GEN):
    recs = []
    for t in trials:
        sims = dense_passage_scores(sbert, t["passages"], t["question"])
        sel, chosen = select_passages_by_score(t["passages"], sims, tokenizer)
        recs.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                    {"selected_passage_indices": chosen}))
    return recs


@torch.no_grad()
def run_qattn(base_model, tokenizer, trials, heads_by_layer, wrong_shift=1, max_gen=MAX_GEN):
    """Produces BOTH qattn_256 (correct q) and qattn_256_wrongq (trial (i+wrong_shift)%n's q), reusing ONE
    prefill per trial (two question previews). Scoring under EAGER; read under the caller's base (sdpa).

    The question preview APPENDS to the DynamicCache in place (transformers 5.x mutates the passed cache
    even under use_cache=False), so after each preview we `past.crop(n_ctx)` to restore the context-only
    cache for the next question — otherwise the second (wrongq) preview sees a polluted cache (validated:
    scratchpad/dbg_qattn3.py)."""
    n = len(trials)
    sel_correct, sel_wrong = [], []
    # ── SCORING (eager; caller set base_model eager) ──
    base_model.set_attn_implementation("eager")
    try:
        for i, t in enumerate(trials):
            ctx_ids, spans = H._passage_token_spans(t["passages"], tokenizer)
            n_ctx = len(ctx_ids)
            # one growing-cache prefill of the context
            past = None
            for c in range(0, n_ctx, CHUNK_SIZE):
                chunk = torch.tensor([ctx_ids[c:c + CHUNK_SIZE]], dtype=torch.long, device=DEVICE)
                out = base_model(input_ids=chunk, past_key_values=past, use_cache=True,
                                 output_attentions=False)
                past = out.past_key_values

            def _score_with(qtext):
                q_render = tokenizer.encode(f"\nQuestion: {qtext}\nAnswer:", add_special_tokens=False)
                q = torch.tensor([q_render], dtype=torch.long, device=DEVICE)
                nq = q.shape[1]
                o = base_model(input_ids=q, past_key_values=past, use_cache=False,
                               output_attentions=True)
                acc = torch.zeros(n_ctx, dtype=torch.float32, device=DEVICE); nh = 0
                for layer, heads in heads_by_layer.items():
                    a = o.attentions[layer]
                    assert a is not None and a.shape[2] == nq and a.shape[3] == n_ctx + nq, (
                        f"qattn attn[{layer}] bad: {None if a is None else tuple(a.shape)}")
                    for head in heads:
                        acc += a[0, head, :, :n_ctx].float().mean(dim=0); nh += 1
                s = (acc / max(nh, 1))
                assert torch.isfinite(s).all() and float(s.var()) > 0, "qattn degenerate scores"
                past.crop(n_ctx)   # undo the in-place question append before the next preview
                return s.cpu()

            for qtext, bucket in ((t["question"], sel_correct),
                                  (trials[(i + wrong_shift) % n]["question"], sel_wrong)):
                ps = passage_scores_from_token_scores(_score_with(qtext), spans)
                bucket.append(select_passages_by_score(t["passages"], ps, tokenizer))
    finally:
        base_model.set_attn_implementation("sdpa")
    # ── READ (sdpa; read-path parity) ──
    recs_c, recs_w = [], []
    for (sel, chosen), t in zip(sel_correct, trials):
        recs_c.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                      {"selected_passage_indices": chosen}))
    for (sel, chosen), t in zip(sel_wrong, trials):
        recs_w.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                      {"selected_passage_indices": chosen}))
    return recs_c, recs_w


@torch.no_grad()
def run_qlik(base_model, tokenizer, trials, wrong_shift=1, max_gen=MAX_GEN):
    """qlik_256 + qlik_256_wrongq. Reads on the caller's base (sdpa)."""
    n = len(trials)
    recs_c, recs_w = [], []
    for i, t in enumerate(trials):
        s_correct = score_passages_qlik(base_model, t["passages"], t["question"], tokenizer)
        s_wrong = score_passages_qlik(base_model, t["passages"],
                                      trials[(i + wrong_shift) % n]["question"], tokenizer)
        for sv, out in ((s_correct, recs_c), (s_wrong, recs_w)):
            sel, chosen = select_passages_by_score(t["passages"], sv, tokenizer)
            out.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                       {"selected_passage_indices": chosen}))
    return recs_c, recs_w


@torch.no_grad()
def run_pmi(base_model, tokenizer, trials, wrong_shift=1, max_gen=MAX_GEN):
    """pmi_256 + pmi_256_wrongq (token-level LongLLMLingua; REPORTED diagnostic). Reads on sdpa base."""
    n = len(trials)
    recs_c, recs_w = [], []
    for i, t in enumerate(trials):
        ctx_ids, spans = H._passage_token_spans(t["passages"], tokenizer)
        for qtext, out in ((t["question"], recs_c),
                           (trials[(i + wrong_shift) % n]["question"], recs_w)):
            tok_scores = score_context_pmi(base_model, ctx_ids, qtext, tokenizer)
            ps = passage_scores_from_token_scores(tok_scores, spans)
            sel, chosen = select_passages_by_score(t["passages"], ps, tokenizer)
            out.append(_read_and_score(base_model, tokenizer, t, sel, max_gen,
                                       {"selected_passage_indices": chosen}))
    return recs_c, recs_w


# ══════════════════════════════════════════════════════════════════════════════
# CELL B  (Gemma-rewritten-gold trials; single-variable copy of cell A)
# ══════════════════════════════════════════════════════════════════════════════

def apply_cellB_gold_rewrite(trials, rewrite_by_index):
    """Cell B = deep copy of cell-A trials with ONLY passages[gold_idx] replaced by the Gemma rewrite
    (question, answers, gold_idx, filler ALL identical -> per-trial-paired A-vs-B). rewrite_by_index maps
    trial index -> the rewritten gold passage string. Fail-closed: answer must remain in the rewrite,
    question must NOT be verbatim-contained (the quality gate is enforced at corpus-build; re-asserted)."""
    out = []
    for i, t in enumerate(trials):
        key = str(i)
        if key not in rewrite_by_index:
            raise SystemExit(f"cell B: missing gold rewrite for trial {i}")
        new_gold = rewrite_by_index[key]
        assert any(a.strip().lower() in new_gold.lower() for a in t["answers"]), (
            f"cell B trial {i}: answer not in rewritten gold")
        tb = copy.deepcopy(t)
        tb["passages"] = list(tb["passages"])
        tb["passages"][tb["gold_idx"]] = new_gold
        out.append(tb)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# READOUT — crux GO/NO-GO + R1 GO + wrong-query control + gold-recall (cross-cell)
# ══════════════════════════════════════════════════════════════════════════════

def _mean(results, cond, ck):
    c = results.get(cond, {}).get("per_ctx", {}).get(ck)
    return c["mean"] if c else None


def _scores(results, cond, ck):
    c = results.get(cond, {}).get("per_ctx", {}).get(ck)
    return c["scores"] if c and "scores" in c else None


def _gold_recall(results, cond, ck):
    c = results.get(cond, {}).get("per_ctx", {}).get(ck)
    if not c or "answer_in_selection" not in c:
        return None
    v = c["answer_in_selection"]
    return float(np.mean(v)) if v else None


def _gold_selected_rate_arm(results, arm, ck):
    c = results.get(arm, {}).get("per_ctx", {}).get(ck)
    if not c or "selected_passage_indices" not in c or "gold_idx" not in c:
        return None
    hits = [1.0 if c["gold_idx"][i] in c["selected_passage_indices"][i] else 0.0
            for i in range(len(c["gold_idx"]))]
    return float(np.mean(hits)) if hits else None


def _retrieval_gold_selected_rate(results, ck):
    """The retrieval winner's gold-passage-selected rate (for the BLOCKER-2 scope rule). Prefers dense
    (the binding retriever; it records the diagnostic), falls back to bm25. NB: bm25_256 reuses the O12
    runner which does NOT record selected_passage_indices, so its rate is None — dense is the proxy."""
    for arm in ("dense_256", "bm25_256"):
        r = _gold_selected_rate_arm(results, arm, ck)
        if r is not None:
            return r
    return None


INFORMATIVE_CELLS = ("B", "B2")   # cells where a GO can live (A is a leaky tie-by-construction)


def _r1_on_cell(cell, cellA, ck, r1_bar, ni_bar, seed):
    """R1 evaluation on one informative cell: winning candidate arm vs retrieval, non-inferiority on A,
    + the wrong-query control. Returns (r1_block, control_block)."""
    R = cell["results"]
    retr = max([x for x in (_mean(R, "bm25_256", ck), _mean(R, "dense_256", ck)) if x is not None],
               default=None)
    retr_win = ("bm25_256" if (_mean(R, "bm25_256", ck) or -1) >= (_mean(R, "dense_256", ck) or -1)
                else "dense_256")
    cand = {a: _mean(R, a, ck) for a in R1_GO_CANDIDATES if _mean(R, a, ck) is not None}
    if not cand or retr is None:
        return None, None
    win = max(cand, key=cand.get)
    ws, rs = _scores(R, win, ck), _scores(R, retr_win, ck)
    ci = H.paired_delta_ci(ws, rs, seed=seed) if (ws and rs) else None
    ca = cellA["results"] if cellA else {}
    retrA_win = ("bm25_256" if (_mean(ca, "bm25_256", ck) or -1) >= (_mean(ca, "dense_256", ck) or -1)
                 else "dense_256")
    wsA, rsA = _scores(ca, win, ck), _scores(ca, retrA_win, ck)
    ni = H.paired_delta_ci(wsA, rsA, seed=seed) if (wsA and rsA) else None
    control = None
    wq = WRONGQ_OF.get(win)
    wqs = _scores(R, wq, ck) if wq else None
    if ws and wqs:
        cci = H.paired_delta_ci(ws, wqs, seed=seed)
        wrongq_clears = (_mean(R, wq, ck) - retr) >= r1_bar
        control = {"arm": win, "wrongq_arm": wq, "correct_minus_wrong": cci,
                   "wrongq_gold_recall": _gold_recall(R, wq, ck),
                   "correct_gold_recall": _gold_recall(R, win, ck),
                   "KILLS_GAIN": (cci["ci_lo"] > 0 and not wrongq_clears)}
    r1 = {"winning_arm": win, "n_candidates": len(R1_GO_CANDIDATES), "retrieval_win": retr_win,
          "ci": ci, "noninferior_cellA": (ni is not None and ni["delta"] >= ni_bar), "cellA_ci": ni,
          "control_kills": (control or {}).get("KILLS_GAIN"),
          "GO": (ci is not None and ci["delta"] >= r1_bar and ci["ci_lo"] > 0
                 and ni is not None and ni["delta"] >= ni_bar and bool((control or {}).get("KILLS_GAIN")))}
    return r1, control


def compute_o13_readout(cells, meta, seed=0):
    """Crux + R1 + control verdicts per the FROZEN meta bars. `cells` = {name: results-dict-or-None} over
    {A, B, B2}. A = leaky tie; B/B2 = informative. Returns the full verdict block."""
    bars = meta["bars"]
    crux_delta, r1_bar, ni_bar = bars["crux_headroom"], bars["r1_headroom"], bars["r1_noninferiority"]
    scope_thr = bars["scope_bm25_gold_selected"]
    ctx_keys = sorted({ck for cell in cells.values() if cell
                       for c in cell["results"].values() for ck in c.get("per_ctx", {})})
    out = {"bars": bars, "per_ctx": {}}
    for ck in ctx_keys:
        block = {"cells": {}, "crux": {}, "r1": {}, "control": {}}
        # ---- per-cell calibration + gold-recall + crux numerator ----
        for name, cell in cells.items():
            if not cell:
                continue
            R = cell["results"]
            full = _mean(R, "full", ck)
            bm25, dense = _mean(R, "bm25_256", ck), _mean(R, "dense_256", ck)
            orc, orc_g = _mean(R, "oracle_256", ck), _mean(R, "oracle_gold_only_256", ck)
            oracle_crux = max([x for x in (orc, orc_g) if x is not None], default=None)
            retr = max([x for x in (bm25, dense) if x is not None], default=None)
            full_ok = (full is not None and full > 0.5)
            block["cells"][name] = {
                "full": full, "full_ge_0.5": full_ok,
                "bm25_256": bm25, "dense_256": dense, "retrieval_max": retr,
                "oracle_256": orc, "oracle_gold_only_256": orc_g, "oracle_crux": oracle_crux,
                "retrieval_gold_selected_rate": _retrieval_gold_selected_rate(R, ck),
                "gold_recall": {a: _gold_recall(R, a, ck)
                                for a in ("bm25_256", "dense_256", "qattn_256", "qlik_256",
                                          "pmi_256", "oracle_256")},
            }
            orc_win = "oracle_256" if (orc is not None and (orc_g is None or orc >= orc_g)) else "oracle_gold_only_256"
            retr_win = "bm25_256" if (bm25 is not None and (dense is None or bm25 >= dense)) else "dense_256"
            os_, rs_ = _scores(R, orc_win, ck), _scores(R, retr_win, ck)
            if os_ and rs_:
                ci = H.paired_delta_ci(os_, rs_, seed=seed)
                block["crux"][name] = {
                    "oracle_win": orc_win, "retrieval_win": retr_win, **ci,
                    "diagnostic": full_ok,   # crux only READ on a diagnostic cell (full>=0.5)
                    "GO": (full_ok and ci["delta"] >= crux_delta and ci["ci_lo"] > 0),
                    "STOP_eligible": (full_ok and ci["ci_hi"] < crux_delta),
                }
        # ---- PROGRAM GO/NO-GO (MAJOR-2). GO: any diagnostic cell delta>=crux AND ci_lo>0.
        #      STOP: every diagnostic cell STOP-eligible AND >=1 informative cell (B/B2) is diagnostic. ----
        diag = {k: v for k, v in block["crux"].items() if v.get("diagnostic")}
        crux_go = any(v.get("GO") for v in diag.values())
        informative_diag = [k for k in diag if k in INFORMATIVE_CELLS]
        crux_stop = (bool(diag) and all(v.get("STOP_eligible") for v in diag.values())
                     and len(informative_diag) >= 1)
        scoped = None
        if crux_stop:
            rates = {k: block["cells"][k].get("retrieval_gold_selected_rate") for k in informative_diag}
            hug = {k: r for k, r in rates.items() if r is not None and r > scope_thr}
            if hug and len(hug) == len(informative_diag):   # ALL informative cells are bm25-hugging
                scoped = ("SCOPED: no headroom on entity-anchored QA (bm25 gold-selected "
                          f"{ {k: round(v,2) for k,v in hug.items()} } > {scope_thr}); NOT program death — "
                          "a harder family (multi-hop) is untested.")
        block["crux"]["PROGRAM"] = ("GO" if crux_go else
                                    ("NO_GO_STOP" if crux_stop else "EXTEND_N"))
        block["crux"]["scope_note"] = scoped
        # ---- R1 on each informative cell (single winning candidate; MAJOR-5 count stamped) ----
        cellA = cells.get("A")
        r1_go = False
        for name in INFORMATIVE_CELLS:
            if cells.get(name):
                r1b, ctrl = _r1_on_cell(cells[name], cellA, ck, r1_bar, ni_bar, seed)
                if r1b:
                    block["r1"][name] = r1b
                    if ctrl:
                        block["control"][name] = ctrl
                    r1_go = r1_go or r1b["GO"]
        block["r1"]["R1_GO"] = r1_go
        out["per_ctx"][ck] = block
    return out
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="O13 query-aware GO/NO-GO arms.")
    ap.add_argument("--cell", choices=["A", "B", "B2"], default="A")
    ap.add_argument("--cellB-corpus", type=str, default=None,
                    help="cell B/B2: gold-rewrite (+ B2 question-paraphrase) corpus from build_o13_cellB_corpus.py")
    ap.add_argument("--conditions", type=str, default=",".join(ALL_O13))
    ap.add_argument("--context-lengths", type=str, default="16384")
    ap.add_argument("--max-examples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full-cap", type=int, default=40000)
    ap.add_argument("--out", type=str, default="paper_results_o13.json")
    ap.add_argument("--crux-from", type=str, default=None,
                    help="CPU readout: comma list of results JSONs (any cells) + --meta -> GO/NO-GO verdict. "
                         "Each file is mapped to its cell by its _meta.cell field.")
    ap.add_argument("--meta", type=str, default="o13_frozen_meta.json")
    args = ap.parse_args()

    # ── CPU-only crux readout ──
    if args.crux_from:
        cells = {}
        for p in [x.strip() for x in args.crux_from.split(",") if x.strip() and x.strip() != "none"]:
            d = json.load(open(HASTE_ROOT / p))
            cells[d["_meta"]["cell"]] = d
        meta = json.load(open(HASTE_ROOT / args.meta))
        verdict = compute_o13_readout(cells, meta, seed=args.seed)
        outp = HASTE_ROOT / "paper_results_o13_verdict.json"
        json.dump({"verdict": verdict, "meta": meta,
                   "sources": {k: v["_meta"].get("cell") for k, v in cells.items()}},
                  open(outp, "w"), indent=2, default=str)
        print(f"O13 verdict -> {outp}  (cells: {sorted(cells.keys())})")
        for ck, b in verdict["per_ctx"].items():
            print(f"  [{ck}] PROGRAM={b['crux'].get('PROGRAM')} scope={bool(b['crux'].get('scope_note'))} "
                  f"R1_GO={b.get('r1', {}).get('R1_GO')}")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_helmet_pilot import load_trivia_qa_data, load_pg19_filler

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in ALL_O13]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; valid = {ALL_O13}")
    context_lengths = [int(c) for c in args.context_lengths.split(",")]
    rng = np.random.default_rng(args.seed)

    print(f"O13 arms | cell={args.cell} base={BASE_MODEL_ID} conds={conditions} "
          f"ctx={context_lengths} n={args.max_examples} seed={args.seed}")

    tqa = load_trivia_qa_data(max_examples=args.max_examples * len(context_lengths) + 20)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    filler = load_pg19_filler(tokenizer)

    trials_by_ctx = {}
    for ctx in context_lengths:
        trials = H.generate_structured_rag_tqa_trials(tqa, filler, rng, ctx, args.max_examples)
        # Deterministic answer set (BOTH cells, identically): load_trivia_qa_data builds
        # answers = list(set([value]+aliases))[:5] whose ORDER is randomized per process (PYTHONHASHSEED)
        # and can even DROP the primary value from the truncated 5 -> non-reproducible SubEM + a cell-B
        # gold-rewrite validation mismatch (the builder validated against the deterministic primary_answer).
        # dict.fromkeys puts the primary FIRST and dedups order-preserving -> stable + primary always present.
        for i, t in enumerate(trials):
            t["answers"] = list(dict.fromkeys([tqa[i]["primary_answer"]] + list(t["answers"])))
        if args.cell in ("B", "B2"):
            if not args.cellB_corpus:
                raise SystemExit(f"--cell {args.cell} requires --cellB-corpus")
            corpus = json.load(open(HASTE_ROOT / args.cellB_corpus))
            trials = apply_cellB_gold_rewrite(trials, corpus["rewrites"])
            if args.cell == "B2":     # natural gold (as B) + PARAPHRASED question (selectors + reader);
                paras = corpus.get("question_paraphrases")   # oracle stays keyed by gold_idx (the ceiling)
                if not paras:
                    raise SystemExit("--cell B2 needs question_paraphrases (run build --mode add-paraphrases)")
                for i, t in enumerate(trials):
                    t["question"] = paras[str(i)]
        trials_by_ctx[ctx] = trials
        print(f"  ctx={ctx}: {len(trials)} trials (cell {args.cell})")

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE).eval()

    scorer = None
    if "bm25_256" in conditions:
        pass  # bm25 needs no scorer
    heads_by_layer = thr = n_heads = None
    if any(c.startswith("qattn") for c in conditions):
        heads_by_layer, thr, n_heads = load_retrieval_heads()
        print(f"  retrieval heads: {n_heads} @ p95 (thr={thr})")
    sbert = bge_id = None
    if "dense_256" in conditions:
        sbert, bge_id = load_dense_model()
        print(f"  dense model: {bge_id}")

    results = {c: {"block": ("B" if c in ("full", "bm25_reader_256") else "A"), "per_ctx": {}}
               for c in conditions}

    def store(cond, ctx, recs, t0):
        s = H.summarize(recs)
        s["elapsed_s"] = round(time.time() - t0, 1)
        for k in ("answer_in_selection", "selected_passage_indices", "gold_idx"):
            vals = [r[k] for r in recs if k in r]
            if vals:
                s[k] = vals
        results[cond]["per_ctx"][H.ctx_key(ctx)] = s
        print(f"    {cond} @ {ctx}: SubEM={s['mean']:.3f} ({s['elapsed_s']}s)")

    for ctx in context_lengths:
        trials = trials_by_ctx[ctx]
        # reused stock-base arms
        if "noctx_0" in conditions:
            t0 = time.time(); store("noctx_0", ctx, H.run_noctx_0(base, tokenizer, trials), t0)
        if "truncation_256" in conditions:
            t0 = time.time(); store("truncation_256", ctx, H.run_truncation_256(base, tokenizer, trials), t0)
        if "bm25_256" in conditions:
            t0 = time.time(); store("bm25_256", ctx, H.run_bm25_256(base, tokenizer, trials), t0)
        if "full" in conditions:
            t0 = time.time(); store("full", ctx, H.run_full(base, tokenizer, trials, full_cap=args.full_cap), t0)
        # oracle
        if "oracle_256" in conditions:
            t0 = time.time(); store("oracle_256", ctx, run_oracle(base, tokenizer, trials, gold_only=False), t0)
        if "oracle_gold_only_256" in conditions:
            t0 = time.time(); store("oracle_gold_only_256", ctx, run_oracle(base, tokenizer, trials, gold_only=True), t0)
        # dense
        if "dense_256" in conditions:
            t0 = time.time(); store("dense_256", ctx, run_dense(base, sbert, tokenizer, trials), t0)
        # qattn (+ wrongq)
        if "qattn_256" in conditions or "qattn_256_wrongq" in conditions:
            t0 = time.time()
            rc, rw = run_qattn(base, tokenizer, trials, heads_by_layer)
            if "qattn_256" in conditions: store("qattn_256", ctx, rc, t0)
            if "qattn_256_wrongq" in conditions: store("qattn_256_wrongq", ctx, rw, t0)
        # qlik (+ wrongq)
        if "qlik_256" in conditions or "qlik_256_wrongq" in conditions:
            t0 = time.time()
            rc, rw = run_qlik(base, tokenizer, trials)
            if "qlik_256" in conditions: store("qlik_256", ctx, rc, t0)
            if "qlik_256_wrongq" in conditions: store("qlik_256_wrongq", ctx, rw, t0)
        # pmi (+ wrongq) — diagnostic
        if "pmi_256" in conditions or "pmi_256_wrongq" in conditions:
            t0 = time.time()
            rc, rw = run_pmi(base, tokenizer, trials)
            if "pmi_256" in conditions: store("pmi_256", ctx, rc, t0)
            if "pmi_256_wrongq" in conditions: store("pmi_256_wrongq", ctx, rw, t0)

    for cond in conditions:
        cells = results[cond]["per_ctx"]
        if cells:
            alls = [s for cell in cells.values() for s in cell["scores"]]
            results[cond]["mean"] = float(np.mean(alls)) if alls else 0.0

    save = {"results": results,
            "_meta": {"task": "O13 query-aware GO/NO-GO (rag_tqa HELMET-style, SubEM)",
                      "cell": args.cell, "cellB_corpus": args.cellB_corpus,
                      "budget": BUDGET, "base_model": BASE_MODEL_ID, "max_gen": MAX_GEN,
                      "retrieval_heads": {"path": str(RETRIEVAL_HEADS_PATH), "n": n_heads, "thr": thr},
                      "dense_model": bge_id, "bge_query_instruction": BGE_QUERY_INSTRUCTION,
                      "topk_agg": TOPK_AGG, "r1_go_candidates": R1_GO_CANDIDATES,
                      "conditions": conditions, "context_lengths": context_lengths,
                      "max_examples": args.max_examples, "seed": args.seed, "commit": H.git_commit(),
                      "review": "REV_2026-07-05_o13-build-design__fable.md",
                      "note": "selection is the ONLY thing differing across Block-A arms; one shared hard-fill."}}
    outp = Path(args.out)
    if not outp.is_absolute():
        outp = HASTE_ROOT / outp
    json.dump(save, open(outp, "w"), indent=2)
    print(f"\nResults -> {outp}")


if __name__ == "__main__":
    main()
