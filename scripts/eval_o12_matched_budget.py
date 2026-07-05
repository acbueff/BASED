#!/usr/bin/env python3
"""O12 matched-budget HELMET-RAG harness (M4 calibration + eventual 3B eval).

Implements the FROZEN build-to spec in
  research/design_notes/haste_3b_probe_phase3_harness_plan.md  §7
which supersedes §3(a)/§5, validated by
  research/reviews/REV_2026-07-04_3b-phase3-harness-design__fable.md (Q1-Q5).

The question this harness answers is the "best-budget-spender" readout on real-doc
HELMET-RAG (TriviaQA question + PG19 distractor passages, SubEM): given a matched
256-context-token budget and an IDENTICAL plain read path, which SELECTION wins?
Selection is the ONLY thing that differs across the Block-A arms.

Two table blocks (never mix them in a matched-budget row):

  Block A — matched 256-context-token, IDENTICAL plain read path
    (instr_ids + selected_context_ids(<=256) + question_ids; greedy, stock base,
     default positions; only WHICH 256 context tokens differ)
      noctx_0         : zero context (parametric floor)
      truncation_256  : last 256 context tokens
      bm25_256        : BM25(question) passage hard-fill to exactly 256, doc order
      haste_sel_256   : global top-256 tokens via the trained scorer, plain read
                        (HIGHEST-STAKES arm; the §3(a) recipe was a ~10x leak)

  Block B — reference arms (different mechanism class or budget), annotated
      kv_evict_256    : value-norm KV eviction, budget=192 + window=64 = 256 slots
      haste_256       : the DEPLOYED HASTE stack (selector + LoRA reader); 1.5B only;
                        true budget = 256 retained + 64 state + raw recent chunk (~2-4K)
      full            : full context, greedy; input cap parameterized (--full-cap)

NO GPU is invoked by importing this module or by scripts/test_o12_harness.py; the
pure selection/assembly logic is CPU-testable with a fake tokenizer/model.

Usage (GPU, on fenhabbanis `ml` env):
    python scripts/eval_o12_matched_budget.py \
        --context-lengths 16384 --max-examples 100 \
        --out paper_results_o12_matched_budget.json

Self-test (CPU-only):
    python scripts/test_o12_harness.py
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

# HASTE_ROOT = repo root; also make sibling scripts (eval_helmet_pilot) importable.
HASTE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HASTE_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

# Env-aware config (mirrors eval_helmet_pilot / eval_ruler_official exactly).
BASE_MODEL_ID = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")
DEVICE = "cuda"
DTYPE = torch.bfloat16
CHUNK_SIZE = 2048          # candidacy chunk size for haste_sel_256 (== pilot/ruler)

BUDGET = 256               # THE matched context-token budget (deployed max_retained; §1.1)
MAX_GEN = 32               # rag_tqa max new tokens (HELMET RAG)
KV_BUDGET = 192            # kv_evict prefix slots  (192 + 64 window = 256 slots; §7 Block B)
KV_WINDOW = 64             # kv_evict recency window

INSTRUCTION = "Answer the following question based on the provided passages."

# Arm classification (two blocks; §7 / Fable table discipline).
BLOCK_A = ["noctx_0", "truncation_256", "bm25_256", "haste_sel_256", "haste_passage_256"]
BLOCK_B = ["kv_evict_256", "haste_256", "full"]
ALL_CONDITIONS = BLOCK_A + BLOCK_B
BLOCK_OF = {**{a: "A" for a in BLOCK_A}, **{b: "B" for b in BLOCK_B}}

# Pre-registered captions (§7 / Fable "Table discipline"). Frozen strings for the paper table.
CAPTIONS = {
    "block_A": ("Block A — matched 256-context-token arms, IDENTICAL plain read path "
                "(instr_ids + selected_context_ids(<=256) + question_ids; greedy, stock "
                "base, default positions). Only WHICH 256 context tokens are selected differs."),
    "block_B": ("Block B — reference arms (different mechanism class or budget); NOT "
                "like-for-like with the matched-budget row."),
    "kv_mechanism_class": ("kv_evict_256: 256 KV slots/layer (budget=192 prefix + window=64 "
                           "recent), each full-context-conditioned via full prefill — a "
                           "different mechanism class from the 256-token arms; value-norm, "
                           "query-BLIND (NOT SnapKV's attention window). Reference, not "
                           "like-for-like."),
    "gold_template_leakage": ("DISCLOSED: the gold passage verbatim-contains the question "
                              "(\"...the answer to the question \\\"{question}\\\" is "
                              "{primary}...\") — so BM25(question) is near-oracle on this "
                              "template. Disclosed, not fixed (Fable Q1/Q5-3)."),
    "haste_256_budget": ("haste_256 (deployed): true budget = 256 retained + 64 state + raw "
                         "recent chunk (~2-4K tokens). NEVER place in a matched-budget row."),
    "haste_sel_256_lower_bound": ("haste_sel_256: the plain read path favors CONTIGUOUS "
                                  "selections, so this is a LOWER BOUND on selection value. "
                                  "Check n_contiguous_runs before attributing a loss to BM25 "
                                  "(Fable Q3)."),
    "framing_2x2": ("blind/aware x select/evict 2x2: bm25_256 is Block A's only query-AWARE "
                    "arm; haste_sel_256/truncation_256 are query-blind; kv_evict_256 is a "
                    "query-blind evictor. Pre-cite F35/A2."),
    "anchor": ("Calibration anchor: full@16K must reproduce ~0.55 (floor-probe); 0.633 is the "
               "8K cross-check. If full does not reproduce, the harness is wrong -- STOP."),
}


# ══════════════════════════════════════════════════════════════════════════════
# PURE LOGIC  (no model / no CUDA / CPU-testable)
# ══════════════════════════════════════════════════════════════════════════════

def context_stream_text(passages):
    """The full numbered-passage context stream (shared by every arm; §7 shared assembly).

    passages: List[str] — each a RAW passage WITHOUT the "Passage i:" prefix (the numbering
    is added HERE, at assembly, exactly once). Returns the joined text."""
    return "\n\n".join(f"Passage {i + 1}: {p}" for i, p in enumerate(passages))


def build_context_stream_ids(passages, tokenizer):
    """Tokenize the full numbered-passage context stream (add_special_tokens=False)."""
    return list(tokenizer.encode(context_stream_text(passages), add_special_tokens=False))


def assemble(instruction, selected_context_ids, question, tokenizer):
    """THE single ID-level assembler every arm goes through (§7 shared infra MUST).

        input_ids = instr_ids + selected_context_ids + question_ids

    where the question is rendered f"\\nQuestion: {question}\\nAnswer:". The instruction is
    rendered with a trailing "\\n\\n" separator (matches the pilot's instruction/context
    separator so the two are not token-glued). Question/instruction tokens sit OUTSIDE the
    256-token budget IDENTICALLY for every arm -> only `selected_context_ids` differs.

    Returns a python list[int] of token ids."""
    instr_ids = tokenizer.encode(instruction + "\n\n", add_special_tokens=False)
    q_ids = tokenizer.encode(f"\nQuestion: {question}\nAnswer:", add_special_tokens=False)
    return list(instr_ids) + list(selected_context_ids) + list(q_ids)


def select_truncation(context_ids, budget=BUDGET):
    """truncation_256: the LAST `budget` context tokens (keep-recent). All if shorter."""
    return list(context_ids[-budget:]) if budget < len(context_ids) else list(context_ids)


def select_bm25(passages, question, tokenizer, budget=BUDGET):
    """bm25_256: passage-level hard-fill (Fable Q1; ports run_bm25's LOGIC, not its schema).

    Recipe:
      1. BM25Okapi over the passages (each tokenized `passage.lower().split()`), query =
         question text (`question.lower().split()`).
      2. Rank passages DESCENDING by BM25 score; tie-break ASCENDING passage index.
      3. Accumulate passages IN DESCENDING SCORE ORDER, tokenizing each NUMBERED passage
         `f"Passage {i+1}: {p}"` (i = ORIGINAL passage index, matching the context stream),
         until reaching exactly `budget` tokens (truncate the tail of the final partial
         passage at the boundary).
      4. Present the SELECTED passages in ASCENDING DOCUMENT ORDER (re-sort chosen passages
         by original index before concatenating for the read).

    Invariant: if not every passage fit, len(selected) == budget (asserted). If the whole
    context < budget, take all.

    Returns list[int] selected_context_ids."""
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [p.lower().split() for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(question.lower().split())
    # descending score, tie-break ascending index (NOT numpy argsort's reversed-stable order).
    order = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))

    chosen = {}   # original_index -> token ids (possibly tail-truncated)
    total = 0
    for i in order:
        if total >= budget:
            break
        p_ids = tokenizer.encode(f"Passage {i + 1}: {passages[i]}", add_special_tokens=False)
        remaining = budget - total
        if len(p_ids) <= remaining:
            chosen[i] = list(p_ids)
            total += len(p_ids)
        else:
            chosen[i] = list(p_ids[:remaining])   # truncate final partial passage
            total += remaining
            break

    sel_ids = []
    for i in sorted(chosen.keys()):               # ascending document order
        sel_ids.extend(chosen[i])

    # If not everything was taken, the budget must be exactly filled (no undershoot).
    assert len(sel_ids) == budget or len(chosen) == len(passages), (
        f"bm25 hard-fill produced {len(sel_ids)} tokens (chosen {len(chosen)}/"
        f"{len(passages)} passages); expected =={budget} or all passages included.")
    return sel_ids


def topk_positions(scores, k):
    """Global top-k positions by score, returned SORTED ASCENDING (document order).

    scores: 1-D tensor of per-token scores. Uses torch.topk (matches TokenRetainer.
    merge_buffer's position-sorted top-k contract). Returns list[int]."""
    if k <= 0 or scores.numel() == 0:
        return []
    k = min(int(k), int(scores.numel()))
    top_idx = torch.topk(scores, k).indices
    return sorted(int(p) for p in top_idx.tolist())


def count_contiguous_runs(sorted_positions):
    """Number of maximal contiguous runs among ASCENDING-sorted positions."""
    if not sorted_positions:
        return 0
    runs = 1
    for a, b in zip(sorted_positions, sorted_positions[1:]):
        if b != a + 1:
            runs += 1
    return runs


def generate_structured_rag_tqa_trials(tqa_data, filler_texts, rng, ctx_len, n):
    """Regenerate rag_tqa trials with the STRUCTURED schema (§7 shared infra MUST):

        {instruction, passages[List[str]], question, answers[List[str]], ctx_len, gold_idx}

    Passages are built EXACTLY as the pilot (eval_helmet_pilot.generate_rag_tqa_trials):
    a constructed gold passage that verbatim-contains the question (disclosed gold-template
    leakage), plus PG19 filler chunks, filled to ~ctx_len*3 chars, then shuffled. Each
    passage is a RAW string WITHOUT the "Passage i:" numbering (numbering is added at
    assembly). gold_idx = the shuffled index of the gold passage.

    Note: filler selection uses the pilot's rng.integers draw; the final shuffle uses an
    index PERMUTATION (rng.permutation) rather than the pilot's in-place rng.shuffle, so the
    gold passage can be tracked robustly by original index. This preserves the pilot's
    CONSTRUCTION but is not bit-identical to the pilot's rng stream."""
    trials = []
    chunk_size = 300
    filler_pool = []
    for ft in filler_texts:
        for i in range(0, min(len(ft), 8000), chunk_size):
            filler_pool.append(ft[i:i + chunk_size])

    for idx in range(min(n, len(tqa_data))):
        ex = tqa_data[idx]
        question = ex["question"]
        answers = ex["answers"]
        primary = ex["primary_answer"]

        gold_passage = (f"According to established sources, the answer to the "
                        f"question \"{question}\" is {primary}. This is a "
                        f"well-documented fact.")

        target_chars = ctx_len * 3
        passages = [gold_passage]
        while len(" ".join(passages)) < target_chars and filler_pool:
            fi = int(rng.integers(len(filler_pool)))
            passages.append(filler_pool[fi])

        # Robust gold tracking: gold is at original index 0; permute, then find where 0 landed.
        perm = rng.permutation(len(passages))
        shuffled = [passages[p] for p in perm]
        gold_idx = int(np.where(perm == 0)[0][0])

        trials.append({
            "instruction": INSTRUCTION,
            "passages": shuffled,
            "question": question,
            "answers": answers,
            "ctx_len": ctx_len,
            "gold_idx": gold_idx,
        })
    return trials


# ══════════════════════════════════════════════════════════════════════════════
# haste_sel_256 selection  (GPU; device-parameterized so the logic is CPU-testable)
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def score_context_positions(base_model, scorer, context_ids, device=DEVICE, chunk_size=CHUNK_SIZE):
    """Per-token retention scores over the FULL context stream (haste_sel_256; §7 Q3).

    Full-context candidacy fix: chunk the FULL context into `chunk_size` chunks INCLUDING
    the last partial chunk (deployed run_haste feeds the last chunk raw and never scores it,
    which makes a gold passage there invisible ~50%@4K / 25%@8K / 12.5%@16K). Each chunk is
    forwarded through the STOCK base with output_hidden_states (final layer, NOT a
    LoRA/peft-wrapped model), and every token is scored by the LearnedTokenScorer.

    Returns a 1-D float tensor (on CPU) of length len(context_ids)."""
    all_scores = []
    for c in range(0, len(context_ids), chunk_size):
        chunk = context_ids[c:c + chunk_size]
        chunk_t = torch.tensor([chunk], dtype=torch.long, device=device)
        hs = base_model(input_ids=chunk_t, output_hidden_states=True).hidden_states[-1]  # (1,C,D)
        sc = scorer(hs)                       # (1, C) — query-blind head ignores h_q
        all_scores.append(sc[0].float().detach().cpu())
    if not all_scores:
        return torch.zeros(0)
    return torch.cat(all_scores)


def select_haste_positions(base_model, scorer, context_ids, budget=BUDGET,
                           device=DEVICE, chunk_size=CHUNK_SIZE):
    """Global top-`budget` context-token positions via the trained scorer (haste_sel_256).

    Returns (sorted_positions: list[int], n_contiguous_runs: int). selected_context_ids are
    the raw ids at these positions in ascending document order; the read then DROPS all HASTE
    machinery (no state tokens, no injector, no re-encode, no inherited positions, no gist) —
    it is literally the baseline plain read path with HASTE-chosen tokens."""
    scores = score_context_positions(base_model, scorer, context_ids,
                                     device=device, chunk_size=chunk_size)
    positions = topk_positions(scores, min(budget, len(context_ids)))
    return positions, count_contiguous_runs(positions)


def _passage_token_spans(passages, tokenizer):
    """(ctx_ids, [per-passage token-index list]) via offset mapping on the SAME stream/encode the scorer
    sees. Used to aggregate per-token scores to passages for haste_passage_256."""
    stream = context_stream_text(passages)
    enc = tokenizer(stream, add_special_tokens=False, return_offsets_mapping=True)
    ctx_ids = list(enc["input_ids"]); offsets = enc["offset_mapping"]
    spans = []
    for i, p in enumerate(passages):
        block = f"Passage {i + 1}: {p}"
        c0 = stream.find(block)
        if c0 < 0:
            spans.append([]); continue
        c1 = c0 + len(block)
        spans.append([j for j, (a, b) in enumerate(offsets) if a < c1 and b > c0 and b > a])
    return ctx_ids, spans


@torch.no_grad()
def select_haste_passage(base_model, scorer, passages, tokenizer, budget=BUDGET, topk_agg=8):
    """haste_passage_256 (Fable's pre-registered readout-3 arm; the gold-recall diagnostic showed the scorer
    DOES carry token-level signal [recall 5.9x chance] but the fragmented plain read can't use it → this arm
    tests read-COHERENCE by presenting the scorer's choices as COHERENT PASSAGES).

    PRE-REGISTERED aggregator (ONE shot, NO tuning): passage_score = MEAN of the TOP-8 token scores in the
    passage. Rank passages descending (tie-break ascending index), hard-fill to EXACTLY `budget` tokens,
    present ascending doc order — read path BYTE-IDENTICAL to bm25_256 (plain, stock base, scorer-ONLY, NO
    HASTE machinery → no Q3 confound). DIFFERENT estimand than haste_sel_256: 'does the scorer carry
    passage-level ranking signal', null = the floor arms; query-BLIND (losing to BM25(question) on a leakage
    corpus is expected/uninformative — the informative readout is vs the FLOOR). Returns list[int]."""
    ctx_ids, spans = _passage_token_spans(passages, tokenizer)
    scores = score_context_positions(base_model, scorer, ctx_ids)   # per-token, aligned to ctx_ids
    passage_score = []
    for span in spans:
        if not span:
            passage_score.append(-1e9); continue
        s = scores[torch.tensor(span, dtype=torch.long)]
        top = torch.sort(s, descending=True).values[:topk_agg]
        passage_score.append(float(top.mean()))
    order = sorted(range(len(passages)), key=lambda i: (-passage_score[i], i))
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
    for i in sorted(chosen.keys()):                 # ascending document order
        sel.extend(chosen[i])
    assert len(sel) == budget or len(chosen) == len(passages)
    return sel


# ══════════════════════════════════════════════════════════════════════════════
# KV eviction port  (Block B; copied from eval_ruler_official.prune_kv/run_snapkv,
# budget=192 + window=64 = 256 slots, value-norm, query-BLIND)
# ══════════════════════════════════════════════════════════════════════════════

def prune_kv(model, past_kv, budget, window, seq_len):
    """Value-norm KV eviction (copied verbatim from eval_ruler_official.py:993-1018).

    Keeps the top-`budget` prefix slots by mean value-norm PLUS the last `window` recent
    slots -> budget + window = 256 slots/layer at (192, 64). Query-BLIND criterion."""
    from transformers.cache_utils import DynamicCache
    is_dynamic = isinstance(past_kv, DynamicCache)
    num_layers = len(past_kv.layers) if is_dynamic else len(past_kv)

    prefix_len = seq_len - window
    if prefix_len <= 0 or prefix_len <= budget:
        return past_kv

    new_cache = DynamicCache()
    for layer_idx in range(num_layers):
        if is_dynamic:
            k = past_kv.layers[layer_idx].keys
            v = past_kv.layers[layer_idx].values
        else:
            k, v = past_kv[layer_idx]

        prefix_v = v[:, :, :prefix_len, :]
        v_norms = prefix_v.norm(dim=-1).mean(dim=1).squeeze(0)
        _, top_idx = v_norms.topk(min(budget, prefix_len), sorted=True)
        top_idx_sorted = top_idx.sort().values

        keep_idx = torch.cat([top_idx_sorted,
                              torch.arange(prefix_len, seq_len, device=k.device)])
        new_cache.update(k[:, :, keep_idx, :], v[:, :, keep_idx, :], layer_idx)
    return new_cache


# ══════════════════════════════════════════════════════════════════════════════
# ARM RUNNERS  (GPU; return per-trial record dicts). pilot helpers imported lazily.
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_noctx_0(base_model, tokenizer, trials, max_gen=MAX_GEN):
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        input_ids = assemble(t["instruction"], [], t["question"], tokenizer)
        gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen,
                              tokenizer.eos_token_id)
        pred = tokenizer.decode(gen, skip_special_tokens=True)
        recs.append({"score": substring_em(pred, t["answers"]),
                     "n_selected_tokens": 0, "n_input_tokens": len(input_ids)})
    return recs


@torch.no_grad()
def run_truncation_256(base_model, tokenizer, trials, max_gen=MAX_GEN):
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        ctx_ids = build_context_stream_ids(t["passages"], tokenizer)
        sel = select_truncation(ctx_ids, BUDGET)
        input_ids = assemble(t["instruction"], sel, t["question"], tokenizer)
        gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen,
                              tokenizer.eos_token_id)
        pred = tokenizer.decode(gen, skip_special_tokens=True)
        recs.append({"score": substring_em(pred, t["answers"]),
                     "n_selected_tokens": len(sel), "n_input_tokens": len(input_ids)})
    return recs


@torch.no_grad()
def run_bm25_256(base_model, tokenizer, trials, max_gen=MAX_GEN):
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        sel = select_bm25(t["passages"], t["question"], tokenizer, BUDGET)
        input_ids = assemble(t["instruction"], sel, t["question"], tokenizer)
        gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen,
                              tokenizer.eos_token_id)
        pred = tokenizer.decode(gen, skip_special_tokens=True)
        recs.append({"score": substring_em(pred, t["answers"]),
                     "n_selected_tokens": len(sel), "n_input_tokens": len(input_ids)})
    return recs


@torch.no_grad()
def run_haste_sel_256(base_model, scorer, tokenizer, trials, max_gen=MAX_GEN):
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        ctx_ids = build_context_stream_ids(t["passages"], tokenizer)
        positions, n_runs = select_haste_positions(base_model, scorer, ctx_ids, BUDGET)
        sel = [ctx_ids[p] for p in positions]
        input_ids = assemble(t["instruction"], sel, t["question"], tokenizer)
        gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen,
                              tokenizer.eos_token_id)
        pred = tokenizer.decode(gen, skip_special_tokens=True)
        recs.append({"score": substring_em(pred, t["answers"]),
                     "n_selected_tokens": len(sel), "n_contiguous_runs": n_runs,
                     "n_input_tokens": len(input_ids)})
    return recs


@torch.no_grad()
def run_haste_passage_256(base_model, scorer, tokenizer, trials, max_gen=MAX_GEN):
    """haste_passage_256 — the scorer's passage-level ranking, read coherently (Fable's fair readout-3)."""
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        sel = select_haste_passage(base_model, scorer, t["passages"], tokenizer, BUDGET)
        input_ids = assemble(t["instruction"], sel, t["question"], tokenizer)
        gen = generate_greedy(base_model, torch.tensor([input_ids]), max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen, skip_special_tokens=True)
        recs.append({"score": substring_em(pred, t["answers"]), "n_selected_tokens": len(sel)})
    return recs


@torch.no_grad()
def run_kv_evict_256(base_model, tokenizer, trials, max_gen=MAX_GEN,
                     budget=KV_BUDGET, window=KV_WINDOW):
    """Adapted from eval_ruler_official.run_snapkv (value-norm KV eviction). Operates on the
    FULL numbered-passage context as a single prompt (instr + full ctx + question) through the
    base with KV pruning. budget=192 + window=64 = 256 slots/layer."""
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        ctx_ids = build_context_stream_ids(t["passages"], tokenizer)
        ids = assemble(t["instruction"], ctx_ids, t["question"], tokenizer)
        input_ids = torch.tensor([ids], device=DEVICE)
        orig_len = len(ids)
        try:
            res = base_model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            past = res.past_key_values
            if orig_len > budget:
                pruned = prune_kv(base_model, past, budget, window, orig_len)
                next_tok = res.logits[:, -1, :].argmax(dim=-1)
                gen = [next_tok.item()]
                past = pruned
                cur_pos = orig_len
                for _ in range(max_gen - 1):
                    pos_ids = torch.tensor([[cur_pos]], device=DEVICE)
                    out2 = base_model(input_ids=next_tok.unsqueeze(0), past_key_values=past,
                                      use_cache=True, position_ids=pos_ids, logits_to_keep=1)
                    past = out2.past_key_values
                    next_tok = out2.logits[:, -1, :].argmax(dim=-1)
                    gen.append(next_tok.item())
                    cur_pos += 1
                    if next_tok.item() == tokenizer.eos_token_id:
                        break
            else:
                gen = generate_greedy(base_model, input_ids, max_gen, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        recs.append({"score": substring_em(pred, t["answers"]),
                     "retained_slots_per_layer": budget + window, "n_input_tokens": orig_len})
    return recs


@torch.no_grad()
def run_full(base_model, tokenizer, trials, max_gen=MAX_GEN, full_cap=40000):
    """full context, greedy. Input cap PARAMETERIZED via --full-cap (default 40000; the pilot's
    hard 18000 cap silently truncates @32K -> invalidates the un-floor check). Keeps the first
    `full_cap` tokens (run_full_context semantics); with the default, no truncation @<=32K."""
    from eval_helmet_pilot import generate_greedy, substring_em
    recs = []
    for t in trials:
        ctx_ids = build_context_stream_ids(t["passages"], tokenizer)
        ids = assemble(t["instruction"], ctx_ids, t["question"], tokenizer)
        capped = len(ids) > full_cap
        if capped:
            ids = ids[:full_cap]
        input_ids = torch.tensor([ids], device=DEVICE)
        try:
            gen = generate_greedy(base_model, input_ids, max_gen, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        recs.append({"score": substring_em(pred, t["answers"]),
                     "n_input_tokens": len(ids), "input_capped": capped})
    return recs


def run_haste_256(tokenizer, trials, max_gen=MAX_GEN):
    """The DEPLOYED HASTE stack (selector + two_lane LoRA reader). 1.5B-only (no 3B reader).

    Reuses eval_helmet_pilot.load_haste (clean.pt selector + two_lane_lora_r4.pt reader) and
    run_haste (chunked forward + state injection + raw-last-chunk feed) VERBATIM — so this arm
    faithfully reproduces deployed behavior, including its ~256+64+recent-chunk true budget
    (annotated, never in a matched-budget row). The full assembled prompt (instr + full ctx +
    question) is fed as prompt_ids."""
    from eval_helmet_pilot import load_haste, run_haste
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
    base.eval()
    haste = load_haste(base, DEVICE, tokenizer)

    trials_h = []
    for t in trials:
        ctx_ids = build_context_stream_ids(t["passages"], tokenizer)
        prompt_ids = assemble(t["instruction"], ctx_ids, t["question"], tokenizer)
        trials_h.append({"prompt_ids": prompt_ids, "answers": t["answers"],
                         "metric_fn": "subem"})

    scores = run_haste(haste, tokenizer, trials_h, max_gen)
    recs = [{"score": float(s),
             "budget_note": CAPTIONS["haste_256_budget"]} for s in scores]

    del haste, base
    torch.cuda.empty_cache()
    return recs


# ══════════════════════════════════════════════════════════════════════════════
# helpers
# ══════════════════════════════════════════════════════════════════════════════

def resolve_scorer_ckpt(name):
    """Resolve --scorer-ckpt: a bare filename -> checkpoints/<name>; else use as given."""
    p = Path(name)
    if p.is_absolute() or p.exists():
        return str(p)
    return str(HASTE_ROOT / "checkpoints" / name)


def load_scorer(scorer_ckpt):
    """LearnedTokenScorer.from_state_dict (auto-derives hidden_dim: 1536 for 1.5B, 2048 for 3B)."""
    from models.retention import LearnedTokenScorer
    path = resolve_scorer_ckpt(scorer_ckpt)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    scorer = LearnedTokenScorer.from_state_dict(sd)
    return scorer.to(device=DEVICE, dtype=DTYPE).eval(), path


def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(HASTE_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def is_15b_base():
    return "1.5B" in BASE_MODEL_ID


def ctx_key(ctx_len):
    return f"{ctx_len // 1024}k"


def summarize(recs):
    """mean SubEM + per-trial arrays from a list of per-trial record dicts."""
    scores = [float(r["score"]) for r in recs]
    out = {"mean": float(np.mean(scores)) if scores else 0.0,
           "n": len(scores), "scores": scores}
    for key in ("n_selected_tokens", "n_contiguous_runs", "n_input_tokens"):
        vals = [r[key] for r in recs if key in r]
        if vals:
            out[key] = vals
    if recs and "retained_slots_per_layer" in recs[0]:
        out["retained_slots_per_layer"] = recs[0]["retained_slots_per_layer"]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# READOUT  (Fable Q4 + readout-3; paired-bootstrap CIs; CPU; recompute-able from JSON)
# ══════════════════════════════════════════════════════════════════════════════

COMPARATOR_FLOOR = 0.327    # the non-diagnostic full-context comparator floor (DEC12)
ANCHOR_FULL_16K = 0.55      # tonight's floor-probe anchor (harness-validation gate)


def paired_delta_ci(a, b, n_boot=10000, ci=0.95, seed=0):
    """Paired-bootstrap CI of mean(a) - mean(b) over matched per-trial scores (a,b aligned).

    Returns {delta, ci_lo, ci_hi, n, n_discordant}. Resamples trial INDICES (paired), so the
    within-trial pairing is preserved (Fable Q4). SubEM is binary -> everything on the CI."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    if n == 0:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "n_discordant": 0}
    a, b = a[:n], b[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"delta": float(a.mean() - b.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n": int(n), "n_discordant": int(np.sum(a != b))}


def _cell_scores(results, cond, ck):
    c = results.get(cond, {}).get("per_ctx", {}).get(ck)
    return c["scores"] if c and "scores" in c else None


def d_stack_verdict(ci):
    """Fable Q4 pre-registered thresholds on the Δ(stack) CI (needs n>=200 to certify <=0.05)."""
    lo, hi, n = ci["ci_lo"], ci["ci_hi"], ci["n"]
    if hi < 0:
        v = "NEGATIVE (deployed stack net-hurts vs plain selection -> skip 3B chain a fortiori)"
    elif hi <= 0.05:
        v = "PROXY_CERTIFIED (stack adds <=5pts over selection+stock-base -> SKIP 3B reader chain, stated bound)"
    elif lo >= 0.10:
        v = "MATERIAL (>=10pts -> run gated haste_stack_nolora decomposition before attributing to the reader)"
    else:
        v = "INDETERMINATE (CI straddles the fences -> extend n to 300 on the same cell)"
    if n < 200 and "PROXY_CERTIFIED" in v:
        v += "  [WARN: n<200 -> a <=0.05 certification is under-powered; extend to n>=200]"
    return v


def compute_readout(results, seed=0):
    """Fable Q4 (Δ(stack)) + readout-3 (best-budget-spender) + calibration checks. Per ctx."""
    ctx_keys = sorted({ck for c in results.values() for ck in c.get("per_ctx", {})})
    readout = {}
    for ck in ctx_keys:
        r = {}
        def mean_of(cond):
            c = results.get(cond, {}).get("per_ctx", {}).get(ck)
            return c["mean"] if c else None
        # (1) calibration / un-floor
        full = mean_of("full")
        r["calibration"] = {
            "full_mean": full,
            "un_floored_vs_0.327": (full is not None and full > 0.5),
            "reproduces_anchor_0.55": (full is not None and abs(full - ANCHOR_FULL_16K) <= 0.12),
            "truncation_vs_noctx": {"truncation_256": mean_of("truncation_256"),
                                    "noctx_0": mean_of("noctx_0")},
        }
        # (2) readout-3: haste_sel_256 vs the other matched-budget arms (paired CI)
        hs = _cell_scores(results, "haste_sel_256", ck)
        if hs is not None:
            r["readout3_vs_haste_sel"] = {}
            for comp in ("bm25_256", "truncation_256", "noctx_0", "kv_evict_256"):
                cs = _cell_scores(results, comp, ck)
                if cs is not None:
                    r["readout3_vs_haste_sel"][comp] = paired_delta_ci(hs, cs, seed=seed)
        # (2b) haste_passage_256 (Fable's fair readout-3): vs its floor null (noctx), vs the fragmentation
        #      delta (haste_sel), vs the leakage-inflated ceiling (bm25), vs full.
        hp = _cell_scores(results, "haste_passage_256", ck)
        if hp is not None:
            r["haste_passage_vs"] = {}
            for comp in ("noctx_0", "haste_sel_256", "bm25_256", "full"):
                cs = _cell_scores(results, comp, ck)
                if cs is not None:
                    r["haste_passage_vs"][comp] = paired_delta_ci(hp, cs, seed=seed)
        # (3) Δ(stack) = haste_256 - haste_sel_256 (paired; Fable Q4)
        h256 = _cell_scores(results, "haste_256", ck)
        if h256 is not None and hs is not None:
            ci = paired_delta_ci(h256, hs, seed=seed)
            r["delta_stack"] = {**ci, "verdict": d_stack_verdict(ci)}
        readout[ck] = r
    return readout


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="O12 matched-budget HELMET-RAG harness (§7).")
    parser.add_argument("--conditions", type=str, default=",".join(ALL_CONDITIONS),
                        help="comma list; default all 7 arms.")
    parser.add_argument("--context-lengths", type=str, default="16384")
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scorer-ckpt", type=str, default="learned_token_scorer_clean.pt",
                        help="LearnedTokenScorer ckpt (haste_sel_256; haste_256 uses the "
                             "deployed clean.pt via load_haste).")
    parser.add_argument("--full-cap", type=int, default=40000,
                        help="input token cap for the `full` arm (do NOT hard-cap at 18000).")
    parser.add_argument("--out", type=str, default="paper_results_o12_matched_budget.json")
    parser.add_argument("--readout-from", type=str, default=None,
                        help="recompute the readout (Δ(stack)/readout-3/calibration) from a saved results "
                             "JSON and rewrite its 'readout' block; no GPU, no re-eval. CPU-only re-analysis.")
    args = parser.parse_args()

    # ── CPU-only re-analysis: recompute the readout from a saved results JSON, no GPU/re-eval ──
    if args.readout_from:
        p = Path(args.readout_from)
        if not p.is_absolute():
            p = HASTE_ROOT / p
        saved = json.load(open(p))
        saved["readout"] = compute_readout(saved["results"], seed=args.seed)
        json.dump(saved, open(p, "w"), indent=2)
        print(f"Recomputed readout -> {p}")
        for ck, r in saved["readout"].items():
            print(f"  [{ck}] {json.dumps(r.get('delta_stack', {}), default=str)[:200]}")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_helmet_pilot import load_trivia_qa_data, load_pg19_filler

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in ALL_CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; valid = {ALL_CONDITIONS}")
    context_lengths = [int(c) for c in args.context_lengths.split(",")]
    rng = np.random.default_rng(args.seed)

    print("O12 matched-budget HELMET-RAG harness")
    print(f"  base_model      : {BASE_MODEL_ID}")
    print(f"  conditions      : {conditions}")
    print(f"  context_lengths : {context_lengths}")
    print(f"  max_examples    : {args.max_examples}  seed={args.seed}")
    print(f"  BUDGET          : {BUDGET}   full_cap={args.full_cap}")

    # ── Data + structured trials (shared across arms → paired) ──
    print("\nLoading TriviaQA data...")
    tqa_data = load_trivia_qa_data(
        max_examples=args.max_examples * len(context_lengths) + 20)
    print(f"  {len(tqa_data)} TriviaQA examples")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if not tqa_data:
        raise SystemExit("no TriviaQA data loaded; cannot build rag_tqa trials.")
    print("Loading PG19 filler...")
    filler_texts = load_pg19_filler(tokenizer)

    trials_by_ctx = {}
    for ctx in context_lengths:
        trials_by_ctx[ctx] = generate_structured_rag_tqa_trials(
            tqa_data, filler_texts, rng, ctx, args.max_examples)
        print(f"  ctx={ctx}: {len(trials_by_ctx[ctx])} trials")

    results = {c: {"block": BLOCK_OF[c], "per_ctx": {}} for c in conditions}

    # ── Stock-base arms (Block A minus none + kv_evict + full) ──
    base_conditions = [c for c in conditions
                       if c in ("noctx_0", "truncation_256", "bm25_256",
                                "haste_sel_256", "haste_passage_256", "kv_evict_256", "full")]
    scorer_path = None
    if base_conditions:
        print("\nLoading stock base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        base_model.eval()

        scorer = None
        if "haste_sel_256" in base_conditions or "haste_passage_256" in base_conditions:
            scorer, scorer_path = load_scorer(args.scorer_ckpt)
            print(f"  scorer loaded from {scorer_path}")

        for ctx in context_lengths:
            trials = trials_by_ctx[ctx]
            for cond in base_conditions:
                print(f"\n  {cond} @ {ctx} ({len(trials)} trials)...")
                t0 = time.time()
                if cond == "noctx_0":
                    recs = run_noctx_0(base_model, tokenizer, trials)
                elif cond == "truncation_256":
                    recs = run_truncation_256(base_model, tokenizer, trials)
                elif cond == "bm25_256":
                    recs = run_bm25_256(base_model, tokenizer, trials)
                elif cond == "haste_sel_256":
                    recs = run_haste_sel_256(base_model, scorer, tokenizer, trials)
                elif cond == "haste_passage_256":
                    recs = run_haste_passage_256(base_model, scorer, tokenizer, trials)
                elif cond == "kv_evict_256":
                    recs = run_kv_evict_256(base_model, tokenizer, trials)
                elif cond == "full":
                    recs = run_full(base_model, tokenizer, trials, full_cap=args.full_cap)
                summary = summarize(recs)
                summary["elapsed_s"] = round(time.time() - t0, 1)
                results[cond]["per_ctx"][ctx_key(ctx)] = summary
                print(f"    SubEM={summary['mean']:.3f} ({summary['elapsed_s']}s)")

        del base_model, scorer
        torch.cuda.empty_cache()

    # ── Deployed HASTE arm (Block B; 1.5B only) ──
    if "haste_256" in conditions:
        if not is_15b_base():
            print(f"\n  [SKIP] haste_256: no 3B reader chain — deployed stack is 1.5B-only "
                  f"(BASE_MODEL_ID={BASE_MODEL_ID}).")
            results["haste_256"]["skipped"] = (
                f"1.5B-only (deployed selector+LoRA reader); BASE_MODEL_ID={BASE_MODEL_ID}")
        else:
            print("\nLoading deployed HASTE stack (selector + LoRA reader)...")
            for ctx in context_lengths:
                trials = trials_by_ctx[ctx]
                print(f"\n  haste_256 @ {ctx} ({len(trials)} trials)...")
                t0 = time.time()
                recs = run_haste_256(tokenizer, trials)
                summary = summarize(recs)
                summary["elapsed_s"] = round(time.time() - t0, 1)
                results["haste_256"]["per_ctx"][ctx_key(ctx)] = summary
                print(f"    SubEM={summary['mean']:.3f} ({summary['elapsed_s']}s)")

    # ── Overall means ──
    for cond in conditions:
        cells = results[cond]["per_ctx"]
        if cells:
            all_scores = [s for cell in cells.values() for s in cell["scores"]]
            results[cond]["mean"] = float(np.mean(all_scores)) if all_scores else 0.0

    # ── Readout (Δ(stack) + readout-3 + calibration; Fable Q4) ──
    readout = compute_readout(results, seed=args.seed)

    # ── Output ──
    save = {
        "results": results,
        "readout": readout,
        "_meta": {
            "task": "rag_tqa (HELMET-style; TriviaQA + PG19 distractors, SubEM)",
            "budget": BUDGET,
            "max_gen": MAX_GEN,
            "base_model": BASE_MODEL_ID,
            "scorer_ckpt": scorer_path or resolve_scorer_ckpt(args.scorer_ckpt),
            "kv_evict": {"budget": KV_BUDGET, "window": KV_WINDOW,
                         "slots_per_layer": KV_BUDGET + KV_WINDOW},
            "full_cap": args.full_cap,
            "conditions": conditions,
            "context_lengths": context_lengths,
            "max_examples": args.max_examples,
            "seed": args.seed,
            "commit": git_commit(),
            "arm_blocks": {"A": BLOCK_A, "B": BLOCK_B},
            "captions": CAPTIONS,
            "spec": ("research/design_notes/haste_3b_probe_phase3_harness_plan.md §7 "
                     "(build-to spec; supersedes §3a/§5); "
                     "REV_2026-07-04_3b-phase3-harness-design__fable.md Q1-Q5."),
            "note": ("Structured trial schema + ONE ID-level assembler for every arm; "
                     "selection is the ONLY thing that differs across Block-A arms."),
        },
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HASTE_ROOT / out_path
    with open(out_path, "w") as f:
        json.dump(save, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
