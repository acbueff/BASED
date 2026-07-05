#!/usr/bin/env python
"""O12 gold-token recall diagnostic (Fable interpretation review, action #2 — the decisive fork).

Determines whether haste_sel_256's near-maximal fragmentation (203/256 runs) is:
  (a) "no signal off-distribution" — gold-token recall ≈ chance -> the needle selector has NO signal on
      real prose (the gold is needle-shaped, so this corpus is FAVORABLE -> a chance result is a strong
      clean selector-negative; the passage-level rescue arm is then pointless), OR
  (b) "signal at the wrong granularity" — recall ≫ chance but the plain soup read fails -> the failure is
      read coherence; the pre-registered haste_passage_256 arm is worth building.

Reconstructs the EXACT calibration trials (default_rng(42), 16384, n=200 — deterministic), re-runs the
haste_sel selection (stock base + clean.pt scorer), and measures per trial:
  - gold-token recall = |selected ∩ gold-passage-span| / |gold-passage-span|   (chance = 256/len(ctx))
  - P(≥1 answer token selected)                                                 (chance ≈ 256*ans_len/len(ctx))
  - haste_sel_256 correctness | (≥1 answer token selected)   [reads the calibration JSON, aligned by index]
No generation; selection-only. ~a few GPU-min. STAGED diagnostic.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from pathlib import Path

from eval_o12_matched_budget import (
    context_stream_text, build_context_stream_ids, select_haste_positions,
    generate_structured_rag_tqa_trials, load_scorer, BUDGET)
from eval_helmet_pilot import load_trivia_qa_data, load_pg19_filler, BASE_MODEL_ID, DEVICE, DTYPE
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB = "paper_results_o12_1p5b_calib_16k.json"


def gold_and_answer_char_spans(passages, gold_idx, answers):
    """Char span of the gold passage (with its 'Passage k: ' prefix) in the stream, + the answer substring
    span within it (first answer that appears)."""
    stream = context_stream_text(passages)
    gold_block = f"Passage {gold_idx + 1}: {passages[gold_idx]}"
    g0 = stream.find(gold_block)
    if g0 < 0:
        return None, None, stream
    g1 = g0 + len(gold_block)
    ans_span = None
    for a in sorted(answers, key=len, reverse=True):
        j = passages[gold_idx].find(a)
        if j >= 0:
            a0 = g0 + len(f"Passage {gold_idx + 1}: ") + j
            ans_span = (a0, a0 + len(a))
            break
    return (g0, g1), ans_span, stream


def token_idx_in_span(offsets, span):
    """Indices of tokens whose char span overlaps [span0, span1)."""
    if span is None:
        return set()
    s0, s1 = span
    return {i for i, (a, b) in enumerate(offsets) if a < s1 and b > s0 and b > a}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    tqa = load_trivia_qa_data(max_examples=n + 20)
    filler = load_pg19_filler(AutoTokenizer.from_pretrained(BASE_MODEL_ID))
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    trials = generate_structured_rag_tqa_trials(tqa, filler, np.random.default_rng(42), 16384, n)

    hsel_scores = None
    if Path(CALIB).exists():
        d = json.load(open(CALIB))
        hsel_scores = d["results"]["haste_sel_256"]["per_ctx"]["16k"]["scores"]

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE).eval()
    scorer, spath = load_scorer("learned_token_scorer_clean.pt")
    print(f"base={BASE_MODEL_ID} scorer={spath} trials={len(trials)}")

    recalls, chances, hit_gold, hit_ans, ans_chances, corr_if_hit, corr_if_miss = [], [], [], [], [], [], []
    for ti, t in enumerate(trials):
        ctx_ids = build_context_stream_ids(t["passages"], tok)
        positions, _ = select_haste_positions(base, scorer, ctx_ids, BUDGET)
        sel = set(positions)
        # offsets on the SAME stream text / encode call
        enc = tok(context_stream_text(t["passages"]), add_special_tokens=False,
                  return_offsets_mapping=True)
        offsets = enc["offset_mapping"][:len(ctx_ids)]
        gspan, aspan, _ = gold_and_answer_char_spans(t["passages"], t["gold_idx"], t["answers"])
        gtok = token_idx_in_span(offsets, gspan)
        atok = token_idx_in_span(offsets, aspan)
        if gtok:
            rec = len(sel & gtok) / len(gtok)
            recalls.append(rec); chances.append(BUDGET / max(len(ctx_ids), 1))
            hit_gold.append(1 if (sel & gtok) else 0)
        if atok:
            ha = 1 if (sel & atok) else 0
            hit_ans.append(ha)
            ans_chances.append(1 - (1 - len(atok) / max(len(ctx_ids), 1)) ** BUDGET)
            if hsel_scores is not None and ti < len(hsel_scores):
                (corr_if_hit if ha else corr_if_miss).append(int(hsel_scores[ti]))

    def m(x): return float(np.mean(x)) if x else float("nan")
    out = {
        "n": len(trials),
        "gold_token_recall_mean": m(recalls),
        "gold_token_recall_chance_mean": m(chances),
        "recall_over_chance_ratio": (m(recalls) / m(chances)) if chances and m(chances) > 0 else None,
        "P_hit_gold_passage": m(hit_gold),
        "P_hit_answer_token": m(hit_ans),
        "P_hit_answer_chance": m(ans_chances),
        "haste_sel_correct_given_answer_selected": m(corr_if_hit),
        "haste_sel_correct_given_answer_missed": m(corr_if_miss),
        "n_answer_selected": int(np.sum(hit_ans)) if hit_ans else 0,
    }
    Path("paper_results_o12_gold_recall.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    r = out["recall_over_chance_ratio"]
    print(f"\nVERDICT: gold-token recall {out['gold_token_recall_mean']:.4f} vs chance "
          f"{out['gold_token_recall_chance_mean']:.4f} (ratio {r:.1f}x); "
          f"P(answer token selected)={out['P_hit_answer_token']:.3f} vs chance {out['P_hit_answer_chance']:.3f}.")
    print("  -> recall ~ chance => selector has NO signal on real prose (clean selector-negative; skip passage arm).")
    print("  -> recall >> chance => signal exists; read-coherence failure => build haste_passage_256.")


if __name__ == "__main__":
    main()
