#!/usr/bin/env python3
"""R3 reader pilot (Fable BLOCKER-2 gate) — the make-or-break: can Qwen2.5-1.5B do MuSiQue 2-hop when
HANDED both gold paragraphs in 256 tokens? The R3 crux is 256-vs-256, so the honest capacity gate is
oracle_multi_256 >= 0.5 (NOT full@16K). If 1.5B floors even with both golds, R3 is non-diagnostic at
this scale -> report "R3 untestable at 1.5B" (do NOT silently swap the base). If it clears, R3 is live
-> build the full arms.

Reuses the MuSiQue loader (r3_recall_prepilot) + the O13 read path (eval_o13_arms._read_and_score).
Runs oracle_multi_256 + oracle_answer_only_256 + full + rerank_256 + noctx_0 on n MuSiQue-2hop trials.

Usage (GPU, ml, flock): python scripts/r3_reader_pilot.py --n 30 --out scratchpad/r3_reader_pilot.json
"""
import argparse, json, sys, socket
from pathlib import Path
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))


def oracle_multi_score_vec(n_passages, gold_indices):
    """+inf for every gold; -min-distance-to-any-gold for the rest (all golds first, then doc-adjacent)."""
    g = list(gold_indices)
    v = np.array([-min(abs(i - gi) for gi in g) for i in range(n_passages)], dtype=float)
    for gi in g:
        v[gi] = np.inf
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--target-ctx", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="scratchpad/r3_reader_pilot.json")
    args = ap.parse_args()
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import eval_o12_matched_budget as H
    import eval_o13_arms as O
    from r3_recall_prepilot import load_musique_2hop
    from eval_helmet_pilot import load_pg19_filler, generate_greedy, substring_em

    tok = AutoTokenizer.from_pretrained(H.BASE_MODEL_ID)
    filler_texts = load_pg19_filler(tok)
    filler_pool = [ft[i:i+300] for ft in filler_texts for i in range(0, min(len(ft), 8000), 300)]
    rng = np.random.default_rng(args.seed)
    trials, excluded = load_musique_2hop(args.n, tok, filler_pool, rng, args.target_ctx, H.BUDGET)
    print(f"MuSiQue-2hop: {len(trials)} trials ({excluded} excluded golds>256)")

    base = AutoModelForCausalLM.from_pretrained(H.BASE_MODEL_ID, dtype=H.DTYPE,
                                                attn_implementation="sdpa").to(H.DEVICE).eval()
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

    def read(sel_ids, t):
        ids = H.assemble(H.INSTRUCTION, sel_ids, t["question"], tok)
        gen = generate_greedy(base, torch.tensor([ids]), H.MAX_GEN, tok.eos_token_id)
        return substring_em(tok.decode(gen, skip_special_tokens=True), t["answers"])

    arms = {"oracle_multi_256": [], "oracle_answer_only_256": [], "rerank_256": [], "full": [], "noctx_0": []}
    for t in trials:
        P = t["passages"]
        # oracle_multi: all golds + neighbors
        sv = oracle_multi_score_vec(len(P), t["gold_indices"])
        sel, _ = O.select_passages_by_score(P, sv, tok, H.BUDGET)
        arms["oracle_multi_256"].append(read(sel, t))
        # oracle_answer_only: only answer-bearing gold(s)
        sv_a = oracle_multi_score_vec(len(P), t["answer_gold_indices"])
        sel_a, _ = O.select_passages_by_score(P, sv_a, tok, H.BUDGET)
        arms["oracle_answer_only_256"].append(read(sel_a, t))
        # rerank
        rr = np.array(reranker.predict([(t["question"], p) for p in P]))
        sel_r, _ = O.select_passages_by_score(P, rr, tok, H.BUDGET)
        arms["rerank_256"].append(read(sel_r, t))
        # noctx
        arms["noctx_0"].append(read([], t))
        # full
        ctx_ids = H.build_context_stream_ids(P, tok)
        fids = H.assemble(H.INSTRUCTION, ctx_ids[:40000], t["question"], tok)
        g = generate_greedy(base, torch.tensor([fids]), H.MAX_GEN, tok.eos_token_id)
        arms["full"].append(substring_em(tok.decode(g, skip_special_tokens=True), t["answers"]))

    res = {k: float(np.mean(v)) for k, v in arms.items()}
    res["_n"] = len(trials)
    res["hop_necessity"] = res["oracle_multi_256"] - res["oracle_answer_only_256"]
    res["oracle_multi_gate_pass"] = res["oracle_multi_256"] >= 0.5
    json.dump(res, open(HASTE_ROOT / args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print(f"\nGATE (oracle_multi_256 >= 0.5): {'PASS -> R3 live' if res['oracle_multi_gate_pass'] else 'FAIL -> R3 untestable at 1.5B'}")
    print(f"hop_necessity (oracle_multi - oracle_answer_only) = {res['hop_necessity']:+.3f} "
          f"(>0 => the 2nd gold genuinely helps; ~0 => single-hop-answerable)")


if __name__ == "__main__":
    main()
