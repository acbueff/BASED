#!/usr/bin/env python3
"""G0.5 — prompting-ceiling probe: does prompting/thinking close the strong-reader recognition gap on
MuSiQue-2hop, or does it need training? Decides D6 (train the reader) vs a BOUNDARY paper.

G0 found R_think(Qwen3-8B) reads full-16K at 0.42 but its own oracle_multi (both golds) at 0.65 — a +0.23
recognition gap. This probe tests whether an EXPLICIT 2-hop decomposition prompt on full-16K closes that gap
for free (=> boundary) or not (=> fund D6/FILM). Also: does a realistic selector (rerank) help the thinking
reader? Pre-registered bar in g0_5_frozen_meta.json. Reuses the amended G0 reader protocol.

  CPU self-test:  python scripts/eval_g0_5_probe.py --selftest
  Smoke (GPU):    python scripts/eval_g0_5_probe.py --n 3 --smoke
  Full  (GPU):    python scripts/eval_g0_5_probe.py --n 200 --out paper_results_g0_5_probe.json --audit scratchpad/g0_5_audit.jsonl
"""
import argparse, json, socket, sys
from pathlib import Path
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))
from eval_g0_gate import build_read_messages, score_answer, parse_thinking_output, G0_ANSWER_DIRECTIVE

R_THINK_ID = "Qwen/Qwen3-8B"

# Explicit 2-hop decomposition directive (the prompting-ceiling cell). Appended AFTER the passages/question,
# before the concise-answer directive, so the model is told HOW to search the full context.
SELFASK_DIRECTIVE = (
    " This is a MULTI-HOP question needing two steps. In your reasoning: (1) identify the intermediate 'bridge' "
    "entity the question refers to (the answer to the first hop), then (2) find the fact about THAT entity "
    "which answers the question. Search the passages for BOTH hops before answering." + G0_ANSWER_DIRECTIVE)

# Decision thresholds (frozen; g0_5_frozen_meta.json)
BOUNDARY_MIN = 0.535   # best full-context prompt >= this -> prompting closes the gap -> BOUNDARY
FUND_D6_MAX  = 0.47    # best full-context prompt <= this -> gap needs training -> FUND D6


def g0_5_verdict(full_plain, full_selfask, oracle_multi, rerank_em):
    """Pre-registered decision. Returns dict with verdict + closure + secondary."""
    best_prompt = max(full_plain, full_selfask)
    denom = (oracle_multi - full_plain)
    closure = (best_prompt - full_plain) / denom if denom > 1e-9 else 0.0
    if best_prompt >= BOUNDARY_MIN:
        verdict = "BOUNDARY_PAPER (prompting closes the strong-reader gap for free -> D6 buys little)"
    elif best_prompt <= FUND_D6_MAX:
        verdict = "FUND_D6 (the gap needs training; bar = trained reader beats best zero-train prompt by >=+0.10 AND all retrieval, on full 314)"
    else:
        verdict = "INDETERMINATE -> HUMAN (paired test on the margin)"
    selection_helps = (rerank_em - full_plain) >= 0.05
    return {"best_prompt": best_prompt, "full_plain": full_plain, "full_selfask": full_selfask,
            "oracle_multi": oracle_multi, "closure_of_gap": round(closure, 3), "verdict": verdict,
            "secondary_selection_helps_thinking_reader": {"rerank_read": rerank_em, "vs_full": round(rerank_em - full_plain, 3),
                                                          "helps": bool(selection_helps)}}


def _selftest():
    checks = []
    def ck(c, l): checks.append((bool(c), l))
    # verdict boundaries
    ck(g0_5_verdict(0.42, 0.55, 0.65, 0.40)["verdict"].startswith("BOUNDARY"), "best 0.55>=0.535 -> boundary")
    ck(g0_5_verdict(0.42, 0.45, 0.65, 0.40)["verdict"].startswith("FUND_D6"), "best 0.45<=0.47 -> fund D6")
    ck(g0_5_verdict(0.42, 0.50, 0.65, 0.40)["verdict"].startswith("INDET"), "best 0.50 in (0.47,0.535) -> human")
    ck(abs(g0_5_verdict(0.42, 0.535, 0.65, 0.40)["closure_of_gap"] - 0.5) < 0.01, "closure 50% at 0.535")
    ck(g0_5_verdict(0.42, 0.42, 0.65, 0.50)["secondary_selection_helps_thinking_reader"]["helps"] is True, "rerank +0.08 -> selection helps")
    ck(g0_5_verdict(0.42, 0.42, 0.65, 0.43)["secondary_selection_helps_thinking_reader"]["helps"] is False, "rerank +0.01 -> no help")
    # reused pure-logic sanity
    ck(score_answer("unanswerable", ["X"])["refused"] is True, "refusal-first reused")
    ck("bridge" in SELFASK_DIRECTIVE and "unanswerable" in SELFASK_DIRECTIVE, "selfask directive well-formed")
    n_ok = sum(1 for c in checks if c[0])
    print(f"eval_g0_5_probe self-test: {n_ok}/{len(checks)} passed")
    for ok, l in checks:
        if not ok: print(f"  FAIL: {l}")
    return n_ok == len(checks)


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target-ctx", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--out", type=str, default="paper_results_g0_5_probe.json")
    ap.add_argument("--audit", type=str, default=None)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    _ipv4()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rank_bm25 import BM25Okapi
    import eval_o12_matched_budget as H
    import eval_o13_arms as O
    from r3_recall_prepilot import load_musique_2hop
    from r3_reader_pilot import oracle_multi_score_vec
    from eval_helmet_pilot import load_pg19_filler

    n = 3 if args.smoke else args.n
    audit = open(HASTE_ROOT / args.audit, "w") if args.audit else None
    print(f"G0.5 prompting-ceiling probe | R_think={R_THINK_ID} | n={n}", flush=True)

    tok = AutoTokenizer.from_pretrained(R_THINK_ID)
    filler_texts = load_pg19_filler(tok)
    filler_pool = [ft[i:i+300] for ft in filler_texts for i in range(0, min(len(ft), 8000), 300)]
    rng = np.random.default_rng(args.seed)
    trials, excluded = load_musique_2hop(n, tok, filler_pool, rng, args.target_ctx, args.budget)
    print(f"  MuSiQue-2hop: {len(trials)} trials ({excluded} excluded)", flush=True)

    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

    def ctx_text(P, idxs): return "\n".join(f"Passage {i+1}: {P[i]}" for i in sorted(idxs))
    def full_text(P): return "\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(P))

    mdl = AutoModelForCausalLM.from_pretrained(R_THINK_ID, dtype=H.DTYPE, attn_implementation="sdpa").to(H.DEVICE).eval()

    @torch.no_grad()
    def read(ctx, t, directive=G0_ANSWER_DIRECTIVE, cell=""):
        enc = tok.apply_chat_template(build_read_messages(H.INSTRUCTION, ctx, t["question"], directive),
                                      tokenize=True, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, enable_thinking=True)
        ids = enc["input_ids"].to(H.DEVICE); mask = enc["attention_mask"].to(H.DEVICE)
        out = mdl.generate(ids, attention_mask=mask, max_new_tokens=2048, do_sample=False,
                           pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        raw = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred, had = parse_thinking_output(raw)
        s = score_answer(pred, t["answers"])
        if audit is not None:
            audit.write(json.dumps({"cell": cell, "q": t["question"], "gold": t["answers"], "pred": pred[:120],
                                    "em": s["em"], "refused": s["refused"], "had_think_close": had}) + "\n")
        return s["em"]

    cells = {"full_plain": [], "full_selfask": [], "rerank": [], "oracle_multi": []}
    for t in trials:
        P = t["passages"]
        rr_s = np.array(reranker.predict([(t["question"], p) for p in P]))
        _, rr_idx = O.select_passages_by_score(P, rr_s, tok, args.budget)
        _, om_idx = O.select_passages_by_score(P, oracle_multi_score_vec(len(P), t["gold_indices"]), tok, args.budget)
        cells["full_plain"].append(read(full_text(P), t, cell="full_plain"))
        cells["full_selfask"].append(read(full_text(P), t, directive=SELFASK_DIRECTIVE, cell="full_selfask"))
        cells["rerank"].append(read(ctx_text(P, rr_idx), t, cell="rerank"))
        cells["oracle_multi"].append(read(ctx_text(P, om_idx), t, cell="oracle_multi"))
    if audit is not None:
        audit.close()

    def mean(a): return float(np.mean(a)) if a else 0.0
    em = {k: mean(v) for k, v in cells.items()}
    v = g0_5_verdict(em["full_plain"], em["full_selfask"], em["oracle_multi"], em["rerank"])
    out = {"em": em, "verdict": v,
           "_meta": {"base": R_THINK_ID, "n": len(trials), "excluded": excluded, "budget": args.budget,
                     "seed": args.seed, "target_ctx": args.target_ctx, "commit": H.git_commit(), "smoke": args.smoke,
                     "frozen_meta": "g0_5_frozen_meta.json"}}
    json.dump(out, open(HASTE_ROOT / args.out, "w"), indent=2, default=str)
    print("\n=== G0.5 (MuSiQue-2hop @16K, Qwen3-8B-thinking) ===")
    print("  EM:", {k: round(x, 3) for k, x in em.items()})
    print("  verdict:", json.dumps(v, indent=1))
    print(f"  -> {HASTE_ROOT / args.out}")


if __name__ == "__main__":
    main()
